/*
 * Copyright (c) 2026 Garnet Contributors
 * SPDX-License-Identifier: MIT
 */
#include "gm_mesa_aco_internal.h"
#include <cstdlib>

using namespace gm::aco_detail;

namespace {

bool
extract_shared_addr_key(const nir_intrinsic_instr *intr,
                        unsigned addr_src_idx,
                        nir_def **out_root,
                        int64_t *out_off)
{
   int64_t off = static_cast<int64_t>(nir_intrinsic_base(intr));
   nir_def *cur = intr->src[addr_src_idx].ssa;
   for (int depth = 0; depth < 4 && cur; ++depth) {
      nir_instr *def_instr = nir_def_instr(cur);
      if (!def_instr)
         break;
      if (def_instr->type == nir_instr_type_load_const) {
         nir_load_const_instr *lc = nir_instr_as_load_const(def_instr);
         off += nir_const_value_as_int(lc->value[0], lc->def.bit_size);
         *out_root = nullptr;
         *out_off = off;
         return true;
      }
      if (def_instr->type != nir_instr_type_alu)
         break;
      nir_alu_instr *alu = nir_instr_as_alu(def_instr);
      if (alu->op != nir_op_iadd)
         break;
      if (nir_src_is_const(alu->src[1].src)) {
         off += static_cast<int64_t>(nir_src_comp_as_int(alu->src[1].src, alu->src[1].swizzle[0]));
         cur = alu->src[0].src.ssa;
         continue;
      }
      if (nir_src_is_const(alu->src[0].src)) {
         off += static_cast<int64_t>(nir_src_comp_as_int(alu->src[0].src, alu->src[0].swizzle[0]));
         cur = alu->src[1].src.ssa;
         continue;
      }
      break;
   }
   *out_root = cur;
   *out_off = off;
   return true;
}

bool
instr_may_alias_shared_write(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_store_shared:
   case nir_intrinsic_store_shared2_amd:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_barrier:
      return true;
   case nir_intrinsic_load_shared:
      return (nir_intrinsic_access(intr) & ACCESS_VOLATILE) != 0;
   default:
      return false;
   }
}

bool
instr_may_alias_shared_mem(const nir_instr *instr)
{
   if (instr_may_alias_shared_write(instr))
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_load_shared ||
          intr->intrinsic == nir_intrinsic_load_shared2_amd;
}

} // namespace

bool
gm_mesa_nir_shader_has_loops(const nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      foreach_list_typed (nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_loop)
            return true;
         if (node->type == nir_cf_node_if) {
            /* Check for nested loops inside top-level ifs. */
            std::vector<nir_cf_node *> stack;
            stack.push_back(node);
            while (!stack.empty()) {
               nir_cf_node *cur = stack.back();
               stack.pop_back();
               if (cur->type == nir_cf_node_loop)
                  return true;
               if (cur->type == nir_cf_node_if) {
                  nir_if *nif = nir_cf_node_as_if(cur);
                  foreach_list_typed (nir_cf_node, c, node, &nif->then_list) stack.push_back(c);
                  foreach_list_typed (nir_cf_node, c, node, &nif->else_list) stack.push_back(c);
               }
            }
         }
      }
   }
   return false;
}

/* Mesa's ac_nir_lower_mem_access_bit_sizes() caps load/store_shared at 8 bytes (ds_read/write_b64).
 * On GFX12, 16-byte aligned non-volatile load_shared/store_shared pairs (2x32) and contiguous
 * scalar quads (4x1x32) can safely be re-merged into 4x32 (ds_read_b128 / ds_store_b128). */
bool
gm_mesa_coalesce_shared_b128_gfx12(nir_shader *nir)
{
   bool progress = false;
   auto is_aligned_16 = [](const nir_intrinsic_instr *intr) -> bool {
      const unsigned amul = nir_intrinsic_align_mul(intr);
      const unsigned aoff = nir_intrinsic_align_offset(intr);
      const unsigned combined = amul ? nir_combined_align(amul, aoff) : 4u;
      return combined >= 16u && nir_intrinsic_base(intr) <= UINT16_MAX;
   };

   nir_foreach_function_impl (impl, nir) {
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         struct PendingEntry {
            nir_intrinsic_instr *intr;
            nir_def *root;
            int64_t off;
            unsigned access;
            unsigned comps;
         };
         std::vector<PendingEntry> pending_loads;
         std::vector<std::vector<nir_intrinsic_instr *>> load_groups;
         std::vector<PendingEntry> pending_stores;
         std::vector<std::vector<nir_intrinsic_instr *>> store_groups;

         nir_foreach_instr (instr, block) {
            if (instr_may_alias_shared_write(instr)) {
               pending_loads.clear();
            }
            if (instr->type != nir_instr_type_intrinsic) {
               if (instr->type == nir_instr_type_call)
                  pending_stores.clear();
               continue;
            }
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

            if (intr->intrinsic == nir_intrinsic_load_shared) {
               pending_stores.clear();
               const unsigned nc = intr->def.num_components;
               const unsigned access = nir_intrinsic_access(intr);
               if ((nc != 1u && nc != 2u) || intr->def.bit_size != 32u || (access & ACCESS_VOLATILE))
                  continue;

               nir_def *root = nullptr;
               int64_t off = 0;
               extract_shared_addr_key(intr, 0u, &root, &off);

               bool matched = false;
               if (nc == 2u) {
                  for (size_t i = 0; i < pending_loads.size(); ++i) {
                     const PendingEntry &p = pending_loads[i];
                     if (p.comps == 2u && p.root == root && p.access == access &&
                         off == p.off + 8 && is_aligned_16(p.intr)) {
                        load_groups.push_back({p.intr, intr});
                        pending_loads.erase(pending_loads.begin() + static_cast<ptrdiff_t>(i));
                        matched = true;
                        break;
                     }
                  }
               } else {
                  /* Match 4 contiguous scalar 1x32 loads: off-12 (16B aligned), off-8, off-4, off. */
                  size_t idx0 = SIZE_MAX, idx1 = SIZE_MAX, idx2 = SIZE_MAX;
                  for (size_t i = 0; i < pending_loads.size(); ++i) {
                     const PendingEntry &p = pending_loads[i];
                     if (p.comps != 1u || p.root != root || p.access != access)
                        continue;
                     if (p.off == off - 12 && is_aligned_16(p.intr)) idx0 = i;
                     else if (p.off == off - 8) idx1 = i;
                     else if (p.off == off - 4) idx2 = i;
                  }
                  if (idx0 != SIZE_MAX && idx1 != SIZE_MAX && idx2 != SIZE_MAX &&
                      idx0 < idx1 && idx1 < idx2) {
                     load_groups.push_back(
                         {pending_loads[idx0].intr, pending_loads[idx1].intr, pending_loads[idx2].intr, intr});
                     size_t rm[3] = {idx2, idx1, idx0};
                     for (size_t r : rm)
                        pending_loads.erase(pending_loads.begin() + static_cast<ptrdiff_t>(r));
                     matched = true;
                  }
               }
               if (!matched)
                  pending_loads.push_back({intr, root, off, access, nc});
               continue;
            }

            if (intr->intrinsic == nir_intrinsic_store_shared) {
               const unsigned nc = intr->src[0].ssa->num_components;
               const unsigned bs = intr->src[0].ssa->bit_size;
               const unsigned wm = nir_intrinsic_write_mask(intr);
               const unsigned access = nir_intrinsic_access(intr);
               const bool valid_shape =
                   bs == 32u && !(access & ACCESS_VOLATILE) &&
                   ((nc == 2u && wm == 0x3u) || (nc == 1u && wm == 0x1u));
               if (!valid_shape) {
                  pending_stores.clear();
                  continue;
               }
               nir_def *root = nullptr;
               int64_t off = 0;
               extract_shared_addr_key(intr, 1u, &root, &off);
               const int64_t sz = static_cast<int64_t>(nc * 4u);

               /* Flush pending stores if this store could alias an existing pending range. */
               bool overlaps = false;
               for (const auto &p : pending_stores) {
                  if (p.root != root) {
                     overlaps = true;
                     break;
                  }
                  const int64_t psz = static_cast<int64_t>(p.comps * 4u);
                  if (off < p.off + psz && p.off < off + sz) {
                     overlaps = true;
                     break;
                  }
               }
               if (overlaps)
                  pending_stores.clear();

               bool matched = false;
               if (nc == 2u) {
                  for (size_t i = 0; i < pending_stores.size(); ++i) {
                     const PendingEntry &p = pending_stores[i];
                     if (p.comps == 2u && p.root == root && p.access == access &&
                         off == p.off + 8 && is_aligned_16(p.intr)) {
                        store_groups.push_back({p.intr, intr});
                        pending_stores.erase(pending_stores.begin() + static_cast<ptrdiff_t>(i));
                        matched = true;
                        break;
                     }
                  }
               } else {
                  size_t idx0 = SIZE_MAX, idx1 = SIZE_MAX, idx2 = SIZE_MAX;
                  for (size_t i = 0; i < pending_stores.size(); ++i) {
                     const PendingEntry &p = pending_stores[i];
                     if (p.comps != 1u || p.root != root || p.access != access)
                        continue;
                     if (p.off == off - 12 && is_aligned_16(p.intr)) idx0 = i;
                     else if (p.off == off - 8) idx1 = i;
                     else if (p.off == off - 4) idx2 = i;
                  }
                  if (idx0 != SIZE_MAX && idx1 != SIZE_MAX && idx2 != SIZE_MAX &&
                      idx0 < idx1 && idx1 < idx2) {
                     store_groups.push_back(
                         {pending_stores[idx0].intr, pending_stores[idx1].intr, pending_stores[idx2].intr, intr});
                     size_t rm[3] = {idx2, idx1, idx0};
                     for (size_t r : rm)
                        pending_stores.erase(pending_stores.begin() + static_cast<ptrdiff_t>(r));
                     matched = true;
                  }
               }
               if (!matched)
                  pending_stores.push_back({intr, root, off, access, nc});
               continue;
            }

            if (instr_may_alias_shared_mem(instr)) {
               pending_stores.clear();
            }
         }

         for (auto &grp : load_groups) {
            nir_intrinsic_instr *lo = grp[0];
            b.cursor = nir_before_instr(&lo->instr);
            nir_def *v4 = nir_load_shared(&b, 4, 32, lo->src[0].ssa,
                                          .base = nir_intrinsic_base(lo),
                                          .align_mul = nir_intrinsic_align_mul(lo),
                                          .align_offset = nir_intrinsic_align_offset(lo),
                                          .access = static_cast<enum gl_access_qualifier>(
                                              nir_intrinsic_access(lo)));
            if (grp.size() == 2u) {
               nir_def_rewrite_uses(&grp[0]->def, nir_channels(&b, v4, 0x3));
               nir_def_rewrite_uses(&grp[1]->def, nir_channels(&b, v4, 0xC));
            } else {
               for (unsigned c = 0u; c < 4u; ++c)
                  nir_def_rewrite_uses(&grp[c]->def, nir_channel(&b, v4, c));
            }
            for (auto it = grp.rbegin(); it != grp.rend(); ++it)
               nir_instr_remove(&(*it)->instr);
            impl_progress = true;
         }

         for (auto &grp : store_groups) {
            nir_intrinsic_instr *lo = grp[0];
            nir_intrinsic_instr *last = grp.back();
            b.cursor = nir_before_instr(&last->instr);
            nir_def *packed = nullptr;
            if (grp.size() == 2u) {
               nir_def *v0 = grp[0]->src[0].ssa;
               nir_def *v1 = grp[1]->src[0].ssa;
               packed = nir_vec4(&b, nir_channel(&b, v0, 0), nir_channel(&b, v0, 1),
                                 nir_channel(&b, v1, 0), nir_channel(&b, v1, 1));
            } else {
               packed = nir_vec4(&b, grp[0]->src[0].ssa, grp[1]->src[0].ssa,
                                 grp[2]->src[0].ssa, grp[3]->src[0].ssa);
            }
            nir_store_shared(&b, packed, lo->src[1].ssa,
                             .base = nir_intrinsic_base(lo),
                             .write_mask = 0xF,
                             .align_mul = nir_intrinsic_align_mul(lo),
                             .align_offset = nir_intrinsic_align_offset(lo),
                             .access = static_cast<enum gl_access_qualifier>(
                                 nir_intrinsic_access(lo)));
            for (auto it = grp.rbegin(); it != grp.rend(); ++it)
               nir_instr_remove(&(*it)->instr);
            impl_progress = true;
         }
      }
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }
   return progress;
}

namespace {

/* An ICB command's stage table holds buffer VAs, dispatch sizes and, for kernels that
 * read them, texture and sampler descriptors. It does not hold buffer lengths. */
bool
icb_nir_uses_unsupported_stage_table_descriptor(nir_shader *nir, std::string *out_reason)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_get_ssbo_size) {
               *out_reason = "buffer length query (+512) is outside the ICB stage table";
               return true;
            }
         }
      }
   }
   return false;
}

/* Cross-BB hoisted GEPs (e.g. metalfe `As[ty][tx]` in a loop preheader) spill their
 * byte offset across blocks before nir_lower_vars_to_ssa, leaving `ushr(byte_off, log2_eb)`
 * as the shared deref_array index. Push exact power-of-two right-shifts through
 * iadd/ior/ishl/imul/const BEFORE nir_opt_algebraic turns ushr(ishl(x, sh), sh) into iand,
 * so nir_opt_shared_vars_to_subgroup's parse_mul_add_chain sees a clean mul-add chain. */
void
fold_shared_deref_ushr_indices(nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_builder db = nir_builder_create(impl);
      auto is_disjoint_ior_pair = [](nir_def *a, nir_def *b) -> bool {
         auto check = [](nir_def *shifted, nir_def *other) -> bool {
            if (nir_def_instr(shifted)->type != nir_instr_type_alu)
               return false;
            nir_alu_instr *salu = nir_def_as_alu(shifted);
            if (salu->op != nir_op_ishl)
               return false;
            nir_scalar sc = nir_scalar_resolved(salu->src[1].src.ssa, 0);
            if (!nir_scalar_is_const(sc))
               return false;
            const uint32_t s = static_cast<uint32_t>(nir_scalar_as_uint(sc));
            if (s == 0u || s >= 32u)
               return false;
            nir_scalar oc = nir_scalar_resolved(other, 0);
            return nir_scalar_is_const(oc) && nir_scalar_as_uint(oc) < (1ull << s);
         };
         return check(a, b) || check(b, a);
      };
      auto try_rshift = [&](auto &&self, nir_def *v, uint32_t sh, int depth) -> nir_def * {
         if (!v || sh == 0u)
            return v;
         if (depth > 8)
            return nullptr;
         if (nir_def_instr(v)->type == nir_instr_type_load_const) {
            const uint64_t cv = nir_src_as_uint(nir_src_for_ssa(v));
            if ((cv & ((1ull << sh) - 1ull)) != 0ull)
               return nullptr;
            return nir_imm_intN_t(&db, cv >> sh, v->bit_size);
         }
         if (nir_def_instr(v)->type != nir_instr_type_alu)
            return nullptr;
         nir_alu_instr *alu = nir_def_as_alu(v);
         if (alu->op == nir_op_ishl) {
            nir_scalar sc = nir_scalar_resolved(alu->src[1].src.ssa, 0);
            if (!nir_scalar_is_const(sc))
               return nullptr;
            const uint32_t s = static_cast<uint32_t>(nir_scalar_as_uint(sc));
            if (s < sh)
               return nullptr;
            nir_def *lhs = nir_channel(&db, alu->src[0].src.ssa, alu->src[0].swizzle[0]);
            return (s == sh) ? lhs : nir_ishl_imm(&db, lhs, s - sh);
         }
         if (alu->op == nir_op_imul) {
            for (unsigned ci = 0; ci < 2; ++ci) {
               nir_scalar sc = nir_scalar_resolved(alu->src[ci].src.ssa, 0);
               if (!nir_scalar_is_const(sc))
                  continue;
               const uint64_t k = nir_scalar_as_uint(sc);
               if (k == 0ull || (k & ((1ull << sh) - 1ull)) != 0ull)
                  continue;
               nir_def *other = nir_channel(&db, alu->src[1 - ci].src.ssa, alu->src[1 - ci].swizzle[0]);
               const uint64_t k2 = k >> sh;
               return (k2 == 1ull) ? other : nir_imul_imm(&db, other, static_cast<uint32_t>(k2));
            }
            return nullptr;
         }
         if (alu->op == nir_op_iadd || alu->op == nir_op_ior) {
            nir_def *a = self(self, nir_channel(&db, alu->src[0].src.ssa, alu->src[0].swizzle[0]), sh, depth + 1);
            if (!a)
               return nullptr;
            nir_def *b = self(self, nir_channel(&db, alu->src[1].src.ssa, alu->src[1].swizzle[0]), sh, depth + 1);
            if (!b)
               return nullptr;
            if (alu->op == nir_op_iadd || is_disjoint_ior_pair(a, b))
               return nir_iadd(&db, a, b);
            return nir_ior(&db, a, b);
         }
         return nullptr;
      };
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_array ||
                !nir_deref_mode_must_be(deref, nir_var_mem_shared))
               continue;
            nir_def *idx = deref->arr.index.ssa;
            if (!idx || nir_def_instr(idx)->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_def_as_alu(idx);
            if (alu->op != nir_op_ushr)
               continue;
            nir_scalar sc = nir_scalar_resolved(alu->src[1].src.ssa, 0);
            if (!nir_scalar_is_const(sc))
               continue;
            const uint32_t sh = static_cast<uint32_t>(nir_scalar_as_uint(sc));
            if (sh == 0u || sh > 4u)
               continue;
            db.cursor = nir_before_instr(instr);
            nir_def *src0 = nir_channel(&db, alu->src[0].src.ssa, alu->src[0].swizzle[0]);
            if (nir_def *folded = try_rshift(try_rshift, src0, sh, 0)) {
               nir_src_rewrite(&deref->arr.index, folded);
            }
         }
      }
   }
}

} // namespace

/* Whether an instruction accesses a private array of more than 64 bytes at a variable index. */
static bool
indexes_private_array(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_deref && intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   const nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || var->data.mode != nir_var_function_temp || !glsl_type_is_array(var->type))
      return false;
   unsigned size, align;
   glsl_get_natural_size_align_bytes(var->type, &size, &align);
   return size > 64 && nir_deref_instr_has_indirect(deref);
}

/* Marks the innermost loops with a known, short trip count that index such arrays. A thread holds up
 * to 128 elements of the usual cooperative tensors. Mesa's own heuristic only sees indices that are the
 * loop counter itself. */
static void
select_private_array_loops(struct exec_list *list, nir_loop *parent)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         select_private_array_loops(&nif->then_list, parent);
         select_private_array_loops(&nif->else_list, parent);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         select_private_array_loops(&loop->body, loop);
      } else if (parent && parent->control == nir_loop_control_none && parent->info &&
                 parent->info->exact_trip_count_known && parent->info->max_trip_count <= 128 &&
                 parent->info->max_trip_count * parent->info->instr_cost <= 8192) {
         nir_foreach_instr (instr, nir_cf_node_as_block(node)) {
            if (indexes_private_array(instr))
               parent->control = nir_loop_control_unroll;
         }
      }
   }
}

/* Unroll loops that index private arrays (cooperative tensor storage above all) while the arrays
 * are still variables. Afterwards constant elements become registers; any array that still has a
 * variable index moves to scratch memory, where every access costs a memory instruction. */
void
gm_mesa_unroll_private_array_loops(nir_shader *nir)
{
   const char *no_unroll_env = std::getenv("GARNET_NO_LOOP_UNROLL");
   if (nir->info.internal || !nir->options || !nir->options->max_unroll_iterations ||
       (no_unroll_env && std::strcmp(no_unroll_env, "1") == 0))
      return;
   bool has_array = false;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_function_temp_variable (var, impl) {
         unsigned size, align;
         if (!glsl_type_is_array(var->type) || glsl_contains_opaque(var->type))
            continue;
         glsl_get_natural_size_align_bytes(var->type, &size, &align);
         has_array |= size > 64;
      }
      /* Traversal loops manage their stacks themselves. */
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_bvh8_intersect_ray_amd)
               return;
         }
      }
   }
   if (!has_array)
      return;
   bool progress = true;
   for (int iter = 0; progress && iter < 8; ++iter) {
      progress = false;
      NIR_PASS(_, nir, nir_opt_remove_phis);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_loop);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
      nir_foreach_function_impl (impl, nir) {
         nir_metadata_require(impl, nir_metadata_loop_analysis, nir->options->force_indirect_unrolling, false);
         select_private_array_loops(&impl->body, nullptr);
      }
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   }
}

gm_aco_compiled_shader
gm_mesa_compile_compute_nir(nir_shader *nir,
                            const struct radeon_info *rad_info,
                            const struct ac_shader_args *args,
                            const gm_aco_compute_compile_options &opts)
{
   gm_aco_compiled_shader result;
   if (!nir || !rad_info || !args) {
      result.error = "null nir, radeon_info, or ac_shader_args";
      return result;
   }
   if (nir->info.stage != MESA_SHADER_COMPUTE) {
      result.error = "expected MESA_SHADER_COMPUTE shader";
      return result;
   }

   /* 1. Validate initial NIR IR (real validation in Debug Mesa builds). */
   nir_validate_shader(nir, "gm_mesa_compile_compute_nir: entry");

   /* 1b. Lower any remaining NIR ray queries (rq_*) to GFX12 BVH8 dual-stack traversal. */
   gm_gfx12_rt_lower_result rt_res;
   if (opts.enable_rt_lowering) {
      if (!gm_mesa_lower_ray_queries_gfx12(nir, rad_info, opts.rt_opts, &rt_res)) {
         result.error = rt_res.error.empty() ? "gm_mesa_lower_ray_queries_gfx12 failed"
                                             : rt_res.error;
         result.rt = std::move(rt_res);
         return result;
      }
      if (rt_res.lowered_ray_queries) {
         nir_validate_shader(nir, "gm_mesa_compile_compute_nir: post-rq-lower");
      }
   }

   /* 2. Lower shader_temp globals to function_temp and split struct vars prior to wave-size selection. */
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp | nir_var_shader_temp);

   /* 2b. Optional single-variant software partial_threadgroups lowering (never HW PARTIAL_TG_EN). */
   if (opts.partial_threadgroups && opts.stage_table_va_arg.used) {
      bool uses_grid_tiles = false;
      if (gm_mesa_lower_partial_threadgroups(nir, args, opts.stage_table_va_arg,
                                             &uses_grid_tiles)) {
         result.uses_grid_tiles = uses_grid_tiles;
         result.has_partial_tg_guard = true;
         result.uses_stage_table = true;
         nir_validate_shader(nir, "gm_mesa_compile_compute_nir: post-partial-tg");
      }
   }

   /* 3. Select wave size via Mesa's hoisted ac_nir_choose_subgroup_size(). */
   const unsigned wave_size = gm_mesa_choose_compute_wave_size(
       nir, rad_info, opts.requires_simdgroup_32,
       opts.gfx12_cs_divergent_wave32, opts.gfx12_cs_private_stack_opt);
   nir->info.min_subgroup_size = wave_size;
   nir->info.max_subgroup_size = wave_size;

   /* 4. Lower cooperative matrices if present (shared hoisted pass + LDS explicit IO). */
   if (nir->info.cs.has_cooperative_matrix) {
      NIR_PASS(_, nir, ac_nir_lower_cooperative_matrix, rad_info->gfx_level, wave_size);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
               glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_shared, nullptr);
      NIR_PASS(_, nir, nir_lower_continue_constructs);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      gm_mesa_unroll_private_array_loops(nir);
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 64,
               glsl_get_natural_size_align_bytes, glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp),
               UINT32_MAX);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      if (opts.enable_wmma_coalesce) {
         NIR_PASS(_, nir, gm_mesa_opt_wmma_coalesce, rad_info->gfx_level, true);
      }
      NIR_PASS(_, nir, nir_remove_dead_variables,
               static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp),
               nullptr);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_dce);
      fold_shared_deref_ushr_indices(nir);
   } else {
      NIR_PASS(_, nir, nir_lower_continue_constructs);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      gm_mesa_unroll_private_array_loops(nir);
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 64,
               glsl_get_natural_size_align_bytes, glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp),
               UINT32_MAX);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp),
               nullptr);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_dce);
      fold_shared_deref_ushr_indices(nir);
   }

   /* 5. Standard compute NIR lowering & optimization passes before ACO isel. */
   if (nir->info.workgroup_size[0] > 0) {
      nir->info.workgroup_size_variable = false;
   }
   result.lowered_workgroup_size[0] = nir->info.workgroup_size[0];
   result.lowered_workgroup_size[1] = nir->info.workgroup_size[1];
   result.lowered_workgroup_size[2] = nir->info.workgroup_size[2];

   nir_lower_compute_system_values_options csv_opts = {};
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_opts);
   NIR_PASS(_, nir, nir_lower_system_values);

   NIR_PASS(_, nir, nir_lower_doubles, nullptr, nir->options->lower_doubles_options);
   NIR_PASS(_, nir, nir_normalize_sin_cos);
   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32 | 64, false);
   NIR_PASS(_, nir, nir_lower_pack);

   ac_nir_lower_tex_coords_options tex_coord_opts = {};
   tex_coord_opts.lower_array_layer_round_even = !rad_info->compiler_info.conformant_trunc_coord;
   NIR_PASS(_, nir, ac_nir_lower_tex_coords, &tex_coord_opts);

   ac_nir_lower_image_tex_options img_tex_opts = {};
   img_tex_opts.gfx_level = rad_info->gfx_level;
   NIR_PASS(_, nir, ac_nir_lower_image_tex, &img_tex_opts);

   NIR_PASS(_, nir, ac_nir_lower_resinfo, rad_info->gfx_level);

   gm_mesa_resolve_descriptor_ops(nir);

   const bool allow_uniform_atomics =
       gm_mesa_opt_env_enabled("GARNET_UNIFORM_ATOMICS", "GARNET_NO_UNIFORM_ATOMICS");
   if (allow_uniform_atomics) {
      NIR_PASS(_, nir, ac_nir_optimize_uniform_atomics);
   }

   nir_lower_subgroups_options subgroup_opts = gm_mesa_default_subgroup_opts(wave_size);
   NIR_PASS(_, nir, nir_lower_subgroups, &subgroup_opts);
   NIR_PASS(_, nir, nir_opt_uniform_subgroup, &subgroup_opts);
   /* Fold constants exposed by subgroup lowering before idiv/mod strength reduction. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_, nir, nir_opt_idiv_const, 8);
   nir_lower_idiv_options idiv_opts = {};
   idiv_opts.allow_fp16 = true;
   NIR_PASS(_, nir, nir_lower_idiv, &idiv_opts);
   const bool allow_vectorize =
       gm_mesa_opt_env_enabled("GARNET_OPT_VECTORIZE", "GARNET_NO_OPT_VECTORIZE");
   enum amd_gfx_level gfx_level = rad_info->gfx_level;
   auto lower_alu_for_gfx12 = [&](nir_shader *s) {
      if (allow_vectorize)
         NIR_PASS(_, s, nir_lower_alu_width, ac_nir_opt_vectorize_cb, &gfx_level);
      else
         NIR_PASS(_, s, nir_lower_alu_to_scalar, nullptr, nullptr);
   };
   /* Scalarize non-packed vector ALU before nir_opt_algebraic (preserving GFX12 2x16-bit
    * packed math ops when GARNET_OPT_VECTORIZE is enabled, matching RADV radv_shader.c). */
   lower_alu_for_gfx12(nir);

   /* Bounded NIR loop optimization & unrolling (matches RADV max_unroll_iterations=32)
    * BEFORE shared-to-subgroup DPP folding, ac_nir_lower_intrinsics_to_args,
    * load/store vectorization, and GFX12 ds_read_b128 coalescing.
    * Skip hand-tuned internal meta shaders (which manage their own VGPR/unroll budgets).
    * Triage kill-switch: GARNET_NO_LOOP_UNROLL=1 disables loop unrolling. */
   const bool allow_loop_unroll =
       !nir->info.internal &&
       gm_mesa_opt_env_enabled("GARNET_LOOP_UNROLL", "GARNET_NO_LOOP_UNROLL");
   if (allow_loop_unroll && nir->options && nir->options->max_unroll_iterations > 0 &&
       gm_mesa_nir_shader_has_loops(nir)) {
      nir_opt_peephole_select_options peephole_opts = {};
      peephole_opts.limit = 8;
      peephole_opts.indirect_load_ok = true;
      peephole_opts.expensive_alu_ok = true;
      peephole_opts.discard_ok = true;
      bool loop_progress = true;
      for (int iter = 0; loop_progress && iter < 8; ++iter) {
         loop_progress = false;
         NIR_PASS(loop_progress, nir, nir_opt_remove_phis);
         NIR_PASS(loop_progress, nir, nir_opt_peephole_select, &peephole_opts);
         NIR_PASS(loop_progress, nir, nir_opt_copy_prop);
         NIR_PASS(loop_progress, nir, nir_opt_constant_folding);
         NIR_PASS(loop_progress, nir, nir_opt_algebraic);
         NIR_PASS(loop_progress, nir, nir_opt_phi_to_bool);
         NIR_PASS(loop_progress, nir, nir_opt_dead_cf);
         NIR_PASS(loop_progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
         NIR_PASS(loop_progress, nir, nir_opt_loop);
         NIR_PASS(loop_progress, nir, nir_opt_cse);
         NIR_PASS(loop_progress, nir, nir_opt_dce);
         bool unrolled = false;
         NIR_PASS(unrolled, nir, nir_opt_loop_unroll);
         if (unrolled) {
            loop_progress = true;
            NIR_PASS(_, nir, nir_opt_remove_phis);
            NIR_PASS(_, nir, nir_opt_dead_cf);
            NIR_PASS(_, nir, nir_opt_copy_prop);
            NIR_PASS(_, nir, nir_opt_constant_folding);
            NIR_PASS(_, nir, nir_opt_cse);
            NIR_PASS(_, nir, nir_opt_dce);
            if (!gm_mesa_nir_shader_has_loops(nir))
               break;
         }
      }
      NIR_PASS(_, nir, nir_opt_shrink_vectors, true);
   } else if (!nir->info.internal) {
      /* Fast path for loopless shaders: single cheap CF/select cleanup without the
       * 8-iteration loop-unroll driver. */
      nir_opt_peephole_select_options peephole_opts = {};
      peephole_opts.limit = 8;
      peephole_opts.indirect_load_ok = true;
      peephole_opts.expensive_alu_ok = true;
      peephole_opts.discard_ok = true;
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_opts);
      NIR_PASS(_, nir, nir_opt_phi_to_bool);
   }
   if (!nir->info.internal && nir->info.ray_queries == 0u &&
       gm_mesa_opt_env_enabled("GARNET_OPT_GCM", "GARNET_NO_OPT_GCM") &&
       gm_mesa_nir_shader_has_loops(nir)) {
      NIR_PASS(_, nir, nir_opt_gcm, false);
   }

   /* Promote typed nir_var_mem_shared arrays to subgroup shuffles (DPP row_share) when
    * workgroup_size is statically known (matches RADV radv_shader.c:858-875).
    * Triage kill-switch: GARNET_NO_SHARED_TO_SUBGROUP=1. */
   bool has_typed_shared_vars = false;
   nir_foreach_variable_with_modes (v, nir, nir_var_mem_shared) {
      (void)v;
      has_typed_shared_vars = true;
      break;
   }
   if (has_typed_shared_vars) {
      const char *no_s2s_env = std::getenv("GARNET_NO_SHARED_TO_SUBGROUP");
      const bool allow_s2s = !(no_s2s_env && std::strcmp(no_s2s_env, "1") == 0);
      if (allow_s2s && !opts.dynamic_workgroup_size &&
          !nir->info.workgroup_size_variable && nir->info.workgroup_size[0] > 0) {
         fold_shared_deref_ushr_indices(nir);
         nir_opt_shared_vars_to_subgroup_options s2s_opts = {};
         s2s_opts.optimize_constant_access_to_uniform = true;
         s2s_opts.optimize_divergent_access_to_shuffle = true;
         s2s_opts.linear_workgroup_ids = true;
         s2s_opts.ballot_num_components = 1;
         s2s_opts.ballot_size = wave_size;
         bool s2s_progress = false;
         NIR_PASS(s2s_progress, nir, nir_opt_shared_vars_to_subgroup, &s2s_opts);
         if (s2s_progress) {
            NIR_PASS(_, nir, nir_opt_dead_write_vars);
            NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_shared, nullptr);
            /* Fold intra-row shuffle(val, (lane & ~15) | k) into nir_masked_swizzle_amd
             * so ACO emits zero-cycle inline GFX12 DPP row_share:0..15 on v_fmac_f32
             * instead of ds_bpermute_b32 (matches radv_nir_opt_tid_function.c:441-442). */
            nir_foreach_function_impl (impl, nir) {
               nir_builder sb = nir_builder_create(impl);
               const uint32_t wave_mask = wave_size - 1u;
               const uint32_t hi_bits = wave_mask & ~0x1Fu;
               auto match_lane_and = [&](nir_def *d, uint32_t &out_and5) -> bool {
                  if (!d || nir_def_instr(d)->type != nir_instr_type_alu)
                     return false;
                  nir_alu_instr *alu = nir_def_as_alu(d);
                  if (alu->op != nir_op_iand)
                     return false;
                  nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, 0);
                  nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, 0);
                  if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1))
                     std::swap(s0, s1);
                  if (!nir_scalar_is_const(s1) || !nir_scalar_is_intrinsic(s0) ||
                      nir_scalar_intrinsic_op(s0) != nir_intrinsic_load_subgroup_invocation)
                     return false;
                  const uint32_t m = static_cast<uint32_t>(nir_scalar_as_uint(s1));
                  if ((m & hi_bits) != hi_bits)
                     return false;
                  out_and5 = m & 0x1Fu;
                  return true;
               };
               nir_foreach_block (block, impl) {
                  nir_foreach_instr_safe (instr, block) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if (intr->intrinsic != nir_intrinsic_shuffle ||
                         intr->def.bit_size != 32 || intr->def.num_components != 1)
                        continue;
                     nir_def *idx = intr->src[1].ssa;
                     uint32_t and5 = 0u, xor5 = 0u;
                     bool matched = match_lane_and(idx, and5);
                     if (!matched && nir_def_instr(idx)->type == nir_instr_type_alu) {
                        nir_alu_instr *alu = nir_def_as_alu(idx);
                        if (alu->op == nir_op_ior || alu->op == nir_op_ixor || alu->op == nir_op_iadd) {
                           nir_def *a = alu->src[0].src.ssa;
                           nir_def *b = alu->src[1].src.ssa;
                           nir_scalar sa = nir_scalar_resolved(a, 0);
                           nir_scalar sb_s = nir_scalar_resolved(b, 0);
                           if (nir_scalar_is_const(sa) && !nir_scalar_is_const(sb_s)) {
                              std::swap(a, b);
                              std::swap(sa, sb_s);
                           }
                           if (nir_scalar_is_const(sb_s) && match_lane_and(a, and5)) {
                              const uint32_t k = static_cast<uint32_t>(nir_scalar_as_uint(sb_s));
                              if (k <= 0x1Fu && ((alu->op == nir_op_ixor) || (k & and5) == 0u)) {
                                 xor5 = k;
                                 matched = true;
                              }
                           }
                        }
                     }
                     if (!matched)
                        continue;
                     sb.cursor = nir_before_instr(instr);
                     nir_def *swz = nir_masked_swizzle_amd(
                         &sb, intr->src[0].ssa, (xor5 << 10u) | and5, .fetch_inactive = true);
                     nir_def_rewrite_uses(&intr->def, swz);
                     nir_instr_remove(instr);
                  }
               }
            }
            NIR_PASS(_, nir, nir_lower_subgroups, &subgroup_opts);
            NIR_PASS(_, nir, nir_opt_uniform_subgroup, &subgroup_opts);
         }
      }
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
               glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_shared, nullptr);
      if (allow_uniform_atomics) {
         bool ua_shared = false;
         NIR_PASS(ua_shared, nir, ac_nir_optimize_uniform_atomics);
         if (ua_shared) {
            NIR_PASS(_, nir, nir_lower_subgroups, &subgroup_opts);
            NIR_PASS(_, nir, nir_opt_uniform_subgroup, &subgroup_opts);
         }
      }
   }

   if (opts.dynamic_workgroup_size && opts.stage_table_va_arg.used) {
      if (!gm_mesa_lower_dynamic_workgroup_size(nir, args, opts.stage_table_va_arg)) {
         result.error = "gm_mesa_lower_dynamic_workgroup_size failed";
         return result;
      }
      result.has_partial_tg_guard = true;
      result.uses_stage_table = true;
      nir_validate_shader(nir, "gm_mesa_compile_compute_nir: post-dynamic-wg");
   }

   const unsigned wg_size =
       nir->info.workgroup_size[0] * nir->info.workgroup_size[1] * nir->info.workgroup_size[2];
   const ac_nir_lower_intrinsics_to_args_options args_opts = {
       .gfx_level = rad_info->gfx_level,
       .has_ls_vgpr_init_bug = false,
       .hw_stage = AC_HW_COMPUTE_SHADER,
       .wave_size = wave_size,
       .workgroup_size = wg_size ? wg_size : 1024,
       .use_llvm = false,
       .load_grid_size_from_user_sgpr = false,
   };
   NIR_PASS(_, nir, ac_nir_lower_intrinsics_to_args, args, &args_opts);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
   NIR_PASS(_, nir, nir_opt_shrink_vectors, true);

   NIR_PASS(_, nir, nir_lower_memory_model);
   NIR_PASS(_, nir, ac_nir_flag_smem_for_loads, rad_info->gfx_level, false);
   NIR_PASS(_, nir, ac_nir_lower_mem_access_bit_sizes, rad_info->gfx_level, false);

   struct ac_nir_config ac_cfg = {rad_info->gfx_level, true};
   nir_load_store_vectorize_options vec_opts = {};
   vec_opts.modes = nir_var_mem_global | nir_var_mem_shared;
   vec_opts.callback = ac_nir_mem_vectorize_callback;
   vec_opts.cb_data = &ac_cfg;
   vec_opts.bounds_checked_modes = nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_shared;
   vec_opts.has_shared2_amd = true;
   NIR_PASS(_, nir, nir_opt_load_store_vectorize, &vec_opts);

   NIR_PASS(_, nir, ac_nir_lower_mem_access_bit_sizes, rad_info->gfx_level, false);
   if (rad_info->gfx_level >= GFX12 && opts.enable_lds_read_b128 &&
       gm_mesa_opt_env_enabled("GARNET_LDS_B128", "GARNET_NO_LDS_B128")) {
      NIR_PASS(_, nir, gm_mesa_coalesce_shared_b128_gfx12);
   }
   ac_nir_lower_global_access(nir, rad_info->gfx_level);
   NIR_PASS(_, nir, nir_lower_int64);

   const bool allow_opt_offsets =
       gm_mesa_opt_env_enabled("GARNET_OPT_OFFSETS", "GARNET_NO_OPT_OFFSETS");
   auto run_algebraic_opt = [&](nir_shader *s) {
      bool progress = true;
      for (int iter = 0; progress && iter < 16; ++iter) {
         progress = false;
         NIR_PASS(_, s, nir_opt_copy_prop);
         NIR_PASS(_, s, nir_opt_dce);
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_opt_cse);
         NIR_PASS(progress, s, nir_opt_algebraic);
         NIR_PASS(progress, s, nir_lower_pack);
      }
      NIR_PASS(_, s, nir_opt_uadd_carry, 32 | 64);
      if (allow_opt_offsets) {
         const nir_opt_offsets_options offset_options = {
             .uniform_max = 0,
             .shared_max = UINT16_MAX,
             .shared_atomic_max = UINT16_MAX,
             .buffer_max = ~0u,
             .allow_offset_wrap_cb = ac_nir_allow_offset_wrap_cb,
             .cb_data = &gfx_level,
         };
         NIR_PASS(_, s, nir_opt_offsets, &offset_options);
      }
      bool late_progress = true;
      for (int iter = 0; late_progress && iter < 8; ++iter) {
         late_progress = false;
         NIR_PASS(late_progress, s, nir_opt_algebraic_late);
         NIR_PASS(late_progress, s, nir_lower_pack);
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_opt_copy_prop);
         NIR_PASS(_, s, nir_opt_dce);
         NIR_PASS(_, s, nir_opt_cse);
      }
   };

   if (gm_mesa_opt_env_enabled("GARNET_OPT_FLIP_IF_MEM", "GARNET_NO_OPT_FLIP_IF_MEM")) {
      if (gm_mesa_nir_shader_has_loops(nir))
         NIR_PASS(_, nir, nir_opt_licm, nullptr);
      if (rad_info->gfx_level >= GFX11)
         NIR_PASS(_, nir, ac_nir_opt_flip_if_for_mem_loads);
      const nir_opt_uub_options uub_opts = {};
      NIR_PASS(_, nir, nir_opt_uub, &uub_opts);
   }

   lower_alu_for_gfx12(nir);
   run_algebraic_opt(nir);

   NIR_PASS(_, nir, nir_lower_fp16_casts, nir_lower_fp16_split_fp64);
   if (ac_nir_might_lower_bit_size(nir)) {
      nir_divergence_analysis(nir);
      bool lowered_bs = false;
      NIR_PASS(lowered_bs, nir, nir_lower_bit_size, ac_nir_lower_bit_size_callback, &gfx_level);
      if (lowered_bs) {
         lower_alu_for_gfx12(nir);
         run_algebraic_opt(nir);
      }
   }

   if (gm_mesa_opt_env_enabled("GARNET_LATE_SMEM_FLAG", "GARNET_NO_LATE_SMEM_FLAG")) {
      NIR_PASS(_, nir, nir_lower_phis_to_scalar, ac_nir_lower_phis_to_scalar_cb, nullptr);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_lower_memory_model);
      NIR_PASS(_, nir, ac_nir_flag_smem_for_loads, rad_info->gfx_level, false);
   }

   /* RADV GFX12 packed 16-bit texture/image (a16/d16/g16) + 2x16-bit ALU vectorization
    * (v_pk_*_f16 / FP8 pairs), strictly before pre-ACO 1-bit bool vector scalarization. */
   if (gm_mesa_opt_env_enabled("GARNET_OPT_16BIT_TEX", "GARNET_NO_OPT_16BIT_TEX")) {
      bool opt16_tex = false;
      NIR_PASS(opt16_tex, nir, ac_nir_opt_16bit_tex_image, rad_info->gfx_level);
      if (opt16_tex) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }
   if (allow_vectorize) {
      NIR_PASS(_, nir, nir_opt_vectorize, ac_nir_opt_vectorize_cb, &gfx_level);
      NIR_PASS(_, nir, nir_lower_alu_width, ac_nir_opt_vectorize_cb, &gfx_level);
      NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   /* Scalarize any remaining 1-bit boolean vectors (phis/undefs/load_consts/bcsels from
    * late algebraic, nir_opt_if, or vectorize) before ACO isel; never run vec4
    * nir_move_vec_src_uses_to_dest. */
   gm_mesa_scalarize_bool_vectors_pre_aco(nir);

   if (gm_mesa_opt_env_enabled("GARNET_OPT_SINK", "GARNET_NO_OPT_SINK")) {
      nir_move_options sink_opts = static_cast<nir_move_options>(
          nir_move_const_undef | nir_move_copies | nir_move_comparisons | nir_move_load_ubo |
          nir_dont_move_byte_word_vecs | nir_move_alu);
      NIR_PASS(_, nir, nir_opt_sink, sink_opts);
   }
   nir_move_options move_opts = static_cast<nir_move_options>(
       nir_move_const_undef | nir_move_load_ubo | nir_move_comparisons | nir_move_copies |
       nir_dont_move_byte_word_vecs | nir_move_alu);
   NIR_PASS(_, nir, nir_opt_move, move_opts);
   NIR_PASS(_, nir, nir_opt_move, nir_move_comparisons);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir_divergence_analysis(nir);

   /* 5b. Validate & normalize ACO native indirect calls (IFT/VFT) right before ACO isel. */
   {
      uint32_t call_cnt = 0u;
      std::string call_err;
      if (!gm_mesa_validate_rt_indirect_calls_gfx12(nir, &call_cnt, &call_err)) {
         result.error = call_err.empty() ? "gm_mesa_validate_rt_indirect_calls_gfx12 failed"
                                         : call_err;
         result.rt = std::move(rt_res);
         return result;
      }
      rt_res.indirect_call_count = call_cnt;
   }

   /* 6. Validate lowered NIR right before ACO instruction selection. */
   nir_validate_shader(nir, "gm_mesa_compile_compute_nir: pre-aco");

   /* GFX12 hardware per-workgroup LDS ceiling is 64 KiB; fail closed before ACO/HW dispatch. */
   static constexpr uint32_t kGfx12MaxComputeLdsBytes = 65536u;
   if (nir->info.shared_size > kGfx12MaxComputeLdsBytes) {
      result.error = "compute shader LDS size (" + std::to_string(nir->info.shared_size) +
                     " B) exceeds GFX12 65536 B per-workgroup hardware limit";
      return result;
   }

   /* 7. Invoke ACO backend directly. */
   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   /* Match RADV (radv_shader.c): run LDS-using compute shaders in CU mode (wgp_mode=false)
    * so each CU owns its full 64 KiB LDS bank without WGP contention. Keep WGP mode when
    * indirect RT callees are present so caller/callee modes match. */
   const bool cu_mode_lds =
       gm_mesa_opt_env_enabled("GARNET_COMPUTE_CU_MODE_LDS", "GARNET_NO_COMPUTE_CU_MODE_LDS");
   aco_opts.wgp_mode = !(cu_mode_lds && nir->info.shared_size > 0u && rt_res.indirect_call_count == 0u);
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_COMPUTE_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(wave_size);
   aco_info.lds_size = nir->info.shared_size;
   uint32_t aco_wg_size = wg_size ? wg_size : 1024u;
   /* Mesa 27 ACO's single-wave LDS VGPR spiller (workgroup_size <= wave_size) does not
    * reset lds_m0_zero across p_call; keep workgroup_size > wave_size when indirect calls
    * are present so ACO uses scratch spilling (which properly resets scratch_rsrc at calls). */
   if (rt_res.indirect_call_count > 0u && aco_wg_size <= wave_size) {
      aco_wg_size = wave_size * 2u;
   }
   aco_info.workgroup_size = aco_wg_size;
   /* Match RADV (radv_shader_info.c): internal / variable-workgroup shaders may run via
    * unaligned dispatch (COMPUTE_NUM_THREAD_X < wave_size); setting uses_full_subgroups=true
    * lets ACO assume EXEC==-1 at entry and re-enable inactive lanes on control-flow merges. */
   aco_info.cs.uses_full_subgroups =
       !nir->info.internal && !nir->info.workgroup_size_variable &&
       (wg_size > 0 && (wg_size % wave_size) == 0);

   void *raw_out = nullptr;
   nir_shader *shaders[1] = {nir};
   aco_compile_shader(&aco_opts, &aco_info, 1, shaders, args, &gm_aco_build_binary_cb, &raw_out);

   if (!raw_out) {
      result.error = "aco_compile_shader did not invoke binary callback";
      return result;
   }

   auto *cb = static_cast<gm_aco_cb_result *>(raw_out);
   result.config = cb->config;
   result.wave_size = cb->wave_size;
   result.exec_size = cb->exec_size;
   result.code = std::move(cb->code);
   result.disasm = std::move(cb->disasm);
   result.ir = std::move(cb->ir);
   delete cb;

   if (result.code.empty() || result.exec_size == 0) {
      result.error = "aco_compile_shader produced empty binary";
      return result;
   }
   if (result.config.lds_size > kGfx12MaxComputeLdsBytes) {
      result.code.clear();
      result.exec_size = 0;
      result.error = "ACO final LDS size (" + std::to_string(result.config.lds_size) +
                     " B) exceeds GFX12 65536 B per-workgroup hardware limit";
      return result;
   }

   result.rt = std::move(rt_res);
   result.ok = true;
   return result;
}

gm_aco_compiled_shader
gm_mesa_compile_compute_nir_gfx12(nir_shader *nir,
                                  const struct radeon_info *rad_info,
                                  const gm_aco_compute_compile_options &opts)
{
   gm_aco_compiled_shader result;
   if (!nir || !rad_info) {
      result.error = "null nir or radeon_info";
      return result;
   }

   gm_mesa_cleanup_air_nir(nir);

   gm_gfx12_compute_args gargs;
   if (!gm_mesa_build_gfx12_compute_args(nir, rad_info, opts.enable_inline_buffer_sgprs, &gargs)) {
      result.error = "gm_mesa_build_gfx12_compute_args failed";
      return result;
   }

   bool uses_grid_tiles = false;
   bool has_partial_tg = false;
   if (opts.dynamic_workgroup_size) {
      if (!gm_mesa_lower_partial_threadgroups(nir, &gargs.ac, gargs.stage_table_va,
                                              &uses_grid_tiles, true)) {
         result.error = "ICB dynamic workgroup-size / tail-guard lowering failed";
         return result;
      }
      std::string icb_desc_reason;
      if (icb_nir_uses_unsupported_stage_table_descriptor(nir, &icb_desc_reason)) {
         result.error = "ICB dynamic workgroup-size unsupported descriptor: " + icb_desc_reason;
         return result;
      }
      has_partial_tg = true;
      gargs.uses_stage_table = true;
   } else if (opts.partial_threadgroups) {
      if (!gm_mesa_lower_partial_threadgroups(nir, &gargs.ac, gargs.stage_table_va,
                                              &uses_grid_tiles)) {
         result.error = "gm_mesa_lower_partial_threadgroups failed";
         return result;
      }
      has_partial_tg = true;
      gargs.uses_stage_table = true;
   }

   gm_mesa_lower_stage_table_descriptors_ex(nir, &gargs, opts.tier2_desc_heap_count);

   gm_aco_compute_compile_options inner_opts = opts;
   inner_opts.partial_threadgroups = false; /* already lowered above */
   inner_opts.stage_table_va_arg = gargs.stage_table_va;
   inner_opts.num_inline_user_sgprs = gargs.num_user_sgprs;

   result = gm_mesa_compile_compute_nir(nir, rad_info, &gargs.ac, inner_opts);
   result.inline_buffer_mask = gargs.inline_buffer_mask;
   std::memcpy(result.inline_buffer_slots, gargs.inline_buffer_slots,
               sizeof(result.inline_buffer_slots));
   result.num_inline_buffers = gargs.num_inline_buffers;
   result.num_user_sgprs = gargs.num_user_sgprs;
   result.uses_tg_size_sgpr = gargs.uses_tg_size_sgpr;
   result.uses_stage_table = gargs.uses_stage_table;
   result.uses_tier2_heap = gargs.uses_tier2_heap;
   result.reads_memory_pointers = gargs.reads_memory_pointers;
   result.writes_memory_pointers = gargs.writes_memory_pointers;
   result.uses_grid_tiles = uses_grid_tiles;
   result.has_partial_tg_guard = has_partial_tg;
   return result;
}

bool
gm_mesa_serialize_nir(const nir_shader *nir,
                      bool strip,
                      std::vector<uint8_t> &out_bytes,
                      std::string &out_error)
{
   out_bytes.clear();
   if (!nir) {
      out_error = "gm_mesa_serialize_nir: null nir_shader";
      return false;
   }
   struct blob b;
   blob_init(&b);
   nir_serialize(&b, nir, strip);
   if (b.out_of_memory || b.size == 0) {
      blob_finish(&b);
      out_error = "gm_mesa_serialize_nir: nir_serialize failed or produced empty blob";
      return false;
   }
   out_bytes.assign(b.data, b.data + b.size);
   blob_finish(&b);
   return true;
}

nir_shader *
gm_mesa_deserialize_nir(const uint8_t *bytes,
                        size_t len,
                        const nir_shader_compiler_options *nir_opts,
                        std::string &out_error)
{
   if (!bytes || len == 0 || !nir_opts) {
      out_error = "gm_mesa_deserialize_nir: invalid buffer or nir_opts";
      return nullptr;
   }
   struct blob_reader reader;
   blob_reader_init(&reader, bytes, len);
   nir_shader *nir = nir_deserialize(nullptr, nir_opts, &reader);
   if (!nir || reader.overrun) {
      if (nir)
         ralloc_free(nir);
      out_error = "gm_mesa_deserialize_nir: corrupt or ABI-mismatched NIR blob";
      return nullptr;
   }
   return nir;
}

bool
gm_mesa_opt_wmma_coalesce(nir_shader *nir,
                          enum amd_gfx_level gfx_level,
                          bool enable_wmma_coalesce)
{
   if (!nir || !enable_wmma_coalesce)
      return false;
   const char *disable = std::getenv("GARNET_NO_SIMD_WMMA");
   if (disable && std::strcmp(disable, "1") == 0)
      return false;

   bool progress = false;
   progress |= ac_nir_opt_cooperative_matrix(nir, gfx_level);
   progress |= nir_opt_copy_prop(nir);
   progress |= nir_opt_cse(nir);
   progress |= nir_opt_dce(nir);
   return progress;
}
