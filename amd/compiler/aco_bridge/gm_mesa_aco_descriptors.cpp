/*
 * Copyright (c) 2026 Garnet Contributors
 * SPDX-License-Identifier: MIT
 */
#include "gm_mesa_aco_internal.h"
#include "../gm_air_to_nir.h"

using namespace gm::aco_detail;


bool
gm_mesa_build_gfx12_compute_args(const nir_shader *nir,
                                 const struct radeon_info *rad_info,
                                 bool enable_inline_buffers,
                                 gm_gfx12_compute_args *out_args)
{
   if (!nir || !rad_info || !out_args)
      return false;

   *out_args = gm_gfx12_compute_args{};

   const bool compact_inline =
       gm_mesa_opt_env_enabled("GARNET_COMPACT_INLINE_SLOTS", "GARNET_NO_COMPACT_INLINE_SLOTS");
   uint32_t used_buf_mask = 0;
   bool uses_stage_table = false;
   bool uses_tier2_heap = false;
   bool uses_tg_size = false;

   auto record_buffer_handle = [&](nir_def *handle) {
      uint32_t desc_set = 0;
      nir_def *slot = nullptr;
      if (!decode_vulkan_res_index(handle, desc_set, slot))
         return;
      if (desc_set == 0u && nir_src_is_const(nir_src_for_ssa(slot))) {
         const uint32_t s = nir_src_as_uint(nir_src_for_ssa(slot));
         const uint32_t max_slot =
             compact_inline ? gm::air::kGmStageTableSlot : kGmGfx12MaxInlineBuffers;
         if (s < max_slot && enable_inline_buffers) {
            used_buf_mask |= (1u << s);
            return;
         }
      }
      uses_stage_table = true;
   };

   /* Buffers are still SSBO/UBO accesses here, so a global access is a pointer the caller
    * cannot see in the binding table. */
   out_args->reads_memory_pointers = false;
   out_args->writes_memory_pointers = false;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               for (unsigned i = 0; i < tex->num_srcs; ++i) {
                  if (tex->src[i].src_type == nir_tex_src_texture_handle ||
                      tex->src[i].src_type == nir_tex_src_sampler_handle) {
                     uint32_t ds = 0;
                     nir_def *slot = nullptr;
                     if (decode_vulkan_res_index(tex->src[i].src.ssa, ds, slot)) {
                        if (ds >= 2u)
                           uses_tier2_heap = out_args->reads_memory_pointers = true;
                        else
                           uses_stage_table = true;
                     }
                  }
               }
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_ssbo:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_ssbo_atomic:
            case nir_intrinsic_ssbo_atomic_swap:
            case nir_intrinsic_load_vulkan_descriptor:
               record_buffer_handle(intr->src[0].ssa);
               break;
            case nir_intrinsic_store_ssbo:
               record_buffer_handle(intr->src[1].ssa);
               break;
            case nir_intrinsic_get_ssbo_size:
            case nir_intrinsic_load_num_workgroups:
               uses_stage_table = true;
               break;
            case nir_intrinsic_bindless_image_load:
            case nir_intrinsic_bindless_image_sparse_load:
            case nir_intrinsic_bindless_image_store:
            case nir_intrinsic_bindless_image_size:
            case nir_intrinsic_bindless_image_samples:
            case nir_intrinsic_bindless_image_atomic:
            case nir_intrinsic_bindless_image_atomic_swap: {
               uint32_t ds = 0;
               nir_def *slot = nullptr;
               if (decode_vulkan_res_index(intr->src[0].ssa, ds, slot)) {
                  if (ds >= 2u) {
                     uses_tier2_heap = out_args->reads_memory_pointers = true;
                     if (intr->intrinsic == nir_intrinsic_bindless_image_store ||
                         intr->intrinsic == nir_intrinsic_bindless_image_atomic ||
                         intr->intrinsic == nir_intrinsic_bindless_image_atomic_swap)
                        out_args->writes_memory_pointers = true;
                  } else {
                     uses_stage_table = true;
                  }
               }
               break;
            }
            case nir_intrinsic_store_global:
            case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_swap:
               out_args->writes_memory_pointers = true;
               FALLTHROUGH;
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
               out_args->reads_memory_pointers = true;
               break;
            case nir_intrinsic_load_num_subgroups:
               uses_tg_size = true;
               break;
            default:
               break;
            }
         }
      }
   }

   /* s[0:1]: Stage Binding Table 64-bit GPU VA (always reserved) */
   ac_add_arg(&out_args->ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out_args->stage_table_va);
   /* s[2:3]: Tier-2 Global Resource Heap 48-bit GPU VA + packed 16-bit heap count */
   ac_add_arg(&out_args->ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out_args->tier2_heap_va);

   /* s[4:15]: Up to 6 inline 64-bit buffer VAs compacted from lowest used slots (0..30) */
   uint8_t n_inline = 0;
   for (uint32_t s = 0; s < gm::air::kGmStageTableSlot; ++s) {
      if ((used_buf_mask & (1u << s)) == 0u)
         continue;
      if (n_inline < kGmGfx12MaxInlineBuffers) {
         ac_add_arg(&out_args->ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR,
                    &out_args->inline_buffer_vas[n_inline]);
         out_args->inline_buffer_slots[n_inline] = static_cast<uint8_t>(s);
         out_args->inline_buffer_mask |= (1u << s);
         ++n_inline;
      } else {
         uses_stage_table = true;
      }
   }
   out_args->num_inline_buffers = n_inline;
   out_args->num_user_sgprs = static_cast<uint8_t>(4u + 2u * n_inline);
   out_args->uses_stage_table = uses_stage_table;
   out_args->uses_tier2_heap = uses_tier2_heap;

   /* GFX12 supplies workgroup IDs in read-only TTMP9/TTMP7 without consuming SGPRs. */
   if (rad_info->gfx_level >= GFX12) {
      out_args->ac.workgroup_ids[0].used = true;
      out_args->ac.workgroup_ids[1].used = true;
      out_args->ac.workgroup_ids[2].used = true;
   } else {
      ac_add_arg(&out_args->ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out_args->ac.workgroup_ids[0]);
      ac_add_arg(&out_args->ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out_args->ac.workgroup_ids[1]);
      ac_add_arg(&out_args->ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out_args->ac.workgroup_ids[2]);
   }

   if (uses_tg_size) {
      ac_add_arg(&out_args->ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out_args->ac.tg_size);
      out_args->uses_tg_size_sgpr = true;
   }

   if (rad_info->compiler_info.local_invocation_ids_packed) {
      ac_add_arg(&out_args->ac, AC_ARG_VGPR, 1, AC_ARG_VALUE,
                 &out_args->ac.local_invocation_ids_packed);
   } else {
      ac_add_arg(&out_args->ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out_args->ac.local_invocation_id_x);
      ac_add_arg(&out_args->ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out_args->ac.local_invocation_id_y);
      ac_add_arg(&out_args->ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out_args->ac.local_invocation_id_z);
   }

   return true;
}

/*
 * A sample in a one-ID-at-a-time loop runs with part of its quad switched off, so an implicit LOD
 * would come from stale neighbours. Take the derivatives before the loop instead.
 */
static bool
make_derivatives_explicit(nir_tex_instr *tex)
{
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb)
      return false;
   nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
   if (!coord || nir_get_tex_src(tex, nir_tex_src_ddx))
      return false;
   nir_builder b = nir_builder_at(nir_before_instr(&tex->instr));
   const unsigned comps = tex->coord_components - (tex->is_array ? 1u : 0u);
   coord = nir_trim_vector(&b, coord, comps);
   nir_def *dx = nir_ddx(&b, coord), *dy = nir_ddy(&b, coord);
   if (nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias)) {
      nir_def *scale = nir_fexp2(&b, nir_f2fN(&b, bias, coord->bit_size));
      dx = nir_fmul(&b, dx, scale);
      dy = nir_fmul(&b, dy, scale);
   }
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, dx);
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, dy);
   tex->op = nir_texop_txd;
   return true;
}

/*
 * Tier-2 resource IDs come from memory, so lanes of one wave may name different descriptors, while
 * the image instructions take one descriptor per wave. Wrap every such access in a loop that runs
 * once per distinct ID. The loop compares the 32-bit ID instead of the loaded descriptor.
 */
static void
lower_divergent_descriptor_slots(nir_shader *nir)
{
   auto dynamic_slot = [](nir_def *handle, uint32_t &set) -> nir_def * {
      nir_def *slot = nullptr;
      if (!decode_vulkan_res_index(handle, set, slot) || nir_src_is_const(nir_src_for_ssa(slot)))
         return nullptr;
      return slot;
   };
   auto is_image_access = [](nir_intrinsic_op op) {
      return op == nir_intrinsic_bindless_image_load || op == nir_intrinsic_bindless_image_sparse_load ||
             op == nir_intrinsic_bindless_image_store ||
             op == nir_intrinsic_bindless_image_size || op == nir_intrinsic_bindless_image_samples ||
             op == nir_intrinsic_bindless_image_atomic ||
             op == nir_intrinsic_bindless_image_atomic_swap;
   };
   auto is_handle = [](nir_tex_src_type t) {
      return t == nir_tex_src_texture_handle || t == nir_tex_src_sampler_handle;
   };

   bool any = false;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            uint32_t set = 0;
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               for (unsigned i = 0; i < tex->num_srcs; ++i)
                  any |= is_handle(tex->src[i].src_type) && dynamic_slot(tex->src[i].src.ssa, set);
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               any |= is_image_access(intr->intrinsic) && dynamic_slot(intr->src[0].ssa, set);
            }
         }
      }
   }
   if (!any)
      return;

   NIR_PASS(_, nir, nir_convert_to_lcssa, true, true);
   nir_divergence_analysis(nir);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      std::vector<nir_tex_instr *> split;
      nir_foreach_function_impl (impl, nir) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               for (unsigned i = 0; i < tex->num_srcs; ++i) {
                  uint32_t set = 0;
                  nir_def *slot = is_handle(tex->src[i].src_type)
                                     ? dynamic_slot(tex->src[i].src.ssa, set) : nullptr;
                  if (slot && slot->divergent) {
                     split.push_back(tex);
                     break;
                  }
               }
            }
         }
      }
      bool changed = false;
      for (nir_tex_instr *tex : split)
         changed |= make_derivatives_explicit(tex);
      if (changed) {
         nir_foreach_function_impl (impl, nir)
            nir_progress(true, impl, nir_metadata_control_flow);
         nir_lower_tex_options tex_opts = {};
         tex_opts.lower_txd_cube_map = true;
         NIR_PASS(_, nir, nir_lower_tex, &tex_opts);
         NIR_PASS(_, nir, nir_convert_to_lcssa, true, true);
         nir_divergence_analysis(nir);
      }
   }

   /* Expose the bare slot to the loop pass, and remember which descriptor set it indexes. */
   struct slot_use {
      nir_src *src;
      uint32_t set;
   };
   std::vector<slot_use> uses;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            uint32_t set = 0;
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               for (unsigned i = 0; i < tex->num_srcs; ++i) {
                  if (!is_handle(tex->src[i].src_type))
                     continue;
                  nir_def *slot = dynamic_slot(tex->src[i].src.ssa, set);
                  if (!slot || !slot->divergent)
                     continue;
                  if (tex->src[i].src_type == nir_tex_src_texture_handle)
                     tex->texture_non_uniform = true;
                  else
                     tex->sampler_non_uniform = true;
                  nir_src_rewrite(&tex->src[i].src, slot);
                  uses.push_back({&tex->src[i].src, set});
               }
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               nir_def *slot = is_image_access(intr->intrinsic) ? dynamic_slot(intr->src[0].ssa, set)
                                                                : nullptr;
               if (!slot || !slot->divergent)
                  continue;
               nir_intrinsic_set_access(intr, static_cast<enum gl_access_qualifier>(
                                                  nir_intrinsic_access(intr) | ACCESS_NON_UNIFORM));
               nir_src_rewrite(&intr->src[0], slot);
               uses.push_back({&intr->src[0], set});
            }
         }
      }
   }

   if (!uses.empty()) {
      nir_lower_non_uniform_access_options options = {};
      options.types = static_cast<enum nir_lower_non_uniform_access_type>(
          nir_lower_non_uniform_texture_access | nir_lower_non_uniform_texture_query |
          nir_lower_non_uniform_image_access | nir_lower_non_uniform_image_query);
      NIR_PASS(_, nir, nir_lower_non_uniform_access, &options);

      for (const slot_use &use : uses) {
         nir_builder b = nir_builder_at(nir_before_instr(nir_src_use_instr(use.src)));
         struct _nir_vulkan_resource_index_indices idx = {};
         idx.desc_set = use.set;
         nir_src_rewrite(use.src,
                         _nir_build_vulkan_resource_index(&b, 1, 32, use.src->ssa, idx));
      }
   }
   NIR_PASS(_, nir, nir_opt_remove_phis);
}

bool
gm_mesa_lower_stage_table_descriptors_ex(nir_shader *nir,
                                         const gm_gfx12_compute_args *gargs,
                                         uint32_t tier2_desc_heap_count)
{
   if (!nir || !gargs || !gargs->stage_table_va.used)
      return false;

   const struct ac_shader_args *args = &gargs->ac;
   const struct ac_arg stage_table_va_arg = gargs->stage_table_va;

   /* Cube gradients have no hardware form; this turns them into an explicit LOD. */
   nir_lower_tex_options tex_opts = {};
   tex_opts.lower_txd_cube_map = true;
   NIR_PASS(_, nir, nir_lower_tex, &tex_opts);

   lower_divergent_descriptor_slots(nir);

   constexpr uint32_t kStageTableSlot = 31u;
   /* Stage Binding Table layout (byte offsets relative to stage_table_va):
    *   [0..255]      : 32 x 8B buffer VAs (slot 0..30; slot 31 is table self)
    *   [256..431]    : internal metadata (dyn TG offsets, imageblock, grid_dims [400],
    *                   tier2_heap_count [412], num_work_groups [416])
    *   [512..1023]   : buffer byte lengths (slot * 4)
    *   [1024..5119]  : 128 x 32B T# / V# image descriptors (tex slot = 32 + idx)
    *   [5120..5631]  : 32 x 16B S# sampler descriptors (direct 160..175, inline 176..191)
    *   [7168..7231]  : sample positions, [7424..7679] : color targets read by the fragment stage (slot 192..199)
    *   [6144..]      : Tier-1 argbuf descriptors (slot * 32 / slot * 16)
    */
   constexpr uint32_t kBufLenBase = 512u;
   constexpr uint32_t kTexDescBase = 1024u;
   constexpr uint32_t kSamplerDescBase = 5120u;
   constexpr uint32_t kExtDescBase = 6144u;
   constexpr uint32_t kTexSlotBase = 32u;
   constexpr uint32_t kSamplerSlotBase = 160u;
   constexpr uint32_t kSqRsrcImg2dArray = 13u; /* SQ_RSRC_IMG_2D_ARRAY, resource type field [127:124] */

   bool progress = false;

   auto load_stage_va = [&](nir_builder &b) -> nir_def * {
      return nir_pack_64_2x32(&b, ac_nir_load_arg(&b, args, stage_table_va_arg));
   };

   auto find_inline_buf_arg = [&](uint32_t slot, struct ac_arg &out_arg) -> bool {
      if (slot >= kStageTableSlot || (gargs->inline_buffer_mask & (1u << slot)) == 0u)
         return false;
      for (uint8_t i = 0; i < gargs->num_inline_buffers; ++i) {
         if (gargs->inline_buffer_slots[i] == slot && gargs->inline_buffer_vas[i].used) {
            out_arg = gargs->inline_buffer_vas[i];
            return true;
         }
      }
      return false;
   };

   auto load_buffer_va = [&](nir_builder &b, uint32_t desc_set, nir_def *slot) -> nir_def * {
      if (desc_set == 0u && nir_src_is_const(nir_src_for_ssa(slot))) {
         const uint32_t s = nir_src_as_uint(nir_src_for_ssa(slot));
         if (s == kStageTableSlot)
            return load_stage_va(b);
         struct ac_arg inline_arg = {};
         if (find_inline_buf_arg(s, inline_arg))
            return nir_pack_64_2x32(&b, ac_nir_load_arg(&b, args, inline_arg));
      } else if (desc_set <= 1u && nir_src_is_const(nir_src_for_ssa(slot)) &&
                 nir_src_as_uint(nir_src_for_ssa(slot)) == kStageTableSlot) {
         return load_stage_va(b);
      }
      nir_def *stage_va = load_stage_va(b);
      nir_def *slot_byte_off = nir_u2u64(&b, nir_ishl_imm(&b, slot, 3));
      nir_def *entry_addr = nir_iadd(&b, stage_va, slot_byte_off);
      /* A run-time slot may differ between threads: leave the choice of a scalar load to
       * ac_nir_flag_smem_for_loads, which checks that the address is uniform. */
      const auto tbl_access = static_cast<enum gl_access_qualifier>(
          ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
          (nir_src_is_const(nir_src_for_ssa(slot)) ? ACCESS_SMEM_AMD : 0));
      nir_def *va_pair = nir_load_global(
          &b, 2, 32, entry_addr, .access = tbl_access, .align_mul = 8);
      return nir_pack_64_2x32(&b, va_pair);
   };

   /* Pre-check if Tier-2 heap is used in this shader so we hoist heap VA + max_id once. */
   bool shader_uses_tier2 = false;
   if (gargs->tier2_heap_va.used) {
      nir_foreach_function_impl (impl, nir) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type == nir_instr_type_tex) {
                  nir_tex_instr *tex = nir_instr_as_tex(instr);
                  for (unsigned i = 0; i < tex->num_srcs; ++i) {
                     if (tex->src[i].src_type == nir_tex_src_texture_handle ||
                         tex->src[i].src_type == nir_tex_src_sampler_handle) {
                        uint32_t ds = 0;
                        nir_def *slot = nullptr;
                        if (decode_vulkan_res_index(tex->src[i].src.ssa, ds, slot) && ds >= 2u)
                           shader_uses_tier2 = true;
                     }
                  }
               } else if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_bindless_image_load ||
                      intr->intrinsic == nir_intrinsic_bindless_image_sparse_load ||
                      intr->intrinsic == nir_intrinsic_bindless_image_store ||
                      intr->intrinsic == nir_intrinsic_bindless_image_size ||
                      intr->intrinsic == nir_intrinsic_bindless_image_samples ||
                      intr->intrinsic == nir_intrinsic_bindless_image_atomic ||
                      intr->intrinsic == nir_intrinsic_bindless_image_atomic_swap) {
                     uint32_t ds = 0;
                     nir_def *slot = nullptr;
                     if (decode_vulkan_res_index(intr->src[0].ssa, ds, slot) && ds >= 2u)
                        shader_uses_tier2 = true;
                  }
               }
            }
         }
      }
   }

   nir_foreach_function_impl (impl, nir) {
      nir_def *tier2_heap_va = nullptr;
      nir_def *tier2_max_id = nullptr;
      if (shader_uses_tier2 && gargs->tier2_heap_va.used) {
         nir_builder top_b = nir_builder_at(nir_before_impl(impl));
         nir_def *raw = ac_nir_load_arg(&top_b, args, gargs->tier2_heap_va);
         nir_def *lo = nir_channel(&top_b, raw, 0);
         nir_def *hi_packed = nir_channel(&top_b, raw, 1);
         nir_def *hi = nir_iand_imm(&top_b, hi_packed, 0xFFFFu);
         tier2_heap_va = nir_pack_64_2x32(&top_b, nir_vec2(&top_b, lo, hi));
         if (tier2_desc_heap_count > 0u) {
            tier2_max_id = nir_imm_int(&top_b, static_cast<int>(tier2_desc_heap_count - 1u));
         } else {
            /* s3[31:16] counts blocks of kGmTier2HeapCountUnit descriptors. */
            nir_def *packed_cnt = nir_imul_imm(&top_b, nir_ushr_imm(&top_b, hi_packed, 16),
                                               kGmTier2HeapCountUnit);
            nir_if *cnt_if = nir_push_if(&top_b, nir_ine_imm(&top_b, packed_cnt, 0));
            nir_def *max_inline = nir_iadd_imm(&top_b, packed_cnt, -1);
            nir_push_else(&top_b, cnt_if);
            nir_def *cnt_addr = nir_iadd_imm(&top_b, load_stage_va(top_b),
                                             kGmStageTableTier2HeapCountOffset);
            const auto cnt_acc = static_cast<enum gl_access_qualifier>(
                ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
            nir_def *tbl_cnt = nir_load_global(&top_b, 1, 32, cnt_addr,
                                               .access = cnt_acc, .align_mul = 4);
            nir_def *max_tbl = nir_iadd_imm(&top_b, nir_umax(&top_b, tbl_cnt, nir_imm_int(&top_b, 1)), -1);
            nir_pop_if(&top_b, cnt_if);
            tier2_max_id = nir_if_phi(&top_b, max_inline, max_tbl);
         }
         nir_progress(true, impl, nir_metadata_none);
      }

      auto load_image_desc = [&](nir_builder &b, uint32_t desc_set, nir_def *slot,
                                 bool is_buf_tex) -> nir_def * {
         const unsigned comps = is_buf_tex ? 4u : 8u;
         if (desc_set >= 2u && tier2_heap_va && tier2_max_id) {
            nir_def *clamped = nir_umin(&b, slot, tier2_max_id);
            nir_def *addr = nir_iadd(&b, tier2_heap_va, nir_u2u64(&b, nir_ishl_imm(&b, clamped, 5)));
            /* Omit ACCESS_NON_WRITEABLE/ACCESS_CAN_REORDER so ac_nir_flag_smem_for_loads
             * keeps Tier-2 heap loads on VMEM rather than promoting them to K$ s_load. */
            return nir_load_global(&b, comps, 32, addr,
                                   .access = static_cast<enum gl_access_qualifier>(0),
                                   .align_mul = is_buf_tex ? 16u : 32u);
         }
         nir_def *stage_va = load_stage_va(b);
         nir_def *byte_off = nullptr;
         if (desc_set >= 2u) {
            byte_off = nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 5), kExtDescBase);
         } else if (nir_src_is_const(nir_src_for_ssa(slot))) {
            uint32_t s = nir_src_as_uint(nir_src_for_ssa(slot));
            uint32_t off = (s >= kTexSlotBase && s < kSamplerSlotBase)
                               ? (kTexDescBase + (s - kTexSlotBase) * 32u)
                           : (s >= gm::air::kGmFbFetchSlotBase && s < gm::air::kGmFbFetchSlotBase + 8u)
                               ? (gm::air::kGmStageTableColorFetchBase + (s - gm::air::kGmFbFetchSlotBase) * 32u)
                               : (kExtDescBase + s * 32u);
            if (off + 32u > gm::air::kGmStageTableAllocBytes)
               return nir_imm_zero(&b, comps, 32); /* a null descriptor, never memory past the table */
            byte_off = nir_imm_int(&b, off);
         } else {
            /* Texture array element chosen at run time: same table area as a constant slot. */
            nir_def *s = nir_umin(&b, nir_iadd_imm(&b, slot, -static_cast<int64_t>(kTexSlotBase)),
                                  nir_imm_int(&b, kSamplerSlotBase - kTexSlotBase - 1u));
            byte_off = nir_iadd_imm(&b, nir_ishl_imm(&b, s, 5), kTexDescBase);
         }
         nir_def *addr = nir_iadd(&b, stage_va, nir_u2u64(&b, byte_off));
         const auto desc_access = static_cast<enum gl_access_qualifier>(
             ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
         return nir_load_global(&b, comps, 32, addr, .access = desc_access,
                                .align_mul = is_buf_tex ? 16u : 32u);
      };

      auto load_sampler_desc = [&](nir_builder &b, uint32_t desc_set, nir_def *slot) -> nir_def * {
         if (desc_set >= 2u && tier2_heap_va && tier2_max_id) {
            nir_def *clamped = nir_umin(&b, slot, tier2_max_id);
            /* Unified 32B descriptor slot stride in Tier-2 Global Resource Heap (VMEM coherent). */
            nir_def *addr = nir_iadd(&b, tier2_heap_va, nir_u2u64(&b, nir_ishl_imm(&b, clamped, 5)));
            return nir_load_global(&b, 4, 32, addr,
                                   .access = static_cast<enum gl_access_qualifier>(0),
                                   .align_mul = 16u);
         }
         nir_def *stage_va = load_stage_va(b);
         nir_def *byte_off = nullptr;
         if (desc_set >= 2u) {
            byte_off = nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 4), kExtDescBase);
         } else if (nir_src_is_const(nir_src_for_ssa(slot))) {
            uint32_t s = nir_src_as_uint(nir_src_for_ssa(slot));
            uint32_t off = (s >= kSamplerSlotBase && s < kSamplerSlotBase + 32u)
                               ? (kSamplerDescBase + (s - kSamplerSlotBase) * 16u)
                               : (kExtDescBase + s * 16u);
            byte_off = nir_imm_int(&b, off);
         } else {
            nir_def *s = nir_umin(&b, nir_iadd_imm(&b, slot, -static_cast<int64_t>(kSamplerSlotBase)),
                                  nir_imm_int(&b, 31));
            byte_off = nir_iadd_imm(&b, nir_ishl_imm(&b, s, 4), kSamplerDescBase);
         }
         nir_def *addr = nir_iadd(&b, stage_va, nir_u2u64(&b, byte_off));
         const auto desc_access = static_cast<enum gl_access_qualifier>(
             ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
         return nir_load_global(&b, 4, 32, addr, .access = desc_access, .align_mul = 16u);
      };

      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               const bool is_buf_tex = (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF);
               for (unsigned i = 0; i < tex->num_srcs; ++i) {
                  if (tex->src[i].src_type == nir_tex_src_texture_handle) {
                     uint32_t desc_set = 0;
                     nir_def *slot = nullptr;
                     if (decode_vulkan_res_index(tex->src[i].src.ssa, desc_set, slot)) {
                        b.cursor = nir_before_instr(instr);
                        nir_def *desc = load_image_desc(b, desc_set, slot, is_buf_tex);
                        nir_src_rewrite(&tex->src[i].src, desc);
                        progress = true;
                     }
                  } else if (tex->src[i].src_type == nir_tex_src_sampler_handle) {
                     uint32_t desc_set = 0;
                     nir_def *slot = nullptr;
                     if (decode_vulkan_res_index(tex->src[i].src.ssa, desc_set, slot)) {
                        b.cursor = nir_before_instr(instr);
                        nir_def *desc = load_sampler_desc(b, desc_set, slot);
                        nir_src_rewrite(&tex->src[i].src, desc);
                        progress = true;
                     }
                  }
               }
               continue;
            }

            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const nir_intrinsic_op op = intr->intrinsic;

            if (op == nir_intrinsic_load_num_workgroups && !args->num_work_groups.used) {
               b.cursor = nir_before_instr(instr);
               nir_def *nwg_addr = nir_iadd_imm(&b, load_stage_va(b),
                                                kGmStageTableNumWorkgroupsOffset);
               const auto tbl_access = static_cast<enum gl_access_qualifier>(
                   ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
               nir_def *nwg = nir_load_global(&b, 3, 32, nwg_addr,
                                              .access = tbl_access, .align_mul = 4);
               nir_def_rewrite_uses(&intr->def, nwg);
               nir_instr_remove(instr);
               progress = true;
               continue;
            }

            if (op == nir_intrinsic_bindless_image_load ||
                op == nir_intrinsic_bindless_image_sparse_load ||
                op == nir_intrinsic_bindless_image_store ||
                op == nir_intrinsic_bindless_image_size ||
                op == nir_intrinsic_bindless_image_samples ||
                op == nir_intrinsic_bindless_image_atomic ||
                op == nir_intrinsic_bindless_image_atomic_swap) {
               uint32_t desc_set = 0;
               nir_def *slot = nullptr;
               if (decode_vulkan_res_index(intr->src[0].ssa, desc_set, slot)) {
                  const bool is_buf_tex =
                      (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF);
                  b.cursor = nir_before_instr(instr);
                  nir_def *desc = load_image_desc(b, desc_set, slot, is_buf_tex);
                  if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_CUBE) {
                     /* Image loads and stores address cube faces as array layers, so the
                      * descriptor type must be 2D array. Sampling still needs type cube. */
                     nir_def *w3 = nir_iand_imm(&b, nir_channel(&b, desc, 3), 0x0FFFFFFFu);
                     desc = nir_vector_insert_imm(
                         &b, desc, nir_ior_imm(&b, w3, kSqRsrcImg2dArray << 28), 3);
                  }
                  nir_src_rewrite(&intr->src[0], desc);
                  progress = true;
               }
               continue;
            }

            if (op == nir_intrinsic_load_vulkan_descriptor) {
               uint32_t desc_set = 0;
               nir_def *slot = nullptr;
               if (!decode_vulkan_res_index(intr->src[0].ssa, desc_set, slot))
                  continue;
               b.cursor = nir_before_instr(instr);
               nir_def *base_va = load_buffer_va(b, desc_set, slot);
               nir_def_rewrite_uses(&intr->def, base_va);
               nir_instr_remove(instr);
               progress = true;
               continue;
            }

            if (op == nir_intrinsic_get_ssbo_size) {
               uint32_t desc_set = 0;
               nir_def *slot = nullptr;
               if (!decode_vulkan_res_index(intr->src[0].ssa, desc_set, slot))
                  continue;
               b.cursor = nir_before_instr(instr);
               nir_def *stage_va = load_stage_va(b);
               nir_def *len_off = nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 2), kBufLenBase);
               nir_def *addr = nir_iadd(&b, stage_va, nir_u2u64(&b, len_off));
               const auto tbl_access = static_cast<enum gl_access_qualifier>(
                   ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
               nir_def *len = nir_load_global(&b, 1, 32, addr, .access = tbl_access, .align_mul = 4);
               nir_def_rewrite_uses(&intr->def, len);
               nir_instr_remove(instr);
               progress = true;
               continue;
            }

            if (op == nir_intrinsic_ssbo_atomic || op == nir_intrinsic_ssbo_atomic_swap) {
               uint32_t desc_set = 0;
               nir_def *slot = nullptr;
               if (!decode_vulkan_res_index(intr->src[0].ssa, desc_set, slot))
                  continue;
               b.cursor = nir_before_instr(instr);
               nir_def *base_va = load_buffer_va(b, desc_set, slot);
               nir_def *byte_off = intr->src[1].ssa;
               nir_def *off64 = (byte_off->bit_size == 64) ? byte_off : nir_u2u64(&b, byte_off);
               nir_def *addr = nir_iadd(&b, base_va, off64);
               nir_def *res = nullptr;
               if (op == nir_intrinsic_ssbo_atomic) {
                  res = nir_global_atomic(&b, intr->def.bit_size, addr, intr->src[2].ssa,
                                          .atomic_op = nir_intrinsic_atomic_op(intr));
               } else {
                  res = nir_global_atomic_swap(&b, intr->def.bit_size, addr,
                                               intr->src[2].ssa, intr->src[3].ssa,
                                               .atomic_op = nir_intrinsic_atomic_op(intr));
               }
               nir_def_rewrite_uses(&intr->def, res);
               nir_instr_remove(instr);
               progress = true;
               continue;
            }

            const bool is_load_ssbo = (op == nir_intrinsic_load_ssbo);
            const bool is_store_ssbo = (op == nir_intrinsic_store_ssbo);
            const bool is_load_ubo = (op == nir_intrinsic_load_ubo);
            if (!is_load_ssbo && !is_store_ssbo && !is_load_ubo)
               continue;

            nir_def *handle = is_store_ssbo ? intr->src[1].ssa : intr->src[0].ssa;
            nir_def *byte_off = is_store_ssbo ? intr->src[2].ssa : intr->src[1].ssa;
            uint32_t desc_set = 0;
            nir_def *slot = nullptr;
            if (!byte_off || !decode_vulkan_res_index(handle, desc_set, slot))
               continue;

            b.cursor = nir_before_instr(instr);
            nir_def *base_va = load_buffer_va(b, desc_set, slot);
            nir_def *off64 = (byte_off->bit_size == 64) ? byte_off : nir_u2u64(&b, byte_off);
            nir_def *addr = nir_iadd(&b, base_va, off64);

            unsigned align_mul = nir_intrinsic_align_mul(intr);
            unsigned align_off = nir_intrinsic_align_offset(intr);
            if (is_store_ssbo) {
               nir_def *val = intr->src[0].ssa;
               if (align_mul == 0)
                  align_mul = val->bit_size / 8u;
               align_off = (align_mul > 0) ? (align_off % align_mul) : 0u;
               nir_store_global(&b, val, addr,
                                .write_mask = nir_intrinsic_write_mask(intr),
                                .access = nir_intrinsic_access(intr),
                                .align_mul = align_mul,
                                .align_offset = align_off);
            } else {
               if (align_mul == 0)
                  align_mul = intr->def.bit_size / 8u;
               align_off = (align_mul > 0) ? (align_off % align_mul) : 0u;
               enum gl_access_qualifier acc = nir_intrinsic_access(intr);
               if (is_load_ubo) {
                  /* Not ACCESS_SMEM_AMD: with an offset that differs between threads, a scalar
                   * load returns the first thread's value to all of them. */
                  acc = static_cast<enum gl_access_qualifier>(
                      acc | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
               } else if (!(acc & ACCESS_CAN_REORDER)) {
                  /* ac_nir_flag_smem_for_loads promotes any uniform ACCESS_NON_WRITEABLE
                   * load to K$ s_load; clear it on device SSBO loads to preserve K$ coherence. */
                  acc = static_cast<enum gl_access_qualifier>(
                      acc & ~(ACCESS_NON_WRITEABLE | ACCESS_SMEM_AMD));
               }
               nir_def *loaded = nir_load_global(
                   &b, intr->def.num_components, intr->def.bit_size, addr,
                   .access = acc, .align_mul = align_mul, .align_offset = align_off);
               nir_def_rewrite_uses(&intr->def, loaded);
            }

            nir_instr_remove(instr);
            progress = true;
         }
      }
   }

   if (progress) {
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_constant_folding);
   }
   return progress;
}

bool
gm_mesa_lower_stage_table_descriptors(nir_shader *nir,
                                      const struct ac_shader_args *args,
                                      struct ac_arg stage_table_va_arg)
{
   if (!nir || !args || !stage_table_va_arg.used)
      return false;
   gm_gfx12_compute_args compat;
   compat.ac = *args;
   compat.stage_table_va = stage_table_va_arg;
   return gm_mesa_lower_stage_table_descriptors_ex(nir, &compat, 0u);
}

void
gm_mesa_resolve_descriptor_ops(nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            nir_def *query = nullptr;
            nir_def *desc = nullptr;
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->op != nir_texop_descriptor_amd &&
                   tex->op != nir_texop_sampler_descriptor_amd)
                  continue;
               const int idx = nir_tex_instr_src_index(
                   tex, tex->op == nir_texop_sampler_descriptor_amd ? nir_tex_src_sampler_handle
                                                                    : nir_tex_src_texture_handle);
               if (idx < 0)
                  continue;
               query = &tex->def;
               desc = tex->src[idx].src.ssa;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_bindless_image_descriptor_amd)
                  continue;
               query = &intr->def;
               desc = intr->src[0].ssa;
            }
            if (!query || desc->num_components < query->num_components)
               continue;
            if (desc->num_components != query->num_components) {
               b.cursor = nir_before_instr(instr);
               desc = nir_trim_vector(&b, desc, query->num_components);
            }
            nir_def_rewrite_uses(query, desc);
            nir_instr_remove(instr);
         }
      }
   }
}
