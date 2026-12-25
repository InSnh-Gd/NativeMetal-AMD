/*
 * Copyright (c) 2026 Garnet Contributors
 * SPDX-License-Identifier: MIT
 */
#include "gm_mesa_aco_internal.h"

using namespace gm::aco_detail;


bool
gm_mesa_init_gfx12_target(enum radeon_family family,
                          struct radeon_info *out_rad_info,
                          nir_shader_compiler_options *out_nir_opts)
{
   if (!out_rad_info || !out_nir_opts)
      return false;
   if (family != CHIP_GFX1200 && family != CHIP_GFX1201)
      return false;

   static std::once_flag glsl_once;
   std::call_once(glsl_once, []() { glsl_type_singleton_init_or_ref(); });

   std::memset(out_rad_info, 0, sizeof(*out_rad_info));
   out_rad_info->gfx_level = GFX12;
   out_rad_info->family = family;
   ac_fill_compiler_info(out_rad_info, nullptr, false);

   std::memset(out_nir_opts, 0, sizeof(*out_nir_opts));
   ac_nir_set_options(&out_rad_info->compiler_info, false, out_nir_opts);
   /* Match RADV GFX12 NIR options (radv_shader.c:74-79): loop unroll limits,
    * FP64 transcendental lowering, separate frag_coord channels, and varying cost. */
   if (out_nir_opts->max_unroll_iterations < 32)
      out_nir_opts->max_unroll_iterations = 32;
   if (out_nir_opts->max_unroll_iterations_aggressive < 128)
      out_nir_opts->max_unroll_iterations_aggressive = 128;
   out_nir_opts->lower_doubles_options = static_cast<nir_lower_doubles_options>(
       nir_lower_drcp | nir_lower_dsqrt | nir_lower_drsq | nir_lower_ddiv);
   out_nir_opts->frag_coord_form = static_cast<decltype(out_nir_opts->frag_coord_form)>(
       nir_frag_coord_xy_z_w_separate | nir_frag_coord_use_w_rcp);
   out_nir_opts->varying_expression_max_cost = ac_nir_varying_expression_max_cost;
   return true;
}

gm_mesa_abi_snapshot
gm_mesa_get_abi_snapshot()
{
   gm_mesa_abi_snapshot s = {};
   s.abi_hash = GARNET_MESA_ABI_HASH;
   s.debug_validation_enabled = (GARNET_MESA_BUILD_DEBUG != 0);
   s.sizeof_nir_instr_type = sizeof(nir_instr_type);
   s.sizeof_nir_instr = sizeof(nir_instr);
   s.offsetof_nir_instr_type = offsetof(nir_instr, type);
   s.sizeof_nir_def = sizeof(nir_def);
   s.offsetof_nir_def_bit_size = offsetof(nir_def, bit_size);
   s.sizeof_nir_intrinsic_instr = sizeof(nir_intrinsic_instr);
   s.offsetof_nir_intrinsic_op = offsetof(nir_intrinsic_instr, intrinsic);
   s.sizeof_nir_alu_instr = sizeof(nir_alu_instr);
   s.offsetof_nir_alu_op = offsetof(nir_alu_instr, op);
   s.sizeof_nir_shader = sizeof(nir_shader);
   s.offsetof_nir_shader_info = offsetof(nir_shader, info);
   s.sizeof_glsl_type = sizeof(struct glsl_type);
   s.offsetof_glsl_type_cmat_desc = offsetof(struct glsl_type, cmat_desc);
   return s;
}

unsigned
gm_mesa_choose_compute_wave_size(nir_shader *nir,
                                 const struct radeon_info *rad_info,
                                 bool requires_simdgroup_32,
                                 bool gfx12_cs_divergent_wave32,
                                 bool gfx12_cs_private_stack_opt)
{
   const bool locked_wave32 = requires_simdgroup_32 ||
                              nir->info.cs.has_cooperative_matrix ||
                              (nir->info.min_subgroup_size == 32 &&
                               nir->info.max_subgroup_size == 32);
   if (locked_wave32) {
      /* Metal simdgroup/quadgroup/simdgroup_matrix contract: lock Wave32. */
      nir->info.min_subgroup_size = 32;
      nir->info.max_subgroup_size = 32;
      nir->info.api_subgroup_size = 32;
   } else {
      nir->info.min_subgroup_size = 32;
      nir->info.max_subgroup_size = 64;
      nir->info.api_subgroup_size = 0;
      if (const char *env = std::getenv("GARNET_CS_WAVE_SIZE")) {
         if (std::strcmp(env, "32") == 0) {
            nir->info.min_subgroup_size = 32;
            nir->info.max_subgroup_size = 32;
            nir->info.api_subgroup_size = 32;
         } else if (std::strcmp(env, "64") == 0) {
            nir->info.min_subgroup_size = 64;
            nir->info.max_subgroup_size = 64;
            nir->info.api_subgroup_size = 64;
         }
      }
   }

   bool allow_div_w32 =
       gfx12_cs_divergent_wave32 && !nir->info.internal &&
       gm_mesa_opt_env_enabled("GARNET_GFX12_CS_DIVERGENT_WAVE32",
                               "GARNET_NO_DIVERGENT_WAVE32");
   if (allow_div_w32) {
      /* Preserve default Wave64 ABI when the shader issues indirect calls (s_swappc_b64)
       * against Wave64 standalone callees unless Wave32 was explicitly requested. */
      nir_foreach_function_impl (impl, nir) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type == nir_instr_type_call &&
                   nir_instr_as_call(instr)->indirect_callee.ssa != nullptr) {
                  allow_div_w32 = false;
                  break;
               }
            }
            if (!allow_div_w32) break;
         }
         if (!allow_div_w32) break;
      }
   }

   ac_nir_subgroup_size_options wave_opts = {};
   wave_opts.ac = &rad_info->compiler_info;
   wave_opts.cs_wave_size = 64;
   wave_opts.ps_wave_size = 64;
   wave_opts.ge_wave_size = 64;
   wave_opts.rt_wave_size = 32;
   wave_opts.default_subgroup_size = 64;
   wave_opts.gfx12_cs_divergent_wave32 = allow_div_w32;
   wave_opts.gfx12_cs_private_stack_opt = gfx12_cs_private_stack_opt;

   return ac_nir_choose_subgroup_size(nir, &wave_opts);
}

void
gm_mesa_cleanup_air_nir(nir_shader *nir)
{
   if (!nir)
      return;
   NIR_PASS(_, nir, nir_lower_continue_constructs);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp | nir_var_shader_temp);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dead_cf);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp, nullptr);
}

bool
gm_mesa_is_partition_oblivious(const nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_COMPUTE)
      return false;
   if (nir->info.shared_size > 0 || nir->info.cs.has_cooperative_matrix ||
       nir->info.api_subgroup_size == 32 || nir->info.ray_queries > 0)
      return false;

   nir_foreach_variable_with_modes (var, nir, nir_var_mem_shared) {
      (void)var;
      return false;
   }

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_load_local_invocation_id:
            case nir_intrinsic_load_local_invocation_index:
            case nir_intrinsic_load_workgroup_id:
            case nir_intrinsic_load_workgroup_size:
            case nir_intrinsic_load_num_workgroups:
            case nir_intrinsic_barrier:
            case nir_intrinsic_load_shared:
            case nir_intrinsic_store_shared:
            case nir_intrinsic_shared_atomic:
            case nir_intrinsic_shared_atomic_swap:
            case nir_intrinsic_load_subgroup_size:
            case nir_intrinsic_load_subgroup_invocation:
            case nir_intrinsic_load_subgroup_id:
            case nir_intrinsic_load_num_subgroups:
            case nir_intrinsic_load_subgroup_eq_mask:
            case nir_intrinsic_load_subgroup_ge_mask:
            case nir_intrinsic_load_subgroup_gt_mask:
            case nir_intrinsic_load_subgroup_le_mask:
            case nir_intrinsic_load_subgroup_lt_mask:
            case nir_intrinsic_ballot:
            case nir_intrinsic_ballot_relaxed:
            case nir_intrinsic_vote_all:
            case nir_intrinsic_vote_any:
            case nir_intrinsic_vote_feq:
            case nir_intrinsic_vote_ieq:
            case nir_intrinsic_elect:
            case nir_intrinsic_first_invocation:
            case nir_intrinsic_last_invocation:
            case nir_intrinsic_read_first_invocation:
            case nir_intrinsic_read_invocation:
            case nir_intrinsic_shuffle:
            case nir_intrinsic_shuffle_xor:
            case nir_intrinsic_shuffle_up:
            case nir_intrinsic_shuffle_down:
            case nir_intrinsic_rotate:
            case nir_intrinsic_quad_broadcast:
            case nir_intrinsic_quad_swap_horizontal:
            case nir_intrinsic_quad_swap_vertical:
            case nir_intrinsic_quad_swap_diagonal:
            case nir_intrinsic_reduce:
            case nir_intrinsic_inclusive_scan:
            case nir_intrinsic_exclusive_scan:
            case nir_intrinsic_quad_vote_all:
            case nir_intrinsic_quad_vote_any:
            case nir_intrinsic_cmat_construct:
            case nir_intrinsic_cmat_load:
            case nir_intrinsic_cmat_store:
            case nir_intrinsic_cmat_muladd:
               return false;
            default:
               break;
            }
         }
      }
   }
   return true;
}

bool
gm_mesa_lower_partial_threadgroups(nir_shader *nir,
                                   const struct ac_shader_args *args,
                                   struct ac_arg stage_table_va_arg,
                                   bool *out_uses_grid_tiles,
                                   bool force_partition_observing)
{
   if (!nir || !args || !stage_table_va_arg.used || nir->info.stage != MESA_SHADER_COMPUTE)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   bool has_non_entry_impl = false;
   nir_foreach_function_impl (fn_impl, nir) {
      if (fn_impl != impl) {
         has_non_entry_impl = true;
         break;
      }
   }

   const bool oblivious = !force_partition_observing && gm_mesa_is_partition_oblivious(nir);
   if (out_uses_grid_tiles)
      *out_uses_grid_tiles = oblivious;

   if (oblivious && has_non_entry_impl)
      return false; /* callee rewrites are not tail-guarded here; reject fail-closed */

   auto load_grid_dims = [&](nir_builder &b) -> nir_def * {
      nir_def *stage_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, args, stage_table_va_arg));
      nir_def *grid_addr = nir_iadd_imm(&b, stage_va, kGmStageTableGridSizeOffset);
      const auto tbl_access = static_cast<enum gl_access_qualifier>(
          ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
      return nir_load_global(&b, 3, 32, grid_addr, .access = tbl_access, .align_mul = 4);
   };

   if (oblivious) {
      /*
       * Partition-oblivious compute kernel: lower to fixed [256, 1, 1] grid tiles,
       * reconstruct 3D (gx, gy, gz) from Stage Binding Table dispatch_grid_dims,
       * and early-return out-of-grid threads.
       */
      nir->info.workgroup_size[0] = 256;
      nir->info.workgroup_size[1] = 1;
      nir->info.workgroup_size[2] = 1;
      nir->info.workgroup_size_variable = false;

      nir_cf_list body_cf;
      nir_cf_extract(&body_cf, nir_before_impl(impl), nir_after_impl(impl));

      nir_builder b = nir_builder_at(nir_before_impl(impl));
      nir_def *grid_dims = load_grid_dims(b);
      nir_def *grid_x = nir_channel(&b, grid_dims, 0);
      nir_def *grid_y = nir_channel(&b, grid_dims, 1);
      nir_def *grid_z = nir_channel(&b, grid_dims, 2);

      nir_def *wg_x = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *lid_x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *linear_id = nir_iadd(&b, nir_ishl_imm(&b, wg_x, 8), lid_x);

      /* Scalar-uniform fast path avoids integer division on 1D dispatches. */
      nir_def *is_1d = nir_iand(&b, nir_ule_imm(&b, grid_y, 1), nir_ule_imm(&b, grid_z, 1));
      nir_if *dim_if = nir_push_if(&b, is_1d);
      nir_def *gid_1d = nir_vec3(&b, linear_id, nir_imm_int(&b, 0), nir_imm_int(&b, 0));
      nir_push_else(&b, dim_if);
      nir_def *safe_gx = nir_umax(&b, grid_x, nir_imm_int(&b, 1));
      nir_def *safe_gy = nir_umax(&b, grid_y, nir_imm_int(&b, 1));
      nir_def *gx_nd = nir_umod(&b, linear_id, safe_gx);
      nir_def *rem_nd = nir_udiv(&b, linear_id, safe_gx);
      nir_def *gy_nd = nir_umod(&b, rem_nd, safe_gy);
      nir_def *gz_nd = nir_udiv(&b, rem_nd, safe_gy);
      nir_def *gid_nd = nir_vec3(&b, gx_nd, gy_nd, gz_nd);
      nir_pop_if(&b, dim_if);
      nir_def *reconstructed_gid = nir_if_phi(&b, gid_1d, gid_nd);

      nir_def *gx = nir_channel(&b, reconstructed_gid, 0);
      nir_def *gy = nir_channel(&b, reconstructed_gid, 1);
      nir_def *gz = nir_channel(&b, reconstructed_gid, 2);
      nir_def *in_bounds = nir_iand(&b,
                                    nir_iand(&b, nir_ult(&b, gx, grid_x), nir_ult(&b, gy, grid_y)),
                                    nir_ult(&b, gz, grid_z));

      nir_if *guard_if = nir_push_if(&b, in_bounds);
      nir_cf_reinsert(&body_cf, nir_before_cf_list(&guard_if->then_list));
      nir_pop_if(&b, guard_if);

      /* Rewrite every load_global_invocation_id inside the guarded body. */
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global_invocation_id)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def *rep = reconstructed_gid;
            if (intr->def.bit_size == 64)
               rep = nir_u2u64(&b, rep);
            else if (intr->def.bit_size == 16)
               rep = nir_u2u16(&b, rep);
            if (intr->def.num_components < 3)
               rep = nir_trim_vector(&b, rep, intr->def.num_components);
            nir_def_rewrite_uses(&intr->def, rep);
            nir_instr_remove(instr);
         }
      }

      nir_progress(true, impl, nir_metadata_none);
      NIR_PASS(_, nir, nir_lower_returns);
      return true;
   }

   /*
    * Partition-observing compute kernel: preserve caller nominal workgroup size,
    * predicate global side-effects and device loads on active = (g < grid_dims),
    * keep threadgroup_barrier() uniform/convergent, and mask subgroup ops.
    */
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *grid_dims = load_grid_dims(b);
   nir_instr *grid_load_instr = nir_def_instr(grid_dims);

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *active = nir_iand(
       &b,
       nir_iand(&b, nir_ult(&b, nir_channel(&b, gid, 0), nir_channel(&b, grid_dims, 0)),
                nir_ult(&b, nir_channel(&b, gid, 1), nir_channel(&b, grid_dims, 1))),
       nir_ult(&b, nir_channel(&b, gid, 2), nir_channel(&b, grid_dims, 2)));

   std::vector<nir_instr *> void_stores;
   std::vector<nir_instr *> value_ops;
   std::vector<nir_intrinsic_instr *> subgroup_ops;
   bool unsupported_dynamic_subgroup = false;
   bool non_entry_guard_required = false;

   nir_foreach_function_impl (fn_impl, nir) {
      const bool is_entry = (fn_impl == impl);
      nir_foreach_block (block, fn_impl) {
         nir_foreach_instr (instr, block) {
            if (is_entry && instr == grid_load_instr)
               continue;
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_store_ssbo:
            case nir_intrinsic_store_global:
            case nir_intrinsic_store_shared:
            case nir_intrinsic_bindless_image_store:
            case nir_intrinsic_image_store:
               if (is_entry) void_stores.push_back(instr);
               else non_entry_guard_required = true;
               break;
            case nir_intrinsic_ssbo_atomic:
            case nir_intrinsic_ssbo_atomic_swap:
            case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_swap:
            case nir_intrinsic_shared_atomic:
            case nir_intrinsic_shared_atomic_swap:
            case nir_intrinsic_bindless_image_atomic:
            case nir_intrinsic_bindless_image_atomic_swap:
            case nir_intrinsic_image_atomic:
            case nir_intrinsic_image_atomic_swap:
            case nir_intrinsic_load_ssbo:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_shared:
            case nir_intrinsic_bindless_image_load:
            case nir_intrinsic_bindless_image_sparse_load:
            case nir_intrinsic_image_load:
               if (is_entry) value_ops.push_back(instr);
               else non_entry_guard_required = true;
               break;
            case nir_intrinsic_load_global:
               if (!(nir_intrinsic_access(intr) & ACCESS_SMEM_AMD)) {
                  if (is_entry) value_ops.push_back(instr);
                  else non_entry_guard_required = true;
               }
               break;
            case nir_intrinsic_ballot:
            case nir_intrinsic_ballot_relaxed:
            case nir_intrinsic_vote_any:
            case nir_intrinsic_vote_all:
            case nir_intrinsic_reduce:
            case nir_intrinsic_inclusive_scan:
            case nir_intrinsic_exclusive_scan:
               if (is_entry) subgroup_ops.push_back(intr);
               else non_entry_guard_required = true;
               break;
            /* Cross-lane subgroup reads/masks/source-lane selectors are not
             * masked by the tail guard: inactive lanes in a partial final wave
             * would be observable. Reject deterministically for every observing
             * partial-threadgroup compile (dynamic ICB and non-dynamic alike). */
            case nir_intrinsic_load_subgroup_size:
            case nir_intrinsic_load_subgroup_invocation:
            case nir_intrinsic_load_subgroup_id:
            case nir_intrinsic_load_num_subgroups:
            case nir_intrinsic_load_subgroup_eq_mask:
            case nir_intrinsic_load_subgroup_ge_mask:
            case nir_intrinsic_load_subgroup_gt_mask:
            case nir_intrinsic_load_subgroup_le_mask:
            case nir_intrinsic_load_subgroup_lt_mask:
            case nir_intrinsic_elect:
            case nir_intrinsic_first_invocation:
            case nir_intrinsic_last_invocation:
            case nir_intrinsic_read_first_invocation:
            case nir_intrinsic_read_invocation:
            case nir_intrinsic_vote_feq:
            case nir_intrinsic_vote_ieq:
            case nir_intrinsic_shuffle:
            case nir_intrinsic_shuffle_xor:
            case nir_intrinsic_shuffle_up:
            case nir_intrinsic_shuffle_down:
            case nir_intrinsic_rotate:
            case nir_intrinsic_quad_broadcast:
            case nir_intrinsic_quad_swap_horizontal:
            case nir_intrinsic_quad_swap_vertical:
            case nir_intrinsic_quad_swap_diagonal:
            case nir_intrinsic_quad_vote_all:
            case nir_intrinsic_quad_vote_any:
               unsupported_dynamic_subgroup = true;
               break;
            default:
               break;
            }
         }
      }
   }

   if (unsupported_dynamic_subgroup || non_entry_guard_required)
      return false;

   for (nir_intrinsic_instr *intr : subgroup_ops) {
      b.cursor = nir_before_instr(&intr->instr);
      const nir_intrinsic_op op = intr->intrinsic;
      if (op == nir_intrinsic_ballot || op == nir_intrinsic_ballot_relaxed ||
          op == nir_intrinsic_vote_any) {
         nir_def *masked = nir_iand(&b, intr->src[0].ssa, active);
         nir_src_rewrite(&intr->src[0], masked);
      } else if (op == nir_intrinsic_vote_all) {
         nir_def *masked = nir_ior(&b, intr->src[0].ssa, nir_inot(&b, active));
         nir_src_rewrite(&intr->src[0], masked);
      } else if (op == nir_intrinsic_reduce || op == nir_intrinsic_inclusive_scan ||
                 op == nir_intrinsic_exclusive_scan) {
         nir_def *val = intr->src[0].ssa;
         nir_def *ident = make_reduction_identity(
             b, static_cast<nir_op>(nir_intrinsic_reduction_op(intr)),
             val->num_components, val->bit_size);
         nir_def *masked = nir_bcsel(&b, active, val, ident);
         nir_src_rewrite(&intr->src[0], masked);
      }
   }

   for (nir_instr *instr : void_stores) {
      b.cursor = nir_before_instr(instr);
      nir_if *nif = nir_push_if(&b, active);
      nir_instr_remove(instr);
      nir_builder_instr_insert(&b, instr);
      nir_pop_if(&b, nif);
   }

   for (nir_instr *instr : value_ops) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      b.cursor = nir_before_instr(instr);
      nir_def *placeholder = nir_undef(&b, intr->def.num_components, intr->def.bit_size);
      nir_def_rewrite_uses(&intr->def, placeholder);

      nir_if *nif = nir_push_if(&b, active);
      nir_instr_remove(instr);
      nir_builder_instr_insert(&b, instr);
      nir_push_else(&b, nif);
      nir_def *zero_def = nir_imm_zero(&b, intr->def.num_components, intr->def.bit_size);
      nir_pop_if(&b, nif);

      nir_def *merged = nir_if_phi(&b, &intr->def, zero_def);
      nir_def_rewrite_uses(placeholder, merged);
      nir_instr_remove(nir_def_instr(placeholder));
   }

   nir_progress(true, impl, nir_metadata_none);
   return true;
}

bool
gm_mesa_lower_dynamic_workgroup_size(nir_shader *nir,
                                     const struct ac_shader_args *args,
                                     struct ac_arg stage_table_va_arg)
{
   if (!nir || !args || !stage_table_va_arg.used || nir->info.stage != MESA_SHADER_COMPUTE)
      return false;

   bool changed = false;
   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_workgroup_size)
               continue;
            const unsigned bs = intr->def.bit_size;
            if (bs != 32u && bs != 64u)
               return false;
            b.cursor = nir_before_instr(instr);
            nir_def *stage_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, args, stage_table_va_arg));
            nir_def *addr = nir_iadd_imm(&b, stage_va,
                                         static_cast<int>(kGmStageTableLocalSizeOffset));
            const auto acc = static_cast<enum gl_access_qualifier>(
                ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
            nir_def *wgs = nir_load_global(&b, 3, 32, addr, .access = acc, .align_mul = 4);
            if (bs == 64u)
               wgs = nir_u2u64(&b, wgs);
            nir_def_rewrite_uses(&intr->def, wgs);
            nir_instr_remove(instr);
            changed = true;
         }
      }
   }
   if (changed) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      if (impl)
         nir_progress(true, impl, nir_metadata_none);
   }
   return true;
}

static bool
scalarize_1bit_undefs(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_undef)
               continue;
            nir_undef_instr *u = nir_instr_as_undef(instr);
            if (u->def.bit_size != 1u || u->def.num_components <= 1u)
               continue;
            b.cursor = nir_after_instr(instr);
            nir_def *comps[NIR_MAX_VEC_COMPONENTS];
            for (unsigned c = 0; c < u->def.num_components; ++c)
               comps[c] = nir_undef(&b, 1, 1);
            nir_def *vec = nir_vec(&b, comps, u->def.num_components);
            nir_def_rewrite_uses(&u->def, vec);
            nir_instr_remove(instr);
            impl_progress = true;
         }
      }
      nir_progress(impl_progress, impl, nir_metadata_control_flow);
      progress |= impl_progress;
   }
   return progress;
}

static bool
is_1bit_vector_alu(const nir_instr *instr, const void *data)
{
   (void)data;
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.num_components <= 1u)
      return false;
   if (alu->def.bit_size == 1u)
      return true;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (alu->src[i].src.ssa->bit_size == 1u)
         return true;
   }
   return false;
}

void
gm_mesa_scalarize_bool_vectors_pre_aco(nir_shader *nir)
{
   if (!nir)
      return;
   const bool preserve_packed_16bit =
       gm_mesa_opt_env_enabled("GARNET_OPT_VECTORIZE", "GARNET_NO_OPT_VECTORIZE");
   for (int iter = 0; iter < 4; ++iter) {
      bool p = false;
      NIR_PASS(p, nir, nir_lower_phis_to_scalar, ac_nir_lower_phis_to_scalar_cb, nullptr);
      NIR_PASS(p, nir, scalarize_1bit_undefs);
      NIR_PASS(p, nir, nir_lower_load_const_to_scalar);
      if (preserve_packed_16bit)
         NIR_PASS(p, nir, nir_lower_alu_to_scalar, is_1bit_vector_alu, nullptr);
      else
         NIR_PASS(p, nir, nir_lower_alu_to_scalar, nullptr, nullptr);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
      if (!p)
         break;
   }
}
