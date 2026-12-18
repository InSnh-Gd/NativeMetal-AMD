/*
 * Copyright (c) 2026 Garnet Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "gm_mesa_aco_bridge.h"

#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#include "compiler/nir/nir_control_flow.h"
#include "compiler/nir/nir_serialize.h"
#include "compiler/nir/nir_worklist.h"
#include "util/blob.h"

namespace {

struct gm_aco_cb_result {
   struct ac_shader_config config = {};
   unsigned wave_size = 0;
   uint32_t exec_size = 0;
   std::vector<uint32_t> code;
   std::string disasm;
   std::string ir;
};

void
gm_aco_build_binary_cb(void **priv_ptr, const aco_callback_params *params)
{
   auto *out = new gm_aco_cb_result();
   out->config = params->config;
   out->wave_size = params->wave_size;
   out->exec_size = params->exec_size;
   if (params->code && params->code_dw > 0) {
      out->code.assign(params->code, params->code + params->code_dw);
   }
   if (params->disasm_str && params->disasm_size > 0) {
      size_t len = params->disasm_size;
      while (len > 0 && params->disasm_str[len - 1] == '\0')
         --len;
      out->disasm.assign(params->disasm_str, len);
   }
   if (params->ir_str && params->ir_size > 0) {
      size_t len = params->ir_size;
      while (len > 0 && params->ir_str[len - 1] == '\0')
         --len;
      out->ir.assign(params->ir_str, len);
   }
   *priv_ptr = out;
}

bool
decode_vulkan_res_index(nir_def *handle, uint32_t &out_desc_set, nir_def *&out_slot)
{
   if (!handle)
      return false;
   nir_instr *h_instr = nir_def_instr(handle);
   if (!h_instr || h_instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *h_intr = nir_instr_as_intrinsic(h_instr);
   if (h_intr->intrinsic != nir_intrinsic_vulkan_resource_index)
      return false;
   out_desc_set = nir_intrinsic_desc_set(h_intr);
   out_slot = h_intr->src[0].ssa;
   return true;
}

nir_def *
make_reduction_identity(nir_builder &b, nir_op op, unsigned num_components, unsigned bit_size)
{
   nir_def *scalar = nullptr;
   switch (op) {
   case nir_op_iadd:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_umax:
      scalar = nir_imm_intN_t(&b, 0, bit_size);
      break;
   case nir_op_fadd:
      scalar = nir_imm_floatN_t(&b, 0.0, bit_size);
      break;
   case nir_op_imul:
      scalar = nir_imm_intN_t(&b, 1, bit_size);
      break;
   case nir_op_fmul:
      scalar = nir_imm_floatN_t(&b, 1.0, bit_size);
      break;
   case nir_op_iand:
   case nir_op_umin:
      scalar = nir_imm_intN_t(&b, ~UINT64_C(0), bit_size);
      break;
   case nir_op_imax:
      scalar = nir_imm_intN_t(&b, UINT64_C(1) << (bit_size - 1u), bit_size);
      break;
   case nir_op_imin:
      scalar = nir_imm_intN_t(&b, (UINT64_C(1) << (bit_size - 1u)) - 1u, bit_size);
      break;
   case nir_op_fmin:
      scalar = nir_imm_floatN_t(&b, static_cast<double>(INFINITY), bit_size);
      break;
   case nir_op_fmax:
      scalar = nir_imm_floatN_t(&b, -static_cast<double>(INFINITY), bit_size);
      break;
   default:
      scalar = nir_imm_intN_t(&b, 0, bit_size);
      break;
   }
   return (num_components > 1) ? nir_replicate(&b, scalar, num_components) : scalar;
}

} // namespace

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
   if (requires_simdgroup_32) {
      /* Metal simdgroup/quadgroup/simdgroup_matrix contract: lock Wave32. */
      nir->info.min_subgroup_size = 32;
      nir->info.max_subgroup_size = 32;
      nir->info.api_subgroup_size = 32;
   } else {
      nir->info.min_subgroup_size = 32;
      nir->info.max_subgroup_size = 64;
      nir->info.api_subgroup_size = 0;
   }

   ac_nir_subgroup_size_options wave_opts = {};
   wave_opts.ac = &rad_info->compiler_info;
   wave_opts.cs_wave_size = 64;
   wave_opts.ps_wave_size = 64;
   wave_opts.ge_wave_size = 64;
   wave_opts.rt_wave_size = 32;
   wave_opts.default_subgroup_size = 64;
   wave_opts.gfx12_cs_divergent_wave32 = gfx12_cs_divergent_wave32;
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
       nir->info.api_subgroup_size == 32)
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
                                   bool *out_uses_grid_tiles)
{
   if (!nir || !args || !stage_table_va_arg.used || nir->info.stage != MESA_SHADER_COMPUTE)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   const bool oblivious = gm_mesa_is_partition_oblivious(nir);
   if (out_uses_grid_tiles)
      *out_uses_grid_tiles = oblivious;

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

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr == grid_load_instr)
            continue;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_store_ssbo:
         case nir_intrinsic_store_global:
         case nir_intrinsic_bindless_image_store:
         case nir_intrinsic_image_store:
            void_stores.push_back(instr);
            break;
         case nir_intrinsic_ssbo_atomic:
         case nir_intrinsic_ssbo_atomic_swap:
         case nir_intrinsic_global_atomic:
         case nir_intrinsic_global_atomic_swap:
         case nir_intrinsic_bindless_image_atomic:
         case nir_intrinsic_bindless_image_atomic_swap:
         case nir_intrinsic_image_atomic:
         case nir_intrinsic_image_atomic_swap:
         case nir_intrinsic_load_ssbo:
         case nir_intrinsic_bindless_image_load:
         case nir_intrinsic_image_load:
            value_ops.push_back(instr);
            break;
         case nir_intrinsic_load_global:
            if (!(nir_intrinsic_access(intr) & ACCESS_SMEM_AMD))
               value_ops.push_back(instr);
            break;
         case nir_intrinsic_ballot:
         case nir_intrinsic_ballot_relaxed:
         case nir_intrinsic_vote_any:
         case nir_intrinsic_vote_all:
         case nir_intrinsic_reduce:
         case nir_intrinsic_inclusive_scan:
         case nir_intrinsic_exclusive_scan:
            subgroup_ops.push_back(intr);
            break;
         default:
            break;
         }
      }
   }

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
gm_mesa_build_gfx12_compute_args(const nir_shader *nir,
                                 const struct radeon_info *rad_info,
                                 bool enable_inline_buffers,
                                 gm_gfx12_compute_args *out_args)
{
   if (!nir || !rad_info || !out_args)
      return false;

   *out_args = gm_gfx12_compute_args{};

   uint32_t hot_buf_mask = 0;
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
         if (s < kGmGfx12MaxInlineBuffers && enable_inline_buffers) {
            hot_buf_mask |= (1u << s);
            return;
         }
      }
      uses_stage_table = true;
   };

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
                           uses_tier2_heap = true;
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
            case nir_intrinsic_bindless_image_store:
            case nir_intrinsic_bindless_image_size:
            case nir_intrinsic_bindless_image_samples:
            case nir_intrinsic_bindless_image_atomic:
            case nir_intrinsic_bindless_image_atomic_swap: {
               uint32_t ds = 0;
               nir_def *slot = nullptr;
               if (decode_vulkan_res_index(intr->src[0].ssa, ds, slot)) {
                  if (ds >= 2u)
                     uses_tier2_heap = true;
                  else
                     uses_stage_table = true;
               }
               break;
            }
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

   /* s[4:15]: Up to 6 inline 64-bit buffer VAs for hot buffer slots 0..5 */
   uint8_t n_inline = 0;
   for (uint32_t s = 0; s < kGmGfx12MaxInlineBuffers; ++s) {
      if ((hot_buf_mask & (1u << s)) != 0u) {
         ac_add_arg(&out_args->ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR,
                    &out_args->inline_buffer_vas[n_inline]);
         out_args->inline_buffer_slots[n_inline] = static_cast<uint8_t>(s);
         out_args->inline_buffer_mask |= (1u << s);
         ++n_inline;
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

bool
gm_mesa_lower_stage_table_descriptors_ex(nir_shader *nir,
                                         const gm_gfx12_compute_args *gargs,
                                         uint32_t tier2_desc_heap_count)
{
   if (!nir || !gargs || !gargs->stage_table_va.used)
      return false;

   const struct ac_shader_args *args = &gargs->ac;
   const struct ac_arg stage_table_va_arg = gargs->stage_table_va;

   constexpr uint32_t kStageTableSlot = 31u;
   /* Stage Binding Table layout (byte offsets relative to stage_table_va):
    *   [0..255]      : 32 x 8B buffer VAs (slot 0..30; slot 31 is table self)
    *   [256..431]    : internal metadata (dyn TG offsets, imageblock, grid_dims [400],
    *                   tier2_heap_count [412], num_work_groups [416])
    *   [512..1023]   : buffer byte lengths (slot * 4)
    *   [1024..5119]  : 128 x 32B T# / V# image descriptors (tex slot = 32 + idx)
    *   [5120..5631]  : 32 x 16B S# sampler descriptors (direct 160..175, inline 176..191)
    *   [6144..]      : Tier-1 argbuf descriptors (slot * 32 / slot * 16)
    */
   constexpr uint32_t kBufLenBase = 512u;
   constexpr uint32_t kTexDescBase = 1024u;
   constexpr uint32_t kSamplerDescBase = 5120u;
   constexpr uint32_t kExtDescBase = 6144u;
   constexpr uint32_t kTexSlotBase = 32u;
   constexpr uint32_t kSamplerSlotBase = 160u;

   bool progress = false;

   auto load_stage_va = [&](nir_builder &b) -> nir_def * {
      return nir_pack_64_2x32(&b, ac_nir_load_arg(&b, args, stage_table_va_arg));
   };

   auto find_inline_buf_arg = [&](uint32_t slot, struct ac_arg &out_arg) -> bool {
      if (slot >= kGmGfx12MaxInlineBuffers || (gargs->inline_buffer_mask & (1u << slot)) == 0u)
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
      const auto tbl_access = static_cast<enum gl_access_qualifier>(
          ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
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
            nir_def *packed_cnt = nir_ushr_imm(&top_b, hi_packed, 16);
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
                               : (kExtDescBase + s * 32u);
            byte_off = nir_imm_int(&b, off);
         } else {
            byte_off = nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 5), kExtDescBase);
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
            byte_off = nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 4), kExtDescBase);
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
                  nir_src_rewrite(&intr->src[0], desc);
                  progress = true;
               }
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
                  acc = static_cast<enum gl_access_qualifier>(
                      acc | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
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

   /* 2. Split struct vars prior to wave-size selection per hoisted policy contract. */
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

   /* 4. Lower cooperative matrices if present (shared hoisted pass + LDS explicit IO). */
   if (nir->info.cs.has_cooperative_matrix) {
      NIR_PASS(_, nir, ac_nir_lower_cooperative_matrix, rad_info->gfx_level, wave_size);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
      NIR_PASS(_, nir, nir_lower_continue_constructs);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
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
   } else {
      NIR_PASS(_, nir, nir_lower_continue_constructs);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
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

   /* Resolve descriptor_amd tex ops emitted by ac_nir_lower_image_tex / ac_nir_lower_resinfo
    * directly to the already-loaded T#/V#/S# descriptor SSA values in texture/sampler_handle. */
   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op != nir_texop_descriptor_amd &&
                tex->op != nir_texop_sampler_descriptor_amd)
               continue;
            const nir_tex_src_type want =
                (tex->op == nir_texop_sampler_descriptor_amd) ? nir_tex_src_sampler_handle
                                                              : nir_tex_src_texture_handle;
            int idx = nir_tex_instr_src_index(tex, want);
            if (idx < 0)
               continue;
            nir_def *desc = tex->src[idx].src.ssa;
            if (desc->num_components != tex->def.num_components) {
               b.cursor = nir_before_instr(instr);
               desc = nir_trim_vector(&b, desc, tex->def.num_components);
            }
            nir_def_rewrite_uses(&tex->def, desc);
            nir_instr_remove(instr);
         }
      }
   }

   nir_lower_subgroups_options subgroup_opts = {};
   subgroup_opts.subgroup_size = wave_size;
   subgroup_opts.ballot_bit_size = wave_size;
   subgroup_opts.ballot_components = 1;
   subgroup_opts.lower_to_scalar = true;
   subgroup_opts.lower_subgroup_masks = true;
   subgroup_opts.lower_relative_shuffle = true;
   subgroup_opts.lower_rotate_to_shuffle = false;
   subgroup_opts.lower_ballot_bit_count_to_mbcnt_amd = true;
   NIR_PASS(_, nir, nir_lower_subgroups, &subgroup_opts);
   NIR_PASS(_, nir, nir_opt_uniform_subgroup, &subgroup_opts);

   NIR_PASS(_, nir, nir_opt_idiv_const, 8);
   nir_lower_idiv_options idiv_opts = {};
   idiv_opts.allow_fp16 = true;
   NIR_PASS(_, nir, nir_lower_idiv, &idiv_opts);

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
   ac_nir_lower_global_access(nir, rad_info->gfx_level);
   NIR_PASS(_, nir, nir_lower_int64);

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

   NIR_PASS(_, nir, nir_lower_alu_to_scalar, nullptr, nullptr);
   run_algebraic_opt(nir);

   NIR_PASS(_, nir, nir_lower_fp16_casts, nir_lower_fp16_split_fp64);
   enum amd_gfx_level gfx_level = rad_info->gfx_level;
   if (ac_nir_might_lower_bit_size(nir)) {
      nir_divergence_analysis(nir);
      NIR_PASS(_, nir, nir_lower_bit_size, ac_nir_lower_bit_size_callback, &gfx_level);
      NIR_PASS(_, nir, nir_lower_alu_to_scalar, nullptr, nullptr);
      run_algebraic_opt(nir);
   }

   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_move_vec_src_uses_to_dest, false);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);

   nir_move_options sink_opts = static_cast<nir_move_options>(
       nir_move_const_undef | nir_move_copies | nir_move_comparisons | nir_move_load_ubo |
       nir_move_load_ssbo | nir_move_alu);
   NIR_PASS(_, nir, nir_opt_sink, sink_opts);
   nir_move_options move_opts = static_cast<nir_move_options>(
       nir_move_const_undef | nir_move_load_ubo | nir_move_comparisons | nir_move_copies |
       nir_dont_move_byte_word_vecs | nir_move_alu);
   NIR_PASS(_, nir, nir_opt_move, move_opts);
   NIR_PASS(_, nir, nir_opt_move, nir_move_comparisons);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir_divergence_analysis(nir);

   /* 6. Validate lowered NIR right before ACO instruction selection. */
   nir_validate_shader(nir, "gm_mesa_compile_compute_nir: pre-aco");

   /* 7. Invoke ACO backend directly. */
   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = true;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_COMPUTE_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(wave_size);
   aco_info.lds_size = nir->info.shared_size;
   aco_info.workgroup_size = wg_size ? wg_size : 1024;
   aco_info.cs.uses_full_subgroups = (wg_size > 0 && (wg_size % wave_size) == 0);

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
   if (opts.partial_threadgroups) {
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
   bool progress = false;
   progress |= ac_nir_opt_cooperative_matrix(nir, gfx_level);
   progress |= nir_opt_copy_prop(nir);
   progress |= nir_opt_cse(nir);
   progress |= nir_opt_dce(nir);
   return progress;
}
