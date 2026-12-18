/*
 * Copyright (c) 2026 Garnet Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "gm_mesa_aco_bridge.h"

#include <cstring>

#include "compiler/nir/nir_worklist.h"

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
gm_mesa_lower_stage_table_descriptors(nir_shader *nir,
                                      const struct ac_shader_args *args,
                                      struct ac_arg stage_table_va_arg)
{
   if (!nir || !args || !stage_table_va_arg.used)
      return false;

   constexpr uint32_t kStageTableSlot = 31u;
   bool progress = false;

   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const bool is_load_ssbo = (intr->intrinsic == nir_intrinsic_load_ssbo);
            const bool is_store_ssbo = (intr->intrinsic == nir_intrinsic_store_ssbo);
            const bool is_load_ubo = (intr->intrinsic == nir_intrinsic_load_ubo);
            if (!is_load_ssbo && !is_store_ssbo && !is_load_ubo)
               continue;

            nir_def *handle = is_store_ssbo ? intr->src[1].ssa : intr->src[0].ssa;
            nir_def *byte_off = is_store_ssbo ? intr->src[2].ssa : intr->src[1].ssa;
            if (!handle || !byte_off)
               continue;

            nir_instr *h_instr = nir_def_instr(handle);
            if (!h_instr || h_instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *h_intr = nir_instr_as_intrinsic(h_instr);
            if (h_intr->intrinsic != nir_intrinsic_vulkan_resource_index)
               continue;

            b.cursor = nir_before_instr(instr);

            nir_def *stage_va =
                nir_pack_64_2x32(&b, ac_nir_load_arg(&b, args, stage_table_va_arg));
            nir_def *slot = h_intr->src[0].ssa;

            nir_def *base_va = nullptr;
            if (nir_src_is_const(h_intr->src[0]) &&
                nir_src_as_uint(h_intr->src[0]) == kStageTableSlot) {
               /* Direct load from the internal Stage Binding Table UBO. */
               base_va = stage_va;
            } else {
               /* Load 64-bit buffer VA from Stage Binding Table[slot * 8]. */
               nir_def *slot_byte_off = nir_u2u64(&b, nir_ishl_imm(&b, slot, 3));
               nir_def *entry_addr = nir_iadd(&b, stage_va, slot_byte_off);
               const auto tbl_access = static_cast<enum gl_access_qualifier>(
                   ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
               nir_def *va_pair = nir_load_global(
                   &b, 2, 32, entry_addr, .access = tbl_access, .align_mul = 8);
               base_va = nir_pack_64_2x32(&b, va_pair);
            }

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
                      acc | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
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

   /* 3. Select wave size via Mesa's hoisted ac_nir_choose_subgroup_size(). */
   const unsigned wave_size = gm_mesa_choose_compute_wave_size(
       nir, rad_info, opts.requires_simdgroup_32,
       opts.gfx12_cs_divergent_wave32, opts.gfx12_cs_private_stack_opt);

   /* 4. Lower cooperative matrices if present (shared hoisted pass). */
   if (nir->info.cs.has_cooperative_matrix) {
      NIR_PASS(_, nir, ac_nir_lower_cooperative_matrix, rad_info->gfx_level, wave_size);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, ac_nir_opt_cooperative_matrix, rad_info->gfx_level);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp, nullptr);
   } else {
      NIR_PASS(_, nir, nir_lower_continue_constructs);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   /* 5. Standard compute NIR lowering & optimization passes before ACO isel. */
   nir_lower_compute_system_values_options csv_opts = {};
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_opts);
   NIR_PASS(_, nir, nir_lower_system_values);

   nir_lower_subgroups_options subgroup_opts = {};
   subgroup_opts.subgroup_size = wave_size;
   subgroup_opts.ballot_bit_size = wave_size;
   subgroup_opts.ballot_components = 1;
   subgroup_opts.lower_to_scalar = true;
   subgroup_opts.lower_subgroup_masks = true;
   subgroup_opts.lower_relative_shuffle = true;
   subgroup_opts.lower_rotate_to_shuffle = false;
   NIR_PASS(_, nir, nir_lower_subgroups, &subgroup_opts);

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

   NIR_PASS(_, nir, nir_lower_int64);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_algebraic);
   NIR_PASS(_, nir, nir_opt_algebraic_late);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_copy_prop);

   ac_nir_lower_global_access(nir, rad_info->gfx_level);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_move_vec_src_uses_to_dest, false);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, nullptr, nullptr);
   NIR_PASS(_, nir, nir_opt_dce);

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
