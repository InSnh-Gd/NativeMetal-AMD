// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
#pragma once

#include "../gm_nir_meta_compute.h"

#include <cstring>

namespace gm::meta_detail {


inline void
add_gfx12_cs_sys_args(const struct radeon_info &rad_info, struct ac_shader_args &ac)
{
   if (rad_info.gfx_level >= GFX12) {
      ac.workgroup_ids[0].used = true;
      ac.workgroup_ids[1].used = true;
      ac.workgroup_ids[2].used = true;
   } else {
      ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.workgroup_ids[0]);
      ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.workgroup_ids[1]);
      ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.workgroup_ids[2]);
   }
   if (rad_info.compiler_info.local_invocation_ids_packed) {
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.local_invocation_ids_packed);
   } else {
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.local_invocation_id_x);
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.local_invocation_id_y);
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.local_invocation_id_z);
   }
}

inline gm_aco_compiled_shader
finish_meta_compile(nir_shader *nir,
                    const struct radeon_info &rad_info,
                    const struct ac_shader_args &args,
                    uint8_t num_user_sgprs,
                    bool uses_stage_table,
                    const gm_meta_compile_options &opts)
{
   gm_aco_compute_compile_options copts;
   copts.family = rad_info.family;
   copts.requires_simdgroup_32 = false;
   copts.gfx12_cs_divergent_wave32 = false;
   copts.gfx12_cs_private_stack_opt = true;
   copts.record_asm = opts.record_asm;
   copts.record_ir = opts.record_ir;
   copts.num_inline_user_sgprs = num_user_sgprs;

   gm_aco_compiled_shader compiled = gm_mesa_compile_compute_nir(nir, &rad_info, &args, copts);
   compiled.num_user_sgprs = num_user_sgprs;
   compiled.uses_stage_table = uses_stage_table;
   ralloc_free(nir);
   return compiled;
}

inline nir_def *
load_sq_img_rsrc(nir_builder &b, nir_def *desc_base_va, uint32_t byte_offset)
{
   nir_def *addr = (byte_offset == 0) ? desc_base_va : nir_iadd_imm(&b, desc_base_va, byte_offset);
   const auto desc_acc = static_cast<enum gl_access_qualifier>(
       ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
   return nir_load_global(&b, 8, 32, addr, .access = desc_acc, .align_mul = 32);
}

inline void
emit_byte_copy_loop(nir_builder &b, nir_def *src_va, nir_def *dst_va,
                    nir_def *start_off, nir_def *end_off)
{
   nir_variable *idx_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "copy_idx");
   nir_store_var(&b, idx_var, start_off, 1);

   nir_loop *loop = nir_push_loop(&b);
   nir_def *cur = nir_load_var(&b, idx_var);
   nir_if *done_if = nir_push_if(&b, nir_uge(&b, cur, end_off));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, done_if);

   const auto no_acc = static_cast<enum gl_access_qualifier>(0);
   nir_def *byte_val = nir_load_global(&b, 1, 8, nir_iadd(&b, src_va, cur),
                                       .access = no_acc, .align_mul = 1);
   nir_store_global(&b, byte_val, nir_iadd(&b, dst_va, cur),
                    .write_mask = 1, .access = no_acc, .align_mul = 1);
   nir_store_var(&b, idx_var, nir_iadd_imm(&b, cur, 1), 1);
   nir_pop_loop(&b, loop);
}

inline void
emit_byte_fill_loop(nir_builder &b, nir_def *dst_va, nir_def *pattern_u32,
                    nir_def *start_off, nir_def *end_off)
{
   nir_variable *idx_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "fill_idx");
   nir_store_var(&b, idx_var, start_off, 1);

   nir_loop *loop = nir_push_loop(&b);
   nir_def *cur = nir_load_var(&b, idx_var);
   nir_if *done_if = nir_push_if(&b, nir_uge(&b, cur, end_off));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, done_if);

   nir_def *lane_byte = nir_iand_imm(&b, nir_u2u32(&b, cur), 3);
   nir_def *shift = nir_ishl_imm(&b, lane_byte, 3);
   nir_def *byte_val = nir_u2u8(&b, nir_ushr(&b, pattern_u32, shift));
   const auto no_acc = static_cast<enum gl_access_qualifier>(0);
   nir_store_global(&b, byte_val, nir_iadd(&b, dst_va, cur),
                    .write_mask = 1, .access = no_acc, .align_mul = 1);
   nir_store_var(&b, idx_var, nir_iadd_imm(&b, cur, 1), 1);
   nir_pop_loop(&b, loop);
}


inline nir_def *
meta_slot_handle(nir_builder &b, uint32_t slot)
{
   struct _nir_vulkan_resource_index_indices idx{};
   idx.desc_set = 0u;
   idx.binding = 0u;
   return _nir_build_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, static_cast<int>(slot)), idx);
}

inline nir_def *
meta_load_ssbo_u32(nir_builder &b, nir_def *h, uint32_t byte_off)
{
   return nir_load_ssbo(&b, 1, 32, h, nir_imm_int(&b, static_cast<int>(byte_off)),
                        .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                        .align_mul = 4);
}

inline nir_def *
meta_load_ssbo_u64(nir_builder &b, nir_def *h, uint32_t byte_off)
{
   return nir_load_ssbo(&b, 1, 64, h, nir_imm_int(&b, static_cast<int>(byte_off)),
                        .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                        .align_mul = 8);
}

inline nir_def *
meta_slot_base_va(nir_builder &b, uint32_t slot)
{
   /* Load base VA from Stage Table slot via standard vulkan_resource_index -> load_ssbo
    * (lowered by gm_mesa_lower_stage_table_descriptors_ex into inline User-SGPRs). */
   return meta_slot_handle(b, slot);
}

inline nir_def *
meta_slot_global_va(nir_builder &b, uint32_t slot)
{
   /* Materialize the 64-bit GPU VA for Stage Table / inline User-SGPR buffer slot. */
   return nir_load_vulkan_descriptor(&b, 1, 64, meta_slot_handle(b, slot));
}

inline void
meta_emit_wg_shared_barrier(nir_builder &b)
{
   struct _nir_barrier_indices bi{};
   bi.execution_scope = SCOPE_WORKGROUP;
   bi.memory_scope = SCOPE_WORKGROUP;
   bi.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
   bi.memory_modes = nir_var_mem_shared;
   _nir_build_barrier(&b, bi);
}

inline void
meta_emit_sg_shared_barrier(nir_builder &b)
{
   struct _nir_barrier_indices bi{};
   bi.execution_scope = SCOPE_SUBGROUP;
   bi.memory_scope = SCOPE_SUBGROUP;
   bi.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
   bi.memory_modes = nir_var_mem_shared;
   _nir_build_barrier(&b, bi);
}

} // namespace gm::meta_detail
