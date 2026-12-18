// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors

#include "gm_nir_meta_compute.h"

namespace {

void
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

gm_aco_compiled_shader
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

nir_def *
load_sq_img_rsrc(nir_builder &b, nir_def *desc_base_va, uint32_t byte_offset)
{
   nir_def *addr = (byte_offset == 0) ? desc_base_va : nir_iadd_imm(&b, desc_base_va, byte_offset);
   const auto desc_acc = static_cast<enum gl_access_qualifier>(
       ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
   return nir_load_global(&b, 8, 32, addr, .access = desc_acc, .align_mul = 32);
}

void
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

void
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

} // namespace

gm_aco_compiled_shader
gm_meta_compile_buffer_copy(enum radeon_family family, const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }

   struct ac_shader_args ac = {};
   struct ac_arg src_va_arg = {}, dst_va_arg = {}, byte_count_arg = {};
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &src_va_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &dst_va_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_VALUE, &byte_count_arg);
   add_gfx12_cs_sys_args(rad_info, ac);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                  "gm_meta_buffer_copy");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *src_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, src_va_arg));
   nir_def *dst_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, dst_va_arg));
   nir_def *byte_count = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, byte_count_arg));

   nir_def *gid_x = nir_u2u64(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
   nir_def *byte_off = nir_ishl_imm(&b, gid_x, 4);

   nir_if *in_range = nir_push_if(&b, nir_ult(&b, byte_off, byte_count));
   nir_def *chunk_end = nir_umin(&b, nir_iadd_imm(&b, byte_off, 16), byte_count);

   nir_def *align_bits = nir_iand_imm(&b, nir_ior(&b, nir_u2u32(&b, src_va),
                                                  nir_u2u32(&b, dst_va)), 15);
   nir_def *full_16b = nir_iand(&b, nir_ieq_imm(&b, align_bits, 0),
                                nir_uge(&b, byte_count, nir_iadd_imm(&b, byte_off, 16)));

   nir_if *fast_if = nir_push_if(&b, full_16b);
   const auto no_acc = static_cast<enum gl_access_qualifier>(0);
   nir_def *vec4 = nir_load_global(&b, 4, 32, nir_iadd(&b, src_va, byte_off),
                                   .access = no_acc, .align_mul = 16);
   nir_store_global(&b, vec4, nir_iadd(&b, dst_va, byte_off),
                    .write_mask = 0xF, .access = no_acc, .align_mul = 16);
   nir_push_else(&b, fast_if);
   emit_byte_copy_loop(b, src_va, dst_va, byte_off, chunk_end);
   nir_pop_if(&b, fast_if);

   nir_pop_if(&b, in_range);
   return finish_meta_compile(b.shader, rad_info, ac, 6u, false, opts);
}

gm_aco_compiled_shader
gm_meta_compile_buffer_fill(enum radeon_family family, const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }

   struct ac_shader_args ac = {};
   struct ac_arg dst_va_arg = {}, byte_count_arg = {}, pattern_arg = {};
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &dst_va_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_VALUE, &byte_count_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &pattern_arg);
   add_gfx12_cs_sys_args(rad_info, ac);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                  "gm_meta_buffer_fill");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *dst_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, dst_va_arg));
   nir_def *byte_count = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, byte_count_arg));
   nir_def *pat = ac_nir_load_arg(&b, &ac, pattern_arg);

   nir_def *gid_x = nir_u2u64(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
   nir_def *byte_off = nir_ishl_imm(&b, gid_x, 4);

   nir_if *in_range = nir_push_if(&b, nir_ult(&b, byte_off, byte_count));
   nir_def *chunk_end = nir_umin(&b, nir_iadd_imm(&b, byte_off, 16), byte_count);

   nir_def *dst_align = nir_iand_imm(&b, nir_u2u32(&b, dst_va), 15);
   nir_def *full_16b = nir_iand(&b, nir_ieq_imm(&b, dst_align, 0),
                                nir_uge(&b, byte_count, nir_iadd_imm(&b, byte_off, 16)));

   nir_if *fast_if = nir_push_if(&b, full_16b);
   const auto no_acc = static_cast<enum gl_access_qualifier>(0);
   nir_def *pat4 = nir_vec4(&b, pat, pat, pat, pat);
   nir_store_global(&b, pat4, nir_iadd(&b, dst_va, byte_off),
                    .write_mask = 0xF, .access = no_acc, .align_mul = 16);
   nir_push_else(&b, fast_if);
   emit_byte_fill_loop(b, dst_va, pat, byte_off, chunk_end);
   nir_pop_if(&b, fast_if);

   nir_pop_if(&b, in_range);
   return finish_meta_compile(b.shader, rad_info, ac, 5u, false, opts);
}

gm_aco_compiled_shader
gm_meta_compile_buf_to_tex2d(enum radeon_family family, const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }

   struct ac_shader_args ac = {};
   struct ac_arg desc_va_arg = {}, src_va_arg = {}, origin_arg = {}, extent_arg = {};
   struct ac_arg pitch_arg = {}, bpp_arg = {}, slice_lod_arg = {};
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &desc_va_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &src_va_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &origin_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &extent_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &pitch_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &bpp_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &slice_lod_arg);
   add_gfx12_cs_sys_args(rad_info, ac);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                  "gm_meta_buf_to_tex2d");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   nir_def *extent = ac_nir_load_arg(&b, &ac, extent_arg);
   nir_def *width = nir_iand_imm(&b, extent, 0xFFFF);
   nir_def *height = nir_ushr_imm(&b, extent, 16);

   nir_if *in_bounds = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, width),
                                                nir_ult(&b, gy, height)));

   nir_def *desc_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, desc_va_arg));
   nir_def *src_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, src_va_arg));
   nir_def *origin = ac_nir_load_arg(&b, &ac, origin_arg);
   nir_def *pitch = ac_nir_load_arg(&b, &ac, pitch_arg);
   nir_def *bpp = ac_nir_load_arg(&b, &ac, bpp_arg);
   nir_def *slice_lod = ac_nir_load_arg(&b, &ac, slice_lod_arg);

   nir_def *off32 = nir_iadd(&b, nir_imul(&b, gy, pitch), nir_imul(&b, gx, bpp));
   nir_def *addr = nir_iadd(&b, src_va, nir_u2u64(&b, off32));
   const auto no_acc = static_cast<enum gl_access_qualifier>(0);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_variable *texel_var = nir_local_variable_create(b.impl, glsl_uvec4_type(), "texel");
   nir_store_var(&b, texel_var, nir_imm_ivec4(&b, 0, 0, 0, 0), 0xF);

   nir_if *if16 = nir_push_if(&b, nir_ieq_imm(&b, bpp, 16));
   nir_def *v16 = nir_load_global(&b, 4, 32, addr, .access = no_acc, .align_mul = 16);
   nir_store_var(&b, texel_var, v16, 0xF);
   nir_push_else(&b, if16);

   nir_if *if8 = nir_push_if(&b, nir_ieq_imm(&b, bpp, 8));
   nir_def *v8 = nir_load_global(&b, 2, 32, addr, .access = no_acc, .align_mul = 8);
   nir_store_var(&b, texel_var,
                 nir_vec4(&b, nir_channel(&b, v8, 0), nir_channel(&b, v8, 1), zero, zero), 0xF);
   nir_push_else(&b, if8);

   nir_if *if4 = nir_push_if(&b, nir_ieq_imm(&b, bpp, 4));
   nir_def *v4 = nir_load_global(&b, 1, 32, addr, .access = no_acc, .align_mul = 4);
   nir_store_var(&b, texel_var, nir_vec4(&b, v4, zero, zero, zero), 0xF);
   nir_push_else(&b, if4);

   nir_if *if2 = nir_push_if(&b, nir_ieq_imm(&b, bpp, 2));
   nir_def *v2 = nir_u2u32(&b, nir_load_global(&b, 1, 16, addr, .access = no_acc, .align_mul = 2));
   nir_store_var(&b, texel_var, nir_vec4(&b, v2, zero, zero, zero), 0xF);
   nir_push_else(&b, if2);

   nir_def *v1 = nir_u2u32(&b, nir_load_global(&b, 1, 8, addr, .access = no_acc, .align_mul = 1));
   nir_store_var(&b, texel_var, nir_vec4(&b, v1, zero, zero, zero), 0xF);

   nir_pop_if(&b, if2);
   nir_pop_if(&b, if4);
   nir_pop_if(&b, if8);
   nir_pop_if(&b, if16);

   nir_def *dst_desc = load_sq_img_rsrc(b, desc_va, 0u);
   nir_def *dst_x = nir_iadd(&b, nir_iand_imm(&b, origin, 0xFFFF), gx);
   nir_def *dst_y = nir_iadd(&b, nir_ushr_imm(&b, origin, 16), gy);
   nir_def *dst_slice = nir_iand_imm(&b, slice_lod, 0xFFFF);
   nir_def *dst_lod = nir_ushr_imm(&b, slice_lod, 16);
   nir_def *coord = nir_vec4(&b, dst_x, dst_y, dst_slice, zero);

   nir_bindless_image_store(&b, dst_desc, coord, zero, nir_load_var(&b, texel_var), dst_lod,
                            .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
                            .format = PIPE_FORMAT_NONE, .src_type = nir_type_uint32);

   nir_pop_if(&b, in_bounds);
   return finish_meta_compile(b.shader, rad_info, ac, 9u, true, opts);
}

gm_aco_compiled_shader
gm_meta_compile_tex2d_to_buf(enum radeon_family family, const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }

   struct ac_shader_args ac = {};
   struct ac_arg desc_va_arg = {}, dst_va_arg = {}, origin_arg = {}, extent_arg = {};
   struct ac_arg pitch_arg = {}, bpp_arg = {}, slice_lod_arg = {};
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &desc_va_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &dst_va_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &origin_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &extent_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &pitch_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &bpp_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &slice_lod_arg);
   add_gfx12_cs_sys_args(rad_info, ac);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                  "gm_meta_tex2d_to_buf");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   nir_def *extent = ac_nir_load_arg(&b, &ac, extent_arg);
   nir_def *width = nir_iand_imm(&b, extent, 0xFFFF);
   nir_def *height = nir_ushr_imm(&b, extent, 16);

   nir_if *in_bounds = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, width),
                                                nir_ult(&b, gy, height)));

   nir_def *desc_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, desc_va_arg));
   nir_def *dst_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, dst_va_arg));
   nir_def *origin = ac_nir_load_arg(&b, &ac, origin_arg);
   nir_def *pitch = ac_nir_load_arg(&b, &ac, pitch_arg);
   nir_def *bpp = ac_nir_load_arg(&b, &ac, bpp_arg);
   nir_def *slice_lod = ac_nir_load_arg(&b, &ac, slice_lod_arg);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *src_desc = load_sq_img_rsrc(b, desc_va, 0u);
   nir_def *src_x = nir_iadd(&b, nir_iand_imm(&b, origin, 0xFFFF), gx);
   nir_def *src_y = nir_iadd(&b, nir_ushr_imm(&b, origin, 16), gy);
   nir_def *src_slice = nir_iand_imm(&b, slice_lod, 0xFFFF);
   nir_def *src_lod = nir_ushr_imm(&b, slice_lod, 16);
   nir_def *coord = nir_vec4(&b, src_x, src_y, src_slice, zero);

   nir_def *texel = nir_bindless_image_load(&b, 4, 32, src_desc, coord, zero, src_lod,
                                            .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
                                            .format = PIPE_FORMAT_NONE,
                                            .dest_type = nir_type_uint32);

   nir_def *off32 = nir_iadd(&b, nir_imul(&b, gy, pitch), nir_imul(&b, gx, bpp));
   nir_def *addr = nir_iadd(&b, dst_va, nir_u2u64(&b, off32));
   const auto no_acc = static_cast<enum gl_access_qualifier>(0);

   nir_if *if16 = nir_push_if(&b, nir_ieq_imm(&b, bpp, 16));
   nir_store_global(&b, texel, addr, .write_mask = 0xF, .access = no_acc, .align_mul = 16);
   nir_push_else(&b, if16);

   nir_if *if8 = nir_push_if(&b, nir_ieq_imm(&b, bpp, 8));
   nir_store_global(&b, nir_channels(&b, texel, 0x3), addr,
                    .write_mask = 0x3, .access = no_acc, .align_mul = 8);
   nir_push_else(&b, if8);

   nir_if *if4 = nir_push_if(&b, nir_ieq_imm(&b, bpp, 4));
   nir_store_global(&b, nir_channel(&b, texel, 0), addr,
                    .write_mask = 0x1, .access = no_acc, .align_mul = 4);
   nir_push_else(&b, if4);

   nir_if *if2 = nir_push_if(&b, nir_ieq_imm(&b, bpp, 2));
   nir_store_global(&b, nir_u2u16(&b, nir_channel(&b, texel, 0)), addr,
                    .write_mask = 0x1, .access = no_acc, .align_mul = 2);
   nir_push_else(&b, if2);

   nir_store_global(&b, nir_u2u8(&b, nir_channel(&b, texel, 0)), addr,
                    .write_mask = 0x1, .access = no_acc, .align_mul = 1);

   nir_pop_if(&b, if2);
   nir_pop_if(&b, if4);
   nir_pop_if(&b, if8);
   nir_pop_if(&b, if16);

   nir_pop_if(&b, in_bounds);
   return finish_meta_compile(b.shader, rad_info, ac, 9u, true, opts);
}

gm_aco_compiled_shader
gm_meta_compile_tex2d_copy(enum radeon_family family, const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }

   struct ac_shader_args ac = {};
   struct ac_arg desc_va_arg = {}, src_origin_arg = {}, dst_origin_arg = {};
   struct ac_arg extent_arg = {}, src_sl_arg = {}, dst_sl_arg = {};
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &desc_va_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &src_origin_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &dst_origin_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &extent_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &src_sl_arg);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &dst_sl_arg);
   add_gfx12_cs_sys_args(rad_info, ac);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                  "gm_meta_tex2d_copy");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   nir_def *extent = ac_nir_load_arg(&b, &ac, extent_arg);
   nir_def *width = nir_iand_imm(&b, extent, 0xFFFF);
   nir_def *height = nir_ushr_imm(&b, extent, 16);

   nir_if *in_bounds = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, width),
                                                nir_ult(&b, gy, height)));

   nir_def *desc_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, desc_va_arg));
   nir_def *src_desc = load_sq_img_rsrc(b, desc_va, 0u);
   nir_def *dst_desc = load_sq_img_rsrc(b, desc_va, 32u);

   nir_def *src_origin = ac_nir_load_arg(&b, &ac, src_origin_arg);
   nir_def *dst_origin = ac_nir_load_arg(&b, &ac, dst_origin_arg);
   nir_def *src_sl = ac_nir_load_arg(&b, &ac, src_sl_arg);
   nir_def *dst_sl = ac_nir_load_arg(&b, &ac, dst_sl_arg);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *src_coord = nir_vec4(&b, nir_iadd(&b, nir_iand_imm(&b, src_origin, 0xFFFF), gx),
                                 nir_iadd(&b, nir_ushr_imm(&b, src_origin, 16), gy),
                                 nir_iand_imm(&b, src_sl, 0xFFFF), zero);
   nir_def *dst_coord = nir_vec4(&b, nir_iadd(&b, nir_iand_imm(&b, dst_origin, 0xFFFF), gx),
                                 nir_iadd(&b, nir_ushr_imm(&b, dst_origin, 16), gy),
                                 nir_iand_imm(&b, dst_sl, 0xFFFF), zero);

   nir_def *texel = nir_bindless_image_load(&b, 4, 32, src_desc, src_coord, zero,
                                            nir_ushr_imm(&b, src_sl, 16),
                                            .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
                                            .format = PIPE_FORMAT_NONE,
                                            .dest_type = nir_type_uint32);
   nir_bindless_image_store(&b, dst_desc, dst_coord, zero, texel,
                            nir_ushr_imm(&b, dst_sl, 16),
                            .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
                            .format = PIPE_FORMAT_NONE, .src_type = nir_type_uint32);

   nir_pop_if(&b, in_bounds);
   return finish_meta_compile(b.shader, rad_info, ac, 7u, true, opts);
}
