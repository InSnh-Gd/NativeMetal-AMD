// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
#include "gm_nir_meta_internal.h"

using namespace gm::meta_detail;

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

nir_shader *
gm_nir_meta_build_buf_copy_plane4(const nir_shader_compiler_options *nir_opts,
                                  const struct radeon_info *rad_info,
                                  struct ac_shader_args *out_ac)
{
   if (!nir_opts || !rad_info || !out_ac)
      return nullptr;

   *out_ac = ac_shader_args{};
   struct ac_arg push_va_arg = {};
   ac_add_arg(out_ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &push_va_arg);
   add_gfx12_cs_sys_args(*rad_info, *out_ac);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_meta_buf_copy_plane4");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const auto smem_acc = static_cast<enum gl_access_qualifier>(
       ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
   nir_def *push_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, out_ac, push_va_arg));

   /* Load 64-byte gm_buf_copy_plane4_push via SMEM (offsets 0..44). */
   nir_def *va_pair = nir_load_global(&b, 4, 32, push_va, .access = smem_acc, .align_mul = 16);
   nir_def *src_va = nir_pack_64_2x32(&b, nir_channels(&b, va_pair, 0x3));
   nir_def *dst_va = nir_pack_64_2x32(&b, nir_channels(&b, va_pair, 0xC));

   nir_def *dims = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, push_va, 16),
                                   .access = smem_acc, .align_mul = 16);
   nir_def *row_dwords = nir_channel(&b, dims, 0);
   nir_def *row_count = nir_channel(&b, dims, 1);
   nir_def *src_row_pitch_dw = nir_channel(&b, dims, 2);
   nir_def *dst_row_pitch_dw = nir_channel(&b, dims, 3);

   nir_def *slices_and_flags = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, push_va, 32),
                                               .access = smem_acc, .align_mul = 16);
   nir_def *src_slice_pitch_dw = nir_channel(&b, slices_and_flags, 0);
   nir_def *dst_slice_pitch_dw = nir_channel(&b, slices_and_flags, 1);
   nir_def *slice_count = nir_channel(&b, slices_and_flags, 2);

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);

   nir_def *in_xy = nir_iand(&b, nir_ult(&b, x, row_dwords), nir_ult(&b, y, row_count));
   nir_if *in_bounds = nir_push_if(&b, nir_iand(&b, in_xy, nir_ult(&b, z, slice_count)));

   nir_def *x64 = nir_u2u64(&b, x);
   nir_def *y64 = nir_u2u64(&b, y);
   nir_def *z64 = nir_u2u64(&b, z);

   nir_def *src_elem = nir_iadd(
       &b, nir_iadd(&b, nir_imul(&b, z64, nir_u2u64(&b, src_slice_pitch_dw)),
                    nir_imul(&b, y64, nir_u2u64(&b, src_row_pitch_dw))),
       x64);
   nir_def *dst_elem = nir_iadd(
       &b, nir_iadd(&b, nir_imul(&b, z64, nir_u2u64(&b, dst_slice_pitch_dw)),
                    nir_imul(&b, y64, nir_u2u64(&b, dst_row_pitch_dw))),
       x64);

   nir_def *src_addr = nir_iadd(&b, src_va, nir_ishl_imm(&b, src_elem, 2));
   nir_def *dst_addr = nir_iadd(&b, dst_va, nir_ishl_imm(&b, dst_elem, 2));

   const auto no_acc = static_cast<enum gl_access_qualifier>(0);
   nir_def *val = nir_load_global(&b, 1, 32, src_addr, .access = no_acc, .align_mul = 4);
   nir_store_global(&b, val, dst_addr, .write_mask = 0x1, .access = no_acc, .align_mul = 4);

   nir_pop_if(&b, in_bounds);
   return b.shader;
}

gm_aco_compiled_shader
gm_meta_compile_buf_copy_plane4(enum radeon_family family, const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }

   struct ac_shader_args ac = {};
   nir_shader *nir = gm_nir_meta_build_buf_copy_plane4(&nir_opts, &rad_info, &ac);
   if (!nir) {
      gm_aco_compiled_shader err;
      err.error = "failed to build gm_meta_buf_copy_plane4 NIR";
      return err;
   }
   return finish_meta_compile(nir, rad_info, ac, 2u, false, opts);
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

