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

namespace {

nir_def *
image_copy_load_mem(nir_builder &b, nir_def *addr, const gm_meta_image_copy_key &key)
{
   const auto no_acc = static_cast<enum gl_access_qualifier>(0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *word[4] = {zero, zero, zero, zero};
   if (key.src_bytes) {
      for (unsigned i = 0; i < key.bpe; ++i) {
         nir_def *byte = nir_u2u32(&b, nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, i),
                                                       .access = no_acc, .align_mul = 1));
         word[i / 4] = nir_ior(&b, word[i / 4], nir_ishl_imm(&b, byte, (i % 4) * 8));
      }
   } else if (key.bpe < 4) {
      word[0] = nir_u2u32(&b, nir_load_global(&b, 1, key.bpe * 8, addr,
                                              .access = no_acc, .align_mul = key.bpe));
   } else {
      nir_def *v = nir_load_global(&b, key.bpe / 4, 32, addr, .access = no_acc, .align_mul = 4);
      for (unsigned i = 0; i < key.bpe / 4u; ++i)
         word[i] = nir_channel(&b, v, i);
   }
   return nir_vec4(&b, word[0], word[1], word[2], word[3]);
}

void
image_copy_store_mem(nir_builder &b, nir_def *texel, nir_def *addr, const gm_meta_image_copy_key &key)
{
   const auto no_acc = static_cast<enum gl_access_qualifier>(0);
   if (key.dst_bytes) {
      for (unsigned i = 0; i < key.bpe; ++i) {
         nir_def *byte = nir_u2u8(&b, nir_ushr_imm(&b, nir_channel(&b, texel, i / 4), (i % 4) * 8));
         nir_store_global(&b, byte, nir_iadd_imm(&b, addr, i),
                          .write_mask = 0x1, .access = no_acc, .align_mul = 1);
      }
   } else if (key.bpe < 4) {
      nir_def *v = nir_u2uN(&b, nir_channel(&b, texel, 0), key.bpe * 8);
      nir_store_global(&b, v, addr, .write_mask = 0x1, .access = no_acc, .align_mul = key.bpe);
   } else {
      const unsigned n = key.bpe / 4u;
      nir_store_global(&b, nir_trim_vector(&b, texel, n), addr,
                       .write_mask = (1u << n) - 1u, .access = no_acc, .align_mul = 4);
   }
}

enum glsl_sampler_dim
image_copy_dim(uint8_t end)
{
   return end == GM_META_COPY_IMG_3D     ? GLSL_SAMPLER_DIM_3D
          : end == GM_META_COPY_IMG_MSAA ? GLSL_SAMPLER_DIM_MS
                                         : GLSL_SAMPLER_DIM_2D;
}

} // namespace

gm_aco_compiled_shader
gm_meta_compile_image_copy(enum radeon_family family, const gm_meta_image_copy_key &key,
                           const gm_meta_compile_options &opts)
{
   gm_aco_compiled_shader err;
   const bool src_mem = key.src == GM_META_COPY_MEM;
   const bool dst_mem = key.dst == GM_META_COPY_MEM;
   const bool msaa = key.src == GM_META_COPY_IMG_MSAA || key.dst == GM_META_COPY_IMG_MSAA;
   if (key.src > GM_META_COPY_IMG_MSAA || key.dst > GM_META_COPY_IMG_MSAA || (src_mem && dst_mem) ||
       (msaa && key.src != key.dst) ||
       (key.bpe != 1 && key.bpe != 2 && key.bpe != 4 && key.bpe != 8 && key.bpe != 16)) {
      err.error = "unsupported image copy variant";
      return err;
   }
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      err.error = "unsupported GFX12 family";
      return err;
   }

   struct ac_shader_args ac = {};
   struct ac_arg table_va_arg = {};
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &table_va_arg);
   add_gfx12_cs_sys_args(rad_info, ac);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                  "gm_meta_image_copy");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   const auto smem_acc = static_cast<enum gl_access_qualifier>(
       ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
   nir_def *table_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, table_va_arg));
   const auto param = [&](unsigned offset) {
      return nir_load_global(&b, 4, 32, nir_iadd_imm(&b, table_va, GM_META_IMAGE_COPY_PARAMS_OFFSET + offset),
                             .access = smem_acc, .align_mul = 16);
   };
   nir_def *vas = param(0);
   nir_def *src_origin = param(16);
   nir_def *dst_origin = param(32);
   nir_def *dims = param(48);
   nir_def *slices = param(64);

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);
   nir_def *gz = nir_channel(&b, gid, 2);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_if *in_bounds = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, nir_channel(&b, dims, 0)),
                                                nir_ult(&b, gy, nir_channel(&b, dims, 1))));

   /* For multisample images the third dispatch axis walks the samples of one layer. */
   nir_def *sample = msaa ? gz : zero;
   const auto coord = [&](nir_def *origin) {
      nir_def *z = nir_channel(&b, origin, 2);
      return nir_vec4(&b, nir_iadd(&b, nir_channel(&b, origin, 0), gx),
                      nir_iadd(&b, nir_channel(&b, origin, 1), gy),
                      msaa ? z : nir_iadd(&b, z, gz), zero);
   };
   const auto address = [&](unsigned va_channels, unsigned row_channel, unsigned slice_channels) {
      nir_def *va = nir_pack_64_2x32(&b, nir_channels(&b, vas, va_channels));
      nir_def *slice = nir_pack_64_2x32(&b, nir_channels(&b, slices, slice_channels));
      nir_def *offset = nir_iadd(
          &b, nir_imul(&b, nir_u2u64(&b, gz), slice),
          nir_iadd(&b, nir_imul(&b, nir_u2u64(&b, gy), nir_u2u64(&b, nir_channel(&b, dims, row_channel))),
                   nir_u2u64(&b, nir_imul_imm(&b, gx, key.bpe))));
      return nir_iadd(&b, va, offset);
   };

   nir_def *texel;
   if (src_mem) {
      texel = image_copy_load_mem(b, address(0x3, 2, 0x3), key);
   } else {
      texel = nir_bindless_image_load(&b, 4, 32, load_sq_img_rsrc(b, table_va, 0u), coord(src_origin),
                                      sample, zero, .image_dim = image_copy_dim(key.src),
                                      .image_array = key.src != GM_META_COPY_IMG_3D,
                                      .format = PIPE_FORMAT_NONE, .dest_type = nir_type_uint32);
   }
   if (dst_mem) {
      image_copy_store_mem(b, texel, address(0xC, 3, 0xC), key);
   } else {
      nir_bindless_image_store(&b, load_sq_img_rsrc(b, table_va, 32u), coord(dst_origin), sample, texel,
                               zero, .image_dim = image_copy_dim(key.dst),
                               .image_array = key.dst != GM_META_COPY_IMG_3D,
                               .format = PIPE_FORMAT_NONE, .src_type = nir_type_uint32);
   }

   nir_pop_if(&b, in_bounds);
   return finish_meta_compile(b.shader, rad_info, ac, 2u, true, opts);
}
