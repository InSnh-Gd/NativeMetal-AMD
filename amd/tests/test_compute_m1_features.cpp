// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// GFX12 native compute compiler feature verification:
//   1. Single-variant software partial_threadgroups (partition-oblivious [256,1,1]
//      grid tiles + partition-observing barrier-safe predication & ballot masking)
//   2. Inline User-SGPR binding ABI (s[0:1] Stage Table, s[2:3] Tier-2 Heap,
//      s[4:15] up to 6 inline 64-bit buffer VAs + K$ coherence)
//   3. Tier-1/Tier-2 argument buffer clamping and Metal 2 compute textures/samplers
//      (1D, 2D, 2DArray, 3D, Cube, Buffer-Texture)
//   4. Built-in nir_builder compute meta shaders (buffer copy/fill, buf<->tex2d,
//      tex2d copy) on both CHIP_GFX1200 and CHIP_GFX1201.

#include "gm_mesa_aco_bridge.h"
#include "gm_nir_meta_compute.h"

#include "gm_air_metadata.h"
#include "gm_air_to_nir.h"
#include "gm_bitcode_reader.h"
#include "gm_mtlb_parser.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

size_t
count_substr(const std::string &haystack, const char *needle)
{
   size_t count = 0;
   size_t pos = 0;
   const size_t nlen = std::strlen(needle);
   while ((pos = haystack.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += nlen;
   }
   return count;
}

bool
has_any_substr(const std::string &s, const std::vector<const char *> &needles)
{
   for (const char *n : needles) {
      if (s.find(n) != std::string::npos)
         return true;
   }
   return false;
}

bool
read_file_bytes(const std::string &path, std::vector<uint8_t> &out)
{
   std::ifstream ifs(path, std::ios::binary);
   if (!ifs)
      return false;
   ifs.seekg(0, std::ios::end);
   const auto sz = ifs.tellg();
   if (sz <= 0)
      return false;
   ifs.seekg(0, std::ios::beg);
   out.resize(static_cast<size_t>(sz));
   return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

nir_def *
make_res_idx(nir_builder &b, uint32_t desc_set, nir_def *slot)
{
   struct _nir_vulkan_resource_index_indices idx = {};
   idx.desc_set = desc_set;
   idx.binding = 0;
   return _nir_build_vulkan_resource_index(&b, 1, 32, slot, idx);
}

/* Build partition-oblivious 3D buffer vec_add using vulkan_resource_index slots 0, 1, 2. */
nir_shader *
build_vec_add_ssbo_nir(const nir_shader_compiler_options *nir_opts, unsigned num_src_bufs = 2)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_vec_add_ssbo");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *idx = nir_iadd(&b, nir_channel(&b, gid, 0),
                           nir_iadd(&b, nir_ishl_imm(&b, nir_channel(&b, gid, 1), 8),
                                    nir_ishl_imm(&b, nir_channel(&b, gid, 2), 16)));
   nir_def *byte_off = nir_ishl_imm(&b, idx, 2);

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned s = 0; s < num_src_bufs; ++s) {
      nir_def *h = make_res_idx(b, 0u, nir_imm_int(&b, static_cast<int>(s)));
      struct _nir_load_ssbo_indices lidx = {};
      lidx.access = ACCESS_NON_WRITEABLE;
      lidx.align_mul = 4;
      nir_def *v = _nir_build_load_ssbo(&b, 1, 32, h, byte_off, lidx);
      acc = (s == 0) ? v : nir_fadd(&b, acc, v);
   }
   nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, static_cast<int>(num_src_bufs)));
   struct _nir_store_ssbo_indices sidx = {};
   sidx.write_mask = 1;
   sidx.align_mul = 4;
   _nir_build_store_ssbo(&b, acc, dst_h, byte_off, sidx);
   return b.shader;
}

/* Build partition-observing compute kernel with shared memory, threadgroup_barrier,
 * global atomic, and simd_ballot (must NOT rewrite workgroup size or guard barrier). */
nir_shader *
build_barrier_ballot_nir(const nir_shader_compiler_options *nir_opts)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_barrier_ballot");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *gid_x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *lid_x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *byte_off = nir_ishl_imm(&b, gid_x, 2);
   nir_def *sh_off = nir_ishl_imm(&b, lid_x, 2);

   nir_def *src_h = make_res_idx(b, 0u, nir_imm_int(&b, 0));
   nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, 1));
   nir_def *cnt_h = make_res_idx(b, 0u, nir_imm_int(&b, 2));

   struct _nir_load_ssbo_indices lidx = {};
   lidx.access = ACCESS_NON_WRITEABLE;
   lidx.align_mul = 4;
   nir_def *val = _nir_build_load_ssbo(&b, 1, 32, src_h, byte_off, lidx);

   nir_store_shared(&b, val, sh_off, .base = 0, .write_mask = 1, .align_mul = 4);

   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL),
               .memory_modes = nir_var_mem_shared);

   nir_def *peer_off = nir_ishl_imm(&b, nir_ixor(&b, lid_x, nir_imm_int(&b, 1)), 2);
   nir_def *peer = nir_load_shared(&b, 1, 32, peer_off, .base = 0, .align_mul = 4);

   nir_def *pred = nir_flt(&b, val, peer);
   nir_def *ballot = nir_ballot(&b, 1, 32, pred);
   nir_def *active_votes = nir_bit_count(&b, ballot);

   nir_def *sum = nir_fadd(&b, peer, nir_u2f32(&b, active_votes));
   struct _nir_store_ssbo_indices sidx = {};
   sidx.write_mask = 1;
   sidx.align_mul = 4;
   _nir_build_store_ssbo(&b, sum, dst_h, byte_off, sidx);

   nir_def *old_cnt = nir_ssbo_atomic(&b, 32, cnt_h, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                      .atomic_op = nir_atomic_op_iadd);
   (void)old_cnt;
   return b.shader;
}

/* Build K$ coherence kernel: reads slot 0 as device SSBO and slot 1 as constant UBO. */
nir_shader *
build_kcache_coherence_nir(const nir_shader_compiler_options *nir_opts)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_kcache_coherence");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid_x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *dev_h = make_res_idx(b, 0u, nir_imm_int(&b, 0));
   nir_def *const_h = make_res_idx(b, 0u, nir_imm_int(&b, 1));
   nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, 2));

   /* Uniform offset on device const buffer: MUST stay VMEM (global_load), never s_load! */
   struct _nir_load_ssbo_indices lidx = {};
   lidx.access = ACCESS_NON_WRITEABLE;
   lidx.align_mul = 4;
   nir_def *dev_u = _nir_build_load_ssbo(&b, 1, 32, dev_h, nir_imm_int(&b, 0), lidx);

   /* Uniform offset on Metal constant buffer (UBO): allowed to use scalar s_load. */
   struct _nir_load_ubo_indices uidx = {};
   uidx.align_mul = 4;
   uidx.range = 256;
   nir_def *const_u = _nir_build_load_ubo(&b, 1, 32, const_h, nir_imm_int(&b, 0), uidx);

   nir_def *out_v = nir_fadd(&b, dev_u, const_u);
   struct _nir_store_ssbo_indices sidx = {};
   sidx.write_mask = 1;
   sidx.align_mul = 4;
   _nir_build_store_ssbo(&b, out_v, dst_h, nir_ishl_imm(&b, gid_x, 2), sidx);
   return b.shader;
}

/* Build Tier-2 bindless texture + sampler compute shader with dynamic gpuResourceID. */
nir_shader *
build_tier2_argbuf_tex_nir(const nir_shader_compiler_options *nir_opts)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_tier2_argbuf_tex");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   /* Load dynamic gpuResourceID from Tier-2 argument buffer at slot 0. */
   nir_def *argbuf_h = make_res_idx(b, 0u, nir_imm_int(&b, 0));
   struct _nir_load_ssbo_indices lidx = {};
   lidx.access = ACCESS_NON_WRITEABLE;
   lidx.align_mul = 4;
   nir_def *tex_id = _nir_build_load_ssbo(&b, 1, 32, argbuf_h, nir_imm_int(&b, 0), lidx);
   nir_def *samp_id = _nir_build_load_ssbo(&b, 1, 32, argbuf_h, nir_imm_int(&b, 4), lidx);

   nir_def *tex_h = make_res_idx(b, 2u, tex_id);
   nir_def *samp_h = make_res_idx(b, 3u, samp_id);

   nir_def *uv = nir_vec2(&b, nir_fmul_imm(&b, nir_u2f32(&b, gx), 0.015625f),
                          nir_fmul_imm(&b, nir_u2f32(&b, gy), 0.015625f));
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = false;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, 1));
   nir_def *flat = nir_iadd(&b, gx, nir_ishl_imm(&b, gy, 6));
   struct _nir_store_ssbo_indices sidx = {};
   sidx.write_mask = 0xF;
   sidx.align_mul = 16;
   _nir_build_store_ssbo(&b, &tex->def, dst_h, nir_ishl_imm(&b, flat, 4), sidx);
   return b.shader;
}

/* Build Metal 2 compute texture shader covering 1D / 2D / 2DArray / 3D / Cube / Buffer-Tex. */
nir_shader *
build_texture_dim_nir(const nir_shader_compiler_options *nir_opts,
                      enum glsl_sampler_dim dim,
                      bool is_array,
                      bool use_sampler,
                      bool use_write,
                      bool query_size,
                      uint32_t tex_slot)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_test_tex_dim");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);
   nir_def *gz = nir_channel(&b, gid, 2);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *src_tex_h = make_res_idx(b, 0u, nir_imm_int(&b, static_cast<int>(tex_slot)));
   nir_def *dst_tex_h = make_res_idx(b, 0u, nir_imm_int(&b, static_cast<int>(tex_slot + 1u)));
   nir_def *samp_h = make_res_idx(b, 0u, nir_imm_int(&b, 160));

   nir_def *val = nullptr;
   if (use_sampler) {
      unsigned ccomps = (dim == GLSL_SAMPLER_DIM_1D)
                            ? (is_array ? 2u : 1u)
                            : ((dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE ||
                                (dim == GLSL_SAMPLER_DIM_2D && is_array))
                                   ? 3u
                                   : 2u);
      nir_def *fx = nir_fmul_imm(&b, nir_u2f32(&b, gx), 0.015625f);
      nir_def *fy = nir_fmul_imm(&b, nir_u2f32(&b, gy), 0.015625f);
      nir_def *fz = nir_fadd_imm(&b, nir_fmul_imm(&b, nir_u2f32(&b, gz), 0.25f), 0.5f);
      nir_def *coord = (ccomps == 1) ? fx : ((ccomps == 2) ? nir_vec2(&b, fx, fy) : nir_vec3(&b, fx, fy, fz));

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = dim;
      tex->is_array = is_array;
      tex->coord_components = static_cast<uint8_t>(ccomps);
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, src_tex_h);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      val = &tex->def;
   } else {
      unsigned ccomps = (dim == GLSL_SAMPLER_DIM_1D || dim == GLSL_SAMPLER_DIM_BUF)
                            ? (is_array ? 2u : 1u)
                            : ((dim == GLSL_SAMPLER_DIM_3D || (dim == GLSL_SAMPLER_DIM_2D && is_array))
                                   ? 3u
                                   : 2u);
      nir_def *coord = (ccomps == 1) ? gx : ((ccomps == 2) ? nir_vec2(&b, gx, gy) : nir_vec3(&b, gx, gy, gz));
      const unsigned nsrcs = (dim == GLSL_SAMPLER_DIM_BUF) ? 2u : 3u;
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, nsrcs);
      tex->op = nir_texop_txf;
      tex->sampler_dim = dim;
      tex->is_array = is_array;
      tex->coord_components = static_cast<uint8_t>(ccomps);
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, src_tex_h);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      if (dim != GLSL_SAMPLER_DIM_BUF)
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, zero);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      val = &tex->def;
   }

   if (query_size) {
      nir_tex_instr *txs = nir_tex_instr_create(b.shader, (dim == GLSL_SAMPLER_DIM_BUF) ? 1u : 2u);
      txs->op = nir_texop_txs;
      txs->sampler_dim = dim;
      txs->is_array = is_array;
      txs->dest_type = nir_type_uint32;
      txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, src_tex_h);
      if (dim != GLSL_SAMPLER_DIM_BUF)
         txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, zero);
      const unsigned dsz = nir_tex_instr_dest_size(txs);
      nir_def_init(&txs->instr, &txs->def, dsz, 32);
      nir_builder_instr_insert(&b, &txs->instr);
      nir_def *dim0 = (dsz > 1) ? nir_channel(&b, &txs->def, 0) : &txs->def;
      nir_def *scale = nir_u2f32(&b, dim0);
      val = nir_fadd(&b, val, nir_vec4(&b, scale, scale, scale, scale));
   }

   if (use_write) {
      nir_def *coord4 = nir_vec4(&b, gx, gy, gz, zero);
      nir_bindless_image_store(&b, dst_tex_h, coord4, zero, val, zero,
                               .image_dim = dim, .image_array = is_array,
                               .format = PIPE_FORMAT_NONE, .src_type = nir_type_float32);
   } else {
      nir_def *dst_h = make_res_idx(b, 0u, nir_imm_int(&b, 0));
      nir_def *flat = nir_iadd(&b, gx, nir_ishl_imm(&b, gy, 6));
      struct _nir_store_ssbo_indices sidx = {};
      sidx.write_mask = 0xF;
      sidx.align_mul = 16;
      _nir_build_store_ssbo(&b, val, dst_h, nir_ishl_imm(&b, flat, 4), sidx);
   }
   return b.shader;
}

int
test_partial_threadgroups(const struct radeon_info &rad_info,
                          const nir_shader_compiler_options &nir_opts,
                          const char *family_name,
                          const std::string &bc_path)
{
   /* 1A. Partition-oblivious compute NIR -> fixed [256,1,1] grid tiles + early exit. */
   {
      nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 2);
      if (!gm_mesa_is_partition_oblivious(nir)) {
         std::fprintf(stderr, "FAIL: %s vec_add must be partition-oblivious\n", family_name);
         ralloc_free(nir);
         return 1;
      }

      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.partial_threadgroups = true;
      copts.enable_inline_buffer_sgprs = true;
      copts.record_asm = true;

      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      if (!res.ok || !res.has_partial_tg_guard || !res.uses_grid_tiles ||
          res.lowered_workgroup_size[0] != 256u || res.lowered_workgroup_size[1] != 1u ||
          res.lowered_workgroup_size[2] != 1u || res.wave_size != 64u ||
          res.config.scratch_bytes_per_wave != 0u ||
          res.disasm.find("s_cbranch") == std::string::npos ||
          res.disasm.find("0x190") == std::string::npos) {
         std::fprintf(stderr,
                      "FAIL: %s partial_tg oblivious: ok=%d guard=%d tiles=%d wg=[%u,%u,%u] "
                      "wave=%u scratch=%u err=%s\n%s\n",
                      family_name, res.ok, res.has_partial_tg_guard, res.uses_grid_tiles,
                      res.lowered_workgroup_size[0], res.lowered_workgroup_size[1],
                      res.lowered_workgroup_size[2], res.wave_size,
                      res.config.scratch_bytes_per_wave, res.error.c_str(), res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s partial_tg oblivious]: tiles=1 wg=[256,1,1] wave=%u vgpr=%u sgpr=%u "
                  "scratch=%u code_dw=%zu inline_mask=0x%x\n",
                  family_name, res.wave_size, res.config.num_vgprs, res.config.num_sgprs,
                  res.config.scratch_bytes_per_wave, res.code.size(), res.inline_buffer_mask);
   }

   /* 1B. Partition-observing kernel with threadgroup_barrier + shared + atomic + simd_ballot. */
   {
      nir_shader *nir = build_barrier_ballot_nir(&nir_opts);
      if (gm_mesa_is_partition_oblivious(nir)) {
         std::fprintf(stderr, "FAIL: %s barrier+ballot kernel must be partition-observing\n",
                      family_name);
         ralloc_free(nir);
         return 1;
      }

      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.requires_simdgroup_32 = true;
      copts.partial_threadgroups = true;
      copts.enable_inline_buffer_sgprs = true;
      copts.record_asm = true;

      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      const bool has_barrier = has_any_substr(res.disasm, {"s_barrier", "s_barrier_wait"});
      if (!res.ok || !res.has_partial_tg_guard || res.uses_grid_tiles ||
          res.lowered_workgroup_size[0] != 64u || res.wave_size != 32u ||
          res.config.lds_size < 256u || res.config.scratch_bytes_per_wave != 0u || !has_barrier) {
         std::fprintf(stderr,
                      "FAIL: %s partial_tg observing: ok=%d guard=%d tiles=%d wg=%u wave=%u "
                      "lds=%u scratch=%u barrier=%d err=%s\n%s\n",
                      family_name, res.ok, res.has_partial_tg_guard, res.uses_grid_tiles,
                      res.lowered_workgroup_size[0], res.wave_size, res.config.lds_size,
                      res.config.scratch_bytes_per_wave, has_barrier, res.error.c_str(),
                      res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s partial_tg observing+barrier]: tiles=0 wg=[64,1,1] wave=%u vgpr=%u "
                  "sgpr=%u lds=%u scratch=%u code_dw=%zu\n",
                  family_name, res.wave_size, res.config.num_vgprs, res.config.num_sgprs,
                  res.config.lds_size, res.config.scratch_bytes_per_wave, res.code.size());
   }

   /* 1C. AIR bitcode -> NIR -> ACO with partial_threadgroups=true on real fixture if provided. */
   if (!bc_path.empty()) {
      std::vector<uint8_t> bc;
      if (!read_file_bytes(bc_path, bc)) {
         std::fprintf(stderr, "FAIL: cannot read bitcode fixture %s\n", bc_path.c_str());
         return 1;
      }
      gm::air::AirModule mod;
      std::string err;
      if (!gm::air::parse_air_bitcode(bc.data(), bc.size(), mod, err) ||
          !gm::air::parse_air_metadata(mod, err)) {
         std::fprintf(stderr, "FAIL: AIR parse failed: %s\n", err.c_str());
         return 1;
      }
      const gm::air::AirEntryPointMeta *ep = nullptr;
      for (const auto &e : mod.entries) {
         if (e.func_name == "vec_add_kernel") {
            ep = &e;
            break;
         }
      }
      if (!ep) {
         std::fprintf(stderr, "FAIL: vec_add_kernel not found in %s\n", bc_path.c_str());
         return 1;
      }
      gm::air::GmAirCompilerOptions air_copts;
      air_copts.nir_options = &nir_opts;
      gm::air::GmAirCompileOptions air_lopts;
      air_lopts.bindless = true;
      air_lopts.partial_threadgroups = true;
      air_lopts.local_size_override[0] = 64u;
      air_lopts.local_size_override[1] = 1u;
      air_lopts.local_size_override[2] = 1u;

      gm::air::GmAirNirOutput lowered = gm::air::lower_air_to_nir(air_copts, mod, *ep, air_lopts);
      if (lowered.status != gm::air::GM_AIR_OK || !lowered.nir ||
          !lowered.meta.uses_grid_tiles || !lowered.meta.has_partial_tg_guard ||
          lowered.meta.local_size[0] != 256u) {
         std::fprintf(stderr, "FAIL: AIR partial_tg lowering: status=%d tiles=%d guard=%d ls=%u err=%s\n",
                      static_cast<int>(lowered.status), lowered.meta.uses_grid_tiles,
                      lowered.meta.has_partial_tg_guard, lowered.meta.local_size[0],
                      lowered.error_detail.c_str());
         if (lowered.nir)
            ralloc_free(lowered.nir);
         return 1;
      }

      gm_aco_compute_compile_options aco_opts;
      aco_opts.family = rad_info.family;
      aco_opts.partial_threadgroups = true;
      aco_opts.enable_inline_buffer_sgprs = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(lowered.nir, &rad_info, aco_opts);
      ralloc_free(lowered.nir);
      if (!res.ok || !res.uses_grid_tiles || !res.has_partial_tg_guard ||
          res.lowered_workgroup_size[0] != 256u || res.inline_buffer_mask != 0x7u) {
         std::fprintf(stderr, "FAIL: AIR partial_tg ACO: ok=%d tiles=%d guard=%d mask=0x%x err=%s\n",
                      res.ok, res.uses_grid_tiles, res.has_partial_tg_guard,
                      res.inline_buffer_mask, res.error.c_str());
         return 1;
      }
      std::printf("PASS [%s AIR vec_add partial_tg]: tiles=1 wg=[256,1,1] inline_mask=0x%x "
                  "user_sgprs=%u vgpr=%u code_dw=%zu\n",
                  family_name, res.inline_buffer_mask, res.num_user_sgprs, res.config.num_vgprs,
                  res.code.size());
   }
   return 0;
}

int
test_inline_sgpr_and_kcache(const struct radeon_info &rad_info,
                            const nir_shader_compiler_options &nir_opts,
                            const char *family_name)
{
   /* 2A. Compare Stage Table vs Inline User-SGPRs on 3-buffer vec_add (slots 0, 1, 2). */
   GmAcoComputeResult table_res;
   {
      nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 2);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = false;
      table_res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);
      if (!table_res.ok || table_res.inline_buffer_mask != 0u || table_res.num_inline_buffers != 0u) {
         std::fprintf(stderr, "FAIL: %s stage-table baseline failed: %s\n",
                      family_name, table_res.error.c_str());
         return 1;
      }
   }

   GmAcoComputeResult inline_res;
   {
      nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 2);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = true;
      inline_res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);
      if (!inline_res.ok || inline_res.inline_buffer_mask != 0x7u ||
          inline_res.num_inline_buffers != 3u || inline_res.num_user_sgprs != 10u ||
          inline_res.inline_buffer_slots[0] != 0u || inline_res.inline_buffer_slots[1] != 1u ||
          inline_res.inline_buffer_slots[2] != 2u) {
         std::fprintf(stderr, "FAIL: %s inline-sgpr reflection mismatch: mask=0x%x n=%u usgpr=%u\n",
                      family_name, inline_res.inline_buffer_mask, inline_res.num_inline_buffers,
                      inline_res.num_user_sgprs);
         return 1;
      }
   }

   const size_t table_sloads = count_substr(table_res.disasm, "s_load_");
   const size_t inline_sloads = count_substr(inline_res.disasm, "s_load_");
   if (table_sloads == 0 || inline_sloads != 0 || inline_sloads >= table_sloads) {
      std::fprintf(stderr, "FAIL: %s expected inline s_load=0 < table s_load=%zu (got %zu)\n"
                           "--- inline disasm ---\n%s\n",
                   family_name, table_sloads, inline_sloads, inline_res.disasm.c_str());
      return 1;
   }
   std::printf("PASS [%s inline SGPR vec_add]: s_load %zu -> %zu, code_dw %zu -> %zu, "
               "vgpr=%u sgpr=%u user_sgprs=%u mask=0x%x\n",
               family_name, table_sloads, inline_sloads, table_res.code.size(),
               inline_res.code.size(), inline_res.config.num_vgprs, inline_res.config.num_sgprs,
               inline_res.num_user_sgprs, inline_res.inline_buffer_mask);

   /* 2B. 8-buffer kernel (slots 0..7): slots 0..5 inline in s[4:15], slots 6..7 via s[0:1]. */
   {
      nir_shader *nir = build_vec_add_ssbo_nir(&nir_opts, 7);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      const size_t sloads = count_substr(res.disasm, "s_load_");
      if (!res.ok || res.inline_buffer_mask != 0x3Fu || res.num_inline_buffers != 6u ||
          res.num_user_sgprs != 16u || !res.uses_stage_table || sloads == 0u ||
          res.config.scratch_bytes_per_wave != 0u) {
         std::fprintf(stderr,
                      "FAIL: %s 8-buffer inline+spill: ok=%d mask=0x%x n=%u usgpr=%u tbl=%d "
                      "sloads=%zu scratch=%u\n",
                      family_name, res.ok, res.inline_buffer_mask, res.num_inline_buffers,
                      res.num_user_sgprs, res.uses_stage_table, sloads,
                      res.config.scratch_bytes_per_wave);
         return 1;
      }
      std::printf("PASS [%s 8-buffer hybrid ABI]: mask=0x%x inline=%u user_sgprs=%u "
                  "stage_table_sloads=%zu vgpr=%u code_dw=%zu\n",
                  family_name, res.inline_buffer_mask, res.num_inline_buffers, res.num_user_sgprs,
                  sloads, res.config.num_vgprs, res.code.size());
   }

   /* 2C. K$ coherence: device const (SSBO) stays VMEM global_load, constant (UBO) uses s_load. */
   {
      nir_shader *nir = build_kcache_coherence_nir(&nir_opts);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      const bool has_vmem_load = has_any_substr(res.disasm, {"global_load_b32", "global_load_dword"});
      const bool has_smem_load = (res.disasm.find("s_load_") != std::string::npos);
      if (!res.ok || !has_vmem_load || !has_smem_load) {
         std::fprintf(stderr, "FAIL: %s K$ coherence: ok=%d vmem=%d smem=%d\n%s\n",
                      family_name, res.ok, has_vmem_load, has_smem_load, res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s K$ coherence]: device_const=VMEM(global_load) constant=SMEM(s_load) "
                  "vgpr=%u code_dw=%zu\n",
                  family_name, res.config.num_vgprs, res.code.size());
   }
   return 0;
}

int
test_tier2_and_textures(const struct radeon_info &rad_info,
                        const nir_shader_compiler_options &nir_opts,
                        const char *family_name)
{
   /* 3A. Tier-2 dynamic gpuResourceID clamping: runtime s[2:3] + Stage Table fallback. */
   for (uint32_t clamp_cnt : {0u, 1024u}) {
      nir_shader *nir = build_tier2_argbuf_tex_nir(&nir_opts);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = true;
      copts.tier2_desc_heap_count = clamp_cnt;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      const bool has_min = has_any_substr(res.disasm, {"v_min_u32", "s_min_u32"});
      const bool has_sample = has_any_substr(res.disasm, {"image_sample"});
      if (!res.ok || !res.uses_tier2_heap || !has_min || !has_sample ||
          res.config.scratch_bytes_per_wave != 0u) {
         std::fprintf(stderr,
                      "FAIL: %s Tier-2 clamp(cnt=%u): ok=%d tier2=%d min=%d sample=%d scratch=%u\n%s\n",
                      family_name, clamp_cnt, res.ok, res.uses_tier2_heap, has_min, has_sample,
                      res.config.scratch_bytes_per_wave, res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s Tier-2 clamp=%u]: tier2=1 min_clamp=1 image_sample=1 vgpr=%u code_dw=%zu\n",
                  family_name, clamp_cnt, res.config.num_vgprs, res.code.size());
   }

   /* 3B. Metal 2 compute textures across 1D, 2D, 2DArray, 3D, Cube, Buffer-Tex, Tier-1 ArgBuf. */
   struct TexCase {
      const char *label;
      enum glsl_sampler_dim dim;
      bool is_array;
      bool use_sampler;
      bool use_write;
      bool query_size;
      uint32_t tex_slot;
      const char *expect_isa;
   };
   const TexCase cases[] = {
       {"tex1d_rw_size", GLSL_SAMPLER_DIM_1D, false, false, true, true, 32u, "image_store"},
       {"tex2d_sample_write", GLSL_SAMPLER_DIM_2D, false, true, true, true, 32u, "image_sample"},
       {"tex2d_array_sample", GLSL_SAMPLER_DIM_2D, true, true, true, false, 34u, "image_sample"},
       {"tex3d_rw_size", GLSL_SAMPLER_DIM_3D, false, false, true, true, 36u, "image_store"},
       {"tex3d_sample", GLSL_SAMPLER_DIM_3D, false, true, false, false, 36u, "image_sample"},
       {"tex_cube_sample", GLSL_SAMPLER_DIM_CUBE, false, true, false, false, 38u, "v_cube"},
       {"tex_buffer_rw", GLSL_SAMPLER_DIM_BUF, false, false, true, true, 40u, "buffer_store"},
       {"tier1_argbuf_tex2d", GLSL_SAMPLER_DIM_2D, false, true, false, true, 256u, "image_sample"},
   };

   for (const auto &tc : cases) {
      nir_shader *nir = build_texture_dim_nir(&nir_opts, tc.dim, tc.is_array, tc.use_sampler,
                                              tc.use_write, tc.query_size, tc.tex_slot);
      gm_aco_compute_compile_options copts;
      copts.family = rad_info.family;
      copts.enable_inline_buffer_sgprs = true;
      GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
      ralloc_free(nir);

      if (!res.ok || res.config.scratch_bytes_per_wave != 0u ||
          res.disasm.find(tc.expect_isa) == std::string::npos) {
         std::fprintf(stderr, "FAIL: %s %s: ok=%d scratch=%u expect=%s err=%s\n%s\n",
                      family_name, tc.label, res.ok, res.config.scratch_bytes_per_wave,
                      tc.expect_isa, res.error.c_str(), res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s %s]: wave=%u vgpr=%u sgpr=%u scratch=0 code_dw=%zu\n",
                  family_name, tc.label, res.wave_size, res.config.num_vgprs,
                  res.config.num_sgprs, res.code.size());
   }
   return 0;
}

int
test_meta_shaders(enum radeon_family family, const char *family_name)
{
   struct MetaCase {
      const char *name;
      gm_aco_compiled_shader (*fn)(enum radeon_family, const gm_meta_compile_options &);
      uint8_t expect_user_sgprs;
      uint32_t expect_wg[3];
      std::vector<std::vector<const char *>> expect_isa_groups;
   };
   const MetaCase cases[] = {
       {"buffer_copy", gm_meta_compile_buffer_copy, 6u, {64, 1, 1},
        {{"global_load_dwordx4", "global_load_b128"},
         {"global_store_dwordx4", "global_store_b128"},
         {"global_store_byte", "global_store_b8"}}},
       {"buf_copy_plane4", gm_meta_compile_buf_copy_plane4, 2u, {64, 1, 1},
        {{"s_load_dwordx8", "s_load_b256", "s_load_dwordx4", "s_load_b128"},
         {"global_load_dword", "global_load_b32"},
         {"global_store_dword", "global_store_b32"}}},
       {"buffer_fill", gm_meta_compile_buffer_fill, 5u, {64, 1, 1},
        {{"global_store_dwordx4", "global_store_b128"},
         {"global_store_byte", "global_store_b8"}}},
       {"buf_to_tex2d", gm_meta_compile_buf_to_tex2d, 9u, {8, 8, 1},
        {{"s_load_dwordx8", "s_load_b256"}, {"image_store"}}},
       {"tex2d_to_buf", gm_meta_compile_tex2d_to_buf, 9u, {8, 8, 1},
        {{"s_load_dwordx8", "s_load_b256"}, {"image_load"}}},
       {"tex2d_copy", gm_meta_compile_tex2d_copy, 7u, {8, 8, 1},
        {{"image_load"}, {"image_store"}}},
   };

   gm_meta_compile_options mopts;
   mopts.record_asm = true;

   for (const auto &mc : cases) {
      GmAcoComputeResult res = mc.fn(family, mopts);
      bool isa_ok = true;
      for (const auto &grp : mc.expect_isa_groups) {
         if (!has_any_substr(res.disasm, grp)) {
            isa_ok = false;
            break;
         }
      }
      if (!res.ok || res.wave_size != 64u || res.config.lds_size != 0u ||
          res.config.scratch_bytes_per_wave != 0u || res.config.spilled_vgprs != 0u ||
          res.num_user_sgprs != mc.expect_user_sgprs ||
          res.lowered_workgroup_size[0] != mc.expect_wg[0] ||
          res.lowered_workgroup_size[1] != mc.expect_wg[1] ||
          res.lowered_workgroup_size[2] != mc.expect_wg[2] || !isa_ok) {
         std::fprintf(stderr,
                      "FAIL: %s meta %s: ok=%d wave=%u lds=%u scratch=%u spV=%u usgpr=%u "
                      "wg=[%u,%u,%u] isa_ok=%d err=%s\n%s\n",
                      family_name, mc.name, res.ok, res.wave_size, res.config.lds_size,
                      res.config.scratch_bytes_per_wave, res.config.spilled_vgprs,
                      res.num_user_sgprs, res.lowered_workgroup_size[0],
                      res.lowered_workgroup_size[1], res.lowered_workgroup_size[2], isa_ok,
                      res.error.c_str(), res.disasm.c_str());
         return 1;
      }
      std::printf("PASS [%s meta %s]: wave=%u wg=[%u,%u,%u] usgpr=%u vgpr=%u sgpr=%u "
                  "spV=%u scratch=0 code_dw=%zu\n",
                  family_name, mc.name, res.wave_size, res.lowered_workgroup_size[0],
                  res.lowered_workgroup_size[1], res.lowered_workgroup_size[2],
                  res.num_user_sgprs, res.config.num_vgprs, res.config.num_sgprs,
                  res.config.spilled_vgprs, res.code.size());
   }

   /* Verify direct NIR builder entrypoint produces valid NIR with zero spills ABI. */
   {
      struct radeon_info rad = {};
      nir_shader_compiler_options nir_opts = {};
      if (!gm_mesa_init_gfx12_target(family, &rad, &nir_opts)) {
         std::fprintf(stderr, "FAIL: %s init target for buf_copy_plane4 NIR check\n", family_name);
         return 1;
      }
      struct ac_shader_args ac = {};
      nir_shader *nir = gm_nir_meta_build_buf_copy_plane4(&nir_opts, &rad, &ac);
      if (!nir) {
         std::fprintf(stderr, "FAIL: %s gm_nir_meta_build_buf_copy_plane4 returned null\n", family_name);
         return 1;
      }
      nir_validate_shader(nir, "test_meta_shaders: buf_copy_plane4");
      const bool ok_nir = (nir->info.stage == MESA_SHADER_COMPUTE) &&
                          (nir->info.workgroup_size[0] == 64u) &&
                          (nir->info.workgroup_size[1] == 1u) &&
                          (nir->info.workgroup_size[2] == 1u);
      ralloc_free(nir);
      if (!ok_nir) {
         std::fprintf(stderr, "FAIL: %s buf_copy_plane4 NIR metadata mismatch\n", family_name);
         return 1;
      }
   }
   return 0;
}

} // namespace

int
main(int argc, char **argv)
{
   std::string bc_path;
   for (int i = 1; i + 1 < argc; ++i) {
      if (std::strcmp(argv[i], "--bc") == 0)
         bc_path = argv[++i];
   }

   const struct {
      enum radeon_family family;
      const char *name;
   } targets[] = {
       {CHIP_GFX1200, "gfx1200"},
       {CHIP_GFX1201, "gfx1201"},
   };

   for (const auto &t : targets) {
      struct radeon_info rad_info = {};
      nir_shader_compiler_options nir_opts = {};
      if (!gm_mesa_init_gfx12_target(t.family, &rad_info, &nir_opts)) {
         std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(%s)\n", t.name);
         return 1;
      }
      if (test_partial_threadgroups(rad_info, nir_opts, t.name, bc_path) != 0)
         return 1;
      if (test_inline_sgpr_and_kcache(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_tier2_and_textures(rad_info, nir_opts, t.name) != 0)
         return 1;
      if (test_meta_shaders(t.family, t.name) != 0)
         return 1;
   }

   std::printf("ALL GFX12 COMPUTE FEATURE & META SHADER TESTS PASSED (gfx1200 + gfx1201)\n");
   return 0;
}
