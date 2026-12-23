// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors

#include "gm_nir_meta_gfx.h"

namespace {

nir_shader *
build_fullscreen_tri_vs_nir(const nir_shader_compiler_options *nir_opts, bool export_uv)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, nir_opts,
                                                  "gm_meta_fullscreen_tri_vs");
   b.shader->info.internal = true;

   /* vid in {0, 1, 2}:
    *   0 -> (-1, -1), uv = (0, 0)
    *   1 -> ( 3, -1), uv = (2, 0)
    *   2 -> (-1,  3), uv = (0, 2)
    */
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, vid, 1),
                          nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
   nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, vid, 2),
                          nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
   nir_def *pos = nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));

   struct _nir_store_output_indices pos_idx = {};
   pos_idx.base = 0;
   pos_idx.range = 1;
   pos_idx.write_mask = 0xFu;
   pos_idx.component = 0;
   pos_idx.src_type = nir_type_float32;
   pos_idx.io_semantics.location = VARYING_SLOT_POS;
   pos_idx.io_semantics.num_slots = 1;
   _nir_build_store_output(&b, pos, nir_imm_int(&b, 0), pos_idx);
   b.shader->num_outputs = 1;

   if (export_uv) {
      nir_def *u = nir_fmul_imm(&b, nir_fadd_imm(&b, x, 1.0f), 0.5f);
      nir_def *v = nir_fmul_imm(&b, nir_fadd_imm(&b, y, 1.0f), 0.5f);
      nir_def *uv = nir_vec2(&b, u, v);

      struct _nir_store_output_indices uv_idx = {};
      uv_idx.base = 1;
      uv_idx.range = 1;
      uv_idx.write_mask = 0x3u;
      uv_idx.component = 0;
      uv_idx.src_type = nir_type_float32;
      uv_idx.io_semantics.location = VARYING_SLOT_VAR0;
      uv_idx.io_semantics.num_slots = 1;
      _nir_build_store_output(&b, uv, nir_imm_int(&b, 0), uv_idx);
      b.shader->num_outputs = 2;
   }

   return b.shader;
}

nir_def *
make_stage_res_handle(nir_builder &b, uint32_t slot)
{
   return nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, static_cast<int>(slot)),
                                    .desc_set = 0u, .binding = 0u);
}

nir_shader *
build_msaa_resolve_fs_nir(const nir_shader_compiler_options *nir_opts,
                          uint32_t sample_count,
                          GmMetaResolveOp resolve_op)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, nir_opts,
                                                  "gm_meta_msaa_resolve_fs");
   b.shader->info.internal = true;

   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *px = nir_f2i32(&b, nir_channels(&b, fc, 0x3));
   /* Source MSAA 2D texture at Stage Binding Table texture(0) (slot 32). */
   constexpr uint32_t kTex0Slot = 32u;

   nir_def *accum = nullptr;
   for (uint32_t s = 0; s < sample_count; ++s) {
      nir_def *tex_handle = make_stage_res_handle(b, kTex0Slot);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_txf_ms;
      tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_handle);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, px);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ms_index, nir_imm_int(&b, static_cast<int>(s)));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      nir_def *sample_val = &tex->def;
      if (!accum) {
         accum = sample_val;
      } else if (resolve_op == GM_META_RESOLVE_MIN) {
         accum = nir_fmin(&b, accum, sample_val);
      } else if (resolve_op == GM_META_RESOLVE_MAX) {
         accum = nir_fmax(&b, accum, sample_val);
      } else {
         accum = nir_fadd(&b, accum, sample_val);
      }
   }

   if (resolve_op == GM_META_RESOLVE_AVERAGE) {
      accum = nir_fmul_imm(&b, accum, 1.0f / static_cast<float>(sample_count));
   }

   struct _nir_store_output_indices out_idx = {};
   out_idx.base = 0;
   out_idx.range = 1;
   out_idx.write_mask = 0xFu;
   out_idx.component = 0;
   out_idx.src_type = nir_type_float32;
   out_idx.io_semantics.location = FRAG_RESULT_DATA0;
   out_idx.io_semantics.num_slots = 1;
   _nir_build_store_output(&b, accum, nir_imm_int(&b, 0), out_idx);
   b.shader->num_outputs = 1;

   return b.shader;
}

nir_shader *
build_color_depth_clear_fs_nir(const nir_shader_compiler_options *nir_opts,
                               uint8_t color_rt_mask,
                               bool clear_depth)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, nir_opts,
                                                  "gm_meta_clear_fs");
   b.shader->info.internal = true;

   uint32_t next_out = 0;
   for (uint32_t rt = 0; rt < kGmGfx12MaxColorTargets; ++rt) {
      if ((color_rt_mask & (1u << rt)) == 0u)
         continue;
      nir_def *buf0 = make_stage_res_handle(b, 0u);
      struct _nir_load_ubo_indices uidx = {};
      uidx.align_mul = 16;
      uidx.align_offset = 0;
      uidx.range_base = 0;
      uidx.range = 144;
      nir_def *col = _nir_build_load_ubo(&b, 4, 32, buf0,
                                         nir_imm_int(&b, static_cast<int>(rt * 16u)), uidx);

      struct _nir_store_output_indices out_idx = {};
      out_idx.base = static_cast<int>(next_out++);
      out_idx.range = 1;
      out_idx.write_mask = 0xFu;
      out_idx.component = 0;
      out_idx.src_type = nir_type_float32;
      out_idx.io_semantics.location = FRAG_RESULT_DATA0 + rt;
      out_idx.io_semantics.num_slots = 1;
      _nir_build_store_output(&b, col, nir_imm_int(&b, 0), out_idx);
   }

   if (clear_depth) {
      nir_def *buf0 = make_stage_res_handle(b, 0u);
      struct _nir_load_ubo_indices uidx = {};
      uidx.align_mul = 4;
      uidx.align_offset = 0;
      uidx.range_base = 0;
      uidx.range = 144;
      nir_def *z = _nir_build_load_ubo(&b, 1, 32, buf0, nir_imm_int(&b, 128), uidx);

      struct _nir_store_output_indices z_idx = {};
      z_idx.base = static_cast<int>(next_out++);
      z_idx.range = 1;
      z_idx.write_mask = 0x1u;
      z_idx.component = 0;
      z_idx.src_type = nir_type_float32;
      z_idx.io_semantics.location = FRAG_RESULT_DEPTH;
      z_idx.io_semantics.num_slots = 1;
      _nir_build_store_output(&b, z, nir_imm_int(&b, 0), z_idx);
      b.shader->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
   }

   b.shader->num_outputs = next_out;
   return b.shader;
}

} // namespace

GmGfxCompiledPipeline
gm_meta_compile_fullscreen_tri_vs(enum radeon_family family,
                                  bool export_uv,
                                  const GmMetaGfxCompileOptions &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      GmGfxCompiledPipeline err;
      err.error = "gm_meta_compile_fullscreen_tri_vs: unsupported GFX12 family";
      return err;
   }

   nir_shader *vs = build_fullscreen_tri_vs_nir(&nir_opts, export_uv);
   GmGfxCompileOptions gopts;
   gopts.family = family;
   gopts.num_vertices_per_primitive = 3;
   gopts.flip_y_in_vs = opts.flip_y_in_vs;
   gopts.record_asm = opts.record_asm;
   gopts.record_ir = opts.record_ir;

   GmGfxCompiledPipeline res = gm_mesa_compile_graphics_gfx12(vs, nullptr, &rad_info, gopts);
   ralloc_free(vs);
   return res;
}

GmGfxCompiledPipeline
gm_meta_compile_msaa_resolve(enum radeon_family family, const GmMetaMsaaResolveOptions &opts)
{
   GmGfxCompiledPipeline err;
   if (opts.sample_count != 2u && opts.sample_count != 4u && opts.sample_count != 8u) {
      err.error = "gm_meta_compile_msaa_resolve: sample_count must be 2, 4, or 8";
      return err;
   }

   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      err.error = "gm_meta_compile_msaa_resolve: unsupported GFX12 family";
      return err;
   }

   nir_shader *vs = build_fullscreen_tri_vs_nir(&nir_opts, false);
   nir_shader *fs = build_msaa_resolve_fs_nir(&nir_opts, opts.sample_count, opts.resolve_op);

   GmGfxCompileOptions gopts;
   gopts.family = family;
   gopts.color_formats[0] = opts.color_format;
   gopts.num_vertices_per_primitive = 3;
   gopts.raster_sample_count = 1; /* resolve writes to 1x destination */
   gopts.flip_y_in_vs = opts.flip_y_in_vs;
   gopts.record_asm = opts.record_asm;
   gopts.record_ir = opts.record_ir;

   GmGfxCompiledPipeline res = gm_mesa_compile_graphics_gfx12(vs, fs, &rad_info, gopts);
   ralloc_free(vs);
   ralloc_free(fs);
   return res;
}

GmGfxCompiledPipeline
gm_meta_compile_color_depth_clear(enum radeon_family family, const GmMetaClearOptions &opts)
{
   GmGfxCompiledPipeline err;
   if (opts.color_rt_mask == 0u && !opts.clear_depth) {
      err.error = "gm_meta_compile_color_depth_clear: must clear at least color or depth";
      return err;
   }

   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      err.error = "gm_meta_compile_color_depth_clear: unsupported GFX12 family";
      return err;
   }

   nir_shader *vs = build_fullscreen_tri_vs_nir(&nir_opts, false);
   nir_shader *fs = build_color_depth_clear_fs_nir(&nir_opts, opts.color_rt_mask, opts.clear_depth);

   GmGfxCompileOptions gopts;
   gopts.family = family;
   gopts.color_formats = opts.color_formats;
   gopts.num_vertices_per_primitive = 3;
   gopts.flip_y_in_vs = opts.flip_y_in_vs;
   gopts.record_asm = opts.record_asm;
   gopts.record_ir = opts.record_ir;

   GmGfxCompiledPipeline res = gm_mesa_compile_graphics_gfx12(vs, fs, &rad_info, gopts);
   ralloc_free(vs);
   ralloc_free(fs);
   return res;
}

gm_aco_compiled_shader
gm_nir_meta_occlusion_resolve_gfx12(enum radeon_family family,
                                    const GmOcclusionResolveOptions &opts)
{
   gm_aco_compiled_shader err;
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      err.error = "gm_nir_meta_occlusion_resolve_gfx12: unsupported GFX12 family";
      return err;
   }
   const uint32_t rb_count =
       (opts.rb_count == 0u) ? ((family == CHIP_GFX1201) ? 16u : 8u) : opts.rb_count;
   if (rb_count == 0u || rb_count > 32u) {
      err.error = "gm_nir_meta_occlusion_resolve_gfx12: rb_count must be in [1, 32]";
      return err;
   }

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                  "gm_meta_occlusion_resolve");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 2;
   b.shader->info.num_ubos = 1;

   nir_def *src_buf = make_stage_res_handle(b, 0u);
   nir_def *dst_buf = make_stage_res_handle(b, 1u);
   nir_def *prm_buf = make_stage_res_handle(b, 2u);

   struct _nir_load_ubo_indices pidx = {};
   pidx.align_mul = 16;
   pidx.range = 16;
   nir_def *params = _nir_build_load_ubo(&b, 4, 32, prm_buf, nir_imm_int(&b, 0), pidx);
   nir_def *query_count = nir_channel(&b, params, 0);
   nir_def *dst_base_qw = nir_channel(&b, params, 1);
   nir_def *src_base_qw = nir_channel(&b, params, 2);

   nir_def *q = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_if *in_bounds = nir_push_if(&b, nir_ult(&b, q, query_count));

   nir_variable *rb_var = nir_local_variable_create(b.impl, glsl_uint_type(), "occ_rb");
   nir_variable *sum_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "occ_sum");
   nir_store_var(&b, rb_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, sum_var, nir_imm_int64(&b, 0), 1);

   nir_def *q_src_qw = nir_iadd(&b, src_base_qw, nir_imul_imm(&b, q, static_cast<int>(rb_count * 2u)));
   constexpr uint64_t kZpassCounterMask = 0x7FFFFFFFFFFFFFFFULL;

   nir_loop *loop = nir_push_loop(&b);
   nir_def *rb = nir_load_var(&b, rb_var);
   nir_if *done = nir_push_if(&b, nir_uge_imm(&b, rb, static_cast<int>(rb_count)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, done);

   nir_def *entry_off = nir_ishl_imm(&b, nir_iadd(&b, q_src_qw, nir_ishl_imm(&b, rb, 1)), 3);
   struct _nir_load_ssbo_indices sidx = {};
   sidx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE);
   sidx.align_mul = 8;
   nir_def *pair = _nir_build_load_ssbo(&b, 2, 64, src_buf, entry_off, sidx);
   nir_def *begin_v = nir_channel(&b, pair, 0);
   nir_def *end_v = nir_channel(&b, pair, 1);

   /* GFX12 ZPASS_DONE sets bit 63 when a sample is valid; accumulate only valid pairs. */
   nir_def *valid = nir_ine_imm(&b, nir_ushr_imm(&b, nir_iand(&b, begin_v, end_v), 63), 0);
   nir_def *diff = nir_isub(&b, nir_iand_imm(&b, end_v, kZpassCounterMask),
                            nir_iand_imm(&b, begin_v, kZpassCounterMask));
   nir_def *delta = nir_bcsel(&b, valid, diff, nir_imm_int64(&b, 0));
   nir_store_var(&b, sum_var, nir_iadd(&b, nir_load_var(&b, sum_var), delta), 1);
   nir_store_var(&b, rb_var, nir_iadd_imm(&b, rb, 1), 1);
   nir_pop_loop(&b, loop);

   nir_def *total = nir_load_var(&b, sum_var);
   nir_def *result = opts.boolean_mode
                         ? nir_bcsel(&b, nir_ine_imm(&b, total, 0),
                                     nir_imm_int64(&b, 1), nir_imm_int64(&b, 0))
                         : total;
   nir_def *dst_off = nir_ishl_imm(&b, nir_iadd(&b, dst_base_qw, q), 3);
   struct _nir_store_ssbo_indices didx = {};
   didx.write_mask = 1u;
   didx.align_mul = 8;
   _nir_build_store_ssbo(&b, result, dst_buf, dst_off, didx);
   nir_pop_if(&b, in_bounds);

   gm_aco_compute_compile_options copts;
   copts.family = family;
   copts.record_asm = opts.record_asm;
   copts.record_ir = opts.record_ir;
   gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
   ralloc_free(b.shader);
   return res;
}

gm_aco_compiled_shader
gm_nir_meta_rt_instance_transpose_gfx12(enum radeon_family family,
                                        bool record_asm,
                                        bool record_ir)
{
   gm_aco_compiled_shader err;
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      err.error = "gm_nir_meta_rt_instance_transpose_gfx12: unsupported GFX12 family";
      return err;
   }

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts,
                                                  "gm_meta_rt_instance_transpose");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 3;
   b.shader->info.num_ubos = 1;

   nir_def *src_buf = make_stage_res_handle(b, 0u);
   nir_def *dst_buf = make_stage_res_handle(b, 1u);
   nir_def *blas_buf = make_stage_res_handle(b, 2u);
   nir_def *prm_buf = make_stage_res_handle(b, 3u);

   struct _nir_load_ubo_indices pidx = {};
   pidx.align_mul = 16;
   pidx.range = 32;
   nir_def *p0 = _nir_build_load_ubo(&b, 4, 32, prm_buf, nir_imm_int(&b, 0), pidx);
   nir_def *p1 = _nir_build_load_ubo(&b, 4, 32, prm_buf, nir_imm_int(&b, 16), pidx);

   nir_def *instance_count = nir_channel(&b, p0, 0);
   nir_def *src_stride = nir_channel(&b, p0, 1);
   nir_def *desc_type = nir_channel(&b, p0, 2);
   nir_def *blas_count = nir_channel(&b, p0, 3);
   nir_def *src_off_lo = nir_channel(&b, p1, 0);
   nir_def *src_off_hi = nir_channel(&b, p1, 1);

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *is_user_id = nir_ieq_imm(&b, desc_type, 1);
   nir_def *min_stride = nir_bcsel(&b, is_user_id, nir_imm_int(&b, 68), nir_imm_int(&b, 64));

   nir_def *hdr_ok = nir_iand(
       &b,
       nir_iand(&b, nir_ult(&b, tid, instance_count), nir_ule_imm(&b, desc_type, 1)),
       nir_iand(&b, nir_uge(&b, src_stride, min_stride),
                nir_ieq_imm(&b, nir_iand_imm(&b, nir_ior(&b, src_stride, src_off_lo), 3), 0)));
   nir_def *src_off64 = nir_iadd(&b, nir_u2u64(&b, src_off_lo),
                                 nir_imul(&b, nir_u2u64(&b, tid), nir_u2u64(&b, src_stride)));
   nir_def *end_ok = nir_iand(
       &b, nir_ieq_imm(&b, src_off_hi, 0),
       nir_uge(&b, nir_imm_int64(&b, 0x100000000ull),
               nir_iadd(&b, src_off64, nir_u2u64(&b, min_stride))));

   nir_if *in_bounds = nir_push_if(&b, nir_iand(&b, hdr_ok, end_ok));
   {
      nir_def *src_off = nir_u2u32(&b, src_off64);
      struct _nir_load_ssbo_indices sidx = {};
      sidx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE);
      sidx.align_mul = 4;
      nir_def *c0 = _nir_build_load_ssbo(&b, 4, 32, src_buf, src_off, sidx);
      nir_def *c1 = _nir_build_load_ssbo(&b, 4, 32, src_buf, nir_iadd_imm(&b, src_off, 16), sidx);
      nir_def *c2 = _nir_build_load_ssbo(&b, 4, 32, src_buf, nir_iadd_imm(&b, src_off, 32), sidx);
      nir_def *meta = _nir_build_load_ssbo(&b, 4, 32, src_buf, nir_iadd_imm(&b, src_off, 48), sidx);

      /* Column-major packed_float4x3 (cols[0..3][0..2]) -> row-major mat3x4. */
      nir_def *row0 = nir_vec4(&b, nir_channel(&b, c0, 0), nir_channel(&b, c0, 3),
                               nir_channel(&b, c1, 2), nir_channel(&b, c2, 1));
      nir_def *row1 = nir_vec4(&b, nir_channel(&b, c0, 1), nir_channel(&b, c1, 0),
                               nir_channel(&b, c1, 3), nir_channel(&b, c2, 2));
      nir_def *row2 = nir_vec4(&b, nir_channel(&b, c0, 2), nir_channel(&b, c1, 1),
                               nir_channel(&b, c2, 0), nir_channel(&b, c2, 3));

      nir_def *options = nir_channel(&b, meta, 0);
      nir_def *mask = nir_channel(&b, meta, 1);
      nir_def *ift_off = nir_channel(&b, meta, 2);
      nir_def *blas_idx = nir_channel(&b, meta, 3);

      nir_def *uid = tid;
      nir_if *if_uid = nir_push_if(&b, is_user_id);
      nir_def *uid_mem = _nir_build_load_ssbo(&b, 1, 32, src_buf,
                                              nir_iadd_imm(&b, src_off, 64), sidx);
      nir_pop_if(&b, if_uid);
      uid = nir_if_phi(&b, uid_mem, tid);

      /* Metal options bits [0..3] map 1:1 to kVkInst{CullDisable,FlipFacing,ForceOpaque,ForceNonOpaque}. */
      nir_def *vk_flags = nir_iand_imm(&b, options, 0xFu);
      nir_def *custom_and_mask = nir_ior(&b, nir_iand_imm(&b, uid, 0xFFFFFFu),
                                         nir_ishl_imm(&b, nir_iand_imm(&b, mask, 0xFFu), 24));
      nir_def *sbt_and_flags = nir_ior(&b, nir_iand_imm(&b, ift_off, 0xFFFFFFu),
                                       nir_ishl_imm(&b, vk_flags, 24));

      nir_def *zero2 = nir_imm_zero(&b, 2, 32);
      nir_if *if_blas = nir_push_if(&b, nir_ult(&b, blas_idx, blas_count));
      struct _nir_load_ssbo_indices bidx = {};
      bidx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE);
      bidx.align_mul = 8;
      nir_def *blas_va = _nir_build_load_ssbo(&b, 2, 32, blas_buf,
                                              nir_ishl_imm(&b, blas_idx, 3), bidx);
      nir_pop_if(&b, if_blas);
      blas_va = nir_if_phi(&b, blas_va, zero2);

      nir_def *tail = nir_vec4(&b, custom_and_mask, sbt_and_flags,
                               nir_channel(&b, blas_va, 0), nir_channel(&b, blas_va, 1));

      nir_def *dst_off = nir_ishl_imm(&b, tid, 6);
      struct _nir_store_ssbo_indices didx = {};
      didx.write_mask = 0xFu;
      didx.align_mul = 16;
      _nir_build_store_ssbo(&b, row0, dst_buf, dst_off, didx);
      _nir_build_store_ssbo(&b, row1, dst_buf, nir_iadd_imm(&b, dst_off, 16), didx);
      _nir_build_store_ssbo(&b, row2, dst_buf, nir_iadd_imm(&b, dst_off, 32), didx);
      _nir_build_store_ssbo(&b, tail, dst_buf, nir_iadd_imm(&b, dst_off, 48), didx);
   }
   nir_pop_if(&b, in_bounds);

   gm_aco_compute_compile_options copts;
   copts.family = family;
   copts.record_asm = record_asm;
   copts.record_ir = record_ir;
   gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
   ralloc_free(b.shader);
   return res;
}
