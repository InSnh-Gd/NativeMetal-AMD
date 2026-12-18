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
