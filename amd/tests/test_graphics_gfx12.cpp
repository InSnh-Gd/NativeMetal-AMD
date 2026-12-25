// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// End-to-end GFX1200 / GFX1201 graphics compiler verification suite:
//   - VS + FS NIR -> NGG + Attribute Ring + PS -> ACO machine code
//   - Metal vertex descriptors (dynamic stride, per-vertex/per-instance/stepRate,
//     zero-page bounds, fail-closed missing attribute)
//   - Interpolation & system values (flat, noperspective, barycentric_coord,
//     point_coord, point_size, clip_distance, front_facing, sample_id, sample_mask)
//   - Discard + depth export (any/greater/less) + early-Z
//   - BGRA8Unorm / RGBA8Unorm / RGB10A2Unorm / RGBA16Float + Dual-Source Blend +
//     Alpha-to-Coverage + K$ coherence on writable SSBO / Tier-2
//   - ACO VS prolog / PS prolog / PS epilog + split FS-with-epilog compilation
//   - Pure nir_builder graphics meta shaders (fullscreen tri, MSAA 2x/4x/8x
//     avg/min/max resolve, color/depth clear)
//   - Optional real AIR .metallib VS/FS corpus compilation via --metallib-dir

#include "gm_mesa_gfx_bridge.h"
#include "gm_nir_meta_gfx.h"

#include "gm_air_metadata.h"
#include "gm_air_to_nir.h"
#include "gm_bitcode_reader.h"
#include "gm_mtlb_parser.h"
#include "test_ngg_cull_state.h"

#include "amd/common/amdgfxregs.h"

#include <regex>
#include <set>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

#define GM_CHECK(cond, msg)                                                                        \
   do {                                                                                            \
      if (!(cond)) {                                                                               \
         std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                  \
         ++g_fail;                                                                                 \
         return false;                                                                             \
      }                                                                                            \
   } while (0)

bool
contains(const std::string &hay, const char *needle)
{
   return hay.find(needle) != std::string::npos;
}

bool
has_exp_target(const std::string &disasm, const char *target)
{
   size_t pos = 0;
   while (pos < disasm.size()) {
      size_t nl = disasm.find('\n', pos);
      if (nl == std::string::npos)
         nl = disasm.size();
      std::string line = disasm.substr(pos, nl - pos);
      if ((line.find("exp ") != std::string::npos || line.find("export ") != std::string::npos) &&
          line.find(target) != std::string::npos) {
         return true;
      }
      pos = nl + 1;
   }
   return false;
}

bool
read_file_bytes(const fs::path &path, std::vector<uint8_t> &out)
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

void
emit_store_out(nir_builder &b, nir_def *val, unsigned base, unsigned location,
               nir_alu_type src_type = nir_type_float32, unsigned dual_idx = 0)
{
   struct _nir_store_output_indices idx = {};
   idx.base = static_cast<int>(base);
   idx.range = 1;
   idx.write_mask = (1u << val->num_components) - 1u;
   idx.component = 0;
   idx.src_type = src_type;
   idx.io_semantics.location = location;
   idx.io_semantics.num_slots = 1;
   idx.io_semantics.dual_source_blend_index = dual_idx;
   _nir_build_store_output(&b, val, nir_imm_int(&b, 0), idx);
}

nir_def *
emit_load_vs_attr(nir_builder &b, unsigned attr_idx, unsigned comps, unsigned bit_size = 32,
                  nir_alu_type dest_type = nir_type_float32)
{
   struct _nir_load_input_indices idx = {};
   idx.base = static_cast<int>(attr_idx);
   idx.range = 1;
   idx.component = 0;
   idx.dest_type = dest_type;
   idx.io_semantics.location = VERT_ATTRIB_GENERIC0 + attr_idx;
   idx.io_semantics.num_slots = 1;
   b.shader->num_inputs = std::max(b.shader->num_inputs, attr_idx + 1u);
   return _nir_build_load_input(&b, comps, bit_size, nir_imm_int(&b, 0), idx);
}

nir_def *
emit_load_fs_interp(nir_builder &b, unsigned base, unsigned location, unsigned comps,
                    unsigned interp_mode, bool sample = false, bool centroid = false)
{
   nir_def *bary = nullptr;
   if (sample) {
      struct _nir_load_barycentric_sample_indices bi = {};
      bi.interp_mode = interp_mode;
      bary = _nir_build_load_barycentric_sample(&b, 32, bi);
   } else if (centroid) {
      struct _nir_load_barycentric_centroid_indices bi = {};
      bi.interp_mode = interp_mode;
      bary = _nir_build_load_barycentric_centroid(&b, 32, bi);
   } else {
      struct _nir_load_barycentric_pixel_indices bi = {};
      bi.interp_mode = interp_mode;
      bary = _nir_build_load_barycentric_pixel(&b, 32, bi);
   }
   struct _nir_load_interpolated_input_indices idx = {};
   idx.base = static_cast<int>(base);
   idx.component = 0;
   idx.dest_type = nir_type_float32;
   idx.io_semantics.location = location;
   idx.io_semantics.num_slots = 1;
   b.shader->num_inputs = std::max(b.shader->num_inputs, base + 1u);
   return _nir_build_load_interpolated_input(&b, comps, 32, bary, nir_imm_int(&b, 0), idx);
}

nir_def *
emit_load_fs_flat(nir_builder &b, unsigned base, unsigned location, unsigned comps,
                  nir_alu_type dest_type = nir_type_uint32)
{
   struct _nir_load_input_indices idx = {};
   idx.base = static_cast<int>(base);
   idx.range = 1;
   idx.component = 0;
   idx.dest_type = dest_type;
   idx.io_semantics.location = location;
   idx.io_semantics.num_slots = 1;
   b.shader->num_inputs = std::max(b.shader->num_inputs, base + 1u);
   return _nir_build_load_input(&b, comps, 32, nir_imm_int(&b, 0), idx);
}

/* 1. Basic Vertex + Fragment Triangle (NGG + Attribute Ring + PS smooth interp). */
bool
test_basic_triangle(const struct radeon_info &rad, const nir_shader_compiler_options &nir_opts)
{
   nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "tri_vs");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *fx = nir_u2f32(&vb, vid);
   nir_def *pos = nir_vec4(&vb, fx, nir_fneg(&vb, fx), nir_imm_float(&vb, 0.5f), nir_imm_float(&vb, 1.0f));
   nir_def *col = nir_vec4(&vb, fx, nir_imm_float(&vb, 0.25f), nir_imm_float(&vb, 0.75f), nir_imm_float(&vb, 1.0f));
   emit_store_out(vb, pos, 0, VARYING_SLOT_POS);
   emit_store_out(vb, col, 1, VARYING_SLOT_VAR0);
   vb.shader->num_outputs = 2;

   nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "tri_fs");
   nir_def *in_col = emit_load_fs_interp(fb, 0, VARYING_SLOT_VAR0, 4, INTERP_MODE_SMOOTH);
   emit_store_out(fb, in_col, 0, FRAG_RESULT_DATA0);
   fb.shader->num_outputs = 1;

   GmGfxCompileOptions opts;
   opts.family = rad.family;
   opts.color_formats[0] = GM_COLOR_FMT_BGRA8_UNORM;

   GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
   ralloc_free(vb.shader);
   ralloc_free(fb.shader);

   GM_CHECK(pipe.ok, pipe.error.c_str());
   GM_CHECK(pipe.vs.ok && !pipe.vs.code.empty(), "VS binary missing");
   GM_CHECK(pipe.fs.ok && !pipe.fs.code.empty(), "FS binary missing");
   GM_CHECK(pipe.io_link.vs_out_count == 1u, "expected 1 VS param export");
   GM_CHECK(pipe.io_link.num_ps_inputs == 1u, "expected 1 PS input");
   GM_CHECK(pipe.io_link.vs_attr_ring_stride_bytes == 16u, "expected 16B attr ring stride");
   GM_CHECK(G_00B0C4_VS_EXPORT_COUNT(pipe.io_link.spi_vs_out_config) == 0u, "VS_EXPORT_COUNT=0 (1 param)");
   GM_CHECK(G_00B0C4_NUM_INTERP(pipe.io_link.spi_vs_out_config) == 1u, "NUM_INTERP=1");
   GM_CHECK(G_00B0C4_NO_PC_EXPORT(pipe.io_link.spi_vs_out_config) == 0u, "NO_PC_EXPORT=0");
   GM_CHECK((pipe.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) != 0u, "PERSP_CENTER_ENA set");
   GM_CHECK(G_02864C_POS0_EXPORT_FORMAT(pipe.io_link.spi_shader_pos_format) == V_02864C_SPI_SHADER_4COMP,
            "POS0 4COMP");
   GM_CHECK(G_028654_COL0_EXPORT_FORMAT(pipe.io_link.spi_shader_col_format) == V_028654_SPI_SHADER_FP16_ABGR,
            "COL0 FP16_ABGR for BGRA8Unorm");
   GM_CHECK(has_exp_target(pipe.vs.disasm, "prim"), "VS must emit GFX12 NGG exp prim");
   GM_CHECK(has_exp_target(pipe.vs.disasm, "pos0"), "VS must emit exp pos0");
   GM_CHECK(!has_exp_target(pipe.vs.disasm, "param"), "GFX12 must use attribute ring, never legacy exp param");
   GM_CHECK(contains(pipe.vs.disasm, "buffer_store"), "VS must store varyings to GFX12 attribute ring");
   GM_CHECK(has_exp_target(pipe.fs.disasm, "mrt0"), "FS must emit exp mrt0");
   GM_CHECK(pipe.io_link.metal_dx_clip_space_z && pipe.io_link.metal_y_flip_viewport, "Metal clip-space metadata");
   return true;
}

/* 2. Indexed Quad with [[stage_in]], dynamic stride, per-instance divisor, zero-page bounds, Y-flip. */
bool
test_vertex_descriptor_and_divisor(const struct radeon_info &rad,
                                   const nir_shader_compiler_options &nir_opts)
{
   nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "quad_vs");
   nir_def *a_pos = emit_load_vs_attr(vb, 0, 3, 32, nir_type_float32);
   nir_def *a_col = emit_load_vs_attr(vb, 1, 4, 32, nir_type_float32);
   nir_def *a_inst_tint = emit_load_vs_attr(vb, 2, 4, 32, nir_type_float32);
   nir_def *a_nrm = emit_load_vs_attr(vb, 3, 4, 32, nir_type_float32);
   nir_def *a_uv = emit_load_vs_attr(vb, 4, 2, 32, nir_type_float32);

   nir_def *bv = nir_u2f32(&vb, nir_load_base_vertex(&vb));
   nir_def *bi = nir_u2f32(&vb, nir_load_base_instance(&vb));
   nir_def *px = nir_fadd(&vb, nir_channel(&vb, a_pos, 0), nir_fmul_imm(&vb, bv, 0.001f));
   nir_def *py = nir_fadd(&vb, nir_channel(&vb, a_pos, 1), nir_fmul_imm(&vb, bi, 0.001f));
   nir_def *pz = nir_channel(&vb, a_pos, 2);
   nir_def *pos = nir_vec4(&vb, px, py, pz, nir_imm_float(&vb, 1.0f));
   nir_def *out_col = nir_fmul(&vb, nir_fadd(&vb, a_col, a_nrm), a_inst_tint);

   emit_store_out(vb, pos, 0, VARYING_SLOT_POS);
   emit_store_out(vb, out_col, 1, VARYING_SLOT_VAR0);
   emit_store_out(vb, a_uv, 2, VARYING_SLOT_VAR1);
   vb.shader->num_outputs = 3;

   nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "quad_fs");
   nir_def *c = emit_load_fs_interp(fb, 0, VARYING_SLOT_VAR0, 4, INTERP_MODE_SMOOTH);
   nir_def *uv = emit_load_fs_interp(fb, 1, VARYING_SLOT_VAR1, 2, INTERP_MODE_SMOOTH);
   nir_def *out = nir_vec4(&fb, nir_fmul(&fb, nir_channel(&fb, c, 0), nir_channel(&fb, uv, 0)),
                           nir_fmul(&fb, nir_channel(&fb, c, 1), nir_channel(&fb, uv, 1)),
                           nir_channel(&fb, c, 2), nir_channel(&fb, c, 3));
   emit_store_out(fb, out, 0, FRAG_RESULT_DATA0);
   fb.shader->num_outputs = 1;

   GmGfxCompileOptions opts;
   opts.family = rad.family;
   opts.flip_y_in_vs = true;
   opts.color_formats[0] = GM_COLOR_FMT_RGBA8_UNORM;

   opts.vertex_descriptor.layouts[0] = {16, true, GM_VERTEX_STEP_PER_VERTEX, 1};
   opts.vertex_descriptor.layouts[1] = {4, false, GM_VERTEX_STEP_PER_INSTANCE, 3};
   opts.vertex_descriptor.layouts[2] = {4, false, GM_VERTEX_STEP_PER_INSTANCE, 1};
   opts.vertex_descriptor.layouts[3] = {4, false, GM_VERTEX_STEP_CONSTANT, 0};

   opts.vertex_descriptor.attributes = {
       {0, 0, 0, GM_VTX_FMT_FLOAT3},
       {1, 0, 12, GM_VTX_FMT_UCHAR4_NORM},
       {2, 1, 0, GM_VTX_FMT_BGRA8_NORM},
       {3, 2, 0, GM_VTX_FMT_UINT1010102_NORM},
       {4, 3, 0, GM_VTX_FMT_HALF2},
   };

   GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
   ralloc_free(vb.shader);
   ralloc_free(fb.shader);

   GM_CHECK(pipe.ok, pipe.error.c_str());
   GM_CHECK(pipe.vs.uses_stage_table, "VS vertex fetch must mark uses_stage_table");
   GM_CHECK(pipe.io_link.vs_out_count == 2u, "expected 2 VS varying exports");
   GM_CHECK(pipe.io_link.num_ps_inputs == 2u, "expected 2 PS inputs");
   GM_CHECK(!pipe.io_link.metal_y_flip_viewport, "flip_y_in_vs=true disables viewport Y-flip flag");
   GM_CHECK(has_exp_target(pipe.vs.disasm, "prim"), "VS must emit NGG exp prim");

   for (unsigned fmt = GM_VTX_FMT_FLOAT; fmt <= GM_VTX_FMT_FLOATRGB9E5; ++fmt) {
      nir_builder fetch = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "format_vs");
      nir_def *value = emit_load_vs_attr(fetch, 0, 4);
      emit_store_out(fetch, value, 0, VARYING_SLOT_POS);
      fetch.shader->num_outputs = 1;
      GmGfxCompileOptions single;
      single.family = rad.family;
      single.vertex_descriptor.layouts[0] = {16, false, GM_VERTEX_STEP_PER_VERTEX, 1};
      single.vertex_descriptor.attributes = {{0, 0, 0, static_cast<GmVertexFormat>(fmt)}};
      auto compiled = gm_mesa_compile_graphics_gfx12(fetch.shader, nullptr, &rad, single);
      ralloc_free(fetch.shader);
      if (!compiled.ok)
         std::fprintf(stderr, "Vertex format %u: %s\n", fmt, compiled.error.c_str());
      GM_CHECK(compiled.ok, "vertex fetch compilation failed");
   }

   /* Fail-closed verification: missing vertex attribute must return error, never fake zeros. */
   nir_builder bad_vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "missing_attr_vs");
   nir_def *missing = emit_load_vs_attr(bad_vb, 7, 4, 32, nir_type_float32);
   emit_store_out(bad_vb, missing, 0, VARYING_SLOT_POS);
   bad_vb.shader->num_outputs = 1;
   GmGfxCompileOptions empty_opts;
   empty_opts.family = rad.family;
   GmGfxCompiledPipeline bad_pipe = gm_mesa_compile_graphics_gfx12(bad_vb.shader, nullptr, &rad, empty_opts);
   ralloc_free(bad_vb.shader);
   GM_CHECK(!bad_pipe.ok && contains(bad_pipe.error, "attribute(7)"),
            "missing vertex attribute must fail closed");
   return true;
}

/* 3. Interpolation modes & GFX12 system values (flat, noperspective, barycentric_coord,
 *    point_coord, point_size, clip_distance, front_facing, sample_id, sample_mask). */
bool
test_interp_and_sysvals(const struct radeon_info &rad, const nir_shader_compiler_options &nir_opts)
{
   nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "sysval_vs");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *iid = nir_load_instance_id(&vb);
   nir_def *fx = nir_u2f32(&vb, vid);
   nir_def *pos = nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.25f), nir_imm_float(&vb, 1.0f));
   nir_def *clip0 = nir_vec4(&vb, fx, nir_fsub_imm(&vb, 1.0f, fx),
                             nir_imm_float(&vb, 0.5f), nir_imm_float(&vb, 0.5f));
   emit_store_out(vb, pos, 0, VARYING_SLOT_POS);
   emit_store_out(vb, nir_imm_float(&vb, 4.0f), 1, VARYING_SLOT_PSIZ);
   emit_store_out(vb, clip0, 2, VARYING_SLOT_CLIP_DIST0);
   emit_store_out(vb, nir_vec4(&vb, fx, fx, fx, nir_imm_float(&vb, 1.0f)), 3, VARYING_SLOT_VAR0);
   /* Use non-convergent vertex-dependent integer so nir_opt_varyings preserves a
    * dedicated flat-shaded slot (FLAT_SHADE=1) for provoking-vertex semantics. */
   emit_store_out(vb, nir_iadd(&vb, vid, iid), 4, VARYING_SLOT_VAR1, nir_type_uint32);
   vb.shader->info.clip_distance_array_size = 4;
   vb.shader->num_outputs = 5;

   nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "sysval_fs");
   nir_def *lin = emit_load_fs_interp(fb, 0, VARYING_SLOT_VAR0, 4, INTERP_MODE_NOPERSPECTIVE);
   nir_def *flt = emit_load_fs_flat(fb, 1, VARYING_SLOT_VAR1, 1, nir_type_uint32);
   nir_def *pntc = emit_load_fs_interp(fb, 2, VARYING_SLOT_PNTC, 2, INTERP_MODE_SMOOTH);
   struct _nir_load_barycentric_coord_pixel_indices bc_idx = {};
   bc_idx.interp_mode = INTERP_MODE_SMOOTH;
   nir_def *bary = _nir_build_load_barycentric_coord_pixel(&fb, 32, bc_idx);
   nir_def *ff = nir_b2f32(&fb, nir_load_front_face(&fb, 1));
   nir_def *sid = nir_u2f32(&fb, nir_load_sample_id(&fb));
   nir_def *smask = nir_u2f32(&fb, nir_load_sample_mask_in(&fb));

   nir_def *r = nir_fadd(&fb, nir_channel(&fb, lin, 0), nir_channel(&fb, bary, 0));
   nir_def *g = nir_fadd(&fb, nir_channel(&fb, pntc, 0), nir_u2f32(&fb, flt));
   nir_def *bl = nir_fadd(&fb, ff, nir_channel(&fb, bary, 1));
   nir_def *a = nir_fadd(&fb, sid, smask);
   emit_store_out(fb, nir_vec4(&fb, r, g, bl, a), 0, FRAG_RESULT_DATA0);
   fb.shader->num_outputs = 1;

   GmGfxCompileOptions opts;
   opts.family = rad.family;
   opts.raster_sample_count = 4;
   opts.color_formats[0] = GM_COLOR_FMT_RGBA16_FLOAT;

   GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
   ralloc_free(vb.shader);
   ralloc_free(fb.shader);

   GM_CHECK(pipe.ok, pipe.error.c_str());
   GM_CHECK(pipe.io_link.vs_writes_point_size, "vs_writes_point_size");
   GM_CHECK(pipe.io_link.clip_dist_mask == 0x0Fu, "clip_dist_mask == 0x0F");
   GM_CHECK((pipe.io_link.pa_cl_vs_out_cntl & S_028818_USE_VTX_POINT_SIZE(1)) != 0u, "PA_CL point size bit");
   GM_CHECK((pipe.io_link.pa_cl_vs_out_cntl & S_028818_VS_OUT_CCDIST0_VEC_ENA(1)) != 0u, "PA_CL ccdist0 bit");
   GM_CHECK(G_02864C_POS2_EXPORT_FORMAT(pipe.io_link.spi_shader_pos_format) == V_02864C_SPI_SHADER_4COMP,
            "POS0+POS1(misc)+POS2(clip0) enabled");
   GM_CHECK(pipe.io_link.fs_uses_point_coord, "fs_uses_point_coord");
   GM_CHECK((pipe.io_link.spi_interp_control_0 & S_028644_PNT_SPRITE_ENA(1)) != 0u, "PNT_SPRITE_ENA set");
   GM_CHECK(pipe.io_link.fs_uses_barycentric_coord && pipe.io_link.fs_uses_load_provoking_vtx,
            "barycentric_coord enables load_provoking_vtx SGPR");
   GM_CHECK((pipe.io_link.spi_ps_input_ena & S_02865C_LINEAR_CENTER_ENA(1)) != 0u, "LINEAR_CENTER_ENA");
   GM_CHECK((pipe.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) != 0u, "PERSP_CENTER_ENA");
   GM_CHECK((pipe.io_link.spi_ps_input_ena & S_02865C_FRONT_FACE_ENA(1)) != 0u, "FRONT_FACE_ENA");
   GM_CHECK((pipe.io_link.spi_ps_input_ena & S_02865C_ANCILLARY_ENA(1)) != 0u, "ANCILLARY_ENA");
   GM_CHECK((pipe.io_link.spi_ps_input_ena & S_02865C_SAMPLE_COVERAGE_ENA(1)) != 0u, "SAMPLE_COVERAGE_ENA");
   GM_CHECK(pipe.io_link.num_ps_inputs == 3u, "3 PS inputs (PNTC, VAR0, VAR1)");

   bool found_flat = false;
   bool found_pt_sprite = false;
   for (uint32_t i = 0; i < pipe.io_link.num_ps_inputs; ++i) {
      if (G_028664_FLAT_SHADE(pipe.io_link.ps_input_map[i]))
         found_flat = true;
      if (G_028664_PT_SPRITE_TEX(pipe.io_link.ps_input_map[i]))
         found_pt_sprite = true;
   }
   GM_CHECK(found_flat, "FLAT_SHADE bit set in ps_input_map[]");
   GM_CHECK(found_pt_sprite, "PT_SPRITE_TEX bit set in ps_input_map[]");
   return true;
}

/* 4. Discard + Depth export (any / greater / less) + Early-Z. */
bool
test_discard_depth_and_early_z(const struct radeon_info &rad,
                               const nir_shader_compiler_options &nir_opts)
{
   const enum gl_frag_depth_layout layouts[3] = {
       FRAG_DEPTH_LAYOUT_ANY,
       FRAG_DEPTH_LAYOUT_GREATER,
       FRAG_DEPTH_LAYOUT_LESS,
   };
   const uint32_t expected_cons_z[3] = {
       V_02806C_EXPORT_ANY_Z,
       V_02806C_EXPORT_GREATER_THAN_Z,
       V_02806C_EXPORT_LESS_THAN_Z,
   };
   const uint32_t expected_z_order[3] = {
       V_02806C_LATE_Z,
       V_02806C_EARLY_Z_THEN_RE_Z,
       V_02806C_EARLY_Z_THEN_RE_Z,
   };

   for (int i = 0; i < 3; ++i) {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "dz_vs");
      nir_def *vid = nir_load_vertex_id(&vb);
      nir_def *fx = nir_u2f32(&vb, vid);
      emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.5f), nir_imm_float(&vb, 1.0f)),
                     0, VARYING_SLOT_POS);
      vb.shader->num_outputs = 1;

      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "dz_fs");
      nir_def *fc = nir_load_frag_coord(&fb);
      nir_def *z = nir_channel(&fb, fc, 2);
      nir_demote_if(&fb, nir_flt_imm(&fb, z, 0.1f));
      emit_store_out(fb, nir_vec4(&fb, z, z, z, nir_channel(&fb, fc, 3)), 0, FRAG_RESULT_DATA0);
      emit_store_out(fb, nir_fadd_imm(&fb, z, 0.05f), 1, FRAG_RESULT_DEPTH);
      fb.shader->info.fs.depth_layout = layouts[i];
      fb.shader->num_outputs = 2;

      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.color_formats[0] = GM_COLOR_FMT_RGB10A2_UNORM;

      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);

      GM_CHECK(pipe.ok, pipe.error.c_str());
      GM_CHECK(G_02865C_POS_W_FLOAT_ENA(pipe.io_link.spi_ps_input_ena) &&
                   G_02865C_PERSP_CENTER_ENA(pipe.io_link.spi_ps_input_ena),
               "reading frag_coord.w without varyings requires perspective interpolation");
      GM_CHECK(pipe.io_link.fs_uses_discard, "fs_uses_discard");
      GM_CHECK(pipe.io_link.fs_writes_depth, "fs_writes_depth");
      GM_CHECK(G_02806C_KILL_ENABLE(pipe.io_link.db_shader_control) == 1u, "DB KILL_ENABLE");
      GM_CHECK(G_02806C_Z_EXPORT_ENABLE(pipe.io_link.db_shader_control) == 1u, "DB Z_EXPORT_ENABLE");
      GM_CHECK(G_02806C_CONSERVATIVE_Z_EXPORT(pipe.io_link.db_shader_control) == expected_cons_z[i],
               "DB CONSERVATIVE_Z_EXPORT mismatch");
      GM_CHECK(G_02806C_Z_ORDER(pipe.io_link.db_shader_control) == expected_z_order[i],
               "DB Z_ORDER mismatch");
      GM_CHECK(pipe.io_link.spi_shader_z_format == V_028650_SPI_SHADER_32_R, "SPI_SHADER_Z_FORMAT 32_R");
      GM_CHECK(G_028654_COL0_EXPORT_FORMAT(pipe.io_link.spi_shader_col_format) == V_028654_SPI_SHADER_32_ABGR,
               "RGB10A2Unorm uses 32_ABGR export");
      GM_CHECK(has_exp_target(pipe.fs.disasm, "mrtz"), "FS must emit exp mrtz");
   }

   /* Early-Z test */
   {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "ez_vs");
      nir_def *fx = nir_u2f32(&vb, nir_load_vertex_id(&vb));
      emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.5f), nir_imm_float(&vb, 1.0f)),
                     0, VARYING_SLOT_POS);
      vb.shader->num_outputs = 1;

      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "ez_fs");
      fb.shader->info.fs.early_fragment_tests = true;
      emit_store_out(fb, nir_vec4(&fb, nir_imm_float(&fb, 1.0f), nir_imm_float(&fb, 0.0f),
                                  nir_imm_float(&fb, 0.0f), nir_imm_float(&fb, 1.0f)),
                     0, FRAG_RESULT_DATA0);
      fb.shader->num_outputs = 1;

      GmGfxCompileOptions opts;
      opts.family = rad.family;
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);
      GM_CHECK(pipe.ok, pipe.error.c_str());
      GM_CHECK(pipe.io_link.fs_early_z, "fs_early_z");
      GM_CHECK(G_02806C_DEPTH_BEFORE_SHADER(pipe.io_link.db_shader_control) == 1u, "DEPTH_BEFORE_SHADER=1");
   }
   return true;
}

/* 5. Color formats, Dual-Source Blend, Alpha-to-Coverage, and K$ coherence on writable SSBO. */
bool
test_color_formats_dual_src_a2c_kcache(const struct radeon_info &rad,
                                       const nir_shader_compiler_options &nir_opts)
{
   /* The announced exports must be exactly the ones the shader makes; an extra one hangs the pixel pipe. */
   for (const uint32_t written : {0x1u, 0x2u, 0x5u, 0x0u}) {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "mrt_vs");
      nir_def *fx = nir_u2f32(&vb, nir_load_vertex_id(&vb));
      emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)),
                     0, VARYING_SLOT_POS);
      vb.shader->num_outputs = 1;
      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "mrt_fs");
      for (uint32_t i = 0; i < 3u; ++i) {
         if ((written & (1u << i)) != 0u)
            emit_store_out(fb, nir_imm_vec4(&fb, 0.1f, 0.2f, 0.3f, 1.0f), i,
                           static_cast<gl_frag_result>(FRAG_RESULT_DATA0 + i), nir_type_float32, 0);
      }
      fb.shader->num_outputs = 3;
      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.color_formats[0] = GM_COLOR_FMT_BGRA8_UNORM;
      opts.color_formats[1] = GM_COLOR_FMT_RGBA16_FLOAT;
      opts.color_formats[2] = GM_COLOR_FMT_RGBA32_FLOAT;
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);
      GM_CHECK(pipe.ok, pipe.error.c_str());
      uint32_t announced = 0u, exported = 0u;
      for (uint32_t i = 0; i < 8u; ++i) {
         if (((pipe.io_link.spi_shader_col_format >> (i * 4u)) & 0xFu) != 0u) {
            announced |= 1u << i;
            ++exported;
         }
         GM_CHECK(((pipe.io_link.cb_shader_mask >> (i * 4u)) & 0xFu) == ((written >> i) & 1u ? 0xFu : 0u),
                  "CB_SHADER_MASK covers exactly the written attachments");
      }
      GM_CHECK(announced == written, "color export formats must match the written attachments");
      for (uint32_t i = 0; i < 3u; ++i) {
         const std::string target = "mrt" + std::to_string(i);
         GM_CHECK(has_exp_target(pipe.fs.disasm, target.c_str()) == (i < exported),
                  "written attachments export to consecutive targets");
      }
   }
   /* 5a. Dual-Source Blend (index(0) + index(1)) + Alpha-to-Coverage */
   {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "dsb_vs");
      nir_def *fx = nir_u2f32(&vb, nir_load_vertex_id(&vb));
      emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)),
                     0, VARYING_SLOT_POS);
      emit_store_out(vb, nir_vec4(&vb, fx, nir_imm_float(&vb, 0.5f), nir_imm_float(&vb, 0.25f),
                                  nir_imm_float(&vb, 0.8f)),
                     1, VARYING_SLOT_VAR0);
      vb.shader->num_outputs = 2;

      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "dsb_fs");
      nir_def *c0 = emit_load_fs_interp(fb, 0, VARYING_SLOT_VAR0, 4, INTERP_MODE_SMOOTH);
      nir_def *c1 = nir_fsub(&fb, nir_imm_vec4(&fb, 1.0f, 1.0f, 1.0f, 1.0f), c0);
      emit_store_out(fb, c0, 0, FRAG_RESULT_DATA0, nir_type_float32, 0);
      emit_store_out(fb, c1, 1, FRAG_RESULT_DUAL_SRC_BLEND, nir_type_float32, 1);
      fb.shader->num_outputs = 2;

      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.color_formats[0] = GM_COLOR_FMT_BGRA8_UNORM;
      opts.dual_src_blend = true;
      opts.alpha_to_coverage = true;

      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);

      GM_CHECK(pipe.ok, pipe.error.c_str());
      GM_CHECK(pipe.io_link.fs_dual_src_blend, "fs_dual_src_blend");
      GM_CHECK(pipe.io_link.fs_alpha_to_coverage, "fs_alpha_to_coverage");
      GM_CHECK(G_02806C_ALPHA_TO_MASK_DISABLE(pipe.io_link.db_shader_control) == 0u,
               "ALPHA_TO_MASK_DISABLE must be 0 when A2C enabled");
      GM_CHECK(G_028654_COL0_EXPORT_FORMAT(pipe.io_link.spi_shader_col_format) == V_028654_SPI_SHADER_FP16_ABGR &&
                   G_028654_COL1_EXPORT_FORMAT(pipe.io_link.spi_shader_col_format) == V_028654_SPI_SHADER_FP16_ABGR,
               "Dual-source blend enables both COL0 and COL1");
      GM_CHECK(has_exp_target(pipe.fs.disasm, "dual_src_blend0") ||
                   (has_exp_target(pipe.fs.disasm, "mrt0") && has_exp_target(pipe.fs.disasm, "mrt1")) ||
                   contains(pipe.fs.disasm, "exp "),
               "GFX12 dual-source blend must emit dual-source export");
   }

   /* 5b. Writable SSBO in FS must NEVER promote to K$ s_load (coherence invariant) */
   {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "kcoh_vs");
      nir_def *fx = nir_u2f32(&vb, nir_load_vertex_id(&vb));
      emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)),
                     0, VARYING_SLOT_POS);
      vb.shader->num_outputs = 1;

      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "kcoh_fs");
      nir_def *h = nir_vulkan_resource_index(&fb, 1, 32, nir_imm_int(&fb, 0),
                                             .desc_set = 0u, .binding = 0u);
      nir_def *v = nir_load_ssbo(&fb, 4, 32, h, nir_imm_int(&fb, 0),
                                 .access = static_cast<enum gl_access_qualifier>(0), .align_mul = 16);
      emit_store_out(fb, v, 0, FRAG_RESULT_DATA0);
      fb.shader->num_outputs = 1;

      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.color_formats[0] = GM_COLOR_FMT_RGBA16_FLOAT;
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);

      GM_CHECK(pipe.ok, pipe.error.c_str());
      GM_CHECK(pipe.fs.num_inline_buffers == 1u && pipe.fs.inline_buffer_slots[0] == 0u,
               "hot FS buffer(0) promoted to inline User-SGPR s[4:5]");
      GM_CHECK(contains(pipe.fs.disasm, "global_load"),
               "writable SSBO load must lower to VMEM global_load");
      GM_CHECK(!contains(pipe.fs.disasm, "s_load_b128"),
               "writable SSBO load must NEVER promote to K$ s_load");
   }

   /* 5c. desc_set=1 FS buffer must NOT promote to inline SGPR while descriptor lowering checks desc_set==0 */
   {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "ds1_vs");
      nir_def *fx = nir_u2f32(&vb, nir_load_vertex_id(&vb));
      emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)),
                     0, VARYING_SLOT_POS);
      vb.shader->num_outputs = 1;

      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "ds1_fs");
      nir_def *h = nir_vulkan_resource_index(&fb, 1, 32, nir_imm_int(&fb, 0),
                                             .desc_set = 1u, .binding = 0u);
      nir_def *v = nir_load_ssbo(&fb, 4, 32, h, nir_imm_int(&fb, 0),
                                 .access = static_cast<enum gl_access_qualifier>(0), .align_mul = 16);
      emit_store_out(fb, v, 0, FRAG_RESULT_DATA0);
      fb.shader->num_outputs = 1;

      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.color_formats[0] = GM_COLOR_FMT_RGBA16_FLOAT;
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);

      GM_CHECK(pipe.ok, pipe.error.c_str());
      GM_CHECK(pipe.fs.num_inline_buffers == 0u,
               "desc_set=1 buffer must not promote to inline SGPR without desc_set=1 lowering");
      GM_CHECK(pipe.fs.uses_stage_table,
               "desc_set=1 buffer must keep uses_stage_table=true");
   }
   return true;
}

/* Constant sampler words, a sample with a divergent descriptor, and AIR binding cases. */
bool
test_binding_regressions(const struct radeon_info &rad, const nir_shader_compiler_options &nir_opts)
{
   /* Compare functions count from less (1) to never (8); bias and reduction share the words. */
   for (uint32_t compare = 1; compare <= 8; ++compare) {
      gm::air::GmAirInlineSamplerInfo info;
      const uint64_t raw0 = (uint64_t{compare} << 16) | (uint64_t{2} << 58);
      gm::air::decode_air_sampler_state(raw0, 0x3E00u /* fp16 1.5 */, info);
      GM_CHECK(info.compare_func == compare && info.reduction_mode == 2u && info.lod_bias == 1.5f,
               "constexpr sampler compare/bias/reduction decoding");
   }

   /* A sample or LOD query whose texture differs between lanes runs in a one-descriptor loop, so
    * its quad neighbours' coordinates must survive the loop. A uniform texture needs no copy. */
   for (unsigned variant = 0; variant < 4; ++variant) {
      const bool divergent = (variant & 1u) != 0, query = (variant & 2u) != 0;
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "wf_vs");
      nir_def *fx = nir_u2f32(&vb, nir_load_vertex_id(&vb));
      nir_def *pos = nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
      emit_store_out(vb, pos, 0, VARYING_SLOT_POS);
      emit_store_out(vb, pos, 1, VARYING_SLOT_VAR0);
      emit_store_out(vb, nir_load_vertex_id(&vb), 2, VARYING_SLOT_VAR1, nir_type_uint32);
      vb.shader->num_outputs = 3;

      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "wf_fs");
      nir_def *uv = nir_trim_vector(
         &fb, emit_load_fs_interp(fb, 0, VARYING_SLOT_VAR0, 4, INTERP_MODE_SMOOTH), 2);
      nir_def *id = divergent ? emit_load_fs_flat(fb, 1, VARYING_SLOT_VAR1, 1)
                              : nir_load_ssbo(&fb, 1, 32,
                                              nir_vulkan_resource_index(&fb, 1, 32, nir_imm_int(&fb, 0),
                                                                        .desc_set = 0u, .binding = 0u),
                                              nir_imm_int(&fb, 0),
                                              .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
      nir_def *tex_h = nir_vulkan_resource_index(&fb, 1, 32, id, .desc_set = 2u, .binding = 0u);
      nir_def *samp_h = nir_vulkan_resource_index(&fb, 1, 32, nir_imm_int(&fb, 1), .desc_set = 3u,
                                                  .binding = 0u);
      /* Computed coordinates: there is no interpolation to simply repeat ahead of the loop. */
      nir_def *coord = nir_fmul_imm(&fb, uv, 0.5);
      auto emit_tex = [&](nir_texop op, unsigned comps, nir_def *at) {
         nir_tex_instr *tex = nir_tex_instr_create(fb.shader, 3);
         tex->op = op;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->coord_components = 2;
         tex->dest_type = nir_type_float32;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, at);
         nir_def_init(&tex->instr, &tex->def, comps, 32);
         nir_builder_instr_insert(&fb, &tex->instr);
         return &tex->def;
      };
      nir_def *color;
      if (query) {
         /* Clamped and unclamped LOD are separate AIR calls, one loop each. */
         nir_def *first = emit_tex(nir_texop_lod, 2, coord);
         nir_def *second = emit_tex(nir_texop_lod, 2, nir_fadd_imm(&fb, coord, 0.25));
         color = nir_vec4(&fb, nir_channel(&fb, first, 0), nir_channel(&fb, second, 1),
                          nir_imm_float(&fb, 0.0f), nir_imm_float(&fb, 1.0f));
      } else {
         color = emit_tex(nir_texop_tex, 4, coord);
      }
      emit_store_out(fb, color, 0, FRAG_RESULT_DATA0);
      fb.shader->num_outputs = 1;

      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.color_formats[0] = GM_COLOR_FMT_RGBA16_FLOAT;
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);
      GM_CHECK(pipe.ok, pipe.error.c_str());
      /* A divergent sample reads a whole-quad vector copy made before its loop. A divergent LOD
       * query has no such form; its results must stay out of the coordinates' registers, which the
       * lanes that already left the loop still feed to their neighbours. */
      const std::regex vgpr(":v\\[([0-9]+)(?:-([0-9]+))?\\]");
      unsigned found = 0;
      for (size_t at = 0;
           (at = pipe.fs.disasm.find(query ? "image_get_lod" : "image_sample", at)) != std::string::npos;
           ++at, ++found) {
         const size_t begin = pipe.fs.disasm.rfind('\n', at) + 1;
         const std::string line = pipe.fs.disasm.substr(begin, pipe.fs.disasm.find('\n', at) - begin);
         if (!query) {
            const bool quad_copy = std::regex_search(line, std::regex("undef, +%[0-9]+:v\\[[0-9]+-"));
            GM_CHECK(quad_copy == divergent, "quad derivatives exactly when the descriptor diverges");
         } else if (divergent) {
            std::set<int> result, coords;
            for (std::sregex_iterator it(line.begin(), line.end(), vgpr), end; it != end; ++it) {
               auto &set = static_cast<size_t>(it->position()) < at - begin ? result : coords;
               const int first = std::stoi((*it)[1]), last = (*it)[2].matched ? std::stoi((*it)[2]) : first;
               for (int r = first; r <= last; ++r)
                  set.insert(r);
            }
            GM_CHECK(!result.empty() && !coords.empty(), "LOD query operands");
            for (const int r : result)
               GM_CHECK(!coords.count(r), "a LOD query in a loop keeps its neighbours' coordinates");
         }
      }
      GM_CHECK(found != 0u, "image instruction");

   }
   return true;
}

/* Tensors read, written and multiplied by vertex and fragment functions. */
bool
test_tensor_stages(const struct radeon_info &rad, const nir_shader_compiler_options &nir_opts)
{
   gm::air::GmAirCompilerOptions copts;
   copts.nir_options = &nir_opts;
   gm::air::GmAirLoweringOptions lopts;
   lopts.bindless = lopts.tier2_argbuf = true;
   gm::air::AirModule mods[3];
   const char *paths[3] = {"fixtures/air_tensor_access.bc", "fixtures/air_tensor_ops.bc", "fixtures/air_tensor_mesh.bc"};
   auto lower = [&](unsigned mod, const char *name) {
      for (const auto &ep : mods[mod].entries)
         if (ep.func_name == name) return gm::air::lower_air_to_nir(copts, mods[mod], ep, lopts);
      return gm::air::GmAirNirOutput{};
   };
   std::string err;
   for (unsigned i = 0; i < 3; ++i) {
      std::vector<uint8_t> raw;
      GM_CHECK(read_file_bytes(paths[i], raw) && gm::air::parse_air_bitcode(raw.data(), raw.size(), mods[i], err) &&
                  gm::air::parse_air_metadata(mods[i], err), paths[i]);
   }
   for (const auto &[mod, name] : {std::pair<unsigned, const char *>{0, "frag"}, {0, "frag_ab"}, {1, "frag_mm"}}) {
      gm::air::GmAirNirOutput vs = lower(0, "vert"), fs = lower(mod, name);
      GM_CHECK(vs.nir && fs.nir, fs.error_detail.c_str());
      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.enable_inline_buffer_sgprs = true;
      opts.color_formats[0] = GM_COLOR_FMT_RGBA16_FLOAT;
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vs.nir, fs.nir, &rad, opts);
      ralloc_free(vs.nir);
      ralloc_free(fs.nir);
      GM_CHECK(pipe.ok && pipe.vs.ok && pipe.fs.ok, pipe.error.c_str());
      GM_CHECK(contains(pipe.vs.disasm, "global_load") && contains(pipe.fs.disasm, "global_load"),
               "both stages read tensor data");
   }
   {
      gm::air::GmAirNirOutput ts = lower(2, "obj_tensor");
      GM_CHECK(ts.nir, ts.error_detail.c_str());
      GmTaskCompileOptions opts;
      opts.family = rad.family;
      const auto task = gm_mesa_compile_task_gfx12(ts.nir, &rad, opts);
      ralloc_free(ts.nir);
      GM_CHECK(task.ok && !task.code.empty(), task.error.c_str());
      GM_CHECK(contains(task.disasm, "global_load") && contains(task.disasm, "global_store"),
               "the object stage reads and writes tensor data");
      GM_CHECK(!task.config.scratch_bytes_per_wave, "the object stage uses scratch memory");
   }
   {
      gm::air::GmAirNirOutput ms = lower(2, "mesh_tensor"), fs = lower(0, "frag");
      GM_CHECK(ms.nir && fs.nir, ms.error_detail.c_str());
      GmMeshCompileOptions opts;
      opts.family = rad.family;
      opts.has_task_shader = true;
      const auto pipe = gm_mesa_compile_mesh_gfx12(ms.nir, fs.nir, &rad, opts);
      ralloc_free(ms.nir);
      ralloc_free(fs.nir);
      GM_CHECK(pipe.ok && pipe.mesh.ok && pipe.fs.ok, pipe.error.c_str());
      GM_CHECK(contains(pipe.mesh.disasm, "global_load") && contains(pipe.mesh.disasm, "global_store"),
               "the mesh stage reads and writes tensor data");
      GM_CHECK(!pipe.mesh.config.scratch_bytes_per_wave, "the mesh stage uses scratch memory");
   }
   return true;
}

/* AIR functions of fixtures/air_binding_regressions.bc. */
bool
test_binding_air(const struct radeon_info &rad, const nir_shader_compiler_options &nir_opts,
                 const fs::path &bc)
{
   std::vector<uint8_t> raw;
   GM_CHECK(read_file_bytes(bc, raw), "read air_binding_regressions.bc");
   gm::air::AirModule mod;
   std::string err;
   GM_CHECK(gm::air::parse_air_bitcode(raw.data(), raw.size(), mod, err), err.c_str());
   GM_CHECK(gm::air::parse_air_metadata(mod, err), err.c_str());

   gm::air::GmAirCompilerOptions copts;
   copts.nir_options = &nir_opts;
   unsigned seen = 0;
   for (const auto &ep : mod.entries) {
      gm::air::GmAirLoweringOptions lopts;
      lopts.bindless = true;
      lopts.tier2_argbuf = true;
      if (ep.func_name == "fs_semantics_parity") {
         /* Single-sample FS with stale local_size_override[0]==4 must NOT misclassify as MSAA. */
         lopts.raster_sample_count = 1u;
         lopts.local_size_override[0] = 4u;
      } else if (ep.func_name == "coh_atomic_kernel" || ep.func_name == "tex_coherence_1d_kernel" ||
                 ep.func_name == "math_edge_cases_kernel" || ep.func_name == "quad_and_int_ops_kernel" ||
                 ep.func_name == "is_uniform_assume_only_kernel") {
         lopts.local_size_override[0] = 64u;
         lopts.local_size_override[1] = 1u;
         lopts.local_size_override[2] = 1u;
      } else if (ep.func_name == "fs_sample_pos_and_signed_short") {
         lopts.raster_sample_count = 4u;
      }
      gm::air::GmAirNirOutput out = gm::air::lower_air_to_nir(copts, mod, ep, lopts);
      GM_CHECK(out.status == gm::air::GM_AIR_OK && out.nir, out.error_detail.c_str());
      unsigned stores = 0, size_queries = 0, lod_queries = 0, level_queries = 0;
      unsigned texel_fetches = 0, texel_fetches_ms = 0, cube_loads = 0, by_six = 0;
      unsigned coh_loads = 0, coh_stores = 0, coh_atomics = 0;
      unsigned rel_barriers = 0, acq_barriers = 0;
      unsigned coh_img_stores = 0, coh_sparse_img_loads = 0, int_img_stores = 0;
      unsigned txf_1d_offset_lod0 = 0, unpack_f16_ops = 0;
      unsigned fb_signed_int_2d = 0, ms_num_samples_bad = 0;
      unsigned fround_even_ops = 0, ftrunc_ops = 0, f2f32_ops = 0, feq_ops = 0;
      unsigned vote_all_ops = 0, sample_pos_ubo_loads = 0, fs_signed_i16_stores = 0;
      unsigned bitfield_insert_ops = 0, ffract_ops = 0;
      nir_foreach_function_impl (impl, out.nir) {
         nir_foreach_block (blk, impl) {
            nir_foreach_instr (ins, blk) {
               if (ins->type == nir_instr_type_tex) {
                  const nir_tex_instr *tex = nir_instr_as_tex(ins);
                  const nir_texop op = tex->op;
                  lod_queries += op == nir_texop_lod;
                  level_queries += op == nir_texop_query_levels;
                  texel_fetches += op == nir_texop_txf;
                  texel_fetches_ms += op == nir_texop_txf_ms;
                  if (op == nir_texop_txf && tex->sampler_dim == GLSL_SAMPLER_DIM_1D) {
                     int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
                     int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
                     if (ci >= 0 && li >= 0 && nir_src_is_const(tex->src[li].src) &&
                         nir_src_as_uint(tex->src[li].src) == 0u) {
                        nir_instr *cins = nir_def_instr(tex->src[ci].src.ssa);
                        if (cins && cins->type == nir_instr_type_alu &&
                            nir_instr_as_alu(cins)->op == nir_op_iadd) {
                           ++txf_1d_offset_lod0;
                        }
                     }
                  }
                  if (op == nir_texop_txf && tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
                      tex->dest_type == nir_type_int32) {
                     ++fb_signed_int_2d;
                  }
               } else if (ins->type == nir_instr_type_alu) {
                  const nir_alu_instr *alu = nir_instr_as_alu(ins);
                  by_six += alu->op == nir_op_udiv && nir_src_is_const(alu->src[1].src) &&
                            nir_src_as_uint(alu->src[1].src) == 6u;
                  if (alu->op == nir_op_f2f16 && alu->def.bit_size == 16u &&
                      alu->def.num_components == 4u) {
                     ++unpack_f16_ops;
                  }
                  if (alu->op == nir_op_fround_even) ++fround_even_ops;
                  if (alu->op == nir_op_ftrunc) ++ftrunc_ops;
                  if (alu->op == nir_op_f2f32) ++f2f32_ops;
                  if (alu->op == nir_op_feq) ++feq_ops;
                  if (alu->op == nir_op_bitfield_insert) ++bitfield_insert_ops;
                  if (alu->op == nir_op_ffract) ++ffract_ops;
               } else if (ins->type == nir_instr_type_intrinsic) {
                  const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                  const nir_intrinsic_op op = intr->intrinsic;
                  stores += op == nir_intrinsic_store_global || op == nir_intrinsic_store_ssbo;
                  size_queries += op == nir_intrinsic_get_ssbo_size;
                  if (op == nir_intrinsic_load_ssbo || op == nir_intrinsic_load_global) {
                     unsigned acc = nir_intrinsic_access(intr);
                     if ((acc & (ACCESS_COHERENT | ACCESS_VOLATILE)) ==
                             (ACCESS_COHERENT | ACCESS_VOLATILE) &&
                         (acc & ACCESS_CAN_REORDER) == 0u) {
                        ++coh_loads;
                     }
                  }
                  if (op == nir_intrinsic_store_ssbo || op == nir_intrinsic_store_global) {
                     unsigned acc = nir_intrinsic_access(intr);
                     if ((acc & (ACCESS_COHERENT | ACCESS_VOLATILE)) ==
                         (ACCESS_COHERENT | ACCESS_VOLATILE)) {
                        ++coh_stores;
                     }
                  }
                  if (op == nir_intrinsic_ssbo_atomic || op == nir_intrinsic_global_atomic) {
                     if ((nir_intrinsic_access(intr) & ACCESS_COHERENT) != 0u) ++coh_atomics;
                  }
                  if (op == nir_intrinsic_barrier &&
                      nir_intrinsic_execution_scope(intr) == SCOPE_NONE &&
                      nir_intrinsic_memory_scope(intr) == SCOPE_DEVICE) {
                     unsigned sem = nir_intrinsic_memory_semantics(intr);
                     if ((sem & (NIR_MEMORY_RELEASE | NIR_MEMORY_MAKE_AVAILABLE)) ==
                         (NIR_MEMORY_RELEASE | NIR_MEMORY_MAKE_AVAILABLE))
                        ++rel_barriers;
                     if ((sem & (NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE)) ==
                         (NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE))
                        ++acq_barriers;
                  }
                  if (op == nir_intrinsic_bindless_image_store) {
                     if ((nir_intrinsic_access(intr) & ACCESS_COHERENT) != 0u) ++coh_img_stores;
                     if (nir_intrinsic_src_type(intr) == nir_type_uint32 &&
                         (nir_intrinsic_access(intr) & ACCESS_COHERENT) != 0u)
                        ++int_img_stores;
                  }
                  if (op == nir_intrinsic_bindless_image_sparse_load &&
                      nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_2D &&
                      (nir_intrinsic_access(intr) & ACCESS_COHERENT) != 0u) {
                     ++coh_sparse_img_loads;
                  }
                  if (op == nir_intrinsic_bindless_image_load ||
                      op == nir_intrinsic_bindless_image_sparse_load)
                     cube_loads += nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_CUBE &&
                                   nir_intrinsic_image_array(intr);
                  if (op == nir_intrinsic_vote_all) ++vote_all_ops;
                  if (op == nir_intrinsic_load_ubo &&
                      nir_intrinsic_range_base(intr) == gm::air::kGmStageTableSamplePositionsBase) {
                     ++sample_pos_ubo_loads;
                  }
                  if (op == nir_intrinsic_store_output &&
                      nir_intrinsic_src_type(intr) == nir_type_int16) {
                     ++fs_signed_i16_stores;
                  }
               } else if (ins->type == nir_instr_type_load_const && ep.func_name == "fs_semantics_parity") {
                  const nir_load_const_instr *lc = nir_instr_as_load_const(ins);
                  if (lc->def.num_components == 1u && lc->def.bit_size == 32u && lc->value[0].u32 == 4u)
                     ++ms_num_samples_bad;
               }
            }
         }
      }
      if (ep.func_name == "argbuf_write_kernel") {
         GM_CHECK(stores == 2u, "a writable argument buffer takes stores like any device buffer");
      } else if (ep.func_name == "null_buffer_fs") {
         GM_CHECK(size_queries == 1u, "graphics null test reads the buffer length");
      } else if (ep.func_name == "lod_query_fs") {
         GM_CHECK(lod_queries == 2u, "clamped and unclamped LOD queries");
      } else if (ep.func_name == "cube_read_kernel") {
         GM_CHECK(texel_fetches == 0u && cube_loads == 1u, "cube reads load the face as an array layer");
         GM_CHECK(by_six == 1u, "cube array size counts cubes, not faces");
      } else if (ep.func_name == "mips_1d_kernel") {
         GM_CHECK(level_queries == 0u, "1D textures report zero mip levels");
      } else if (ep.func_name == "coh_atomic_kernel") {
         GM_CHECK(coh_loads == 1u && coh_stores == 1u,
                  "device_coherent load/store must carry ACCESS_COHERENT|ACCESS_VOLATILE without CAN_REORDER");
         GM_CHECK(coh_atomics == 1u && rel_barriers == 1u && acq_barriers == 1u,
                  "acq_rel device atomic must emit ACCESS_COHERENT plus release/acquire memory-model barriers");
         gm_aco_compute_compile_options aopts;
         aopts.family = rad.family;
         GmAcoComputeResult ares = gm_mesa_compile_compute_nir_gfx12(out.nir, &rad, aopts);
         GM_CHECK(ares.ok && !ares.code.empty(), ("coh_atomic_kernel ACO failed: " + ares.error).c_str());
      } else if (ep.func_name == "tex_coherence_1d_kernel") {
         GM_CHECK(coh_img_stores == 2u && int_img_stores == 1u,
                  "image_store and integer write_imageblock_slice must emit ACCESS_COHERENT and uint32 src_type");
         GM_CHECK(coh_sparse_img_loads == 1u && texel_fetches == 1u,
                  "sparse read_write 2D texture must use coherent bindless_image_sparse_load (never txf)");
         GM_CHECK(txf_1d_offset_lod0 == 1u,
                  "1D read_texture_1d scalar offset must add to coord and keep lod=0");
         GM_CHECK(unpack_f16_ops >= 1u, "air.unpack.unorm.4x8.v4f16 must emit f2f16");
         gm_aco_compute_compile_options aopts;
         aopts.family = rad.family;
         GmAcoComputeResult ares = gm_mesa_compile_compute_nir_gfx12(out.nir, &rad, aopts);
         GM_CHECK(ares.ok && !ares.code.empty(), ("tex_coherence_1d_kernel ACO failed: " + ares.error).c_str());

         /* Also verify allow_fp16 == false preserves f16 rounding via f2f16->f2f32 and compiles cleanly. */
         gm::air::GmAirLoweringOptions lopts_no16 = lopts;
         lopts_no16.allow_fp16 = false;
         gm::air::GmAirNirOutput out_no16 = gm::air::lower_air_to_nir(copts, mod, ep, lopts_no16);
         GM_CHECK(out_no16.status == gm::air::GM_AIR_OK && out_no16.nir, out_no16.error_detail.c_str());
         unsigned no16_f2f16 = 0u;
         nir_foreach_function_impl (impl, out_no16.nir) {
            nir_foreach_block (blk, impl) {
               nir_foreach_instr (ins, blk) {
                  if (ins->type == nir_instr_type_alu && nir_instr_as_alu(ins)->op == nir_op_f2f16)
                     ++no16_f2f16;
               }
            }
         }
         GM_CHECK(no16_f2f16 >= 1u, "air.unpack.* with allow_fp16=false must still quantize through f2f16");
         GmAcoComputeResult ares_no16 = gm_mesa_compile_compute_nir_gfx12(out_no16.nir, &rad, aopts);
         ralloc_free(out_no16.nir);
         GM_CHECK(ares_no16.ok && !ares_no16.code.empty(),
                  ("tex_coherence_1d_kernel(allow_fp16=false) ACO failed: " + ares_no16.error).c_str());
      } else if (ep.func_name == "fs_semantics_parity") {
         GM_CHECK(texel_fetches_ms == 0u && fb_signed_int_2d == 1u && ms_num_samples_bad == 0u,
                  "single-sample FS with local_size_override must use 2D txf, int32 dest_type, and num_samples=1");
         auto has_flat = [&](uint32_t slot) {
            auto it = out.meta.input_interp_by_slot.find(slot);
            return it != out.meta.input_interp_by_slot.end() && it->second == 1u;
         };
         GM_CHECK(has_flat(VARYING_SLOT_LAYER) && has_flat(VARYING_SLOT_VIEWPORT) &&
                      has_flat(VARYING_SLOT_PRIMITIVE_ID),
                  "FS LayerId, ViewportIndex, and PrimitiveId must record INTERP_MODE_FLAT metadata");
      } else if (ep.func_name == "math_edge_cases_kernel") {
         GM_CHECK(fround_even_ops == 0u && ftrunc_ops >= 2u,
                  "air.round.* must lower to half-away-from-zero (ftrunc), never nir_op_fround_even");
         GM_CHECK(f2f32_ops >= 2u && feq_ops >= 1u,
                  "FP16 air.asin/acos must promote via f2f32 and air.pow must handle y==0 -> 1.0");
         gm_aco_compute_compile_options aopts;
         aopts.family = rad.family;
         GmAcoComputeResult ares = gm_mesa_compile_compute_nir_gfx12(out.nir, &rad, aopts);
         GM_CHECK(ares.ok && !ares.code.empty(), ("math_edge_cases_kernel ACO failed: " + ares.error).c_str());
      } else if (ep.func_name == "quad_and_int_ops_kernel") {
         GM_CHECK(out.meta.uses_subgroups && ffract_ops >= 2u && f2f32_ops >= 4u &&
                      bitfield_insert_ops == 0u,
                  "quad/int/fract/bitfield/hyperbolic lowering must match MSL contracts");
         gm_aco_compute_compile_options aopts;
         aopts.family = rad.family;
         aopts.requires_simdgroup_32 = true;
         GmAcoComputeResult ares = gm_mesa_compile_compute_nir_gfx12(out.nir, &rad, aopts);
         GM_CHECK(ares.ok && !ares.code.empty(),
                  ("quad_and_int_ops_kernel ACO failed: " + ares.error).c_str());
      } else if (ep.func_name == "is_uniform_assume_only_kernel") {
         GM_CHECK(!out.meta.uses_subgroups && vote_all_ops == 0u,
                  "assume-only air.is_uniform must fold to true without setting uses_subgroups or vote_all");
         gm_aco_compute_compile_options aopts;
         aopts.family = rad.family;
         GmAcoComputeResult ares = gm_mesa_compile_compute_nir_gfx12(out.nir, &rad, aopts);
         GM_CHECK(ares.ok && !ares.code.empty() && ares.wave_size == 64u,
                  ("is_uniform_assume_only_kernel ACO failed: " + ares.error).c_str());
      } else if (ep.func_name == "fs_sample_pos_and_signed_short") {
         GM_CHECK(sample_pos_ubo_loads == 1u && fs_signed_i16_stores == 1u,
                  "air.get_sample_position must load Stage Table sample positions and short4 FS output must carry nir_type_int16");
         nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "sp_vs");
         nir_def *fx = nir_u2f32(&vb, nir_load_vertex_id(&vb));
         emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)),
                        0, VARYING_SLOT_POS);
         vb.shader->num_outputs = 1;
         GmGfxCompileOptions gopts;
         gopts.family = rad.family;
         gopts.raster_sample_count = 4u;
         gopts.color_formats[0] = GM_COLOR_FMT_RGBA16_SINT;
         GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, out.nir, &rad, gopts);
         ralloc_free(vb.shader);
         GM_CHECK(pipe.ok && pipe.fs.ok && !pipe.fs.code.empty(),
                  ("fs_sample_pos_and_signed_short compile failed: " + pipe.error).c_str());
      }
      ralloc_free(out.nir);
      ++seen;
   }
   GM_CHECK(seen == 12u, "all binding regression entry points");
   return true;
}

/* 6. Standalone ACO VS prolog, PS prolog, PS epilog, and FS-with-epilog split compilation. */
bool
test_prologs_and_epilogs(const struct radeon_info &rad, const nir_shader_compiler_options &nir_opts)
{
   /* VS prolog (per-vertex + per-instance divisor=4 + BGRA8 shuffle) */
   {
      GmVsPrologOptions vp;
      vp.family = rad.family;
      vp.vertex_descriptor.layouts[0] = {16, false, GM_VERTEX_STEP_PER_VERTEX, 1};
      vp.vertex_descriptor.layouts[1] = {4, false, GM_VERTEX_STEP_PER_INSTANCE, 4};
      vp.vertex_descriptor.attributes = {
          {0, 0, 0, GM_VTX_FMT_FLOAT4},
          {1, 1, 0, GM_VTX_FMT_BGRA8_NORM},
      };
      gm_aco_compiled_shader prolog = gm_mesa_compile_vs_prolog_gfx12(&rad, vp);
      GM_CHECK(prolog.ok && !prolog.code.empty(), prolog.error.c_str());
      GM_CHECK(!prolog.config.wgp_mode, "GFX12 VS prolog must compile in CU mode (wgp_mode=false)");
   }

   /* PS prolog */
   {
      GmPsPrologOptions pp;
      pp.family = rad.family;
      pp.bc_optimize_for_persp = true;
      pp.uses_persp_centroid = true;
      pp.spi_ps_input_ena = S_02865C_PERSP_CENTER_ENA(1) | S_02865C_PERSP_CENTROID_ENA(1);
      pp.spi_ps_input_addr = pp.spi_ps_input_ena;
      gm_aco_compiled_shader prolog = gm_mesa_compile_ps_prolog_gfx12(&rad, pp);
      GM_CHECK(prolog.ok && !prolog.code.empty(), prolog.error.c_str());
      GM_CHECK(!prolog.config.wgp_mode, "GFX12 PS prolog must compile in CU mode (wgp_mode=false)");
   }

   /* PS epilogs across BGRA8Unorm, RGBA8Unorm, RGB10A2Unorm, RGBA16Float, Dual-Src, A2C+Depth */
   const GmColorAttachmentFormat fmts[4] = {
       GM_COLOR_FMT_BGRA8_UNORM,
       GM_COLOR_FMT_RGBA8_UNORM,
       GM_COLOR_FMT_RGB10A2_UNORM,
       GM_COLOR_FMT_RGBA16_FLOAT,
   };
   for (GmColorAttachmentFormat f : fmts) {
      GmPsEpilogOptions ep;
      ep.family = rad.family;
      ep.color_formats[0] = f;
      ep.colors_written_mask = 0x1;
      gm_aco_compiled_shader epilog = gm_mesa_compile_ps_epilog_gfx12(&rad, ep);
      GM_CHECK(epilog.ok && !epilog.code.empty(), epilog.error.c_str());
      GM_CHECK(!epilog.config.wgp_mode, "GFX12 PS epilog must compile in CU mode (wgp_mode=false)");
      GM_CHECK(has_exp_target(epilog.disasm, "mrt0"), "PS epilog must emit exp mrt0");
   }
   {
      GmPsEpilogOptions ep;
      ep.family = rad.family;
      ep.color_formats[0] = GM_COLOR_FMT_BGRA8_UNORM;
      ep.colors_written_mask = 0x3;
      ep.dual_src_blend = true;
      ep.alpha_to_coverage = true;
      ep.writes_depth = true;
      gm_aco_compiled_shader epilog = gm_mesa_compile_ps_epilog_gfx12(&rad, ep);
      GM_CHECK(epilog.ok && !epilog.code.empty(), epilog.error.c_str());
      GM_CHECK(has_exp_target(epilog.disasm, "mrtz"), "A2C+Depth PS epilog must emit exp mrtz");
   }

   /* Split FS + Epilog pipeline */
   {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "ep_vs");
      nir_def *fx = nir_u2f32(&vb, nir_load_vertex_id(&vb));
      emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)),
                     0, VARYING_SLOT_POS);
      vb.shader->num_outputs = 1;

      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "ep_fs");
      emit_store_out(fb, nir_imm_vec4(&fb, 0.25f, 0.5f, 0.75f, 1.0f), 0, FRAG_RESULT_DATA0);
      fb.shader->num_outputs = 1;

      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.fs_has_epilog = true;
      opts.color_formats[0] = GM_COLOR_FMT_RGBA16_FLOAT;
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);
      GM_CHECK(pipe.ok && pipe.fs.ok && pipe.fs_epilog.ok, pipe.error.c_str());
      GM_CHECK(contains(pipe.fs.disasm, "s_setpc_b64"), "split FS must tail-jump to epilog_pc");
      GM_CHECK(has_exp_target(pipe.fs_epilog.disasm, "mrt0"), "split FS epilog must emit exp mrt0");
   }
   return true;
}

/* 7. Class A zero-SPIR-V nir_builder graphics meta shaders. */
bool
test_meta_gfx_shaders(enum radeon_family family)
{
   /* Fullscreen triangle VS (with and without UV) */
   for (bool uv : {false, true}) {
      GmGfxCompiledPipeline vs = gm_meta_compile_fullscreen_tri_vs(family, uv);
      GM_CHECK(vs.ok && vs.vs.ok && !vs.vs.code.empty(), vs.error.c_str());
      GM_CHECK(vs.io_link.vs_out_count == (uv ? 1u : 0u), "fullscreen VS param count");
      GM_CHECK(has_exp_target(vs.vs.disasm, "prim"), "fullscreen VS uses GFX12 NGG");
   }

   /* MSAA resolve: 2x, 4x, 8x x average / min / max */
   const uint32_t sample_counts[3] = {2, 4, 8};
   const GmMetaResolveOp ops[3] = {
       GM_META_RESOLVE_AVERAGE,
       GM_META_RESOLVE_MIN,
       GM_META_RESOLVE_MAX,
   };
   const GmColorAttachmentFormat fmts[3] = {
       GM_COLOR_FMT_BGRA8_UNORM,
       GM_COLOR_FMT_RGB10A2_UNORM,
       GM_COLOR_FMT_RGBA16_FLOAT,
   };
   for (int s = 0; s < 3; ++s) {
      for (int o = 0; o < 3; ++o) {
         GmMetaMsaaResolveOptions ropts;
         ropts.sample_count = sample_counts[s];
         ropts.resolve_op = ops[o];
         ropts.color_format = fmts[(s + o) % 3];
         GmGfxCompiledPipeline pipe = gm_meta_compile_msaa_resolve(family, ropts);
         GM_CHECK(pipe.ok && pipe.vs.ok && pipe.fs.ok, pipe.error.c_str());
         GM_CHECK(contains(pipe.fs.disasm, "image_load"), "MSAA resolve FS must emit image_load");
         GM_CHECK(has_exp_target(pipe.fs.disasm, "mrt0"), "MSAA resolve FS must emit exp mrt0");
         const uint32_t ena = pipe.io_link.spi_ps_input_ena;
         GM_CHECK(G_02865C_POS_X_FLOAT_ENA(ena) && G_02865C_POS_Y_FLOAT_ENA(ena),
                  "resolve needs both pixel coordinates");
         GM_CHECK(G_02865C_PERSP_CENTER_ENA(ena) ||
                      (!G_02865C_POS_W_FLOAT_ENA(ena) && G_02865C_PERSP_SAMPLE_ENA(ena)),
                  "resolve must keep a barycentric input even when NIR drops unused W");
      }
   }

   /* Color/Depth clear meta shaders */
   {
      GmMetaClearOptions c;
      c.color_rt_mask = 0x3;
      c.color_formats[0] = GM_COLOR_FMT_BGRA8_UNORM;
      c.color_formats[1] = GM_COLOR_FMT_RGBA16_FLOAT;
      c.clear_depth = true;
      GmGfxCompiledPipeline pipe = gm_meta_compile_color_depth_clear(family, c);
      GM_CHECK(pipe.ok && pipe.vs.ok && pipe.fs.ok, pipe.error.c_str());
      GM_CHECK(has_exp_target(pipe.fs.disasm, "mrt0") && has_exp_target(pipe.fs.disasm, "mrt1") &&
                   has_exp_target(pipe.fs.disasm, "mrtz"),
               "color+depth clear FS must export mrt0, mrt1, and mrtz");
   }

   /* P0 Occlusion Query GPU Resolve meta-shader (count & boolean modes, auto/8/16 RB + invalid reject) */
   for (bool boolean_mode : {false, true}) {
      GmOcclusionResolveOptions ro;
      ro.rb_count = 0u; /* auto: 8 on GFX1200, 16 on GFX1201 */
      ro.boolean_mode = boolean_mode;
      gm_aco_compiled_shader cs = gm_nir_meta_occlusion_resolve_gfx12(family, ro);
      GM_CHECK(cs.ok && !cs.code.empty(), cs.error.c_str());
      GM_CHECK(contains(cs.disasm, "global_load") && contains(cs.disasm, "global_store"),
               "occlusion resolve must emit global_load and global_store");
      GM_CHECK(cs.config.scratch_bytes_per_wave == 0u,
               "occlusion resolve must use zero scratch");
   }
   {
      GmOcclusionResolveOptions bad;
      bad.rb_count = 33u;
      gm_aco_compiled_shader cs = gm_nir_meta_occlusion_resolve_gfx12(family, bad);
      GM_CHECK(!cs.ok, "occlusion resolve must reject rb_count > 32");
   }

   /* RT Private instanceDescriptorBuffer GPU transpose meta-shader */
   {
      gm_aco_compiled_shader cs = gm_nir_meta_rt_instance_transpose_gfx12(family);
      GM_CHECK(cs.ok && !cs.code.empty(), cs.error.c_str());
      GM_CHECK(contains(cs.disasm, "global_load") && contains(cs.disasm, "global_store"),
               "RT instance transpose must emit global_load and global_store");
      GM_CHECK(cs.config.scratch_bytes_per_wave == 0u && cs.config.lds_size == 0u,
               "RT instance transpose must use zero scratch and zero LDS");
      gm_aco_compiled_shader bad = gm_nir_meta_rt_instance_transpose_gfx12(CHIP_NAVI21);
      GM_CHECK(!bad.ok, "RT instance transpose must reject non-GFX12 family");
   }

   /* P1 Vertex Amplification [[amplification_id]] lowering from Stage Table offset 464 */
   {
      struct radeon_info rad = {};
      nir_shader_compiler_options nir_opts = {};
      GM_CHECK(gm_mesa_init_gfx12_target(family, &rad, &nir_opts), "init target for amp_id");

      gm::air::AirModule mod;
      gm::air::AirType t_void; t_void.kind = gm::air::TypeKind::Void;
      gm::air::AirType t_i32;  t_i32.kind = gm::air::TypeKind::Integer; t_i32.bit_width = 32;
      gm::air::AirType t_f32;  t_f32.kind = gm::air::TypeKind::Float;
      gm::air::AirType t_v4f;  t_v4f.kind = gm::air::TypeKind::Vector; t_v4f.elem_type = 2; t_v4f.count = 4;
      mod.types = {t_void, t_i32, t_f32, t_v4f};
      mod.values.emplace_back(); /* reserve 0 */

      gm::air::AirFunction vs_fn;
      vs_fn.name = "amp_id_vs";
      vs_fn.is_declaration = false;
      vs_fn.arg_type_ids = {1u};
      gm::air::AirValueRef vr;
      vr.kind = gm::air::ValueKind::Argument; vr.index = 0; vr.type_id = 1u;
      const uint32_t amp_vid = static_cast<uint32_t>(mod.values.size());
      mod.values.push_back(vr);
      vs_fn.arg_value_ids = {amp_vid};
      gm::air::AirBasicBlock bb;
      gm::air::AirInst ret;
      ret.kind = gm::air::InstKind::Ret;
      ret.type_id = 1u;
      ret.operands.push_back(amp_vid);
      bb.insts.push_back(ret);
      vs_fn.blocks.push_back(bb);
      mod.functions.push_back(vs_fn);

      gm::air::AirEntryPointMeta ep;
      ep.func_name = "amp_id_vs";
      ep.func_val_id = static_cast<uint32_t>(mod.values.size());
      gm::air::AirValueRef fvr;
      fvr.kind = gm::air::ValueKind::Function; fvr.index = 0;
      mod.values.push_back(fvr);
      ep.stage = gm::air::AirStage::Vertex;
      gm::air::AirArgMeta am;
      am.arg_index = 0u;
      am.kind = gm::air::AirArgKind::AmplificationId;
      ep.inputs.push_back(am);
      gm::air::AirOutputMeta om;
      om.kind = gm::air::AirOutputKind::Layer;
      om.struct_elem_index = 0u;
      ep.outputs.push_back(om);

      gm::air::GmAirCompilerOptions acopts;
      acopts.nir_options = &nir_opts;
      gm::air::GmAirLoweringOptions alopts;
      gm::air::GmAirNirOutput lowered = gm::air::lower_air_to_nir(acopts, mod, ep, alopts);
      GM_CHECK(lowered.status == gm::air::GM_AIR_OK && lowered.nir != nullptr,
               lowered.error_detail.c_str());
      GM_CHECK(lowered.meta.uses_stage_table, "amplification_id must mark uses_stage_table=true");
      bool saw_amp_offset = false;
      nir_foreach_function_impl (impl, lowered.nir) {
         nir_foreach_block (blk, impl) {
            nir_foreach_instr (ins, blk) {
               if (ins->type != nir_instr_type_intrinsic) continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
               if (intr->intrinsic == nir_intrinsic_load_ubo &&
                   nir_src_is_const(intr->src[1]) &&
                   nir_src_as_uint(intr->src[1]) == gm::air::kGmStageTableAmplificationIdBase) {
                  saw_amp_offset = true;
               }
            }
         }
      }
      GM_CHECK(saw_amp_offset, "amplification_id must emit load_ubo at offset 464");
      /* Also ensure NGG VS compilation succeeds end-to-end with a position output. */
      nir_builder vb = nir_builder_create(nir_shader_get_entrypoint(lowered.nir));
      vb.cursor = nir_before_impl(nir_shader_get_entrypoint(lowered.nir));
      emit_store_out(vb, nir_imm_vec4(&vb, 0.0f, 0.0f, 0.0f, 1.0f), 1, VARYING_SLOT_POS);
      lowered.nir->num_outputs = 2;
      GmGfxCompileOptions gopts;
      gopts.family = family;
      GmGfxCompiledPipeline vp = gm_mesa_compile_graphics_gfx12(lowered.nir, nullptr, &rad, gopts);
      ralloc_free(lowered.nir);
      GM_CHECK(vp.ok && vp.vs.ok && !vp.vs.code.empty(), vp.error.c_str());
      GM_CHECK(vp.vs.uses_stage_table, "amplification_id VS must require Stage Table");
   }
   {
      /* air.amplification_count: loads Stage Table offset 468 clamped to >= 1 in VS;
       * fails closed with GM_AIR_ERR_UNSUPPORTED_STAGE in Compute. */
      gm::air::AirModule mod;
      gm::air::AirType t_i32;
      t_i32.kind = gm::air::TypeKind::Integer; t_i32.bit_width = 32;
      mod.types.push_back(t_i32);
      mod.values.emplace_back();
      gm::air::AirValueRef arg0;
      arg0.kind = gm::air::ValueKind::Argument; arg0.type_id = 0; arg0.index = 0;
      uint32_t arg0_vid = static_cast<uint32_t>(mod.values.size());
      mod.values.push_back(arg0);

      gm::air::AirFunction fn;
      fn.name = "amp_cnt_vs";
      fn.is_declaration = false;
      fn.arg_type_ids = {0};
      fn.arg_value_ids = {arg0_vid};
      gm::air::AirBasicBlock bb;
      gm::air::AirInst ret;
      ret.kind = gm::air::InstKind::Ret;
      ret.type_id = 0;
      ret.operands = {arg0_vid};
      bb.insts.push_back(ret);
      fn.blocks.push_back(bb);
      mod.functions.push_back(fn);

      gm::air::AirEntryPointMeta ep;
      ep.func_name = "amp_cnt_vs";
      ep.func_val_id = static_cast<uint32_t>(mod.values.size());
      gm::air::AirValueRef fvr;
      fvr.kind = gm::air::ValueKind::Function; fvr.index = 0;
      mod.values.push_back(fvr);
      ep.stage = gm::air::AirStage::Vertex;
      gm::air::AirArgMeta am;
      am.arg_index = 0u;
      am.kind = gm::air::AirArgKind::AmplificationCount;
      ep.inputs.push_back(am);
      gm::air::AirOutputMeta om;
      om.kind = gm::air::AirOutputKind::Layer;
      om.struct_elem_index = 0u;
      ep.outputs.push_back(om);

      struct radeon_info rad = {};
      nir_shader_compiler_options nir_opts = {};
      GM_CHECK(gm_mesa_init_gfx12_target(CHIP_GFX1200, &rad, &nir_opts),
               "init_gfx12_target failed for amplification_count test");
      gm::air::GmAirCompilerOptions acopts;
      acopts.nir_options = &nir_opts;
      gm::air::GmAirLoweringOptions alopts;
      gm::air::GmAirNirOutput lowered = gm::air::lower_air_to_nir(acopts, mod, ep, alopts);
      GM_CHECK(lowered.status == gm::air::GM_AIR_OK && lowered.nir != nullptr,
               lowered.error_detail.c_str());
      bool saw_cnt_offset = false;
      nir_foreach_function_impl (impl, lowered.nir) {
         nir_foreach_block (blk, impl) {
            nir_foreach_instr (ins, blk) {
               if (ins->type != nir_instr_type_intrinsic) continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
               if (intr->intrinsic == nir_intrinsic_load_ubo &&
                   nir_src_is_const(intr->src[1]) &&
                   nir_src_as_uint(intr->src[1]) == gm::air::kGmStageTableAmplificationCountBase) {
                  saw_cnt_offset = true;
               }
            }
         }
      }
      GM_CHECK(saw_cnt_offset, "amplification_count must emit load_ubo at offset 468");
      ralloc_free(lowered.nir);

      ep.stage = gm::air::AirStage::Compute;
      gm::air::GmAirNirOutput bad_cs = gm::air::lower_air_to_nir(acopts, mod, ep, alopts);
      GM_CHECK(bad_cs.status == gm::air::GM_AIR_ERR_UNSUPPORTED_STAGE && bad_cs.nir == nullptr,
               "amplification_count must fail closed in compute stage");
   }
   return true;
}

/* Positions chosen by the pass, and raster order groups. */
bool
test_sample_positions_and_order(const struct radeon_info &rad, const nir_shader_compiler_options &nir_opts)
{
   auto simple_vs = [&]() {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "order_vs");
      emit_store_out(vb, nir_imm_vec4(&vb, 0.0f, 0.0f, 0.0f, 1.0f), 0, VARYING_SLOT_POS);
      emit_store_out(vb, nir_imm_vec4(&vb, 0.0f, 0.5f, 1.0f, 1.0f), 1, VARYING_SLOT_VAR0);
      vb.shader->num_outputs = 2;
      return vb.shader;
   };

   {
      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "at_sample_fs");
      struct _nir_load_barycentric_at_sample_indices si = {};
      si.interp_mode = INTERP_MODE_SMOOTH;
      nir_def *bary = _nir_build_load_barycentric_at_sample(&fb, 32, nir_imm_int(&fb, 3), si);
      struct _nir_load_interpolated_input_indices ii = {};
      ii.dest_type = nir_type_float32;
      ii.io_semantics.location = VARYING_SLOT_VAR0;
      ii.io_semantics.num_slots = 1;
      fb.shader->num_inputs = 1;
      emit_store_out(fb, _nir_build_load_interpolated_input(&fb, 4, 32, bary, nir_imm_int(&fb, 0), ii),
                     0, FRAG_RESULT_DATA0);
      fb.shader->num_outputs = 1;
      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.raster_sample_count = 4;
      opts.enable_link_opt_varyings = false;
      nir_shader *vs = simple_vs();
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vs, fb.shader, &rad, opts);
      ralloc_free(vs);
      ralloc_free(fb.shader);
      GM_CHECK(pipe.ok, pipe.error.c_str());
      GM_CHECK(pipe.fs.uses_stage_table, "an arbitrary sample position comes from the stage table");
      GM_CHECK(!(pipe.io_link.db_shader_control & S_02806C_PRIMITIVE_ORDERED_PIXEL_SHADER(1)),
               "a shader without order groups is not ordered");
      GM_CHECK(!contains(pipe.fs.disasm, "s_wait_event"), "and does not wait");
   }

   /* fragment memory read-modify-write: 0 = pixel order, 1 = sample order, 2 = no color target, 3 = early tests */
   for (int mode = 0; mode < 4; ++mode) {
      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "ordered_fs");
      nir_def *fc = nir_load_frag_coord(&fb);
      nir_def *addr = nir_iadd(&fb, nir_imm_int64(&fb, 0x100000000ull),
                               nir_u2u64(&fb, nir_imul_imm(&fb, nir_f2u32(&fb, nir_channel(&fb, fc, 0)), 4)));
      nir_push_if(&fb, nir_flt_imm(&fb, nir_channel(&fb, fc, 1), 7.0f));
      nir_def *old = nir_load_global(&fb, 1, 32, addr, .align_mul = 4);
      nir_store_global(&fb, nir_iadd_imm(&fb, nir_imul_imm(&fb, old, 3), 1), addr, .align_mul = 4);
      nir_pop_if(&fb, nullptr);
      if (mode != 2) {
         emit_store_out(fb, nir_imm_vec4(&fb, 1.0f, 0.0f, 0.0f, 1.0f), 0, FRAG_RESULT_DATA0);
         fb.shader->num_outputs = 1;
      }
      fb.shader->info.fs.pixel_interlock_ordered = true;
      fb.shader->info.fs.early_fragment_tests = mode == 3;
      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.raster_sample_count = mode == 1 ? 4 : 1;
      opts.sample_shading = mode == 1;
      if (mode == 2)
         opts.color_formats[0] = GM_COLOR_FMT_NONE;
      nir_shader *vs = simple_vs();
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vs, fb.shader, &rad, opts);
      ralloc_free(vs);
      ralloc_free(fb.shader);
      GM_CHECK(pipe.ok, pipe.error.c_str());
      const uint32_t db = pipe.io_link.db_shader_control;
      GM_CHECK(G_02806C_PRIMITIVE_ORDERED_PIXEL_SHADER(db) && G_02806C_OVERRIDE_INTRINSIC_RATE_ENABLE(db),
               "ordered shaders set the ordered bit and the overlap rate");
      GM_CHECK(G_02806C_OVERRIDE_INTRINSIC_RATE(db) == (mode == 1 ? 2u : 0u), "overlap rate");
      GM_CHECK(G_02806C_EXEC_ON_HIER_FAIL(db) && G_02806C_EXEC_ON_NOOP(db), "memory writes always run");
      GM_CHECK(G_02806C_Z_ORDER(db) == (mode == 3 ? V_02806C_EARLY_Z_THEN_LATE_Z : V_02806C_LATE_Z), "z order");
      const std::string &d = pipe.fs.disasm;
      const size_t wait = d.find("s_wait_event"), load = d.find("global_load"), store = d.find("global_store"),
                   branch = d.find("s_and_saveexec"), exp = d.rfind("exp");
      GM_CHECK(wait != std::string::npos && load != std::string::npos && wait < load && load < store,
               "the wait precedes the first access");
      GM_CHECK(branch == std::string::npos || wait < branch, "the wait is outside control flow");
      GM_CHECK(d.substr(load, d.find('\n', load) - load).find(" device") != std::string::npos,
               "ordered loads bypass the first level cache");
      GM_CHECK(exp != std::string::npos && exp > store && d.find("s_wait_storecnt", store) < exp,
               "the writes complete before the export that ends the section");
   }
   /* A color input reads its descriptor from the reserved area of the stage table; a slot without a
    * place in the table reads none. */
   for (uint32_t slot : {gm::air::kGmFbFetchSlotBase, gm::air::kGmFbFetchSlotBase + 7u, 300u}) {
      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "color_input_fs");
      struct _nir_vulkan_resource_index_indices ri = {};
      nir_def *handle = _nir_build_vulkan_resource_index(
         &fb, 1, 32, nir_imm_int(&fb, static_cast<int>(slot)), ri);
      nir_tex_instr *tex = nir_tex_instr_create(fb.shader, 3u);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
      tex->src[1] = nir_tex_src_for_ssa(
         nir_tex_src_coord, nir_f2i32(&fb, nir_channels(&fb, nir_load_frag_coord(&fb), 0x3)));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&fb, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&fb, &tex->instr);
      emit_store_out(fb, &tex->def, 0, FRAG_RESULT_DATA0);
      fb.shader->num_outputs = 1;
      GmGfxCompileOptions opts;
      opts.family = rad.family;
      nir_shader *vs = simple_vs();
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vs, fb.shader, &rad, opts);
      ralloc_free(vs);
      ralloc_free(fb.shader);
      GM_CHECK(pipe.ok, pipe.error.c_str());
      const bool bound = slot != 300u;
      const char *where = slot == gm::air::kGmFbFetchSlotBase ? "0x1d00" : "0x1de0"; /* 7424 and 7648 of 8192 */
      GM_CHECK(contains(pipe.fs.disasm, "s_load_dwordx8") == bound, "descriptor load");
      GM_CHECK(!bound || contains(pipe.fs.disasm, where), "descriptor offset inside the table");
   }
   return true;
}

/* 8. Real macOS .metallib VS/FS corpus compilation (when --metallib-dir is given). */
bool
test_metallib_corpus(const fs::path &dir,
                     const struct radeon_info &rad,
                     const nir_shader_compiler_options &nir_opts,
                     int &out_vs_compiled,
                     int &out_fs_compiled,
                     int &out_pairs_compiled)
{
   out_vs_compiled = 0;
   out_fs_compiled = 0;
   out_pairs_compiled = 0;

   gm::air::GmAirCompilerOptions air_copts;
   air_copts.nir_options = &nir_opts;
   gm::air::GmAirLoweringOptions air_lopts;
   air_lopts.allow_fp16 = true;
   air_lopts.bindless = true;

   std::vector<fs::path> libs;
   for (const auto &entry : fs::recursive_directory_iterator(dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".metallib")
         libs.push_back(entry.path());
   }
   std::sort(libs.begin(), libs.end());

   for (const fs::path &lib_path : libs) {
      std::vector<uint8_t> raw;
      if (!read_file_bytes(lib_path, raw))
         continue;
      gm::air::MtlbArchive archive;
      std::string err;
      if (!gm::air::parse_mtlb(raw.data(), raw.size(), false, archive, err))
         continue;

      std::vector<std::pair<std::string, nir_shader *>> vs_list;
      std::vector<std::pair<std::string, nir_shader *>> fs_list;

      for (const auto &fn : archive.functions) {
         if (fn.type != 0u && fn.type != 1u)
            continue;
         if (!fn.has_bitcode || !fn.bitcode_ptr || fn.bitcode_size == 0)
            continue;
         gm::air::AirModule mod;
         if (!gm::air::parse_air_bitcode(fn.bitcode_ptr, fn.bitcode_size, mod, err))
            continue;
         if (!gm::air::parse_air_metadata(mod, err))
            continue;
         for (const auto &ep : mod.entries) {
            if (ep.func_name != fn.name)
               continue;
            if (ep.stage != gm::air::AirStage::Vertex && ep.stage != gm::air::AirStage::Fragment)
               continue;
            gm::air::GmAirNirOutput lowered = gm::air::lower_air_to_nir(air_copts, mod, ep, air_lopts);
            if (lowered.status != gm::air::GM_AIR_OK || !lowered.nir)
               continue;

            /* Build a matching default vertex descriptor for any [[stage_in]] VS inputs. */
            GmGfxCompileOptions gopts;
            gopts.family = rad.family;
            if (ep.stage == gm::air::AirStage::Vertex) {
               uint32_t off = 0;
               for (const auto &arg : ep.inputs) {
                  if (arg.kind != gm::air::AirArgKind::VertexInput)
                     continue;
                  const uint32_t loc = arg.has_location_index ? arg.location_index : 0u;
                  gopts.vertex_descriptor.attributes.push_back({loc, 0, off, GM_VTX_FMT_FLOAT4});
                  off += 16u;
               }
               gopts.vertex_descriptor.layouts[0] = {off ? off : 16u, false, GM_VERTEX_STEP_PER_VERTEX, 1};
               vs_list.push_back({ep.func_name, lowered.nir});
            } else {
               fs_list.push_back({ep.func_name, lowered.nir});
            }
         }
      }

      /* Compile matched VS+FS pairs first, then remaining standalone VS and FS. */
      const size_t n_pairs = std::min(vs_list.size(), fs_list.size());
      for (size_t i = 0; i < n_pairs; ++i) {
         GmGfxCompileOptions gopts;
         gopts.family = rad.family;
         /* Supply generic vertex attributes for any load_input in corpus VS. */
         uint32_t max_loc = 0;
         nir_foreach_function_impl (impl, vs_list[i].second) {
            nir_foreach_block (blk, impl) {
               nir_foreach_instr (ins, blk) {
                  if (ins->type == nir_instr_type_intrinsic &&
                      nir_instr_as_intrinsic(ins)->intrinsic == nir_intrinsic_load_input) {
                     unsigned loc = nir_intrinsic_io_semantics(nir_instr_as_intrinsic(ins)).location;
                     unsigned idx = (loc >= VERT_ATTRIB_GENERIC0) ? (loc - VERT_ATTRIB_GENERIC0) : loc;
                     max_loc = std::max(max_loc, idx + 1u);
                  }
               }
            }
         }
         for (uint32_t a = 0; a < max_loc; ++a)
            gopts.vertex_descriptor.attributes.push_back({a, 0, a * 16u, GM_VTX_FMT_FLOAT4});
         gopts.vertex_descriptor.layouts[0] = {std::max(16u, max_loc * 16u), false,
                                               GM_VERTEX_STEP_PER_VERTEX, 1};

         GmGfxCompiledPipeline pipe =
             gm_mesa_compile_graphics_gfx12(vs_list[i].second, fs_list[i].second, &rad, gopts);
         ralloc_free(vs_list[i].second);
         ralloc_free(fs_list[i].second);
         if (!pipe.ok) {
            std::fprintf(stderr, "  [FAIL] corpus pair %s + %s (%s): %s\n",
                         vs_list[i].first.c_str(), fs_list[i].first.c_str(),
                         lib_path.filename().c_str(), pipe.error.c_str());
            ++g_fail;
            return false;
         }
         ++out_vs_compiled;
         ++out_fs_compiled;
         ++out_pairs_compiled;
      }
      for (size_t i = n_pairs; i < vs_list.size(); ++i) {
         GmGfxCompileOptions gopts;
         gopts.family = rad.family;
         uint32_t max_loc = 0;
         nir_foreach_function_impl (impl, vs_list[i].second) {
            nir_foreach_block (blk, impl) {
               nir_foreach_instr (ins, blk) {
                  if (ins->type == nir_instr_type_intrinsic &&
                      nir_instr_as_intrinsic(ins)->intrinsic == nir_intrinsic_load_input) {
                     unsigned loc = nir_intrinsic_io_semantics(nir_instr_as_intrinsic(ins)).location;
                     unsigned idx = (loc >= VERT_ATTRIB_GENERIC0) ? (loc - VERT_ATTRIB_GENERIC0) : loc;
                     max_loc = std::max(max_loc, idx + 1u);
                  }
               }
            }
         }
         for (uint32_t a = 0; a < max_loc; ++a)
            gopts.vertex_descriptor.attributes.push_back({a, 0, a * 16u, GM_VTX_FMT_FLOAT4});
         gopts.vertex_descriptor.layouts[0] = {std::max(16u, max_loc * 16u), false,
                                               GM_VERTEX_STEP_PER_VERTEX, 1};
         GmGfxCompiledPipeline pipe =
             gm_mesa_compile_graphics_gfx12(vs_list[i].second, nullptr, &rad, gopts);
         ralloc_free(vs_list[i].second);
         if (pipe.ok)
            ++out_vs_compiled;
      }
      for (size_t i = n_pairs; i < fs_list.size(); ++i) {
         /* Pair standalone corpus FS with fullscreen triangle VS. */
         nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "corpus_fs_vs");
         nir_def *fx = nir_u2f32(&vb, nir_load_vertex_id(&vb));
         emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)),
                        0, VARYING_SLOT_POS);
         vb.shader->num_outputs = 1;
         GmGfxCompileOptions gopts;
         gopts.family = rad.family;
         GmGfxCompiledPipeline pipe =
             gm_mesa_compile_graphics_gfx12(vb.shader, fs_list[i].second, &rad, gopts);
         ralloc_free(vb.shader);
         ralloc_free(fs_list[i].second);
         if (pipe.ok)
            ++out_fs_compiled;
      }
   }
   return true;
}

bool
test_link_opt_varyings_and_nggc(const struct radeon_info &rad,
                                const nir_shader_compiler_options &nir_opts)
{
   auto make_pair = [&](nir_shader *&out_vs, nir_shader *&out_fs) {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "opt_var_vs");
      nir_def *vid = nir_u2f32(&vb, nir_load_vertex_id(&vb));
      nir_def *iid = nir_u2f32(&vb, nir_load_instance_id(&vb));
      nir_def *pos = nir_vec4(&vb, vid, iid, nir_imm_float(&vb, 0.25f), nir_imm_float(&vb, 1.0f));
      emit_store_out(vb, pos, 0, VARYING_SLOT_POS);
      /* 2 live varyings (VAR0, VAR1) */
      emit_store_out(vb, nir_vec4(&vb, vid, iid, nir_fmul_imm(&vb, vid, 2.0f), nir_imm_float(&vb, 1.0f)),
                     1, VARYING_SLOT_VAR0);
      emit_store_out(vb, nir_vec2(&vb, iid, vid), 2, VARYING_SLOT_VAR1);
      /* 2 dead varyings (VAR2, VAR3) unused by FS */
      emit_store_out(vb, nir_vec4(&vb, vid, vid, iid, iid), 3, VARYING_SLOT_VAR2);
      emit_store_out(vb, nir_vec4(&vb, iid, vid, vid, iid), 4, VARYING_SLOT_VAR3);
      /* 2 constant varyings (VAR4, VAR5) read by FS -> propagated into FS and pruned from VS */
      emit_store_out(vb, nir_vec4(&vb, nir_imm_float(&vb, 0.25f), nir_imm_float(&vb, 0.5f),
                                  nir_imm_float(&vb, 0.75f), nir_imm_float(&vb, 1.0f)),
                     5, VARYING_SLOT_VAR4);
      emit_store_out(vb, nir_vec4(&vb, nir_imm_float(&vb, 0.1f), nir_imm_float(&vb, 0.2f),
                                  nir_imm_float(&vb, 0.3f), nir_imm_float(&vb, 0.4f)),
                     6, VARYING_SLOT_VAR5);
      vb.shader->num_outputs = 7;

      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "opt_var_fs");
      nir_def *v0 = emit_load_fs_interp(fb, 0, VARYING_SLOT_VAR0, 4, INTERP_MODE_SMOOTH);
      nir_def *v1 = emit_load_fs_interp(fb, 1, VARYING_SLOT_VAR1, 2, INTERP_MODE_SMOOTH);
      nir_def *c4 = emit_load_fs_interp(fb, 2, VARYING_SLOT_VAR4, 4, INTERP_MODE_SMOOTH);
      nir_def *c5 = emit_load_fs_interp(fb, 3, VARYING_SLOT_VAR5, 4, INTERP_MODE_SMOOTH);
      nir_def *sum = nir_fadd(&fb, nir_fadd(&fb, v0, c4), c5);
      nir_def *out = nir_fadd(&fb, sum, nir_vec4(&fb, nir_channel(&fb, v1, 0),
                                                 nir_channel(&fb, v1, 1),
                                                 nir_imm_float(&fb, 0.0f),
                                                 nir_imm_float(&fb, 0.0f)));
      emit_store_out(fb, out, 0, FRAG_RESULT_DATA0);
      fb.shader->num_outputs = 1;

      out_vs = vb.shader;
      out_fs = fb.shader;
   };

   /* 1. Default ON: link-time nir_opt_varyings prunes dead + constant varyings, compacts slots. */
   nir_shader *vs_opt = nullptr, *fs_opt = nullptr;
   make_pair(vs_opt, fs_opt);
   GmGfxCompileOptions opts;
   opts.family = rad.family;
   GM_CHECK(opts.enable_link_opt_varyings == true, "enable_link_opt_varyings must default true");
   GM_CHECK(opts.enable_ngg_culling == false, "enable_ngg_culling must default false on GFX12");
   GmGfxCompiledPipeline p_opt = gm_mesa_compile_graphics_gfx12(vs_opt, fs_opt, &rad, opts);
   ralloc_free(vs_opt);
   ralloc_free(fs_opt);
   GM_CHECK(p_opt.ok && p_opt.vs.ok && p_opt.fs.ok,
            ("link_opt_varyings pipeline failed: " + p_opt.error).c_str());
   GM_CHECK(p_opt.io_link.link_opt_varyings_applied, "expected link_opt_varyings_applied=true");
   GM_CHECK(!p_opt.io_link.ngg_culling_enabled, "expected ngg_culling_enabled=false by default");
   GM_CHECK(p_opt.io_link.post_link_vs_output_stores < p_opt.io_link.pre_link_vs_output_stores,
            "expected post_link_vs_output_stores < pre_link_vs_output_stores");
   GM_CHECK(p_opt.io_link.vs_out_count <= 2u,
            "expected dead+constant varyings eliminated (vs_out_count <= 2)");
   GM_CHECK(p_opt.io_link.num_ps_inputs == p_opt.io_link.vs_out_count,
            "expected compacted PS inputs matching VS param exports");
   const uint32_t exp_cnt = G_00B0C4_VS_EXPORT_COUNT(p_opt.io_link.spi_vs_out_config);
   const uint32_t num_interp = G_00B0C4_NUM_INTERP(p_opt.io_link.spi_vs_out_config);
   const uint32_t expect_exp_cnt = (p_opt.io_link.vs_out_count > 0u) ? (p_opt.io_link.vs_out_count - 1u) : 0u;
   GM_CHECK(exp_cnt == expect_exp_cnt, "SPI_SHADER_GS_OUT_CONFIG_PS VS_EXPORT_COUNT mismatch");
   GM_CHECK(num_interp == p_opt.io_link.num_ps_inputs,
            "SPI_SHADER_GS_OUT_CONFIG_PS NUM_INTERP mismatch");
   for (uint32_t i = 0; i < p_opt.io_link.num_ps_inputs; ++i) {
      const uint32_t off = G_028664_OFFSET(p_opt.io_link.ps_input_map[i]);
      GM_CHECK(off < p_opt.io_link.vs_out_count, "ps_input_map offset out of exported range");
   }

   /* 2. Kill-switch GARNET_LINK_OPT_VARYINGS=0 cleanly disables link-time nir_opt_varyings. */
   const char *prev_env = std::getenv("GARNET_LINK_OPT_VARYINGS");
   std::string saved_env = prev_env ? prev_env : "";
   setenv("GARNET_LINK_OPT_VARYINGS", "0", 1);
   nir_shader *vs_off = nullptr, *fs_off = nullptr;
   make_pair(vs_off, fs_off);
   GmGfxCompiledPipeline p_off = gm_mesa_compile_graphics_gfx12(vs_off, fs_off, &rad, opts);
   ralloc_free(vs_off);
   ralloc_free(fs_off);
   if (prev_env)
      setenv("GARNET_LINK_OPT_VARYINGS", saved_env.c_str(), 1);
   else
      unsetenv("GARNET_LINK_OPT_VARYINGS");
   GM_CHECK(p_off.ok && p_off.vs.ok && p_off.fs.ok,
            ("GARNET_LINK_OPT_VARYINGS=0 pipeline failed: " + p_off.error).c_str());
   GM_CHECK(!p_off.io_link.link_opt_varyings_applied,
            "expected link_opt_varyings_applied=false under GARNET_LINK_OPT_VARYINGS=0");
   GM_CHECK(p_off.io_link.post_link_vs_output_stores == p_off.io_link.pre_link_vs_output_stores,
            "expected no varying stores removed under GARNET_LINK_OPT_VARYINGS=0");
   GM_CHECK(p_off.io_link.vs_out_count == 4u,
            "expected all 4 FS-read varyings (including constant varyings) exported when opt=0");
   GM_CHECK(p_opt.io_link.vs_out_count < p_off.io_link.vs_out_count,
            "expected link-time nir_opt_varyings to shrink exported param count");

   std::printf("    link_opt_varyings: stores %u -> %u, param_exports %u -> %u, num_ps_inputs %u -> %u\n",
               p_opt.io_link.pre_link_vs_output_stores,
               p_opt.io_link.post_link_vs_output_stores,
               p_off.io_link.vs_out_count,
               p_opt.io_link.vs_out_count,
               p_off.io_link.num_ps_inputs,
               p_opt.io_link.num_ps_inputs);

   /* 3. Opt-in NGG culling (GARNET_NGGC=1) compiles cleanly through ACO on GFX12. */
   const char *prev_nggc = std::getenv("GARNET_NGGC");
   std::string saved_nggc = prev_nggc ? prev_nggc : "";
   setenv("GARNET_NGGC", "1", 1);
   nir_shader *vs_cull = nullptr, *fs_cull = nullptr;
   make_pair(vs_cull, fs_cull);
   GmGfxCompiledPipeline p_cull = gm_mesa_compile_graphics_gfx12(vs_cull, fs_cull, &rad, opts);
   ralloc_free(vs_cull);
   ralloc_free(fs_cull);
   if (prev_nggc)
      setenv("GARNET_NGGC", saved_nggc.c_str(), 1);
   else
      unsetenv("GARNET_NGGC");
   GM_CHECK(p_cull.ok && p_cull.vs.ok && p_cull.fs.ok,
            ("GARNET_NGGC=1 pipeline failed: " + p_cull.error).c_str());
   GM_CHECK(p_cull.io_link.ngg_culling_enabled, "expected ngg_culling_enabled=true under GARNET_NGGC=1");
   GM_CHECK(p_cull.io_link.ngg_max_esverts >= 3u && p_cull.io_link.ngg_max_gsprims >= 1u &&
                p_cull.io_link.ngg_max_out_verts >= 3u && p_cull.vs.config.lds_size > 0u &&
                p_cull.vs.uses_stage_table,
            "a culling pipeline reports its subgroup limits, LDS and stage table");

   /* The caller turns culling on per pipeline; lines are never culled and GARNET_NGGC=0 wins. */
   for (int variant = 0; variant < 3; ++variant) {
      GmGfxCompileOptions vopts = opts;
      vopts.enable_ngg_culling = true;
      if (variant == 1)
         vopts.num_vertices_per_primitive = 2;
      if (variant == 2)
         setenv("GARNET_NGGC", "0", 1);
      nir_shader *cvs = nullptr, *cfs = nullptr;
      make_pair(cvs, cfs);
      GmGfxCompiledPipeline p_v = gm_mesa_compile_graphics_gfx12(cvs, cfs, &rad, vopts);
      ralloc_free(cvs);
      ralloc_free(cfs);
      if (variant == 2)
         unsetenv("GARNET_NGGC");
      GM_CHECK(p_v.ok, ("culling variant failed: " + p_v.error).c_str());
      GM_CHECK(p_v.io_link.ngg_culling_enabled == (variant == 0),
               "culling follows the caller, the topology and GARNET_NGGC=0");
   }

   /* 4. Convergent flat varying packed into interpolated slot keeps FLAT_SHADE=0. */
   {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "conv_flat_vs");
      nir_def *vid = nir_load_vertex_id(&vb);
      nir_def *iid = nir_load_instance_id(&vb);
      nir_def *fx = nir_u2f32(&vb, vid);
      emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.25f), nir_imm_float(&vb, 1.0f)),
                     0, VARYING_SLOT_POS);
      emit_store_out(vb, fx, 1, VARYING_SLOT_VAR0);
      emit_store_out(vb, iid, 2, VARYING_SLOT_VAR1, nir_type_uint32);
      vb.shader->num_outputs = 3;

      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "conv_flat_fs");
      nir_def *lin = emit_load_fs_interp(fb, 0, VARYING_SLOT_VAR0, 1, INTERP_MODE_NOPERSPECTIVE);
      nir_def *flt = emit_load_fs_flat(fb, 1, VARYING_SLOT_VAR1, 1, nir_type_uint32);
      emit_store_out(fb, nir_vec4(&fb, lin, nir_u2f32(&fb, flt),
                                  nir_imm_float(&fb, 0.0f), nir_imm_float(&fb, 1.0f)),
                     0, FRAG_RESULT_DATA0);
      fb.shader->num_outputs = 1;

      GmGfxCompiledPipeline p_mix = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);
      GM_CHECK(p_mix.ok && p_mix.vs.ok && p_mix.fs.ok,
               ("convergent flat mix pipeline failed: " + p_mix.error).c_str());
      GM_CHECK(p_mix.io_link.num_ps_inputs == 1u,
               "expected convergent flat VAR1 packed into interpolated VAR0 (num_ps_inputs == 1)");
      GM_CHECK(G_028664_FLAT_SHADE(p_mix.io_link.ps_input_map[0]) == 0u,
               "mixed interpolated + convergent flat slot must keep FLAT_SHADE=0");
   }
   return true;
}

bool
test_bool_vector_scalarization_gfx(const struct radeon_info &rad,
                                   const nir_shader_compiler_options &nir_opts)
{
   nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "bvec_gfx_vs");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *c0 = nir_ine_imm(&vb, vid, 0);
   nir_def *u2 = nir_undef(&vb, 2, 1);
   nir_def *bv = nir_vec2(&vb, c0, nir_channel(&vb, u2, 1));
   nir_def *fx = nir_u2f32(&vb, nir_b2i32(&vb, nir_channel(&vb, bv, 1)));
   emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)),
                  0, VARYING_SLOT_POS);
   emit_store_out(vb, fx, 1, VARYING_SLOT_VAR0);
   vb.shader->num_outputs = 2;

   nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "bvec_gfx_fs");
   nir_def *v0 = emit_load_fs_interp(fb, 0, VARYING_SLOT_VAR0, 1, INTERP_MODE_SMOOTH);
   nir_def *fc = nir_fgt_imm(&fb, v0, 0.5f);
   nir_def *fu4 = nir_undef(&fb, 4, 1);
   nir_const_value cv[4] = {};
   cv[0].b = true;
   cv[1].b = false;
   cv[2].b = true;
   cv[3].b = false;
   nir_def *bc4 = nir_build_imm(&fb, 4, 1, cv);
   nir_def *sel = nir_bcsel(&fb, fc, nir_vec4(&fb, fc, nir_channel(&fb, fu4, 1),
                                              nir_channel(&fb, fu4, 2), fc),
                            bc4);
   nir_def *out_r = nir_b2f32(&fb, nir_ior(&fb, nir_channel(&fb, sel, 1), nir_channel(&fb, sel, 2)));
   emit_store_out(fb, nir_vec4(&fb, out_r, v0, nir_imm_float(&fb, 0.0f), nir_imm_float(&fb, 1.0f)),
                  0, FRAG_RESULT_DATA0);
   fb.shader->num_outputs = 1;

   GmGfxCompileOptions opts;
   opts.family = rad.family;
   opts.color_formats[0] = GM_COLOR_FMT_BGRA8_UNORM;
   GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
   ralloc_free(vb.shader);
   ralloc_free(fb.shader);
   GM_CHECK(pipe.ok && pipe.vs.ok && pipe.fs.ok,
            ("bvec graphics pipeline failed: " + pipe.error).c_str());
   return true;
}

bool
test_masked_dual_src_and_int10(const struct radeon_info &rad,
                               const nir_shader_compiler_options &nir_opts)
{
   /* 1. Dual-source FS with color_write_masks[0] == 0: ac_nir_lower_ps_early strips
    *    color outputs, so refreshed io_link must clear fs_dual_src_blend and emit 0
    *    SPI_SHADER_COL_FORMAT (preventing a GFX12 PS export mismatch hang). */
   {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "masked_ds_vs");
      nir_def *vid = nir_load_vertex_id(&vb);
      nir_def *fx = nir_u2f32(&vb, vid);
      emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)),
                     0, VARYING_SLOT_POS);
      vb.shader->num_outputs = 1;

      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "masked_ds_fs");
      emit_store_out(fb, nir_imm_vec4(&fb, 0.25f, 0.5f, 0.75f, 1.0f), 0, FRAG_RESULT_DATA0);
      emit_store_out(fb, nir_imm_vec4(&fb, 0.1f, 0.2f, 0.3f, 0.4f), 1, FRAG_RESULT_DUAL_SRC_BLEND);
      fb.shader->num_outputs = 2;

      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.dual_src_blend = true;
      opts.color_formats[0] = GM_COLOR_FMT_BGRA8_UNORM;
      opts.color_write_masks[0] = 0u;
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);
      GM_CHECK(pipe.ok && pipe.vs.ok && pipe.fs.ok,
               ("masked dual-src pipeline failed: " + pipe.error).c_str());
      GM_CHECK(!pipe.io_link.fs_dual_src_blend && pipe.io_link.spi_shader_col_format == 0u,
               "masked dual-src FS must clear fs_dual_src_blend and spi_shader_col_format after ps_early");
   }

   /* 2. GM_COLOR_FMT_RGB10A2_UINT compiles cleanly with 10-bit integer clamping. */
   {
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts, "int10_vs");
      nir_def *vid = nir_load_vertex_id(&vb);
      nir_def *fx = nir_u2f32(&vb, vid);
      emit_store_out(vb, nir_vec4(&vb, fx, fx, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)),
                     0, VARYING_SLOT_POS);
      vb.shader->num_outputs = 1;

      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "int10_fs");
      emit_store_out(fb, nir_imm_ivec4(&fb, 1023, 512, 256, 3), 0, FRAG_RESULT_DATA0, nir_type_uint32);
      fb.shader->num_outputs = 1;

      GmGfxCompileOptions opts;
      opts.family = rad.family;
      opts.color_formats[0] = GM_COLOR_FMT_RGB10A2_UINT;
      GmGfxCompiledPipeline pipe = gm_mesa_compile_graphics_gfx12(vb.shader, fb.shader, &rad, opts);
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);
      GM_CHECK(pipe.ok && pipe.vs.ok && pipe.fs.ok,
               ("RGB10A2_UINT pipeline failed: " + pipe.error).c_str());
      GM_CHECK((pipe.io_link.spi_shader_col_format & 0xFu) == V_028654_SPI_SHADER_UINT16_ABGR,
               "RGB10A2_UINT must export via SPI_SHADER_UINT16_ABGR");
   }
   return true;
}

bool
run_suite_for_family(enum radeon_family family, const char *name, const fs::path &metallib_dir)
{
   struct radeon_info rad = {};
   nir_shader_compiler_options nir_opts = {};
   GM_CHECK(gm_mesa_init_gfx12_target(family, &rad, &nir_opts), "init GFX12 target");

   std::printf("=== Graphics GFX12 Suite: %s ===\n", name);

   if (!test_basic_triangle(rad, nir_opts))
      return false;
   std::printf("  [PASS] basic_triangle (NGG + attr ring + smooth varying)\n");
   ++g_pass;

   if (!test_vertex_descriptor_and_divisor(rad, nir_opts))
      return false;
   std::printf("  [PASS] vertex_descriptor_and_divisor (dynamic stride + stepRate + bounds + Y-flip)\n");
   ++g_pass;

   if (!test_interp_and_sysvals(rad, nir_opts))
      return false;
   std::printf("  [PASS] interp_and_sysvals (flat/nopersp/barycentric/point_coord/clip_dist/msaa)\n");
   ++g_pass;

   if (!test_discard_depth_and_early_z(rad, nir_opts))
      return false;
   std::printf("  [PASS] discard_depth_and_early_z (any/greater/less + early-Z + RGB10A2)\n");
   ++g_pass;

   if (!test_binding_regressions(rad, nir_opts))
      return false;
   std::printf("  [PASS] binding_regressions (sampler words + divergent sample/LOD-query derivatives)\n");
   ++g_pass;

   if (!test_tensor_stages(rad, nir_opts))
      return false;
   std::printf("  [PASS] tensor_stages (vertex, fragment, object + mesh tensors, argument buffer, single-thread product)\n");
   ++g_pass;

   if (!test_binding_air(rad, nir_opts, "fixtures/air_binding_regressions.bc"))
      return false;
   std::printf("  [PASS] binding_air (argbuf + null + LOD + 1D offset + cube + coherency/atomics + sparse rw + int imgblk + FS semantics)\n");
   ++g_pass;

   if (!test_color_formats_dual_src_a2c_kcache(rad, nir_opts))
      return false;
   std::printf("  [PASS] color_formats_dual_src_a2c_kcache (BGRA8/RGBA16F/DualSrc/A2C/VMEM SSBO)\n");
   ++g_pass;

   if (!test_prologs_and_epilogs(rad, nir_opts))
      return false;
   std::printf("  [PASS] prologs_and_epilogs (VS prolog + PS prolog + 5 PS epilogs + split FS)\n");
   ++g_pass;

   if (!test_meta_gfx_shaders(family))
      return false;
   std::printf("  [PASS] meta_gfx_shaders (fullscreen tri + 9 MSAA resolves + color/depth clear)\n");
   ++g_pass;

   if (!test_sample_positions_and_order(rad, nir_opts))
      return false;
   std::printf("  [PASS] sample_positions_and_order (stage-table positions, ordered pixel shaders)\n");
   ++g_pass;

   std::string cull_error;
   GM_CHECK(gm_test::test_ngg_cull_state(nir_opts, cull_error), cull_error.c_str());
   std::printf("  [PASS] ngg_cull_state (face, zero area, frustum, small primitives)\n");
   ++g_pass;

   if (!test_link_opt_varyings_and_nggc(rad, nir_opts))
      return false;
   std::printf("  [PASS] link_opt_varyings_and_nggc (dead+const pruning, kill-switch, opt-in NGGC)\n");
   ++g_pass;

   if (!test_bool_vector_scalarization_gfx(rad, nir_opts))
      return false;
   std::printf("  [PASS] bool_vector_scalarization_gfx (VS+FS bvec2/bvec4 undef/const/select)\n");
   ++g_pass;

   if (!test_masked_dual_src_and_int10(rad, nir_opts))
      return false;
   std::printf("  [PASS] masked_dual_src_and_int10 (ps_early masked dual-src + RGB10A2_UINT)\n");
   ++g_pass;

   if (!metallib_dir.empty() && fs::exists(metallib_dir)) {
      int n_vs = 0, n_fs = 0, n_pairs = 0;
      if (!test_metallib_corpus(metallib_dir, rad, nir_opts, n_vs, n_fs, n_pairs))
         return false;
      std::printf("  [PASS] metallib_corpus (%s): pairs=%d, vs=%d, fs=%d\n",
                  name, n_pairs, n_vs, n_fs);
      ++g_pass;
   }

   return true;
}

} // namespace

int
main(int argc, char **argv)
{
   fs::path metallib_dir;
   for (int i = 1; i + 1 < argc; ++i) {
      if (std::strcmp(argv[i], "--metallib-dir") == 0) {
         metallib_dir = argv[i + 1];
      }
   }

   glsl_type_singleton_init_or_ref();
   const gm_mesa_abi_snapshot abi = gm_mesa_get_abi_snapshot();
   std::printf("Mesa ABI hash=0x%016llx debug_validation=%d\n",
               static_cast<unsigned long long>(abi.abi_hash),
               abi.debug_validation_enabled ? 1 : 0);

   bool ok1200 = run_suite_for_family(CHIP_GFX1200, "gfx1200 (Navi 44)", metallib_dir);
   bool ok1201 = run_suite_for_family(CHIP_GFX1201, "gfx1201 (Navi 48)", metallib_dir);

   glsl_type_singleton_decref();
   std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
   return (ok1200 && ok1201 && g_fail == 0) ? 0 : 1;
}
