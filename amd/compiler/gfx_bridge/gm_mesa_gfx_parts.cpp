// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
#include "gm_mesa_gfx_internal.h"

using namespace gm::gfx_detail;


gm_aco_compiled_shader
gm_mesa_compile_vs_prolog_gfx12(const struct radeon_info *rad_info,
                                const GmVsPrologOptions &opts)
{
   gm_aco_compiled_shader err;
   if (!rad_info || (rad_info->family != CHIP_GFX1200 && rad_info->family != CHIP_GFX1201)) {
      err.error = "gm_mesa_compile_vs_prolog_gfx12: unsupported GFX12 family";
      return err;
   }
   if (opts.vertex_descriptor.attributes.empty()) {
      err.error = "gm_mesa_compile_vs_prolog_gfx12: requires at least one vertex attribute";
      return err;
   }

   struct ac_shader_args ac = {};
   struct ac_arg prolog_inputs = {};
   /* Merged GFX12 NGG system SGPRs s[0..7] */
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &ac.ring_offsets);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.gs_tg_info);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.merged_wave_info);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.tess_offchip_offset);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.gs_attr_offset);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
   /* VS prolog User-Data SGPRs */
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_VALUE, &prolog_inputs);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_CONST_ADDR, &ac.vertex_buffers);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.base_vertex);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.start_instance);
   /* GFX12 NGG VGPRs */
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.gs_vtx_offset[0]);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.gs_prim_id);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.gs_vtx_offset[1]);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.vertex_id);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.instance_id);

   struct aco_vs_prolog_info pinfo = {};
   pinfo.inputs = prolog_inputs;
   pinfo.is_ngg = true;
   pinfo.next_stage = MESA_SHADER_FRAGMENT;

   unsigned max_attr = 0;
   for (const auto &attr : opts.vertex_descriptor.attributes) {
      if (attr.attribute_index >= ACO_MAX_VERTEX_ATTRIBS ||
          attr.buffer_index >= kGmGfx12MaxVertexBuffers)
         continue;
      max_attr = std::max<unsigned>(max_attr, attr.attribute_index + 1u);
      const GmVertexBufferLayout &layout = opts.vertex_descriptor.layouts[attr.buffer_index];
      if (layout.step_function == GM_VERTEX_STEP_PER_INSTANCE) {
         pinfo.instance_rate_inputs |= (1u << attr.attribute_index);
         if (layout.step_rate == 0u)
            pinfo.zero_divisors |= (1u << attr.attribute_index);
         else if (layout.step_rate > 1u)
            pinfo.nontrivial_divisors |= (1u << attr.attribute_index);
      } else if (layout.step_function == GM_VERTEX_STEP_CONSTANT) {
         pinfo.instance_rate_inputs |= (1u << attr.attribute_index);
         pinfo.zero_divisors |= (1u << attr.attribute_index);
      }
      if (attr.format == GM_VTX_FMT_BGRA8_NORM)
         pinfo.post_shuffle |= (1u << attr.attribute_index);
   }
   pinfo.num_attributes = max_attr ? max_attr : 1u;

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = false;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_NEXT_GEN_GEOMETRY_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(opts.wave_size == 32u ? 32u : 64u);
   aco_info.vs.has_prolog = true;

   void *raw = nullptr;
   aco_compile_vs_prolog(&aco_opts, &aco_info, &pinfo, &ac, &gm_gfx_aco_build_binary_cb, &raw);
   gm_aco_compiled_shader res = extract_aco_result(raw, "GFX12 VS Prolog");
   res.num_user_sgprs = 5u;
   return res;
}

gm_aco_compiled_shader
gm_mesa_compile_ps_epilog_gfx12(const struct radeon_info *rad_info,
                                const GmPsEpilogOptions &opts)
{
   gm_aco_compiled_shader err;
   if (!rad_info || (rad_info->family != CHIP_GFX1200 && rad_info->family != CHIP_GFX1201)) {
      err.error = "gm_mesa_compile_ps_epilog_gfx12: unsupported GFX12 family";
      return err;
   }

   struct ac_shader_args ac = {};
   struct aco_ps_epilog_info einfo = {};

   if (opts.writes_depth)
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &einfo.depth);
   if (opts.writes_stencil)
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &einfo.stencil);
   if (opts.writes_sample_mask)
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &einfo.samplemask);

   for (unsigned i = 0; i < MAX_DRAW_BUFFERS; ++i) {
      einfo.color_map[i] = static_cast<uint8_t>(i);
      if ((opts.colors_written_mask & (1u << i)) != 0u) {
         ac_add_arg(&ac, AC_ARG_VGPR, 4, AC_ARG_VALUE, &einfo.colors[i]);
      } else {
         ac_add_arg(&ac, AC_ARG_VGPR, 4, AC_ARG_VALUE, nullptr);
      }
   }

   uint8_t int8_mask = 0, int10_mask = 0;
   einfo.spi_shader_col_format = build_color_format_masks(
       opts.color_formats, static_cast<uint64_t>(opts.colors_written_mask) << FRAG_RESULT_DATA0,
       opts.dual_src_blend, opts.alpha_to_coverage, int8_mask, int10_mask);
   einfo.color_is_int8 = int8_mask;
   einfo.color_is_int10 = int10_mask;
   einfo.mrt0_is_dual_src = opts.dual_src_blend;
   einfo.alpha_to_coverage_via_mrtz =
       opts.alpha_to_coverage && (opts.writes_depth || opts.writes_stencil || opts.writes_sample_mask);
   einfo.alpha_to_one = opts.alpha_to_one;
   einfo.alpha_func = COMPARE_FUNC_ALWAYS;
   einfo.spi_shader_z_format = static_cast<uint8_t>(ac_get_spi_shader_z_format(
       opts.writes_depth, opts.writes_stencil, opts.writes_sample_mask,
       einfo.alpha_to_coverage_via_mrtz));

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = false;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_PIXEL_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(opts.wave_size == 32u ? 32u : 64u);
   aco_info.workgroup_size = aco_info.wave_size;

   void *raw = nullptr;
   aco_compile_ps_epilog(&aco_opts, &aco_info, &einfo, &ac, &gm_gfx_aco_build_binary_cb, &raw);
   return extract_aco_result(raw, "GFX12 PS Epilog");
}

gm_aco_compiled_shader
gm_mesa_compile_ps_prolog_gfx12(const struct radeon_info *rad_info,
                                const GmPsPrologOptions &opts)
{
   gm_aco_compiled_shader err;
   if (!rad_info || (rad_info->family != CHIP_GFX1200 && rad_info->family != CHIP_GFX1201)) {
      err.error = "gm_mesa_compile_ps_prolog_gfx12: unsupported GFX12 family";
      return err;
   }

   struct ac_shader_args ac = {};
   struct ac_arg stage_table_va = {};
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &stage_table_va);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.prim_mask);

   const uint32_t ena = opts.spi_ps_input_ena ? opts.spi_ps_input_ena : S_02865C_PERSP_CENTER_ENA(1);
   if (ena & S_02865C_PERSP_SAMPLE_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.persp_sample);
   if (ena & S_02865C_PERSP_CENTER_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.persp_center);
   if (ena & S_02865C_PERSP_CENTROID_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.persp_centroid);
   if (ena & S_02865C_PERSP_PULL_MODEL_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 3, AC_ARG_VALUE, &ac.pull_model);
   if (ena & S_02865C_LINEAR_SAMPLE_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.linear_sample);
   if (ena & S_02865C_LINEAR_CENTER_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.linear_center);
   if (ena & S_02865C_LINEAR_CENTROID_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.linear_centroid);
   if (ena & S_02865C_LINE_STIPPLE_TEX_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.line_stipple_tex_ena);
   if (ena & S_02865C_POS_X_FLOAT_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.frag_pos[0]);
   if (ena & S_02865C_POS_Y_FLOAT_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.frag_pos[1]);
   if (ena & S_02865C_POS_Z_FLOAT_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.frag_pos[2]);
   if (ena & S_02865C_POS_W_FLOAT_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.frag_pos[3]);
   if (ena & S_02865C_FRONT_FACE_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.front_face);
   if (ena & S_02865C_ANCILLARY_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.ancillary);
   if (ena & S_02865C_SAMPLE_COVERAGE_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.sample_coverage);
   if (ena & S_02865C_POS_FIXED_PT_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.pos_fixed_pt);

   struct aco_ps_prolog_info pinfo = {};
   pinfo.bc_optimize_for_persp = opts.bc_optimize_for_persp;
   pinfo.bc_optimize_for_linear = opts.bc_optimize_for_linear;
   pinfo.force_persp_sample_interp = opts.force_persp_sample_interp;
   pinfo.force_linear_sample_interp = opts.force_linear_sample_interp;
   pinfo.force_persp_center_interp = opts.force_persp_center_interp;
   pinfo.force_linear_center_interp = opts.force_linear_center_interp;
   pinfo.uses_persp_centroid = opts.uses_persp_centroid;
   pinfo.uses_linear_centroid = opts.uses_linear_centroid;
   pinfo.internal_bindings = stage_table_va;

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = false;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_PIXEL_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(opts.wave_size == 32u ? 32u : 64u);
   aco_info.workgroup_size = aco_info.wave_size;
   aco_info.ps.spi_ps_input_ena = opts.spi_ps_input_ena;
   aco_info.ps.spi_ps_input_addr = opts.spi_ps_input_addr;
   aco_info.ps.has_prolog = true;

   void *raw = nullptr;
   aco_compile_ps_prolog(&aco_opts, &aco_info, &pinfo, &ac, &gm_gfx_aco_build_binary_cb, &raw);
   return extract_aco_result(raw, "GFX12 PS Prolog");
}
