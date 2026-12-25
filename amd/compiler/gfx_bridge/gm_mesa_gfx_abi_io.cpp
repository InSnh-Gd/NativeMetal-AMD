// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
#include "gm_mesa_gfx_internal.h"

namespace gm::gfx_detail {

namespace {

bool
decode_res_index(nir_def *handle, uint32_t &out_desc_set, nir_def *&out_slot)
{
   if (!handle)
      return false;
   nir_instr *h_instr = nir_def_instr(handle);
   if (!h_instr || h_instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *h_intr = nir_instr_as_intrinsic(h_instr);
   if (h_intr->intrinsic != nir_intrinsic_vulkan_resource_index)
      return false;
   out_desc_set = nir_intrinsic_desc_set(h_intr);
   out_slot = h_intr->src[0].ssa;
   return true;
}

void
scan_stage_resource_usage(const nir_shader *nir,
                          uint32_t max_inline_bufs,
                          bool enable_inline_bufs,
                          uint32_t &out_hot_buf_mask,
                          bool &out_uses_stage_table,
                          bool &out_uses_tier2_heap)
{
   out_hot_buf_mask = 0;
   out_uses_stage_table = false;
   out_uses_tier2_heap = false;
   const bool compact_inline =
       gm_mesa_opt_env_enabled("GARNET_COMPACT_INLINE_SLOTS", "GARNET_NO_COMPACT_INLINE_SLOTS");
   uint32_t used_buf_mask = 0;
   constexpr uint32_t kStageTableSlot = 31u;

   auto record_buf = [&](nir_def *handle) {
      uint32_t ds = 0;
      nir_def *slot = nullptr;
      if (!decode_res_index(handle, ds, slot))
         return;
      if (ds == 0u && nir_src_is_const(nir_src_for_ssa(slot))) {
         const uint32_t s = nir_src_as_uint(nir_src_for_ssa(slot));
         const uint32_t max_slot = compact_inline ? kStageTableSlot : max_inline_bufs;
         if (s < max_slot && enable_inline_bufs) {
            used_buf_mask |= (1u << s);
            return;
         }
      }
      out_uses_stage_table = true;
   };

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               for (unsigned i = 0; i < tex->num_srcs; ++i) {
                  if (tex->src[i].src_type == nir_tex_src_texture_handle ||
                      tex->src[i].src_type == nir_tex_src_sampler_handle) {
                     uint32_t ds = 0;
                     nir_def *slot = nullptr;
                     if (decode_res_index(tex->src[i].src.ssa, ds, slot)) {
                        if (ds >= 2u)
                           out_uses_tier2_heap = true;
                        else
                           out_uses_stage_table = true;
                     }
                  }
               }
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_ssbo:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_ssbo_atomic:
            case nir_intrinsic_ssbo_atomic_swap:
               record_buf(intr->src[0].ssa);
               break;
            case nir_intrinsic_store_ssbo:
               record_buf(intr->src[1].ssa);
               break;
            case nir_intrinsic_get_ssbo_size:
               out_uses_stage_table = true;
               break;
            case nir_intrinsic_bindless_image_load:
            case nir_intrinsic_bindless_image_sparse_load:
            case nir_intrinsic_bindless_image_store:
            case nir_intrinsic_bindless_image_size:
            case nir_intrinsic_bindless_image_samples:
            case nir_intrinsic_bindless_image_atomic:
            case nir_intrinsic_bindless_image_atomic_swap: {
               uint32_t ds = 0;
               nir_def *slot = nullptr;
               if (decode_res_index(intr->src[0].ssa, ds, slot)) {
                  if (ds >= 2u)
                     out_uses_tier2_heap = true;
                  else
                     out_uses_stage_table = true;
               }
               break;
            }
            default:
               break;
            }
         }
      }
   }

   uint32_t picked = 0u;
   for (uint32_t s = 0u; s < kStageTableSlot; ++s) {
      if ((used_buf_mask & (1u << s)) == 0u)
         continue;
      if (picked < max_inline_bufs) {
         out_hot_buf_mask |= (1u << s);
         ++picked;
      } else {
         out_uses_stage_table = true;
      }
   }
}

} // namespace

void
build_gfx12_vs_args(const nir_shader *vs_nir,
                    const GmGfxCompileOptions &opts,
                    gm_gfx12_vs_args &out)
{
   out = gm_gfx12_vs_args{};

   uint32_t hot_buf_mask = 0;
   scan_stage_resource_usage(vs_nir, kGmGfx12MaxVsInlineBuffers, opts.enable_inline_buffer_sgprs,
                             hot_buf_mask, out.uses_stage_table, out.uses_tier2_heap);

   /* Merged GFX12 NGG system SGPRs s[0..7] */
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.ac.ring_offsets);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.gs_tg_info);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.merged_wave_info);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.tess_offchip_offset);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.gs_attr_offset);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);

   /* User-Data SGPRs starting at SPI_SHADER_USER_DATA_GS_0 (s[8..23], max 16) */
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.stage_table_va);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.tier2_heap_va);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.base_vertex);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.start_instance);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.draw_id);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ngg_state);

   uint8_t n_inline = 0;
   for (uint32_t s = 0; s < 31u && n_inline < kGmGfx12MaxVsInlineBuffers; ++s) {
      if ((hot_buf_mask & (1u << s)) != 0u) {
         ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.inline_buffer_vas[n_inline]);
         out.inline_buffer_slots[n_inline] = static_cast<uint8_t>(s);
         out.inline_buffer_mask |= (1u << s);
         ++n_inline;
      }
   }
   out.num_inline_buffers = n_inline;
   out.num_user_sgprs = static_cast<uint8_t>(8u + 2u * n_inline);

   /* Hardware GFX12 NGG VGPRs: gs_vtx_offset[0], gs_prim_id, gs_vtx_offset[1], vertex_id, instance_id */
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.gs_vtx_offset[0]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.gs_prim_id);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.gs_vtx_offset[1]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.vertex_id);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.instance_id);
}

uint32_t
compute_fs_spi_ps_input_ena(const nir_shader *fs_nir, bool &out_uses_provoking_vtx)
{
   uint32_t ena = 0;
   out_uses_provoking_vtx = false;

   nir_foreach_function_impl (impl, fs_nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_barycentric_pixel:
               if (nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE)
                  ena |= S_02865C_LINEAR_CENTER_ENA(1);
               else
                  ena |= S_02865C_PERSP_CENTER_ENA(1);
               break;
            case nir_intrinsic_load_barycentric_centroid:
               if (nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE)
                  ena |= S_02865C_LINEAR_CENTROID_ENA(1);
               else
                  ena |= S_02865C_PERSP_CENTROID_ENA(1);
               break;
            case nir_intrinsic_load_barycentric_sample:
               if (nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE)
                  ena |= S_02865C_LINEAR_SAMPLE_ENA(1);
               else
                  ena |= S_02865C_PERSP_SAMPLE_ENA(1);
               break;
            case nir_intrinsic_load_barycentric_model:
               ena |= S_02865C_PERSP_PULL_MODEL_ENA(1);
               break;
            case nir_intrinsic_load_frag_coord_xy:
               ena |= S_02865C_POS_X_FLOAT_ENA(1) | S_02865C_POS_Y_FLOAT_ENA(1);
               break;
            case nir_intrinsic_load_frag_coord_z:
               ena |= S_02865C_POS_Z_FLOAT_ENA(1);
               break;
            case nir_intrinsic_load_frag_coord_w_rcp:
               ena |= S_02865C_POS_W_FLOAT_ENA(1);
               break;
            case nir_intrinsic_load_frag_coord:
               ena |= S_02865C_POS_X_FLOAT_ENA(1) | S_02865C_POS_Y_FLOAT_ENA(1) |
                      S_02865C_POS_Z_FLOAT_ENA(1) | S_02865C_POS_W_FLOAT_ENA(1);
               break;
            case nir_intrinsic_load_pixel_coord:
               ena |= S_02865C_POS_FIXED_PT_ENA(1);
               break;
            case nir_intrinsic_load_front_face:
            case nir_intrinsic_load_front_face_fsign:
               ena |= S_02865C_FRONT_FACE_ENA(1);
               break;
            case nir_intrinsic_load_sample_id:
            case nir_intrinsic_load_layer_id:
            case nir_intrinsic_load_frag_shading_rate:
               ena |= S_02865C_ANCILLARY_ENA(1);
               break;
            case nir_intrinsic_load_sample_mask_in:
               ena |= S_02865C_SAMPLE_COVERAGE_ENA(1);
               break;
            case nir_intrinsic_load_provoking_vtx_amd:
               out_uses_provoking_vtx = true;
               break;
            default:
               break;
            }
         }
      }
   }

   /* Match Mesa 27 radv_shader_graphics.c:853-875:
    *   1. POS_W_FLOAT_ENA requires at least one perspective barycentric set.
    *   2. GFX12 requires at least one PERSP_* / LINEAR_* (never LINE_STIPPLE_TEX).
    * Without this, a frag_coord-only FS (e.g. MSAA resolve) emits
    * SPI_PS_INPUT_ENA = 0xF00 and hard-hangs RX 9060 XT (IRQFaults=0). */
   const uint32_t persp_mask = S_02865C_PERSP_SAMPLE_ENA(1) | S_02865C_PERSP_CENTER_ENA(1) |
                               S_02865C_PERSP_CENTROID_ENA(1) | S_02865C_PERSP_PULL_MODEL_ENA(1);
   const uint32_t linear_mask = S_02865C_LINEAR_SAMPLE_ENA(1) | S_02865C_LINEAR_CENTER_ENA(1) |
                                S_02865C_LINEAR_CENTROID_ENA(1);
   if (G_02865C_POS_W_FLOAT_ENA(ena) && (ena & persp_mask) == 0u)
      ena |= S_02865C_PERSP_CENTER_ENA(1);
   if ((ena & (persp_mask | linear_mask)) == 0u)
      ena |= S_02865C_PERSP_SAMPLE_ENA(1);
   return ena;
}

void
build_gfx12_fs_args(const nir_shader *fs_nir,
                    const GmGfxCompileOptions &opts,
                    uint32_t spi_ps_input_ena,
                    bool uses_load_provoking_vtx,
                    gm_gfx12_fs_args &out)
{
   out = gm_gfx12_fs_args{};
   out.uses_load_provoking_vtx = uses_load_provoking_vtx;

   uint32_t hot_buf_mask = 0;
   scan_stage_resource_usage(fs_nir, kGmGfx12MaxFsInlineBuffers, opts.enable_inline_buffer_sgprs,
                             hot_buf_mask, out.uses_stage_table, out.uses_tier2_heap);

   /* User-Data SGPRs starting at SPI_SHADER_USER_DATA_PS_0 (s[0..15]) */
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.stage_table_va);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.tier2_heap_va);

   uint8_t n_inline = 0;
   for (uint32_t s = 0; s < 31u && n_inline < kGmGfx12MaxFsInlineBuffers; ++s) {
      if ((hot_buf_mask & (1u << s)) != 0u) {
         ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.inline_buffer_vas[n_inline]);
         out.inline_buffer_slots[n_inline] = static_cast<uint8_t>(s);
         out.inline_buffer_mask |= (1u << s);
         ++n_inline;
      }
   }
   out.num_inline_buffers = n_inline;
   uint8_t user_sgprs = static_cast<uint8_t>(4u + 2u * n_inline);

   if (opts.fs_has_epilog) {
      ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.epilog_pc);
      ++user_sgprs;
   }
   out.num_user_sgprs = user_sgprs;

   /* Hardware PS system SGPRs */
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.prim_mask);
   if (uses_load_provoking_vtx) {
      ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.load_provoking_vtx);
   }

   /* Hardware PS VGPRs in exact silicon bit order, then compacted via SPI_PS_INPUT_ENA */
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.persp_sample);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.persp_center);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.persp_centroid);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 3, AC_ARG_VALUE, &out.ac.pull_model);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.linear_sample);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.linear_center);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.linear_centroid);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.line_stipple_tex_ena);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.frag_pos[0]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.frag_pos[1]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.frag_pos[2]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.frag_pos[3]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.front_face);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.ancillary);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.sample_coverage);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.pos_fixed_pt);

   ac_compact_ps_vgpr_args(&out.ac, spi_ps_input_ena);
}

uint32_t
build_color_format_masks(const std::array<GmColorAttachmentFormat, kGmGfx12MaxColorTargets> &fmts,
                         uint64_t outputs_written,
                         bool dual_src_blend,
                         bool alpha_to_coverage,
                         uint8_t &out_is_int8,
                         uint8_t &out_is_int10)
{
   uint32_t spi_col = 0;
   out_is_int8 = 0;
   out_is_int10 = 0;
   for (uint32_t i = 0; i < kGmGfx12MaxColorTargets; ++i) {
      /* Announcing an export the shader never makes hangs the pixel pipe. */
      if ((outputs_written & (BITFIELD64_BIT(FRAG_RESULT_DATA0 + i) |
                              BITFIELD64_BIT(FRAG_RESULT_COLOR))) == 0)
         continue;
      const uint32_t nib = gm_gfx12_spi_col_format_for(fmts[i], alpha_to_coverage && i == 0u);
      spi_col |= (nib << (i * 4u));
      if (fmts[i] == GM_COLOR_FMT_RGBA8_UINT || fmts[i] == GM_COLOR_FMT_RGBA8_SINT)
         out_is_int8 |= static_cast<uint8_t>(1u << i);
      if (fmts[i] == GM_COLOR_FMT_RGB10A2_UINT)
         out_is_int10 |= static_cast<uint8_t>(1u << i);
   }
   const bool writes_col0 =
       (outputs_written & (BITFIELD64_BIT(FRAG_RESULT_DATA0) | BITFIELD64_BIT(FRAG_RESULT_COLOR))) != 0;
   const bool writes_dual1 = (outputs_written & BITFIELD64_BIT(FRAG_RESULT_DUAL_SRC_BLEND)) != 0;
   if (dual_src_blend && (writes_col0 || writes_dual1)) {
      uint32_t c0 = spi_col & 0xFu;
      if (c0 == V_028654_SPI_SHADER_ZERO)
         c0 = V_028654_SPI_SHADER_FP16_ABGR;
      spi_col = (spi_col & ~0xFFu) | c0 | (c0 << 4u);
   }
   return spi_col;
}

void
refresh_fs_outputs_after_ps_early(const nir_shader *fs_nir,
                                  const GmGfxCompileOptions &opts,
                                  GmGfxIoLinkInfo &io_link,
                                  uint8_t &out_is_int8,
                                  uint8_t &out_is_int10)
{
   const uint64_t ow = fs_nir->info.outputs_written;
   const bool writes_col0 =
       (ow & (BITFIELD64_BIT(FRAG_RESULT_DATA0) | BITFIELD64_BIT(FRAG_RESULT_COLOR))) != 0;
   const bool writes_dual1 = (ow & BITFIELD64_BIT(FRAG_RESULT_DUAL_SRC_BLEND)) != 0;

   io_link.fs_uses_discard = fs_nir->info.fs.uses_discard;
   io_link.fs_writes_depth = (ow & BITFIELD64_BIT(FRAG_RESULT_DEPTH)) != 0;
   io_link.fs_writes_stencil = (ow & BITFIELD64_BIT(FRAG_RESULT_STENCIL)) != 0;
   io_link.fs_writes_sample_mask = (ow & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)) != 0;
   io_link.fs_early_z = fs_nir->info.fs.early_fragment_tests;
   io_link.fs_writes_memory = fs_nir->info.writes_memory;
   io_link.fs_dual_src_blend = (opts.dual_src_blend && writes_col0) || writes_dual1;
   io_link.fs_alpha_to_coverage = opts.alpha_to_coverage;

   io_link.spi_shader_col_format =
       build_color_format_masks(opts.color_formats, ow, io_link.fs_dual_src_blend,
                                io_link.fs_alpha_to_coverage, out_is_int8, out_is_int10);
   io_link.cb_shader_mask = ac_get_cb_shader_mask(io_link.spi_shader_col_format);

   const bool mrtz_alpha =
       io_link.fs_alpha_to_coverage &&
       (io_link.fs_writes_depth || io_link.fs_writes_stencil || io_link.fs_writes_sample_mask);
   io_link.spi_shader_z_format = ac_get_spi_shader_z_format(
       io_link.fs_writes_depth, io_link.fs_writes_stencil, io_link.fs_writes_sample_mask,
       mrtz_alpha);

   uint32_t z_order = V_02806C_EARLY_Z_THEN_LATE_Z;
   uint32_t cons_z = V_02806C_EXPORT_ANY_Z;
   if (io_link.fs_writes_depth) {
      if (fs_nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_GREATER) {
         cons_z = V_02806C_EXPORT_GREATER_THAN_Z;
         z_order = V_02806C_EARLY_Z_THEN_RE_Z;
      } else if (fs_nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_LESS) {
         cons_z = V_02806C_EXPORT_LESS_THAN_Z;
         z_order = V_02806C_EARLY_Z_THEN_RE_Z;
      } else {
         cons_z = V_02806C_EXPORT_ANY_Z;
         z_order = V_02806C_LATE_Z;
      }
   }
   if (io_link.fs_writes_memory)
      z_order = V_02806C_LATE_Z;
   if (io_link.fs_early_z)
      z_order = V_02806C_EARLY_Z_THEN_LATE_Z;

   uint32_t db_ctrl = 0;
   db_ctrl |= S_02806C_Z_EXPORT_ENABLE(io_link.fs_writes_depth ? 1u : 0u);
   db_ctrl |= S_02806C_STENCIL_TEST_VAL_EXPORT_ENABLE(io_link.fs_writes_stencil ? 1u : 0u);
   db_ctrl |= S_02806C_MASK_EXPORT_ENABLE(io_link.fs_writes_sample_mask ? 1u : 0u);
   db_ctrl |= S_02806C_KILL_ENABLE(io_link.fs_uses_discard ? 1u : 0u);
   db_ctrl |= S_02806C_Z_ORDER(z_order);
   db_ctrl |= S_02806C_DEPTH_BEFORE_SHADER(io_link.fs_early_z ? 1u : 0u);
   db_ctrl |= S_02806C_CONSERVATIVE_Z_EXPORT(cons_z);
   db_ctrl |= S_02806C_ALPHA_TO_MASK_DISABLE(io_link.fs_alpha_to_coverage ? 0u : 1u);
   db_ctrl |= S_02806C_EXEC_ON_HIER_FAIL(io_link.fs_writes_memory ? 1u : 0u);
   db_ctrl |= S_02806C_EXEC_ON_NOOP(io_link.fs_writes_memory ? 1u : 0u);
   if (io_link.fs_ordered) {
      db_ctrl |= S_02806C_PRIMITIVE_ORDERED_PIXEL_SHADER(1u) |
                 S_02806C_OVERRIDE_INTRINSIC_RATE_ENABLE(1u) |
                 S_02806C_OVERRIDE_INTRINSIC_RATE(
                     io_link.fs_ordered_per_sample ? util_logbase2(opts.raster_sample_count) : 0u);
   }
   io_link.db_shader_control = db_ctrl;
}


} // namespace gm::gfx_detail

using namespace gm::gfx_detail;


uint32_t
gm_gfx12_spi_col_format_for(GmColorAttachmentFormat fmt, bool alpha_to_coverage_rt0)
{
   switch (fmt) {
   case GM_COLOR_FMT_NONE:
      return alpha_to_coverage_rt0 ? V_028654_SPI_SHADER_32_AR : V_028654_SPI_SHADER_ZERO;
   case GM_COLOR_FMT_BGRA8_UNORM:
   case GM_COLOR_FMT_RGBA8_UNORM:
   case GM_COLOR_FMT_RGBA16_FLOAT:
   case GM_COLOR_FMT_A8_UNORM:
      return V_028654_SPI_SHADER_FP16_ABGR;
   case GM_COLOR_FMT_RGB10A2_UNORM:
   case GM_COLOR_FMT_RGBA32_FLOAT:
   case GM_COLOR_FMT_RGBA32_UINT:
   case GM_COLOR_FMT_RGBA32_SINT:
      return V_028654_SPI_SHADER_32_ABGR;
   case GM_COLOR_FMT_R32_FLOAT:
      return alpha_to_coverage_rt0 ? V_028654_SPI_SHADER_32_AR : V_028654_SPI_SHADER_32_R;
   case GM_COLOR_FMT_RG32_FLOAT:
      return alpha_to_coverage_rt0 ? V_028654_SPI_SHADER_32_ABGR : V_028654_SPI_SHADER_32_GR;
   case GM_COLOR_FMT_RGBA8_UINT:
   case GM_COLOR_FMT_RGBA16_UINT:
   case GM_COLOR_FMT_RGB10A2_UINT:
      return V_028654_SPI_SHADER_UINT16_ABGR;
   case GM_COLOR_FMT_RGBA8_SINT:
   case GM_COLOR_FMT_RGBA16_SINT:
      return V_028654_SPI_SHADER_SINT16_ABGR;
   default:
      return V_028654_SPI_SHADER_ZERO;
   }
}

bool
gm_mesa_link_graphics_io_gfx12(nir_shader *vs_nir,
                               nir_shader *fs_nir,
                               const GmGfxCompileOptions &opts,
                               GmGfxIoLinkInfo *out_link,
                               std::string *out_err)
{
   if (!vs_nir || !out_link) {
      if (out_err)
         *out_err = "null vs_nir or out_link";
      return false;
   }
   if (vs_nir->info.stage != MESA_SHADER_VERTEX &&
       vs_nir->info.stage != MESA_SHADER_TESS_EVAL &&
       vs_nir->info.stage != MESA_SHADER_MESH) {
      if (out_err)
         *out_err = "pre-raster shader must be MESA_SHADER_VERTEX, MESA_SHADER_TESS_EVAL, or MESA_SHADER_MESH";
      return false;
   }
   if (fs_nir && fs_nir->info.stage != MESA_SHADER_FRAGMENT) {
      if (out_err)
         *out_err = "fs_nir must have MESA_SHADER_FRAGMENT stage";
      return false;
   }

   *out_link = GmGfxIoLinkInfo{};
   std::memset(out_link->vs_output_param_offset, AC_EXP_PARAM_UNDEFINED,
               sizeof(out_link->vs_output_param_offset));

   nir_shader_gather_info(vs_nir, nir_shader_get_entrypoint(vs_nir));
   if (fs_nir)
      nir_shader_gather_info(fs_nir, nir_shader_get_entrypoint(fs_nir));

   const uint64_t vs_written = vs_nir->info.outputs_written;
   /* A mesh shader exports these with the primitive rather than with its vertices. */
   const uint64_t per_prim =
       vs_nir->info.stage == MESA_SHADER_MESH ? vs_written & vs_nir->info.per_primitive_outputs : 0;
   const uint64_t per_vertex = vs_written & ~per_prim;

   /* Position & clip/cull/misc exports (PA_CL_VS_OUT_CNTL + SPI_SHADER_POS_FORMAT) */
   uint8_t clip_mask = 0;
   if (vs_nir->info.clip_distance_array_size > 0) {
      const unsigned n = std::min<unsigned>(vs_nir->info.clip_distance_array_size, 8u);
      clip_mask = static_cast<uint8_t>((1u << n) - 1u);
   } else {
      if (vs_written & VARYING_BIT_CLIP_DIST0)
         clip_mask |= 0x0Fu;
      if (vs_written & VARYING_BIT_CLIP_DIST1)
         clip_mask |= 0xF0u;
   }
   out_link->clip_dist_mask = clip_mask;
   out_link->vs_writes_point_size = (vs_written & VARYING_BIT_PSIZ) != 0;
   out_link->vs_writes_layer = (per_vertex & VARYING_BIT_LAYER) != 0;
   out_link->vs_writes_viewport = (per_vertex & VARYING_BIT_VIEWPORT) != 0;
   out_link->spi_shader_idx_format =
       (per_prim & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)) ? V_028708_SPI_SHADER_2COMP : V_028708_SPI_SHADER_1COMP;
   out_link->metal_dx_clip_space_z = true;
   out_link->metal_y_flip_viewport = !opts.flip_y_in_vs;

   const bool has_misc_vec =
       out_link->vs_writes_point_size || out_link->vs_writes_layer || out_link->vs_writes_viewport;
   const bool has_ccdist0 = (clip_mask & 0x0Fu) != 0;
   const bool has_ccdist1 = (clip_mask & 0xF0u) != 0;

   uint32_t pa_cl_vs_out_cntl = 0;
   pa_cl_vs_out_cntl |= (clip_mask & 0xFFu); /* CLIP_DIST_ENA_0..7 at bits [0..7] */
   pa_cl_vs_out_cntl |= S_028818_USE_VTX_POINT_SIZE(out_link->vs_writes_point_size ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_USE_VTX_RENDER_TARGET_INDX(out_link->vs_writes_layer ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_USE_VTX_VIEWPORT_INDX(out_link->vs_writes_viewport ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_VS_OUT_MISC_VEC_ENA(has_misc_vec ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_VS_OUT_MISC_SIDE_BUS_ENA(has_misc_vec ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_VS_OUT_CCDIST0_VEC_ENA(has_ccdist0 ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_VS_OUT_CCDIST1_VEC_ENA(has_ccdist1 ? 1u : 0u);
   out_link->pa_cl_vs_out_cntl = pa_cl_vs_out_cntl;

   unsigned pos_exports = 1u; /* POS0 always exported */
   if (has_misc_vec)
      ++pos_exports;
   if (has_ccdist0)
      ++pos_exports;
   if (has_ccdist1)
      ++pos_exports;
   uint32_t pos_fmt = S_02864C_POS0_EXPORT_FORMAT(V_02864C_SPI_SHADER_4COMP);
   if (pos_exports >= 2u)
      pos_fmt |= S_02864C_POS1_EXPORT_FORMAT(V_02864C_SPI_SHADER_4COMP);
   if (pos_exports >= 3u)
      pos_fmt |= S_02864C_POS2_EXPORT_FORMAT(V_02864C_SPI_SHADER_4COMP);
   if (pos_exports >= 4u)
      pos_fmt |= S_02864C_POS3_EXPORT_FORMAT(V_02864C_SPI_SHADER_4COMP);
   out_link->spi_shader_pos_format = pos_fmt;

   /* Deterministic pre-raster output parameter slot assignment (VARYING_SLOT_VAR0..VAR31, etc.) */
   uint32_t param_count = 0;
   uint64_t param_mask = vs_written & ~(VARYING_BIT_POS | VARYING_BIT_PSIZ | VARYING_BIT_LAYER |
                                        VARYING_BIT_VIEWPORT | VARYING_BIT_CLIP_DIST0 |
                                        VARYING_BIT_CLIP_DIST1 | VARYING_BIT_CULL_DIST0 |
                                        VARYING_BIT_CULL_DIST1 | VARYING_BIT_PRIMITIVE_INDICES |
                                        VARYING_BIT_PRIMITIVE_COUNT | VARYING_BIT_CULL_PRIMITIVE);

   if (fs_nir) {
      const uint64_t fs_reads = fs_nir->info.inputs_read;
      /* Mesh shaders write the primitive ID themselves; other stages have it added in NGG lowering. */
      if ((fs_reads & VARYING_BIT_PRIMITIVE_ID) != 0 && vs_nir->info.stage != MESA_SHADER_MESH)
         out_link->vs_exports_prim_id = true;
      /* Export only varyings consumed by FS (keeping deterministic slot order). */
      param_mask &= fs_reads;
   }

   for (unsigned slot = 0; slot < 64u; ++slot) {
      if ((param_mask & ~per_prim & (UINT64_C(1) << slot)) == 0)
         continue;
      if (param_count >= kGmGfx12MaxPsInputs) {
         if (out_err)
            *out_err = "VS parameter export count exceeds 32 GFX12 attribute slots";
         return false;
      }
      out_link->vs_output_param_offset[slot] = static_cast<uint8_t>(param_count++);
   }
   if (out_link->vs_exports_prim_id) {
      if (param_count >= kGmGfx12MaxPsInputs) {
         if (out_err)
            *out_err = "VS parameter export count exceeds 32 slots with primitive_id";
         return false;
      }
      out_link->vs_output_param_offset[VARYING_SLOT_PRIMITIVE_ID] = static_cast<uint8_t>(param_count++);
   }

   /* Per-primitive attributes follow the per-vertex ones, after the slot the hardware always
    * reserves for a vertex attribute. */
   const uint32_t vertex_params = param_count;
   for (unsigned slot = 0; slot < 64u; ++slot) {
      if ((param_mask & per_prim & (UINT64_C(1) << slot)) == 0)
         continue;
      param_count = std::max(param_count, 1u);
      if (param_count >= kGmGfx12MaxPsInputs) {
         if (out_err)
            *out_err = "mesh parameter export count exceeds 32 GFX12 attribute slots";
         return false;
      }
      out_link->vs_output_param_offset[slot] = static_cast<uint8_t>(param_count++);
   }
   const uint32_t prim_params = (param_mask & per_prim) ? param_count - std::max(vertex_params, 1u) : 0u;

   out_link->vs_out_count = param_count;
   out_link->vs_attr_ring_stride_bytes = 16u * std::max<uint32_t>(1u, param_count);

   /* Build FS input mapping (SPI_PS_INPUT_CNTL_0..N-1) matching ac_nir_get_io_driver_location */
   uint32_t num_ps_inputs = 0;
   if (fs_nir) {
      /* Track flat-shaded vs interpolated inputs per slot. With Mesa 27
       * nir_opt_varyings + nir_io_mix_convergent_flat_with_interpolated, a
       * convergent flat scalar can be packed into an interpolated vec4 slot;
       * matching radv_ps_input_type_bits(), FLAT_SHADE must remain 0 whenever
       * any component in that slot is interpolated. */
      uint64_t flat_inputs_mask = 0;
      uint64_t interp_inputs_mask = 0;
      nir_foreach_function_impl (impl, fs_nir) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_input) {
                  unsigned loc = nir_intrinsic_io_semantics(intr).location;
                  if (loc < 64u)
                     flat_inputs_mask |= (UINT64_C(1) << loc);
               } else if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
                  unsigned loc = nir_intrinsic_io_semantics(intr).location;
                  if (loc < 64u)
                     interp_inputs_mask |= (UINT64_C(1) << loc);
               }
            }
         }
      }

      const uint64_t fs_reads = fs_nir->info.inputs_read;
      out_link->fs_uses_point_coord = (fs_reads & VARYING_BIT_PNTC) != 0;
      out_link->fs_uses_front_face = BITSET_TEST(fs_nir->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      out_link->fs_uses_sample_id = BITSET_TEST(fs_nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID);
      out_link->fs_uses_sample_mask_in =
          BITSET_TEST(fs_nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);
      out_link->fs_uses_discard = fs_nir->info.fs.uses_discard;
      out_link->fs_writes_depth = (fs_nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)) != 0;
      out_link->fs_writes_stencil = (fs_nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_STENCIL)) != 0;
      out_link->fs_writes_sample_mask =
          (fs_nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)) != 0;
      out_link->fs_early_z = fs_nir->info.fs.early_fragment_tests;
      out_link->fs_writes_memory = fs_nir->info.writes_memory;
      out_link->fs_ordered = fs_nir->info.fs.pixel_interlock_ordered;
      out_link->fs_ordered_per_sample = out_link->fs_ordered && opts.sample_shading;
      out_link->fs_dual_src_blend =
          opts.dual_src_blend ||
          ((fs_nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DUAL_SRC_BLEND)) != 0);
      out_link->fs_alpha_to_coverage = opts.alpha_to_coverage;

      for (unsigned slot = 0; slot < 64u; ++slot) {
         if ((fs_reads & (UINT64_C(1) << slot)) == 0)
            continue;
         if (slot == VARYING_SLOT_LAYER)
            continue;
         const unsigned ps_idx = ac_nir_get_io_driver_location(fs_nir, slot, true);
         if (ps_idx >= kGmGfx12MaxPsInputs) {
            if (out_err)
               *out_err = "FS input driver location exceeds 32 slots";
            return false;
         }
         num_ps_inputs = std::max<uint32_t>(num_ps_inputs, ps_idx + 1u);

         uint32_t cntl = 0;
         if (slot == VARYING_SLOT_PNTC) {
            cntl = S_028664_OFFSET(AC_EXP_PARAM_DEFAULT_VAL_0000 & 0x3Fu) |
                   S_028664_PT_SPRITE_TEX(1u) |
                   S_028664_DEFAULT_VAL(0u);
         } else if (out_link->vs_output_param_offset[slot] != AC_EXP_PARAM_UNDEFINED) {
            const uint32_t vs_off = out_link->vs_output_param_offset[slot];
            const uint64_t slot_bit = UINT64_C(1) << slot;
            const bool is_per_prim = (per_prim & slot_bit) != 0;
            const bool is_flat =
                (((flat_inputs_mask & slot_bit) != 0) && ((interp_inputs_mask & slot_bit) == 0)) ||
                slot == VARYING_SLOT_PRIMITIVE_ID ||
                slot == VARYING_SLOT_VIEWPORT;
            cntl = S_028664_OFFSET(vs_off) | S_028664_FLAT_SHADE(is_flat && !is_per_prim ? 1u : 0u) |
                   S_028664_PRIM_ATTR(is_per_prim ? 1u : 0u);
         } else {
            /* Unwritten varying defaults to (0, 0, 0, 1). */
            cntl = S_028664_OFFSET(32u) | S_028664_DEFAULT_VAL(1u);
         }
         out_link->ps_input_map[ps_idx] = cntl;
      }

      if (out_link->fs_uses_point_coord) {
         out_link->spi_interp_control_0 = S_028644_PNT_SPRITE_ENA(1u) |
                                          S_028644_PNT_SPRITE_OVRD_X(V_028644_SPI_PNT_SPRITE_SEL_S) |
                                          S_028644_PNT_SPRITE_OVRD_Y(V_028644_SPI_PNT_SPRITE_SEL_T) |
                                          S_028644_PNT_SPRITE_OVRD_Z(V_028644_SPI_PNT_SPRITE_SEL_0) |
                                          S_028644_PNT_SPRITE_OVRD_W(V_028644_SPI_PNT_SPRITE_SEL_1) |
                                          S_028644_PNT_SPRITE_TOP_1(0u);
      }

      uint8_t int8_mask = 0, int10_mask = 0;
      refresh_fs_outputs_after_ps_early(fs_nir, opts, *out_link, int8_mask, int10_mask);
   }

   out_link->num_ps_inputs = num_ps_inputs;

   /* GFX12 SPI_SHADER_GS_OUT_CONFIG_PS / _PS_GS (R_00B0C4 / R_00B2C4) */
   const uint32_t vs_exp_cnt = (vertex_params > 0) ? (vertex_params - 1u) : 0u;
   out_link->spi_vs_out_config = S_00B0C4_VS_EXPORT_COUNT(vs_exp_cnt) |
                                 S_00B0C4_PRIM_EXPORT_COUNT(prim_params) |
                                 S_00B0C4_NO_PC_EXPORT(param_count == 0 ? 1u : 0u) |
                                 S_00B0C4_NUM_INTERP(num_ps_inputs) |
                                 S_00B0C4_NUM_PRIM_INTERP(0u);
   return true;
}
