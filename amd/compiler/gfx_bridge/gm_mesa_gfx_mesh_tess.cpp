// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// GFX12 (Navi 44 / Navi 48) Task (Metal Object), NGG Mesh, and Post-Tessellation
// Vertex (NGG TES) lowering & ACO compilation bridge.
#include "gm_mesa_gfx_internal.h"
#include "../gm_vertex_fetch.h"

#include "amd/common/ac_shader_util.h"
#include "compiler/nir/nir_tcs_info.h"

using namespace gm::gfx_detail;

namespace {

uint32_t
align_up_u32(uint32_t v, uint32_t a)
{
   return (v + a - 1u) & ~(a - 1u);
}

unsigned
map_tes_io_driver_location(unsigned semantic)
{
   if (semantic >= VARYING_SLOT_PATCH0)
      return semantic - VARYING_SLOT_PATCH0;
   if (semantic >= VARYING_SLOT_VAR0)
      return semantic - VARYING_SLOT_VAR0;
   return 0u;
}

nir_def *
load_ring_desc_smem(nir_builder &b, const struct ac_shader_args *ac, struct ac_arg ring_base_arg,
                    uint32_t byte_offset)
{
   const auto smem_acc = static_cast<enum gl_access_qualifier>(
       ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
   nir_def *base = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, ac, ring_base_arg));
   nir_def *addr = byte_offset ? nir_iadd_imm(&b, base, byte_offset) : base;
   return nir_load_global(&b, 4, 32, addr, .access = smem_acc, .align_mul = 16);
}

bool
compile_paired_fs_gfx12(nir_shader *fs_nir,
                        const struct radeon_info *rad_info,
                        const GmGfxCompileOptions &gfx_opts,
                        GmGfxIoLinkInfo &io_link,
                        gm_aco_compiled_shader &out_fs,
                        std::string &out_err)
{
   const unsigned fs_wave_size = (gfx_opts.fs_wave32 || gfx_opts.fs_requires_simdgroup_32) ? 32u : 64u;
   uint32_t color_mask_32 = 0;
   for (uint32_t i = 0; i < kGmGfx12MaxColorTargets; ++i) {
      color_mask_32 |= (static_cast<uint32_t>(gfx_opts.color_write_masks[i] & 0xFu) << (i * 4u));
   }
   if (gfx_opts.dual_src_blend) {
      const uint32_t m0 = static_cast<uint32_t>(gfx_opts.color_write_masks[0] & 0xFu);
      color_mask_32 = (color_mask_32 & ~0xF0u) | (m0 << 4u);
   }

   if (!lower_msaa_arbitrary_sample_interp(fs_nir, gfx_opts, out_err)) {
      return false;
   }

   insert_raster_order_section(fs_nir, gfx_opts.sample_shading);

   ac_nir_lower_ps_early_options early_opts = {};
   early_opts.msaa_disabled = (gfx_opts.raster_sample_count <= 1u);
   early_opts.vrs_disabled = true;
   early_opts.custom_sample_locations_disabled = true;
   early_opts.sample_shading = gfx_opts.sample_shading;
   early_opts.alpha_to_one = gfx_opts.alpha_to_one;
   early_opts.keep_alpha_for_mrtz = gfx_opts.alpha_to_coverage;
   early_opts.alpha_func = COMPARE_FUNC_ALWAYS;
   early_opts.color_mask = color_mask_32;
   NIR_PASS(_, fs_nir, ac_nir_lower_ps_early, &early_opts);

   NIR_PASS(_, fs_nir, nir_opt_dce);
   nir_shader_gather_info(fs_nir, nir_shader_get_entrypoint(fs_nir));
   NIR_PASS(_, fs_nir, ac_nir_assign_fs_input_locations);

   bool uses_provoking_vtx = false;
   const uint32_t spi_ps_ena = compute_fs_spi_ps_input_ena(fs_nir, uses_provoking_vtx);
   io_link.spi_ps_input_ena = spi_ps_ena;
   io_link.spi_ps_input_addr = spi_ps_ena;
   io_link.fs_uses_load_provoking_vtx = uses_provoking_vtx;
   io_link.spi_ps_in_control = S_028640_PS_W32_EN(fs_wave_size == 32u ? 1u : 0u);

   gm_gfx12_fs_args fs_args;
   build_gfx12_fs_args(fs_nir, gfx_opts, spi_ps_ena, uses_provoking_vtx, fs_args);

   lower_gfx_stage_table_descriptors(fs_nir, &fs_args.ac, fs_args.stage_table_va,
                                     fs_args.tier2_heap_va, fs_args.inline_buffer_mask,
                                     fs_args.inline_buffer_slots, fs_args.inline_buffer_vas,
                                     fs_args.num_inline_buffers, gfx_opts.tier2_desc_heap_count);
   lower_fs_provoking_vtx_arg(fs_nir, fs_args);

   uint8_t color_is_int8 = 0, color_is_int10 = 0;
   refresh_fs_outputs_after_ps_early(fs_nir, gfx_opts, io_link, color_is_int8, color_is_int10);
   const uint32_t spi_col_fmt = io_link.spi_shader_col_format;

   ac_nir_lower_ps_late_options late_opts = {};
   late_opts.gfx_level = rad_info->gfx_level;
   late_opts.use_aco = true;
   late_opts.bc_optimize_for_persp =
       (spi_ps_ena & S_02865C_PERSP_CENTER_ENA(1)) && (spi_ps_ena & S_02865C_PERSP_CENTROID_ENA(1));
   late_opts.bc_optimize_for_linear =
       (spi_ps_ena & S_02865C_LINEAR_CENTER_ENA(1)) && (spi_ps_ena & S_02865C_LINEAR_CENTROID_ENA(1));
   late_opts.uses_discard = io_link.fs_uses_discard;
   late_opts.alpha_to_coverage_via_mrtz =
       io_link.fs_alpha_to_coverage &&
       (io_link.fs_writes_depth || io_link.fs_writes_stencil || io_link.fs_writes_sample_mask);
   late_opts.dual_src_blend = io_link.fs_dual_src_blend;
   late_opts.alpha_to_one = gfx_opts.alpha_to_one;
   late_opts.spi_shader_col_format = spi_col_fmt;
   late_opts.color_is_int8 = color_is_int8;
   late_opts.color_is_int10 = color_is_int10;

   NIR_PASS(_, fs_nir, ac_nir_lower_ps_late, &late_opts);
   NIR_PASS(_, fs_nir, ac_nir_lower_fs_input_loads, &fs_args.ac);

   run_gfx12_common_nir_backend_passes(fs_nir, rad_info, &fs_args.ac,
                                       AC_HW_PIXEL_SHADER, fs_wave_size, fs_wave_size);
   nir_validate_shader(fs_nir, "gm_mesa_gfx_mesh_tess: paired fs pre-aco");

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = gfx_opts.record_asm;
   aco_opts.record_ir = gfx_opts.record_ir;
   aco_opts.wgp_mode = false;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_PIXEL_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(fs_wave_size);
   aco_info.workgroup_size = fs_wave_size;
   aco_info.ps.num_inputs = io_link.num_ps_inputs;
   aco_info.ps.spi_ps_input_ena = io_link.spi_ps_input_ena;
   aco_info.ps.spi_ps_input_addr = io_link.spi_ps_input_addr;

   void *raw_fs = nullptr;
   nir_shader *fs_arr[1] = {fs_nir};
   aco_compile_shader(&aco_opts, &aco_info, 1, fs_arr, &fs_args.ac,
                      &gm_gfx_aco_build_binary_cb, &raw_fs);
   out_fs = extract_aco_result(raw_fs, "GFX12 PS");
   if (!out_fs.ok) {
      out_err = out_fs.error;
      return false;
   }
   out_fs.num_user_sgprs = fs_args.num_user_sgprs;
   out_fs.uses_stage_table = fs_args.uses_stage_table;
   out_fs.uses_tier2_heap = fs_args.uses_tier2_heap;
   out_fs.inline_buffer_mask = fs_args.inline_buffer_mask;
   /* Buffers passed directly in user SGPRs: the encoder must know their slots. */
   for (uint8_t i = 0; i < fs_args.num_inline_buffers; ++i)
      out_fs.inline_buffer_slots[i] = fs_args.inline_buffer_slots[i];
   out_fs.num_inline_buffers = fs_args.num_inline_buffers;
   return true;
}

} // namespace

gm_aco_compiled_shader
gm_mesa_compile_task_gfx12(nir_shader *task_nir,
                           const struct radeon_info *rad_info,
                           const GmTaskCompileOptions &opts)
{
   gm_aco_compiled_shader res;
   if (!task_nir || !rad_info) {
      res.error = "null task_nir or radeon_info";
      return res;
   }
   if (task_nir->info.stage != MESA_SHADER_TASK) {
      res.error = "expected MESA_SHADER_TASK shader";
      return res;
   }
   if (rad_info->family != CHIP_GFX1200 && rad_info->family != CHIP_GFX1201) {
      res.error = "unsupported GFX12 family";
      return res;
   }

   gm_mesa_cleanup_air_nir(task_nir);
   nir_validate_shader(task_nir, "gm_mesa_compile_task_gfx12: entry");

   gm_gfx12_rt_lower_result task_rt;
   if (!lower_gfx_stage_ray_queries(task_nir, rad_info, opts.enable_rt_lowering, opts.rt_opts,
                                    task_rt, "gm_mesa_compile_task_gfx12: post-rq-lower",
                                    res.error)) {
      return res;
   }

   if (task_nir->info.workgroup_size[0] == 0) {
      task_nir->info.workgroup_size[0] = 32;
      task_nir->info.workgroup_size[1] = 1;
      task_nir->info.workgroup_size[2] = 1;
      task_nir->info.workgroup_size_variable = false;
   }
   const unsigned wg_size = task_nir->info.workgroup_size[0] *
                            task_nir->info.workgroup_size[1] *
                            task_nir->info.workgroup_size[2];
   const unsigned wave_size = opts.requires_simdgroup_32 ? 32u : 64u;

   struct ac_shader_args ac = {};
   struct ac_arg stage_table_va = {};
   struct ac_arg tier2_heap_va = {};
   struct ac_arg task_ring_offsets = {};

   /* User SGPRs: s[0:1] stage_table, s[2:3] tier2_heap, s[4:5] task_ring_offsets,
    * s[6:7] num_work_groups ptr, s[8] task_ring_entry, s[9] draw_id. */
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &stage_table_va);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &tier2_heap_va);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &task_ring_offsets);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &ac.num_work_groups);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.task_ring_entry);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.draw_id);

   /* GFX12 ACE hardware workgroup IDs (TTMP) + packed local invocation IDs (v0). */
   ac.workgroup_ids[0].used = true;
   ac.workgroup_ids[1].used = true;
   ac.workgroup_ids[2].used = true;
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.local_invocation_ids_packed);

   lower_gfx_stage_table_descriptors(task_nir, &ac, stage_table_va, tier2_heap_va,
                                     0u, nullptr, nullptr, 0u, opts.tier2_desc_heap_count);

   NIR_PASS(_, task_nir, ac_nir_lower_task_outputs_to_mem, false, rad_info->gfx_level);

   /* Lower task draw ring (+0) and task payload ring (+16) V# descriptors from task_ring_offsets. */
   nir_foreach_function_impl (impl, task_nir) {
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_ring_task_draw_amd ||
                intr->intrinsic == nir_intrinsic_load_ring_task_payload_amd) {
               b.cursor = nir_before_instr(instr);
               const uint32_t off =
                   (intr->intrinsic == nir_intrinsic_load_ring_task_draw_amd) ? 0u : 16u;
               nir_def *rsrc = load_ring_desc_smem(b, &ac, task_ring_offsets, off);
               nir_def_rewrite_uses(&intr->def, rsrc);
               nir_instr_remove(instr);
               changed = true;
            }
         }
      }
      if (changed)
         nir_progress(true, impl, nir_metadata_none);
   }

   nir_lower_compute_system_values_options csv_opts = {};
   NIR_PASS(_, task_nir, nir_lower_compute_system_values, &csv_opts);

   run_gfx12_common_nir_backend_passes(task_nir, rad_info, &ac,
                                       AC_HW_COMPUTE_SHADER, wave_size, wg_size);
   nir_validate_shader(task_nir, "gm_mesa_compile_task_gfx12: pre-aco");

   static constexpr uint32_t kGfx12MaxTaskLdsBytes = 65536u;
   if (task_nir->info.shared_size > kGfx12MaxTaskLdsBytes) {
      res.error = "task shader LDS size (" + std::to_string(task_nir->info.shared_size) +
                  " B) exceeds GFX12 65536 B per-workgroup hardware limit";
      return res;
   }

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   const bool cu_mode_lds =
       gm_mesa_opt_env_enabled("GARNET_COMPUTE_CU_MODE_LDS", "GARNET_NO_COMPUTE_CU_MODE_LDS");
   aco_opts.wgp_mode = !(cu_mode_lds && task_nir->info.shared_size > 0u);
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_COMPUTE_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(wave_size);
   aco_info.lds_size = task_nir->info.shared_size;
   aco_info.workgroup_size = wg_size;
   aco_info.cs.uses_full_subgroups =
       !task_nir->info.internal && !task_nir->info.workgroup_size_variable &&
       (wg_size > 0 && (wg_size % wave_size) == 0);

   void *raw_out = nullptr;
   nir_shader *arr[1] = {task_nir};
   aco_compile_shader(&aco_opts, &aco_info, 1, arr, &ac, &gm_gfx_aco_build_binary_cb, &raw_out);
   res = extract_aco_result(raw_out, "GFX12 Task");
   if (res.ok && res.config.lds_size > kGfx12MaxTaskLdsBytes) {
      res.ok = false;
      res.code.clear();
      res.exec_size = 0u;
      res.error = "task shader final LDS size exceeds GFX12 65536 B hardware limit";
      return res;
   }
   res.num_user_sgprs = 10u;
   res.uses_stage_table = true;
   res.rt = std::move(task_rt);
   return res;
}

/* The fragment frontend cannot know which inputs a mesh shader writes per primitive. */
static void
mark_per_primitive_fs_inputs(nir_shader *fs_nir, uint64_t per_prim_outputs)
{
   nir_foreach_function_impl (impl, fs_nir) {
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_input &&
                intr->intrinsic != nir_intrinsic_load_interpolated_input)
               continue;
            const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (sem.location >= 64u || !(per_prim_outputs & BITFIELD64_BIT(sem.location)))
               continue;
            b.cursor = nir_before_instr(instr);
            struct _nir_load_per_primitive_input_indices idx = {};
            idx.base = nir_intrinsic_base(intr);
            idx.component = nir_intrinsic_component(intr);
            idx.dest_type = nir_intrinsic_dest_type(intr);
            idx.io_semantics = sem;
            nir_def *v = _nir_build_load_per_primitive_input(
                &b, intr->def.num_components, intr->def.bit_size, nir_get_io_offset_src(intr)->ssa, idx);
            nir_def_replace(&intr->def, v);
            changed = true;
         }
      }
      nir_progress(changed, impl, nir_metadata_control_flow);
   }
}

GmMeshCompiledPipeline
gm_mesa_compile_mesh_gfx12(nir_shader *mesh_nir,
                           nir_shader *fs_nir,
                           const struct radeon_info *rad_info,
                           const GmMeshCompileOptions &opts)
{
   GmMeshCompiledPipeline pipe;
   if (!mesh_nir || !rad_info) {
      pipe.error = "null mesh_nir or radeon_info";
      return pipe;
   }
   if (mesh_nir->info.stage != MESA_SHADER_MESH) {
      pipe.error = "expected MESA_SHADER_MESH shader";
      return pipe;
   }
   if (rad_info->family != CHIP_GFX1200 && rad_info->family != CHIP_GFX1201) {
      pipe.error = "unsupported GFX12 family";
      return pipe;
   }
   if (mesh_nir->info.mesh.max_vertices_out == 0 ||
       mesh_nir->info.mesh.max_vertices_out > kGmGfx12HardwareMaxMeshVertices ||
       mesh_nir->info.mesh.max_primitives_out == 0 ||
       mesh_nir->info.mesh.max_primitives_out > kGmGfx12HardwareMaxMeshPrimitives) {
      pipe.error = "GFX12 NGG mesh limits violated (must satisfy 1..256 vertices and 1..256 primitives)";
      return pipe;
   }

   gm_mesa_cleanup_air_nir(mesh_nir);
   nir_validate_shader(mesh_nir, "gm_mesa_compile_mesh_gfx12: entry");

   gm_gfx12_rt_lower_result mesh_rt;
   if (!lower_gfx_stage_ray_queries(mesh_nir, rad_info, opts.enable_rt_lowering, opts.rt_opts,
                                    mesh_rt, "gm_mesa_compile_mesh_gfx12: mesh post-rq-lower",
                                    pipe.error)) {
      return pipe;
   }

   GmGfxCompileOptions gfx_opts;
   gfx_opts.family = opts.family;
   gfx_opts.color_formats = opts.color_formats;
   std::memcpy(gfx_opts.color_write_masks, opts.color_write_masks, sizeof(opts.color_write_masks));
   gfx_opts.raster_sample_count = opts.raster_sample_count;
   gfx_opts.sample_shading = opts.sample_shading;
   gfx_opts.alpha_to_coverage = opts.alpha_to_coverage;
   gfx_opts.alpha_to_one = opts.alpha_to_one;
   gfx_opts.enable_inline_buffer_sgprs = opts.enable_inline_buffer_sgprs;
   gfx_opts.enable_rt_lowering = opts.enable_rt_lowering;
   gfx_opts.rt_opts = opts.rt_opts;
   gfx_opts.fs_wave32 = opts.fs_wave32;
   gfx_opts.fs_requires_simdgroup_32 = opts.fs_requires_simdgroup_32;
   gfx_opts.tier2_desc_heap_count = opts.tier2_desc_heap_count;
   gfx_opts.record_asm = opts.record_asm;
   gfx_opts.record_ir = opts.record_ir;

   bool fs_uses_barycentric = false;
   gm_gfx12_rt_lower_result fs_rt;
   if (fs_nir) {
      gm_mesa_cleanup_air_nir(fs_nir);
      nir_validate_shader(fs_nir, "gm_mesa_compile_mesh_gfx12: fs entry");
      lower_fs_metal_pre_link_intrinsics(fs_nir, fs_uses_barycentric);
      if (!lower_gfx_stage_ray_queries(fs_nir, rad_info, opts.enable_rt_lowering, opts.rt_opts,
                                       fs_rt, "gm_mesa_compile_mesh_gfx12: fs post-rq-lower",
                                       pipe.error)) {
         return pipe;
      }
      nir_shader_gather_info(mesh_nir, nir_shader_get_entrypoint(mesh_nir));
      mark_per_primitive_fs_inputs(fs_nir, mesh_nir->info.per_primitive_outputs);
      NIR_PASS(_, fs_nir, nir_lower_io_to_scalar,
               static_cast<nir_variable_mode>(nir_var_shader_in | nir_var_shader_out),
               nullptr, nullptr);
      NIR_PASS(_, fs_nir, nir_opt_dce);
   }

   uint32_t pre_link_stores = 0;
   uint32_t post_link_stores = 0;
   bool link_opt_applied = false;
   if (fs_nir) {
      link_opt_applied = gm_mesa_opt_link_varyings_gfx12(
          mesh_nir, fs_nir, opts.enable_link_opt_varyings, &pre_link_stores, &post_link_stores);
   }

   if (!gm_mesa_link_graphics_io_gfx12(mesh_nir, fs_nir, gfx_opts, &pipe.io_link, &pipe.error))
      return pipe;
   pipe.io_link.fs_uses_barycentric_coord = fs_uses_barycentric;
   pipe.io_link.link_opt_varyings_applied = link_opt_applied;
   pipe.io_link.pre_link_vs_output_stores = pre_link_stores;
   pipe.io_link.post_link_vs_output_stores = post_link_stores;

   if (mesh_nir->info.workgroup_size[0] == 0) {
      mesh_nir->info.workgroup_size[0] = 32;
      mesh_nir->info.workgroup_size[1] = 1;
      mesh_nir->info.workgroup_size[2] = 1;
      mesh_nir->info.workgroup_size_variable = false;
   }
   const unsigned ms_wave_size = (opts.ms_wave32 || opts.ms_requires_simdgroup_32) ? 32u : 64u;
   const unsigned api_wg_size = mesh_nir->info.workgroup_size[0] *
                                mesh_nir->info.workgroup_size[1] *
                                mesh_nir->info.workgroup_size[2];
   const unsigned hw_wg_size = align_up_u32(std::max(api_wg_size, ms_wave_size), ms_wave_size);
   pipe.hw_workgroup_size = hw_wg_size;
   pipe.io_link.ngg_max_workgroup_size = hw_wg_size;

   struct ac_shader_args ac = {};
   struct ac_arg stage_table_va = {};
   struct ac_arg tier2_heap_va = {};
   struct ac_arg ngg_state = {};

   /* Merged GFX12 NGG system SGPRs s[0..7] */
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &ac.ring_offsets);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.gs_tg_info);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.merged_wave_info);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.tess_offchip_offset);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.gs_attr_offset);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);

   /* User-Data SGPRs starting at SPI_SHADER_USER_DATA_GS_0 */
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &stage_table_va);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &tier2_heap_va);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &ac.num_work_groups);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.draw_id);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.task_ring_entry);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ngg_state);

   /* GFX12 NGG MS VGPR: packed local invocation IDs (v0). */
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.local_invocation_ids_packed);

   lower_gfx_stage_table_descriptors(mesh_nir, &ac, stage_table_va, tier2_heap_va,
                                     0u, nullptr, nullptr, 0u, opts.tier2_desc_heap_count);

   NIR_PASS(_, mesh_nir, ac_nir_lower_mesh_inputs_to_mem, opts.has_task_shader, rad_info->gfx_level);
   NIR_PASS(_, mesh_nir, nir_lower_io_to_scalar, nir_var_shader_out, nullptr, nullptr);
   nir_shader_gather_info(mesh_nir, nir_shader_get_entrypoint(mesh_nir));

   ac_nir_lower_ngg_options ngg_opts = {};
   ngg_opts.compiler_info = &rad_info->compiler_info;
   ngg_opts.max_workgroup_size = hw_wg_size;
   ngg_opts.wave_size = ms_wave_size;
   ngg_opts.export_clipdist_mask = pipe.io_link.clip_dist_mask;
   ngg_opts.vs_output_param_offset = pipe.io_link.vs_output_param_offset;
   ngg_opts.has_param_exports = (pipe.io_link.vs_out_count > 0);
   ngg_opts.disable_streamout = true;

   NIR_PASS(_, mesh_nir, ac_nir_lower_ngg_mesh, &ngg_opts, &pipe.needs_scratch_ring);

   /* Lower NGG attribute ring (+0), task draw (+16), task payload (+32), mesh scratch (+48). */
   const uint32_t total_params = std::max(1u, pipe.io_link.vs_out_count);
   nir_foreach_function_impl (impl, mesh_nir) {
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_ring_attr_amd) {
               b.cursor = nir_before_instr(instr);
               nir_def *rsrc = load_ring_desc_smem(b, &ac, ac.ring_offsets, 0u);
               nir_def *dw1 = nir_ior_imm(&b, nir_channel(&b, rsrc, 1),
                                          S_008F04_STRIDE(16u * total_params));
               rsrc = nir_vector_insert_imm(&b, rsrc, dw1, 1);
               nir_def_rewrite_uses(&intr->def, rsrc);
               nir_instr_remove(instr);
               changed = true;
            } else if (intr->intrinsic == nir_intrinsic_load_ring_task_draw_amd ||
                       intr->intrinsic == nir_intrinsic_load_ring_task_payload_amd ||
                       intr->intrinsic == nir_intrinsic_load_ring_mesh_scratch_amd) {
               b.cursor = nir_before_instr(instr);
               const uint32_t off =
                   (intr->intrinsic == nir_intrinsic_load_ring_task_draw_amd)    ? 16u
                   : (intr->intrinsic == nir_intrinsic_load_ring_task_payload_amd) ? 32u
                                                                                   : 48u;
               nir_def *rsrc = load_ring_desc_smem(b, &ac, ac.ring_offsets, off);
               nir_def_rewrite_uses(&intr->def, rsrc);
               nir_instr_remove(instr);
               changed = true;
            } else if (intr->intrinsic == nir_intrinsic_load_provoking_vtx_in_prim_amd ||
                       intr->intrinsic == nir_intrinsic_load_initial_edgeflags_amd) {
               b.cursor = nir_before_instr(instr);
               nir_def_rewrite_uses(&intr->def, nir_imm_int(&b, 0));
               nir_instr_remove(instr);
               changed = true;
            }
         }
      }
      if (changed)
         nir_progress(true, impl, nir_metadata_none);
   }

   nir_lower_compute_system_values_options csv_opts = {};
   NIR_PASS(_, mesh_nir, nir_lower_compute_system_values, &csv_opts);

   run_gfx12_common_nir_backend_passes(mesh_nir, rad_info, &ac,
                                       AC_HW_NEXT_GEN_GEOMETRY_SHADER, ms_wave_size, hw_wg_size);
   nir_validate_shader(mesh_nir, "gm_mesa_compile_mesh_gfx12: pre-aco");

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = false;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_NEXT_GEN_GEOMETRY_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(ms_wave_size);
   aco_info.workgroup_size = hw_wg_size;
   aco_info.lds_size = mesh_nir->info.shared_size;
   aco_info.schedule_ngg_pos_exports = (rad_info->gfx_level < GFX11);

   void *raw_ms = nullptr;
   nir_shader *ms_arr[1] = {mesh_nir};
   aco_compile_shader(&aco_opts, &aco_info, 1, ms_arr, &ac,
                      &gm_gfx_aco_build_binary_cb, &raw_ms);
   pipe.mesh = extract_aco_result(raw_ms, "GFX12 NGG Mesh");
   if (!pipe.mesh.ok) {
      pipe.error = pipe.mesh.error;
      return pipe;
   }
   pipe.mesh.num_user_sgprs = 9u;
   pipe.mesh.uses_stage_table = true;
   pipe.mesh.rt = std::move(mesh_rt);

   if (fs_nir) {
      if (!compile_paired_fs_gfx12(fs_nir, rad_info, gfx_opts, pipe.io_link, pipe.fs, pipe.error))
         return pipe;
      pipe.fs.rt = std::move(fs_rt);
   }

   pipe.ok = true;
   return pipe;
}

int
gm_mesa_lower_tes_instance_id(nir_shader *tes_nir)
{
   std::vector<nir_intrinsic_instr *> loads;
   nir_shader_gather_info(tes_nir, nir_shader_get_entrypoint(tes_nir));
   nir_foreach_function_impl (impl, tes_nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_instance_id ||
                intr->intrinsic == nir_intrinsic_load_base_instance)
               loads.push_back(intr);
         }
      }
   }
   if (loads.empty())
      return -1;
   const unsigned slot = util_last_bit(tes_nir->info.patch_inputs_read);
   if (slot >= 32u)
      return -2;

   nir_function_impl *impl = nir_shader_get_entrypoint(tes_nir);
   nir_builder b = nir_builder_create(impl);
   for (nir_intrinsic_instr *intr : loads) {
      b.cursor = nir_before_instr(&intr->instr);
      struct _nir_load_input_indices in = {};
      in.base = static_cast<int>(slot);
      in.range = 1;
      in.dest_type = nir_type_uint32;
      in.io_semantics.location = VARYING_SLOT_PATCH0 + slot;
      in.io_semantics.num_slots = 1;
      nir_def *ids = _nir_build_load_input(&b, 2, 32, nir_imm_int(&b, 0), in);
      /* Metal's [[instance_id]] includes base_instance. */
      nir_def *value = intr->intrinsic == nir_intrinsic_load_instance_id
                          ? nir_iadd(&b, nir_channel(&b, ids, 0), nir_channel(&b, ids, 1))
                          : nir_channel(&b, ids, 1);
      nir_def_rewrite_uses(&intr->def, value);
      nir_instr_remove(&intr->instr);
   }
   nir_progress(true, impl, nir_metadata_none);
   tes_nir->info.patch_inputs_read |= 1u << slot;
   return static_cast<int>(slot);
}

GmGfxCompiledPipeline
gm_mesa_compile_tess_eval_gfx12(nir_shader *tes_nir,
                                nir_shader *fs_nir,
                                const struct radeon_info *rad_info,
                                const GmTessCompileOptions &opts)
{
   GmGfxCompiledPipeline pipe;
   if (!tes_nir || !rad_info) {
      pipe.error = "null tes_nir or radeon_info";
      return pipe;
   }
   if (tes_nir->info.stage != MESA_SHADER_TESS_EVAL) {
      pipe.error = "expected MESA_SHADER_TESS_EVAL shader";
      return pipe;
   }
   if (rad_info->family != CHIP_GFX1200 && rad_info->family != CHIP_GFX1201) {
      pipe.error = "unsupported GFX12 family";
      return pipe;
   }
   if (opts.patch_control_points == 0 || opts.patch_control_points > 32u ||
       opts.num_tess_patches == 0) {
      pipe.error = "invalid tessellation patch parameters";
      return pipe;
   }

   gm_mesa_cleanup_air_nir(tes_nir);
   nir_validate_shader(tes_nir, "gm_mesa_compile_tess_eval_gfx12: entry");

   gm_gfx12_rt_lower_result tes_rt;
   if (!lower_gfx_stage_ray_queries(tes_nir, rad_info, opts.enable_rt_lowering, opts.rt_opts,
                                    tes_rt, "gm_mesa_compile_tess_eval_gfx12: tes post-rq-lower",
                                    pipe.error)) {
      return pipe;
   }

   /* No SGPR or VGPR carries these here: compiled as they are they would read
    * whatever the first argument holds. */
   nir_foreach_function_impl (impl, tes_nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_load_instance_id || op == nir_intrinsic_load_base_instance ||
                op == nir_intrinsic_load_vertex_id || op == nir_intrinsic_load_base_vertex) {
               pipe.error = std::string("post-tessellation vertex shader reads an unavailable input: ") +
                            nir_intrinsic_infos[op].name;
               return pipe;
            }
         }
      }
   }

   GmGfxCompileOptions gfx_opts;
   gfx_opts.family = opts.family;
   gfx_opts.num_vertices_per_primitive = opts.num_vertices_per_primitive;
   gfx_opts.color_formats = opts.color_formats;
   std::memcpy(gfx_opts.color_write_masks, opts.color_write_masks, sizeof(opts.color_write_masks));
   gfx_opts.raster_sample_count = opts.raster_sample_count;
   gfx_opts.sample_shading = opts.sample_shading;
   gfx_opts.alpha_to_coverage = opts.alpha_to_coverage;
   gfx_opts.alpha_to_one = opts.alpha_to_one;
   gfx_opts.enable_inline_buffer_sgprs = opts.enable_inline_buffer_sgprs;
   gfx_opts.enable_rt_lowering = opts.enable_rt_lowering;
   gfx_opts.rt_opts = opts.rt_opts;
   gfx_opts.fs_wave32 = opts.fs_wave32;
   gfx_opts.fs_requires_simdgroup_32 = opts.fs_requires_simdgroup_32;
   gfx_opts.tier2_desc_heap_count = opts.tier2_desc_heap_count;
   gfx_opts.record_asm = opts.record_asm;
   gfx_opts.record_ir = opts.record_ir;

   bool fs_uses_barycentric = false;
   gm_gfx12_rt_lower_result fs_rt;
   if (fs_nir) {
      gm_mesa_cleanup_air_nir(fs_nir);
      nir_validate_shader(fs_nir, "gm_mesa_compile_tess_eval_gfx12: fs entry");
      lower_fs_metal_pre_link_intrinsics(fs_nir, fs_uses_barycentric);
      if (!lower_gfx_stage_ray_queries(fs_nir, rad_info, opts.enable_rt_lowering, opts.rt_opts,
                                       fs_rt, "gm_mesa_compile_tess_eval_gfx12: fs post-rq-lower",
                                       pipe.error)) {
         return pipe;
      }
      NIR_PASS(_, fs_nir, nir_lower_io_to_scalar,
               static_cast<nir_variable_mode>(nir_var_shader_in | nir_var_shader_out),
               nullptr, nullptr);
      NIR_PASS(_, fs_nir, nir_opt_dce);
   }

   uint32_t pre_link_stores = 0;
   uint32_t post_link_stores = 0;
   bool link_opt_applied = false;
   if (fs_nir) {
      link_opt_applied = gm_mesa_opt_link_varyings_gfx12(
          tes_nir, fs_nir, opts.enable_link_opt_varyings, &pre_link_stores, &post_link_stores);
   }

   if (!gm_mesa_link_graphics_io_gfx12(tes_nir, fs_nir, gfx_opts, &pipe.io_link, &pipe.error))
      return pipe;
   pipe.io_link.fs_uses_barycentric_coord = fs_uses_barycentric;
   pipe.io_link.link_opt_varyings_applied = link_opt_applied;
   pipe.io_link.pre_link_vs_output_stores = pre_link_stores;
   pipe.io_link.post_link_vs_output_stores = post_link_stores;

   const unsigned tes_wave_size = (opts.tes_wave32 || opts.tes_requires_simdgroup_32) ? 32u : 64u;
   const unsigned ngg_wg_size = 128u;
   pipe.io_link.ngg_max_workgroup_size = ngg_wg_size;

   struct ac_shader_args ac = {};
   struct ac_arg stage_table_va = {};
   struct ac_arg tier2_heap_va = {};
   struct ac_arg ngg_state = {};

   /* Merged GFX12 NGG TES system SGPRs s[0..7] */
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &ac.ring_offsets);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.gs_tg_info);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.merged_wave_info);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.tess_offchip_offset);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.gs_attr_offset);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);

   /* User-Data SGPRs starting at SPI_SHADER_USER_DATA_GS_0 */
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &stage_table_va);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &tier2_heap_va);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.tcs_offchip_layout);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ngg_state);

   /* GFX12 NGG TES hardware VGPRs */
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.gs_vtx_offset[0]);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.gs_prim_id);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.gs_vtx_offset[1]);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.tes_u);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.tes_v);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.tes_rel_patch_id);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.tes_patch_id);

   NIR_PASS(_, tes_nir, nir_lower_io_to_scalar,
            static_cast<nir_variable_mode>(nir_var_shader_in | nir_var_shader_out),
            nullptr, nullptr);
   nir_shader_gather_info(tes_nir, nir_shader_get_entrypoint(tes_nir));

   NIR_PASS(_, tes_nir, ac_nir_lower_tes_inputs_to_mem, map_tes_io_driver_location);

   lower_gfx_stage_table_descriptors(tes_nir, &ac, stage_table_va, tier2_heap_va,
                                     0u, nullptr, nullptr, 0u, opts.tier2_desc_heap_count);

   /* No caller sets up culling state or subgroup limits for this stage yet, so the environment
    * alone cannot turn it on. */
   const bool use_ngg_culling = opts.enable_ngg_culling && effective_ngg_culling(true) &&
                                opts.num_vertices_per_primitive == 3u;
   pipe.io_link.ngg_culling_enabled = use_ngg_culling;

   ac_nir_lower_ngg_options ngg_opts = {};
   ngg_opts.compiler_info = &rad_info->compiler_info;
   ngg_opts.max_workgroup_size = ngg_wg_size;
   ngg_opts.wave_size = tes_wave_size;
   ngg_opts.export_clipdist_mask = pipe.io_link.clip_dist_mask;
   ngg_opts.cull_clipdist_mask = use_ngg_culling ? pipe.io_link.clip_dist_mask : 0u;
   ngg_opts.vs_output_param_offset = pipe.io_link.vs_output_param_offset;
   ngg_opts.has_param_exports = (pipe.io_link.vs_out_count > 0);
   ngg_opts.can_cull = use_ngg_culling;
   ngg_opts.skip_viewport_state_culling = use_ngg_culling && pipe.io_link.vs_writes_viewport;
   ngg_opts.disable_streamout = true;
   ngg_opts.num_vertices_per_primitive = opts.num_vertices_per_primitive;
   ngg_opts.early_prim_export = !use_ngg_culling;
   ngg_opts.passthrough = !use_ngg_culling;
   ngg_opts.export_primitive_id = pipe.io_link.vs_exports_prim_id;

   NIR_PASS(_, tes_nir, ac_nir_lower_ngg_nogs, &ngg_opts,
            &pipe.io_link.ngg_lds_vertex_size, &pipe.io_link.ngg_lds_scratch_size);
   if (use_ngg_culling)
      lower_ngg_cull_abi_intrinsics(tes_nir, &ac, stage_table_va);

   const uint32_t total_params = std::max(1u, pipe.io_link.vs_out_count);
   const uint32_t attr_stride =
       align_up_u32(opts.num_tess_patches * opts.patch_control_points * 16u, 256u);
   /* Slots are addressed by [[attribute(n)]], as the hull shader writes them. */
   const uint32_t num_vtx_attrs = util_last_bit64(tes_nir->info.inputs_read >> VARYING_SLOT_VAR0);
   const uint32_t patch_data_off = num_vtx_attrs * attr_stride;

   nir_foreach_function_impl (impl, tes_nir) {
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            b.cursor = nir_before_instr(instr);
            nir_def *rep = nullptr;
            switch (intr->intrinsic) {
            case nir_intrinsic_load_ring_attr_amd: {
               nir_def *rsrc = load_ring_desc_smem(b, &ac, ac.ring_offsets, 0u);
               nir_def *dw1 = nir_ior_imm(&b, nir_channel(&b, rsrc, 1),
                                          S_008F04_STRIDE(16u * total_params));
               rep = nir_vector_insert_imm(&b, rsrc, dw1, 1);
               break;
            }
            case nir_intrinsic_load_ring_tess_offchip_amd:
               rep = load_ring_desc_smem(b, &ac, ac.ring_offsets, kGmRingOffTessOffchipDesc);
               break;
            case nir_intrinsic_load_tcs_num_patches_amd:
               rep = nir_imm_int(&b, static_cast<int>(opts.num_tess_patches));
               break;
            case nir_intrinsic_load_patch_vertices_in:
               rep = nir_imm_int(&b, static_cast<int>(opts.patch_control_points));
               break;
            case nir_intrinsic_load_tcs_mem_attrib_stride:
               rep = nir_imm_int(&b, static_cast<int>(attr_stride));
               break;
            case nir_intrinsic_load_hs_out_patch_data_offset_amd:
               rep = nir_imm_int(&b, static_cast<int>(patch_data_off));
               break;
            case nir_intrinsic_load_tcs_primitive_mode_amd:
               rep = nir_imm_int(&b, static_cast<int>(tes_nir->info.tess._primitive_mode));
               break;
            case nir_intrinsic_load_tcs_tess_levels_to_tes_amd:
               rep = nir_imm_false(&b);
               break;
            case nir_intrinsic_load_provoking_vtx_in_prim_amd:
            case nir_intrinsic_load_initial_edgeflags_amd:
               rep = nir_imm_int(&b, 0);
               break;
            default:
               break;
            }
            if (rep) {
               nir_def_rewrite_uses(&intr->def, rep);
               nir_instr_remove(instr);
               changed = true;
            }
         }
      }
      if (changed)
         nir_progress(true, impl, nir_metadata_none);
   }

   run_gfx12_common_nir_backend_passes(tes_nir, rad_info, &ac,
                                       AC_HW_NEXT_GEN_GEOMETRY_SHADER, tes_wave_size, ngg_wg_size);
   nir_validate_shader(tes_nir, "gm_mesa_compile_tess_eval_gfx12: pre-aco");

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = false;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_NEXT_GEN_GEOMETRY_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(tes_wave_size);
   aco_info.workgroup_size = ngg_wg_size;
   aco_info.lds_size = tes_nir->info.shared_size;
   aco_info.schedule_ngg_pos_exports = (rad_info->gfx_level < GFX11);

   void *raw_tes = nullptr;
   nir_shader *tes_arr[1] = {tes_nir};
   aco_compile_shader(&aco_opts, &aco_info, 1, tes_arr, &ac,
                      &gm_gfx_aco_build_binary_cb, &raw_tes);
   pipe.vs = extract_aco_result(raw_tes, "GFX12 NGG TES");
   if (!pipe.vs.ok) {
      pipe.error = pipe.vs.error;
      return pipe;
   }
   pipe.vs.num_user_sgprs = 6u;
   pipe.vs.uses_stage_table = true;
   pipe.vs.rt = std::move(tes_rt);

   if (fs_nir) {
      if (!compile_paired_fs_gfx12(fs_nir, rad_info, gfx_opts, pipe.io_link, pipe.fs, pipe.error))
         return pipe;
      pipe.fs.rt = std::move(fs_rt);
   }

   pipe.ok = true;
   return pipe;
}

gm_aco_compiled_shader
gm_mesa_compile_tess_ctrl_passthrough_gfx12(const struct radeon_info *rad_info,
                                            const GmTessCtrlPassthroughOptions &opts)
{
   gm_aco_compiled_shader res;
   if (!rad_info) {
      res.error = "null radeon_info";
      return res;
   }
   if (rad_info->family != CHIP_GFX1200 && rad_info->family != CHIP_GFX1201) {
      res.error = "unsupported GFX12 family";
      return res;
   }
   if (opts.patch_type != 1u && opts.patch_type != 2u) {
      res.error = "invalid patch_type (expected 1=Tri or 2=Quad)";
      return res;
   }
   if (opts.control_point_count == 0u || opts.control_point_count > 32u) {
      res.error = "control_point_count must be in [1..32]";
      return res;
   }
   if (opts.tcs_num_patches == 0u || opts.tcs_num_patches > 127u) {
      res.error = "tcs_num_patches must be in [1..127]";
      return res;
   }
   if (static_cast<uint64_t>(opts.tcs_num_patches) * opts.control_point_count > 1024u) {
      res.error = "tcs_num_patches * control_point_count exceeds 1024 threads";
      return res;
   }
   if (opts.max_tess_factor == 0u || opts.max_tess_factor > 64u) {
      res.error = "max_tess_factor must be in [1..64]";
      return res;
   }
   if (opts.has_patch_index_buf && opts.patch_index_bytes != 2u && opts.patch_index_bytes != 4u) {
      res.error = "patch_index_bytes must be 2 or 4 when has_patch_index_buf is true";
      return res;
   }

   struct radeon_info local_rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(rad_info->family, &local_rad_info, &nir_opts)) {
      res.error = "gm_mesa_init_gfx12_target failed for passthrough LS+HS";
      return res;
   }

   const unsigned wave_size = 32u;
   const unsigned api_wg_size = opts.tcs_num_patches * opts.control_point_count;
   const unsigned hw_wg_size = align_up_u32(std::max(api_wg_size, wave_size), wave_size);
   const enum tess_primitive_mode prim_mode =
       (opts.patch_type == 1u) ? TESS_PRIMITIVE_TRIANGLES : TESS_PRIMITIVE_QUADS;

   struct ac_shader_args ac = {};
   struct ac_arg ring_offsets = {};
   struct ac_arg tess_factor_va = {};
   struct ac_arg patch_index_va = {};
   struct ac_arg tess_factor_instance_stride = {};
   struct ac_arg tess_factor_scale_bits = {};
   struct ac_arg patch_base = {};
   struct ac_arg factor_stride_bytes = {};
   struct ac_arg base_instance = {};
   struct ac_arg fetch_table_va = {};

   /* Merged GFX12 LS+HS system SGPRs s[0..7] (matches Mesa radv_shader_args.c):
    * s[0:1] = SPI_SHADER_PGM_LO_HS/HI_HS (ring_offsets), s[2..7] = 6 HW system SGPRs. */
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &ac.ring_offsets);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.tess_offchip_offset);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.merged_wave_info);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.tcs_factor_offset);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.tcs_wave_id);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);

   /* User-Data SGPRs SPI_SHADER_USER_DATA_HS_0..14 (s[8..22]). */
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &ring_offsets);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &tess_factor_va);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &patch_index_va);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &tess_factor_instance_stride);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &tess_factor_scale_bits);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.tcs_offchip_layout);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &patch_base);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &factor_stride_bytes);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &base_instance);
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &fetch_table_va);

   /* Merged GFX12 LS+HS hardware VGPRs: TCS first (v0, v1), then VS/LS (v2, v3). */
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.tcs_patch_id);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.tcs_rel_ids);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.vertex_id);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.instance_id);

   /* What the post-tessellation vertex function reads, and where it comes from. */
   const uint32_t fetch_mask = opts.per_vertex_mask | opts.per_patch_mask;
   const GmVertexAttribute *fetch_attr[32] = {};
   const bool passes_instance = opts.instance_id_patch_slot >= 0;
   if (opts.instance_id_patch_slot >= 32 ||
       (passes_instance && (opts.per_patch_mask & (1u << opts.instance_id_patch_slot)))) {
      res.error = "instance_id_patch_slot overlaps a fetched attribute";
      return res;
   }
   const uint32_t patch_mask =
      opts.per_patch_mask | (passes_instance ? 1u << opts.instance_id_patch_slot : 0u);
   bool needs_instance = opts.factor_per_instance || passes_instance;
   if (fetch_mask && !opts.vertex_descriptor) {
      res.error = "post-tessellation [[stage_in]] requires a vertex descriptor";
      return res;
   }
   for (uint32_t loc = 0; loc < 32u; ++loc) {
      if (!(fetch_mask & (1u << loc)))
         continue;
      for (const auto &a : opts.vertex_descriptor->attributes) {
         if (a.attribute_index == loc)
            fetch_attr[loc] = &a;
      }
      const GmVertexAttribute *a = fetch_attr[loc];
      if (!a || a->format == GM_VTX_FMT_INVALID || a->buffer_index >= kGmGfx12MaxVertexBuffers) {
         res.error = "vertex descriptor lacks attribute(" + std::to_string(loc) + ")";
         return res;
      }
      const GmVertexStepFunction step = opts.vertex_descriptor->layouts[a->buffer_index].step_function;
      const bool per_vertex = (opts.per_vertex_mask & (1u << loc)) != 0u;
      if (per_vertex != (step == GM_VERTEX_STEP_PER_PATCH_CONTROL_POINT) ||
          step == GM_VERTEX_STEP_PER_VERTEX) {
         res.error = "attribute(" + std::to_string(loc) + ") has a step function that does not match "
                     "its use (control point inputs need PerPatchControlPoint)";
         return res;
      }
      needs_instance |= step == GM_VERTEX_STEP_PER_INSTANCE;
   }
   const uint32_t attr_stride =
      align_up_u32(opts.tcs_num_patches * opts.control_point_count * 16u, 256u);
   const uint32_t patch_data_off = util_last_bit(opts.per_vertex_mask) * attr_stride;

   /* 1. Build paired LS (MESA_SHADER_VERTEX). Empty unless the HS needs instance_id. */
   nir_builder ls_b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &nir_opts,
                                                     "gm_tess_passthrough_ls");
   nir_shader *ls_nir = ls_b.shader;
   ls_nir->info.internal = true;
   if (needs_instance) {
      nir_def *inst_id = nir_load_instance_id(&ls_b);
      struct _nir_store_output_indices oi = {};
      oi.base = 0;
      oi.range = 1;
      oi.write_mask = 0x1u;
      oi.component = 0;
      oi.src_type = nir_type_uint32;
      oi.io_semantics.location = VARYING_SLOT_VAR0;
      oi.io_semantics.num_slots = 1;
      _nir_build_store_output(&ls_b, inst_id, nir_imm_int(&ls_b, 0), oi);
      ls_nir->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_VAR0);
      ls_nir->num_outputs = 1;
   }
   nir_shader_gather_info(ls_nir, nir_shader_get_entrypoint(ls_nir));

   /* 2. Build passthrough HS (MESA_SHADER_TESS_CTRL). */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_CTRL, &nir_opts,
                                                  "gm_tess_passthrough_hs");
   nir_shader *hs_nir = b.shader;
   hs_nir->info.internal = true;
   hs_nir->info.tess._primitive_mode = prim_mode;
   hs_nir->info.tess.tcs_vertices_out = opts.control_point_count;
   hs_nir->info.tess.spacing = TESS_SPACING_UNSPECIFIED;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *inv_id = nir_load_invocation_id(&b);
   nir_def *inst_id = nullptr;
   if (needs_instance) {
      struct _nir_load_per_vertex_input_indices ii = {};
      ii.base = 0;
      ii.range = 1;
      ii.component = 0;
      ii.dest_type = nir_type_uint32;
      ii.io_semantics.location = VARYING_SLOT_VAR0;
      ii.io_semantics.num_slots = 1;
      inst_id = _nir_build_load_per_vertex_input(&b, 1, 32, inv_id, zero, ii);
      hs_nir->info.inputs_read |= BITFIELD64_BIT(VARYING_SLOT_VAR0);
      hs_nir->num_inputs = 1;
   }

   const auto ro_acc = static_cast<enum gl_access_qualifier>(
       ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   nir_def *global_patch = nir_iadd(&b, nir_load_primitive_id(&b),
                                    ac_nir_load_arg(&b, &ac, patch_base));
   nir_def *eff_patch = global_patch;
   if (opts.has_patch_index_buf) {
      nir_def *pidx_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, patch_index_va));
      nir_def *pidx_off = nir_imul_imm(&b, nir_u2u64(&b, global_patch), opts.patch_index_bytes);
      nir_def *pidx_addr = nir_iadd(&b, pidx_va, pidx_off);
      if (opts.patch_index_bytes == 2u) {
         nir_def *idx16 = nir_load_global(&b, 1, 16, pidx_addr, .access = ro_acc, .align_mul = 2);
         eff_patch = nir_u2u32(&b, idx16);
      } else {
         eff_patch = nir_load_global(&b, 1, 32, pidx_addr, .access = ro_acc, .align_mul = 4);
      }
   }

   /* One attribute of the fetch table's vertex buffers, at element `index`. */
   auto fetch = [&](const GmVertexAttribute &a, nir_def *index) -> nir_def * {
      nir_def *entry = nir_iadd_imm(&b, nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, fetch_table_va)),
                                    16u + a.buffer_index * 16u);
      nir_def *e = nir_load_global(&b, 4, 32, entry, .access = ro_acc, .align_mul = 16);
      nir_def *off = nir_iadd_imm(&b, nir_imul(&b, nir_u2u64(&b, index),
                                               nir_u2u64(&b, nir_channel(&b, e, 3))),
                                  a.offset);
      return gm::gfx_detail::emit_bounded_vertex_fetch(b, a.format, nir_pack_64_2x32(&b, nir_trim_vector(&b, e, 2)),
                                                       nir_channel(&b, e, 2), off);
   };

   if (opts.per_vertex_mask) {
      nir_def *cp = nir_iadd(&b, nir_imul_imm(&b, eff_patch, opts.control_point_count), inv_id);
      if (opts.control_point_index_bytes) {
         nir_def *table = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, fetch_table_va));
         nir_def *base = nir_pack_64_2x32(&b, nir_load_global(&b, 2, 32, table, .access = ro_acc, .align_mul = 16));
         nir_def *addr = nir_iadd(&b, base, nir_imul_imm(&b, nir_u2u64(&b, cp), opts.control_point_index_bytes));
         const unsigned bits = opts.control_point_index_bytes * 8u;
         cp = nir_u2u32(&b, nir_load_global(&b, 1, bits, addr, .access = ro_acc,
                                            .align_mul = opts.control_point_index_bytes));
      }
      for (uint32_t loc = 0; loc < 32u; ++loc) {
         if (!(opts.per_vertex_mask & (1u << loc)))
            continue;
         nir_def *val = fetch(*fetch_attr[loc], cp);
         if (!val) {
            res.error = "unsupported vertex attribute format at attribute(" + std::to_string(loc) + ")";
            ralloc_free(ls_nir);
            ralloc_free(hs_nir);
            return res;
         }
         struct _nir_store_per_vertex_output_indices so = {};
         so.base = static_cast<int>(loc);
         so.range = 1;
         so.write_mask = 0xFu;
         so.component = 0;
         so.src_type = nir_type_uint32;
         so.io_semantics.location = VARYING_SLOT_VAR0 + loc;
         so.io_semantics.num_slots = 1;
         _nir_build_store_per_vertex_output(&b, val, inv_id, zero, so);
         hs_nir->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_VAR0 + loc);
         hs_nir->info.tess.tcs_outputs_read_by_tes |= BITFIELD64_BIT(VARYING_SLOT_VAR0 + loc);
      }
   }

   nir_if *if_inv0 = nir_push_if(&b, nir_ieq_imm(&b, inv_id, 0));
   {
      for (uint32_t loc = 0; loc < 32u; ++loc) {
         if (!(opts.per_patch_mask & (1u << loc)))
            continue;
         const GmVertexBufferLayout &layout =
            opts.vertex_descriptor->layouts[fetch_attr[loc]->buffer_index];
         nir_def *index = zero;
         if (layout.step_function == GM_VERTEX_STEP_PER_PATCH) {
            index = eff_patch;
         } else if (layout.step_function == GM_VERTEX_STEP_PER_INSTANCE) {
            index = ac_nir_load_arg(&b, &ac, base_instance);
            if (layout.step_rate)
               index = nir_iadd(&b, index, nir_udiv_imm(&b, inst_id, layout.step_rate));
         }
         nir_def *val = fetch(*fetch_attr[loc], index);
         if (!val) {
            res.error = "unsupported vertex attribute format at attribute(" + std::to_string(loc) + ")";
            ralloc_free(ls_nir);
            ralloc_free(hs_nir);
            return res;
         }
         struct _nir_store_output_indices so = {};
         so.base = static_cast<int>(loc);
         so.range = 1;
         so.write_mask = 0xFu;
         so.component = 0;
         so.src_type = nir_type_uint32;
         so.io_semantics.location = VARYING_SLOT_PATCH0 + loc;
         so.io_semantics.num_slots = 1;
         _nir_build_store_output(&b, val, zero, so);
         hs_nir->info.patch_outputs_written |= 1u << loc;
         hs_nir->info.tess.tcs_patch_outputs_read_by_tes |= 1u << loc;
      }

      if (passes_instance) {
         const unsigned slot = static_cast<unsigned>(opts.instance_id_patch_slot);
         struct _nir_store_output_indices so = {};
         so.base = static_cast<int>(slot);
         so.range = 1;
         so.write_mask = 0x3u;
         so.src_type = nir_type_uint32;
         so.io_semantics.location = VARYING_SLOT_PATCH0 + slot;
         so.io_semantics.num_slots = 1;
         _nir_build_store_output(&b, nir_vec2(&b, inst_id, ac_nir_load_arg(&b, &ac, base_instance)),
                                 zero, so);
         hs_nir->info.patch_outputs_written |= 1u << slot;
      }

      nir_def *fstride = ac_nir_load_arg(&b, &ac, factor_stride_bytes);
      nir_def *byte_off = nir_imul(&b, nir_u2u64(&b, eff_patch), nir_u2u64(&b, fstride));
      if (opts.factor_per_instance) {
         nir_def *istride = ac_nir_load_arg(&b, &ac, tess_factor_instance_stride);
         nir_def *inst_off = nir_imul(&b, nir_u2u64(&b, inst_id), nir_u2u64(&b, istride));
         byte_off = nir_iadd(&b, byte_off, inst_off);
      }

      nir_def *tf_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &ac, tess_factor_va));
      nir_def *tf_addr = nir_iadd(&b, tf_va, byte_off);
      nir_def *scale = ac_nir_load_arg(&b, &ac, tess_factor_scale_bits);
      nir_def *max_tf = nir_imm_float(&b, static_cast<float>(opts.max_tess_factor));
      nir_def *zero_f = nir_imm_float(&b, 0.0f);

      auto clamp_factor = [&](nir_def *raw_f32) -> nir_def * {
         nir_def *scaled = nir_fmul(&b, raw_f32, scale);
         return nir_fmax(&b, nir_fmin(&b, scaled, max_tf), zero_f);
      };

      nir_def *outer_vec = nullptr;
      nir_def *inner_vec = nullptr;
      unsigned outer_mask = 0u;
      unsigned inner_mask = 0u;
      if (opts.patch_type == 1u) {
         /* Triangle: 3 outer + 1 inner = 4 fp16 (8 bytes). */
         nir_def *raw = nir_load_global(&b, 2, 32, tf_addr, .access = ro_acc, .align_mul = 4);
         nir_def *dw0 = nir_channel(&b, raw, 0);
         nir_def *dw1 = nir_channel(&b, raw, 1);
         nir_def *o0 = clamp_factor(nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, dw0)));
         nir_def *o1 = clamp_factor(nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, dw0)));
         nir_def *o2 = clamp_factor(nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, dw1)));
         nir_def *i0 = clamp_factor(nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, dw1)));
         outer_vec = nir_vec4(&b, o0, o1, o2, zero_f);
         inner_vec = nir_vec2(&b, i0, zero_f);
         outer_mask = 0x7u;
         inner_mask = 0x1u;
      } else {
         /* Quad: 4 outer + 2 inner = 6 fp16 (12 bytes). */
         nir_def *raw01 = nir_load_global(&b, 2, 32, tf_addr, .access = ro_acc, .align_mul = 4);
         nir_def *raw2 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, tf_addr, 8),
                                         .access = ro_acc, .align_mul = 4);
         nir_def *dw0 = nir_channel(&b, raw01, 0);
         nir_def *dw1 = nir_channel(&b, raw01, 1);
         nir_def *o0 = clamp_factor(nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, dw0)));
         nir_def *o1 = clamp_factor(nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, dw0)));
         nir_def *o2 = clamp_factor(nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, dw1)));
         nir_def *o3 = clamp_factor(nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, dw1)));
         nir_def *i0 = clamp_factor(nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, raw2)));
         nir_def *i1 = clamp_factor(nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, raw2)));
         outer_vec = nir_vec4(&b, o0, o1, o2, o3);
         inner_vec = nir_vec2(&b, i0, i1);
         outer_mask = 0xFu;
         inner_mask = 0x3u;
      }

      struct _nir_store_output_indices out_idx = {};
      out_idx.base = 0;
      out_idx.range = 1;
      out_idx.write_mask = outer_mask;
      out_idx.component = 0;
      out_idx.src_type = nir_type_float32;
      out_idx.io_semantics.location = VARYING_SLOT_TESS_LEVEL_OUTER;
      out_idx.io_semantics.num_slots = 1;
      _nir_build_store_output(&b, outer_vec, zero, out_idx);

      struct _nir_store_output_indices in_idx = {};
      in_idx.base = 1;
      in_idx.range = 1;
      in_idx.write_mask = inner_mask;
      in_idx.component = 0;
      in_idx.src_type = nir_type_float32;
      in_idx.io_semantics.location = VARYING_SLOT_TESS_LEVEL_INNER;
      in_idx.io_semantics.num_slots = 1;
      _nir_build_store_output(&b, inner_vec, zero, in_idx);

      hs_nir->info.outputs_written |= VARYING_BIT_TESS_LEVEL_OUTER | VARYING_BIT_TESS_LEVEL_INNER;
   }
   nir_pop_if(&b, if_inv0);

   const uint64_t hs_pv_outputs = static_cast<uint64_t>(opts.per_vertex_mask) << VARYING_SLOT_VAR0;
   nir_shader_gather_info(hs_nir, nir_shader_get_entrypoint(hs_nir));
   hs_nir->info.tess.tcs_outputs_read_by_tes = hs_pv_outputs;
   hs_nir->info.tess.tcs_patch_outputs_read_by_tes = patch_mask;

   nir_tcs_info tcs_info = {};
   nir_gather_tcs_info(hs_nir, &tcs_info, prim_mode, TESS_SPACING_UNSPECIFIED);

   ac_nir_tess_io_info io_info = {};
   ac_nir_get_tess_io_info(hs_nir, &tcs_info, hs_pv_outputs, patch_mask,
                           map_tes_io_driver_location, false, &io_info);

   const uint64_t via_temp = needs_instance ? BITFIELD64_BIT(VARYING_SLOT_VAR0) : 0ull;
   NIR_PASS(_, ls_nir, ac_nir_lower_ls_outputs_to_mem, map_tes_io_driver_location,
            rad_info->gfx_level, true, via_temp, 0ull);
   NIR_PASS(_, hs_nir, ac_nir_lower_hs_inputs_to_mem, map_tes_io_driver_location,
            rad_info->gfx_level, true, via_temp, 0ull);
   NIR_PASS(_, hs_nir, ac_nir_lower_hs_outputs_to_mem, &tcs_info, &io_info,
            map_tes_io_driver_location, rad_info->gfx_level, wave_size);

   /* Lower TF ring (+0), offchip ring (+16), and TCS constants. */
   nir_foreach_function_impl (impl, hs_nir) {
      nir_builder lb = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            lb.cursor = nir_before_instr(instr);
            nir_def *rep = nullptr;
            switch (intr->intrinsic) {
            case nir_intrinsic_load_ring_tess_factors_amd:
               rep = load_ring_desc_smem(lb, &ac, ring_offsets, 0u);
               break;
            case nir_intrinsic_load_ring_tess_offchip_amd:
               rep = load_ring_desc_smem(lb, &ac, ring_offsets, 16u);
               break;
            case nir_intrinsic_load_tcs_num_patches_amd:
               rep = nir_imm_int(&lb, static_cast<int>(opts.tcs_num_patches));
               break;
            case nir_intrinsic_load_tcs_primitive_mode_amd:
               rep = nir_imm_int(&lb, static_cast<int>(prim_mode));
               break;
            case nir_intrinsic_load_tcs_tess_levels_to_tes_amd:
               rep = nir_imm_false(&lb);
               break;
            case nir_intrinsic_load_tcs_mem_attrib_stride:
               rep = nir_imm_int(&lb, static_cast<int>(attr_stride));
               break;
            case nir_intrinsic_load_hs_out_patch_data_offset_amd:
               rep = nir_imm_int(&lb, static_cast<int>(patch_data_off));
               break;
            default:
               break;
            }
            if (rep) {
               nir_def_rewrite_uses(&intr->def, rep);
               nir_instr_remove(instr);
               changed = true;
            }
         }
      }
      if (changed)
         nir_progress(true, impl, nir_metadata_none);
   }

   run_gfx12_common_nir_backend_passes(ls_nir, rad_info, &ac,
                                       AC_HW_HULL_SHADER, wave_size, hw_wg_size);
   run_gfx12_common_nir_backend_passes(hs_nir, rad_info, &ac,
                                       AC_HW_HULL_SHADER, wave_size, hw_wg_size);
   nir_validate_shader(ls_nir, "gm_mesa_compile_tess_ctrl_passthrough_gfx12: ls pre-aco");
   nir_validate_shader(hs_nir, "gm_mesa_compile_tess_ctrl_passthrough_gfx12: hs pre-aco");

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = false;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_HULL_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(wave_size);
   aco_info.workgroup_size = hw_wg_size;
   aco_info.lds_size = std::max<unsigned>(hs_nir->info.shared_size, AC_TESS_LEVEL_VOTE_LDS_BYTES);
   aco_info.vs.tcs_in_out_eq = true;
   aco_info.vs.any_tcs_inputs_via_lds = needs_instance;

   void *raw_hs = nullptr;
   nir_shader *hs_pair[2] = {ls_nir, hs_nir};
   aco_compile_shader(&aco_opts, &aco_info, 2, hs_pair, &ac,
                      &gm_gfx_aco_build_binary_cb, &raw_hs);
   res = extract_aco_result(raw_hs, "GFX12 Passthrough LS+HS");
   ralloc_free(ls_nir);
   ralloc_free(hs_nir);
   if (!res.ok)
      return res;

   res.num_user_sgprs = GmTessCtrlUserSgprLayout::kNumUserSgprs;
   res.uses_stage_table = false;
   return res;
}
