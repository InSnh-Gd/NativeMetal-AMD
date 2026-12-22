// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// GFX12 (Navi 44 / Navi 48) Task (Metal Object), NGG Mesh, and Post-Tessellation
// Vertex (NGG TES) lowering & ACO compilation bridge.
#include "gm_mesa_gfx_internal.h"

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

   if (fs_has_unlowerable_msaa_sample_interp(fs_nir, gfx_opts)) {
      out_err =
          "UNSUPPORTED(pull_model: MSAA arbitrary sample interpolation requires sample positions ABI)";
      return false;
   }

   ac_nir_lower_ps_early_options early_opts = {};
   early_opts.msaa_disabled = (gfx_opts.raster_sample_count <= 1u);
   early_opts.vrs_disabled = true;
   early_opts.custom_sample_locations_disabled = true;
   early_opts.sample_shading = gfx_opts.sample_shading;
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
   const uint32_t spi_col_fmt =
       build_color_format_masks(gfx_opts.color_formats, io_link.fs_dual_src_blend,
                                io_link.fs_alpha_to_coverage, color_is_int8, color_is_int10);

   ac_nir_lower_ps_late_options late_opts = {};
   late_opts.gfx_level = rad_info->gfx_level;
   late_opts.use_aco = true;
   late_opts.bc_optimize_for_persp =
       (spi_ps_ena & S_02865C_PERSP_CENTER_ENA(1)) && (spi_ps_ena & S_02865C_PERSP_CENTROID_ENA(1));
   late_opts.bc_optimize_for_linear =
       (spi_ps_ena & S_02865C_LINEAR_CENTER_ENA(1)) && (spi_ps_ena & S_02865C_LINEAR_CENTROID_ENA(1));
   late_opts.uses_discard = io_link.fs_uses_discard;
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

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = true;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_COMPUTE_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(wave_size);
   aco_info.lds_size = task_nir->info.shared_size;
   aco_info.workgroup_size = wg_size;
   aco_info.cs.uses_full_subgroups = (wg_size % wave_size) == 0;

   void *raw_out = nullptr;
   nir_shader *arr[1] = {task_nir};
   aco_compile_shader(&aco_opts, &aco_info, 1, arr, &ac, &gm_gfx_aco_build_binary_cb, &raw_out);
   res = extract_aco_result(raw_out, "GFX12 Task");
   res.num_user_sgprs = 10u;
   res.uses_stage_table = true;
   return res;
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

   GmGfxCompileOptions gfx_opts;
   gfx_opts.family = opts.family;
   gfx_opts.color_formats = opts.color_formats;
   std::memcpy(gfx_opts.color_write_masks, opts.color_write_masks, sizeof(opts.color_write_masks));
   gfx_opts.raster_sample_count = opts.raster_sample_count;
   gfx_opts.enable_inline_buffer_sgprs = opts.enable_inline_buffer_sgprs;
   gfx_opts.fs_wave32 = opts.fs_wave32;
   gfx_opts.fs_requires_simdgroup_32 = opts.fs_requires_simdgroup_32;
   gfx_opts.tier2_desc_heap_count = opts.tier2_desc_heap_count;
   gfx_opts.record_asm = opts.record_asm;
   gfx_opts.record_ir = opts.record_ir;

   bool fs_uses_barycentric = false;
   if (fs_nir) {
      gm_mesa_cleanup_air_nir(fs_nir);
      nir_validate_shader(fs_nir, "gm_mesa_compile_mesh_gfx12: fs entry");
      lower_fs_metal_pre_link_intrinsics(fs_nir, fs_uses_barycentric);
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
   aco_info.schedule_ngg_pos_exports = true;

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

   if (fs_nir) {
      if (!compile_paired_fs_gfx12(fs_nir, rad_info, gfx_opts, pipe.io_link, pipe.fs, pipe.error))
         return pipe;
   }

   pipe.ok = true;
   return pipe;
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

   GmGfxCompileOptions gfx_opts;
   gfx_opts.family = opts.family;
   gfx_opts.num_vertices_per_primitive = opts.num_vertices_per_primitive;
   gfx_opts.color_formats = opts.color_formats;
   std::memcpy(gfx_opts.color_write_masks, opts.color_write_masks, sizeof(opts.color_write_masks));
   gfx_opts.raster_sample_count = opts.raster_sample_count;
   gfx_opts.enable_inline_buffer_sgprs = opts.enable_inline_buffer_sgprs;
   gfx_opts.fs_wave32 = opts.fs_wave32;
   gfx_opts.fs_requires_simdgroup_32 = opts.fs_requires_simdgroup_32;
   gfx_opts.tier2_desc_heap_count = opts.tier2_desc_heap_count;
   gfx_opts.record_asm = opts.record_asm;
   gfx_opts.record_ir = opts.record_ir;

   bool fs_uses_barycentric = false;
   if (fs_nir) {
      gm_mesa_cleanup_air_nir(fs_nir);
      nir_validate_shader(fs_nir, "gm_mesa_compile_tess_eval_gfx12: fs entry");
      lower_fs_metal_pre_link_intrinsics(fs_nir, fs_uses_barycentric);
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

   const bool use_ngg_culling =
       effective_ngg_culling(opts.enable_ngg_culling) && (opts.num_vertices_per_primitive >= 2u);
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
   const uint32_t num_vtx_attrs = static_cast<uint32_t>(__builtin_popcountll(tes_nir->info.inputs_read));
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
               rep = load_ring_desc_smem(b, &ac, ac.ring_offsets, 16u);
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
   aco_info.schedule_ngg_pos_exports = true;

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

   if (fs_nir) {
      if (!compile_paired_fs_gfx12(fs_nir, rad_info, gfx_opts, pipe.io_link, pipe.fs, pipe.error))
         return pipe;
   }

   pipe.ok = true;
   return pipe;
}
