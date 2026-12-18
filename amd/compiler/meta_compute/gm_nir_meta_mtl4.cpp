// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
#include "gm_nir_meta_internal.h"

using namespace gm::meta_detail;

nir_shader *
gm_meta_build_mtl4_indirect_threads_nir(const nir_shader_compiler_options *nir_opts)
{
   if (!nir_opts)
      return nullptr;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_meta_mtl4_indirect_threads");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 1;

   /* Slot 0: 32-byte rdna4mtl4_indirect_threads_pc_t
    *   +0: uint64 src_addr (MTLDispatchThreadsIndirectArguments: grid[3], local[3])
    *   +8: uint64 dst_addr (12-byte VkDispatchIndirectCommand: groups[3])
    *  +16: uint32 local_override[3] */
   nir_def *pc = meta_slot_handle(b, 0u);
   nir_def *src_va = meta_load_ssbo_u64(b, pc, 0u);
   nir_def *dst_va = meta_load_ssbo_u64(b, pc, 8u);

   for (uint32_t axis = 0; axis < 3u; ++axis) {
      nir_def *grid = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, src_va, axis * 4u), .align_mul = 4);
      nir_def *loc_in = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, src_va, 12u + axis * 4u), .align_mul = 4);
      nir_def *loc_ov = meta_load_ssbo_u32(b, pc, 16u + axis * 4u);
      nir_def *loc = nir_bcsel(&b, nir_ine_imm(&b, loc_ov, 0), loc_ov, loc_in);
      nir_def *safe_loc = nir_umax(&b, loc, nir_imm_int(&b, 1));
      /* ceil(grid / safe_loc) = (grid == 0) ? 0 : ((grid - 1) / safe_loc + 1) */
      nir_def *q = nir_iadd_imm(&b, nir_udiv(&b, nir_iadd_imm(&b, grid, -1), safe_loc), 1);
      nir_def *groups = nir_bcsel(&b, nir_ieq_imm(&b, grid, 0), nir_imm_int(&b, 0), q);
      nir_store_global(&b, groups, nir_iadd_imm(&b, dst_va, axis * 4u), .write_mask = 1, .align_mul = 4);
   }
   return b.shader;
}

gm_aco_compiled_shader
gm_meta_compile_mtl4_indirect_threads(enum radeon_family family, const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }
   nir_shader *nir = gm_meta_build_mtl4_indirect_threads_nir(&nir_opts);
   gm_aco_compute_compile_options copts;
   copts.family = family;
   copts.record_asm = opts.record_asm;
   copts.record_ir = opts.record_ir;
   gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
   ralloc_free(nir);
   return res;
}

nir_shader *
gm_meta_build_arg_summary_nir(const nir_shader_compiler_options *nir_opts)
{
   if (!nir_opts)
      return nullptr;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_meta_arg_summary");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 3;

   nir_def *src = meta_slot_handle(b, 0u);
   nir_def *dst = meta_slot_handle(b, 1u);
   nir_def *pc = meta_slot_handle(b, 2u);
   nir_def *count = meta_load_ssbo_u32(b, pc, 0u);
   nir_def *stride_dw = nir_umax(&b, meta_load_ssbo_u32(b, pc, 4u), nir_imm_int(&b, 1));
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_if *ib = nir_push_if(&b, nir_ult(&b, gid, count));
   nir_def *src_off = nir_ishl_imm(&b, nir_imul(&b, gid, stride_dw), 2u);
   nir_def *dst_off = nir_ishl_imm(&b, gid, 2u);
   nir_def *v = nir_load_ssbo(&b, 1, 32, src, src_off, .align_mul = 4);
   nir_store_ssbo(&b, v, dst, dst_off, .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, ib);
   return b.shader;
}

gm_aco_compiled_shader
gm_meta_compile_arg_summary(enum radeon_family family, const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }
   nir_shader *nir = gm_meta_build_arg_summary_nir(&nir_opts);
   gm_aco_compute_compile_options copts;
   copts.family = family;
   copts.record_asm = opts.record_asm;
   copts.record_ir = opts.record_ir;
   gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
   ralloc_free(nir);
   return res;
}

