/*
 * Copyright (c) 2026 Garnet Contributors
 *
 * SPDX-License-Identifier: MIT
 *
 * Standalone C++20 ABI lock, Debug NIR validation, hoisted wave-size policy,
 * and ACO GFX1200/GFX1201 codegen verification test (zero libvtn / zero SPIR-V).
 */

#include "gm_mesa_aco_bridge.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace {

struct ComputeTestArgs {
   struct ac_shader_args ac = {};
   struct ac_arg src_a_va = {};
   struct ac_arg src_b_va = {};
   struct ac_arg dst_va = {};
};

ComputeTestArgs
make_compute_args(const struct radeon_info &rad_info)
{
   ComputeTestArgs out;
   /* User SGPRs: 3x 64-bit global buffer virtual addresses (s[0:5]). */
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.src_a_va);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.src_b_va);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.dst_va);

   /* GFX12 uses packed local invocation IDs in v0. */
   if (rad_info.compiler_info.local_invocation_ids_packed) {
      ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_ids_packed);
   } else {
      ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_x);
      ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_y);
      ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_z);
   }
   return out;
}

/*
 * Build a real GFX12 vector-add compute shader:
 *   gid = global_invocation_id.x
 *   dst[gid] = src_a[gid] + src_b[gid]
 * If with_simdgroup_ballot is true, also exercises Metal simdgroup_ballot
 * semantics (forcing Wave32 via Metal's simdgroup=32 contract).
 */
nir_shader *
build_vec_add_compute_nir(const nir_shader_compiler_options *nir_opts,
                          const ComputeTestArgs &args,
                          bool with_simdgroup_ballot)
{
   nir_builder b = nir_builder_init_simple_shader(
       MESA_SHADER_COMPUTE, nir_opts,
       with_simdgroup_ballot ? "gm_test_vec_add_simd32" : "gm_test_vec_add_w64");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *byte_off = nir_u2u64(&b, nir_ishl_imm(&b, gid, 2));

   nir_def *va_a = nir_pack_64_2x32(
       &b, ac_nir_load_arg(&b, &args.ac, args.src_a_va));
   nir_def *va_b = nir_pack_64_2x32(
       &b, ac_nir_load_arg(&b, &args.ac, args.src_b_va));
   nir_def *va_dst = nir_pack_64_2x32(
       &b, ac_nir_load_arg(&b, &args.ac, args.dst_va));

   nir_def *addr_a = nir_iadd(&b, va_a, byte_off);
   nir_def *addr_b = nir_iadd(&b, va_b, byte_off);
   nir_def *addr_dst = nir_iadd(&b, va_dst, byte_off);

   const auto no_access = static_cast<enum gl_access_qualifier>(0);
   nir_def *val_a = nir_load_global(&b, 1, 32, addr_a, .align_mul = 4, .access = no_access);
   nir_def *val_b = nir_load_global(&b, 1, 32, addr_b, .align_mul = 4, .access = no_access);
   nir_def *sum = nir_fadd(&b, val_a, val_b);

   if (with_simdgroup_ballot) {
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *pred = nir_ult_imm(&b, lane, 16);
      nir_def *mask = nir_ballot(&b, 1, 32, pred);
      nir_def *mask_f = nir_u2f32(&b, nir_bit_count(&b, mask));
      sum = nir_fadd(&b, sum, mask_f);
   }

   nir_store_global(&b, sum, addr_dst, .write_mask = 1, .align_mul = 4, .access = no_access);
   return b.shader;
}

bool
dump_binary_file(const std::string &path, const std::vector<uint32_t> &code)
{
   std::ofstream ofs(path, std::ios::binary);
   if (!ofs)
      return false;
   ofs.write(reinterpret_cast<const char *>(code.data()),
             static_cast<std::streamsize>(code.size() * sizeof(uint32_t)));
   return ofs.good();
}

int
verify_family(enum radeon_family family, const char *family_name, const std::string &dump_dir)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(%s) failed\n", family_name);
      return 1;
   }

   ComputeTestArgs args = make_compute_args(rad_info);

   /* Case 1: Default GFX12 Wave64 compute kernel. */
   {
      nir_shader *nir = build_vec_add_compute_nir(&nir_opts, args, false);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

      if (!ac_nir_cs_is_subgroup_invariant(nir)) {
         std::fprintf(stderr, "FAIL: %s plain vec_add should be subgroup-invariant\n", family_name);
         ralloc_free(nir);
         return 1;
      }
      if (ac_nir_swmmac_required_wave_size(nir) != 0) {
         std::fprintf(stderr, "FAIL: %s plain vec_add reported non-zero swmmac wave size\n", family_name);
         ralloc_free(nir);
         return 1;
      }

      gm_aco_compute_compile_options copts;
      copts.family = family;
      copts.requires_simdgroup_32 = false;
      copts.record_asm = true;

      gm_aco_compiled_shader compiled = gm_mesa_compile_compute_nir(nir, &rad_info, &args.ac, copts);
      ralloc_free(nir);

      if (!compiled.ok) {
         std::fprintf(stderr, "FAIL: %s Wave64 compile failed: %s\n",
                      family_name, compiled.error.c_str());
         return 1;
      }
      if (compiled.wave_size != 64) {
         std::fprintf(stderr, "FAIL: %s expected GFX12 default wave_size=64, got %u\n",
                      family_name, compiled.wave_size);
         return 1;
      }
      if (compiled.config.num_vgprs == 0 || compiled.config.num_sgprs == 0 ||
          compiled.config.lds_size != 0 || compiled.config.scratch_bytes_per_wave != 0) {
         std::fprintf(stderr,
                      "FAIL: %s Wave64 unexpected ac_shader_config: vgpr=%u sgpr=%u lds=%u scratch=%u\n",
                      family_name, compiled.config.num_vgprs, compiled.config.num_sgprs,
                      compiled.config.lds_size, compiled.config.scratch_bytes_per_wave);
         return 1;
      }
      const bool has_store =
          compiled.disasm.find("global_store_dword") != std::string::npos ||
          compiled.disasm.find("global_store_b32") != std::string::npos;
      if (compiled.disasm.find("s_endpgm") == std::string::npos ||
          compiled.disasm.find("v_add_f32") == std::string::npos || !has_store) {
         std::fprintf(stderr, "FAIL: %s Wave64 disasm missing expected GFX12 ISA:\n%s\n",
                      family_name, compiled.disasm.c_str());
         return 1;
      }

      std::printf("PASS [%s Wave64]: wave=%u vgpr=%u sgpr=%u lds=%u scratch=%u code_dw=%zu exec_bytes=%u\n",
                  family_name, compiled.wave_size, compiled.config.num_vgprs,
                  compiled.config.num_sgprs, compiled.config.lds_size,
                  compiled.config.scratch_bytes_per_wave, compiled.code.size(),
                  compiled.exec_size);

      if (!dump_dir.empty()) {
         std::string out_path = dump_dir + "/" + family_name + "_wave64.bin";
         if (!dump_binary_file(out_path, compiled.code)) {
            std::fprintf(stderr, "FAIL: could not write %s\n", out_path.c_str());
            return 1;
         }
      }
   }

   /* Case 2: Metal simdgroup=32 contract compute kernel (uses subgroup ballot + lane id). */
   {
      nir_shader *nir = build_vec_add_compute_nir(&nir_opts, args, true);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

      if (ac_nir_cs_is_subgroup_invariant(nir)) {
         std::fprintf(stderr, "FAIL: %s simdgroup shader must NOT be subgroup-invariant\n", family_name);
         ralloc_free(nir);
         return 1;
      }

      gm_aco_compute_compile_options copts;
      copts.family = family;
      copts.requires_simdgroup_32 = true;
      copts.record_asm = true;

      gm_aco_compiled_shader compiled = gm_mesa_compile_compute_nir(nir, &rad_info, &args.ac, copts);
      ralloc_free(nir);

      if (!compiled.ok) {
         std::fprintf(stderr, "FAIL: %s simdgroup=32 compile failed: %s\n",
                      family_name, compiled.error.c_str());
         return 1;
      }
      if (compiled.wave_size != 32) {
         std::fprintf(stderr, "FAIL: %s expected Metal simdgroup wave_size=32, got %u\n",
                      family_name, compiled.wave_size);
         return 1;
      }
      if (compiled.config.num_vgprs == 0 || compiled.config.num_sgprs == 0 ||
          compiled.config.scratch_bytes_per_wave != 0) {
         std::fprintf(stderr,
                      "FAIL: %s Wave32 unexpected ac_shader_config: vgpr=%u sgpr=%u lds=%u scratch=%u\n",
                      family_name, compiled.config.num_vgprs, compiled.config.num_sgprs,
                      compiled.config.lds_size, compiled.config.scratch_bytes_per_wave);
         return 1;
      }
      const bool has_store =
          compiled.disasm.find("global_store_dword") != std::string::npos ||
          compiled.disasm.find("global_store_b32") != std::string::npos;
      if (compiled.disasm.find("s_endpgm") == std::string::npos ||
          compiled.disasm.find("v_add_f32") == std::string::npos || !has_store) {
         std::fprintf(stderr, "FAIL: %s Wave32 disasm missing expected GFX12 ISA:\n%s\n",
                      family_name, compiled.disasm.c_str());
         return 1;
      }

      std::printf("PASS [%s Wave32 simdgroup]: wave=%u vgpr=%u sgpr=%u lds=%u scratch=%u code_dw=%zu exec_bytes=%u\n",
                  family_name, compiled.wave_size, compiled.config.num_vgprs,
                  compiled.config.num_sgprs, compiled.config.lds_size,
                  compiled.config.scratch_bytes_per_wave, compiled.code.size(),
                  compiled.exec_size);

      if (!dump_dir.empty()) {
         std::string out_path = dump_dir + "/" + family_name + "_wave32.bin";
         if (!dump_binary_file(out_path, compiled.code)) {
            std::fprintf(stderr, "FAIL: could not write %s\n", out_path.c_str());
            return 1;
         }
      }
   }

   return 0;
}

} // namespace

int
main(int argc, char **argv)
{
   std::string dump_dir;
   for (int i = 1; i < argc; ++i) {
      if (std::strcmp(argv[i], "--dump-dir") == 0 && i + 1 < argc) {
         dump_dir = argv[++i];
      }
   }

   glsl_type_singleton_init_or_ref();

   const gm_mesa_abi_snapshot abi = gm_mesa_get_abi_snapshot();
   std::printf(
       "Mesa ABI snapshot: build=%s commit=%s hash=0x%016llx debug_val=%d "
       "sizeof(nir_instr_type)=%zu sizeof(nir_instr)=%zu sizeof(nir_def)=%zu "
       "sizeof(nir_intrinsic_instr)=%zu sizeof(nir_alu_instr)=%zu "
       "sizeof(nir_shader)=%zu sizeof(glsl_type)=%zu\n",
       GARNET_MESA_BUILD_TYPE,
       GARNET_MESA_COMMIT,
       static_cast<unsigned long long>(abi.abi_hash),
       abi.debug_validation_enabled ? 1 : 0,
       abi.sizeof_nir_instr_type,
       abi.sizeof_nir_instr,
       abi.sizeof_nir_def,
       abi.sizeof_nir_intrinsic_instr,
       abi.sizeof_nir_alu_instr,
       abi.sizeof_nir_shader,
       abi.sizeof_glsl_type);

   if (abi.sizeof_nir_instr_type != 1) {
      std::fprintf(stderr, "FAIL: sizeof(nir_instr_type) != 1\n");
      return 1;
   }

   if (verify_family(CHIP_GFX1200, "gfx1200", dump_dir) != 0)
      return 1;
   if (verify_family(CHIP_GFX1201, "gfx1201", dump_dir) != 0)
      return 1;

   glsl_type_singleton_decref();
   std::printf("ALL MESA NIR/ACO ABI & GFX12 CODEGEN TESTS PASSED.\n");
   return 0;
}
