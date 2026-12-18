// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// GFX12 AI / WMMA / bfloat16 / Metal 4 / serialized-NIR verification suite:
//   1. Full bfloat16 AIR -> NIR -> ACO lowering (arithmetic, casts, bitcast, fcmp, fma/fabs)
//   2. Bounds-safe 8x8 air.simdgroup_matrix_8x8_* WMMA (f16, bf16, i8) + GARNET_NO_SIMD_WMMA
//   3. Metal 4 air.tensor descriptor ops + air.tensor_ops.matmul2d (f16, bf16, fp8, i8)
//   4. Class A & B pure nir_builder shaders (mtl4_indirect, arg_summary, mlx_gemm_wmma across
//      FP16/BF16/INT8/UINT8/FP8_E4M3/FP8_E5M2 x NN/NT/TN/TT x aligned/general, mlfg_wmma_block,
//      spatial_denoise, temporal_denoise, mps_conv2d_wmma)
//   5. gm_mesa_serialize_nir / gm_mesa_deserialize_nir round-trip parity & zero SPIR-V magic check.

#include "gm_air_metadata.h"
#include "gm_air_to_nir.h"
#include "gm_bitcode_reader.h"
#include "gm_mesa_aco_bridge.h"
#include "gm_nir_meta_compute.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
   do {                                                                                            \
      if (!(cond)) {                                                                               \
         std::fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__);                            \
         ++g_fail;                                                                                 \
         return;                                                                                   \
      }                                                                                            \
   } while (0)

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

bool
contains_spirv_magic(const std::vector<uint8_t> &bytes)
{
   static constexpr uint8_t kSpvLe[4] = {0x03, 0x02, 0x23, 0x07};
   static constexpr uint8_t kSpvBe[4] = {0x07, 0x23, 0x02, 0x03};
   if (bytes.size() < 4)
      return false;
   for (size_t i = 0; i + 4 <= bytes.size(); ++i) {
      if (std::memcmp(bytes.data() + i, kSpvLe, 4) == 0 ||
          std::memcmp(bytes.data() + i, kSpvBe, 4) == 0) {
         return true;
      }
   }
   return false;
}

const gm::air::AirEntryPointMeta *
find_entry(const std::vector<gm::air::AirEntryPointMeta> &entries, const char *name)
{
   for (const auto &e : entries) {
      if (e.func_name == name)
         return &e;
   }
   return nullptr;
}

gm_aco_compiled_shader
compile_air_kernel(enum radeon_family family,
                   const gm::air::AirModule &mod,
                   const gm::air::AirEntryPointMeta &entry,
                   bool enable_wmma_coalesce = true)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   gm_aco_compiled_shader fail_res;
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      fail_res.error = "init target failed";
      return fail_res;
   }
   gm::air::GmAirCompilerOptions c_opts;
   c_opts.nir_options = &nir_opts;
   gm::air::GmAirLoweringOptions lopts;
   gm::air::GmAirNirOutput lowered = gm::air::lower_air_to_nir(c_opts, mod, entry, lopts);
   if (lowered.status != gm::air::GM_AIR_OK || !lowered.nir) {
      fail_res.error = "lower_air_to_nir failed: " + lowered.error_detail;
      return fail_res;
   }
   gm_aco_compute_compile_options copts;
   copts.family = family;
   copts.requires_simdgroup_32 = lowered.meta.requires_simdgroup_32;
   copts.enable_wmma_coalesce = enable_wmma_coalesce;
   copts.record_asm = true;
   gm_aco_compiled_shader compiled = gm_mesa_compile_compute_nir_gfx12(lowered.nir, &rad_info, copts);
   ralloc_free(lowered.nir);
   return compiled;
}

void
test_air_kernels_for_family(enum radeon_family family,
                            const char *fam_name,
                            const gm::air::AirModule &mod,
                            const std::vector<gm::air::AirEntryPointMeta> &entries)
{
   auto run_one = [&](const char *kname,
                      const char *expected_isa,
                      bool expect_wave32,
                      bool enable_wmma_coalesce = true) {
      const auto *e = find_entry(entries, kname);
      CHECK(e != nullptr, kname);
      gm_aco_compiled_shader res = compile_air_kernel(family, mod, *e, enable_wmma_coalesce);
      if (!res.ok) {
         std::fprintf(stderr, "FAIL [%s %s]: %s\n", fam_name, kname, res.error.c_str());
         ++g_fail;
         return;
      }
      CHECK(!res.code.empty(), "empty ISA code");
      if (expect_wave32)
         CHECK(res.wave_size == 32, "expected Wave32");
      if (expected_isa && res.disasm.find(expected_isa) == std::string::npos) {
         std::fprintf(stderr, "FAIL [%s %s]: expected '%s' in disasm:\n%s\n",
                      fam_name, kname, expected_isa, res.disasm.c_str());
         ++g_fail;
         return;
      }
      if (std::strcmp(kname, "bf16_math_kernel") == 0) {
         if (res.disasm.find("v_fma_f16") != std::string::npos ||
             res.disasm.find("v_fmac_f16") != std::string::npos ||
             res.disasm.find("v_mad_f16") != std::string::npos) {
            std::fprintf(stderr, "FAIL [%s %s]: unexpected FP16 FMA on bfloat16 data:\n%s\n",
                         fam_name, kname, res.disasm.c_str());
            ++g_fail;
            return;
         }
         if (res.disasm.find("v_fma_f32") == std::string::npos &&
             res.disasm.find("v_fmac_f32") == std::string::npos) {
            std::fprintf(stderr, "FAIL [%s %s]: expected FP32-promoted FMA for air.fma.bf16:\n%s\n",
                         fam_name, kname, res.disasm.c_str());
            ++g_fail;
            return;
         }
      }
      std::printf("  [PASS] [%s] %s (wave=%u vgpr=%u sgpr=%u lds=%u code_dw=%zu)\n",
                  fam_name, kname, res.wave_size, res.config.num_vgprs, res.config.num_sgprs,
                  res.config.lds_size, res.code.size());
      ++g_pass;
   };

   run_one("bf16_math_kernel", nullptr, false);
   run_one("simd_matrix_8x8_f16_kernel", "v_wmma_f32_16x16x16_f16", true, true);
   run_one("simd_matrix_8x8_f16_kernel", "v_wmma_f32_16x16x16_f16", true, false); /* GARNET_NO_SIMD_WMMA */
   run_one("simd_matrix_8x8_bf16_kernel", "v_wmma_f32_16x16x16_bf16", true, true);
   run_one("simd_matrix_8x8_i8_kernel", "v_wmma_i32_16x16x16_iu8", true, true);
   run_one("mtl4_tensor_rw_kernel", nullptr, false);
   run_one("mtl4_tensor_matmul2d_f16_kernel", "v_wmma_f32_16x16x16_f16", true);
   run_one("mtl4_tensor_matmul2d_bf16_kernel", "v_wmma_f32_16x16x16_bf16", true);
   run_one("mtl4_tensor_matmul2d_fp8_kernel", "v_wmma_f32_16x16x16_fp8_fp8", true);
   run_one("mtl4_tensor_matmul2d_i8_kernel", "v_wmma_i32_16x16x16_iu8", true);
}

void
test_nir_serialize_and_compile(enum radeon_family family,
                               const char *fam_name,
                               const char *label,
                               nir_shader *nir,
                               bool require_wave32,
                               const char *expected_isa)
{
   CHECK(nir != nullptr, label);
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   CHECK(gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts), "init_gfx12_target");

   std::vector<uint8_t> blob;
   std::string ser_err;
   const bool ser_ok = gm_mesa_serialize_nir(nir, /*strip=*/true, blob, ser_err);
   if (!ser_ok) {
      std::fprintf(stderr, "FAIL [%s %s] serialize: %s\n", fam_name, label, ser_err.c_str());
      ralloc_free(nir);
      ++g_fail;
      return;
   }
   CHECK(!blob.empty(), "empty serialized NIR blob");
   CHECK(!contains_spirv_magic(blob), "SPIR-V magic detected in serialized NIR blob!");

   std::string deser_err;
   nir_shader *deser = gm_mesa_deserialize_nir(blob.data(), blob.size(), &nir_opts, deser_err);
   if (!deser) {
      std::fprintf(stderr, "FAIL [%s %s] deserialize: %s\n", fam_name, label, deser_err.c_str());
      ralloc_free(nir);
      ++g_fail;
      return;
   }

   gm_aco_compute_compile_options copts;
   copts.family = family;
   copts.requires_simdgroup_32 = require_wave32;
   copts.record_asm = true;

   gm_aco_compiled_shader r_direct = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
   gm_aco_compiled_shader r_deser = gm_mesa_compile_compute_nir_gfx12(deser, &rad_info, copts);
   ralloc_free(nir);
   ralloc_free(deser);

   if (!r_direct.ok || !r_deser.ok) {
      std::fprintf(stderr, "FAIL [%s %s]: direct='%s' deser='%s'\n",
                   fam_name, label, r_direct.error.c_str(), r_deser.error.c_str());
      ++g_fail;
      return;
   }
   CHECK(r_direct.code == r_deser.code, "direct vs deserialized ISA mismatch!");
   CHECK(r_deser.config.lds_size <= 65536u, "compute LDS size exceeded GFX12 64 KiB cap!");
   CHECK(r_deser.config.spilled_vgprs == 0u, "unexpected VGPR spill in pure-native meta shader!");
   if (require_wave32)
      CHECK(r_deser.wave_size == 32, "expected Wave32");
   if (expected_isa && r_deser.disasm.find(expected_isa) == std::string::npos) {
      std::fprintf(stderr, "FAIL [%s %s]: expected '%s' in disasm\n", fam_name, label, expected_isa);
      ++g_fail;
      return;
   }
   const std::string lbl_s(label);
   if (lbl_s == "mlx_gemm_f16_nt_128x128" || lbl_s == "mlx_gemm_bf16_nt_128x128" ||
       lbl_s == "mlx_gemm_i8_nt_128x128" || lbl_s == "mlx_gemm_u8_nt_128x128") {
      CHECK(r_deser.disasm.find("ds_write_b128") != std::string::npos, "expected ds_write_b128 in BK=128B NT WMMA!");
   }
   if (lbl_s == "mlx_gemm_f16_nt_128x128" || lbl_s == "mlx_gemm_bf16_nt_128x128" ||
       lbl_s == "mlx_gemm_f16_nt_a16_128x128" || lbl_s == "mlx_gemm_bf16_nt_a16_128x128") {
      CHECK(r_deser.disasm.find("ds_read_b128") != std::string::npos, "expected ds_read_b128 in 16-bit NT WMMA!");
      CHECK(r_deser.disasm.find("ds_read_b64") == std::string::npos, "unexpected ds_read_b64 in 16-bit NT WMMA!");
      CHECK(r_deser.disasm.find("ds_load_tr") == std::string::npos, "forbidden ds_load_tr emitted!");
   }
   if (lbl_s == "mlx_gemm_f16_nn_128x128" || lbl_s == "mlx_gemm_bf16_nn_128x128" ||
       lbl_s == "mlx_gemm_f16_nn_a16_128x128" || lbl_s == "mlx_gemm_bf16_nn_a16_128x128") {
      CHECK(r_deser.disasm.find("global_load_tr_b128") != std::string::npos, "expected global_load_tr_b128 in 16-bit NN WMMA!");
      CHECK(r_deser.disasm.find("ds_write_b128") != std::string::npos, "expected ds_write_b128 in 16-bit NN WMMA!");
      CHECK(r_deser.disasm.find("ds_read_b128") != std::string::npos, "expected ds_read_b128 in 16-bit NN WMMA!");
      CHECK(r_deser.disasm.find("ds_read_b64") == std::string::npos, "unexpected ds_read_b64 in 16-bit NN WMMA!");
      CHECK(r_deser.disasm.find("ds_load_tr") == std::string::npos, "forbidden ds_load_tr emitted!");
   }
   if (lbl_s.find("_a16_128x128") != std::string::npos) {
      CHECK(r_deser.config.num_vgprs <= 192u, "expected VGPR <= 192 for 16-bit accum 128x128 WMMA!");
   }
   std::printf("  [PASS] [%s] %-36s nir=%5zuB wave=%u vgpr=%3u lds=%5u code_dw=%4zu\n",
               fam_name, label, blob.size(), r_deser.wave_size, r_deser.config.num_vgprs,
               r_deser.config.lds_size, r_deser.code.size());
   ++g_pass;
}

void
test_class_ab_builders(enum radeon_family family, const char *fam_name)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   CHECK(gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts), "init_gfx12_target");

   test_nir_serialize_and_compile(family, fam_name, "mtl4_indirect_threads",
                                  gm_meta_build_mtl4_indirect_threads_nir(&nir_opts), false, nullptr);
   test_nir_serialize_and_compile(family, fam_name, "arg_summary",
                                  gm_meta_build_arg_summary_nir(&nir_opts), false, nullptr);

   struct DTypeCase {
      gm_wmma_gemm_dtype dt;
      const char *name;
      const char *isa;
   };
   static constexpr DTypeCase kDTypes[] = {
       {GM_WMMA_DTYPE_FP16, "f16", "v_wmma_f32_16x16x16_f16"},
       {GM_WMMA_DTYPE_BF16, "bf16", "v_wmma_f32_16x16x16_bf16"},
       {GM_WMMA_DTYPE_INT8, "i8", "v_wmma_i32_16x16x16_iu8"},
       {GM_WMMA_DTYPE_UINT8, "u8", "v_wmma_i32_16x16x16_iu8"},
       {GM_WMMA_DTYPE_FP8_E4M3, "fp8_e4m3", "v_wmma_f32_16x16x16_fp8_fp8"},
       {GM_WMMA_DTYPE_FP8_E5M2, "fp8_e5m2", "v_wmma_f32_16x16x16_bf8_bf8"},
   };
   for (const auto &dc : kDTypes) {
      for (int aligned = 0; aligned <= 1; ++aligned) {
         for (int tb = 0; tb <= 1; ++tb) {
            gm_mlx_wmma_nir_key key;
            key.dtype = dc.dt;
            key.trans_a = false;
            key.trans_b = (tb != 0);
            key.aligned_64x64x32 = (aligned != 0);
            std::string lbl = std::string("mlx_gemm_") + dc.name + (tb ? "_nt" : "_nn") +
                              (aligned ? "_aligned" : "_general");
            test_nir_serialize_and_compile(family, fam_name, lbl.c_str(),
                                           gm_meta_build_mlx_gemm_wmma_nir(&nir_opts, key),
                                           true, dc.isa);
         }
      }
      /* Verify 128x128 8-wave double-buffered BDirect fast path for both NN & NT */
      for (int tb = 0; tb <= 1; ++tb) {
         gm_mlx_wmma_nir_key key;
         key.dtype = dc.dt;
         key.trans_a = false;
         key.trans_b = (tb != 0);
         key.aligned_64x64x32 = true;
         key.tile_128x128 = true;
         std::string lbl = std::string("mlx_gemm_") + dc.name + (tb ? "_nt_128x128" : "_nn_128x128");
         test_nir_serialize_and_compile(family, fam_name, lbl.c_str(),
                                        gm_meta_build_mlx_gemm_wmma_nir(&nir_opts, key),
                                        true, dc.isa);
      }
      /* Verify 16-bit accumulator variants (f16_f16 & bf16_bf16) alongside FP32 accum */
      if (dc.dt == GM_WMMA_DTYPE_FP16 || dc.dt == GM_WMMA_DTYPE_BF16) {
         const char *a16_isa = (dc.dt == GM_WMMA_DTYPE_FP16) ? "v_wmma_f16_16x16x16_f16"
                                                             : "v_wmma_bf16_16x16x16_bf16";
         for (int tb = 0; tb <= 1; ++tb) {
            gm_mlx_wmma_nir_key key;
            key.dtype = dc.dt;
            key.trans_a = false;
            key.trans_b = (tb != 0);
            key.aligned_64x64x32 = true;
            key.tile_128x128 = true;
            key.accum_fp16 = true;
            std::string lbl = std::string("mlx_gemm_") + dc.name + (tb ? "_nt_a16_128x128" : "_nn_a16_128x128");
            test_nir_serialize_and_compile(family, fam_name, lbl.c_str(),
                                           gm_meta_build_mlx_gemm_wmma_nir(&nir_opts, key),
                                           true, a16_isa);
         }
      }
   }
   /* Also verify TN and TT layouts */
   for (int tb = 0; tb <= 1; ++tb) {
      gm_mlx_wmma_nir_key key;
      key.dtype = GM_WMMA_DTYPE_FP16;
      key.trans_a = true;
      key.trans_b = (tb != 0);
      key.aligned_64x64x32 = false;
      std::string lbl = std::string("mlx_gemm_f16_") + (tb ? "tt" : "tn") + "_general";
      test_nir_serialize_and_compile(family, fam_name, lbl.c_str(),
                                     gm_meta_build_mlx_gemm_wmma_nir(&nir_opts, key),
                                     true, "v_wmma_f32_16x16x16_f16");
   }

   test_nir_serialize_and_compile(family, fam_name, "mlfg_wmma_block_f16",
                                  gm_meta_build_mlfg_wmma_block_nir(&nir_opts, false),
                                  true, "v_wmma_f32_16x16x16_f16");
   test_nir_serialize_and_compile(family, fam_name, "mlfg_wmma_block_fp8",
                                  gm_meta_build_mlfg_wmma_block_nir(&nir_opts, true),
                                  true, "v_wmma_f32_16x16x16_f16");
   test_nir_serialize_and_compile(family, fam_name, "spatial_denoise",
                                  gm_meta_build_spatial_denoise_nir(&nir_opts), false, nullptr);
   test_nir_serialize_and_compile(family, fam_name, "temporal_denoise",
                                  gm_meta_build_temporal_denoise_nir(&nir_opts), false, nullptr);
   test_nir_serialize_and_compile(family, fam_name, "mps_conv2d_wmma_f16",
                                  gm_meta_build_mps_conv2d_wmma_nir(&nir_opts, false, 3u),
                                  true, "v_wmma_f32_16x16x16_f16");
   test_nir_serialize_and_compile(family, fam_name, "mps_conv2d_wmma_bf16",
                                  gm_meta_build_mps_conv2d_wmma_nir(&nir_opts, true, 4u),
                                  true, "v_wmma_f32_16x16x16_bf16");
}

void
test_lds_read_b128_coalesce_safety(enum radeon_family family, const char *fam_name)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   CHECK(gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts), "init_gfx12_target");

   auto run_case = [&](const char *label, int mode, bool expect_b128, bool expect_b64) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "%s", label);
      b.shader->info.internal = true;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 4096;
      b.shader->info.num_ssbos = 1;

      struct _nir_vulkan_resource_index_indices idx{};
      nir_def *slot0 = _nir_build_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0), idx);
      nir_def *out_va = nir_load_vulkan_descriptor(&b, 1, 64, slot0);
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base_off = nir_ishl_imm(&b, tid, 4); /* 16B aligned */

      nir_def *sum = nullptr;
      if (mode == 0) {
         /* 16B-aligned load_shared(4,32) -> must emit ds_read_b128 */
         nir_def *v4 = nir_load_shared(&b, 4, 32, base_off, .align_mul = 16);
         sum = nir_iadd(&b, nir_iadd(&b, nir_channel(&b, v4, 0), nir_channel(&b, v4, 1)),
                        nir_iadd(&b, nir_channel(&b, v4, 2), nir_channel(&b, v4, 3)));
      } else if (mode == 1) {
         /* 8B-aligned (align_offset=8) load_shared pair -> must NOT merge to ds_read_b128 */
         nir_def *a = nir_load_shared(&b, 2, 32, nir_iadd_imm(&b, base_off, 8), .align_mul = 16, .align_offset = 8);
         nir_def *c = nir_load_shared(&b, 2, 32, nir_iadd_imm(&b, base_off, 16), .align_mul = 16, .align_offset = 0);
         sum = nir_iadd(&b, nir_iadd(&b, nir_channel(&b, a, 0), nir_channel(&b, a, 1)),
                        nir_iadd(&b, nir_channel(&b, c, 0), nir_channel(&b, c, 1)));
      } else {
         /* Intervening store_shared or barrier between pair -> must NOT merge */
         nir_def *a = nir_load_shared(&b, 2, 32, base_off, .align_mul = 16, .align_offset = 0);
         if (mode == 2) {
            nir_store_shared(&b, nir_imm_int(&b, 7), nir_iadd_imm(&b, base_off, 8), .write_mask = 1, .align_mul = 4);
         } else {
            struct _nir_barrier_indices bi{};
            bi.execution_scope = SCOPE_WORKGROUP;
            bi.memory_scope = SCOPE_WORKGROUP;
            bi.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
            bi.memory_modes = nir_var_mem_shared;
            _nir_build_barrier(&b, bi);
         }
         nir_def *c = nir_load_shared(&b, 2, 32, nir_iadd_imm(&b, base_off, 8), .align_mul = 16, .align_offset = 8);
         sum = nir_iadd(&b, nir_iadd(&b, nir_channel(&b, a, 0), nir_channel(&b, a, 1)),
                        nir_iadd(&b, nir_channel(&b, c, 0), nir_channel(&b, c, 1)));
      }
      nir_store_global(&b, sum, nir_iadd(&b, out_va, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                       .write_mask = 1, .align_mul = 4);

      gm_aco_compute_compile_options copts;
      copts.family = family;
      copts.record_asm = true;
      gm_aco_compiled_shader r = gm_mesa_compile_compute_nir_gfx12(b.shader, &rad_info, copts);
      ralloc_free(b.shader);
      CHECK(r.ok, r.error.c_str());
      const bool has_b128 = r.disasm.find("ds_read_b128") != std::string::npos;
      const bool has_b64 = r.disasm.find("ds_read_b64") != std::string::npos;
      CHECK(has_b128 == expect_b128, label);
      CHECK(has_b64 == expect_b64, label);
      CHECK(r.disasm.find("ds_load_tr") == std::string::npos, "forbidden ds_load_tr emitted!");
      std::printf("  [PASS] [%s] %-36s ds_r128=%d ds_r64=%d\n", fam_name, label, has_b128, has_b64);
      ++g_pass;
   };

   run_case("lds_b128_aligned16", 0, true, false);
   run_case("lds_b128_reject_align8", 1, false, true);
   run_case("lds_b128_reject_store_between", 2, false, true);
   run_case("lds_b128_reject_barrier_between", 3, false, true);
}

} // namespace

int
main(int argc, char **argv)
{
   std::string bc_path = "fixtures/air_m3_ai_wmma_mtl4.bc";
   for (int i = 1; i + 1 < argc; ++i) {
      if (std::strcmp(argv[i], "--bc") == 0)
         bc_path = argv[++i];
   }

   std::vector<uint8_t> bc;
   if (!read_file_bytes(bc_path, bc)) {
      std::fprintf(stderr, "FATAL: failed to read %s\n", bc_path.c_str());
      return 1;
   }

   gm::air::AirModule mod;
   std::string perr;
   if (!gm::air::parse_air_bitcode(bc.data(), bc.size(), mod, perr)) {
      std::fprintf(stderr, "FATAL: parse_air_bitcode failed: %s\n", perr.c_str());
      return 1;
   }
   if (!gm::air::parse_air_metadata(mod, perr)) {
      std::fprintf(stderr, "FATAL: parse_air_metadata failed: %s\n", perr.c_str());
      return 1;
   }

   std::printf("=== M3 AIR -> NIR -> ACO Suite (GFX1200 + GFX1201) ===\n");
   test_air_kernels_for_family(CHIP_GFX1200, "gfx1200", mod, mod.entries);
   test_air_kernels_for_family(CHIP_GFX1201, "gfx1201", mod, mod.entries);

   std::printf("=== M3 Pure nir_builder + nir_serialize Round-Trip Suite ===\n");
   test_class_ab_builders(CHIP_GFX1200, "gfx1200");
   test_class_ab_builders(CHIP_GFX1201, "gfx1201");

   std::printf("=== M3 GFX12 ds_read_b128 Coalescing Safety Suite ===\n");
   test_lds_read_b128_coalesce_safety(CHIP_GFX1200, "gfx1200");
   test_lds_read_b128_coalesce_safety(CHIP_GFX1201, "gfx1201");

   std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
   return (g_fail == 0) ? 0 : 1;
}
