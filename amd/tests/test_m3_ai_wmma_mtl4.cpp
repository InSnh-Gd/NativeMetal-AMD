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
#include "gm_air_mpp.h"
#include "gm_air_to_nir.h"
#include "gm_bitcode_reader.h"
#include "gm_mesa_aco_bridge.h"
#include "gm_nir_meta_compute.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

void test_tensor_ops(int &pass, int &fail); // test_tensor_ops.cpp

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
                   bool enable_wmma_coalesce = true,
                   const uint32_t *local_size = nullptr)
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
   if (local_size) {
      lopts.local_size_override[0] = local_size[0];
      lopts.local_size_override[1] = local_size[1];
      lopts.local_size_override[2] = local_size[2];
   }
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
   run_one("gemm_fp16_sg_loop_kernel", "v_wmma_f32_16x16x16_f16", true, true);
   {
      auto count_substr = [](const std::string &hay, const char *needle) -> size_t {
         size_t cnt = 0, pos = 0;
         const size_t nlen = std::strlen(needle);
         while ((pos = hay.find(needle, pos)) != std::string::npos) {
            ++cnt;
            pos += nlen;
         }
         return cnt;
      };
      /* Loop-accumulated 4-accumulator WMMA GEMM must emit >= 4 v_wmma_f32_16x16x16_f16,
       * ZERO cross-wave s_barrier, and vectorized global_load_b32 with hoisted staging zero-init. */
      const auto *sge = find_entry(entries, "gemm_fp16_sg_loop_kernel");
      CHECK(sge != nullptr, "gemm_fp16_sg_loop_kernel");
      auto sgr = compile_air_kernel(family, mod, *sge, true);
      CHECK(sgr.ok && sgr.wave_size == 32, "gemm_fp16_sg_loop_kernel wave32 ok");
      CHECK(count_substr(sgr.disasm, "v_wmma_f32_16x16x16_f16") >= 4u,
            "gemm_fp16_sg_loop_kernel must emit >= 4 v_wmma_f32_16x16x16_f16");
      CHECK(sgr.disasm.find("s_barrier") == std::string::npos,
            "gemm_fp16_sg_loop_kernel must emit ZERO workgroup s_barrier");
      CHECK(sgr.disasm.find("global_load_b32") != std::string::npos ||
                sgr.disasm.find("global_load_dword") != std::string::npos,
            "gemm_fp16_sg_loop_kernel must use vectorized 32-bit global_load for row-major fp16 tiles");
      CHECK(sgr.disasm.find("global_load_u16") == std::string::npos &&
                sgr.disasm.find("global_load_ushort") == std::string::npos,
            "gemm_fp16_sg_loop_kernel must NOT fall back to scalar 16-bit global_load");
      ++g_pass;

      /* simdgroup_store followed by simdgroup_load must re-zero staging padding quadrants. */
      const auto *stl = find_entry(entries, "simd_matrix_8x8_store_then_load_kernel");
      CHECK(stl != nullptr, "simd_matrix_8x8_store_then_load_kernel");
      auto stlr = compile_air_kernel(family, mod, *stl, true);
      const size_t stl_w128 = count_substr(stlr.disasm, "ds_store_b128") +
                              count_substr(stlr.disasm, "ds_write_b128");
      CHECK(stlr.ok && stlr.wave_size == 32 &&
                count_substr(stlr.disasm, "v_wmma_f32_16x16x16_f16") >= 2u &&
                stl_w128 >= 4u,
            "simd_matrix_8x8_store_then_load_kernel must re-zero staging slot after store");
      ++g_pass;

      /* Real Apple AIR 3-<2 x i64> (bounds, strides, origin) ABI regression check:
       * bounds=<64,8> must NOT shift offsets by +8*64+64 (+576 elements = +1152B/+2304B). */
      const auto *aae = find_entry(entries, "simd_matrix_8x8_apple_abi_kernel");
      CHECK(aae != nullptr, "simd_matrix_8x8_apple_abi_kernel");
      auto aar = compile_air_kernel(family, mod, *aae, true);
      CHECK(aar.ok && aar.wave_size == 32 &&
                aar.disasm.find("v_wmma_f32_16x16x16_f16") != std::string::npos,
            "simd_matrix_8x8_apple_abi_kernel must compile to Wave32 WMMA");
      CHECK(aar.disasm.find("offset:1152") == std::string::npos &&
                aar.disasm.find("offset:2304") == std::string::npos &&
                aar.disasm.find("0x480") == std::string::npos &&
                aar.disasm.find("0x900") == std::string::npos,
            "Apple AIR 3-vec2 bounds=<64,8> must NOT be added as origin offset");
      std::printf("  [PASS] [%s] simd_matrix_8x8_apple_abi_kernel (wave=%u vgpr=%u code_dw=%zu)\n",
                  fam_name, aar.wave_size, aar.config.num_vgprs, aar.code.size());
      ++g_pass;

      /* Negative fail-closed cmat PHI test: non-zero non-cmat value into cmat PHI must fail. */
      const auto *bpe = find_entry(entries, "simd_matrix_8x8_bad_phi_kernel");
      CHECK(bpe != nullptr, "simd_matrix_8x8_bad_phi_kernel");
      auto bpr = compile_air_kernel(family, mod, *bpe, true);
      CHECK(!bpr.ok && bpr.error.find("cmat") != std::string::npos,
            "non-cmat incoming into simdgroup_matrix PHI must fail closed");
      ++g_pass;

      /* Regression: cmat + promoted pure static threadgroup array in same shader
       * must lower explicit shared types before nir_lower_explicit_io without crashing
       * or double-counting LDS when shared-to-subgroup is skipped. */
      const auto *ctge = find_entry(entries, "cmat_with_promoted_tg_kernel");
      CHECK(ctge != nullptr, "cmat_with_promoted_tg_kernel");
      auto ctgr = compile_air_kernel(family, mod, *ctge, true);
      CHECK(ctgr.ok && ctgr.wave_size == 32 && ctgr.config.lds_size == 8320 &&
                ctgr.disasm.find("v_wmma_f32_16x16x16_f16") != std::string::npos,
            "cmat_with_promoted_tg_kernel must compile cleanly to Wave32 WMMA with 8320B LDS");
      setenv("GARNET_NO_SHARED_TO_SUBGROUP", "1", 1);
      auto ctgr_nos2s = compile_air_kernel(family, mod, *ctge, true);
      unsetenv("GARNET_NO_SHARED_TO_SUBGROUP");
      CHECK(ctgr_nos2s.ok && ctgr_nos2s.config.lds_size == 8320,
            "cmat_with_promoted_tg_kernel must not double-count LDS with NO_SHARED_TO_SUBGROUP");
      std::printf("  [PASS] [%s] cmat_with_promoted_tg_kernel (wave=%u vgpr=%u lds=%u code_dw=%zu)\n",
                  fam_name, ctgr.wave_size, ctgr.config.num_vgprs, ctgr.config.lds_size, ctgr.code.size());
      ++g_pass;

      /* P0 #3 regression: mixed f32 + f16 simdgroup_load must zero-fill around f32 load
       * (entry + before f32 load + after f32 load + after store => >= 6 ds_write_b128). */
      const auto *mxe = find_entry(entries, "simd_matrix_8x8_mixed_f32_f16_kernel");
      CHECK(mxe != nullptr, "simd_matrix_8x8_mixed_f32_f16_kernel");
      auto mxr = compile_air_kernel(family, mod, *mxe, true);
      CHECK(mxr.ok && mxr.wave_size == 32 &&
                mxr.disasm.find("v_wmma_f32_16x16x16_f16") != std::string::npos,
            "simd_matrix_8x8_mixed_f32_f16_kernel must compile cleanly to Wave32 WMMA");
      const size_t mx_z128 =
          count_substr(mxr.disasm, "ds_store_b128") + count_substr(mxr.disasm, "ds_write_b128");
      CHECK(mx_z128 >= 6u,
            "mixed f32+f16 simdgroup_load must emit staging zero-fill around f32 load");
      std::printf("  [PASS] [%s] simd_matrix_8x8_mixed_f32_f16_kernel (wave=%u ds_w128=%zu code_dw=%zu)\n",
                  fam_name, mxr.wave_size, mx_z128, mxr.code.size());
      ++g_pass;

      /* P1 #5 regression: unaligned gep i8 and type-punned <2 x half> load on [64 x float]
       * TG arrays must cleanly fall back to raw shared_base without NIR validation failure. */
      const auto *tpe = find_entry(entries, "tg_unaligned_gep_and_punned_load_kernel");
      CHECK(tpe != nullptr, "tg_unaligned_gep_and_punned_load_kernel");
      auto tpr = compile_air_kernel(family, mod, *tpe, true);
      CHECK(tpr.ok && !tpr.code.empty() && tpr.config.lds_size >= 512u,
            "tg_unaligned_gep_and_punned_load_kernel must fall back cleanly to raw LDS");
      std::printf("  [PASS] [%s] tg_unaligned_gep_and_punned_load_kernel (wave=%u lds=%u code_dw=%zu)\n",
                  fam_name, tpr.wave_size, tpr.config.lds_size, tpr.code.size());
      ++g_pass;

      /* Tiled FP32 GEMM (for k = 0..15 over LDS): inner loop must unroll by default,
       * promote As via nir_opt_shared_vars_to_subgroup (DPP row_share / reduced LDS),
       * respect GARNET_NO_SHARED_TO_SUBGROUP=1 and GARNET_NO_LOOP_UNROLL=1 kill-switches,
       * keep default Wave64, and honor GARNET_CS_WAVE_SIZE=32. */
      const auto *ge = find_entry(entries, "gemm_fp32_tiled_kernel");
      CHECK(ge != nullptr, "gemm_fp32_tiled_kernel");
      unsetenv("GARNET_NO_LOOP_UNROLL");
      unsetenv("GARNET_NO_SHARED_TO_SUBGROUP");
      unsetenv("GARNET_CS_WAVE_SIZE");
      auto gr_unroll = compile_air_kernel(family, mod, *ge, true);
      CHECK(gr_unroll.ok && !gr_unroll.code.empty(), "gemm_fp32_tiled_kernel unrolled compile ok");
      CHECK(gr_unroll.wave_size == 64, "gemm_fp32_tiled_kernel default must stay Wave64");
      const size_t fma_unroll =
          count_substr(gr_unroll.disasm, "v_fmac_f32") + count_substr(gr_unroll.disasm, "v_fma_f32");
      const size_t dpp_cnt = count_substr(gr_unroll.disasm, "row_share:") +
                             count_substr(gr_unroll.disasm, "dpp16_ctrl:") +
                             count_substr(gr_unroll.disasm, "dpp8:");
      std::printf("  [INFO] [%s] gemm_fp32_tiled_kernel s2s+unroll (wave=%u vgpr=%u sgpr=%u lds=%u code_dw=%zu fma=%zu dpp=%zu)\n",
                  fam_name, gr_unroll.wave_size, gr_unroll.config.num_vgprs, gr_unroll.config.num_sgprs,
                  gr_unroll.config.lds_size, gr_unroll.code.size(), fma_unroll, dpp_cnt);
      /* k=0 folds 0.0 + a*b to v_mul_f32, leaving 15 FMAs for k=1..15. */
      CHECK(fma_unroll >= 15u, "gemm_fp32_tiled_kernel inner k=0..15 loop must unroll (>=15 FMAs)");
      CHECK(dpp_cnt > 0u && gr_unroll.config.lds_size <= 1024u,
            "gemm_fp32_tiled_kernel must fold As via nir_opt_shared_vars_to_subgroup (DPP + <=1024B LDS)");
      ++g_pass;

      setenv("GARNET_NO_SHARED_TO_SUBGROUP", "1", 1);
      auto gr_nos2s = compile_air_kernel(family, mod, *ge, true);
      unsetenv("GARNET_NO_SHARED_TO_SUBGROUP");
      const size_t dpp_nos2s = count_substr(gr_nos2s.disasm, "row_share:") +
                               count_substr(gr_nos2s.disasm, "dpp16_ctrl:") +
                               count_substr(gr_nos2s.disasm, "dpp8:");
      CHECK(gr_nos2s.ok && gr_nos2s.config.lds_size >= 2048u && dpp_nos2s == 0u,
            "GARNET_NO_SHARED_TO_SUBGROUP=1 must disable shared-to-subgroup folding (lds>=2048, dpp=0)");
      ++g_pass;

      setenv("GARNET_CS_WAVE_SIZE", "32", 1);
      auto gr_w32 = compile_air_kernel(family, mod, *ge, true);
      unsetenv("GARNET_CS_WAVE_SIZE");
      CHECK(gr_w32.ok && gr_w32.wave_size == 32, "GARNET_CS_WAVE_SIZE=32 must select Wave32");
      std::printf("  [PASS] [%s] gemm_fp32_tiled_kernel wave32 override (wave=%u vgpr=%u sgpr=%u code_dw=%zu)\n",
                  fam_name, gr_w32.wave_size, gr_w32.config.num_vgprs, gr_w32.config.num_sgprs,
                  gr_w32.code.size());
      ++g_pass;

      setenv("GARNET_NO_LOOP_UNROLL", "1", 1);
      auto gr_nounroll = compile_air_kernel(family, mod, *ge, true);
      unsetenv("GARNET_NO_LOOP_UNROLL");
      CHECK(gr_nounroll.ok && !gr_nounroll.code.empty(), "GARNET_NO_LOOP_UNROLL=1 compile ok");
      const size_t fma_nounroll =
          count_substr(gr_nounroll.disasm, "v_fmac_f32") + count_substr(gr_nounroll.disasm, "v_fma_f32");
      CHECK(fma_nounroll < 16u, "GARNET_NO_LOOP_UNROLL=1 must keep inner loop un-unrolled");
      std::printf("  [PASS] [%s] gemm_fp32_tiled_kernel no-unroll (wave=%u vgpr=%u sgpr=%u code_dw=%zu fma=%zu)\n",
                  fam_name, gr_nounroll.wave_size, gr_nounroll.config.num_vgprs, gr_nounroll.config.num_sgprs,
                  gr_nounroll.code.size(), fma_nounroll);
      ++g_pass;
   }
   run_one("mtl4_tensor_rw_kernel", nullptr, false);
   run_one("mtl4_tensor_matmul2d_f16_kernel", "v_wmma_f32_16x16x16_f16", true);
   run_one("mtl4_tensor_matmul2d_bf16_kernel", "v_wmma_f32_16x16x16_bf16", true);
   run_one("mtl4_tensor_matmul2d_fp8_kernel", "v_wmma_f32_16x16x16_fp8_fp8", true);
   run_one("mtl4_tensor_matmul2d_i8_kernel", "v_wmma_i32_16x16x16_iu8", true);
   run_one("mtl4_tensor_matmul2d_f16_out16_kernel", "v_wmma_f16_16x16x16_f16", true);
   run_one("mtl4_tensor_matmul2d_bf16_out16_kernel", "v_wmma_bf16_16x16x16_bf16", true);
   run_one("mtl4_tensor_matmul2d_f16_nt_kernel", "v_wmma_f32_16x16x16_f16", true);
   run_one("mtl4_tensor_matmul2d_f16_tn_kernel", "v_wmma_f32_16x16x16_f16", true);
   run_one("mtl4_tensor_matmul2d_f16_tt_accum_kernel", "v_wmma_f32_16x16x16_f16", true);
   run_one("mtl4_tensor_matmul2d_fp8_e5m2_kernel", "v_wmma_f32_16x16x16_bf8_bf8", true);
   run_one("mtl4_tensor_matmul2d_u8_i8_i32_kernel", "v_wmma_i32_16x16x16_iu8", true);
   for (const char *bad_mm : {"mtl4_tensor_matmul2d_bad_i4_kernel",
                              "mtl4_tensor_matmul2d_bad_f32_kernel"}) {
      const auto *be = find_entry(entries, bad_mm);
      CHECK(be != nullptr, bad_mm);
      auto br = compile_air_kernel(family, mod, *be, true);
      CHECK(!br.ok && br.error.find("UNSUPPORTED(tensor_matmul2d") != std::string::npos,
            "unsupported tensor_matmul2d dtype must fail closed");
      ++g_pass;
   }
   {
      const auto *ne = find_entry(entries, "mtl4_nested_mpp_side_effects_kernel");
      CHECK(ne != nullptr, "mtl4_nested_mpp_side_effects_kernel");
      struct radeon_info n_rad = {};
      nir_shader_compiler_options n_nopts = {};
      CHECK(gm_mesa_init_gfx12_target(family, &n_rad, &n_nopts), "init_gfx12_target nested MPP");
      gm::air::GmAirCompilerOptions n_copts;
      n_copts.nir_options = &n_nopts;
      gm::air::GmAirLoweringOptions n_lopts;
      auto n_low = gm::air::lower_air_to_nir(n_copts, mod, *ne, n_lopts);
      CHECK(n_low.status == gm::air::GM_AIR_OK && n_low.nir != nullptr,
            "nested MPP AIR -> NIR lowering must succeed");
      gm_mesa_cleanup_air_nir(n_low.nir);
      unsigned nir_barriers = 0u;
      nir_foreach_function_impl (impl, n_low.nir) {
         nir_foreach_block (blk, impl) {
            nir_foreach_instr (ins, blk) {
               if (ins->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(ins)->intrinsic == nir_intrinsic_barrier) {
                  ++nir_barriers;
               }
            }
         }
      }
      CHECK(nir_barriers >= 2u, "nested MPP must preserve both explicit air.wg.barrier ops in NIR");
      gm_aco_compute_compile_options n_aopts;
      n_aopts.family = family;
      n_aopts.requires_simdgroup_32 = n_low.meta.requires_simdgroup_32;
      n_aopts.record_asm = true;
      auto nr = gm_mesa_compile_compute_nir_gfx12(n_low.nir, &n_rad, n_aopts);
      ralloc_free(n_low.nir);
      if (!nr.ok) {
         std::fprintf(stderr, "FAIL [%s mtl4_nested_mpp_side_effects_kernel]: %s\n",
                      fam_name, nr.error.c_str());
         ++g_fail;
      } else {
         CHECK(nr.wave_size == 32, "nested MPP must stay Wave32");
         CHECK(nr.disasm.find("v_wmma_f32_16x16x16_f16") != std::string::npos,
               "nested MPP must preserve WMMA op");
         CHECK(nr.disasm.find("s_barrier") != std::string::npos ||
               nr.disasm.find("s_wait_") != std::string::npos ||
               nr.disasm.find("global_inv") != std::string::npos ||
               nr.disasm.find("global_wb") != std::string::npos,
               "nested MPP must preserve barrier/memory ordering in GFX12 ISA");
         CHECK(nr.disasm.find("s_cbranch") != std::string::npos,
               "nested MPP must preserve control-flow branch");
         size_t gstores = 0, pos = 0;
         while ((pos = nr.disasm.find("global_store_", pos)) != std::string::npos) {
            ++gstores;
            pos += 13;
         }
         CHECK(gstores >= 2u, "nested MPP must preserve pre/post device writes");
         std::printf("  [PASS] [%s] mtl4_nested_mpp_side_effects_kernel (nir_bar=%u gstores=%zu code_dw=%zu)\n",
                     fam_name, nir_barriers, gstores, nr.code.size());
         ++g_pass;
      }
   }
   const auto *matrix = find_entry(entries, "mtl4_tensor_matmul2d_f16_kernel");
   CHECK(matrix && matrix->inputs.size() == 3, "matrix descriptor fixture");
   const uint32_t short_group[] = {16, 1, 1};
   auto rejected = compile_air_kernel(family, mod, *matrix, true, short_group);
   CHECK(!rejected.ok && rejected.error.find("Wave32") != std::string::npos,
         "reject incomplete matrix wave");
   ++g_pass;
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
   CHECK(r_deser.config.scratch_bytes_per_wave == 0u, "unexpected scratch memory in pure-native meta shader!");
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
   /* Also verify TN and TT layouts across all supported dtypes (AI-004) */
   for (const auto &dc : kDTypes) {
      for (int tb = 0; tb <= 1; ++tb) {
         gm_mlx_wmma_nir_key key;
         key.dtype = dc.dt;
         key.trans_a = true;
         key.trans_b = (tb != 0);
         key.aligned_64x64x32 = false;
         std::string lbl = std::string("mlx_gemm_") + dc.name + (tb ? "_tt" : "_tn") + "_general";
         test_nir_serialize_and_compile(family, fam_name, lbl.c_str(),
                                        gm_meta_build_mlx_gemm_wmma_nir(&nir_opts, key),
                                        true, dc.isa);
      }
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
test_wmma_coalesce_switch()
{
   radeon_info info{};
   nir_shader_compiler_options opts{};
   CHECK(gm_mesa_init_gfx12_target(CHIP_GFX1200, &info, &opts), "init_gfx12_target");

   auto folds_negation = [&](bool enabled) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "wmma_switch");
      b.shader->info.shared_size = 64;
      nir_def *a = nir_load_shared(&b, 8, 16, nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *acc = nir_load_shared(&b, 8, 32, nir_imm_int(&b, 32), .align_mul = 16);
      nir_def *result = nir_cmat_muladd_amd(&b, a, a, nir_fneg(&b, acc),
                                             .src_base_type = GLSL_TYPE_FLOAT16,
                                             .src_base_type2 = GLSL_TYPE_FLOAT16);
      nir_store_shared(&b, result, nir_imm_int(&b, 32), .write_mask = 0xff, .align_mul = 16);
      gm_mesa_opt_wmma_coalesce(b.shader, info.gfx_level, enabled);
      auto *muladd = nir_instr_as_intrinsic(nir_def_instr(result));
      bool folded = (nir_intrinsic_neg_lo_amd(muladd) & (1u << 2)) != 0;
      ralloc_free(b.shader);
      return folded;
   };

   const char *name = "GARNET_NO_SIMD_WMMA";
   const char *prev = std::getenv(name);
   const std::string saved = prev ? prev : "";
   const bool was_set = prev != nullptr;
   unsetenv(name);
   const bool default_on = folds_negation(true);
   setenv(name, "1", 1);
   const bool disabled = folds_negation(true);
   setenv(name, "0", 1);
   const bool reenabled = folds_negation(true);
   const bool explicitly_disabled = folds_negation(false);
   if (was_set)
      setenv(name, saved.c_str(), 1);
   else
      unsetenv(name);

   CHECK(default_on && reenabled, "WMMA accumulator negation not folded");
   CHECK(!disabled, "GARNET_NO_SIMD_WMMA=1 ignored");
   CHECK(!explicitly_disabled, "explicit coalescing opt-out ignored");
   std::puts("  [PASS] WMMA accumulator negation respects environment and compile options");
   ++g_pass;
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

namespace {

struct NirStats {
   unsigned load_global = 0;
   unsigned store_global = 0;
   unsigned ifs = 0;
};

unsigned
count_cf_ifs(const struct exec_list *list)
{
   unsigned n = 0u;
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         ++n;
         n += count_cf_ifs(&nif->then_list);
         n += count_cf_ifs(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_cf_ifs(&loop->body);
      }
   }
   return n;
}

NirStats
nir_stats(const nir_shader *nir)
{
   NirStats s;
   nir_foreach_function_impl (impl, nir) {
      s.ifs += count_cf_ifs(&impl->body);
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const auto *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global)
               ++s.load_global;
            else if (intr->intrinsic == nir_intrinsic_store_global)
               ++s.store_global;
         }
      }
   }
   return s;
}

bool
load_air_fixture(const char *path, gm::air::AirModule &mod, std::string &err)
{
   std::vector<uint8_t> bytes;
   if (!read_file_bytes(path, bytes))
      return false;
   return gm::air::parse_air_bitcode(bytes.data(), bytes.size(), mod, err) &&
          gm::air::parse_air_metadata(mod, err);
}

} // namespace

static void
test_tensor_abi()
{
   using namespace gm::air;
   std::puts("=== Native AIR Tensor ABI Classification + Descriptor Lowering ===");

   CHECK(kGmAirTensorDescBytes == 272u, "descriptor size");
   CHECK(kGmAirTensorDescAddressOffset == 0u, "descriptor address offset");
   CHECK(kGmAirTensorDescExtentsOffset == 8u, "descriptor extents offset");
   CHECK(kGmAirTensorDescByteStridesOffset == 136u, "descriptor byte_strides offset");
   CHECK(kGmAirTensorDescRankOffset == 264u, "descriptor rank offset");
   CHECK(kGmAirTensorDescElementBytesOffset == 268u, "descriptor element_bytes offset");
   CHECK(kGmAirTensorDescMaxRank == 16u, "descriptor max rank");

   {
      const uint64_t ext3[3] = {2u, 3u, 4u};
      const uint64_t str3[3] = {32u, 8u, 4u};
      const int32_t coord3[3] = {1, 2, 1};
      uint64_t off = 0u;
      CHECK(gm_air_tensor_element_byte_offset(3u, ext3, str3, coord3, off) && off == 52u,
            "3D reversed-axis byte offset");
      const int32_t neg[3] = {-1, 0, 0};
      CHECK(!gm_air_tensor_element_byte_offset(3u, ext3, str3, neg, off),
            "negative coordinate must fail");
      const int32_t oob[3] = {4, 0, 0};
      CHECK(!gm_air_tensor_element_byte_offset(3u, ext3, str3, oob, off),
            "coordinate equal to extent must fail");
      const int32_t edge[3] = {3, 2, 1};
      CHECK(gm_air_tensor_element_byte_offset(3u, ext3, str3, edge, off) && off == 60u,
            "last in-bounds coordinate");
   }
   {
      const uint64_t ext4[4] = {2u, 3u, 4u, 5u};
      const uint64_t str4[4] = {120u, 40u, 10u, 2u};
      const int32_t coord4[4] = {4, 3, 2, 1};
      uint64_t off = 0u;
      CHECK(gm_air_tensor_element_byte_offset(4u, ext4, str4, coord4, off) && off == 238u,
            "4D reversed-axis half offset");
   }
   {
      const uint64_t ext2[2] = {3u, 3u};
      const uint64_t str2[2] = {UINT64_MAX, 1u};
      const int32_t coord2[2] = {2, 1};
      uint64_t off = 0u;
      CHECK(!gm_air_tensor_element_byte_offset(2u, ext2, str2, coord2, off),
            "byte offset overflow must fail");
   }

   struct ExpectedSlot {
      uint32_t metal_index;
      uint32_t kind;
      uint32_t rank;
      uint32_t element_bytes;
   };
   struct PositiveCase {
      const char *path;
      const char *entry;
      const ExpectedSlot *slots;
      size_t count;
      unsigned min_loads;
      unsigned min_stores;
   };
   const ExpectedSlot read3d[] = {{0u, GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272, 3u, 4u}};
   const ExpectedSlot write2d[] = {{4u, GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272, 2u, 4u}};
   const ExpectedSlot copy2d[] = {{3u, GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272, 2u, 4u},
                                  {1u, GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272, 2u, 4u}};
   const ExpectedSlot strided[] = {{0u, GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272, 1u, 4u},
                                   {1u, GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272, 2u, 4u},
                                   {2u, GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272, 4u, 2u}};
   const PositiveCase cases[] = {
      {"fixtures/air_tensor_read_3d.bc", "read_3d", read3d, 1u, 10u, 0u},
      {"fixtures/air_tensor_write_2d.bc", "write_2d", write2d, 1u, 7u, 1u},
      {"fixtures/air_tensor_copy_2d.bc", "copy_2d", copy2d, 2u, 14u, 1u},
      {"fixtures/air_tensor_strided.bc", "tensor_1d_4d_slice", strided, 3u, 23u, 0u},
   };

   for (const auto &tc : cases) {
      AirModule mod;
      std::string err;
      if (!load_air_fixture(tc.path, mod, err)) {
         std::fprintf(stderr, "FAIL: load %s: %s\n", tc.path, err.c_str());
         ++g_fail;
         continue;
      }
      const AirEntryPointMeta *e = find_entry(mod.entries, tc.entry);
      CHECK(e != nullptr, tc.entry);
      std::vector<GmAirTensorSlotInfo> slots;
      if (!classify_entry_tensor_slots(mod, *e, slots, &err)) {
         std::fprintf(stderr, "FAIL: classify %s: %s\n", tc.entry, err.c_str());
         ++g_fail;
         continue;
      }
      CHECK(slots.size() == tc.count, "unexpected tensor slot count");
      if (tc.slots == read3d) {
         AirEntryPointMeta mixed = *e;
         CHECK(mixed.inputs.size() == 3 && mixed.inputs[0].kind == AirArgKind::Tensor &&
               mixed.inputs[1].kind == AirArgKind::Buffer, "read_3d argument layout");
         AirArgMeta resource = mixed.inputs[1];
         resource.kind = AirArgKind::Texture;
         resource.arg_index = 3;
         mixed.inputs.push_back(resource);
         resource.kind = AirArgKind::Sampler;
         resource.arg_index = 4;
         mixed.inputs.push_back(resource);
         std::vector<GmAirTensorSlotInfo> classified;
         auto valid = [&]() { return classify_entry_tensor_slots(mod, mixed, classified, &err); };
         CHECK(valid(), "buffer, texture and sampler may share an index");
         mixed.inputs[3].location_index = 63;
         mixed.inputs[4].location_index = 0;
         CHECK(valid(), "high texture index and sampler at tensor index");
         mixed.inputs[0].location_index = 1;
         CHECK(!valid(), "tensor overlaps a buffer");
         mixed.inputs[0].location_index = 30;
         CHECK(valid(), "last usable tensor index");
         mixed.inputs[1].array_length = 30;
         CHECK(!valid(), "tensor overlaps the last element of a buffer array");
         mixed.inputs[0].location_index = 0;
         CHECK(valid(), "adjacent buffer array ends at slot 30");
         mixed.inputs[1].array_length = UINT32_MAX;
         CHECK(!valid(), "overflowing buffer array length");
         mixed.inputs[1].array_length = 1;
         mixed.inputs[0].location_index = 31;
         CHECK(!valid(), "tensor overlaps the internal VA table");
      }
      for (size_t i = 0; i < tc.count; ++i) {
         CHECK(slots[i].metal_index == tc.slots[i].metal_index, "metal_index mismatch");
         CHECK(slots[i].kind == tc.slots[i].kind, "tensor slot kind mismatch");
         CHECK(slots[i].rank == tc.slots[i].rank, "tensor rank mismatch");
         CHECK(slots[i].element_bytes == tc.slots[i].element_bytes, "tensor element bytes mismatch");
         CHECK(slots[i].element_type == (tc.slots[i].element_bytes == 2u ? GM_AIR_FC_HALF : GM_AIR_FC_FLOAT),
               "tensor scalar type mismatch");
      }

      NirStats last_stats{};
      for (auto family : {CHIP_GFX1200, CHIP_GFX1201}) {
         struct radeon_info rad_info = {};
         nir_shader_compiler_options nir_opts = {};
         CHECK(gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts), "init target");
         GmAirCompilerOptions copts;
         copts.nir_options = &nir_opts;
         GmAirLoweringOptions lopts;
         lopts.local_size_override[0] = 64u;
         lopts.local_size_override[1] = 1u;
         lopts.local_size_override[2] = 1u;
         GmAirNirOutput lowered = lower_air_to_nir(copts, mod, *e, lopts);
         if (lowered.status != GM_AIR_OK || !lowered.nir) {
            std::fprintf(stderr, "FAIL: lower %s: %s\n", tc.entry, lowered.error_detail.c_str());
            ++g_fail;
            continue;
         }
         for (const auto &slot : slots) {
            const auto &bindings = lowered.meta.bindings;
            auto reflected = std::find_if(bindings.begin(), bindings.end(), [&](const auto &binding) {
               return binding.kind == GM_AIR_BIND_BUFFER_DEVICE && binding.metal_index == slot.metal_index;
            });
            CHECK(reflected != bindings.end(), "missing tensor reflection");
            CHECK(reflected->tensor_kind == slot.kind && reflected->tensor_rank == slot.rank &&
                  reflected->tensor_element_type == slot.element_type &&
                  reflected->tensor_element_bytes == slot.element_bytes &&
                  reflected->buffer_size == kGmAirTensorDescBytes, "wrong descriptor reflection");
         }
         const NirStats st = nir_stats(lowered.nir);
         last_stats = st;
         CHECK(st.load_global >= tc.min_loads, "descriptor global loads missing");
         CHECK(st.store_global >= tc.min_stores, "guarded global store missing");
         CHECK(st.ifs >= 1u, "bounds/descriptor guard branch missing");
         ralloc_free(lowered.nir);
      }

      const uint32_t local_size[3] = {64u, 1u, 1u};
      gm_aco_compiled_shader r0 = compile_air_kernel(CHIP_GFX1200, mod, *e, true, local_size);
      gm_aco_compiled_shader r1 = compile_air_kernel(CHIP_GFX1201, mod, *e, true, local_size);
      if (!r0.ok || !r1.ok) {
         std::fprintf(stderr, "FAIL: compile %s: %s %s\n", tc.entry, r0.error.c_str(), r1.error.c_str());
         ++g_fail;
         continue;
      }
      CHECK(!r0.code.empty() && !r1.code.empty(), "empty ISA");
      std::printf("  [PASS] %-22s slots=%zu gfx1200+gfx1201 load_global=%u\n",
                  tc.entry, slots.size(), last_stats.load_global);
      ++g_pass;
   }

   const char *neg_path = "fixtures/air_tensor_negative.bc";
   AirModule neg;
   std::string neg_err;
   if (!load_air_fixture(neg_path, neg, neg_err)) {
      std::fprintf(stderr, "FAIL: load %s: %s\n", neg_path, neg_err.c_str());
      ++g_fail;
      return;
   }

   auto expect_classify_fail = [&](const char *name, const char *needle) {
      const AirEntryPointMeta *e = find_entry(neg.entries, name);
      CHECK(e != nullptr, name);
      std::vector<GmAirTensorSlotInfo> slots;
      std::string err;
      const bool ok = classify_entry_tensor_slots(neg, *e, slots, &err);
      if (ok || err.find(needle) == std::string::npos) {
         std::fprintf(stderr, "FAIL: %s classify expected '%s', got ok=%d err='%s'\n",
                      name, needle, ok ? 1 : 0, err.c_str());
         ++g_fail;
         return;
      }
      std::printf("  [PASS] %-22s classify rejected (%s)\n", name, needle);
      ++g_pass;
   };
   auto expect_lower_fail = [&](const char *name, const char *needle) {
      const AirEntryPointMeta *e = find_entry(neg.entries, name);
      CHECK(e != nullptr, name);
      struct radeon_info rad_info = {};
      nir_shader_compiler_options nir_opts = {};
      if (!gm_mesa_init_gfx12_target(CHIP_GFX1200, &rad_info, &nir_opts)) {
         ++g_fail;
         return;
      }
      GmAirCompilerOptions copts;
      copts.nir_options = &nir_opts;
      GmAirLoweringOptions lopts;
      GmAirNirOutput out = lower_air_to_nir(copts, neg, *e, lopts);
      if (out.status == GM_AIR_OK || out.error_detail.find(needle) == std::string::npos) {
         std::fprintf(stderr, "FAIL: %s lower expected '%s', got status=%d err='%s'\n",
                      name, needle, static_cast<int>(out.status), out.error_detail.c_str());
         if (out.nir)
            ralloc_free(out.nir);
         ++g_fail;
         return;
      }
      if (out.nir)
         ralloc_free(out.nir);
      std::printf("  [PASS] %-22s lowering rejected (%s)\n", name, needle);
      ++g_pass;
   };

   expect_lower_fail("local_wrapper_desc", "local tensor wrapper");
   {
      // Outside a whole-kernel product, a wrapper on the stack holds the same descriptor.
      const AirEntryPointMeta *e = find_entry(neg.entries, "wrapped_and_direct");
      CHECK(e != nullptr, "wrapped_and_direct");
      std::vector<GmAirTensorSlotInfo> slots;
      CHECK(classify_entry_tensor_slots(neg, *e, slots, nullptr) && slots.size() == 1u &&
            slots[0].kind == GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272, "wrapped tensor keeps its descriptor");
   }
   expect_lower_fail("buffer_as_descriptor", "not a 272-byte GPU descriptor");
   expect_lower_fail("dynamic_rank", "rank");
   expect_lower_fail("rank_mismatch", "rank mismatch");
   expect_lower_fail("local_wrapper_rank", "local tensor wrapper");
   expect_classify_fail("bad_address_space", "device address space 1");
   expect_lower_fail("packed_tensor", "element type mismatch");
}

void test_mpp(const char *path, bool fixture)
{
   using namespace gm::air;
   std::vector<uint8_t> bytes;
   AirModule mod;
   std::string err;
   CHECK(read_file_bytes(path, bytes), path);
   CHECK(parse_air_bitcode(bytes.data(), bytes.size(), mod, err) && parse_air_metadata(mod, err), err.c_str());
   CHECK(mod.entries.size() == 1, "expected one MPP kernel");
   auto &e = mod.entries[0];
   MppMatmul plan;
   CHECK(match_mpp_matmul(mod, e, plan), "unrecognized MPP kernel");
   {
      std::vector<GmAirTensorSlotInfo> slots;
      std::string cerr;
      CHECK(classify_entry_tensor_slots(mod, e, slots, &cerr), cerr.c_str());
      CHECK(slots.size() == 3u, "MPP expected 3 tensor slots");
      const uint32_t in_bytes = plan.dtype_tag <= 1u ? 2u : 1u;
      const uint32_t out_bytes = (plan.dtype_tag >= 2u || plan.output_fp32) ? 4u : 2u;
      for (size_t i = 0; i < 3u; ++i) {
         CHECK(slots[i].metal_index == i, "MPP metal_index");
         CHECK(slots[i].kind == GM_AIR_TENSOR_SLOT_DATA_VA, "MPP tensor slot must be data VA");
         CHECK(slots[i].rank == 2u, "MPP tensor rank");
         const uint32_t inputs[] = {GM_AIR_FC_HALF, GM_AIR_FC_BFLOAT, GM_AIR_FC_INT8, GM_AIR_FC_UINT8};
         CHECK(plan.dtype_tag < 4u, "unsupported MPP dtype");
         const uint32_t output_type = plan.dtype_tag >= 2u ? GM_AIR_FC_INT32 :
                                      plan.output_fp32 ? GM_AIR_FC_FLOAT : inputs[plan.dtype_tag];
         CHECK(slots[i].element_type == (i == 2u ? output_type : inputs[plan.dtype_tag]),
               "MPP tensor scalar type");
         CHECK(slots[i].element_bytes == (i < 2u ? in_bytes : out_bytes),
               "MPP tensor element bytes");
      }
   }
   if (fixture)
      CHECK(plan.tile_m == 128 && plan.tile_n == 64 && plan.simdgroups == 4 && plan.dtype_tag == 0 && plan.output_fp32,
            "wrong rectangular tile or dtype");

   gm_mlx_wmma_nir_key key{};
   key.dtype = static_cast<gm_wmma_gemm_dtype>(plan.dtype_tag);
   key.output_fp32 = plan.output_fp32;
   for (auto family : {CHIP_GFX1200, CHIP_GFX1201}) {
      auto r = gm_meta_compile_mlx_gemm_wmma(family, key);
      CHECK(r.ok, r.error.c_str());
      const char *isa = plan.dtype_tag == 0 ? "v_wmma_f32_16x16x16_f16" :
                        plan.dtype_tag == 1 ? "v_wmma_f32_16x16x16_bf16" : "v_wmma_i32_16x16x16_iu8";
      CHECK(r.wave_size == 32 && r.disasm.find(isa) != std::string::npos, "MPP WMMA ISA mismatch");
   }
   std::printf("MPP %ux%u groups=%u dtype=%u fp32=%u gfx1200+gfx1201 PASS\n",
               plan.tile_m, plan.tile_n, plan.simdgroups, plan.dtype_tag, unsigned(plan.output_fp32));
   ++g_pass;
   if (!fixture) return;

   auto &init = mod.constants[mod.values[mod.globals[0].init_val_id - 1].index];
   const auto mode = init.elems.back();
   init.elems.back() = init.elems[0];
   CHECK(!match_mpp_matmul(mod, e, plan), "unsupported descriptor mode");
   init.elems.back() = mode;
   e.inputs[1].location_index = 0;
   CHECK(!match_mpp_matmul(mod, e, plan), "aliased bindings");
   e.inputs[1].location_index = 1;
   /* AI-005: Verify non-zero transpose/accumulate/relaxed flags are rejected */
   for (size_t fi = 2; fi < init.elems.size(); ++fi) {
      const auto saved_f = init.elems[fi];
      init.elems[fi] = init.elems[0];
      CHECK(!match_mpp_matmul(mod, e, plan), "non-zero descriptor flag must fail closed");
      init.elems[fi] = saved_f;
   }
   /* AI-005: Verify multi-block CFG is rejected */
   {
      auto &fn_obj = mod.functions[mod.values[e.func_val_id].index];
      fn_obj.blocks.emplace_back();
      CHECK(!match_mpp_matmul(mod, e, plan), "multi-block CFG must fail closed");
      fn_obj.blocks.pop_back();
   }
   /* AI-005: Verify pre-call barrier is rejected */
   {
      auto &fn_obj = mod.functions[mod.values[e.func_val_id].index];
      auto &insts_ref = fn_obj.blocks[0].insts;
      gm::air::AirFunction bar_fn;
      bar_fn.name = "air.wg.barrier";
      bar_fn.is_declaration = true;
      const uint32_t bar_idx = static_cast<uint32_t>(mod.functions.size());
      mod.functions.push_back(bar_fn);
      const uint32_t bar_vid = static_cast<uint32_t>(mod.values.size());
      gm::air::AirValueRef vr;
      vr.kind = gm::air::ValueKind::Function;
      vr.index = bar_idx;
      mod.values.push_back(vr);
      gm::air::AirInst bcall;
      bcall.kind = gm::air::InstKind::Call;
      bcall.callee_val_id = bar_vid;
      insts_ref.insert(insts_ref.begin(), bcall);
      CHECK(!match_mpp_matmul(mod, e, plan), "barrier before MPP must fail closed");
      insts_ref.erase(insts_ref.begin());
      mod.values.pop_back();
      mod.functions.pop_back();
   }
   auto &insts = mod.functions[mod.values[e.func_val_id].index].blocks[0].insts;
   auto &call = insts[insts.size() - 2];
   const auto saved = call.operands;
   call.operands[2] = call.operands[7];
   CHECK(!match_mpp_matmul(mod, e, plan), "dynamic flags");
   call.operands = saved;
   call.operands[3] = call.operands[1];
   CHECK(!match_mpp_matmul(mod, e, plan), "wrong local tensor");
   call.operands = saved;
   for (auto &inst : insts) {
      if (inst.kind != InstKind::Store) continue;
      auto value = inst.operands[1];
      inst.operands[1] = e.func_val_id;
      CHECK(!match_mpp_matmul(mod, e, plan), "incorrect slice offset");
      inst.operands[1] = value;
      auto extra = inst;
      insts.insert(insts.end() - 1, extra);
      CHECK(!match_mpp_matmul(mod, e, plan), "extra store after matmul");
      insts.erase(insts.end() - 2);
      insts.insert(insts.begin(), extra);
      CHECK(!match_mpp_matmul(mod, e, plan), "extra store before matmul");
      return;
   }
   CHECK(false, "missing wrapper stores");
}

} // namespace

int
main(int argc, char **argv)
{
   if (argc > 2 && std::strcmp(argv[1], "--mpp") == 0) {
      for (int i = 2; i < argc; ++i) test_mpp(argv[i], false);
      return g_fail ? 1 : 0;
   }
   test_mpp("fixtures/air_mpp_matmul.bc", true);
   test_tensor_abi();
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
   test_wmma_coalesce_switch();
   test_lds_read_b128_coalesce_safety(CHIP_GFX1200, "gfx1200");
   test_lds_read_b128_coalesce_safety(CHIP_GFX1201, "gfx1201");

   std::printf("=== Tensor views and matmul2d, host reference ===\n");
   test_tensor_ops(g_pass, g_fail);

   std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
   return (g_fail == 0) ? 0 : 1;
}
