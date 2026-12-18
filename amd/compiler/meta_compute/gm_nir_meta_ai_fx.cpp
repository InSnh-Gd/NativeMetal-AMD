// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
#include "gm_nir_meta_internal.h"

using namespace gm::meta_detail;

nir_shader *
gm_meta_build_mlx_gemm_wmma_nir(const nir_shader_compiler_options *nir_opts,
                                const gm_mlx_wmma_nir_key &key)
{
   if (!nir_opts)
      return nullptr;

   enum glsl_base_type ab_elem = GLSL_TYPE_FLOAT16;
   enum glsl_base_type acc_elem = GLSL_TYPE_FLOAT;
   unsigned ab_eb = 2u;
   unsigned out_eb = 2u;
   unsigned signed_mask = 0u;
   switch (key.dtype) {
   case GM_WMMA_DTYPE_FP16:
      ab_elem = GLSL_TYPE_FLOAT16; acc_elem = GLSL_TYPE_FLOAT; ab_eb = 2u;
      out_eb = key.output_fp32 ? 4u : 2u;
      break;
   case GM_WMMA_DTYPE_BF16:
      ab_elem = GLSL_TYPE_BFLOAT16; acc_elem = GLSL_TYPE_FLOAT; ab_eb = 2u;
      out_eb = key.output_fp32 ? 4u : 2u;
      break;
   case GM_WMMA_DTYPE_INT8:
      ab_elem = GLSL_TYPE_INT8; acc_elem = GLSL_TYPE_INT; ab_eb = 1u; out_eb = 4u;
      signed_mask = NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED | NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED;
      break;
   case GM_WMMA_DTYPE_UINT8:
      ab_elem = GLSL_TYPE_UINT8; acc_elem = GLSL_TYPE_UINT; ab_eb = 1u; out_eb = 4u;
      break;
   case GM_WMMA_DTYPE_FP8_E4M3:
      ab_elem = GLSL_TYPE_FLOAT_E4M3FN; acc_elem = GLSL_TYPE_FLOAT; ab_eb = 1u;
      out_eb = key.output_fp32 ? 4u : 2u;
      break;
   case GM_WMMA_DTYPE_FP8_E5M2:
      ab_elem = GLSL_TYPE_FLOAT_E5M2; acc_elem = GLSL_TYPE_FLOAT; ab_eb = 1u;
      out_eb = key.output_fp32 ? 4u : 2u;
      break;
   }
   const bool use_acc16 = key.accum_fp16 && !key.output_fp32 && !key.has_bias && !key.apply_relu &&
                          (key.dtype == GM_WMMA_DTYPE_FP16 || key.dtype == GM_WMMA_DTYPE_BF16);
   if (use_acc16)
      acc_elem = ab_elem;
   const unsigned ab_bits = ab_eb * 8u;
   const unsigned acc_bits = use_acc16 ? 16u : 32u;

   /* High-throughput 128x128 8-wave (256-thread) double-buffered GFX12 WMMA fast path:
    * - 2D L2/MALL Serpentine Group-M=4 workgroup swizzling across all dtypes to eliminate
    *   32 MiB Infinity Cache thrashing at 4096^3 (measured 2.38x jump: 18.59 -> 44.58 TFLOP/s).
    * - 16-bit (FP16/BF16, NT & NN) and 8-bit integer (INT8/UINT8, NT): BK=128B double-buffered
    *   shA[2][128][128B] + shB[2][128][128B] = 65536 B exact (== kGfx12MaxComputeLdsBytes),
    *   full 128B contiguous global loads per 8 lanes (1 full MALL/L2 line), zero-bank-conflict
    *   16B-aligned XOR-8 swizzle (c16_swiz = c16 ^ (r & 7)) enabling native ds_store_b128 +
    *   conflict-free ds_read_b64 (Mesa splits >64-bit LDS loads to b64 for bank-port throughput),
    *   and interleaved kk-step WMMA scheduling.
    *   For 16-bit NN (!trans_b), waves cooperatively hardware-transpose B via global_load_tr_b128
    *   into double-buffered shB so all 4 row-groups share B with zero redundant global traffic.
    * - FP8 & 8-bit NN: keep bank-conflict-free 72B rows (36 KiB NT / 18 KiB NN) with nir_cmat_load.
    * - Bottom-tested loop avoids ACO header phi duplication; exact K%32 tail slab handles any
    *   K not divisible by BK with zero hot-loop overhead; epilogue reuses shA + 16B stores. */
   if (key.tile_128x128 && key.aligned_64x64x32 && !key.trans_a) {
      const bool is_int8_family = (key.dtype == GM_WMMA_DTYPE_INT8 || key.dtype == GM_WMMA_DTYPE_UINT8);
      const bool use_xor128_lds = (ab_eb == 2u) || (is_int8_family && key.trans_b);
      const bool stage_b_lds = key.trans_b || (use_xor128_lds && ab_eb == 2u);
      const bool stage_b_tr_nn = stage_b_lds && !key.trans_b;
      const uint32_t kBkBytes = use_xor128_lds ? 128u : 64u;
      const uint32_t kBkElems = kBkBytes / ab_eb; /* 64 (2B), 128 (1B xor128), or 64 (1B 72B) */
      const uint32_t kBkSteps = kBkElems / 16u;   /* 4 (2B), 8 (1B xor128), or 4 (1B 72B) */
      const uint32_t kLdsARowBytes = use_xor128_lds ? 128u : 72u;
      const uint32_t kLdsStoreAlign = use_xor128_lds ? 16u : 8u;
      const uint32_t kLdsAStrideElems = kLdsARowBytes / ab_eb;
      const uint32_t kLdsAPlaneBytes = 128u * kLdsARowBytes; /* 16384 B (XOR128) or 9216 B (72B) */
      const uint32_t kShBBase = 2u * kLdsAPlaneBytes;        /* 32768 B (XOR128) or 18432 B (72B) */
      const uint32_t kTotalLds = stage_b_lds ? (4u * kLdsAPlaneBytes) : kShBBase; /* <= 65536 B */
      const uint32_t kRowChunks16 = kBkBytes / 16u;          /* 8 (XOR128) or 4 (72B) */
      const uint32_t kRowChunksLog2 = (kRowChunks16 == 8u) ? 3u : 2u;
      const uint32_t kLdsIters = (128u * kRowChunks16) / 256u; /* 4 (XOR128) or 2 (72B) */

      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                     "gm_meta_mlx_gemm_wmma_128x128");
      b.shader->info.internal = true;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.min_subgroup_size = 32;
      b.shader->info.max_subgroup_size = 32;
      b.shader->info.api_subgroup_size = 32;
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.shared_size = kTotalLds;
      b.shader->info.num_ssbos = key.has_bias ? 5 : 4;

      nir_def *bufA = meta_slot_global_va(b, 0u);
      nir_def *bufB = meta_slot_global_va(b, 1u);
      nir_def *bufD = meta_slot_global_va(b, 2u);
      nir_def *pc = meta_slot_handle(b, 3u);
      nir_def *bufBias = key.has_bias ? meta_slot_handle(b, 4u) : nullptr;

      const auto ro_acc = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

      nir_def *K_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 8u));
      nir_def *lda_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 12u));
      nir_def *ldb_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 16u));
      nir_def *ldd_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 20u));
      nir_def *a_base = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 24u));
      nir_def *b_base = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 28u));
      nir_def *d_base = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 32u));
      nir_def *bstr_a = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 36u));
      nir_def *bstr_b = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 40u));
      nir_def *bstr_d = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 44u));

      /* 2D L2/MALL Serpentine workgroup swizzle:
       * - 16-bit NN (!transpose_b): Group-N=8 serpentine keeps strided B columns hot in L2/MALL (+63% at 4096^3).
       * - NT / INT8: Group-M=4 serpentine keeps 4-row A panel + B edge tiles hot in MALL. */
      nir_def *wg = nir_load_workgroup_id(&b);
      nir_def *num_wg = nir_load_num_workgroups(&b);
      nir_def *wg_x = nir_channel(&b, wg, 0);
      nir_def *wg_y = nir_channel(&b, wg, 1);
      nir_def *num_x = nir_channel(&b, num_wg, 0);
      nir_def *num_y = nir_channel(&b, num_wg, 1);
      nir_def *pid_n = wg_x;
      nir_def *pid_m = wg_y;
      if (!key.transpose_b && !is_int8) {
         constexpr uint32_t kGroupN = 8u;
         constexpr uint32_t kGroupNShift = 3u;
         nir_def *use_swz = nir_iand(&b, nir_uge_imm(&b, num_x, 8u), nir_uge_imm(&b, num_y, 4u));
         nir_def *wg_flat = nir_iadd(&b, nir_imul(&b, wg_y, num_x), wg_x);
         nir_def *tiles_in_grp = nir_ishl_imm(&b, num_y, kGroupNShift);
         nir_def *grp_id = nir_udiv(&b, wg_flat, tiles_in_grp);
         nir_def *first_n = nir_ishl_imm(&b, grp_id, kGroupNShift);
         nir_def *rem_n = nir_isub(&b, num_x, first_n);
         nir_def *grp_sz_n = nir_umin(&b, rem_n, nir_imm_int(&b, static_cast<int>(kGroupN)));
         nir_def *in_grp = nir_umod(&b, wg_flat, tiles_in_grp);
         nir_def *swz_n = nir_iadd(&b, first_n, nir_umod(&b, in_grp, grp_sz_n));
         nir_def *swz_m_raw = nir_udiv(&b, in_grp, grp_sz_n);
         nir_def *odd_grp = nir_ine_imm(&b, nir_iand_imm(&b, grp_id, 1u), 0);
         nir_def *swz_m = nir_bcsel(&b, odd_grp, nir_isub(&b, nir_iadd_imm(&b, num_y, -1), swz_m_raw), swz_m_raw);
         pid_m = nir_bcsel(&b, use_swz, swz_m, wg_y);
         pid_n = nir_bcsel(&b, use_swz, swz_n, wg_x);
      } else {
         constexpr uint32_t kGroupM = 4u;
         constexpr uint32_t kGroupMShift = 2u;
         nir_def *use_swz = nir_iand(&b, nir_uge_imm(&b, num_x, 4u), nir_uge_imm(&b, num_y, 4u));
         nir_def *wg_flat = nir_iadd(&b, nir_imul(&b, wg_y, num_x), wg_x);
         nir_def *tiles_in_grp = nir_ishl_imm(&b, num_x, kGroupMShift);
         nir_def *grp_id = nir_udiv(&b, wg_flat, tiles_in_grp);
         nir_def *first_m = nir_ishl_imm(&b, grp_id, kGroupMShift);
         nir_def *rem_m = nir_isub(&b, num_y, first_m);
         nir_def *grp_sz_m = nir_umin(&b, rem_m, nir_imm_int(&b, static_cast<int>(kGroupM)));
         nir_def *in_grp = nir_umod(&b, wg_flat, tiles_in_grp);
         nir_def *swz_m = nir_iadd(&b, first_m, nir_umod(&b, in_grp, grp_sz_m));
         nir_def *swz_n_raw = nir_udiv(&b, in_grp, grp_sz_m);
         nir_def *odd_grp = nir_ine_imm(&b, nir_iand_imm(&b, grp_id, 1u), 0);
         nir_def *swz_n = nir_bcsel(&b, odd_grp, nir_isub(&b, nir_iadd_imm(&b, num_x, -1), swz_n_raw), swz_n_raw);
         pid_m = nir_bcsel(&b, use_swz, swz_m, wg_y);
         pid_n = nir_bcsel(&b, use_swz, swz_n, wg_x);
      }
      nir_def *tile_n_base = nir_ishl_imm(&b, pid_n, 7u); /* pid_n * 128 */
      nir_def *tile_m_base = nir_ishl_imm(&b, pid_m, 7u); /* pid_m * 128 */
      nir_def *batch = nir_channel(&b, wg, 2);

      nir_def *a_batch = nir_iadd(&b, a_base, nir_imul(&b, batch, bstr_a));
      nir_def *b_batch = nir_iadd(&b, b_base, nir_imul(&b, batch, bstr_b));
      nir_def *d_batch = nir_iadd(&b, d_base, nir_imul(&b, batch, bstr_d));

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *sg = nir_ushr_imm(&b, tid, 5u);       /* 0..7 */
      nir_def *lane = nir_iand_imm(&b, tid, 31u);    /* 0..31 */
      nir_def *sg_m = nir_ishl_imm(&b, nir_ushr_imm(&b, sg, 1u), 5u); /* (sg/2)*32 -> 0,32,64,96 */
      nir_def *sg_n = nir_ishl_imm(&b, nir_iand_imm(&b, sg, 1u), 6u); /* (sg%2)*64 -> 0,64 */

      auto swz128_off = [&](nir_def *r, nir_def *c16) -> nir_def * {
         /* Zero-conflict 128B 16B-aligned XOR-8 swizzle: c16_swiz = c16 ^ (r & 7).
          * Proven 8/8 (32/32 banks) conflict-free for ds_write_b128 and ds_read_b64. */
         nir_def *c16_swiz = nir_ixor(&b, c16, nir_iand_imm(&b, r, 7u));
         return nir_ior(&b, nir_ishl_imm(&b, r, 7u), nir_ishl_imm(&b, c16_swiz, 4u));
      };

      /* Loop-invariant A (and NT/NN-staged B) 32-bit byte offsets + LDS byte offsets.
       * Keeping offsets 32-bit and advancing uniform SGPR bufA_k/bufB_k saves 8 VGPRs and
       * eliminates 16 v_add_co/v_addc_co + 8 va_vcc(0) stalls per K-loop iteration. */
      nir_def *a_byte_off[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *a_lds_off[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *a_c_bytes[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *b_byte_off[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *b_lds_off[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *b_c_bytes[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *lane_row16 = nir_iand_imm(&b, lane, 15u);
      nir_def *lane_khalf = nir_ushr_imm(&b, lane, 4u); /* 0 or 1 */
      nir_def *tr_row = nir_ior(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4u), 3u), nir_iand_imm(&b, lane, 7u));
      nir_def *tr_col_bytes = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 8u), 1u);
      nir_def *ldb_bytes = nir_ishl_imm(&b, ldb_u, 1u);

      for (uint32_t it = 0; it < kLdsIters; ++it) {
         nir_def *chunk = nir_iadd_imm(&b, tid, static_cast<int>(it * 256u));
         nir_def *r = nir_ushr_imm(&b, chunk, kRowChunksLog2);
         nir_def *c_idx = nir_iand_imm(&b, chunk, static_cast<int>(kRowChunks16 - 1u));
         nir_def *c_bytes = nir_ishl_imm(&b, c_idx, 4u);
         a_c_bytes[it] = c_bytes;
         nir_def *gm = nir_iadd(&b, tile_m_base, r);
         nir_def *el_off = nir_iadd(&b, a_batch, nir_imul(&b, gm, lda_u));
         a_byte_off[it] = nir_iadd(&b, nir_imul_imm(&b, el_off, static_cast<int>(ab_eb)), c_bytes);
         if (use_xor128_lds) {
            a_lds_off[it] = swz128_off(r, c_idx);
         } else {
            a_lds_off[it] = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsARowBytes)), c_bytes);
         }
         if (stage_b_lds) {
            if (stage_b_tr_nn) {
               /* 32 16x16 tiles of B[64 K][128 N] across 8 waves: 4 global_load_tr_b128 per wave. */
               nir_def *tk = nir_ushr_imm(&b, sg, 1u); /* 0..3 */
               nir_def *tn = nir_iadd_imm(&b, nir_ishl_imm(&b, nir_iand_imm(&b, sg, 1u), 2u), static_cast<int>(it)); /* 0..7 */
               nir_def *gn_t = nir_iadd(&b, tile_n_base, nir_ishl_imm(&b, tn, 4u));
               nir_def *gk_t = nir_iadd(&b, nir_ishl_imm(&b, tk, 4u), tr_row);
               nir_def *b_el = nir_iadd(&b, b_batch, gn_t);
               b_byte_off[it] = nir_iadd(&b, nir_imul_imm(&b, b_el, 2),
                                         nir_iadd(&b, nir_imul(&b, gk_t, ldb_bytes), tr_col_bytes));
               b_c_bytes[it] = nir_ishl_imm(&b, tk, 5u); /* tk * 32 bytes */
               nir_def *lr_b = nir_iadd(&b, nir_ishl_imm(&b, tn, 4u), lane_row16);
               nir_def *c16_b = nir_iadd(&b, nir_ishl_imm(&b, tk, 1u), lane_khalf);
               b_lds_off[it] = nir_iadd_imm(&b, swz128_off(lr_b, c16_b), static_cast<int>(kShBBase));
            } else {
               nir_def *gn_s = nir_iadd(&b, tile_n_base, r);
               nir_def *bel_s = nir_iadd(&b, b_batch, nir_imul(&b, gn_s, ldb_u));
               b_byte_off[it] = nir_iadd(&b, nir_imul_imm(&b, bel_s, static_cast<int>(ab_eb)), c_bytes);
               b_c_bytes[it] = c_bytes;
               b_lds_off[it] = nir_iadd_imm(&b, a_lds_off[it], static_cast<int>(kShBBase));
            }
         }
      }

      /* Loop-invariant LDS read base offsets for this wave's 2 M-subtiles (and 4 N-subtiles).
       * By XOR associativity on swz128_off(lr, c16), all kk steps share one base VGPR:
       *   ab_eb == 2: off(kk) == base ^ (kk << 5)   (saves 18 VGPRs!)
       *   ab_eb == 1: off(kk) == base ^ (kk << 4)   (saves 42 VGPRs!) */
      nir_def *a_lds_read_base[2];
      nir_def *a_lds_read_xor_base[2] = {};
      for (uint32_t rm = 0; rm < 2u; ++rm) {
         nir_def *row_a = nir_iadd_imm(&b, sg_m, static_cast<int>(rm * 16u));
         if (use_xor128_lds) {
            nir_def *lr = nir_iadd(&b, row_a, lane_row16);
            if (ab_eb == 2u) {
               a_lds_read_xor_base[rm] = swz128_off(lr, lane_khalf);
            } else {
               a_lds_read_xor_base[rm] = nir_ior(&b, swz128_off(lr, nir_imm_int(&b, 0)),
                                                 nir_ishl_imm(&b, lane_khalf, 3u));
            }
         }
         a_lds_read_base[rm] = nir_imul_imm(&b, row_a, static_cast<int>(kLdsARowBytes));
      }

      nir_def *b_lds_read_base[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *b_lds_read_xor_base[4] = {};
      nir_def *b_tile_va[4] = {nullptr, nullptr, nullptr, nullptr};
      for (uint32_t rn = 0; rn < 4u; ++rn) {
         if (stage_b_lds) {
            nir_def *col_b = nir_iadd_imm(&b, sg_n, static_cast<int>(rn * 16u));
            if (use_xor128_lds) {
               nir_def *lr = nir_iadd(&b, col_b, lane_row16);
               if (ab_eb == 2u) {
                  b_lds_read_xor_base[rn] = nir_iadd_imm(&b, swz128_off(lr, lane_khalf), static_cast<int>(kShBBase));
               } else {
                  b_lds_read_xor_base[rn] = nir_iadd_imm(&b, nir_ior(&b, swz128_off(lr, nir_imm_int(&b, 0)),
                                                                     nir_ishl_imm(&b, lane_khalf, 3u)),
                                                         static_cast<int>(kShBBase));
               }
            }
            b_lds_read_base[rn] = nir_iadd_imm(&b, nir_imul_imm(&b, col_b, static_cast<int>(kLdsARowBytes)),
                                               static_cast<int>(kShBBase));
         } else {
            nir_def *gn = nir_iadd(&b, tile_n_base, nir_iadd_imm(&b, sg_n, static_cast<int>(rn * 16u)));
            nir_def *b_el0 = nir_iadd(&b, b_batch, gn);
            b_tile_va[rn] = nir_iadd(&b, bufB, nir_u2u64(&b, nir_imul_imm(&b, b_el0, static_cast<int>(ab_eb))));
         }
      }
      nir_def *b_kstep_bytes = (stage_b_lds && !stage_b_tr_nn)
                                   ? nir_imm_int(&b, static_cast<int>(16u * ab_eb))
                                   : nir_imul_imm(&b, ldb_u, static_cast<int>(16u * ab_eb));
      nir_def *b_kblk_bytes = (stage_b_lds && !stage_b_tr_nn)
                                  ? nir_imm_int(&b, static_cast<int>(kBkBytes))
                                  : nir_imul_imm(&b, ldb_u, static_cast<int>(kBkBytes));
      nir_def *K_bytes = nir_imul_imm(&b, K_u, static_cast<int>(ab_eb));
      nir_def *K_main_bytes = nir_iand_imm(&b, K_bytes, ~static_cast<int>(kBkBytes - 1u));
      nir_def *K_tail_bytes = nir_iand_imm(&b, K_bytes, static_cast<int>(kBkBytes - 1u));

      struct glsl_cmat_description da_desc{};
      da_desc.rows = 16; da_desc.cols = 16; da_desc.element_type = static_cast<uint16_t>(ab_elem);
      da_desc.scope = SCOPE_SUBGROUP; da_desc.use = GLSL_CMAT_USE_A;
      struct glsl_cmat_description db_desc{};
      db_desc.rows = 16; db_desc.cols = 16; db_desc.element_type = static_cast<uint16_t>(ab_elem);
      db_desc.scope = SCOPE_SUBGROUP; db_desc.use = GLSL_CMAT_USE_B;
      struct glsl_cmat_description dc_desc{};
      dc_desc.rows = 16; dc_desc.cols = 16; dc_desc.element_type = static_cast<uint16_t>(acc_elem);
      dc_desc.scope = SCOPE_SUBGROUP; dc_desc.use = GLSL_CMAT_USE_ACCUMULATOR;

      nir_variable *acc[2][4];
      nir_variable *acc_vec[2][4];
      for (int rm = 0; rm < 2; ++rm) {
         for (int rn = 0; rn < 4; ++rn) {
            if (use_xor128_lds) {
               acc[rm][rn] = nullptr;
               acc_vec[rm][rn] = nir_local_variable_create(b.impl, glsl_vector_type(acc_elem, 8), "acc128v");
               nir_store_var(&b, acc_vec[rm][rn], nir_imm_zero(&b, 8, acc_bits), 0xFF);
            } else {
               acc_vec[rm][rn] = nullptr;
               acc[rm][rn] = nir_local_variable_create(b.impl, glsl_cmat_type(&dc_desc), "acc128");
               nir_deref_instr *ad = nir_build_deref_var(&b, acc[rm][rn]);
               nir_cmat_construct(&b, &ad->def, nir_imm_zero(&b, 1, 32));
            }
         }
      }
      nir_variable *a_frag[2] = {
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&da_desc), "a128_0"),
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&da_desc), "a128_1"),
      };
      nir_variable *b_frag[4] = {
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b128_0"),
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b128_1"),
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b128_2"),
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b128_3"),
      };

      const enum glsl_matrix_layout b_layout =
          stage_b_lds ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR : GLSL_MATRIX_LAYOUT_ROW_MAJOR;

      auto pack_8x16_to_uvec4 = [&](nir_def *v8) -> nir_def * {
         nir_def *p0 = nir_pack_32_2x16_split(&b, nir_channel(&b, v8, 0), nir_channel(&b, v8, 1));
         nir_def *p1 = nir_pack_32_2x16_split(&b, nir_channel(&b, v8, 2), nir_channel(&b, v8, 3));
         nir_def *p2 = nir_pack_32_2x16_split(&b, nir_channel(&b, v8, 4), nir_channel(&b, v8, 5));
         nir_def *p3 = nir_pack_32_2x16_split(&b, nir_channel(&b, v8, 6), nir_channel(&b, v8, 7));
         return nir_vec4(&b, p0, p1, p2, p3);
      };

      auto load_b_tile_16b = [&](nir_def *va) -> nir_def * {
         if (stage_b_tr_nn) {
            nir_deref_instr *src_b = nir_build_deref_cast(&b, va, nir_var_mem_global,
                                                          glsl_scalar_type(ab_elem), 2u);
            return pack_8x16_to_uvec4(nir_load_deref_transpose_amd(&b, 8, 16, &src_b->def));
         }
         return nir_load_global(&b, 4, 32, va, .access = ro_acc, .align_mul = 16);
      };

      auto store_shared_16b = [&](nir_def *v4, nir_def *base_off) {
         nir_store_shared(&b, v4, base_off, .write_mask = 0xF, .align_mul = kLdsStoreAlign);
      };

      auto load_shared_frag = [&](nir_def *base_off) -> nir_def * {
         if (ab_eb == 1u) {
            return nir_load_shared(&b, 2, 32, base_off, .align_mul = 8);
         }
         nir_def *v4 = nir_load_shared(&b, 4, 32, base_off, .align_mul = 16);
         nir_def *u0 = nir_unpack_32_2x16(&b, nir_channel(&b, v4, 0));
         nir_def *u1 = nir_unpack_32_2x16(&b, nir_channel(&b, v4, 1));
         nir_def *u2 = nir_unpack_32_2x16(&b, nir_channel(&b, v4, 2));
         nir_def *u3 = nir_unpack_32_2x16(&b, nir_channel(&b, v4, 3));
         nir_def *e[8] = {
             nir_channel(&b, u0, 0), nir_channel(&b, u0, 1),
             nir_channel(&b, u1, 0), nir_channel(&b, u1, 1),
             nir_channel(&b, u2, 0), nir_channel(&b, u2, 1),
             nir_channel(&b, u3, 0), nir_channel(&b, u3, 1),
         };
         return nir_vec(&b, e, 8);
      };

      const uint32_t kXorKkShift = (ab_eb == 2u) ? 5u : 4u;
      auto emit_kk_step = [&](nir_def *stage_off, nir_def *b_blk_off, uint32_t kk,
                              nir_def *const *a_stage_base, nir_def *const *b_stage_base) {
         if (use_xor128_lds) {
            nir_def *af[2];
            nir_def *bf[4];
            const int kk_xor = static_cast<int>(kk << kXorKkShift);
            for (uint32_t rm = 0; rm < 2u; ++rm) {
               nir_def *sb = a_stage_base ? a_stage_base[rm] : nir_iadd(&b, stage_off, a_lds_read_xor_base[rm]);
               nir_def *off = kk_xor ? nir_ixor(&b, sb, nir_imm_int(&b, kk_xor)) : sb;
               af[rm] = load_shared_frag(off);
            }
            for (uint32_t rn = 0; rn < 4u; ++rn) {
               nir_def *sb = b_stage_base ? b_stage_base[rn] : nir_iadd(&b, stage_off, b_lds_read_xor_base[rn]);
               nir_def *off = kk_xor ? nir_ixor(&b, sb, nir_imm_int(&b, kk_xor)) : sb;
               bf[rn] = load_shared_frag(off);
            }
            for (uint32_t rm = 0; rm < 2u; ++rm) {
               for (uint32_t rn = 0; rn < 4u; ++rn) {
                  nir_def *cur = nir_load_var(&b, acc_vec[rm][rn]);
                  nir_def *nx = nir_cmat_muladd_amd(&b, af[rm], bf[rn], cur,
                                                    .saturate = false,
                                                    .src_base_type = ab_elem,
                                                    .src_base_type2 = ab_elem);
                  nir_store_var(&b, acc_vec[rm][rn], nx, 0xFF);
               }
            }
            return;
         }
         for (uint32_t rm = 0; rm < 2u; ++rm) {
            nir_def *off_a = nir_iadd_imm(&b, nir_iadd(&b, stage_off, a_lds_read_base[rm]),
                                          static_cast<int>(kk * 16u * ab_eb));
            nir_deref_instr *dst_a = nir_build_deref_var(&b, a_frag[rm]);
            nir_deref_instr *src_a = nir_build_deref_cast(&b, off_a, nir_var_mem_shared,
                                                          glsl_scalar_type(ab_elem), ab_eb);
            nir_cmat_load(&b, &dst_a->def, &src_a->def,
                          nir_imm_int(&b, static_cast<int>(kLdsAStrideElems)),
                          .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         }
         if (stage_b_lds) {
            for (uint32_t rn = 0; rn < 4u; ++rn) {
               nir_def *off_b = nir_iadd_imm(&b, nir_iadd(&b, stage_off, b_lds_read_base[rn]),
                                             static_cast<int>(kk * 16u * ab_eb));
               nir_deref_instr *dst_b = nir_build_deref_var(&b, b_frag[rn]);
               nir_deref_instr *src_b = nir_build_deref_cast(&b, off_b, nir_var_mem_shared,
                                                             glsl_scalar_type(ab_elem), ab_eb);
               nir_cmat_load(&b, &dst_b->def, &src_b->def,
                             nir_imm_int(&b, static_cast<int>(kLdsAStrideElems)),
                             .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
            }
         } else {
            nir_def *b_kk_off = (kk == 0u)
                                    ? b_blk_off
                                    : nir_iadd(&b, b_blk_off, nir_imul_imm(&b, b_kstep_bytes, static_cast<int>(kk)));
            nir_def *b_kk_off64 = nir_u2u64(&b, b_kk_off);
            for (uint32_t rn = 0; rn < 4u; ++rn) {
               nir_def *b_va = nir_iadd(&b, b_tile_va[rn], b_kk_off64);
               nir_deref_instr *dst_b = nir_build_deref_var(&b, b_frag[rn]);
               nir_deref_instr *src_b = nir_build_deref_cast(&b, b_va, nir_var_mem_global,
                                                             glsl_scalar_type(ab_elem), ab_eb);
               nir_cmat_load(&b, &dst_b->def, &src_b->def, ldb_u,
                             .matrix_layout = b_layout);
            }
         }
         for (uint32_t rm = 0; rm < 2u; ++rm) {
            for (uint32_t rn = 0; rn < 4u; ++rn) {
               nir_deref_instr *da = nir_build_deref_var(&b, a_frag[rm]);
               nir_deref_instr *db = nir_build_deref_var(&b, b_frag[rn]);
               nir_deref_instr *dc = nir_build_deref_var(&b, acc[rm][rn]);
               nir_cmat_muladd(&b, &dc->def, &da->def, &db->def, &dc->def,
                               .saturate = false,
                               .cmat_signed_mask = static_cast<nir_cmat_signed>(signed_mask));
            }
         }
      };

      auto emit_compute_kblock = [&](nir_def *stage_off, nir_def *b_blk_off) {
         nir_def *a_sb[2] = {};
         nir_def *b_sb[4] = {};
         if (use_xor128_lds) {
            for (uint32_t rm = 0; rm < 2u; ++rm)
               a_sb[rm] = nir_iadd(&b, stage_off, a_lds_read_xor_base[rm]);
            for (uint32_t rn = 0; rn < 4u; ++rn)
               b_sb[rn] = nir_iadd(&b, stage_off, b_lds_read_xor_base[rn]);
         }
         if (use_xor128_lds && (kBkSteps == 4u || kBkSteps == 8u)) {
            /* 2-iteration kk loop (half of kBkSteps per iter) bounds live LDS reads to 48 VGPRs
             * instead of hoisting all 96 VGPRs, cutting register pressure & shuffles. */
            const uint32_t kHalf = kBkSteps / 2u;
            const uint32_t kHalfShift = (kHalf == 4u) ? 2u : 1u;
            nir_variable *kk_var = nir_local_variable_create(b.impl, glsl_uint_type(), "kk_pair");
            nir_store_var(&b, kk_var, nir_imm_int(&b, 0), 1);
            nir_loop *kk_loop = nir_push_loop(&b);
            nir_def *kk_p = nir_load_var(&b, kk_var);
            nir_def *sh_p = nir_ishl_imm(&b, kk_p, static_cast<int>(kXorKkShift + kHalfShift));
            nir_def *a_p[2] = {nir_ixor(&b, a_sb[0], sh_p), nir_ixor(&b, a_sb[1], sh_p)};
            nir_def *b_p[4] = {nir_ixor(&b, b_sb[0], sh_p), nir_ixor(&b, b_sb[1], sh_p),
                               nir_ixor(&b, b_sb[2], sh_p), nir_ixor(&b, b_sb[3], sh_p)};
            for (uint32_t kk = 0; kk < kHalf; ++kk)
               emit_kk_step(stage_off, b_blk_off, kk, a_p, b_p);
            nir_def *kk_nx = nir_iadd_imm(&b, kk_p, 1);
            nir_store_var(&b, kk_var, kk_nx, 1);
            nir_if *kk_done = nir_push_if(&b, nir_uge_imm(&b, kk_nx, 2u));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, kk_done);
            nir_pop_loop(&b, kk_loop);
         } else {
            for (uint32_t kk = 0; kk < kBkSteps; ++kk)
               emit_kk_step(stage_off, b_blk_off, kk, use_xor128_lds ? a_sb : nullptr,
                            use_xor128_lds ? b_sb : nullptr);
         }
      };

      nir_def *z0 = nir_imm_int(&b, 0);
      nir_variable *k_bytes_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k_bytes");
      nir_variable *b_off_var = nir_local_variable_create(b.impl, glsl_uint_type(), "b_off");
      nir_variable *stage_var = nir_local_variable_create(b.impl, glsl_uint_type(), "stage");
      nir_store_var(&b, k_bytes_var, z0, 1);
      nir_store_var(&b, b_off_var, z0, 1);
      nir_store_var(&b, stage_var, z0, 1);

      /* Full double-buffered BK-block fast path (zero tail checks inside the hot loop). */
      nir_if *has_main = nir_push_if(&b, nir_ine_imm(&b, K_main_bytes, 0));
      {
         nir_def *proA[4] = {};
         nir_def *proB[4] = {};
         for (uint32_t it = 0; it < kLdsIters; ++it)
            proA[it] = nir_load_global(&b, 4, 32, nir_iadd(&b, bufA, nir_u2u64(&b, a_byte_off[it])),
                                       .access = ro_acc, .align_mul = 16);
         if (stage_b_lds) {
            for (uint32_t it = 0; it < kLdsIters; ++it)
               proB[it] = load_b_tile_16b(nir_iadd(&b, bufB, nir_u2u64(&b, b_byte_off[it])));
         }
         for (uint32_t it = 0; it < kLdsIters; ++it)
            store_shared_16b(proA[it], a_lds_off[it]);
         if (stage_b_lds) {
            for (uint32_t it = 0; it < kLdsIters; ++it)
               store_shared_16b(proB[it], b_lds_off[it]);
         }
         meta_emit_wg_shared_barrier(b);

         nir_if *has_multi = nir_push_if(&b, nir_ult(&b, nir_imm_int(&b, static_cast<int>(kBkBytes)), K_main_bytes));
         nir_loop *k_loop = nir_push_loop(&b);
         {
            nir_def *k_cur = nir_load_var(&b, k_bytes_var);
            nir_def *b_cur = nir_load_var(&b, b_off_var);
            nir_def *st_cur = nir_load_var(&b, stage_var);
            nir_def *k_next = nir_iadd_imm(&b, k_cur, static_cast<int>(kBkBytes));
            nir_def *k_next64 = nir_u2u64(&b, k_next);
            nir_def *b_next = nir_iadd(&b, b_cur, b_kblk_bytes);
            nir_def *b_next64 = nir_u2u64(&b, b_next);
            nir_def *st_next = nir_ixor(&b, st_cur, nir_imm_int(&b, static_cast<int>(kLdsAPlaneBytes)));

            /* 1. Prefetch next K-block using uniform SGPR base pointers + 32-bit VGPR offsets. */
            nir_def *bufA_k = nir_iadd(&b, bufA, k_next64);
            nir_def *bufB_k = nir_iadd(&b, bufB, stage_b_tr_nn ? b_next64 : k_next64);
            nir_def *prefA[4] = {};
            nir_def *prefB[4] = {};
            for (uint32_t it = 0; it < kLdsIters; ++it)
               prefA[it] = nir_load_global(&b, 4, 32, nir_iadd(&b, bufA_k, nir_u2u64(&b, a_byte_off[it])),
                                           .access = ro_acc, .align_mul = 16);
            if (stage_b_lds) {
               for (uint32_t it = 0; it < kLdsIters; ++it)
                  prefB[it] = load_b_tile_16b(nir_iadd(&b, bufB_k, nir_u2u64(&b, b_byte_off[it])));
            }

            /* 2. Compute current K-block (32 or 64 v_wmma ops hiding prefetch latency). */
            emit_compute_kblock(st_cur, b_cur);

            /* 3. Drain prefetched tiles into alternate LDS plane + single workgroup barrier. */
            for (uint32_t it = 0; it < kLdsIters; ++it)
               store_shared_16b(prefA[it], nir_iadd(&b, st_next, a_lds_off[it]));
            if (stage_b_lds) {
               for (uint32_t it = 0; it < kLdsIters; ++it)
                  store_shared_16b(prefB[it], nir_iadd(&b, st_next, b_lds_off[it]));
            }
            meta_emit_wg_shared_barrier(b);

            nir_store_var(&b, k_bytes_var, k_next, 1);
            nir_store_var(&b, b_off_var, b_next, 1);
            nir_store_var(&b, stage_var, st_next, 1);

            nir_if *k_done = nir_push_if(&b, nir_uge(&b, nir_iadd_imm(&b, k_next, static_cast<int>(kBkBytes)), K_main_bytes));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, k_done);
         }
         nir_pop_loop(&b, k_loop);
         nir_pop_if(&b, has_multi);

         /* Final full K-block (no extra global A load). */
         emit_compute_kblock(nir_load_var(&b, stage_var), nir_load_var(&b, b_off_var));
      }
      nir_pop_if(&b, has_main);

      /* Optional K%32 tail slab when K is not a multiple of BK (zero overhead when K_tail_bytes == 0). */
      nir_if *has_tail = nir_push_if(&b, nir_ine_imm(&b, K_tail_bytes, 0));
      {
         meta_emit_wg_shared_barrier(b);
         nir_def *bufA_tail = nir_iadd(&b, bufA, nir_u2u64(&b, K_main_bytes));
         nir_def *b_tail_off = (stage_b_lds && !stage_b_tr_nn) ? K_main_bytes : nir_imul(&b, K_main_bytes, ldb_u);
         nir_def *bufB_tail = nir_iadd(&b, bufB, nir_u2u64(&b, stage_b_tr_nn ? b_tail_off : K_main_bytes));
         for (uint32_t it = 0; it < kLdsIters; ++it) {
            nir_if *a_ok = nir_push_if(&b, nir_ult(&b, a_c_bytes[it], K_tail_bytes));
            nir_def *tv = nir_load_global(&b, 4, 32, nir_iadd(&b, bufA_tail, nir_u2u64(&b, a_byte_off[it])),
                                          .access = ro_acc, .align_mul = 16);
            store_shared_16b(tv, a_lds_off[it]);
            nir_pop_if(&b, a_ok);
            if (stage_b_lds) {
               nir_if *b_ok = nir_push_if(&b, nir_ult(&b, b_c_bytes[it], K_tail_bytes));
               nir_def *tb = load_b_tile_16b(nir_iadd(&b, bufB_tail, nir_u2u64(&b, b_byte_off[it])));
               store_shared_16b(tb, b_lds_off[it]);
               nir_pop_if(&b, b_ok);
            }
         }
         meta_emit_wg_shared_barrier(b);
         /* K % 32 == 0 guarantees at least 32 elems (2 steps for 2B, 2..6 steps for 1B xor128). */
         emit_kk_step(z0, b_tail_off, 0u, nullptr, nullptr);
         emit_kk_step(z0, b_tail_off, 1u, nullptr, nullptr);
         if (ab_eb == 1u) {
            nir_if *t64 = nir_push_if(&b, nir_uge_imm(&b, K_tail_bytes, 64u));
            emit_kk_step(z0, b_tail_off, 2u, nullptr, nullptr);
            emit_kk_step(z0, b_tail_off, 3u, nullptr, nullptr);
            nir_pop_if(&b, t64);
            if (kBkSteps > 4u) {
               nir_if *t96 = nir_push_if(&b, nir_uge_imm(&b, K_tail_bytes, 96u));
               emit_kk_step(z0, b_tail_off, 4u, nullptr, nullptr);
               emit_kk_step(z0, b_tail_off, 5u, nullptr, nullptr);
               nir_pop_if(&b, t96);
            }
         }
      }
      nir_pop_if(&b, has_tail);

      /* Epilogue: barrier once to reuse shA (8 waves x 1024 B = 8 KiB, or 512 B for acc16) + vectorized stores! */
      meta_emit_wg_shared_barrier(b);
      const uint32_t ep_shift = use_acc16 ? 1u : 2u; /* 2B (acc16) or 4B (acc32) */
      nir_def *sg_out_byte = nir_ishl_imm(&b, sg, use_acc16 ? 9u : 10u);
      nir_def *ep_row = nir_ushr_imm(&b, lane, 1u);     /* 0..15 */
      nir_def *ep_col = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 1u), 3u); /* 0 or 8 */
      nir_def *lds_row_byte = nir_iadd(&b, sg_out_byte,
                                       nir_ishl_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, ep_row, 4u), ep_col), ep_shift));
      nir_def *c_st_col = nir_iand_imm(&b, lane, 15u);
      nir_def *c_st_row0 = nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4u), 3u);
      nir_def *c_st_base = nir_iadd(&b, sg_out_byte,
                                    nir_ishl_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, c_st_row0, 4u), c_st_col), ep_shift));

      for (uint32_t rm = 0; rm < 2u; ++rm) {
         nir_def *gm = nir_iadd(&b, tile_m_base,
                                nir_iadd(&b, nir_iadd_imm(&b, sg_m, static_cast<int>(rm * 16u)), ep_row));
         nir_def *d_row_base = nir_iadd(&b, d_batch, nir_imul(&b, gm, ldd_u));
         for (uint32_t rn = 0; rn < 4u; ++rn) {
            if (use_xor128_lds) {
               nir_def *av = nir_load_var(&b, acc_vec[rm][rn]);
               const uint32_t ei_stride = use_acc16 ? 32u : 64u;
               const uint32_t st_align = use_acc16 ? 2u : 4u;
               for (uint32_t ei = 0; ei < 8u; ++ei) {
                  nir_store_shared(&b, nir_channel(&b, av, ei),
                                   nir_iadd_imm(&b, c_st_base, static_cast<int>(ei * ei_stride)),
                                   .write_mask = 1, .align_mul = st_align);
               }
            } else {
               nir_deref_instr *dc = nir_build_deref_var(&b, acc[rm][rn]);
               nir_deref_instr *dst_lds = nir_build_deref_cast(&b, sg_out_byte, nir_var_mem_shared,
                                                               glsl_scalar_type(acc_elem), 4u);
               nir_cmat_store(&b, &dst_lds->def, &dc->def, nir_imm_int(&b, 16),
                              .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
            }
            meta_emit_sg_shared_barrier(b);

            nir_def *gn0 = nir_iadd(&b, tile_n_base,
                                    nir_iadd(&b, nir_iadd_imm(&b, sg_n, static_cast<int>(rn * 16u)), ep_col));
            nir_def *d_el0 = nir_iadd(&b, d_row_base, gn0);
            nir_def *d_va0 = nir_iadd(&b, bufD, nir_u2u64(&b, nir_imul_imm(&b, d_el0, static_cast<int>(out_eb))));
            if (use_acc16) {
               nir_def *packed4 = nir_load_shared(&b, 4, 32, lds_row_byte, .align_mul = 16);
               nir_store_global(&b, packed4, d_va0, .write_mask = 0xF, .align_mul = 16);
               meta_emit_sg_shared_barrier(b);
               continue;
            }
            nir_def *v0 = nir_load_shared(&b, 4, 32, lds_row_byte, .align_mul = 16);
            nir_def *v1 = nir_load_shared(&b, 4, 32, nir_iadd_imm(&b, lds_row_byte, 16), .align_mul = 16);

            if (key.has_bias && bufBias && acc_elem == GLSL_TYPE_FLOAT) {
               nir_def *b0 = nir_load_ssbo(&b, 4, 32, bufBias, nir_ishl_imm(&b, gn0, 2u),
                                           .access = ro_acc, .align_mul = 16);
               nir_def *b1 = nir_load_ssbo(&b, 4, 32, bufBias, nir_ishl_imm(&b, nir_iadd_imm(&b, gn0, 4), 2u),
                                           .access = ro_acc, .align_mul = 16);
               v0 = nir_fadd(&b, v0, b0);
               v1 = nir_fadd(&b, v1, b1);
            }
            if (key.apply_relu && acc_elem == GLSL_TYPE_FLOAT) {
               nir_def *z4 = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
               v0 = nir_fmax(&b, v0, z4);
               v1 = nir_fmax(&b, v1, z4);
            }

            if (out_eb == 4u) {
               nir_store_global(&b, v0, d_va0, .write_mask = 0xF, .align_mul = 16);
               nir_store_global(&b, v1, nir_iadd_imm(&b, d_va0, 16), .write_mask = 0xF, .align_mul = 16);
            } else {
               nir_def *c0 = (key.dtype == GM_WMMA_DTYPE_BF16) ? nir_f2bf(&b, v0) : nir_f2f16(&b, v0);
               nir_def *c1 = (key.dtype == GM_WMMA_DTYPE_BF16) ? nir_f2bf(&b, v1) : nir_f2f16(&b, v1);
               nir_def *p0_32 = nir_pack_32_2x16_split(&b, nir_channel(&b, c0, 0), nir_channel(&b, c0, 1));
               nir_def *p1_32 = nir_pack_32_2x16_split(&b, nir_channel(&b, c0, 2), nir_channel(&b, c0, 3));
               nir_def *p2_32 = nir_pack_32_2x16_split(&b, nir_channel(&b, c1, 0), nir_channel(&b, c1, 1));
               nir_def *p3_32 = nir_pack_32_2x16_split(&b, nir_channel(&b, c1, 2), nir_channel(&b, c1, 3));
               nir_def *packed4 = nir_vec4(&b, p0_32, p1_32, p2_32, p3_32);
               nir_store_global(&b, packed4, d_va0, .write_mask = 0xF, .align_mul = 16);
            }
            meta_emit_sg_shared_barrier(b);
         }
      }
      return b.shader;
   }

   /* Bank-conflict-free LDS layout:
    *   shA:   64 rows x lds_a_stride elems (stride 40 for 2B, 48 for 1B -> 16B aligned!)
    *   shB:   if trans_b && aligned: 64 N-rows x lds_bt_stride K-cols (col-major B)
    *          else: 32 K-rows x lds_b_stride N-cols (row-major B)
    *   shOut: 4 subgroups x 256 elems x 4B = 4096 B */
   const bool fast_bt_colmajor = key.aligned_64x64x32 && key.trans_b;
   const uint32_t kLdsAStride = (ab_eb == 1u) ? 48u : 40u;
   const uint32_t kLdsBStride = fast_bt_colmajor ? kLdsAStride : ((ab_eb == 1u) ? 80u : 72u);
   const uint32_t shA_bytes = 64u * kLdsAStride * ab_eb;
   const uint32_t shB_off = (shA_bytes + 63u) & ~63u;
   const uint32_t shB_rows = fast_bt_colmajor ? 64u : 32u;
   const uint32_t shB_bytes = shB_rows * kLdsBStride * ab_eb;
   const uint32_t shOut_off = (shB_off + shB_bytes + 63u) & ~63u;
   const uint32_t total_lds = shOut_off + 4u * 256u * 4u;

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_meta_mlx_gemm_wmma_64x64");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = 32;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.api_subgroup_size = 32;
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.shared_size = total_lds;
   b.shader->info.num_ssbos = key.has_bias ? 5 : 4;

   nir_def *bufA = meta_slot_base_va(b, 0u);
   nir_def *bufB = meta_slot_base_va(b, 1u);
   nir_def *bufD = meta_slot_base_va(b, 2u);
   nir_def *pc = meta_slot_handle(b, 3u);
   nir_def *bufBias = key.has_bias ? meta_slot_handle(b, 4u) : nullptr;

   nir_def *M = meta_load_ssbo_u32(b, pc, 0u);
   nir_def *N = meta_load_ssbo_u32(b, pc, 4u);
   nir_def *K = meta_load_ssbo_u32(b, pc, 8u);
   nir_def *lda = meta_load_ssbo_u32(b, pc, 12u);
   nir_def *ldb = meta_load_ssbo_u32(b, pc, 16u);
   nir_def *ldd = meta_load_ssbo_u32(b, pc, 20u);
   nir_def *a_base = meta_load_ssbo_u32(b, pc, 24u);
   nir_def *b_base = meta_load_ssbo_u32(b, pc, 28u);
   nir_def *d_base = meta_load_ssbo_u32(b, pc, 32u);
   nir_def *bstr_a = meta_load_ssbo_u32(b, pc, 36u);
   nir_def *bstr_b = meta_load_ssbo_u32(b, pc, 40u);
   nir_def *bstr_d = meta_load_ssbo_u32(b, pc, 44u);

   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *tile_n_base = nir_ishl_imm(&b, nir_channel(&b, wg, 0), 6u); /* wg.x * 64 */
   nir_def *tile_m_base = nir_ishl_imm(&b, nir_channel(&b, wg, 1), 6u); /* wg.y * 64 */
   nir_def *batch = nir_channel(&b, wg, 2);

   nir_def *a_batch = nir_iadd(&b, a_base, nir_imul(&b, batch, bstr_a));
   nir_def *b_batch = nir_iadd(&b, b_base, nir_imul(&b, batch, bstr_b));
   nir_def *d_batch = nir_iadd(&b, d_base, nir_imul(&b, batch, bstr_d));

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *sg = nir_ushr_imm(&b, tid, 5u);
   nir_def *lane = nir_iand_imm(&b, tid, 31u);
   nir_def *sg_m = nir_ishl_imm(&b, nir_ushr_imm(&b, sg, 1u), 5u); /* (sg/2)*32 */
   nir_def *sg_n = nir_ishl_imm(&b, nir_iand_imm(&b, sg, 1u), 5u); /* (sg%2)*32 */

   struct glsl_cmat_description da_desc{};
   da_desc.rows = 16; da_desc.cols = 16; da_desc.element_type = static_cast<uint16_t>(ab_elem);
   da_desc.scope = SCOPE_SUBGROUP; da_desc.use = GLSL_CMAT_USE_A;
   struct glsl_cmat_description db_desc{};
   db_desc.rows = 16; db_desc.cols = 16; db_desc.element_type = static_cast<uint16_t>(ab_elem);
   db_desc.scope = SCOPE_SUBGROUP; db_desc.use = GLSL_CMAT_USE_B;
   struct glsl_cmat_description dc_desc{};
   dc_desc.rows = 16; dc_desc.cols = 16; dc_desc.element_type = static_cast<uint16_t>(acc_elem);
   dc_desc.scope = SCOPE_SUBGROUP; dc_desc.use = GLSL_CMAT_USE_ACCUMULATOR;

   nir_variable *acc[2][2];
   for (int rm = 0; rm < 2; ++rm) {
      for (int rn = 0; rn < 2; ++rn) {
         acc[rm][rn] = nir_local_variable_create(b.impl, glsl_cmat_type(&dc_desc), "acc");
         nir_deref_instr *ad = nir_build_deref_var(&b, acc[rm][rn]);
         nir_cmat_construct(&b, &ad->def, nir_imm_zero(&b, 1, 32));
      }
   }

   nir_variable *k0_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k0");
   nir_store_var(&b, k0_var, nir_imm_int(&b, 0), 1);

   nir_loop *k_loop = nir_push_loop(&b);
   nir_def *k0 = nir_load_var(&b, k0_var);
   nir_if *k_done = nir_push_if(&b, nir_uge(&b, k0, K));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, k_done);

   /* 1. Cooperatively load shA[64][32] (2048 elems / 128 threads = 16 elems/thread). */
   if (key.aligned_64x64x32 && !key.trans_a && ab_eb == 2u) {
      /* Fast vectorized 2B path: 128 threads x 2 x uvec4 (8x16-bit = 16B) = 2048 elements! */
      for (uint32_t it = 0; it < 2u; ++it) {
         nir_def *vec_idx = nir_iadd_imm(&b, tid, static_cast<int>(it * 128u));
         nir_def *r = nir_ushr_imm(&b, vec_idx, 2u);            /* 0..63 */
         nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, vec_idx, 3u), 3u); /* 0,8,16,24 */
         nir_def *gm = nir_iadd(&b, tile_m_base, r);
         nir_def *gk = nir_iadd(&b, k0, c);
         nir_def *a_el = nir_iadd(&b, a_batch, nir_iadd(&b, nir_imul(&b, gm, lda), gk));
         nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufA, nir_ishl_imm(&b, a_el, 1u),
                                     .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                     .align_mul = 16);
         nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsAStride)), c);
         nir_store_shared(&b, v4, nir_ishl_imm(&b, lds_el, 1u), .write_mask = 0xF, .align_mul = 16);
      }
   } else if (key.aligned_64x64x32 && !key.trans_a && ab_eb == 1u) {
      /* Fast vectorized 1B path (INT8/UINT8/FP8): 128 threads x 1 x uvec4 (16B) = 2048 elements! */
      nir_def *r = nir_ushr_imm(&b, tid, 1u);             /* 0..63 */
      nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 1u), 4u); /* 0 or 16 */
      nir_def *gm = nir_iadd(&b, tile_m_base, r);
      nir_def *gk = nir_iadd(&b, k0, c);
      nir_def *a_el = nir_iadd(&b, a_batch, nir_iadd(&b, nir_imul(&b, gm, lda), gk));
      nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufA, a_el,
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 16);
      nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsAStride)), c);
      nir_store_shared(&b, v4, lds_el, .write_mask = 0xF, .align_mul = 16);
   } else {
      for (uint32_t it = 0; it < 16u; ++it) {
         nir_def *el = nir_iadd_imm(&b, tid, static_cast<int>(it * 128u));
         nir_def *r = nir_ushr_imm(&b, el, 5u);   /* 0..63 */
         nir_def *c = nir_iand_imm(&b, el, 31u);  /* 0..31 */
         nir_def *gm = nir_iadd(&b, tile_m_base, r);
         nir_def *gk = nir_iadd(&b, k0, c);
         nir_def *val = nullptr;
         if (key.aligned_64x64x32) {
            nir_def *idx_el = key.trans_a
                                  ? nir_iadd(&b, nir_imul(&b, gk, lda), gm)
                                  : nir_iadd(&b, nir_imul(&b, gm, lda), gk);
            val = nir_load_ssbo(&b, 1, ab_bits, bufA,
                                nir_imul_imm(&b, nir_iadd(&b, a_batch, idx_el), static_cast<int>(ab_eb)),
                                .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                .align_mul = ab_eb);
         } else {
            nir_def *ok = nir_iand(&b, nir_ult(&b, gm, M), nir_ult(&b, gk, K));
            nir_if *aif = nir_push_if(&b, ok);
            nir_def *idx_el = key.trans_a
                                  ? nir_iadd(&b, nir_imul(&b, gk, lda), gm)
                                  : nir_iadd(&b, nir_imul(&b, gm, lda), gk);
            nir_def *lv = nir_load_ssbo(&b, 1, ab_bits, bufA,
                                        nir_imul_imm(&b, nir_iadd(&b, a_batch, idx_el), static_cast<int>(ab_eb)),
                                        .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                        .align_mul = ab_eb);
            nir_push_else(&b, aif);
            nir_def *zv = nir_imm_zero(&b, 1, ab_bits);
            nir_pop_if(&b, aif);
            val = nir_if_phi(&b, lv, zv);
         }
         nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsAStride)), c);
         nir_store_shared(&b, val, nir_imul_imm(&b, lds_el, static_cast<int>(ab_eb)),
                          .write_mask = 1, .align_mul = ab_eb);
      }
   }

   /* 2. Cooperatively load shB (2048 elems / 128 threads = 16 elems/thread). */
   if (fast_bt_colmajor && ab_eb == 2u) {
      /* Fast vectorized NT (B is [N,K] row-major -> shB[64 N][32 K] read as col-major WMMA B!). */
      for (uint32_t it = 0; it < 2u; ++it) {
         nir_def *vec_idx = nir_iadd_imm(&b, tid, static_cast<int>(it * 128u));
         nir_def *r = nir_ushr_imm(&b, vec_idx, 2u);            /* 0..63 (N) */
         nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, vec_idx, 3u), 3u); /* 0,8,16,24 (K) */
         nir_def *gn = nir_iadd(&b, tile_n_base, r);
         nir_def *gk = nir_iadd(&b, k0, c);
         nir_def *b_el = nir_iadd(&b, b_batch, nir_iadd(&b, nir_imul(&b, gn, ldb), gk));
         nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufB, nir_ishl_imm(&b, b_el, 1u),
                                     .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                     .align_mul = 16);
         nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsBStride)), c);
         nir_store_shared(&b, v4, nir_iadd_imm(&b, nir_ishl_imm(&b, lds_el, 1u), static_cast<int>(shB_off)),
                          .write_mask = 0xF, .align_mul = 16);
      }
   } else if (fast_bt_colmajor && ab_eb == 1u) {
      nir_def *r = nir_ushr_imm(&b, tid, 1u);             /* 0..63 (N) */
      nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 1u), 4u); /* 0 or 16 (K) */
      nir_def *gn = nir_iadd(&b, tile_n_base, r);
      nir_def *gk = nir_iadd(&b, k0, c);
      nir_def *b_el = nir_iadd(&b, b_batch, nir_iadd(&b, nir_imul(&b, gn, ldb), gk));
      nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufB, b_el,
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 16);
      nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsBStride)), c);
      nir_store_shared(&b, v4, nir_iadd_imm(&b, lds_el, static_cast<int>(shB_off)),
                       .write_mask = 0xF, .align_mul = 16);
   } else if (key.aligned_64x64x32 && !key.trans_b && ab_eb == 2u) {
      for (uint32_t it = 0; it < 2u; ++it) {
         nir_def *vec_idx = nir_iadd_imm(&b, tid, static_cast<int>(it * 128u));
         nir_def *r = nir_ushr_imm(&b, vec_idx, 3u);            /* 0..31 */
         nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, vec_idx, 7u), 3u); /* 0,8..56 */
         nir_def *gk = nir_iadd(&b, k0, r);
         nir_def *gn = nir_iadd(&b, tile_n_base, c);
         nir_def *b_el = nir_iadd(&b, b_batch, nir_iadd(&b, nir_imul(&b, gk, ldb), gn));
         nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufB, nir_ishl_imm(&b, b_el, 1u),
                                     .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                     .align_mul = 16);
         nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsBStride)), c);
         nir_store_shared(&b, v4, nir_iadd_imm(&b, nir_ishl_imm(&b, lds_el, 1u), static_cast<int>(shB_off)),
                          .write_mask = 0xF, .align_mul = 16);
      }
   } else if (key.aligned_64x64x32 && !key.trans_b && ab_eb == 1u) {
      nir_def *r = nir_ushr_imm(&b, tid, 2u);             /* 0..31 (K) */
      nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 3u), 4u); /* 0,16,32,48 (N) */
      nir_def *gk = nir_iadd(&b, k0, r);
      nir_def *gn = nir_iadd(&b, tile_n_base, c);
      nir_def *b_el = nir_iadd(&b, b_batch, nir_iadd(&b, nir_imul(&b, gk, ldb), gn));
      nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufB, b_el,
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 16);
      nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsBStride)), c);
      nir_store_shared(&b, v4, nir_iadd_imm(&b, lds_el, static_cast<int>(shB_off)),
                       .write_mask = 0xF, .align_mul = 16);
   } else {
      for (uint32_t it = 0; it < 16u; ++it) {
         nir_def *el = nir_iadd_imm(&b, tid, static_cast<int>(it * 128u));
         nir_def *r = nir_ushr_imm(&b, el, 6u);   /* 0..31 */
         nir_def *c = nir_iand_imm(&b, el, 63u);  /* 0..63 */
         nir_def *gk = nir_iadd(&b, k0, r);
         nir_def *gn = nir_iadd(&b, tile_n_base, c);
         nir_def *val = nullptr;
         if (key.aligned_64x64x32) {
            nir_def *idx_el = key.trans_b
                                  ? nir_iadd(&b, nir_imul(&b, gn, ldb), gk)
                                  : nir_iadd(&b, nir_imul(&b, gk, ldb), gn);
            val = nir_load_ssbo(&b, 1, ab_bits, bufB,
                                nir_imul_imm(&b, nir_iadd(&b, b_batch, idx_el), static_cast<int>(ab_eb)),
                                .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                .align_mul = ab_eb);
         } else {
            nir_def *ok = nir_iand(&b, nir_ult(&b, gk, K), nir_ult(&b, gn, N));
            nir_if *bif = nir_push_if(&b, ok);
            nir_def *idx_el = key.trans_b
                                  ? nir_iadd(&b, nir_imul(&b, gn, ldb), gk)
                                  : nir_iadd(&b, nir_imul(&b, gk, ldb), gn);
            nir_def *lv = nir_load_ssbo(&b, 1, ab_bits, bufB,
                                        nir_imul_imm(&b, nir_iadd(&b, b_batch, idx_el), static_cast<int>(ab_eb)),
                                        .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                        .align_mul = ab_eb);
            nir_push_else(&b, bif);
            nir_def *zv = nir_imm_zero(&b, 1, ab_bits);
            nir_pop_if(&b, bif);
            val = nir_if_phi(&b, lv, zv);
         }
         nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsBStride)), c);
         nir_store_shared(&b, val,
                          nir_iadd_imm(&b, nir_imul_imm(&b, lds_el, static_cast<int>(ab_eb)), static_cast<int>(shB_off)),
                          .write_mask = 1, .align_mul = ab_eb);
      }
   }

   meta_emit_wg_shared_barrier(b);

   /* 3. Two 16-element K-steps x 2x2 WMMA tiles = 8 native GFX12 v_wmma ops per K-tile! */
   nir_variable *a_frag[2] = {
       nir_local_variable_create(b.impl, glsl_cmat_type(&da_desc), "a0"),
       nir_local_variable_create(b.impl, glsl_cmat_type(&da_desc), "a1"),
   };
   nir_variable *b_frag[2] = {
       nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b0"),
       nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b1"),
   };

   for (uint32_t kk = 0; kk < 32u; kk += 16u) {
      for (uint32_t rm = 0; rm < 2u; ++rm) {
         nir_def *row_a = nir_iadd_imm(&b, sg_m, static_cast<int>(rm * 16u));
         nir_def *off_a = nir_imul_imm(&b, nir_iadd_imm(&b, nir_imul_imm(&b, row_a, static_cast<int>(kLdsAStride)),
                                                        static_cast<int>(kk)),
                                       static_cast<int>(ab_eb));
         nir_deref_instr *dst_a = nir_build_deref_var(&b, a_frag[rm]);
         nir_deref_instr *src_a = nir_build_deref_cast(&b, off_a, nir_var_mem_shared,
                                                       glsl_scalar_type(ab_elem), ab_eb);
         nir_cmat_load(&b, &dst_a->def, &src_a->def, nir_imm_int(&b, static_cast<int>(kLdsAStride)),
                       .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      }
      for (uint32_t rn = 0; rn < 2u; ++rn) {
         nir_def *col_b = nir_iadd_imm(&b, sg_n, static_cast<int>(rn * 16u));
         nir_def *b_lds_el = fast_bt_colmajor
                                 ? nir_iadd_imm(&b, nir_imul_imm(&b, col_b, static_cast<int>(kLdsBStride)),
                                                static_cast<int>(kk))
                                 : nir_iadd(&b, nir_imm_int(&b, static_cast<int>(kk * kLdsBStride)), col_b);
         nir_def *off_b = nir_iadd_imm(&b, nir_imul_imm(&b, b_lds_el, static_cast<int>(ab_eb)),
                                       static_cast<int>(shB_off));
         nir_deref_instr *dst_b = nir_build_deref_var(&b, b_frag[rn]);
         nir_deref_instr *src_b = nir_build_deref_cast(&b, off_b, nir_var_mem_shared,
                                                       glsl_scalar_type(ab_elem), ab_eb);
         nir_cmat_load(&b, &dst_b->def, &src_b->def, nir_imm_int(&b, static_cast<int>(kLdsBStride)),
                       .matrix_layout = fast_bt_colmajor ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR
                                                         : GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      }
      for (uint32_t rm = 0; rm < 2u; ++rm) {
         for (uint32_t rn = 0; rn < 2u; ++rn) {
            nir_deref_instr *da = nir_build_deref_var(&b, a_frag[rm]);
            nir_deref_instr *db = nir_build_deref_var(&b, b_frag[rn]);
            nir_deref_instr *dc = nir_build_deref_var(&b, acc[rm][rn]);
            nir_cmat_muladd(&b, &dc->def, &da->def, &db->def, &dc->def,
                            .saturate = false,
                            .cmat_signed_mask = static_cast<nir_cmat_signed>(signed_mask));
         }
      }
   }

   meta_emit_wg_shared_barrier(b);
   nir_store_var(&b, k0_var, nir_iadd_imm(&b, k0, 32), 1);
   nir_pop_loop(&b, k_loop);

   /* 4. Epilogue: store each 16x16 accumulator through subgroup-private shOut[sg*256] to bufD. */
   nir_def *sg_out_byte = nir_iadd_imm(&b, nir_ishl_imm(&b, sg, 10u), static_cast<int>(shOut_off));
   for (uint32_t rm = 0; rm < 2u; ++rm) {
      for (uint32_t rn = 0; rn < 2u; ++rn) {
         nir_deref_instr *dc = nir_build_deref_var(&b, acc[rm][rn]);
         nir_deref_instr *dst_lds = nir_build_deref_cast(&b, sg_out_byte, nir_var_mem_shared,
                                                         glsl_scalar_type(acc_elem), 4u);
         nir_cmat_store(&b, &dst_lds->def, &dc->def, nir_imm_int(&b, 16),
                        .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         meta_emit_sg_shared_barrier(b);

         nir_def *base_m = nir_iadd(&b, tile_m_base, nir_iadd_imm(&b, sg_m, static_cast<int>(rm * 16u)));
         nir_def *base_n = nir_iadd(&b, tile_n_base, nir_iadd_imm(&b, sg_n, static_cast<int>(rn * 16u)));
         for (uint32_t it = 0; it < 8u; ++it) {
            nir_def *e = nir_iadd_imm(&b, lane, static_cast<int>(it * 32u));
            nir_def *lr = nir_ushr_imm(&b, e, 4u);
            nir_def *lc = nir_iand_imm(&b, e, 15u);
            nir_def *gm = nir_iadd(&b, base_m, lr);
            nir_def *gn = nir_iadd(&b, base_n, lc);
            nir_def *raw = nir_load_shared(&b, 1, 32, nir_iadd(&b, sg_out_byte, nir_ishl_imm(&b, e, 2u)),
                                           .align_mul = 4);
            auto emit_store = [&]() {
               nir_def *acc_v = raw;
               if (key.has_bias && bufBias && acc_elem == GLSL_TYPE_FLOAT) {
                  nir_def *bv = nir_load_ssbo(&b, 1, 32, bufBias, nir_ishl_imm(&b, gn, 2u),
                                              .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                              .align_mul = 4);
                  acc_v = nir_fadd(&b, acc_v, bv);
               }
               if (key.apply_relu && acc_elem == GLSL_TYPE_FLOAT) {
                  acc_v = nir_fmax(&b, acc_v, nir_imm_float(&b, 0.0f));
               }
               nir_def *out_val = acc_v;
               if (out_eb == 2u) {
                  out_val = (key.dtype == GM_WMMA_DTYPE_BF16) ? nir_f2bf(&b, acc_v) : nir_f2f16(&b, acc_v);
               }
               nir_def *d_el = nir_iadd(&b, d_batch, nir_iadd(&b, nir_imul(&b, gm, ldd), gn));
               nir_store_ssbo(&b, out_val, bufD, nir_imul_imm(&b, d_el, static_cast<int>(out_eb)),
                              .write_mask = 1, .align_mul = out_eb);
            };
            if (key.aligned_64x64x32) {
               emit_store();
            } else {
               nir_if *dif = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gm, M), nir_ult(&b, gn, N)));
               emit_store();
               nir_pop_if(&b, dif);
            }
         }
         meta_emit_sg_shared_barrier(b);
      }
   }
   return b.shader;
}

gm_aco_compiled_shader
gm_meta_compile_mlx_gemm_wmma(enum radeon_family family,
                              const gm_mlx_wmma_nir_key &key,
                              const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }
   nir_shader *nir = gm_meta_build_mlx_gemm_wmma_nir(&nir_opts, key);
   gm_aco_compute_compile_options copts;
   copts.family = family;
   copts.requires_simdgroup_32 = true;
   copts.record_asm = opts.record_asm;
   copts.record_ir = opts.record_ir;
   gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
   ralloc_free(nir);
   return res;
}

nir_shader *
gm_meta_build_mlfg_wmma_block_nir(const nir_shader_compiler_options *nir_opts, bool fp8_weights)
{
   if (!nir_opts)
      return nullptr;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  fp8_weights ? "gm_meta_mlfg_wmma_fp8"
                                                              : "gm_meta_mlfg_wmma_f16");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = 32;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.api_subgroup_size = 32;
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.shared_size = 2048u; /* shA(512B) + shB(512B) + shOut(1024B) */
   b.shader->info.num_ssbos = 5;

   nir_def *inFeat = meta_slot_handle(b, 0u);
   nir_def *weights = meta_slot_handle(b, 1u);
   nir_def *biasBuf = meta_slot_handle(b, 2u);
   nir_def *outFeat = meta_slot_handle(b, 3u);
   nir_def *pc = meta_slot_handle(b, 4u);

   nir_def *num_tiles = meta_load_ssbo_u32(b, pc, 0u);
   nir_def *wt_off = meta_load_ssbo_u32(b, pc, 4u);
   nir_def *bias_off = meta_load_ssbo_u32(b, pc, 8u);
   nir_def *layer_flags = meta_load_ssbo_u32(b, pc, 12u);
   nir_def *dequant_scale = meta_load_ssbo_u32(b, pc, 20u);

   nir_def *tile = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_if *valid = nir_push_if(&b, nir_ult(&b, tile, num_tiles));

   nir_def *base_el = nir_ishl_imm(&b, tile, 8u); /* tile * 256 */
   /* Load 256 FP16 activations into LDS @ 0 and 256 weights into LDS @ 512. */
   for (uint32_t it = 0; it < 8u; ++it) {
      nir_def *e = nir_iadd_imm(&b, lane, static_cast<int>(it * 32u));
      nir_def *a16 = nir_load_ssbo(&b, 1, 16, inFeat, nir_ishl_imm(&b, nir_iadd(&b, base_el, e), 1u),
                                   .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                   .align_mul = 2);
      nir_store_shared(&b, a16, nir_ishl_imm(&b, e, 1u), .write_mask = 1, .align_mul = 2);

      nir_def *w_idx = nir_iadd(&b, wt_off, e);
      nir_def *w16 = nullptr;
      if (fp8_weights) {
         nir_def *wu8 = nir_load_ssbo(&b, 1, 8, weights, w_idx,
                                      .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                      .align_mul = 1);
         nir_def *wf = nir_fmul(&b, nir_i2f32(&b, nir_i2i32(&b, wu8)), dequant_scale);
         w16 = nir_f2f16(&b, wf);
      } else {
         w16 = nir_load_ssbo(&b, 1, 16, weights, nir_ishl_imm(&b, w_idx, 1u),
                             .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                             .align_mul = 2);
      }
      nir_store_shared(&b, w16, nir_iadd_imm(&b, nir_ishl_imm(&b, e, 1u), 512), .write_mask = 1, .align_mul = 2);
   }
   meta_emit_sg_shared_barrier(b);

   struct glsl_cmat_description da_d{};
   da_d.rows = 16; da_d.cols = 16; da_d.element_type = static_cast<uint16_t>(GLSL_TYPE_FLOAT16);
   da_d.scope = SCOPE_SUBGROUP; da_d.use = GLSL_CMAT_USE_A;
   struct glsl_cmat_description db_d{};
   db_d.rows = 16; db_d.cols = 16; db_d.element_type = static_cast<uint16_t>(GLSL_TYPE_FLOAT16);
   db_d.scope = SCOPE_SUBGROUP; db_d.use = GLSL_CMAT_USE_B;
   struct glsl_cmat_description dc_d{};
   dc_d.rows = 16; dc_d.cols = 16; dc_d.element_type = static_cast<uint16_t>(GLSL_TYPE_FLOAT);
   dc_d.scope = SCOPE_SUBGROUP; dc_d.use = GLSL_CMAT_USE_ACCUMULATOR;
   nir_variable *va = nir_local_variable_create(b.impl, glsl_cmat_type(&da_d), "mlfg_a");
   nir_variable *vb = nir_local_variable_create(b.impl, glsl_cmat_type(&db_d), "mlfg_b");
   nir_variable *vc = nir_local_variable_create(b.impl, glsl_cmat_type(&dc_d), "mlfg_c");
   nir_deref_instr *da = nir_build_deref_var(&b, va);
   nir_deref_instr *db = nir_build_deref_var(&b, vb);
   nir_deref_instr *dc = nir_build_deref_var(&b, vc);
   nir_cmat_construct(&b, &dc->def, nir_imm_float(&b, 0.0f));
   nir_deref_instr *sa = nir_build_deref_cast(&b, nir_imm_int(&b, 0), nir_var_mem_shared, glsl_float16_t_type(), 2u);
   nir_deref_instr *sb = nir_build_deref_cast(&b, nir_imm_int(&b, 512), nir_var_mem_shared, glsl_float16_t_type(), 2u);
   nir_cmat_load(&b, &da->def, &sa->def, nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &db->def, &sb->def, nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_muladd(&b, &dc->def, &da->def, &db->def, &dc->def,
                   .saturate = false, .cmat_signed_mask = static_cast<nir_cmat_signed>(0));
   nir_deref_instr *so = nir_build_deref_cast(&b, nir_imm_int(&b, 1024), nir_var_mem_shared, glsl_float_type(), 4u);
   nir_cmat_store(&b, &so->def, &dc->def, nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   meta_emit_sg_shared_barrier(b);

   nir_def *do_relu = nir_ine_imm(&b, nir_iand_imm(&b, layer_flags, 1u), 0);
   nir_def *do_res = nir_ine_imm(&b, nir_iand_imm(&b, layer_flags, 2u), 0);
   for (uint32_t it = 0; it < 8u; ++it) {
      nir_def *e = nir_iadd_imm(&b, lane, static_cast<int>(it * 32u));
      nir_def *col = nir_iand_imm(&b, e, 15u);
      nir_def *v = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, nir_ishl_imm(&b, e, 2u), 1024), .align_mul = 4);
      nir_def *bv = nir_load_ssbo(&b, 1, 32, biasBuf, nir_ishl_imm(&b, nir_iadd(&b, bias_off, col), 2u),
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 4);
      v = nir_fadd(&b, v, bv);
      nir_def *in16 = nir_load_shared(&b, 1, 16, nir_ishl_imm(&b, e, 1u), .align_mul = 2);
      v = nir_bcsel(&b, do_res, nir_fadd(&b, v, nir_f2f32(&b, in16)), v);
      v = nir_bcsel(&b, do_relu, nir_fmax(&b, v, nir_imm_float(&b, 0.0f)), v);
      nir_store_ssbo(&b, nir_f2f16(&b, v), outFeat, nir_ishl_imm(&b, nir_iadd(&b, base_el, e), 1u),
                     .write_mask = 1, .align_mul = 2);
   }
   nir_pop_if(&b, valid);
   return b.shader;
}

nir_shader *
gm_meta_build_spatial_denoise_nir(const nir_shader_compiler_options *nir_opts)
{
   if (!nir_opts)
      return nullptr;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_meta_spatial_denoise_5x5");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 4;

   /* Slot 0: params { uint width, height, flags; float luma_sigma; }
    * Slot 1: input RGBA32F linear buffer, Slot 2: guide depth FP32 buffer, Slot 3: output RGBA32F */
   nir_def *pc = meta_slot_handle(b, 0u);
   nir_def *in_col = meta_slot_handle(b, 1u);
   nir_def *in_dep = meta_slot_handle(b, 2u);
   nir_def *out_col = meta_slot_handle(b, 3u);

   nir_def *w = meta_load_ssbo_u32(b, pc, 0u);
   nir_def *h = meta_load_ssbo_u32(b, pc, 4u);
   nir_def *sigma = nir_fmax(&b, meta_load_ssbo_u32(b, pc, 12u), nir_imm_float(&b, 1e-4f));

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   nir_if *ib = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, w), nir_ult(&b, gy, h)));
   nir_def *cidx = nir_iadd(&b, nir_imul(&b, gy, w), gx);
   nir_def *center = nir_load_ssbo(&b, 4, 32, in_col, nir_ishl_imm(&b, cidx, 4u),
                                   .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                   .align_mul = 16);
   nir_def *cdep = nir_load_ssbo(&b, 1, 32, in_dep, nir_ishl_imm(&b, cidx, 2u),
                                 .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                 .align_mul = 4);

   nir_def *acc_rgb = center;
   nir_def *acc_w = nir_imm_float(&b, 1.0f);
   static constexpr int kOffsets[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
   nir_def *w_m1 = nir_iadd_imm(&b, w, -1);
   nir_def *h_m1 = nir_iadd_imm(&b, h, -1);
   for (int k = 0; k < 4; ++k) {
      nir_def *nx = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, gx, kOffsets[k][0]), nir_imm_int(&b, 0)), w_m1);
      nir_def *ny = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, gy, kOffsets[k][1]), nir_imm_int(&b, 0)), h_m1);
      nir_def *nidx = nir_iadd(&b, nir_imul(&b, ny, w), nx);
      nir_def *nc = nir_load_ssbo(&b, 4, 32, in_col, nir_ishl_imm(&b, nidx, 4u),
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 16);
      nir_def *nd = nir_load_ssbo(&b, 1, 32, in_dep, nir_ishl_imm(&b, nidx, 2u),
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 4);
      nir_def *dd = nir_fabs(&b, nir_fsub(&b, nd, cdep));
      nir_def *wt = nir_fdiv(&b, nir_imm_float(&b, 0.5f), nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fdiv(&b, dd, sigma)));
      acc_rgb = nir_fadd(&b, acc_rgb, nir_fmul(&b, nc, wt));
      acc_w = nir_fadd(&b, acc_w, wt);
   }
   nir_def *res = nir_fdiv(&b, acc_rgb, acc_w);
   nir_store_ssbo(&b, res, out_col, nir_ishl_imm(&b, cidx, 4u), .write_mask = 0xF, .align_mul = 16);
   nir_pop_if(&b, ib);
   return b.shader;
}

nir_shader *
gm_meta_build_temporal_denoise_nir(const nir_shader_compiler_options *nir_opts)
{
   if (!nir_opts)
      return nullptr;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_meta_temporal_denoise");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 4;

   /* Slot 0: params { uint width, height; float alpha; uint reset; }
    * Slot 1: cur RGBA32F, Slot 2: history RGBA32F, Slot 3: out RGBA32F */
   nir_def *pc = meta_slot_handle(b, 0u);
   nir_def *cur_buf = meta_slot_handle(b, 1u);
   nir_def *hist_buf = meta_slot_handle(b, 2u);
   nir_def *out_buf = meta_slot_handle(b, 3u);

   nir_def *w = meta_load_ssbo_u32(b, pc, 0u);
   nir_def *h = meta_load_ssbo_u32(b, pc, 4u);
   nir_def *alpha = nir_fsat(&b, meta_load_ssbo_u32(b, pc, 8u));
   nir_def *reset = nir_ine_imm(&b, meta_load_ssbo_u32(b, pc, 12u), 0);

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   nir_if *ib = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, w), nir_ult(&b, gy, h)));
   nir_def *off = nir_ishl_imm(&b, nir_iadd(&b, nir_imul(&b, gy, w), gx), 4u);
   nir_def *cur = nir_load_ssbo(&b, 4, 32, cur_buf, off,
                                .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                .align_mul = 16);
   nir_def *hist = nir_load_ssbo(&b, 4, 32, hist_buf, off,
                                 .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                 .align_mul = 16);
   nir_def *eff_a = nir_bcsel(&b, reset, nir_imm_float(&b, 1.0f), alpha);
   nir_def *blended = nir_fadd(&b, nir_fmul(&b, cur, eff_a),
                               nir_fmul(&b, hist, nir_fsub(&b, nir_imm_float(&b, 1.0f), eff_a)));
   nir_store_ssbo(&b, blended, out_buf, off, .write_mask = 0xF, .align_mul = 16);
   nir_pop_if(&b, ib);
   return b.shader;
}

nir_shader *
gm_meta_build_mps_conv2d_wmma_nir(const nir_shader_compiler_options *nir_opts,
                                  bool bfloat16,
                                  uint32_t epilogue_mode)
{
   /* MPS 1x1/im2col Conv2D maps onto our Wave32 16x16x16 cooperative-matrix GEMM layout
    * with real per-channel FP32 bias addition (bit 1) and ReLU clamp (bit 0). */
   gm_mlx_wmma_nir_key key{};
   key.dtype = bfloat16 ? GM_WMMA_DTYPE_BF16 : GM_WMMA_DTYPE_FP16;
   key.aligned_64x64x32 = false;
   key.apply_relu = (epilogue_mode & 1u) != 0u;
   key.has_bias = (epilogue_mode & 2u) != 0u;
   key.output_fp32 = (epilogue_mode & 4u) != 0u;
   nir_shader *s = gm_meta_build_mlx_gemm_wmma_nir(nir_opts, key);
   if (s)
      s->info.name = ralloc_strdup(s, bfloat16 ? "gm_meta_mps_conv2d_bf16" : "gm_meta_mps_conv2d_f16");
   return s;
}
