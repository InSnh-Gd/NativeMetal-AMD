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
   const unsigned ab_bits = ab_eb * 8u;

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
