// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Class A pure nir_builder GFX12 GPU Indirect Command Buffer (ICB) expander shaders
// ("icb_expand_compute" and "icb_expand_draw") with zero SPIR-V at build or run time.
#include "gm_nir_meta_internal.h"

using namespace gm::meta_detail;

namespace {

/* GFX12 PM4 Type-3 packet & register encoding constants (matching Garnet gm_native_icb.h). */
constexpr uint32_t kIcbMagic                    = 0x4E494342u; /* 'NICB' */
constexpr uint32_t kIcbComputeSlotBytes         = 384u;
constexpr uint32_t kIcbDrawSlotBytes            = 640u;
constexpr uint32_t kIcbComputePsoBytes          = 64u;
constexpr uint32_t kIcbRenderPsoBytes           = 96u;
constexpr uint32_t kIcbStageTableStrideBytes    = 512u;
constexpr uint32_t kIcbComputeSlotPm4Dw         = 56u;
constexpr uint32_t kIcbDrawSlotPm4Dw            = 96u;
constexpr uint32_t kIcbChainTailDw              = 8u;
constexpr uint32_t kIcbMaxLdsBytes              = 65536u;

constexpr uint32_t kFlagInheritPipe             = 1u << 0;
constexpr uint32_t kFlagInheritBufs             = 1u << 1;
constexpr uint32_t kFlagUseIndirectRange        = 1u << 2;

constexpr uint32_t kSlotFlagPipelineSet         = 1u << 0;
constexpr uint32_t kSlotFlagInvalid             = 1u << 1;
constexpr uint32_t kSlotFlagBarrier             = 1u << 2;
constexpr uint32_t kSlotFlagDisabled            = 1u << 4;

constexpr uint32_t kPsoFlagValid                = 1u << 0;
constexpr uint32_t kPsoFlagHasVrsExport         = 1u << 3;

constexpr uint32_t kPkt3Nop1                    = 0xFFFF1000u;
constexpr uint32_t kOpNop                       = 0x10u;
constexpr uint32_t kOpDispatchDirect            = 0x15u;
constexpr uint32_t kOpDrawIndex2                = 0x27u;
constexpr uint32_t kOpDrawIndexAuto             = 0x2Du;
constexpr uint32_t kOpNumInstances              = 0x2Fu;
constexpr uint32_t kOpIndirectBuffer            = 0x3Fu;
constexpr uint32_t kOpEventWrite                = 0x46u;
constexpr uint32_t kOpReleaseMem                = 0x49u;
constexpr uint32_t kOpAcquireMem                = 0x58u;
constexpr uint32_t kOpSetShReg                  = 0x76u;
constexpr uint32_t kOpSetUcfgReg                = 0x79u;
constexpr uint32_t kOpSetUcfgRegIdx             = 0x7Au;

constexpr uint32_t kDispInitiatorW32            = 0x00008045u; /* PARTIAL_TG_EN = 0 */
constexpr uint32_t kDispInitiatorW64            = 0x00000045u; /* PARTIAL_TG_EN = 0 */
constexpr uint32_t kEventCsPartialFlush         = 0x00000407u;
constexpr uint32_t kEventBopTs                  = 0x00000528u;
constexpr uint32_t kGcrCntlL0Coherent           = 0x00000180u;
constexpr uint32_t kIbCntlChainValid            = (1u << 20) | (1u << 23);

constexpr uint32_t pkt3_cs(uint32_t op, uint32_t cnt_m1) {
   return (3u << 30) | ((cnt_m1 & 0x3FFFu) << 16) | ((op & 0xFFu) << 8) | 2u;
}
constexpr uint32_t pkt3_gfx(uint32_t op, uint32_t cnt_m1) {
   return (3u << 30) | ((cnt_m1 & 0x3FFFu) << 16) | ((op & 0xFFu) << 8);
}
constexpr uint32_t sh_off(uint32_t byte_addr) { return (byte_addr - 0x0000B000u) >> 2; }
constexpr uint32_t ucfg_off(uint32_t byte_addr) { return (byte_addr - 0x00030000u) >> 2; }

void
store_dw(nir_builder &b, nir_def *base_va, nir_def *dw_idx, nir_def *val)
{
   nir_def *off64 = nir_ishl_imm(&b, nir_u2u64(&b, dw_idx), 2);
   nir_store_global(&b, val, nir_iadd(&b, base_va, off64), .write_mask = 1, .align_mul = 4);
}

void
emit_dw(nir_builder &b, nir_def *base_va, nir_variable *cur, nir_def *val)
{
   nir_def *idx = nir_load_var(&b, cur);
   store_dw(b, base_va, idx, val);
   nir_store_var(&b, cur, nir_iadd_imm(&b, idx, 1), 1);
}

void
emit_sh_reg_1(nir_builder &b, nir_def *base_va, nir_variable *cur, bool is_cs,
              uint32_t reg_addr, nir_def *val)
{
   emit_dw(b, base_va, cur, nir_imm_int(&b, static_cast<int>(is_cs ? pkt3_cs(kOpSetShReg, 1u)
                                                                   : pkt3_gfx(kOpSetShReg, 1u))));
   emit_dw(b, base_va, cur, nir_imm_int(&b, static_cast<int>(sh_off(reg_addr))));
   emit_dw(b, base_va, cur, val);
}

void
emit_ucfg_1(nir_builder &b, nir_def *base_va, nir_variable *cur, uint32_t reg_addr, nir_def *val)
{
   emit_dw(b, base_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpSetUcfgReg, 1u))));
   emit_dw(b, base_va, cur, nir_imm_int(&b, static_cast<int>(ucfg_off(reg_addr))));
   emit_dw(b, base_va, cur, val);
}

void
emit_ucfg_idx_1(nir_builder &b, nir_def *base_va, nir_variable *cur, uint32_t reg_addr,
                uint32_t idx_sel, nir_def *val)
{
   emit_dw(b, base_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpSetUcfgRegIdx, 1u))));
   emit_dw(b, base_va, cur, nir_imm_int(&b, static_cast<int>(ucfg_off(reg_addr) | (idx_sel << 28))));
   emit_dw(b, base_va, cur, val);
}

void
emit_nop_window(nir_builder &b, nir_def *base_va, nir_def *start_dw, uint32_t total_dw, bool is_cs)
{
   nir_def *rem = nir_isub(&b, nir_imm_int(&b, static_cast<int>(total_dw)), start_dw);
   nir_if *has_rem = nir_push_if(&b, nir_ugt_imm(&b, rem, 0));
   {
      nir_if *one_dw = nir_push_if(&b, nir_ieq_imm(&b, rem, 1));
      {
         store_dw(b, base_va, start_dw, nir_imm_int(&b, static_cast<int>(kPkt3Nop1)));
      }
      nir_push_else(&b, one_dw);
      {
         nir_def *cnt_m1 = nir_iadd_imm(&b, rem, -2);
         nir_def *hdr = nir_ior_imm(
             &b, nir_ishl_imm(&b, nir_iand_imm(&b, cnt_m1, 0x3FFF), 16),
             static_cast<int>((3u << 30) | (kOpNop << 8) | (is_cs ? 2u : 0u)));
         store_dw(b, base_va, start_dw, hdr);
         nir_variable *zi = nir_local_variable_create(b.impl, glsl_uint_type(), "nop_zi");
         nir_store_var(&b, zi, nir_iadd_imm(&b, start_dw, 1), 1);
         nir_loop *lp = nir_push_loop(&b);
         nir_def *i = nir_load_var(&b, zi);
         nir_if *done = nir_push_if(&b, nir_uge_imm(&b, i, total_dw));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, done);
         store_dw(b, base_va, i, nir_imm_int(&b, 0));
         nir_store_var(&b, zi, nir_iadd_imm(&b, i, 1), 1);
         nir_pop_loop(&b, lp);
      }
      nir_pop_if(&b, one_dw);
   }
   nir_pop_if(&b, has_rem);
}

void
emit_user_data_sh_packet(nir_builder &b,
                         nir_def *dst_va,
                         nir_variable *cur,
                         bool is_cs,
                         uint32_t user_data_reg_addr,
                         nir_def *stage_va,
                         nir_def *s2_s3,
                         nir_def *inline_mask,
                         nir_def *num_user_sgprs,
                         nir_def *slot_bufs_va,
                         nir_def *inherit_bufs,
                         nir_def *parent_bufs_handle,
                         nir_def *parent_buf_count,
                         nir_def *zero_page_va)
{
   nir_def *n_sgprs = nir_umin(&b, nir_umax(&b, num_user_sgprs, nir_imm_int(&b, 2)), nir_imm_int(&b, 16));
   nir_def *hdr = nir_ior_imm(&b, nir_ishl_imm(&b, n_sgprs, 16),
                              static_cast<int>((3u << 30) | (kOpSetShReg << 8) | (is_cs ? 2u : 0u)));
   emit_dw(b, dst_va, cur, hdr);
   emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(sh_off(user_data_reg_addr))));
   emit_dw(b, dst_va, cur, nir_unpack_64_2x32_split_x(&b, stage_va));
   emit_dw(b, dst_va, cur, nir_unpack_64_2x32_split_y(&b, stage_va));

   nir_if *has_s2 = nir_push_if(&b, nir_uge_imm(&b, n_sgprs, 4));
   {
      emit_dw(b, dst_va, cur, nir_unpack_64_2x32_split_x(&b, s2_s3));
      emit_dw(b, dst_va, cur, nir_unpack_64_2x32_split_y(&b, s2_s3));

      /* Walk set bits in inline_mask (bits 0..30) and emit 64-bit buffer VAs up to n_sgprs. */
      nir_variable *rem_mask = nir_local_variable_create(b.impl, glsl_uint_type(), "rem_mask");
      nir_variable *sgpr_i = nir_local_variable_create(b.impl, glsl_uint_type(), "sgpr_i");
      nir_store_var(&b, rem_mask, nir_iand_imm(&b, inline_mask, 0x7FFFFFFF), 1);
      nir_store_var(&b, sgpr_i, nir_imm_int(&b, 4), 1);

      nir_loop *lp = nir_push_loop(&b);
      nir_def *si = nir_load_var(&b, sgpr_i);
      nir_if *done = nir_push_if(&b, nir_uge(&b, si, n_sgprs));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, done);

      nir_def *m = nir_load_var(&b, rem_mask);
      nir_variable *va_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "inline_va");
      nir_store_var(&b, va_var, zero_page_va, 1);
      nir_if *has_bit = nir_push_if(&b, nir_ine_imm(&b, m, 0));
      {
         nir_def *bit = nir_find_lsb(&b, m);
         nir_store_var(&b, rem_mask, nir_iand(&b, m, nir_iadd_imm(&b, m, -1)), 1);
         nir_def *slot_va = nir_load_global(
             &b, 1, 64, nir_iadd(&b, slot_bufs_va, nir_ishl_imm(&b, nir_u2u64(&b, bit), 3)),
             .align_mul = 8);
         nir_def *use_parent =
             nir_iand(&b, inherit_bufs, nir_iand(&b, nir_ieq_imm(&b, slot_va, 0),
                                                 nir_ult(&b, bit, parent_buf_count)));
         nir_variable *pva_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "parent_va");
         nir_store_var(&b, pva_var, zero_page_va, 1);
         nir_if *load_p = nir_push_if(&b, use_parent);
         {
            nir_def *loaded_p = nir_load_ssbo(&b, 1, 64, parent_bufs_handle, nir_ishl_imm(&b, bit, 3),
                                              .access = ACCESS_NON_WRITEABLE, .align_mul = 8);
            nir_store_var(&b, pva_var, loaded_p, 1);
         }
         nir_pop_if(&b, load_p);
         nir_def *parent_va = nir_load_var(&b, pva_var);
         nir_def *chosen = nir_bcsel(&b, nir_ine_imm(&b, slot_va, 0), slot_va, parent_va);
         nir_store_var(&b, va_var, nir_bcsel(&b, nir_ine_imm(&b, chosen, 0), chosen, zero_page_va), 1);
      }
      nir_pop_if(&b, has_bit);
      nir_def *va = nir_load_var(&b, va_var);

      emit_dw(b, dst_va, cur, nir_unpack_64_2x32_split_x(&b, va));
      emit_dw(b, dst_va, cur, nir_unpack_64_2x32_split_y(&b, va));
      nir_store_var(&b, sgpr_i, nir_iadd_imm(&b, si, 2), 1);
      nir_pop_loop(&b, lp);
   }
   nir_pop_if(&b, has_s2);
}

void
emit_ib_chain_tail_if_last_in_chunk(nir_builder &b,
                                    nir_def *chunk_idx,
                                    nir_def *local_i,
                                    nir_def *cmds_per_ib,
                                    nir_def *chunk_count,
                                    nir_def *output_slots,
                                    nir_def *out_ib_base_va,
                                    nir_def *chunk_stride_bytes,
                                    uint32_t slot_pm4_dw)
{
   nir_def *is_chain = nir_iand(
       &b, nir_ult(&b, nir_iadd_imm(&b, chunk_idx, 1), chunk_count),
       nir_ieq(&b, nir_iadd_imm(&b, local_i, 1), cmds_per_ib));
   nir_if *chain_if = nir_push_if(&b, is_chain);
   {
      nir_def *tail_va = nir_iadd(
          &b, nir_iadd(&b, out_ib_base_va, nir_imul(&b, nir_u2u64(&b, chunk_idx), chunk_stride_bytes)),
          nir_u2u64(&b, nir_imul_imm(&b, cmds_per_ib, slot_pm4_dw * 4u)));
      nir_def *next_c = nir_iadd_imm(&b, chunk_idx, 1);
      nir_def *next_va =
          nir_iadd(&b, out_ib_base_va, nir_imul(&b, nir_u2u64(&b, next_c), chunk_stride_bytes));
      nir_def *next_first_k = nir_imul(&b, next_c, cmds_per_ib);
      nir_def *next_slots = nir_umin(&b, cmds_per_ib, nir_isub(&b, output_slots, next_first_k));
      nir_def *next_chained = nir_ult(&b, nir_iadd_imm(&b, next_c, 1), chunk_count);
      nir_def *next_len_dw = nir_iadd(
          &b, nir_imul_imm(&b, next_slots, slot_pm4_dw),
          nir_bcsel(&b, next_chained, nir_imm_int(&b, static_cast<int>(kIcbChainTailDw)),
                    nir_imm_int(&b, 0)));

      for (uint32_t i = 0; i < 4u; ++i) {
         store_dw(b, tail_va, nir_imm_int(&b, static_cast<int>(i)),
                  nir_imm_int(&b, static_cast<int>(kPkt3Nop1)));
      }
      store_dw(b, tail_va, nir_imm_int(&b, 4),
               nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpIndirectBuffer, 2u))));
      store_dw(b, tail_va, nir_imm_int(&b, 5), nir_unpack_64_2x32_split_x(&b, next_va));
      store_dw(b, tail_va, nir_imm_int(&b, 6), nir_unpack_64_2x32_split_y(&b, next_va));
      store_dw(b, tail_va, nir_imm_int(&b, 7),
               nir_ior_imm(&b, nir_iand_imm(&b, next_len_dw, 0xFFFFF),
                           static_cast<int>(kIbCntlChainValid)));
   }
   nir_pop_if(&b, chain_if);
}

} // namespace

nir_shader *
gm_meta_build_icb_expand_compute_nir(const nir_shader_compiler_options *nir_opts)
{
   if (!nir_opts)
      return nullptr;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "icb_expand_compute");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 2;

   nir_def *p = meta_slot_handle(b, 0u);
   nir_def *parent_bufs = meta_slot_handle(b, 1u);

   nir_def *magic = meta_load_ssbo_u32(b, p, 0u);
   nir_def *flags = meta_load_ssbo_u32(b, p, 4u);
   nir_def *direct_loc = meta_load_ssbo_u32(b, p, 8u);
   nir_def *direct_len = meta_load_ssbo_u32(b, p, 12u);
   nir_def *max_cmds = meta_load_ssbo_u32(b, p, 16u);
   nir_def *cmds_per_ib = nir_umax(&b, meta_load_ssbo_u32(b, p, 20u), nir_imm_int(&b, 1));
   nir_def *pso_cnt = meta_load_ssbo_u32(b, p, 24u);
   nir_def *parent_pso = meta_load_ssbo_u32(b, p, 28u);
   nir_def *chunk_cnt = meta_load_ssbo_u32(b, p, 36u);
   nir_def *chunk_cap_dw = meta_load_ssbo_u32(b, p, 40u);
   nir_def *allowed_mask = meta_load_ssbo_u32(b, p, 44u);
   nir_def *slots_va = meta_load_ssbo_u64(b, p, 48u);
   nir_def *pso_va = meta_load_ssbo_u64(b, p, 56u);
   nir_def *ind_range_va = meta_load_ssbo_u64(b, p, 64u);
   nir_def *out_ib_va = meta_load_ssbo_u64(b, p, 72u);
   nir_def *out_stage_va = meta_load_ssbo_u64(b, p, 88u);
   nir_def *zero_page_va = meta_load_ssbo_u64(b, p, 96u);
   nir_def *parent_buf_cnt = meta_load_ssbo_u32(b, p, 104u);

   nir_def *use_ind = nir_ine_imm(&b, nir_iand_imm(&b, flags, kFlagUseIndirectRange), 0);
   nir_def *inherit_pipe = nir_ine_imm(&b, nir_iand_imm(&b, flags, kFlagInheritPipe), 0);
   nir_def *inherit_bufs = nir_ine_imm(&b, nir_iand_imm(&b, flags, kFlagInheritBufs), 0);

   nir_def *output_slots = nir_bcsel(&b, use_ind, max_cmds, direct_len);
   nir_def *k = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_def *run_ok = nir_iand(&b, nir_ieq_imm(&b, magic, static_cast<int>(kIcbMagic)),
                              nir_ult(&b, k, output_slots));
   nir_if *guard = nir_push_if(&b, run_ok);
   {
      nir_def *chunk_idx = nir_udiv(&b, k, cmds_per_ib);
      nir_def *local_i = nir_umod(&b, k, cmds_per_ib);
      nir_def *chunk_stride = nir_u2u64(
          &b, nir_iand_imm(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, chunk_cap_dw, 2), 255), ~255));
      nir_def *dst_va = nir_iadd(
          &b, nir_iadd(&b, out_ib_va, nir_imul(&b, nir_u2u64(&b, chunk_idx), chunk_stride)),
          nir_u2u64(&b, nir_imul_imm(&b, local_i, kIcbComputeSlotPm4Dw * 4u)));

      nir_variable *rloc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "rloc");
      nir_variable *rlen_var = nir_local_variable_create(b.impl, glsl_uint_type(), "rlen");
      nir_store_var(&b, rloc_var, direct_loc, 1);
      nir_store_var(&b, rlen_var, direct_len, 1);
      nir_if *ind_if = nir_push_if(&b, nir_iand(&b, use_ind, nir_ine_imm(&b, ind_range_va, 0)));
      {
         nir_store_var(&b, rloc_var, nir_load_global(&b, 1, 32, ind_range_va, .align_mul = 4), 1);
         nir_store_var(&b, rlen_var,
                       nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ind_range_va, 4), .align_mul = 4), 1);
      }
      nir_pop_if(&b, ind_if);
      nir_def *rloc = nir_load_var(&b, rloc_var);
      nir_def *rlen = nir_load_var(&b, rlen_var);

      nir_def *in_range = nir_iand(&b, nir_ult(&b, k, rlen),
                                   nir_iand(&b, nir_uge(&b, max_cmds, rloc),
                                            nir_ult(&b, k, nir_isub(&b, max_cmds, rloc))));
      nir_variable *emitted_ok = nir_local_variable_create(b.impl, glsl_bool_type(), "emitted_ok");
      nir_store_var(&b, emitted_ok, nir_imm_false(&b), 1);

      nir_if *range_if = nir_push_if(&b, in_range);
      {
         nir_def *src_idx = nir_iadd(&b, rloc, k);
         nir_def *s_va = nir_iadd(
             &b, slots_va, nir_imul_imm(&b, nir_u2u64(&b, src_idx), kIcbComputeSlotBytes));

         nir_def *kind = nir_load_global(&b, 1, 32, s_va, .align_mul = 4);
         nir_def *sflags = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 4), .align_mul = 4);
         nir_def *pso_id = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 8), .align_mul = 4);
         nir_def *tg_bytes = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 20), .align_mul = 4);
         nir_def *gx = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 24), .align_mul = 4);
         nir_def *gy = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 28), .align_mul = 4);
         nir_def *gz = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 32), .align_mul = 4);
         nir_def *tx = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 36), .align_mul = 4);
         nir_def *ty = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 40), .align_mul = 4);
         nir_def *tz = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 44), .align_mul = 4);

         nir_def *is_k1 = nir_ieq_imm(&b, kind, 1);
         nir_def *is_k2 = nir_ieq_imm(&b, kind, 2);
         nir_def *cmd_bit = nir_bcsel(&b, is_k2, nir_imm_int(&b, 1 << 6), nir_imm_int(&b, 1 << 5));
         nir_def *eff_pso = nir_bcsel(&b, inherit_pipe, parent_pso, pso_id);
         nir_def *pipe_ok = nir_ior(&b, inherit_pipe,
                                    nir_ine_imm(&b, nir_iand_imm(&b, sflags, kSlotFlagPipelineSet), 0));
         nir_def *tg_prod = nir_imul(&b, nir_imul(&b, tx, ty), tz);
         nir_def *slot_valid = nir_iand(
             &b, nir_ior(&b, is_k1, is_k2),
             nir_iand(&b, nir_ieq_imm(&b, nir_iand_imm(&b, sflags, kSlotFlagDisabled | kSlotFlagInvalid), 0),
                      nir_iand(&b, nir_ine_imm(&b, nir_iand(&b, allowed_mask, cmd_bit), 0),
                               nir_iand(&b, nir_iand(&b, pipe_ok, nir_ult(&b, eff_pso, pso_cnt)),
                                        nir_iand(&b, nir_ine_imm(&b, nir_imin(&b, nir_imin(&b, gx, gy), gz), 0),
                                                 nir_iand(&b, nir_ine_imm(&b, nir_imin(&b, nir_imin(&b, tx, ty), tz), 0),
                                                          nir_iand(&b, nir_ule_imm(&b, tg_prod, 1024),
                                                                   nir_iand(&b, nir_ieq_imm(&b, nir_iand_imm(&b, tg_bytes, 15), 0),
                                                                            nir_ule_imm(&b, tg_bytes, kIcbMaxLdsBytes)))))))));

         nir_if *sv_if = nir_push_if(&b, slot_valid);
         {
            nir_def *m_va = nir_iadd(
                &b, pso_va, nir_imul_imm(&b, nir_u2u64(&b, eff_pso), kIcbComputePsoBytes));
            nir_def *code_va = nir_load_global(&b, 1, 64, m_va, .align_mul = 8);
            nir_def *rsrc1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 8), .align_mul = 4);
            nir_def *rsrc2 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 12), .align_mul = 4);
            nir_def *rsrc3 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 16), .align_mul = 4);
            nir_def *limits = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 20), .align_mul = 4);
            nir_def *wave_sz = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 24), .align_mul = 4);
            nir_def *n_sgprs = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 28), .align_mul = 4);
            nir_def *in_mask = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 32), .align_mul = 4);
            nir_def *max_lds = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 36), .align_mul = 4);
            nir_def *pflags = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 52), .align_mul = 4);

            nir_def *pso_ok = nir_iand(
                &b, nir_ine_imm(&b, nir_iand_imm(&b, pflags, kPsoFlagValid), 0),
                nir_iand(&b, nir_ine_imm(&b, code_va, 0),
                         nir_iand(&b, nir_ieq_imm(&b, nir_iand_imm(&b, nir_u2u32(&b, code_va), 255), 0),
                                  nir_uge(&b, max_lds, tg_bytes))));

            nir_if *pk_if = nir_push_if(&b, pso_ok);
            {
               nir_variable *cur = nir_local_variable_create(b.impl, glsl_uint_type(), "cs_cur");
               nir_store_var(&b, cur, nir_imm_int(&b, 0), 1);

               /* Optional L0 barrier (10 dw) */
               nir_if *bar_if = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, sflags, kSlotFlagBarrier), 0));
               {
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_cs(kOpEventWrite, 0u))));
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(kEventCsPartialFlush)));
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_cs(kOpAcquireMem, 6u))));
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, 0));
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, -1));
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, 0xFF));
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, 0));
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, 0));
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, 10));
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(kGcrCntlL0Coherent)));
               }
               nir_pop_if(&b, bar_if);

               /* COMPUTE_PGM_LO / HI (4 dw) */
               nir_def *pgm_lo = nir_u2u32(&b, nir_ushr_imm(&b, code_va, 8));
               nir_def *pgm_hi = nir_iand_imm(&b, nir_u2u32(&b, nir_ushr_imm(&b, code_va, 40)), 0xFF);
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_cs(kOpSetShReg, 2u))));
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(sh_off(0x0000B830u))));
               emit_dw(b, dst_va, cur, pgm_lo);
               emit_dw(b, dst_va, cur, pgm_hi);

               /* COMPUTE_PGM_RSRC1 / RSRC2 (4 dw) */
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_cs(kOpSetShReg, 2u))));
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(sh_off(0x0000B848u))));
               emit_dw(b, dst_va, cur, rsrc1);
               emit_dw(b, dst_va, cur, rsrc2);

               /* COMPUTE_PGM_RSRC3 (3 dw) + COMPUTE_RESOURCE_LIMITS (3 dw) */
               emit_sh_reg_1(b, dst_va, cur, true, 0x0000B8A0u, rsrc3);
               emit_sh_reg_1(b, dst_va, cur, true, 0x0000B854u, limits);

               /* COMPUTE_NUM_THREAD_X / Y / Z (5 dw) */
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_cs(kOpSetShReg, 3u))));
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(sh_off(0x0000B81Cu))));
               emit_dw(b, dst_va, cur, tx);
               emit_dw(b, dst_va, cur, ty);
               emit_dw(b, dst_va, cur, tz);

               /* COMPUTE_USER_DATA_0..N (2 + n_sgprs dw) */
               nir_def *s_stage = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, s_va, 72), .align_mul = 8);
               nir_def *auto_stage = nir_bcsel(
                   &b, nir_ine_imm(&b, out_stage_va, 0),
                   nir_iadd(&b, out_stage_va, nir_imul_imm(&b, nir_u2u64(&b, k), kIcbStageTableStrideBytes)),
                   zero_page_va);
               nir_def *eff_stage = nir_bcsel(&b, nir_ine_imm(&b, s_stage, 0), s_stage, auto_stage);
               nir_def *s2_s3 = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, s_va, 80), .align_mul = 8);
               emit_user_data_sh_packet(b, dst_va, cur, true, 0x0000B900u, eff_stage, s2_s3,
                                        in_mask, n_sgprs, nir_iadd_imm(&b, s_va, 88),
                                        inherit_bufs, parent_bufs, parent_buf_cnt, zero_page_va);

               /* DISPATCH_DIRECT (5 dw, PARTIAL_TG_EN strictly 0) */
               auto div_ceil = [&](nir_def *g, nir_def *t) {
                  return nir_iadd_imm(&b, nir_udiv(&b, nir_iadd_imm(&b, g, -1), t), 1);
               };
               nir_def *dx = nir_bcsel(&b, is_k2, div_ceil(gx, tx), gx);
               nir_def *dy = nir_bcsel(&b, is_k2, div_ceil(gy, ty), gy);
               nir_def *dz = nir_bcsel(&b, is_k2, div_ceil(gz, tz), gz);
               nir_def *init_word = nir_bcsel(
                   &b, nir_ieq_imm(&b, wave_sz, 32),
                   nir_imm_int(&b, static_cast<int>(kDispInitiatorW32)),
                   nir_imm_int(&b, static_cast<int>(kDispInitiatorW64)));
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_cs(kOpDispatchDirect, 3u))));
               emit_dw(b, dst_va, cur, dx);
               emit_dw(b, dst_va, cur, dy);
               emit_dw(b, dst_va, cur, dz);
               emit_dw(b, dst_va, cur, init_word);

               emit_nop_window(b, dst_va, nir_load_var(&b, cur), kIcbComputeSlotPm4Dw, true);
               nir_store_var(&b, emitted_ok, nir_imm_true(&b), 1);
            }
            nir_pop_if(&b, pk_if);
         }
         nir_pop_if(&b, sv_if);
      }
      nir_pop_if(&b, range_if);

      nir_if *need_nop = nir_push_if(&b, nir_inot(&b, nir_load_var(&b, emitted_ok)));
      emit_nop_window(b, dst_va, nir_imm_int(&b, 0), kIcbComputeSlotPm4Dw, true);
      nir_pop_if(&b, need_nop);

      emit_ib_chain_tail_if_last_in_chunk(b, chunk_idx, local_i, cmds_per_ib, chunk_cnt,
                                          output_slots, out_ib_va, chunk_stride,
                                          kIcbComputeSlotPm4Dw);
   }
   nir_pop_if(&b, guard);
   return b.shader;
}

gm_aco_compiled_shader
gm_meta_compile_icb_expand_compute(enum radeon_family family, const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }
   nir_shader *nir = gm_meta_build_icb_expand_compute_nir(&nir_opts);
   gm_aco_compute_compile_options copts;
   copts.family = family;
   copts.record_asm = opts.record_asm;
   copts.record_ir = opts.record_ir;
   gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
   ralloc_free(nir);
   return res;
}

nir_shader *
gm_meta_build_icb_expand_draw_nir(const nir_shader_compiler_options *nir_opts)
{
   if (!nir_opts)
      return nullptr;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "icb_expand_draw");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 3;

   nir_def *p = meta_slot_handle(b, 0u);
   nir_def *parent_vtx_bufs = meta_slot_handle(b, 1u);
   nir_def *parent_frg_bufs = meta_slot_handle(b, 2u);

   nir_def *magic = meta_load_ssbo_u32(b, p, 0u);
   nir_def *flags = meta_load_ssbo_u32(b, p, 4u);
   nir_def *direct_loc = meta_load_ssbo_u32(b, p, 8u);
   nir_def *direct_len = meta_load_ssbo_u32(b, p, 12u);
   nir_def *max_cmds = meta_load_ssbo_u32(b, p, 16u);
   nir_def *cmds_per_ib = nir_umax(&b, meta_load_ssbo_u32(b, p, 20u), nir_imm_int(&b, 1));
   nir_def *pso_cnt = meta_load_ssbo_u32(b, p, 24u);
   nir_def *parent_pso = meta_load_ssbo_u32(b, p, 28u);
   nir_def *chunk_cnt = meta_load_ssbo_u32(b, p, 36u);
   nir_def *chunk_cap_dw = meta_load_ssbo_u32(b, p, 40u);
   nir_def *allowed_mask = meta_load_ssbo_u32(b, p, 44u);
   nir_def *slots_va = meta_load_ssbo_u64(b, p, 48u);
   nir_def *pso_va = meta_load_ssbo_u64(b, p, 56u);
   nir_def *ind_range_va = meta_load_ssbo_u64(b, p, 64u);
   nir_def *out_ib_va = meta_load_ssbo_u64(b, p, 72u);
   nir_def *out_stage_va = meta_load_ssbo_u64(b, p, 88u);
   nir_def *zero_page_va = meta_load_ssbo_u64(b, p, 96u);
   nir_def *parent_buf_cnt = meta_load_ssbo_u32(b, p, 104u);

   nir_def *use_ind = nir_ine_imm(&b, nir_iand_imm(&b, flags, kFlagUseIndirectRange), 0);
   nir_def *inherit_pipe = nir_ine_imm(&b, nir_iand_imm(&b, flags, kFlagInheritPipe), 0);
   nir_def *inherit_bufs = nir_ine_imm(&b, nir_iand_imm(&b, flags, kFlagInheritBufs), 0);

   nir_def *output_slots = nir_bcsel(&b, use_ind, max_cmds, direct_len);
   nir_def *k = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_def *run_ok = nir_iand(&b, nir_ieq_imm(&b, magic, static_cast<int>(kIcbMagic)),
                              nir_ult(&b, k, output_slots));
   nir_if *guard = nir_push_if(&b, run_ok);
   {
      nir_def *chunk_idx = nir_udiv(&b, k, cmds_per_ib);
      nir_def *local_i = nir_umod(&b, k, cmds_per_ib);
      nir_def *chunk_stride = nir_u2u64(
          &b, nir_iand_imm(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, chunk_cap_dw, 2), 255), ~255));
      nir_def *dst_va = nir_iadd(
          &b, nir_iadd(&b, out_ib_va, nir_imul(&b, nir_u2u64(&b, chunk_idx), chunk_stride)),
          nir_u2u64(&b, nir_imul_imm(&b, local_i, kIcbDrawSlotPm4Dw * 4u)));

      nir_variable *rloc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "rloc");
      nir_variable *rlen_var = nir_local_variable_create(b.impl, glsl_uint_type(), "rlen");
      nir_store_var(&b, rloc_var, direct_loc, 1);
      nir_store_var(&b, rlen_var, direct_len, 1);
      nir_if *ind_if = nir_push_if(&b, nir_iand(&b, use_ind, nir_ine_imm(&b, ind_range_va, 0)));
      {
         nir_store_var(&b, rloc_var, nir_load_global(&b, 1, 32, ind_range_va, .align_mul = 4), 1);
         nir_store_var(&b, rlen_var,
                       nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ind_range_va, 4), .align_mul = 4), 1);
      }
      nir_pop_if(&b, ind_if);
      nir_def *rloc = nir_load_var(&b, rloc_var);
      nir_def *rlen = nir_load_var(&b, rlen_var);

      nir_def *in_range = nir_iand(&b, nir_ult(&b, k, rlen),
                                   nir_iand(&b, nir_uge(&b, max_cmds, rloc),
                                            nir_ult(&b, k, nir_isub(&b, max_cmds, rloc))));
      nir_variable *emitted_ok = nir_local_variable_create(b.impl, glsl_bool_type(), "draw_ok");
      nir_store_var(&b, emitted_ok, nir_imm_false(&b), 1);

      nir_if *range_if = nir_push_if(&b, in_range);
      {
         nir_def *src_idx = nir_iadd(&b, rloc, k);
         nir_def *s_va = nir_iadd(
             &b, slots_va, nir_imul_imm(&b, nir_u2u64(&b, src_idx), kIcbDrawSlotBytes));

         nir_def *kind = nir_load_global(&b, 1, 32, s_va, .align_mul = 4);
         nir_def *prim_type = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 4), .align_mul = 4);
         nir_def *idx_type = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 8), .align_mul = 4);
         nir_def *sflags = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 12), .align_mul = 4);
         nir_def *pso_id = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 16), .align_mul = 4);
         nir_def *vtx_cnt = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 28), .align_mul = 4);
         nir_def *inst_cnt = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 32), .align_mul = 4);
         nir_def *first_vi = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 36), .align_mul = 4);
         nir_def *base_vtx = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 40), .align_mul = 4);
         nir_def *base_inst = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 44), .align_mul = 4);
         nir_def *max_idx = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, s_va, 48), .align_mul = 4);
         nir_def *ib_va = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, s_va, 56), .align_mul = 8);

         nir_def *is_direct = nir_ieq_imm(&b, kind, 1);
         nir_def *is_indexed = nir_ieq_imm(&b, kind, 2);
         nir_def *cmd_bit = nir_bcsel(&b, is_indexed, nir_imm_int(&b, 2), nir_imm_int(&b, 1));
         nir_def *eff_pso = nir_bcsel(&b, inherit_pipe, parent_pso, pso_id);
         nir_def *pipe_ok = nir_ior(&b, inherit_pipe,
                                    nir_ine_imm(&b, nir_iand_imm(&b, sflags, kSlotFlagPipelineSet), 0));
         nir_def *idx_elem_mask = nir_bcsel(&b, nir_ieq_imm(&b, idx_type, 1), nir_imm_int(&b, 3), nir_imm_int(&b, 1));
         nir_def *ib_ok = nir_ior(
             &b, is_direct,
             nir_iand(&b, nir_ule_imm(&b, idx_type, 1),
                      nir_iand(&b, nir_ine_imm(&b, ib_va, 0),
                               nir_ieq_imm(&b, nir_iand(&b, nir_u2u32(&b, ib_va), idx_elem_mask), 0))));
         nir_def *slot_valid = nir_iand(
             &b, nir_ior(&b, is_direct, is_indexed),
             nir_iand(&b, nir_ieq_imm(&b, nir_iand_imm(&b, sflags, kSlotFlagDisabled | kSlotFlagInvalid), 0),
                      nir_iand(&b, nir_ine_imm(&b, nir_iand(&b, allowed_mask, cmd_bit), 0),
                               nir_iand(&b, nir_iand(&b, pipe_ok, nir_ult(&b, eff_pso, pso_cnt)),
                                        nir_iand(&b, nir_ule_imm(&b, prim_type, 4),
                                                 nir_iand(&b, nir_iand(&b, nir_ine_imm(&b, vtx_cnt, 0),
                                                                       nir_ine_imm(&b, inst_cnt, 0)),
                                                          ib_ok))))));

         nir_if *sv_if = nir_push_if(&b, slot_valid);
         {
            nir_def *m_va = nir_iadd(
                &b, pso_va, nir_imul_imm(&b, nir_u2u64(&b, eff_pso), kIcbRenderPsoBytes));
            nir_def *gs_va = nir_load_global(&b, 1, 64, m_va, .align_mul = 8);
            nir_def *ps_va = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, m_va, 8), .align_mul = 8);
            nir_def *gs_r1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 16), .align_mul = 4);
            nir_def *gs_r2 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 20), .align_mul = 4);
            nir_def *gs_r3 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 24), .align_mul = 4);
            nir_def *gs_r4 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 28), .align_mul = 4);
            nir_def *ps_r1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 32), .align_mul = 4);
            nir_def *ps_r2 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 36), .align_mul = 4);
            nir_def *ps_r3 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 40), .align_mul = 4);
            nir_def *ps_r4 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 44), .align_mul = 4);
            nir_def *gs_out_cfg = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 48), .align_mul = 4);
            nir_def *gs_nsgpr = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 52), .align_mul = 4);
            nir_def *ps_nsgpr = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 56), .align_mul = 4);
            nir_def *gs_imask = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 60), .align_mul = 4);
            nir_def *ps_imask = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 64), .align_mul = 4);
            nir_def *pflags = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, m_va, 68), .align_mul = 4);

            nir_def *pso_ok = nir_iand(
                &b, nir_ine_imm(&b, nir_iand_imm(&b, pflags, kPsoFlagValid), 0),
                nir_iand(&b, nir_iand(&b, nir_ine_imm(&b, gs_va, 0), nir_ine_imm(&b, ps_va, 0)),
                         nir_iand(&b, nir_ieq_imm(&b, nir_iand_imm(&b, nir_u2u32(&b, gs_va), 255), 0),
                                  nir_ieq_imm(&b, nir_iand_imm(&b, nir_u2u32(&b, ps_va), 255), 0))));

            nir_if *pk_if = nir_push_if(&b, pso_ok);
            {
               nir_variable *cur = nir_local_variable_create(b.impl, glsl_uint_type(), "dr_cur");
               nir_store_var(&b, cur, nir_imm_int(&b, 0), 1);

               /* NGG GS shader PGM + RSRC1..4 */
               nir_def *gs_lo = nir_u2u32(&b, nir_ushr_imm(&b, gs_va, 8));
               nir_def *gs_hi = nir_iand_imm(&b, nir_u2u32(&b, nir_ushr_imm(&b, gs_va, 40)), 0xFF);
               emit_sh_reg_1(b, dst_va, cur, false, 0x0000B218u, gs_hi);
               emit_sh_reg_1(b, dst_va, cur, false, 0x0000B21Cu,
                             nir_bcsel(&b, nir_ine_imm(&b, gs_r3, 0), gs_r3, nir_imm_int(&b, static_cast<int>(0xFFFFFDFDu))));
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpSetShReg, 4u))));
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(sh_off(0x0000B220u))));
               emit_dw(b, dst_va, cur, nir_bcsel(&b, nir_ine_imm(&b, gs_r4, 0), gs_r4,
                                                 nir_imm_int(&b, static_cast<int>((127u << 16) | (1u << 11) | 0x3FFu))));
               emit_dw(b, dst_va, cur, gs_lo);
               emit_dw(b, dst_va, cur, gs_r1);
               emit_dw(b, dst_va, cur, gs_r2);

               /* PS shader PGM + RSRC1..4 + GS_OUT_CONFIG_PS */
               nir_def *ps_lo = nir_u2u32(&b, nir_ushr_imm(&b, ps_va, 8));
               nir_def *ps_hi = nir_iand_imm(&b, nir_u2u32(&b, nir_ushr_imm(&b, ps_va, 40)), 0xFF);
               emit_sh_reg_1(b, dst_va, cur, false, 0x0000B018u,
                             nir_bcsel(&b, nir_ine_imm(&b, ps_r3, 0), ps_r3, nir_imm_int(&b, 0x0000FFFF)));
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpSetShReg, 5u))));
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(sh_off(0x0000B01Cu))));
               emit_dw(b, dst_va, cur, nir_bcsel(&b, nir_ine_imm(&b, ps_r4, 0), ps_r4,
                                                 nir_imm_int(&b, static_cast<int>((1u << 10) | 0x3FFu))));
               emit_dw(b, dst_va, cur, ps_lo);
               emit_dw(b, dst_va, cur, ps_hi);
               emit_dw(b, dst_va, cur, ps_r1);
               emit_dw(b, dst_va, cur, ps_r2);
               emit_sh_reg_1(b, dst_va, cur, false, 0x0000B0C4u, gs_out_cfg);

               /* GS & PS User Data SGPRs */
               nir_def *s_vs_st = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, s_va, 64), .align_mul = 8);
               nir_def *s_ps_st = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, s_va, 72), .align_mul = 8);
               nir_def *auto_vs = nir_bcsel(
                   &b, nir_ine_imm(&b, out_stage_va, 0),
                   nir_iadd(&b, out_stage_va, nir_imul_imm(&b, nir_u2u64(&b, k), 2u * kIcbStageTableStrideBytes)),
                   zero_page_va);
               nir_def *auto_ps = nir_bcsel(
                   &b, nir_ine_imm(&b, out_stage_va, 0),
                   nir_iadd_imm(&b, auto_vs, kIcbStageTableStrideBytes), zero_page_va);
               nir_def *eff_vs_st = nir_bcsel(&b, nir_ine_imm(&b, s_vs_st, 0), s_vs_st, auto_vs);
               nir_def *eff_ps_st = nir_bcsel(&b, nir_ine_imm(&b, s_ps_st, 0), s_ps_st, auto_ps);

               emit_user_data_sh_packet(b, dst_va, cur, false, 0x0000B230u, eff_vs_st, nir_imm_int64(&b, 0),
                                        gs_imask, gs_nsgpr, nir_iadd_imm(&b, s_va, 80),
                                        inherit_bufs, parent_vtx_bufs, parent_buf_cnt, zero_page_va);
               emit_user_data_sh_packet(b, dst_va, cur, false, 0x0000B030u, eff_ps_st, nir_imm_int64(&b, 0),
                                        ps_imask, ps_nsgpr, nir_iadd_imm(&b, s_va, 328),
                                        inherit_bufs, parent_frg_bufs, parent_buf_cnt, zero_page_va);

               /* Map Metal primitive_type (0..4) -> GFX12 VGT_PRIMITIVE_TYPE (1,2,3,4,6) & OUTPRIM (0,1,2) */
               nir_def *gfx_prim = nir_bcsel(
                   &b, nir_ieq_imm(&b, prim_type, 4), nir_imm_int(&b, 6),
                   nir_iadd_imm(&b, prim_type, 1));
               nir_def *out_prim = nir_bcsel(
                   &b, nir_ieq_imm(&b, prim_type, 0), nir_imm_int(&b, 0),
                   nir_bcsel(&b, nir_ule_imm(&b, prim_type, 2), nir_imm_int(&b, 1), nir_imm_int(&b, 2)));
               emit_ucfg_idx_1(b, dst_va, cur, 0x00030908u, 1u, gfx_prim);
               emit_ucfg_1(b, dst_va, cur, 0x00030998u, out_prim);

               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpNumInstances, 0u))));
               emit_dw(b, dst_va, cur, inst_cnt);

               nir_def *vtx_off = nir_bcsel(&b, is_indexed, base_vtx, first_vi);
               emit_ucfg_1(b, dst_va, cur, 0x00030928u, vtx_off);
               emit_ucfg_1(b, dst_va, cur, 0x00030968u, base_inst);

               nir_if *idx_if = nir_push_if(&b, is_indexed);
               {
                  emit_ucfg_idx_1(b, dst_va, cur, 0x0003090Cu, 2u, idx_type);
                  nir_def *shift = nir_bcsel(&b, nir_ieq_imm(&b, idx_type, 1), nir_imm_int(&b, 2), nir_imm_int(&b, 1));
                  nir_def *eff_ib = nir_iadd(&b, ib_va, nir_ishl(&b, nir_u2u64(&b, first_vi), shift));
                  nir_def *eff_max = nir_bcsel(&b, nir_ine_imm(&b, max_idx, 0), max_idx, vtx_cnt);
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpDrawIndex2, 4u))));
                  emit_dw(b, dst_va, cur, eff_max);
                  emit_dw(b, dst_va, cur, nir_unpack_64_2x32_split_x(&b, eff_ib));
                  emit_dw(b, dst_va, cur, nir_unpack_64_2x32_split_y(&b, eff_ib));
                  emit_dw(b, dst_va, cur, vtx_cnt);
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, 0)); /* DI_SRC_SEL_DMA */
               }
               nir_push_else(&b, idx_if);
               {
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpDrawIndexAuto, 1u))));
                  emit_dw(b, dst_va, cur, vtx_cnt);
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, 2)); /* DI_SRC_SEL_AUTO_INDEX */
               }
               nir_pop_if(&b, idx_if);

               nir_if *vrs_if = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, pflags, kPsoFlagHasVrsExport), 0));
               {
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpReleaseMem, 6u))));
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(kEventBopTs)));
                  for (int z = 0; z < 6; ++z)
                     emit_dw(b, dst_va, cur, nir_imm_int(&b, 0));
               }
               nir_pop_if(&b, vrs_if);

               emit_nop_window(b, dst_va, nir_load_var(&b, cur), kIcbDrawSlotPm4Dw, false);
               nir_store_var(&b, emitted_ok, nir_imm_true(&b), 1);
            }
            nir_pop_if(&b, pk_if);
         }
         nir_pop_if(&b, sv_if);
      }
      nir_pop_if(&b, range_if);

      nir_if *need_nop = nir_push_if(&b, nir_inot(&b, nir_load_var(&b, emitted_ok)));
      emit_nop_window(b, dst_va, nir_imm_int(&b, 0), kIcbDrawSlotPm4Dw, false);
      nir_pop_if(&b, need_nop);

      emit_ib_chain_tail_if_last_in_chunk(b, chunk_idx, local_i, cmds_per_ib, chunk_cnt,
                                          output_slots, out_ib_va, chunk_stride,
                                          kIcbDrawSlotPm4Dw);
   }
   nir_pop_if(&b, guard);
   return b.shader;
}

gm_aco_compiled_shader
gm_meta_compile_icb_expand_draw(enum radeon_family family, const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }
   nir_shader *nir = gm_meta_build_icb_expand_draw_nir(&nir_opts);
   gm_aco_compute_compile_options copts;
   copts.family = family;
   copts.record_asm = opts.record_asm;
   copts.record_ir = opts.record_ir;
   gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
   ralloc_free(nir);
   return res;
}
