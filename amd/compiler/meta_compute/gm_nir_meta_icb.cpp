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
constexpr uint32_t kIcbRenderPsoBytes           = 192u;
constexpr uint32_t kIcbComputeSlotPm4Dw         = 56u;
constexpr uint32_t kIcbDrawSlotPm4Dw            = 384u;
constexpr uint32_t kIcbMaxStateDw               = 304u;
constexpr uint32_t kIcbDrawStageLenOffset       = 512u;
constexpr uint32_t kIcbBoundBufferLength        = 0x7FFFFFFFu;
constexpr uint32_t kIcbChainTailDw              = 8u;
constexpr uint32_t kIcbMaxLdsBytes              = 65536u;
constexpr uint32_t kIcbSlotTgLengths            = 336u;
constexpr uint32_t kIcbMaxTgLengths             = 12u;
constexpr uint32_t kIcbSlotStageInRegion        = 48u;
constexpr uint32_t kStageTableTgOffsetsDw       = 64u;
constexpr uint32_t kStageTableStageInRegionDw   = 160u;

constexpr uint32_t kFlagInheritPipe             = 1u << 0;
constexpr uint32_t kFlagInheritBufs             = 1u << 1;
constexpr uint32_t kFlagUseIndirectRange        = 1u << 2;
/* The range address holds MTLDispatchThreadsIndirectArguments instead: they replace
 * the sizes of the command. */
constexpr uint32_t kFlagIndirectSizes           = 1u << 4;

constexpr uint32_t kSlotFlagPipelineSet         = 1u << 0;
constexpr uint32_t kSlotFlagInvalid             = 1u << 1;
constexpr uint32_t kSlotFlagBarrier             = 1u << 2;
constexpr uint32_t kSlotFlagDisabled            = 1u << 4;

constexpr uint32_t kPsoFlagValid                = 1u << 0;

constexpr uint32_t kRpsoValid                   = 1u << 0;
constexpr uint32_t kRpsoVsStageTable            = 1u << 2;
constexpr uint32_t kRpsoPsStageTable            = 1u << 3;
constexpr uint32_t kRpsoPostDrawBop             = 1u << 4;
constexpr uint32_t kRpsoRestartOff              = 1u << 5;
constexpr uint32_t kRpsoRestartOn               = 1u << 6;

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
constexpr uint32_t kOpSetContextReg             = 0x69u;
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
emit_auto_stage_table_fill(nir_builder &b,
                           nir_def *eff_stage,
                           nir_def *slot_bufs_va,
                           nir_def *inherit_bufs,
                           nir_def *parent_bufs_handle,
                           nir_def *parent_buf_cnt,
                           nir_def *zero_page_va,
                           nir_def *grid_x, nir_def *grid_y, nir_def *grid_z,
                           nir_def *wg_x, nir_def *wg_y, nir_def *wg_z,
                           nir_def *ls_x, nir_def *ls_y, nir_def *ls_z)
{
   /* Fill Stage Binding Table buffer VAs (slots 0..30), threads-per-grid at +400,
    * and workgroup count at +416 for the auto-allocated per-slot stage table. */
   nir_variable *bi = nir_local_variable_create(b.impl, glsl_uint_type(), "st_fill_i");
   nir_store_var(&b, bi, nir_imm_int(&b, 0), 1);
   nir_loop *lp = nir_push_loop(&b);
   nir_def *i = nir_load_var(&b, bi);
   nir_if *done = nir_push_if(&b, nir_uge_imm(&b, i, 31));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, done);

   nir_def *off8 = nir_ishl_imm(&b, nir_u2u64(&b, i), 3);
   nir_def *sva = nir_load_global(&b, 1, 64, nir_iadd(&b, slot_bufs_va, off8), .align_mul = 8);
   nir_def *use_parent = nir_iand(
       &b, inherit_bufs,
       nir_iand(&b, nir_ieq_imm(&b, sva, 0), nir_ult(&b, i, parent_buf_cnt)));
   nir_variable *pva = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "st_parent_va");
   nir_store_var(&b, pva, zero_page_va, 1);
   nir_if *p_if = nir_push_if(&b, use_parent);
   {
      nir_def *loaded_p = nir_load_ssbo(&b, 1, 64, parent_bufs_handle, nir_ishl_imm(&b, i, 3),
                                        .access = ACCESS_NON_WRITEABLE, .align_mul = 8);
      nir_store_var(&b, pva, loaded_p, 1);
   }
   nir_pop_if(&b, p_if);
   nir_def *pv = nir_load_var(&b, pva);
   nir_def *chosen = nir_bcsel(&b, nir_ine_imm(&b, sva, 0), sva, pv);
   nir_def *eff_va = nir_bcsel(&b, nir_ine_imm(&b, chosen, 0), chosen, zero_page_va);
   nir_def *dst = nir_iadd(&b, eff_stage, off8);
   nir_store_global(&b, nir_unpack_64_2x32_split_x(&b, eff_va), dst,
                    .write_mask = 1, .align_mul = 4);
   nir_store_global(&b, nir_unpack_64_2x32_split_y(&b, eff_va), nir_iadd_imm(&b, dst, 4),
                    .write_mask = 1, .align_mul = 4);
   nir_store_var(&b, bi, nir_iadd_imm(&b, i, 1), 1);
   nir_pop_loop(&b, lp);

   store_dw(b, eff_stage, nir_imm_int(&b, 100), grid_x);
   store_dw(b, eff_stage, nir_imm_int(&b, 101), grid_y);
   store_dw(b, eff_stage, nir_imm_int(&b, 102), grid_z);
   store_dw(b, eff_stage, nir_imm_int(&b, 104), wg_x);
   store_dw(b, eff_stage, nir_imm_int(&b, 105), wg_y);
   store_dw(b, eff_stage, nir_imm_int(&b, 106), wg_z);
   store_dw(b, eff_stage, nir_imm_int(&b, 108), ls_x);
   store_dw(b, eff_stage, nir_imm_int(&b, 109), ls_y);
   store_dw(b, eff_stage, nir_imm_int(&b, 110), ls_z);
}

nir_def *
load32(nir_builder &b, nir_def *va, uint32_t off)
{
   return nir_load_global(&b, 1, 32, nir_iadd_imm(&b, va, off), .align_mul = 4);
}

nir_def *
load64(nir_builder &b, nir_def *va, uint32_t off)
{
   return nir_load_global(&b, 1, 64, nir_iadd_imm(&b, va, off), .align_mul = 4);
}

void
emit_copy_dwords(nir_builder &b, nir_def *dst_va, nir_def *src_va, nir_def *count)
{
   nir_variable *ci = nir_local_variable_create(b.impl, glsl_uint_type(), "copy_i");
   nir_store_var(&b, ci, nir_imm_int(&b, 0), 1);
   nir_loop *lp = nir_push_loop(&b);
   nir_def *i = nir_load_var(&b, ci);
   nir_if *done = nir_push_if(&b, nir_uge(&b, i, count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, done);
   nir_def *src = nir_iadd(&b, src_va, nir_ishl_imm(&b, nir_u2u64(&b, i), 2));
   store_dw(b, dst_va, i, nir_load_global(&b, 1, 32, src, .align_mul = 4));
   nir_store_var(&b, ci, nir_iadd_imm(&b, i, 1), 1);
   nir_pop_loop(&b, lp);
}

/* Returns the table VA for this command, or the zero page when the stage has none. */
nir_def *
emit_draw_stage_table(nir_builder &b, nir_def *wanted, nir_def *dst_va, nir_def *tmpl_va,
                      nir_def *tmpl_bytes, nir_def *slot_bufs_va, nir_def *inherit_bufs,
                      nir_def *zero_page_va)
{
   nir_if *if_st = nir_push_if(&b, wanted);
   {
      emit_copy_dwords(b, dst_va, tmpl_va, nir_ushr_imm(&b, tmpl_bytes, 2));
      nir_if *own = nir_push_if(&b, nir_inot(&b, inherit_bufs));
      {
         nir_variable *bi = nir_local_variable_create(b.impl, glsl_uint_type(), "st_i");
         nir_store_var(&b, bi, nir_imm_int(&b, 0), 1);
         nir_loop *lp = nir_push_loop(&b);
         nir_def *i = nir_load_var(&b, bi);
         nir_if *done = nir_push_if(&b, nir_uge_imm(&b, i, 31));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, done);
         nir_def *sva = nir_load_global(
             &b, 1, 64, nir_iadd(&b, slot_bufs_va, nir_ishl_imm(&b, nir_u2u64(&b, i), 3)),
             .align_mul = 8);
         nir_def *bound = nir_ine_imm(&b, sva, 0);
         nir_def *va = nir_bcsel(&b, bound, sva, zero_page_va);
         nir_def *at = nir_ishl_imm(&b, i, 1);
         store_dw(b, dst_va, at, nir_unpack_64_2x32_split_x(&b, va));
         store_dw(b, dst_va, nir_iadd_imm(&b, at, 1), nir_unpack_64_2x32_split_y(&b, va));
         store_dw(b, dst_va, nir_iadd_imm(&b, i, kIcbDrawStageLenOffset / 4u),
                  nir_bcsel(&b, bound, nir_imm_int(&b, static_cast<int>(kIcbBoundBufferLength)),
                            nir_imm_int(&b, 0)));
         nir_store_var(&b, bi, nir_iadd_imm(&b, i, 1), 1);
         nir_pop_loop(&b, lp);
      }
      nir_pop_if(&b, own);
   }
   nir_pop_if(&b, if_st);
   return nir_bcsel(&b, wanted, dst_va, zero_page_va);
}

/* One SET_SH_REG packet: the CPU prototype with the per-command SGPRs patched in. */
void
emit_draw_user_data(nir_builder &b, nir_def *dst_va, nir_variable *cur, uint32_t reg_addr,
                    nir_def *proto_va, nir_def *count, nir_def *has_table, nir_def *stage_va,
                    nir_def *vtx_base, nir_def *base_inst, nir_def *map_va, nir_def *slot_bufs_va,
                    nir_def *inherit_bufs, nir_def *zero_page_va, bool vertex)
{
   const uint32_t inline_base = vertex ? 8u : 4u;
   nir_if *any = nir_push_if(&b, nir_ine_imm(&b, count, 0));
   {
      emit_dw(b, dst_va, cur,
              nir_ior_imm(&b, nir_ishl_imm(&b, count, 16),
                          static_cast<int>((3u << 30) | (kOpSetShReg << 8))));
      emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(sh_off(reg_addr))));
      nir_variable *si = nir_local_variable_create(b.impl, glsl_uint_type(), "ud_i");
      nir_store_var(&b, si, nir_imm_int(&b, 0), 1);
      nir_loop *lp = nir_push_loop(&b);
      nir_def *i = nir_load_var(&b, si);
      nir_if *done = nir_push_if(&b, nir_uge(&b, i, count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, done);

      nir_variable *v = nir_local_variable_create(b.impl, glsl_uint_type(), "ud_v");
      nir_store_var(&b, v,
                    nir_load_global(&b, 1, 32,
                                    nir_iadd(&b, proto_va, nir_ishl_imm(&b, nir_u2u64(&b, i), 2)),
                                    .align_mul = 4),
                    1);
      nir_if *st = nir_push_if(&b, nir_iand(&b, nir_ult_imm(&b, i, 2), nir_ine_imm(&b, has_table, 0)));
      {
         nir_store_var(&b, v,
                       nir_bcsel(&b, nir_ieq_imm(&b, i, 0), nir_unpack_64_2x32_split_x(&b, stage_va),
                                 nir_unpack_64_2x32_split_y(&b, stage_va)),
                       1);
      }
      nir_pop_if(&b, st);
      if (vertex) {
         nir_def *patched = nir_load_var(&b, v);
         patched = nir_bcsel(&b, nir_ieq_imm(&b, i, 4), vtx_base, patched);
         patched = nir_bcsel(&b, nir_ieq_imm(&b, i, 5), base_inst, patched);
         nir_store_var(&b, v, patched, 1);
      }
      nir_if *own = nir_push_if(&b, nir_iand(&b, nir_uge_imm(&b, i, inline_base),
                                             nir_inot(&b, inherit_bufs)));
      {
         nir_def *rel = nir_iadd_imm(&b, i, -static_cast<int>(inline_base));
         nir_def *n = nir_ushr_imm(&b, rel, 1);
         /* The inline slot map is a byte array. */
         nir_def *word = nir_load_global(
             &b, 1, 32,
             nir_iadd(&b, map_va, nir_u2u64(&b, nir_iand_imm(&b, n, ~3))), .align_mul = 4);
         nir_def *slot = nir_iand_imm(
             &b, nir_ushr(&b, word, nir_imul_imm(&b, nir_iand_imm(&b, n, 3), 8)), 0xFF);
         nir_variable *va = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "ud_va");
         nir_store_var(&b, va, zero_page_va, 1);
         nir_if *in = nir_push_if(&b, nir_ult_imm(&b, slot, 31));
         {
            nir_def *sva = nir_load_global(
                &b, 1, 64, nir_iadd(&b, slot_bufs_va, nir_ishl_imm(&b, nir_u2u64(&b, slot), 3)),
                .align_mul = 8);
            nir_store_var(&b, va, nir_bcsel(&b, nir_ine_imm(&b, sva, 0), sva, zero_page_va), 1);
         }
         nir_pop_if(&b, in);
         nir_def *full = nir_load_var(&b, va);
         nir_store_var(&b, v,
                       nir_bcsel(&b, nir_ieq_imm(&b, nir_iand_imm(&b, rel, 1), 0),
                                 nir_unpack_64_2x32_split_x(&b, full),
                                 nir_unpack_64_2x32_split_y(&b, full)),
                       1);
      }
      nir_pop_if(&b, own);
      emit_dw(b, dst_va, cur, nir_load_var(&b, v));
      nir_store_var(&b, si, nir_iadd_imm(&b, i, 1), 1);
      nir_pop_loop(&b, lp);
   }
   nir_pop_if(&b, any);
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
   nir_def *num_se = meta_load_ssbo_u32(b, p, 112u);
   nir_def *num_cu = meta_load_ssbo_u32(b, p, 116u);
   nir_def *heap_value = meta_load_ssbo_u64(b, p, 128u);
   nir_def *stage_stride = meta_load_ssbo_u32(b, p, 120u);
   /* One {u64 va, u32 bytes, u32 0} entry per pipeline: the stage table that holds its
    * texture and sampler descriptors. Zero when no pipeline needs one. */
   nir_def *tmpl_table_va = meta_load_ssbo_u64(b, p, 136u);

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
         nir_def *sizes_va = nir_bcsel(
             &b, nir_ine_imm(&b, nir_iand_imm(&b, flags, kFlagIndirectSizes), 0), ind_range_va,
             nir_iadd_imm(&b, s_va, 24));
         auto size_word = [&](uint32_t i) {
            return nir_load_global(&b, 1, 32, nir_iadd_imm(&b, sizes_va, i * 4u), .align_mul = 4);
         };
         nir_def *gx = size_word(0), *gy = size_word(1), *gz = size_word(2);
         nir_def *tx = size_word(3), *ty = size_word(4), *tz = size_word(5);
         nir_def *s_stage = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, s_va, 72), .align_mul = 8);

         nir_def *is_k1 = nir_ieq_imm(&b, kind, 1);
         nir_def *is_k2 = nir_ieq_imm(&b, kind, 2);
         nir_def *cmd_bit = nir_bcsel(&b, is_k2, nir_imm_int(&b, 1 << 6), nir_imm_int(&b, 1 << 5));
         nir_def *eff_pso = nir_bcsel(&b, inherit_pipe, parent_pso, pso_id);
         nir_def *pipe_ok = nir_ior(&b, inherit_pipe,
                                    nir_ine_imm(&b, nir_iand_imm(&b, sflags, kSlotFlagPipelineSet), 0));
         /* Per-axis <= 1024 (combined with the nonzero check below) bounds each
          * operand so tx*ty*tz fits in 32 bits (<= 1024^3 = 2^30) with no wrap;
          * this matches the CPU reference's 64-bit product check. */
         nir_def *tg_prod = nir_imul(&b, nir_imul(&b, tx, ty), tz);
         nir_def *tg_axes_ok = nir_iand(
             &b, nir_ule_imm(&b, tx, 1024),
             nir_iand(&b, nir_ule_imm(&b, ty, 1024), nir_ule_imm(&b, tz, 1024)));
         /* Reject kind-1 grid_x*tx overflow (32-bit NUM_THREAD/stage-table grid). */
         nir_def *safe_tx = nir_umax(&b, tx, nir_imm_int(&b, 1));
         nir_def *safe_ty = nir_umax(&b, ty, nir_imm_int(&b, 1));
         nir_def *safe_tz = nir_umax(&b, tz, nir_imm_int(&b, 1));
         nir_def *max32 = nir_imm_int(&b, -1);
         nir_def *grid_mul_ok = nir_ior(
             &b, is_k2,
             nir_iand(&b,
                      nir_iand(&b, nir_uge(&b, nir_udiv(&b, max32, safe_tx), gx),
                               nir_uge(&b, nir_udiv(&b, max32, safe_ty), gy)),
                      nir_uge(&b, nir_udiv(&b, max32, safe_tz), gz)));
         nir_def *slot_valid = nir_ior(&b, is_k1, is_k2);
         slot_valid = nir_iand(&b, slot_valid, nir_ieq_imm(
             &b, nir_iand_imm(&b, sflags, kSlotFlagDisabled | kSlotFlagInvalid), 0));
         slot_valid = nir_iand(
             &b, slot_valid, nir_ine_imm(&b, nir_iand(&b, allowed_mask, cmd_bit), 0));
         slot_valid = nir_iand(
             &b, slot_valid, nir_iand(&b, pipe_ok, nir_ult(&b, eff_pso, pso_cnt)));
         slot_valid = nir_iand(
             &b, slot_valid, nir_ine_imm(&b, nir_imin(&b, nir_imin(&b, gx, gy), gz), 0));
         slot_valid = nir_iand(
             &b, slot_valid, nir_ine_imm(&b, nir_imin(&b, nir_imin(&b, tx, ty), tz), 0));
         slot_valid = nir_iand(&b, slot_valid, tg_axes_ok);
         slot_valid = nir_iand(&b, slot_valid, grid_mul_ok);
         slot_valid = nir_iand(&b, slot_valid, nir_ule_imm(&b, tg_prod, 1024));
         slot_valid = nir_iand(
             &b, slot_valid, nir_ieq_imm(&b, nir_iand_imm(&b, tg_bytes, 15), 0));
         slot_valid = nir_iand(&b, slot_valid, nir_ule_imm(&b, tg_bytes, kIcbMaxLdsBytes));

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

            /* maxTotalThreadsPerThreadgroup of the pipeline; zero means the device limit. */
            nir_def *own_threads = nir_ushr_imm(&b, pflags, 16);
            nir_def *max_threads = nir_bcsel(&b, nir_ieq_imm(&b, own_threads, 0),
                                             nir_imm_int(&b, 1024), own_threads);

            nir_def *mirror_lds_blocks = nir_iand_imm(&b, nir_ushr_imm(&b, rsrc2, 15), 0x1FF);
            nir_def *dyn_lds_blocks = nir_udiv(&b, nir_iadd_imm(&b, tg_bytes, 511),
                                               nir_imm_int(&b, 512));
            nir_def *total_lds_blocks = nir_iadd(&b, mirror_lds_blocks, dyn_lds_blocks);
            nir_def *lds_ok = nir_iand(
                &b, nir_ule_imm(&b, mirror_lds_blocks, 128),
                nir_iand(&b, nir_ule_imm(&b, dyn_lds_blocks, 128),
                         nir_ule_imm(&b, total_lds_blocks, 128)));
            nir_def *pso_ok = nir_iand(
                &b, nir_iand(&b, nir_ine_imm(&b, nir_iand_imm(&b, pflags, kPsoFlagValid), 0),
                             nir_uge(&b, max_threads, tg_prod)),
                nir_iand(&b, nir_ine_imm(&b, code_va, 0),
                         nir_iand(&b, nir_ieq_imm(&b, nir_iand_imm(&b, nir_u2u32(&b, code_va), 255), 0),
                                  nir_iand(&b, lds_ok,
                                           nir_iand(&b, nir_uge(&b, max_lds, tg_bytes),
                                                    nir_ior(&b, nir_ieq_imm(&b, wave_sz, 32),
                                                            nir_ieq_imm(&b, wave_sz, 64)))))));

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

               /* Patch RSRC2 LDS blocks from dynamic threadgroup memory bytes. */
               nir_def *rsrc2_patched = nir_ior(
                   &b, nir_iand_imm(&b, rsrc2, static_cast<int>(~(0x1FFu << 15))),
                   nir_ishl_imm(&b, total_lds_blocks, 15));

               /* Derive COMPUTE_RESOURCE_LIMITS when mirror field is zero. */
               nir_def *waves_per_wg = nir_udiv(
                   &b, nir_iadd_imm(&b, nir_iadd(&b, tg_prod, wave_sz), -1), wave_sz);
               nir_def *safe_se = nir_umax(&b, num_se, nir_imm_int(&b, 1));
               nir_def *max_cu_se = nir_udiv(
                   &b, nir_iadd_imm(&b, nir_iadd(&b, num_cu, safe_se), -1), safe_se);
               nir_def *derived_limits = nir_ior(
                   &b,
                   nir_bcsel(&b, nir_ieq_imm(&b, nir_iand_imm(&b, waves_per_wg, 3), 0),
                             nir_imm_int(&b, 1 << 22), nir_imm_int(&b, 0)),
                   nir_bcsel(&b,
                             nir_iand(&b, nir_ine_imm(&b, nir_iand_imm(&b, max_cu_se, 3), 0),
                                      nir_ieq_imm(&b, waves_per_wg, 1)),
                             nir_imm_int(&b, 1 << 23), nir_imm_int(&b, 0)));
               nir_def *eff_limits = nir_bcsel(&b, nir_ine_imm(&b, limits, 0), limits, derived_limits);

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
               emit_dw(b, dst_va, cur, rsrc2_patched);

               /* COMPUTE_PGM_RSRC3 (3 dw) + COMPUTE_RESOURCE_LIMITS (3 dw) */
               emit_sh_reg_1(b, dst_va, cur, true, 0x0000B8A0u, rsrc3);
               emit_sh_reg_1(b, dst_va, cur, true, 0x0000B854u, eff_limits);

               /* COMPUTE_NUM_THREAD_X / Y / Z (5 dw) */
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_cs(kOpSetShReg, 3u))));
               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(sh_off(0x0000B81Cu))));
               emit_dw(b, dst_va, cur, tx);
               emit_dw(b, dst_va, cur, ty);
               emit_dw(b, dst_va, cur, tz);

               auto div_ceil = [&](nir_def *g, nir_def *t) {
                  return nir_iadd_imm(&b, nir_udiv(&b, nir_iadd_imm(&b, g, -1), t), 1);
               };
               nir_def *dx = nir_bcsel(&b, is_k2, div_ceil(gx, tx), gx);
               nir_def *dy = nir_bcsel(&b, is_k2, div_ceil(gy, ty), gy);
               nir_def *dz = nir_bcsel(&b, is_k2, div_ceil(gz, tz), gz);
               nir_def *grid_x = nir_bcsel(&b, is_k2, gx, nir_imul(&b, gx, tx));
               nir_def *grid_y = nir_bcsel(&b, is_k2, gy, nir_imul(&b, gy, ty));
               nir_def *grid_z = nir_bcsel(&b, is_k2, gz, nir_imul(&b, gz, tz));

               /* COMPUTE_USER_DATA_0..N (2 + n_sgprs dw) */
               nir_def *auto_stage = nir_bcsel(
                   &b, nir_ine_imm(&b, out_stage_va, 0),
                   nir_iadd(&b, out_stage_va, nir_imul(&b, nir_u2u64(&b, k), nir_u2u64(&b, stage_stride))),
                   zero_page_va);
               nir_def *eff_stage = nir_bcsel(&b, nir_ine_imm(&b, s_stage, 0), s_stage, auto_stage);
               nir_if *stage_fill_if = nir_push_if(
                   &b, nir_iand(&b, nir_ine_imm(&b, out_stage_va, 0), nir_ieq_imm(&b, s_stage, 0)));
               {
                  nir_if *has_tmpl = nir_push_if(&b, nir_ine_imm(&b, tmpl_table_va, 0));
                  {
                     nir_def *entry = nir_iadd(
                         &b, tmpl_table_va, nir_ishl_imm(&b, nir_u2u64(&b, eff_pso), 4));
                     nir_def *tmpl_va = load64(b, entry, 0);
                     nir_def *tmpl_bytes = load32(b, entry, 8);
                     nir_if *own = nir_push_if(
                         &b, nir_iand(&b, nir_ine_imm(&b, tmpl_va, 0),
                                      nir_uge(&b, stage_stride, tmpl_bytes)));
                     {
                        emit_copy_dwords(b, auto_stage, tmpl_va, nir_ushr_imm(&b, tmpl_bytes, 2));
                        /* The command's stage-in region; only kernels with stage input read it. */
                        for (uint32_t d = 0u; d < 6u; ++d)
                           store_dw(b, auto_stage, nir_imm_int(&b, static_cast<int>(kStageTableStageInRegionDw + d)),
                                    load32(b, s_va, kIcbSlotStageInRegion + 4u * d));
                     }
                     nir_pop_if(&b, own);
                  }
                  nir_pop_if(&b, has_tmpl);
                  emit_auto_stage_table_fill(b, auto_stage, nir_iadd_imm(&b, s_va, 88),
                                             inherit_bufs, parent_bufs, parent_buf_cnt,
                                             zero_page_va, grid_x, grid_y, grid_z, dx, dy, dz,
                                             tx, ty, tz);
                  nir_if *has_tg = nir_push_if(&b, nir_ine_imm(&b, tg_bytes, 0));
                  {
                     nir_def *tg_offset = nir_imm_int(&b, 0);
                     for (uint32_t t = 0u; t < kIcbMaxTgLengths; ++t) {
                        store_dw(b, auto_stage, nir_imm_int(&b, static_cast<int>(kStageTableTgOffsetsDw + t)),
                                 tg_offset);
                        tg_offset = nir_iadd(&b, tg_offset, load32(b, s_va, kIcbSlotTgLengths + 4u * t));
                     }
                  }
                  nir_pop_if(&b, has_tg);
               }
               nir_pop_if(&b, stage_fill_if);
               /* The CPU may preset s2_s3; GPU-encoded commands take the resource heap. */
               nir_def *slot_s2_s3 =
                   nir_load_global(&b, 1, 64, nir_iadd_imm(&b, s_va, 80), .align_mul = 8);
               nir_def *s2_s3 = nir_bcsel(&b, nir_ine_imm(&b, slot_s2_s3, 0), slot_s2_s3, heap_value);
               emit_user_data_sh_packet(b, dst_va, cur, true, 0x0000B900u, eff_stage, s2_s3,
                                        in_mask, n_sgprs, nir_iadd_imm(&b, s_va, 88),
                                        inherit_bufs, parent_bufs, parent_buf_cnt, zero_page_va);

               /* DISPATCH_DIRECT (5 dw, PARTIAL_TG_EN strictly 0) */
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
   b.shader->info.num_ssbos = 1;

   nir_def *p = meta_slot_handle(b, 0u);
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
   nir_def *stage_stride = meta_load_ssbo_u32(b, p, 120u);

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

      nir_variable *cur = nir_local_variable_create(b.impl, glsl_uint_type(), "dr_cur");
      nir_store_var(&b, cur, nir_imm_int(&b, 0), 1);

      nir_def *in_range = nir_iand(&b, nir_ult(&b, k, rlen),
                                   nir_iand(&b, nir_uge(&b, max_cmds, rloc),
                                            nir_ult(&b, k, nir_isub(&b, max_cmds, rloc))));
      nir_if *range_if = nir_push_if(&b, in_range);
      {
         nir_def *s_va = nir_iadd(
             &b, slots_va,
             nir_imul_imm(&b, nir_u2u64(&b, nir_iadd(&b, rloc, k)), kIcbDrawSlotBytes));
         nir_def *kind = load32(b, s_va, 0);
         nir_def *prim = load32(b, s_va, 4);
         nir_def *idx_type = load32(b, s_va, 8);
         nir_def *sflags = load32(b, s_va, 12);
         nir_def *pso_id = load32(b, s_va, 16);
         nir_def *vtx_cnt = load32(b, s_va, 28);
         nir_def *inst_cnt = load32(b, s_va, 32);
         nir_def *first_vi = load32(b, s_va, 36);
         nir_def *base_vtx = load32(b, s_va, 40);
         nir_def *base_inst = load32(b, s_va, 44);
         nir_def *max_idx = load32(b, s_va, 48);
         nir_def *ib_va = load64(b, s_va, 56);

         nir_def *is_direct = nir_ieq_imm(&b, kind, 1);
         nir_def *is_indexed = nir_ieq_imm(&b, kind, 2);
         nir_def *cmd_bit = nir_bcsel(&b, is_indexed, nir_imm_int(&b, 2), nir_imm_int(&b, 1));
         nir_def *eff_pso = nir_bcsel(&b, inherit_pipe, parent_pso, pso_id);
         nir_def *pipe_ok = nir_ior(&b, inherit_pipe,
                                    nir_ine_imm(&b, nir_iand_imm(&b, sflags, kSlotFlagPipelineSet), 0));
         nir_def *idx_mask = nir_bcsel(&b, nir_ieq_imm(&b, idx_type, 1), nir_imm_int(&b, 3),
                                       nir_imm_int(&b, 1));
         nir_def *ib_ok = nir_ior(
             &b, is_direct,
             nir_iand(&b, nir_ule_imm(&b, idx_type, 1),
                      nir_iand(&b, nir_ine_imm(&b, ib_va, 0),
                               nir_ieq_imm(&b, nir_iand(&b, nir_u2u32(&b, ib_va), idx_mask), 0))));
         nir_def *valid = nir_iand(&b, nir_ior(&b, is_direct, is_indexed),
                                   nir_ieq_imm(&b, nir_iand_imm(&b, sflags, kSlotFlagDisabled |
                                                                kSlotFlagInvalid), 0));
         valid = nir_iand(&b, valid, nir_ine_imm(&b, nir_iand(&b, allowed_mask, cmd_bit), 0));
         valid = nir_iand(&b, valid, nir_iand(&b, pipe_ok, nir_ult(&b, eff_pso, pso_cnt)));
         valid = nir_iand(&b, valid, nir_ule_imm(&b, prim, 4));
         valid = nir_iand(&b, valid, nir_iand(&b, nir_ine_imm(&b, vtx_cnt, 0),
                                              nir_ine_imm(&b, inst_cnt, 0)));
         valid = nir_iand(&b, valid, ib_ok);

         nir_if *sv_if = nir_push_if(&b, valid);
         {
            nir_def *m_va = nir_iadd(
                &b, pso_va, nir_imul_imm(&b, nir_u2u64(&b, eff_pso), kIcbRenderPsoBytes));
            nir_def *state_va = load64(b, m_va, 0);
            nir_def *vs_tmpl = load64(b, m_va, 8);
            nir_def *ps_tmpl = load64(b, m_va, 16);
            nir_def *state_dw = load32(b, m_va, 24);
            nir_def *pflags = load32(b, m_va, 28);
            nir_def *vs_n = load32(b, m_va, 32);
            nir_def *ps_n = load32(b, m_va, 36);
            nir_def *vs_tmpl_bytes = load32(b, m_va, 40);
            nir_def *ps_tmpl_bytes = load32(b, m_va, 44);
            nir_def *barrier_dw = load32(b, m_va, 180);
            nir_def *restart_index = load32(b, m_va, 184);

            nir_def *ok = nir_ine_imm(&b, nir_iand_imm(&b, pflags, kRpsoValid), 0);
            ok = nir_iand(&b, ok, nir_ine_imm(&b, state_va, 0));
            ok = nir_iand(&b, ok, nir_ieq_imm(&b, nir_iand_imm(&b, nir_u2u32(&b, state_va), 3), 0));
            ok = nir_iand(&b, ok, nir_ule_imm(&b, state_dw, kIcbMaxStateDw));
            ok = nir_iand(&b, ok, nir_ule_imm(&b, barrier_dw, 32));
            ok = nir_iand(&b, ok, nir_ule_imm(&b, nir_iadd(&b, state_dw, barrier_dw), kIcbMaxStateDw));
            ok = nir_iand(&b, ok, nir_iand(&b, nir_ule_imm(&b, vs_n, 16), nir_ule_imm(&b, ps_n, 14)));

            nir_if *pk_if = nir_push_if(&b, ok);
            {
               /* Baked register state; the barrier prefix only for slots that ask for one. */
               nir_def *barrier = nir_ine_imm(&b, nir_iand_imm(&b, sflags, kSlotFlagBarrier), 0);
               nir_def *first = nir_bcsel(&b, barrier, nir_imm_int(&b, 0), barrier_dw);
               nir_def *count = nir_isub(&b, nir_iadd(&b, barrier_dw, state_dw), first);
               emit_copy_dwords(b, dst_va,
                                nir_iadd(&b, state_va, nir_u2u64(&b, nir_ishl_imm(&b, first, 2))),
                                count);
               nir_store_var(&b, cur, count, 1);

               /* Stage binding tables: the CPU template plus this command's buffers. */
               nir_def *table_base = nir_iadd(
                   &b, out_stage_va,
                   nir_u2u64(&b, nir_imul(&b, nir_imul_imm(&b, k, 2), stage_stride)));
               nir_def *vs_st = emit_draw_stage_table(
                   b, nir_iand(&b, nir_ine_imm(&b, nir_iand_imm(&b, pflags, kRpsoVsStageTable), 0),
                               nir_iand(&b, nir_ine_imm(&b, out_stage_va, 0),
                                        nir_uge(&b, stage_stride, vs_tmpl_bytes))),
                   table_base, vs_tmpl, vs_tmpl_bytes, nir_iadd_imm(&b, s_va, 80),
                   inherit_bufs, zero_page_va);
               nir_def *ps_st = emit_draw_stage_table(
                   b, nir_iand(&b, nir_ine_imm(&b, nir_iand_imm(&b, pflags, kRpsoPsStageTable), 0),
                               nir_iand(&b, nir_ine_imm(&b, out_stage_va, 0),
                                        nir_uge(&b, stage_stride, ps_tmpl_bytes))),
                   nir_iadd(&b, table_base, nir_u2u64(&b, stage_stride)), ps_tmpl, ps_tmpl_bytes,
                   nir_iadd_imm(&b, s_va, 328), inherit_bufs, zero_page_va);

               nir_def *vtx_base = nir_bcsel(&b, is_indexed, base_vtx, first_vi);
               emit_draw_user_data(b, dst_va, cur, 0x0000B230u, nir_iadd_imm(&b, m_va, 60), vs_n,
                                   nir_iand_imm(&b, pflags, kRpsoVsStageTable), vs_st, vtx_base,
                                   base_inst, nir_iadd_imm(&b, m_va, 48),
                                   nir_iadd_imm(&b, s_va, 80), inherit_bufs, zero_page_va, true);
               emit_draw_user_data(b, dst_va, cur, 0x0000B030u, nir_iadd_imm(&b, m_va, 124), ps_n,
                                   nir_iand_imm(&b, pflags, kRpsoPsStageTable), ps_st, vtx_base,
                                   base_inst, nir_iadd_imm(&b, m_va, 52),
                                   nir_iadd_imm(&b, s_va, 328), inherit_bufs, zero_page_va, false);

               /* Metal primitive type 0..4 -> VGT_PRIMITIVE_TYPE (1,2,3,4,6) and OUTPRIM. */
               nir_def *gfx_prim = nir_bcsel(&b, nir_ieq_imm(&b, prim, 4), nir_imm_int(&b, 6),
                                             nir_iadd_imm(&b, prim, 1));
               nir_def *out_prim = nir_bcsel(
                   &b, nir_ieq_imm(&b, prim, 0), nir_imm_int(&b, 0),
                   nir_bcsel(&b, nir_ule_imm(&b, prim, 2), nir_imm_int(&b, 1), nir_imm_int(&b, 2)));
               emit_ucfg_idx_1(b, dst_va, cur, 0x00030908u, 1u, gfx_prim);
               emit_ucfg_1(b, dst_va, cur, 0x00030998u, out_prim);

               nir_if *restart_if = nir_push_if(&b, is_indexed);
               {
                  nir_def *strip = nir_ior(&b, nir_ieq_imm(&b, prim, 2), nir_ieq_imm(&b, prim, 4));
                  nir_def *off = nir_ine_imm(&b, nir_iand_imm(&b, pflags, kRpsoRestartOff), 0);
                  nir_def *on = nir_ine_imm(&b, nir_iand_imm(&b, pflags, kRpsoRestartOn), 0);
                  nir_def *restart = nir_ior(&b, on, nir_iand(&b, strip, nir_inot(&b, off)));
                  emit_ucfg_1(b, dst_va, cur, 0x0003092Cu,
                              nir_ior_imm(&b, nir_b2i32(&b, restart), 1 << 2));
                  nir_if *en_if = nir_push_if(&b, restart);
                  {
                     emit_dw(b, dst_va, cur,
                             nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpSetContextReg, 1u))));
                     emit_dw(b, dst_va, cur,
                             nir_imm_int(&b, static_cast<int>((0x0002840Cu - 0x00028000u) >> 2)));
                     emit_dw(b, dst_va, cur, restart_index);
                  }
                  nir_pop_if(&b, en_if);
               }
               nir_pop_if(&b, restart_if);

               emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpNumInstances, 0u))));
               emit_dw(b, dst_va, cur, inst_cnt);
               /* The vertex shader adds both bases from its user data. */
               emit_ucfg_1(b, dst_va, cur, 0x00030928u, nir_imm_int(&b, 0));
               emit_ucfg_1(b, dst_va, cur, 0x00030968u, nir_imm_int(&b, 0));

               nir_if *idx_if = nir_push_if(&b, is_indexed);
               {
                  emit_ucfg_idx_1(b, dst_va, cur, 0x0003090Cu, 2u, idx_type);
                  nir_def *shift = nir_bcsel(&b, nir_ieq_imm(&b, idx_type, 1), nir_imm_int(&b, 2),
                                             nir_imm_int(&b, 1));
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

               nir_if *wa_if = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, pflags, kRpsoPostDrawBop), 0));
               {
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(pkt3_gfx(kOpReleaseMem, 6u))));
                  emit_dw(b, dst_va, cur, nir_imm_int(&b, static_cast<int>(kEventBopTs)));
                  for (int z = 0; z < 6; ++z)
                     emit_dw(b, dst_va, cur, nir_imm_int(&b, 0));
               }
               nir_pop_if(&b, wa_if);
            }
            nir_pop_if(&b, pk_if);
         }
         nir_pop_if(&b, sv_if);
      }
      nir_pop_if(&b, range_if);

      /* The rest of the window, or all of it for a rejected slot. */
      emit_nop_window(b, dst_va, nir_load_var(&b, cur), kIcbDrawSlotPm4Dw, false);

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
