/*
 * Copyright (c) 2026 Garnet Contributors
 * SPDX-License-Identifier: MIT
 *
 * GFX12 Hardware Ray Tracing Lowering (BVH8 Dual-Stack + ACO Native Indirect Call):
 *   1. Single-level HW LDS stack: image_bvh8_intersect_ray + ds_bvh_stack_push8_pop1_rtn_b32
 *      (strict 14-bit GFX12 base limit < 16384 dwords, 32-thread stride).
 *   2. Multi-level MLAS software stack (up to 4 levels): image_bvh8_intersect_ray +
 *      explicit software stack in scratch (Garnet 256B odd-interleaved stride) or LDS.
 *      NEVER mixes HW LDS bvh_stack_rtn_amd into multi-level MLAS.
 *   3. ACO Native Indirect-Call IFT/VFT validator & builder (64B NativeRtFnTableGpuEntry,
 *      strict bounds clamp + 256B aligned canonical VA check, zero Vulkan SBT).
 */
#include "gm_mesa_aco_internal.h"
#include "aco_nir_call_attribs.h"

#include <algorithm>
#include <cassert>
#include <unordered_map>

using namespace gm::aco_detail;

namespace {

/* Exact GFX12 BVH8 hardware ABI constants (matches Mesa bvh_defines.h & gm_native_rt_bvh8.h). */
constexpr uint32_t kGfx12BvhNodeBox32 = 5u;
constexpr uint32_t kGfx12BvhNodeInstance = 6u;
constexpr uint32_t kGfx12BvhRootNode = kGfx12BvhNodeBox32;
constexpr uint32_t kGfx12BvhInvalidNode = 0xFFFFFFFFu;
constexpr uint32_t kGfx12BvhStackTerminalNode = 0xFFFFFFFEu;
constexpr uint32_t kGfx12BvhStackSkip0To7 = 0xFFFFFFF9u;
constexpr uint32_t kGfx12BvhStackFlagTlasPop = 1u << 31;
constexpr uint32_t kGfx12BvhNodeBoxMask = 1u << 2;       /* box16/box32/instance */
constexpr uint32_t kGfx12BvhNodeInstanceMask = 1u << 1;  /* instance when box bit set */
constexpr uint32_t kGfx12BvhNoInstanceRoot = 0xFFFFFFFEu;

constexpr uint32_t kGfx12BoxParentIdOffset = 8u;         /* radv_gfx12_box_node::parent_id */
constexpr uint32_t kGfx12InstWtoOffset = 0u;             /* radv_gfx12_instance_node::wto_matrix */
constexpr uint32_t kGfx12InstParentIdOffset = 56u;       /* radv_gfx12_instance_node::parent_id */
constexpr uint32_t kGfx12InstOtwOffset = 128u;           /* instance_node_user_data::otw_matrix */
constexpr uint32_t kGfx12InstCustomIdOffset = 176u;      /* instance_node_user_data::custom_instance */
constexpr uint32_t kGfx12InstIndexOffset = 180u;         /* instance_node_user_data::instance_index */
constexpr uint32_t kGfx12HeaderBvhOffset = 0u;           /* radv_accel_struct_header::bvh_offset */

constexpr uint32_t kGfx12HwStackMaxBaseDwords = 16384u;  /* GFX12 14-bit base (<< 15) */
constexpr uint32_t kGfx12HwStackStrideThreads = 32u;
constexpr uint32_t kGfx12HwStackEntriesSingle = 16u;
constexpr uint32_t kGfx12HwStackEntriesMulti = 8u;
constexpr uint32_t kGfx12MaxMlasLevels = 4u;
constexpr uint32_t kGfx12MaxLdsBytes = 65536u;
constexpr uint32_t kGfx12ScratchChunkBytes = 256u;
constexpr uint32_t kGfx12MlasLevelStateBytes = 52u;

/* Ray flags bitmask (matches Metal/NIR ray query flags). */
constexpr uint32_t kRayFlagForceOpaque = 1u << 0;
constexpr uint32_t kRayFlagForceNotOpaque = 1u << 1;
constexpr uint32_t kRayFlagTerminateOnFirstHit = 1u << 2;
constexpr uint32_t kRayFlagSkipClosestHit = 1u << 3;
constexpr uint32_t kRayFlagCullBack = 1u << 4;
constexpr uint32_t kRayFlagCullFront = 1u << 5;
constexpr uint32_t kRayFlagCullOpaque = 1u << 6;
constexpr uint32_t kRayFlagCullNoOpaque = 1u << 7;
constexpr uint32_t kRayFlagSkipTriangles = 1u << 8;
constexpr uint32_t kRayFlagSkipAabbs = 1u << 9;

constexpr uint32_t kIsecTypeNone = 0u;
constexpr uint32_t kIsecTypeTriangle = 1u;
constexpr uint32_t kIsecTypeAabb = 2u;

inline uint32_t align_up_u32(uint32_t v, uint32_t a) {
   return (v + a - 1u) & ~(a - 1u);
}

/* Garnet 256B odd-interleaved GFX12 scratch stride prevents bank aliasing across waves. */
inline uint32_t compute_gfx12_odd_scratch_stride(uint32_t per_lane_bytes) {
   if (per_lane_bytes == 0u) return 0u;
   uint32_t chunks = (per_lane_bytes + kGfx12ScratchChunkBytes - 1u) / kGfx12ScratchChunkBytes;
   if ((chunks & 1u) == 0u) ++chunks;
   return chunks * kGfx12ScratchChunkBytes;
}

enum RqIsecField : unsigned {
   ISEC_PRIM_ADDR = 0,
   ISEC_PRIM_ID,
   ISEC_GEOM_ID_FLAGS,
   ISEC_INST_ADDR,
   ISEC_TYPE,
   ISEC_OPAQUE,
   ISEC_FRONTFACE,
   ISEC_SBT_FLAGS,
   ISEC_BARY,
   ISEC_T,
   ISEC_BASE_COUNT,
   ISEC_INST_LEVEL = ISEC_BASE_COUNT,
   ISEC_LVL_INST_ADDR0,
   ISEC_LVL_INST_ADDR1,
   ISEC_LVL_INST_ADDR2,
   ISEC_LVL_INST_ADDR3,
   ISEC_FULL_COUNT,
};

enum RqStateField : unsigned {
   RQ_ROOT_BVH = 0,
   RQ_FLAGS,
   RQ_CULL_MASK,
   RQ_ORIGIN,
   RQ_TMIN,
   RQ_TMAX,
   RQ_DIR,
   RQ_INCOMPLETE,
   RQ_CANDIDATE,
   RQ_CLOSEST,
   RQ_TRAV_ORIGIN,
   RQ_TRAV_DIR,
   RQ_TRAV_BVH,
   RQ_TRAV_STACK,
   RQ_TRAV_TOP_STACK,
   RQ_TRAV_WATERMARK,
   RQ_TRAV_CUR_NODE,
   RQ_TRAV_PREV_NODE,
   RQ_TRAV_PARENT_NODE,
   RQ_TRAV_INST_TOP,
   RQ_TRAV_INST_BOT,
   RQ_TRAV_SECOND_ITER,
   RQ_SW_STACK,
   RQ_BASE_COUNT,
   RQ_TRAV_INST_LEVEL = RQ_BASE_COUNT,
   RQ_LVL_TOP_STACK0,
   RQ_LVL_TOP_STACK1,
   RQ_LVL_TOP_STACK2,
   RQ_LVL_TOP_STACK3,
   RQ_LVL_BVH0,
   RQ_LVL_BVH1,
   RQ_LVL_BVH2,
   RQ_LVL_BVH3,
   RQ_LVL_ORIG0,
   RQ_LVL_ORIG1,
   RQ_LVL_ORIG2,
   RQ_LVL_ORIG3,
   RQ_LVL_DIR0,
   RQ_LVL_DIR1,
   RQ_LVL_DIR2,
   RQ_LVL_DIR3,
   RQ_LVL_INST_TOP0,
   RQ_LVL_INST_TOP1,
   RQ_LVL_INST_TOP2,
   RQ_LVL_INST_TOP3,
   RQ_LVL_INST_ADDR0,
   RQ_LVL_INST_ADDR1,
   RQ_LVL_INST_ADDR2,
   RQ_LVL_INST_ADDR3,
   RQ_MLAS_CUR_ORIG,
   RQ_MLAS_CUR_DIR,
   RQ_FULL_COUNT,
};

const glsl_type *make_isec_struct_type(bool allow_mlas) {
   glsl_struct_field f[ISEC_FULL_COUNT] = {};
   auto set = [&](unsigned idx, const glsl_type *t, const char *n) {
      f[idx].type = t;
      f[idx].name = n;
   };
   set(ISEC_PRIM_ADDR, glsl_uint64_t_type(), "prim_addr");
   set(ISEC_PRIM_ID, glsl_uint_type(), "prim_id");
   set(ISEC_GEOM_ID_FLAGS, glsl_uint_type(), "geom_id_flags");
   set(ISEC_INST_ADDR, glsl_uint64_t_type(), "inst_addr");
   set(ISEC_TYPE, glsl_uint_type(), "isec_type");
   set(ISEC_OPAQUE, glsl_bool_type(), "opaque");
   set(ISEC_FRONTFACE, glsl_bool_type(), "frontface");
   set(ISEC_SBT_FLAGS, glsl_uint_type(), "sbt_flags");
   set(ISEC_BARY, glsl_vec2_type(), "bary");
   set(ISEC_T, glsl_float_type(), "t");
   if (allow_mlas) {
      set(ISEC_INST_LEVEL, glsl_uint_type(), "inst_level");
      set(ISEC_LVL_INST_ADDR0, glsl_uint64_t_type(), "lvl_inst0");
      set(ISEC_LVL_INST_ADDR1, glsl_uint64_t_type(), "lvl_inst1");
      set(ISEC_LVL_INST_ADDR2, glsl_uint64_t_type(), "lvl_inst2");
      set(ISEC_LVL_INST_ADDR3, glsl_uint64_t_type(), "lvl_inst3");
   }
   return glsl_struct_type(f, allow_mlas ? ISEC_FULL_COUNT : ISEC_BASE_COUNT,
                           allow_mlas ? "gm_rt_isec_mlas" : "gm_rt_isec", false);
}

const glsl_type *make_rq_struct_type(bool allow_mlas, uint32_t sw_stack_entries) {
   glsl_struct_field f[RQ_FULL_COUNT] = {};
   const glsl_type *isec_t = make_isec_struct_type(allow_mlas);
   auto set = [&](unsigned idx, const glsl_type *t, const char *n) {
      f[idx].type = t;
      f[idx].name = n;
   };
   set(RQ_ROOT_BVH, glsl_uint64_t_type(), "root_bvh");
   set(RQ_FLAGS, glsl_uint_type(), "flags");
   set(RQ_CULL_MASK, glsl_uint_type(), "cull_mask");
   set(RQ_ORIGIN, glsl_vec_type(3), "origin");
   set(RQ_TMIN, glsl_float_type(), "tmin");
   set(RQ_TMAX, glsl_float_type(), "tmax");
   set(RQ_DIR, glsl_vec_type(3), "dir");
   set(RQ_INCOMPLETE, glsl_bool_type(), "incomplete");
   set(RQ_CANDIDATE, isec_t, "candidate");
   set(RQ_CLOSEST, isec_t, "closest");
   set(RQ_TRAV_ORIGIN, glsl_vec_type(3), "trav_origin");
   set(RQ_TRAV_DIR, glsl_vec_type(3), "trav_dir");
   set(RQ_TRAV_BVH, glsl_uint64_t_type(), "trav_bvh");
   set(RQ_TRAV_STACK, glsl_uint_type(), "trav_stack");
   set(RQ_TRAV_TOP_STACK, glsl_uint_type(), "trav_top_stack");
   set(RQ_TRAV_WATERMARK, glsl_uint_type(), "trav_watermark");
   set(RQ_TRAV_CUR_NODE, glsl_uint_type(), "trav_cur");
   set(RQ_TRAV_PREV_NODE, glsl_uint_type(), "trav_prev");
   set(RQ_TRAV_PARENT_NODE, glsl_uint_type(), "trav_parent");
   set(RQ_TRAV_INST_TOP, glsl_uint_type(), "trav_inst_top");
   set(RQ_TRAV_INST_BOT, glsl_uint_type(), "trav_inst_bot");
   set(RQ_TRAV_SECOND_ITER, glsl_bool_type(), "trav_second");
   set(RQ_SW_STACK, glsl_array_type(glsl_uint_type(), std::max(1u, sw_stack_entries), 0), "sw_stack");
   if (allow_mlas) {
      set(RQ_TRAV_INST_LEVEL, glsl_uint_type(), "inst_level");
      set(RQ_LVL_TOP_STACK0, glsl_uint_type(), "lvl_top0");
      set(RQ_LVL_TOP_STACK1, glsl_uint_type(), "lvl_top1");
      set(RQ_LVL_TOP_STACK2, glsl_uint_type(), "lvl_top2");
      set(RQ_LVL_TOP_STACK3, glsl_uint_type(), "lvl_top3");
      set(RQ_LVL_BVH0, glsl_uint64_t_type(), "lvl_bvh0");
      set(RQ_LVL_BVH1, glsl_uint64_t_type(), "lvl_bvh1");
      set(RQ_LVL_BVH2, glsl_uint64_t_type(), "lvl_bvh2");
      set(RQ_LVL_BVH3, glsl_uint64_t_type(), "lvl_bvh3");
      set(RQ_LVL_ORIG0, glsl_vec_type(3), "lvl_orig0");
      set(RQ_LVL_ORIG1, glsl_vec_type(3), "lvl_orig1");
      set(RQ_LVL_ORIG2, glsl_vec_type(3), "lvl_orig2");
      set(RQ_LVL_ORIG3, glsl_vec_type(3), "lvl_orig3");
      set(RQ_LVL_DIR0, glsl_vec_type(3), "lvl_dir0");
      set(RQ_LVL_DIR1, glsl_vec_type(3), "lvl_dir1");
      set(RQ_LVL_DIR2, glsl_vec_type(3), "lvl_dir2");
      set(RQ_LVL_DIR3, glsl_vec_type(3), "lvl_dir3");
      set(RQ_LVL_INST_TOP0, glsl_uint_type(), "lvl_itop0");
      set(RQ_LVL_INST_TOP1, glsl_uint_type(), "lvl_itop1");
      set(RQ_LVL_INST_TOP2, glsl_uint_type(), "lvl_itop2");
      set(RQ_LVL_INST_TOP3, glsl_uint_type(), "lvl_itop3");
      set(RQ_LVL_INST_ADDR0, glsl_uint64_t_type(), "lvl_iaddr0");
      set(RQ_LVL_INST_ADDR1, glsl_uint64_t_type(), "lvl_iaddr1");
      set(RQ_LVL_INST_ADDR2, glsl_uint64_t_type(), "lvl_iaddr2");
      set(RQ_LVL_INST_ADDR3, glsl_uint64_t_type(), "lvl_iaddr3");
      set(RQ_MLAS_CUR_ORIG, glsl_vec_type(3), "mlas_cur_orig");
      set(RQ_MLAS_CUR_DIR, glsl_vec_type(3), "mlas_cur_dir");
   }
   return glsl_struct_type(f, allow_mlas ? RQ_FULL_COUNT : RQ_BASE_COUNT,
                           allow_mlas ? "gm_rt_rq_mlas" : "gm_rt_rq", false);
}

struct LoweredRqInfo {
   nir_variable *var = nullptr;
   bool allow_mlas = false;
   bool use_bvh_stack_rtn = false;
   bool shared_stack = false;
   uint32_t shared_base = 0u;
   uint32_t stack_entries = 0u;
   uint32_t wg_size = 64u;
};

inline nir_deref_instr *rq_fld(nir_builder *b, nir_deref_instr *rq, RqStateField fld) {
   return nir_build_deref_struct(b, rq, fld);
}
inline nir_def *rq_ld(nir_builder *b, nir_deref_instr *rq, RqStateField fld) {
   return nir_load_deref(b, rq_fld(b, rq, fld));
}
inline void rq_st(nir_builder *b, nir_deref_instr *rq, RqStateField fld, nir_def *v) {
   nir_store_deref(b, rq_fld(b, rq, fld), v, (1u << v->num_components) - 1u);
}
inline nir_deref_instr *is_fld(nir_builder *b, nir_deref_instr *isec, RqIsecField fld) {
   return nir_build_deref_struct(b, isec, fld);
}
inline nir_def *is_ld(nir_builder *b, nir_deref_instr *isec, RqIsecField fld) {
   return nir_load_deref(b, is_fld(b, isec, fld));
}
inline void is_st(nir_builder *b, nir_deref_instr *isec, RqIsecField fld, nir_def *v) {
   nir_store_deref(b, is_fld(b, isec, fld), v, (1u << v->num_components) - 1u);
}

nir_def *build_addr_to_node_gfx12(nir_builder *b, nir_def *addr, nir_def *flags) {
   constexpr uint64_t kBvhSize = 1ull << 42;
   nir_def *node = nir_iand_imm(b, nir_ushr_imm(b, addr, 3), (kBvhSize - 1ull) << 3);
   nir_def *hw_flags = nir_iand_imm(
       b, flags,
       ~(kRayFlagTerminateOnFirstHit | kRayFlagSkipClosestHit |
         kRayFlagSkipTriangles | kRayFlagSkipAabbs));
   return nir_ior(b, node, nir_ishl_imm(b, nir_u2u64(b, hw_flags), 54));
}

nir_def *build_node_to_addr_gfx12(nir_builder *b, nir_def *node, bool skip_type_and) {
   nir_def *addr = skip_type_and ? node : nir_iand_imm(b, node, ~7ull);
   addr = nir_ishl_imm(b, addr, 3);
   return nir_iand_imm(b, addr, (1ull << 48) - 1ull);
}

nir_def *build_bvh_stack_rtn_addr_gfx12(nir_builder *b, nir_def *stack_idx,
                                        uint32_t wg_size, uint32_t shared_base,
                                        uint32_t stack_entries) {
   assert((shared_base % 4u) == 0u);
   if (wg_size > kGfx12HwStackStrideThreads) {
      nir_def *w32_tid = nir_iand_imm(b, stack_idx, 0x1Fu);
      nir_def *w32_gid = nir_ushr_imm(b, stack_idx, 5);
      nir_def *grp_base = nir_imul_imm(b, w32_gid, stack_entries * kGfx12HwStackStrideThreads);
      stack_idx = nir_iadd(b, w32_tid, grp_base);
   }
   stack_idx = nir_iadd_imm(b, stack_idx, shared_base / 4u);
   return nir_ishl_imm(b, stack_idx, 15);
}

nir_def *create_bvh8_descriptor_gfx12(nir_builder *b, nir_def *terminate_first,
                                      nir_def **out_no_midpoint) {
   constexpr uint64_t kBvhSize = 1ull << 42;
   constexpr uint32_t kSortTriFirst = 1u << (52u - 32u);
   constexpr uint32_t kBoxSortLargest = 1u << (53u - 32u);
   constexpr uint32_t kBoxSortMidpoint = 1u << (54u - 32u);
   constexpr uint32_t kBoxSortEnable = 1u << (63u - 32u);
   constexpr uint32_t kBaseDw1 = kSortTriFirst | kBoxSortEnable;
   constexpr uint32_t kDw2 = static_cast<uint32_t>((kBvhSize - 1ull) & 0xFFFFFFFFull);
   constexpr uint32_t kDw3 =
       static_cast<uint32_t>((kBvhSize - 1ull) >> 32) |
       (1u << (115u - 96u)) | /* compressed_format_en */
       (1u << (117u - 96u)) | /* wide_sort_en */
       (1u << (118u - 96u)) | /* instance_en */
       (1u << (119u - 96u)) | /* pointer_flags */
       (1u << (120u - 96u)) | /* triangle_return_mode (IJ) */
       (1u << 31u);

   nir_def *no_mid = nir_vote_any(b, 1, terminate_first);
   if (out_no_midpoint) *out_no_midpoint = no_mid;
   nir_def *dw1 = nir_bcsel(b, no_mid, nir_imm_int(b, kBaseDw1),
                            nir_imm_int(b, kBaseDw1 | kBoxSortMidpoint));
   dw1 = nir_bcsel(b, nir_vote_all(b, 1, terminate_first),
                   nir_imm_int(b, kBaseDw1 | kBoxSortLargest), dw1);
   return nir_vec4(b, nir_imm_int(b, 0), dw1, nir_imm_int(b, kDw2), nir_imm_int(b, kDw3));
}

void copy_candidate_to_closest(nir_builder *b, nir_deref_instr *rq, bool allow_mlas) {
   nir_deref_instr *dst = rq_fld(b, rq, RQ_CLOSEST);
   nir_deref_instr *src = rq_fld(b, rq, RQ_CANDIDATE);
   const unsigned n = allow_mlas ? ISEC_FULL_COUNT : ISEC_BASE_COUNT;
   for (unsigned i = 0; i < n; ++i) {
      nir_copy_deref(b, is_fld(b, dst, static_cast<RqIsecField>(i)),
                     is_fld(b, src, static_cast<RqIsecField>(i)));
   }
}

void load_matrix_3x4(nir_builder *b, nir_def *base_addr, uint32_t offset, nir_def *rows[3]) {
   for (unsigned r = 0; r < 3u; ++r) {
      rows[r] = nir_load_global(b, 4, 32, nir_iadd_imm(b, base_addr, offset + r * 16u),
                                .access = ACCESS_NON_WRITEABLE, .align_mul = 16u);
   }
}

nir_def *vec3_mul_mat3x4(nir_builder *b, nir_def *v, nir_def *rows[3], bool translate) {
   nir_def *out[3];
   for (unsigned r = 0; r < 3u; ++r) {
      nir_def *acc = nir_fmul(b, nir_channel(b, v, 0), nir_channel(b, rows[r], 0));
      acc = nir_ffma(b, nir_channel(b, v, 1), nir_channel(b, rows[r], 1), acc);
      acc = nir_ffma(b, nir_channel(b, v, 2), nir_channel(b, rows[r], 2), acc);
      if (translate) acc = nir_fadd(b, acc, nir_channel(b, rows[r], 3));
      out[r] = acc;
   }
   return nir_vec(b, out, 3);
}

nir_def *select_mlas_inst_addr(nir_builder *b, nir_deref_instr *isec, nir_def *lvl) {
   nir_def *addr =
       is_ld(b, isec, static_cast<RqIsecField>(ISEC_LVL_INST_ADDR0 + (kGfx12MaxMlasLevels - 1u)));
   for (unsigned lv = kGfx12MaxMlasLevels - 1u; lv-- > 0u;) {
      addr = nir_bcsel(b, nir_ieq_imm(b, lvl, lv),
                       is_ld(b, isec, static_cast<RqIsecField>(ISEC_LVL_INST_ADDR0 + lv)), addr);
   }
   return addr;
}

void emit_sw_stack_store(nir_builder *b, const LoweredRqInfo &info,
                         nir_deref_instr *rq, nir_def *idx, nir_def *val) {
   if (info.shared_stack) {
      nir_store_shared(b, val, idx, .base = static_cast<int>(info.shared_base), .align_mul = 4u);
   } else {
      nir_deref_instr *arr = rq_fld(b, rq, RQ_SW_STACK);
      nir_store_deref(b, nir_build_deref_array(b, arr, idx), val, 1);
   }
}

nir_def *emit_sw_stack_load(nir_builder *b, const LoweredRqInfo &info,
                            nir_deref_instr *rq, nir_def *idx) {
   if (info.shared_stack) {
      return nir_load_shared(b, 1, 32, idx, .base = static_cast<int>(info.shared_base),
                             .align_mul = 4u);
   }
   nir_deref_instr *arr = rq_fld(b, rq, RQ_SW_STACK);
   return nir_load_deref(b, nir_build_deref_array(b, arr, idx));
}

void emit_lower_rq_init(nir_builder *b, nir_intrinsic_instr *intr,
                        const LoweredRqInfo &info, nir_deref_instr *rq) {
   nir_deref_instr *closest = rq_fld(b, rq, RQ_CLOSEST);
   nir_deref_instr *cand = rq_fld(b, rq, RQ_CANDIDATE);

   nir_def *as_va = intr->src[1].ssa;
   nir_def *flags = intr->src[2].ssa;
   nir_def *cull = nir_ishl_imm(b, intr->src[3].ssa, 24);
   nir_def *origin = intr->src[4].ssa;
   nir_def *tmin = intr->src[5].ssa;
   nir_def *dir = intr->src[6].ssa;
   nir_def *tmax = intr->src[7].ssa;

   rq_st(b, rq, RQ_FLAGS, flags);
   rq_st(b, rq, RQ_CULL_MASK, cull);
   rq_st(b, rq, RQ_ORIGIN, origin);
   rq_st(b, rq, RQ_TRAV_ORIGIN, origin);
   rq_st(b, rq, RQ_TMIN, tmin);
   rq_st(b, rq, RQ_DIR, dir);
   rq_st(b, rq, RQ_TRAV_DIR, dir);
   rq_st(b, rq, RQ_TMAX, tmax);

   is_st(b, closest, ISEC_T, tmax);
   is_st(b, closest, ISEC_TYPE, nir_imm_int(b, kIsecTypeNone));
   /* Never seed ISEC_INST_ADDR with as_va: an AS header is not an instance node, and
    * partial-threadgroup OOB lanes carry as_va == 0. Keep 0 until an instance is entered. */
   is_st(b, closest, ISEC_INST_ADDR, nir_imm_int64(b, 0));
   is_st(b, closest, ISEC_BARY, nir_imm_vec2(b, 0.0f, 0.0f));
   is_st(b, closest, ISEC_PRIM_ID, nir_imm_int(b, 0));
   is_st(b, closest, ISEC_GEOM_ID_FLAGS, nir_imm_int(b, 0));
   is_st(b, closest, ISEC_FRONTFACE, nir_imm_false(b));
   is_st(b, closest, ISEC_OPAQUE, nir_imm_true(b));
   is_st(b, closest, ISEC_SBT_FLAGS, nir_imm_int(b, 0));
   is_st(b, closest, ISEC_PRIM_ADDR, as_va);
   is_st(b, cand, ISEC_INST_ADDR, nir_imm_int64(b, 0));
   is_st(b, cand, ISEC_TYPE, nir_imm_int(b, kIsecTypeNone));
   is_st(b, cand, ISEC_T, tmax);

   nir_def *zero_off = nir_imm_int(b, 0);
   nir_def *non_null = nir_ine_imm(b, as_va, 0);
   nir_push_if(b, non_null);
   nir_def *loaded_off = nir_load_global(
       b, 1, 32, nir_iadd_imm(b, as_va, kGfx12HeaderBvhOffset),
       .access = ACCESS_NON_WRITEABLE, .align_mul = 4u);
   nir_pop_if(b, nullptr);
   nir_def *bvh_off = nir_if_phi(b, loaded_off, zero_off);
   nir_def *bvh_base = build_addr_to_node_gfx12(b, nir_iadd(b, as_va, nir_u2u64(b, bvh_off)), flags);

   rq_st(b, rq, RQ_ROOT_BVH, bvh_base);
   rq_st(b, rq, RQ_TRAV_BVH, bvh_base);

   if (info.use_bvh_stack_rtn) {
      nir_def *lid = nir_load_local_invocation_index(b);
      nir_def *hw_addr = build_bvh_stack_rtn_addr_gfx12(
          b, lid, info.wg_size, info.shared_base, info.stack_entries);
      rq_st(b, rq, RQ_TRAV_STACK, hw_addr);
      rq_st(b, rq, RQ_TRAV_WATERMARK, hw_addr);
   } else if (info.shared_stack) {
      nir_def *base = nir_imul_imm(b, nir_load_local_invocation_index(b), 4u);
      rq_st(b, rq, RQ_TRAV_STACK, base);
      rq_st(b, rq, RQ_TRAV_WATERMARK, base);
   } else {
      rq_st(b, rq, RQ_TRAV_STACK, nir_imm_int(b, 0));
      rq_st(b, rq, RQ_TRAV_WATERMARK, nir_imm_int(b, 0));
   }

   rq_st(b, rq, RQ_TRAV_CUR_NODE, nir_imm_int(b, kGfx12BvhRootNode));
   rq_st(b, rq, RQ_TRAV_PREV_NODE, nir_imm_int(b, kGfx12BvhInvalidNode));
   rq_st(b, rq, RQ_TRAV_PARENT_NODE, nir_imm_int(b, kGfx12BvhInvalidNode));
   rq_st(b, rq, RQ_TRAV_INST_TOP, nir_imm_int(b, kGfx12BvhInvalidNode));
   rq_st(b, rq, RQ_TRAV_INST_BOT, nir_imm_int(b, kGfx12BvhNoInstanceRoot));
   rq_st(b, rq, RQ_TRAV_SECOND_ITER, nir_imm_false(b));
   rq_st(b, rq, RQ_TRAV_TOP_STACK, nir_imm_int(b, -1));

   if (info.allow_mlas) {
      rq_st(b, rq, RQ_TRAV_INST_LEVEL, nir_imm_int(b, 0));
      rq_st(b, rq, RQ_MLAS_CUR_ORIG, origin);
      rq_st(b, rq, RQ_MLAS_CUR_DIR, dir);
      is_st(b, closest, ISEC_INST_LEVEL, nir_imm_int(b, 0));
      is_st(b, cand, ISEC_INST_LEVEL, nir_imm_int(b, 0));
      for (unsigned i = 0; i < kGfx12MaxMlasLevels; ++i) {
         is_st(b, closest, static_cast<RqIsecField>(ISEC_LVL_INST_ADDR0 + i), nir_imm_int64(b, 0));
         is_st(b, cand, static_cast<RqIsecField>(ISEC_LVL_INST_ADDR0 + i), nir_imm_int64(b, 0));
         rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_TOP_STACK0 + i), nir_imm_int(b, -1));
         rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_BVH0 + i), bvh_base);
         rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_ORIG0 + i), origin);
         rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_DIR0 + i), dir);
         rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_INST_TOP0 + i),
               nir_imm_int(b, kGfx12BvhInvalidNode));
         rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_INST_ADDR0 + i), nir_imm_int64(b, 0));
      }
   }
   rq_st(b, rq, RQ_INCOMPLETE, non_null);
}

/* Leave a single-level instance: when the stack says so, or when the parent walk that follows a
 * stack overflow has reached the root of the bottom-level structure. The instance node becomes
 * the previous node, so the parent walk continues in the top-level structure. */
void emit_instance_exit(nir_builder *b, const LoweredRqInfo &info, nir_deref_instr *rq,
                        nir_def *stack_exit) {
   nir_def *root_exit =
       nir_iand(b, nir_ieq_imm(b, rq_ld(b, rq, RQ_TRAV_CUR_NODE), kGfx12BvhInvalidNode),
                nir_ieq(b, rq_ld(b, rq, RQ_TRAV_PREV_NODE), rq_ld(b, rq, RQ_TRAV_INST_BOT)));
   nir_if *nif = nir_push_if(b, nir_ior(b, stack_exit, root_exit));
   nif->control = nir_selection_control_dont_flatten;
   {
      if (info.use_bvh_stack_rtn)
         rq_st(b, rq, RQ_TRAV_STACK,
               nir_ior_imm(b, rq_ld(b, rq, RQ_TRAV_STACK), kGfx12BvhStackFlagTlasPop));
      else
         rq_st(b, rq, RQ_TRAV_TOP_STACK, nir_imm_int(b, -1));
      rq_st(b, rq, RQ_TRAV_PREV_NODE, rq_ld(b, rq, RQ_TRAV_INST_TOP));
      rq_st(b, rq, RQ_TRAV_INST_BOT, nir_imm_int(b, kGfx12BvhNoInstanceRoot));
      rq_st(b, rq, RQ_TRAV_BVH, rq_ld(b, rq, RQ_ROOT_BVH));
      rq_st(b, rq, RQ_TRAV_ORIGIN, rq_ld(b, rq, RQ_ORIGIN));
      rq_st(b, rq, RQ_TRAV_DIR, rq_ld(b, rq, RQ_DIR));
   }
   nir_pop_if(b, nullptr);
}

nir_def *emit_lower_rq_proceed_gfx12(nir_builder *b, const LoweredRqInfo &info,
                                     nir_deref_instr *rq) {
   assert(!info.allow_mlas || !info.use_bvh_stack_rtn);

   nir_deref_instr *closest = rq_fld(b, rq, RQ_CLOSEST);
   nir_deref_instr *cand = rq_fld(b, rq, RQ_CANDIDATE);
   const uint32_t stride = info.shared_stack ? (info.wg_size * 4u) : 1u;

   nir_push_if(b, rq_ld(b, rq, RQ_INCOMPLETE));
   {
      nir_variable *break_flag = nir_local_variable_create(b->impl, glsl_bool_type(), "rq_brk");
      nir_store_var(b, break_flag, nir_imm_false(b), 1);
      nir_variable *intrin_res = nir_local_variable_create(b->impl, glsl_uvec_type(8), "bvh_res");
      nir_variable *last_node = nir_local_variable_create(b->impl, glsl_uint_type(), "last_node");
      nir_variable *test_tmax = nir_local_variable_create(b->impl, glsl_float_type(), "test_tmax");

      nir_def *flags = rq_ld(b, rq, RQ_FLAGS);
      nir_def *force_opaque = nir_test_mask(b, flags, kRayFlagForceOpaque);
      nir_def *force_not_opaque = nir_test_mask(b, flags, kRayFlagForceNotOpaque);
      nir_def *term_first = nir_test_mask(b, flags, kRayFlagTerminateOnFirstHit);
      nir_def *no_cull_front = nir_inot(b, nir_test_mask(b, flags, kRayFlagCullFront));
      nir_def *no_cull_back = nir_inot(b, nir_test_mask(b, flags, kRayFlagCullBack));
      nir_def *no_cull_op = nir_inot(b, nir_test_mask(b, flags, kRayFlagCullOpaque));
      nir_def *no_cull_noop = nir_inot(b, nir_test_mask(b, flags, kRayFlagCullNoOpaque));
      nir_def *no_skip_tri = nir_inot(b, nir_test_mask(b, flags, kRayFlagSkipTriangles));
      nir_def *no_skip_aabb = nir_inot(b, nir_test_mask(b, flags, kRayFlagSkipAabbs));

      nir_def *no_mid = nullptr;
      nir_def *desc = create_bvh8_descriptor_gfx12(b, term_first, &no_mid);
      nir_def *cull_shift = nir_ishr_imm(b, rq_ld(b, rq, RQ_CULL_MASK), 24);

      nir_push_loop(b);
      {
         if (info.use_bvh_stack_rtn) {
            nir_push_if(b, nir_ieq_imm(b, rq_ld(b, rq, RQ_TRAV_CUR_NODE), kGfx12BvhStackTerminalNode));
            {
               rq_st(b, rq, RQ_INCOMPLETE, nir_imm_false(b));
               nir_jump(b, nir_jump_break);
            }
            nir_pop_if(b, nullptr);

            emit_instance_exit(b, info, rq,
                               nir_test_mask(b, rq_ld(b, rq, RQ_TRAV_STACK),
                                             kGfx12BvhStackFlagTlasPop));
         }

         nir_store_var(b, test_tmax, is_ld(b, closest, ISEC_T), 1);

         nir_push_if(b, nir_ieq_imm(b, rq_ld(b, rq, RQ_TRAV_CUR_NODE), kGfx12BvhInvalidNode));
         {
            if (!info.use_bvh_stack_rtn) {
               nir_push_if(b, nir_ilt_imm(b, rq_ld(b, rq, RQ_TRAV_STACK), stride));
               {
                  rq_st(b, rq, RQ_INCOMPLETE, nir_imm_false(b));
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_if(b, nullptr);

               if (info.allow_mlas) {
                  /* Multi-level MLAS instance exit loop */
                  nir_push_loop(b);
                  {
                     nir_def *lvl = rq_ld(b, rq, RQ_TRAV_INST_LEVEL);
                     nir_def *at_root = nir_ieq_imm(b, lvl, 0);
                     nir_def *pm1 = nir_iadd_imm(b, lvl, -1);
                     auto select_lvl_field = [&](RqStateField base) -> nir_def * {
                        nir_def *v = rq_ld(
                            b, rq, static_cast<RqStateField>(base + (kGfx12MaxMlasLevels - 1u)));
                        for (unsigned lv = kGfx12MaxMlasLevels - 1u; lv-- > 0u;) {
                           v = nir_bcsel(b, nir_ieq_imm(b, pm1, lv),
                                         rq_ld(b, rq, static_cast<RqStateField>(base + lv)), v);
                        }
                        return v;
                     };
                     nir_def *top_s = select_lvl_field(RQ_LVL_TOP_STACK0);
                     nir_def *root_exit =
                         nir_ieq_imm(b, rq_ld(b, rq, RQ_TRAV_PREV_NODE), kGfx12BvhRootNode);
                     nir_def *should_pop = nir_iand(
                         b, nir_inot(b, at_root),
                         nir_ior(b, root_exit, nir_ige(b, top_s, rq_ld(b, rq, RQ_TRAV_STACK))));
                     nir_push_if(b, nir_inot(b, should_pop));
                     nir_jump(b, nir_jump_break);
                     nir_pop_if(b, nullptr);

                     nir_def *p_bvh = select_lvl_field(RQ_LVL_BVH0);
                     nir_def *p_orig = select_lvl_field(RQ_LVL_ORIG0);
                     nir_def *p_dir = select_lvl_field(RQ_LVL_DIR0);
                     nir_def *p_top = select_lvl_field(RQ_LVL_INST_TOP0);
                     /* pm1 is the restored nesting depth (1..kGfx12MaxMlasLevels-1); the active
                      * parent instance node for depth pm1 lives in slot (pm1 - 1). */
                     nir_def *p_inst_addr = rq_ld(b, rq, RQ_LVL_INST_ADDR0);
                     for (unsigned lv = 2u; lv < kGfx12MaxMlasLevels; ++lv) {
                        p_inst_addr = nir_bcsel(
                            b, nir_ieq_imm(b, pm1, lv),
                            rq_ld(b, rq, static_cast<RqStateField>(RQ_LVL_INST_ADDR0 + (lv - 1u))),
                            p_inst_addr);
                     }
                     rq_st(b, rq, RQ_TRAV_PREV_NODE, p_top);
                     rq_st(b, rq, RQ_TRAV_BVH, p_bvh);
                     rq_st(b, rq, RQ_TRAV_ORIGIN, p_orig);
                     rq_st(b, rq, RQ_TRAV_DIR, p_dir);
                     rq_st(b, rq, RQ_MLAS_CUR_ORIG, p_orig);
                     rq_st(b, rq, RQ_MLAS_CUR_DIR, p_dir);
                     rq_st(b, rq, RQ_TRAV_INST_LEVEL, pm1);
                     is_st(b, cand, ISEC_INST_LEVEL, pm1);
                     nir_push_if(b, nir_ine_imm(b, pm1, 0));
                     is_st(b, cand, ISEC_INST_ADDR, p_inst_addr);
                     nir_pop_if(b, nullptr);
                  }
                  nir_pop_loop(b, nullptr);
               } else {
                  emit_instance_exit(b, info, rq,
                                     nir_ige(b, rq_ld(b, rq, RQ_TRAV_TOP_STACK),
                                             rq_ld(b, rq, RQ_TRAV_STACK)));
               }
            }

            nir_def *overflow = info.use_bvh_stack_rtn
                                    ? nir_imm_true(b)
                                    : nir_ige(b, rq_ld(b, rq, RQ_TRAV_WATERMARK),
                                              rq_ld(b, rq, RQ_TRAV_STACK));
            nir_push_if(b, overflow);
            {
               nir_def *prev = rq_ld(b, rq, RQ_TRAV_PREV_NODE);
               nir_push_if(b, nir_test_mask(b, prev, kGfx12BvhNodeBoxMask));
               nir_def *is_inst = nir_test_mask(b, prev, kGfx12BvhNodeInstanceMask);
               nir_def *foff = nir_bcsel(
                   b, is_inst,
                   nir_imm_int(b, static_cast<int>(kGfx12InstParentIdOffset) -
                                      static_cast<int>(kGfx12BvhNodeInstance << 3)),
                   nir_imm_int(b, static_cast<int>(kGfx12BoxParentIdOffset) -
                                      static_cast<int>(kGfx12BvhNodeBox32 << 3)));
               nir_def *off = nir_iadd(b, nir_ishl_imm(b, prev, 3), foff);
               nir_def *bvh_a = build_node_to_addr_gfx12(b, rq_ld(b, rq, RQ_TRAV_BVH), true);
               nir_def *ld_par = nir_load_global(b, 1, 32, nir_iadd(b, bvh_a, nir_u2u64(b, off)),
                                                 .access = ACCESS_NON_WRITEABLE, .align_mul = 4u);
               nir_push_else(b, nullptr);
               nir_def *pr_par = rq_ld(b, rq, RQ_TRAV_PARENT_NODE);
               nir_pop_if(b, nullptr);
               nir_def *parent = nir_if_phi(b, ld_par, pr_par);

               nir_push_if(b, nir_ieq_imm(b, parent, kGfx12BvhInvalidNode));
               {
                  rq_st(b, rq, RQ_INCOMPLETE, nir_imm_false(b));
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_if(b, nullptr);
               rq_st(b, rq, RQ_TRAV_CUR_NODE, parent);

               /* The parent walk finds the next child by its position after the previous one, and
                * midpoint sorting orders children by the tested range. Use the original range, or
                * the order changes once a hit shortens the ray and siblings are skipped. */
               nir_store_var(b, test_tmax,
                             nir_bcsel(b, no_mid, is_ld(b, closest, ISEC_T), rq_ld(b, rq, RQ_TMAX)), 1);
            }
            nir_push_else(b, nullptr);
            {
               if (!info.use_bvh_stack_rtn) {
                  nir_def *ns = nir_iadd_imm(b, rq_ld(b, rq, RQ_TRAV_STACK), -static_cast<int>(stride));
                  rq_st(b, rq, RQ_TRAV_STACK, ns);
                  nir_def *sptr = nir_umod_imm(b, ns, stride * info.stack_entries);
                  rq_st(b, rq, RQ_TRAV_CUR_NODE, emit_sw_stack_load(b, info, rq, sptr));
               }
               rq_st(b, rq, RQ_TRAV_PREV_NODE, nir_imm_int(b, kGfx12BvhInvalidNode));
            }
            nir_pop_if(b, nullptr);
         }
         nir_push_else(b, nullptr);
         {
            rq_st(b, rq, RQ_TRAV_PREV_NODE, nir_imm_int(b, kGfx12BvhInvalidNode));
         }
         nir_pop_if(b, nullptr);

         nir_def *node = rq_ld(b, rq, RQ_TRAV_CUR_NODE);
         nir_def *prev_node = rq_ld(b, rq, RQ_TRAV_PREV_NODE);
         rq_st(b, rq, RQ_TRAV_PREV_NODE, node);
         if (info.use_bvh_stack_rtn)
            nir_store_var(b, last_node, nir_imm_int(b, kGfx12BvhInvalidNode), 1);
         else
            rq_st(b, rq, RQ_TRAV_CUR_NODE, nir_imm_int(b, kGfx12BvhInvalidNode));

         nir_def *cur_bvh = rq_ld(b, rq, RQ_TRAV_BVH);
         nir_def *global_node = nir_iadd(b, cur_bvh, nir_u2u64(b, node));

         /* GFX12 hardware 8-wide BVH ray intersection instruction (image_bvh8_intersect_ray).
          * Keep its tied origin/dir inputs dead after the instruction so ACO never keeps
          * vector-aligned tied operands live across the call (avoids extra VGPR copies and
          * guards against ACO's resolve_vector_operands copy_kill bug on both single-level
          * and MLAS traversal). */
         nir_def *res = nir_bvh8_intersect_ray_amd(
             b, 32, desc, nir_unpack_64_2x32(b, cur_bvh), cull_shift,
             nir_load_var(b, test_tmax), rq_ld(b, rq, RQ_TRAV_ORIGIN),
             rq_ld(b, rq, RQ_TRAV_DIR), node);
         nir_store_var(b, intrin_res, nir_channels(b, res, 0xFF), 0xFF);
         nir_def *new_orig = nir_channels(b, res, 0x7u << 10);
         nir_def *new_dir = nir_channels(b, res, 0x7u << 13);
         rq_st(b, rq, RQ_TRAV_ORIGIN, new_orig);
         rq_st(b, rq, RQ_TRAV_DIR, new_dir);

         nir_push_if(b, nir_test_mask(b, node, kGfx12BvhNodeBoxMask));
         {
            nir_push_if(b, nir_test_mask(b, node, kGfx12BvhNodeInstanceMask));
            {
               /* Instance node: skip if culled or if instance nesting depth would overflow. */
               nir_def *inst_culled = nir_ieq_imm(b, nir_channel(b, res, 7), kGfx12BvhInvalidNode);
               nir_def *depth_exceeded =
                   info.allow_mlas
                       ? nir_uge_imm(b, rq_ld(b, rq, RQ_TRAV_INST_LEVEL), kGfx12MaxMlasLevels)
                       : nir_ine_imm(b, rq_ld(b, rq, RQ_TRAV_INST_BOT), kGfx12BvhNoInstanceRoot);
               nir_push_if(b, nir_ior(b, inst_culled, depth_exceeded));
               {
                  rq_st(b, rq, RQ_TRAV_ORIGIN,
                        info.allow_mlas ? rq_ld(b, rq, RQ_MLAS_CUR_ORIG) : rq_ld(b, rq, RQ_ORIGIN));
                  rq_st(b, rq, RQ_TRAV_DIR,
                        info.allow_mlas ? rq_ld(b, rq, RQ_MLAS_CUR_DIR) : rq_ld(b, rq, RQ_DIR));
                  if (info.use_bvh_stack_rtn) {
                     nir_store_var(b, intrin_res,
                                   nir_vector_insert_imm(b, nir_load_var(b, intrin_res),
                                                         nir_imm_int(b, kGfx12BvhStackSkip0To7), 7),
                                   0xFF);
                  }
               }
               nir_push_else(b, nullptr);
               {
                  nir_def *inst_addr = build_node_to_addr_gfx12(b, global_node, false);
                  is_st(b, cand, ISEC_INST_ADDR, inst_addr);
                  is_st(b, cand, ISEC_SBT_FLAGS, nir_channel(b, res, 6));
                  nir_def *new_bvh = nir_pack_64_2x32(b, nir_channels(b, res, 0x3u << 2));
                  rq_st(b, rq, RQ_TRAV_BVH, new_bvh);

                  if (info.allow_mlas) {
                     nir_def *clvl = rq_ld(b, rq, RQ_TRAV_INST_LEVEL);
                     nir_def *cstack = rq_ld(b, rq, RQ_TRAV_STACK);
                     nir_def *saved_orig = rq_ld(b, rq, RQ_MLAS_CUR_ORIG);
                     nir_def *saved_dir = rq_ld(b, rq, RQ_MLAS_CUR_DIR);
                     for (unsigned lv = 0; lv < kGfx12MaxMlasLevels; ++lv) {
                        nir_def *eq = nir_ieq_imm(b, clvl, lv);
                        rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_TOP_STACK0 + lv),
                              nir_bcsel(b, eq, cstack,
                                        rq_ld(b, rq, static_cast<RqStateField>(RQ_LVL_TOP_STACK0 + lv))));
                        rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_BVH0 + lv),
                              nir_bcsel(b, eq, cur_bvh,
                                        rq_ld(b, rq, static_cast<RqStateField>(RQ_LVL_BVH0 + lv))));
                        rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_ORIG0 + lv),
                              nir_bcsel(b, eq, saved_orig,
                                        rq_ld(b, rq, static_cast<RqStateField>(RQ_LVL_ORIG0 + lv))));
                        rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_DIR0 + lv),
                              nir_bcsel(b, eq, saved_dir,
                                        rq_ld(b, rq, static_cast<RqStateField>(RQ_LVL_DIR0 + lv))));
                        rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_INST_TOP0 + lv),
                              nir_bcsel(b, eq, node,
                                        rq_ld(b, rq, static_cast<RqStateField>(RQ_LVL_INST_TOP0 + lv))));
                        rq_st(b, rq, static_cast<RqStateField>(RQ_LVL_INST_ADDR0 + lv),
                              nir_bcsel(b, eq, inst_addr,
                                        rq_ld(b, rq, static_cast<RqStateField>(RQ_LVL_INST_ADDR0 + lv))));
                        is_st(b, cand, static_cast<RqIsecField>(ISEC_LVL_INST_ADDR0 + lv),
                              nir_bcsel(b, eq, inst_addr,
                                        is_ld(b, cand, static_cast<RqIsecField>(ISEC_LVL_INST_ADDR0 + lv))));
                     }
                     rq_st(b, rq, RQ_MLAS_CUR_ORIG, new_orig);
                     rq_st(b, rq, RQ_MLAS_CUR_DIR, new_dir);
                     nir_def *nlvl = nir_iadd_imm(b, clvl, 1);
                     rq_st(b, rq, RQ_TRAV_INST_LEVEL, nlvl);
                     is_st(b, cand, ISEC_INST_LEVEL, nlvl);
                     rq_st(b, rq, RQ_TRAV_CUR_NODE, nir_imm_int(b, kGfx12BvhRootNode));
                  } else {
                     rq_st(b, rq, RQ_TRAV_TOP_STACK, rq_ld(b, rq, RQ_TRAV_STACK));
                     if (info.use_bvh_stack_rtn) {
                        nir_def *c[8];
                        for (unsigned i = 0; i < 6u; ++i) c[i] = nir_channel(b, res, i);
                        c[6] = nir_imm_int(b, kGfx12BvhStackSkip0To7);
                        c[7] = nir_imm_int(b, kGfx12BvhRootNode);
                        nir_store_var(b, intrin_res, nir_vec(b, c, 8), 0xFF);
                     } else {
                        rq_st(b, rq, RQ_TRAV_CUR_NODE, nir_imm_int(b, kGfx12BvhRootNode));
                     }
                     rq_st(b, rq, RQ_TRAV_INST_BOT, nir_imm_int(b, kGfx12BvhRootNode));
                     rq_st(b, rq, RQ_TRAV_INST_TOP, node);
                  }
               }
               nir_pop_if(b, nullptr);
            }
            nir_push_else(b, nullptr);
            {
               /* Internal 8-wide box node */
               rq_st(b, rq, RQ_TRAV_PARENT_NODE, node);
               if (info.use_bvh_stack_rtn) {
                  nir_store_var(b, last_node, prev_node, 1);
               } else {
                  nir_push_if(b, nir_ieq_imm(b, prev_node, kGfx12BvhInvalidNode));
                  {
                     for (unsigned i = 7u; i >= 1u; --i) {
                        nir_def *ch = nir_channel(b, res, i);
                        nir_push_if(b, nir_ine_imm(b, ch, kGfx12BvhInvalidNode));
                        {
                           nir_def *st = rq_ld(b, rq, RQ_TRAV_STACK);
                           nir_def *sp = nir_umod_imm(b, st, info.stack_entries * stride);
                           emit_sw_stack_store(b, info, rq, sp, ch);
                           nir_def *nst = nir_iadd_imm(b, st, stride);
                           rq_st(b, rq, RQ_TRAV_STACK, nst);
                        }
                        nir_pop_if(b, nullptr);
                     }
                     nir_def *wm = nir_imax(
                         b, rq_ld(b, rq, RQ_TRAV_WATERMARK),
                         nir_iadd_imm(b, rq_ld(b, rq, RQ_TRAV_STACK),
                                      -static_cast<int>(info.stack_entries * stride)));
                     rq_st(b, rq, RQ_TRAV_WATERMARK, wm);
                     rq_st(b, rq, RQ_TRAV_CUR_NODE, nir_channel(b, res, 0));
                  }
                  nir_push_else(b, nullptr);
                  {
                     nir_def *next = nir_imm_int(b, kGfx12BvhInvalidNode);
                     for (unsigned i = 0; i < 7u; ++i) {
                        next = nir_bcsel(b, nir_ieq(b, prev_node, nir_channel(b, res, i)),
                                         nir_channel(b, res, i + 1u), next);
                     }
                     rq_st(b, rq, RQ_TRAV_CUR_NODE, next);
                  }
                  nir_pop_if(b, nullptr);
               }
            }
            nir_pop_if(b, nullptr);
         }
         nir_push_else(b, nullptr);
         {
            /* Leaf node: procedural AABB (bit 31 of res.y) or compressed triangle pair */
            if (info.use_bvh_stack_rtn) {
               nir_store_var(b, intrin_res,
                             nir_vector_insert_imm(b, nir_load_var(b, intrin_res),
                                                   nir_imm_int(b, kGfx12BvhStackSkip0To7), 7),
                             0xFF);
            }
            nir_push_if(b, nir_test_mask(b, nir_channel(b, res, 1), 1u << 31));
            {
               nir_push_if(b, no_skip_aabb);
               {
                  nir_def *op = nir_inot(b, nir_test_mask(b, nir_channel(b, res, 2), 1u << 31));
                  op = nir_bcsel(b, force_opaque, nir_imm_true(b),
                                 nir_bcsel(b, force_not_opaque, nir_imm_false(b), op));
                  nir_push_if(b, nir_bcsel(b, op, no_cull_op, no_cull_noop));
                  {
                     is_st(b, cand, ISEC_PRIM_ADDR, build_node_to_addr_gfx12(b, global_node, false));
                     is_st(b, cand, ISEC_PRIM_ID, nir_ishr_imm(b, nir_channel(b, res, 3), 1));
                     is_st(b, cand, ISEC_GEOM_ID_FLAGS, nir_ishr_imm(b, nir_channel(b, res, 8), 2));
                     is_st(b, cand, ISEC_OPAQUE, op);
                     is_st(b, cand, ISEC_TYPE, nir_imm_int(b, kIsecTypeAabb));
                     is_st(b, cand, ISEC_T, rq_ld(b, rq, RQ_TMIN));
                     nir_store_var(b, break_flag, nir_imm_true(b), 1);
                  }
                  nir_pop_if(b, nullptr);
               }
               nir_pop_if(b, nullptr);
            }
            nir_push_else(b, nullptr);
            {
               nir_push_if(b, no_skip_tri);
               {
                  nir_def *t0 = nir_channel(b, res, 0);
                  nir_def *t1 = nir_channel(b, res, 4);
                  nir_def *tri0_first = nir_flt(b, t0, t1);
                  nir_def *sec_iter = rq_ld(b, rq, RQ_TRAV_SECOND_ITER);
                  nir_def *sec_t = nir_bcsel(b, tri0_first, t1, t0);
                  nir_def *revisit = nir_iand(b, nir_inot(b, sec_iter),
                                              nir_flt(b, sec_t, is_ld(b, closest, ISEC_T)));
                  rq_st(b, rq, RQ_TRAV_SECOND_ITER, revisit);

                  if (info.use_bvh_stack_rtn) {
                     nir_def *c[8];
                     for (unsigned i = 0; i < 6u; ++i) c[i] = nir_channel(b, res, i);
                     c[6] = nir_imm_int(b, kGfx12BvhStackSkip0To7);
                     c[7] = nir_bcsel(b, revisit, node, nir_imm_int(b, kGfx12BvhStackSkip0To7));
                     nir_store_var(b, intrin_res, nir_vec(b, c, 8), 0xFF);
                  } else {
                     rq_st(b, rq, RQ_TRAV_CUR_NODE,
                           nir_bcsel(b, revisit, node, nir_imm_int(b, kGfx12BvhInvalidNode)));
                  }

                  nir_def *use0 = nir_ixor(b, tri0_first, sec_iter);
                  nir_def *hit_t = nir_bcsel(b, use0, t0, t1);
                  nir_push_if(b, nir_iand(b, nir_flt(b, hit_t, is_ld(b, closest, ISEC_T)),
                                          nir_flt(b, rq_ld(b, rq, RQ_TMIN), hit_t)));
                  {
                     nir_def *dw1 = nir_bcsel(b, use0, nir_channel(b, res, 1), nir_channel(b, res, 5));
                     nir_def *dw2 = nir_bcsel(b, use0, nir_channel(b, res, 2), nir_channel(b, res, 6));
                     nir_def *dw3 = nir_bcsel(b, use0, nir_channel(b, res, 3), nir_channel(b, res, 7));
                     nir_def *ff = nir_inot(b, nir_test_mask(b, dw3, 1));
                     /* GFX12 image_bvh8_intersect_ray encodes non-opaque in bit 31 of dword2 (bary v),
                      * and per-triangle geometry_id in result[8] (tri 0) / result[9] (tri 1). */
                     nir_def *op = nir_inot(b, nir_test_mask(b, dw2, 1u << 31));
                     op = nir_bcsel(b, force_opaque, nir_imm_true(b),
                                    nir_bcsel(b, force_not_opaque, nir_imm_false(b), op));
                     nir_def *face_ok = nir_bcsel(b, ff, no_cull_front, no_cull_back);
                     nir_def *op_ok = nir_bcsel(b, op, no_cull_op, no_cull_noop);
                     nir_push_if(b, nir_iand(b, face_ok, op_ok));
                     {
                        nir_def *bary = nir_vec2(b, nir_fabs(b, dw1), nir_fabs(b, dw2));
                        nir_def *geom_raw = nir_bcsel(b, use0, nir_channel(b, res, 8),
                                                      nir_channel(b, res, 9));
                        is_st(b, cand, ISEC_T, hit_t);
                        is_st(b, cand, ISEC_BARY, bary);
                        is_st(b, cand, ISEC_FRONTFACE, ff);
                        is_st(b, cand, ISEC_OPAQUE, op);
                        is_st(b, cand, ISEC_PRIM_ID, nir_ishr_imm(b, dw3, 1));
                        is_st(b, cand, ISEC_GEOM_ID_FLAGS, nir_ishr_imm(b, geom_raw, 2));
                        is_st(b, cand, ISEC_TYPE, nir_imm_int(b, kIsecTypeTriangle));
                        is_st(b, cand, ISEC_PRIM_ADDR, build_node_to_addr_gfx12(b, global_node, false));
                        nir_push_if(b, op);
                        {
                           copy_candidate_to_closest(b, rq, info.allow_mlas);
                           nir_push_if(b, term_first);
                           {
                              rq_st(b, rq, RQ_INCOMPLETE, nir_imm_false(b));
                              nir_store_var(b, break_flag, nir_imm_true(b), 1);
                           }
                           nir_pop_if(b, nullptr);
                        }
                        nir_push_else(b, nullptr);
                        {
                           nir_store_var(b, break_flag, nir_imm_true(b), 1);
                        }
                        nir_pop_if(b, nullptr);
                     }
                     nir_pop_if(b, nullptr);
                  }
                  nir_pop_if(b, nullptr);
               }
               nir_pop_if(b, nullptr);
            }
            nir_pop_if(b, nullptr);
         }
         nir_pop_if(b, nullptr);

         if (info.use_bvh_stack_rtn) {
            nir_def *sr = nir_bvh_stack_rtn_amd(
                b, 32, rq_ld(b, rq, RQ_TRAV_STACK), nir_load_var(b, last_node),
                nir_load_var(b, intrin_res), .stack_size = info.stack_entries);
            rq_st(b, rq, RQ_TRAV_STACK, nir_channel(b, sr, 0));
            rq_st(b, rq, RQ_TRAV_CUR_NODE, nir_channel(b, sr, 1));
         }

         nir_push_if(b, nir_load_var(b, break_flag));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, nullptr);
      }
      nir_pop_loop(b, nullptr);
   }
   nir_pop_if(b, nullptr);
   return rq_ld(b, rq, RQ_INCOMPLETE);
}

nir_def *emit_lower_rq_load(nir_builder *b, nir_intrinsic_instr *intr,
                            const LoweredRqInfo &info, nir_deref_instr *rq) {
   const bool committed = nir_intrinsic_committed(intr);
   nir_deref_instr *isec = rq_fld(b, rq, committed ? RQ_CLOSEST : RQ_CANDIDATE);
   nir_def *inst_addr = is_ld(b, isec, ISEC_INST_ADDR);
   if (intr->intrinsic == nir_intrinsic_rq_load_at_level_amdx && info.allow_mlas) {
      inst_addr = select_mlas_inst_addr(b, isec, intr->src[1].ssa);
   }
   const uint32_t col = nir_intrinsic_column(intr);
   switch (nir_intrinsic_ray_query_value(intr)) {
   case nir_ray_query_value_flags:
      return rq_ld(b, rq, RQ_FLAGS);
   case nir_ray_query_value_tmin:
      return rq_ld(b, rq, RQ_TMIN);
   case nir_ray_query_value_world_ray_origin:
      return rq_ld(b, rq, RQ_ORIGIN);
   case nir_ray_query_value_world_ray_direction:
      return rq_ld(b, rq, RQ_DIR);
   case nir_ray_query_value_intersection_type:
      return is_ld(b, isec, ISEC_TYPE);
   case nir_ray_query_value_intersection_t:
      return is_ld(b, isec, ISEC_T);
   case nir_ray_query_value_intersection_barycentrics:
      return is_ld(b, isec, ISEC_BARY);
   case nir_ray_query_value_intersection_front_face:
      return is_ld(b, isec, ISEC_FRONTFACE);
   case nir_ray_query_value_intersection_primitive_index:
      return is_ld(b, isec, ISEC_PRIM_ID);
   case nir_ray_query_value_intersection_geometry_index:
      return nir_iand_imm(b, is_ld(b, isec, ISEC_GEOM_ID_FLAGS), 0xFFFFFFu);
   case nir_ray_query_value_intersection_instance_sbt_index:
      return nir_iand_imm(b, is_ld(b, isec, ISEC_SBT_FLAGS), 0xFFFFFFu);
   case nir_ray_query_value_intersection_instance_level:
      return info.allow_mlas ? is_ld(b, isec, ISEC_INST_LEVEL) : nir_imm_int(b, 1);
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
      return nir_iand(b, is_ld(b, rq_fld(b, rq, RQ_CANDIDATE), ISEC_OPAQUE),
                      nir_ieq_imm(b, is_ld(b, rq_fld(b, rq, RQ_CANDIDATE), ISEC_TYPE),
                                  kIsecTypeAabb));
   case nir_ray_query_value_intersection_instance_custom_index: {
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *non_null = nir_ine_imm(b, inst_addr, 0);
      nir_push_if(b, non_null);
      nir_def *ld = nir_iand_imm(
          b, nir_load_global(b, 1, 32, nir_iadd_imm(b, inst_addr, kGfx12InstCustomIdOffset),
                             .access = ACCESS_NON_WRITEABLE, .align_mul = 4u),
          0xFFFFFFu);
      nir_pop_if(b, nullptr);
      return nir_if_phi(b, ld, zero);
   }
   case nir_ray_query_value_intersection_instance_id: {
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *non_null = nir_ine_imm(b, inst_addr, 0);
      nir_push_if(b, non_null);
      nir_def *ld = nir_load_global(b, 1, 32, nir_iadd_imm(b, inst_addr, kGfx12InstIndexOffset),
                                    .access = ACCESS_NON_WRITEABLE, .align_mul = 4u);
      nir_pop_if(b, nullptr);
      return nir_if_phi(b, ld, zero);
   }
   case nir_ray_query_value_intersection_object_ray_origin: {
      nir_def *world_o = rq_ld(b, rq, RQ_ORIGIN);
      nir_def *non_null = nir_ine_imm(b, inst_addr, 0);
      nir_push_if(b, non_null);
      nir_def *wto[3];
      load_matrix_3x4(b, inst_addr, kGfx12InstWtoOffset, wto);
      nir_def *obj_o = vec3_mul_mat3x4(b, world_o, wto, true);
      nir_pop_if(b, nullptr);
      return nir_if_phi(b, obj_o, world_o);
   }
   case nir_ray_query_value_intersection_object_ray_direction: {
      nir_def *world_d = rq_ld(b, rq, RQ_DIR);
      nir_def *non_null = nir_ine_imm(b, inst_addr, 0);
      nir_push_if(b, non_null);
      nir_def *wto[3];
      load_matrix_3x4(b, inst_addr, kGfx12InstWtoOffset, wto);
      nir_def *obj_d = vec3_mul_mat3x4(b, world_d, wto, false);
      nir_pop_if(b, nullptr);
      return nir_if_phi(b, obj_d, world_d);
   }
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object: {
      const uint32_t moff = (nir_intrinsic_ray_query_value(intr) ==
                             nir_ray_query_value_intersection_object_to_world)
                                ? kGfx12InstOtwOffset
                                : kGfx12InstWtoOffset;
      const unsigned c = std::min(col, 3u);
      nir_def *id_col = nir_imm_vec3(b, c == 0u ? 1.0f : 0.0f,
                                     c == 1u ? 1.0f : 0.0f,
                                     c == 2u ? 1.0f : 0.0f);
      nir_def *non_null = nir_ine_imm(b, inst_addr, 0);
      nir_push_if(b, non_null);
      nir_def *mat[3];
      load_matrix_3x4(b, inst_addr, moff, mat);
      nir_def *ld_col = nir_vec3(b, nir_channel(b, mat[0], c), nir_channel(b, mat[1], c),
                                 nir_channel(b, mat[2], c));
      nir_pop_if(b, nullptr);
      return nir_if_phi(b, ld_col, id_col);
   }
   default:
      return nir_imm_zero(b, intr->def.num_components, intr->def.bit_size);
   }
}

} // namespace

bool
gm_mesa_lower_ray_queries_gfx12(nir_shader *nir,
                                const struct radeon_info *rad_info,
                                const gm_gfx12_rt_lower_options &opts,
                                gm_gfx12_rt_lower_result *out_result)
{
   gm_gfx12_rt_lower_result res;
   auto fail = [&](const std::string &msg) -> bool {
      res.ok = false;
      res.error = msg;
      if (out_result) *out_result = std::move(res);
      return false;
   };

   if (!nir || !rad_info)
      return fail("null nir or radeon_info");
   if (rad_info->gfx_level < GFX12)
      return fail("GFX12 BVH8 RT lowering requires GFX12+ target");
   if (opts.max_mlas_levels == 0u || opts.max_mlas_levels > kGfx12MaxMlasLevels)
      return fail("invalid max_mlas_levels (must be in [1, 4])");
   if (opts.ift_inline_max == 0u || opts.ift_inline_max > 8u)
      return fail("invalid ift_inline_max (must be in [1, 8])");
   if (opts.stack_mode == GM_GFX12_RT_STACK_HW_LDS &&
       (opts.allow_multi_level || opts.max_mlas_levels > 1u)) {
      return fail("cannot mix GFX12 HW LDS stack (bvh_stack_rtn_amd) with multi-level MLAS");
   }

   /* Scan for rq_* intrinsics and any MLAS at-level queries. */
   bool has_rq = false;
   bool uses_mlas_intr = false;
   std::vector<nir_variable *> rq_vars;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic) continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_rq_load_at_level_amdx:
               uses_mlas_intr = true;
               [[fallthrough]];
            case nir_intrinsic_rq_initialize:
            case nir_intrinsic_rq_proceed:
            case nir_intrinsic_rq_terminate:
            case nir_intrinsic_rq_confirm_intersection:
            case nir_intrinsic_rq_generate_intersection:
            case nir_intrinsic_rq_load: {
               has_rq = true;
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (!d) return fail("rq_* intrinsic source 0 must be a valid deref");
               nir_variable *v = nir_deref_instr_get_variable(d);
               if (!v) return fail("rq_* deref has no backing variable");
               if (std::find(rq_vars.begin(), rq_vars.end(), v) == rq_vars.end())
                  rq_vars.push_back(v);
               break;
            }
            default:
               break;
            }
         }
      }
   }

   if (!has_rq) {
      res.ok = true;
      if (out_result) *out_result = std::move(res);
      return true;
   }

   if (uses_mlas_intr && opts.stack_mode == GM_GFX12_RT_STACK_HW_LDS) {
      return fail("shader uses MLAS rq_load_at_level_amdx; HW LDS stack is forbidden");
   }

   const bool allow_mlas =
       opts.allow_multi_level || opts.max_mlas_levels > 1u || uses_mlas_intr ||
       opts.stack_mode == GM_GFX12_RT_STACK_SW_MLAS;
   const uint32_t mlas_levels = allow_mlas ? std::max(2u, opts.max_mlas_levels) : 1u;

   const bool known_wg =
       !nir->info.workgroup_size_variable && nir->info.workgroup_size[0] > 0u &&
       nir->info.workgroup_size[1] > 0u && nir->info.workgroup_size[2] > 0u;
   const uint32_t raw_wg =
       known_wg ? (static_cast<uint32_t>(nir->info.workgroup_size[0]) *
                   static_cast<uint32_t>(nir->info.workgroup_size[1]) *
                   static_cast<uint32_t>(nir->info.workgroup_size[2]))
                : 1u;
   const uint32_t rq_count = static_cast<uint32_t>(rq_vars.size());

   if (opts.stack_mode == GM_GFX12_RT_STACK_HW_LDS && !known_wg) {
      return fail("explicit HW LDS stack requires known compile-time workgroup_size");
   }

   std::unordered_map<nir_variable *, LoweredRqInfo> rq_map;
   for (nir_variable *ov : rq_vars) {
      LoweredRqInfo li;
      li.allow_mlas = allow_mlas;
      li.wg_size = raw_wg;

      const bool want_hw_stack =
          known_wg && !allow_mlas && (opts.stack_mode != GM_GFX12_RT_STACK_SW_MLAS) &&
          !opts.force_scratch_stack;
      const uint32_t hw_entries = opts.hw_stack_entries
                                      ? std::min(opts.hw_stack_entries, kGfx12HwStackEntriesSingle)
                                      : (rq_count == 1u ? kGfx12HwStackEntriesSingle
                                                        : kGfx12HwStackEntriesMulti);
      const uint32_t aligned_wg = want_hw_stack ? align_up_u32(raw_wg, kGfx12HwStackStrideThreads)
                                                : raw_wg;
      const uint32_t lds_offset = align_up_u32(nir->info.shared_size, 4u);
      const uint32_t lds_bytes = aligned_wg * hw_entries * 4u;

      bool hw_fits = false;
      if (want_hw_stack && nir->info.stage == MESA_SHADER_COMPUTE &&
          lds_offset + lds_bytes <= kGfx12MaxLdsBytes) {
         const uint32_t num_w32 = aligned_wg / kGfx12HwStackStrideThreads;
         const uint32_t max_grp_base = (num_w32 - 1u) * kGfx12HwStackStrideThreads * hw_entries;
         const uint32_t max_stack_base = (lds_offset / 4u) + max_grp_base;
         hw_fits = (max_stack_base < kGfx12HwStackMaxBaseDwords);
      }

      if (opts.stack_mode == GM_GFX12_RT_STACK_HW_LDS && !hw_fits) {
         return fail("explicit HW LDS stack requested but LDS size or 16384-dword GFX12 base exceeded");
      }

      if (hw_fits) {
         li.use_bvh_stack_rtn = true;
         li.shared_stack = true;
         li.shared_base = lds_offset;
         li.stack_entries = hw_entries;
         li.wg_size = aligned_wg;
         nir->info.shared_size = lds_offset + lds_bytes;
         res.used_hw_lds_stack = true;
         res.stack_lds_bytes += lds_bytes;
      } else {
         li.use_bvh_stack_rtn = false;
         res.used_sw_mlas_stack = true;
         const bool try_sw_lds =
             known_wg && opts.use_sw_lds_stack_when_fitting && !opts.force_scratch_stack &&
             nir->info.stage == MESA_SHADER_COMPUTE && (lds_offset + lds_bytes <= kGfx12MaxLdsBytes);
         if (try_sw_lds) {
            li.shared_stack = true;
            li.shared_base = lds_offset;
            li.stack_entries = hw_entries;
            nir->info.shared_size = lds_offset + lds_bytes;
            res.stack_lds_bytes += lds_bytes;
         } else {
            li.shared_stack = false;
            li.stack_entries = std::max(8u, opts.sw_scratch_stack_entries);
            res.used_scratch_stack = true;
            const uint32_t per_lane =
                li.stack_entries * 4u + (allow_mlas ? mlas_levels * kGfx12MlasLevelStateBytes : 0u);
            res.scratch_stack_bytes_per_lane += per_lane;
         }
      }

      const uint32_t arr_entries = li.shared_stack ? 1u : li.stack_entries;
      li.var = nir_variable_create(nir, nir_var_shader_temp,
                                   make_rq_struct_type(allow_mlas, arr_entries),
                                   ov->name ? ov->name : "gm_rq");
      res.stack_entries = li.stack_entries;
      rq_map[ov] = li;
   }

   /* Replace all nir_intrinsic_rq_* with lowered GFX12 BVH8 NIR. */
   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic) continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            auto get_info = [&]() -> LoweredRqInfo * {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               nir_variable *v = d ? nir_deref_instr_get_variable(d) : nullptr;
               auto it = rq_map.find(v);
               return (it != rq_map.end()) ? &it->second : nullptr;
            };
            b.cursor = nir_before_instr(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_rq_initialize: {
               auto *li = get_info();
               emit_lower_rq_init(&b, intr, *li, nir_build_deref_var(&b, li->var));
               nir_instr_remove(instr);
               break;
            }
            case nir_intrinsic_rq_proceed: {
               auto *li = get_info();
               nir_def *cont = emit_lower_rq_proceed_gfx12(&b, *li, nir_build_deref_var(&b, li->var));
               nir_def_rewrite_uses(&intr->def, cont);
               nir_instr_remove(instr);
               break;
            }
            case nir_intrinsic_rq_terminate: {
               auto *li = get_info();
               rq_st(&b, nir_build_deref_var(&b, li->var), RQ_INCOMPLETE, nir_imm_false(&b));
               nir_instr_remove(instr);
               break;
            }
            case nir_intrinsic_rq_confirm_intersection: {
               auto *li = get_info();
               nir_deref_instr *rq = nir_build_deref_var(&b, li->var);
               copy_candidate_to_closest(&b, rq, li->allow_mlas);
               nir_push_if(&b, nir_test_mask(&b, rq_ld(&b, rq, RQ_FLAGS), kRayFlagTerminateOnFirstHit));
               rq_st(&b, rq, RQ_INCOMPLETE, nir_imm_false(&b));
               nir_pop_if(&b, nullptr);
               nir_instr_remove(instr);
               break;
            }
            case nir_intrinsic_rq_generate_intersection: {
               auto *li = get_info();
               nir_deref_instr *rq = nir_build_deref_var(&b, li->var);
               nir_deref_instr *cl = rq_fld(&b, rq, RQ_CLOSEST);
               nir_def *hit_t = intr->src[1].ssa;
               nir_push_if(&b, nir_iand(&b, nir_fge(&b, is_ld(&b, cl, ISEC_T), hit_t),
                                        nir_fge(&b, hit_t, rq_ld(&b, rq, RQ_TMIN))));
               {
                  copy_candidate_to_closest(&b, rq, li->allow_mlas);
                  is_st(&b, cl, ISEC_T, hit_t);
                  nir_push_if(&b, nir_test_mask(&b, rq_ld(&b, rq, RQ_FLAGS), kRayFlagTerminateOnFirstHit));
                  rq_st(&b, rq, RQ_INCOMPLETE, nir_imm_false(&b));
                  nir_pop_if(&b, nullptr);
               }
               nir_pop_if(&b, nullptr);
               nir_instr_remove(instr);
               break;
            }
            case nir_intrinsic_rq_load:
            case nir_intrinsic_rq_load_at_level_amdx: {
               auto *li = get_info();
               nir_def *val = emit_lower_rq_load(&b, intr, *li, nir_build_deref_var(&b, li->var));
               nir_def_rewrite_uses(&intr->def, val);
               nir_instr_remove(instr);
               break;
            }
            default:
               break;
            }
         }
      }
      nir_progress(true, impl, nir_metadata_none);
   }

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            static_cast<nir_variable_mode>(nir_var_shader_temp | nir_var_function_temp), nullptr);

   res.ok = true;
   res.lowered_ray_queries = true;
   res.ray_query_count = rq_count;
   res.mlas_levels = mlas_levels;
   res.scratch_odd_stride_bytes =
       compute_gfx12_odd_scratch_stride(res.scratch_stack_bytes_per_lane);
   if (out_result) *out_result = std::move(res);
   return true;
}

bool
gm_mesa_validate_rt_indirect_calls_gfx12(nir_shader *nir,
                                         uint32_t *out_call_count,
                                         std::string *out_error)
{
   if (out_call_count) *out_call_count = 0u;
   if (!nir) {
      if (out_error) *out_error = "null nir_shader";
      return false;
   }
   uint32_t total_calls = 0u;
   nir_foreach_function_impl (impl, nir) {
      uint32_t fn_call_idx = 0u;
      bool have_call = false;
      uint32_t last_call_idx = 0u;
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_call) {
               nir_call_instr *call = nir_instr_as_call(instr);
               if (!call->callee || call->callee->impl != nullptr || !call->callee->is_exported) {
                  if (out_error) *out_error = "indirect call callee must be an exported external declaration";
                  return false;
               }
               if (!call->indirect_callee.ssa) {
                  if (out_error) *out_error = "RT indirect call missing indirect_callee PC SSA";
                  return false;
               }
               const unsigned abi = call->callee->driver_attributes & ACO_NIR_FUNCTION_ATTRIB_ABI_MASK;
               if (abi == ACO_NIR_CALL_ABI_AHIT_ISEC && impl->function->is_entrypoint) {
                  if (out_error) {
                     *out_error = "ACO_NIR_CALL_ABI_AHIT_ISEC requires traversal callee context; "
                                  "use ACO_NIR_CALL_ABI_TRAVERSAL or ACO_NIR_CALL_ABI_RT_RECURSIVE from compute";
                  }
                  return false;
               }
               if (abi != ACO_NIR_CALL_ABI_RT_RECURSIVE && abi != ACO_NIR_CALL_ABI_TRAVERSAL &&
                   abi != ACO_NIR_CALL_ABI_AHIT_ISEC) {
                  if (out_error) *out_error = "invalid ACO indirect call ABI attribute";
                  return false;
               }
               if (call->callee->num_params < ACO_NIR_CALL_SYSTEM_ARG_COUNT ||
                   call->callee->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC].bit_size != 64 ||
                   call->callee->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].bit_size != 64 ||
                   !call->callee->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].is_uniform) {
                  if (out_error) *out_error = "invalid ACO indirect call system PC parameters";
                  return false;
               }
               last_call_idx = fn_call_idx++;
               have_call = true;
               ++total_calls;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_return_param_amd) {
                  if (!have_call) {
                     if (out_error) *out_error = "load_return_param_amd without preceding call";
                     return false;
                  }
                  nir_intrinsic_set_call_idx(intr, last_call_idx);
               }
            }
         }
      }
   }
   if (out_call_count) *out_call_count = total_calls;
   return true;
}

nir_def *
gm_mesa_emit_rt_table_indirect_call(nir_builder *b,
                                    nir_def *table_base_va,
                                    nir_def *slot_index,
                                    uint32_t slot_count,
                                    bool is_ift,
                                    const std::vector<nir_def *> &payload_args,
                                    unsigned ret_components,
                                    unsigned ret_bit_size,
                                    uint32_t call_idx)
{
   if (!b || !table_base_va || !slot_index || slot_count == 0u || slot_count > 65536u)
      return nullptr;

   nir_def *in_bounds = nir_ult_imm(b, slot_index, slot_count);
   nir_def *clamped = nir_umin(b, slot_index, nir_imm_int(b, static_cast<int>(slot_count - 1u)));
   nir_def *entry_va = nir_iadd(b, table_base_va, nir_u2u64(b, nir_imul_imm(b, clamped, 64u)));
   const auto acc = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE);

   nir_def *zero_pair = nir_imm_ivec2(b, 0, 0);
   nir_def *zero64 = nir_imm_int64(b, 0);
   nir_def *zero32 = nir_imm_int(b, 0);
   nir_def *tbl_ok = nir_ine_imm(b, table_base_va, 0);
   nir_push_if(b, tbl_ok);
   nir_def *ld_code_pair = nir_load_global(b, 2, 32, entry_va, .access = acc, .align_mul = 8u);
   nir_def *ld_arg_va = nir_pack_64_2x32(
       b, nir_load_global(b, 2, 32, nir_iadd_imm(b, entry_va, 8u), .access = acc, .align_mul = 8u));
   nir_def *ld_sflags = nir_load_global(b, 1, 32, nir_iadd_imm(b, entry_va, 48u),
                                        .access = acc, .align_mul = 4u);
   nir_pop_if(b, nullptr);
   nir_def *code_pair = nir_if_phi(b, ld_code_pair, zero_pair);
   nir_def *arg_va = nir_if_phi(b, ld_arg_va, zero64);
   nir_def *sflags = nir_if_phi(b, ld_sflags, zero32);
   nir_def *code_va = nir_pack_64_2x32(b, code_pair);

   nir_def *lo = nir_channel(b, code_pair, 0);
   nir_def *hi = nir_channel(b, code_pair, 1);
   nir_def *can_call = nir_iand(
       b, in_bounds,
       nir_iand(b, nir_iand(b, nir_ine_imm(b, nir_ior(b, lo, hi), 0),
                            nir_ieq_imm(b, nir_iand_imm(b, lo, 0xFFu), 0)),
                nir_iand(b, nir_ieq_imm(b, nir_ushr_imm(b, hi, 16), 0),
                         nir_ine_imm(b, nir_iand_imm(b, sflags, 1u), 0))));

   const bool has_ret = (ret_components > 0u);
   std::string cname = std::string(is_ift ? "__gm_rt_ift_call_" : "__gm_rt_vft_call_") +
                       std::to_string(call_idx);
   nir_function *callee = nir_function_create(b->shader, cname.c_str());
   callee->is_exported = true;
   callee->is_entrypoint = false;
   callee->driver_attributes =
       static_cast<uint32_t>(is_ift ? ACO_NIR_CALL_ABI_TRAVERSAL : ACO_NIR_CALL_ABI_RT_RECURSIVE) |
       ACO_NIR_FUNCTION_ATTRIB_DIVERGENT_CALL;

   const unsigned base_args = ACO_NIR_CALL_SYSTEM_ARG_COUNT + 2u;
   const unsigned nparams = base_args + static_cast<unsigned>(payload_args.size()) + (has_ret ? 1u : 0u);
   callee->num_params = nparams;
   callee->params = static_cast<nir_parameter *>(
       rzalloc_array_size(b->shader, nparams, sizeof(nir_parameter)));
   callee->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC].num_components = 1;
   callee->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC].bit_size = 64;
   callee->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC].driver_attributes = ACO_NIR_PARAM_ATTRIB_DISCARDABLE;
   callee->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].num_components = 1;
   callee->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].bit_size = 64;
   callee->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].is_uniform = true;
   callee->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].driver_attributes = ACO_NIR_PARAM_ATTRIB_DISCARDABLE;
   callee->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + 0u].num_components = 1;
   callee->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + 0u].bit_size = 64;
   callee->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + 1u].num_components = 1;
   callee->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + 1u].bit_size = 32;
   for (size_t i = 0; i < payload_args.size(); ++i) {
      callee->params[base_args + i].num_components = payload_args[i]->num_components;
      callee->params[base_args + i].bit_size = payload_args[i]->bit_size;
   }
   const unsigned ret_idx = base_args + static_cast<unsigned>(payload_args.size());
   if (has_ret) {
      callee->params[ret_idx].num_components = static_cast<uint8_t>(ret_components);
      callee->params[ret_idx].bit_size = static_cast<uint8_t>(ret_bit_size);
      callee->params[ret_idx].is_return = true;
   }

   nir_def *zero = has_ret ? nir_imm_zero(b, ret_components, ret_bit_size) : nullptr;
   nir_def *got = zero;
   nir_def *masked_pc = nir_bcsel(b, can_call, code_va, nir_imm_int64(b, 0));
   nir_def *any_valid = nir_vote_any(b, 1, can_call);
   nir_push_if(b, any_valid);
   {
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *cand_lane = nir_bcsel(b, can_call, lane, nir_imm_int(b, 0x7FFFFFFF));
      nir_def *first_valid = nir_reduce(b, cand_lane, .reduction_op = nir_op_umin);
      nir_call_instr *call = nir_call_instr_create(b->shader, callee);
      call->indirect_callee = nir_src_for_ssa(masked_pc);
      call->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC] = nir_src_for_ssa(masked_pc);
      call->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC] =
          nir_src_for_ssa(nir_read_invocation(b, masked_pc, first_valid));
      call->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + 0u] = nir_src_for_ssa(arg_va);
      call->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + 1u] = nir_src_for_ssa(clamped);
      for (size_t i = 0; i < payload_args.size(); ++i)
         call->params[base_args + i] = nir_src_for_ssa(payload_args[i]);
      if (has_ret) call->params[ret_idx] = nir_src_for_ssa(zero);
      nir_builder_instr_insert(b, &call->instr);
      if (has_ret) {
         got = nir_load_return_param_amd(b, ret_components, ret_bit_size,
                                         .call_idx = call_idx, .param_idx = ret_idx);
      }
   }
   nir_pop_if(b, nullptr);
   return has_ret ? nir_bcsel(b, can_call, nir_if_phi(b, got, zero), zero) : nullptr;
}

namespace {

uint32_t rt_callee_abi_to_nir(gm_gfx12_rt_callee_abi abi) {
   switch (abi) {
   case GM_GFX12_RT_CALLEE_ABI_RT_RECURSIVE:
      return static_cast<uint32_t>(ACO_NIR_CALL_ABI_RT_RECURSIVE);
   case GM_GFX12_RT_CALLEE_ABI_TRAVERSAL:
      return static_cast<uint32_t>(ACO_NIR_CALL_ABI_TRAVERSAL);
   case GM_GFX12_RT_CALLEE_ABI_AHIT_ISEC:
      return static_cast<uint32_t>(ACO_NIR_CALL_ABI_AHIT_ISEC);
   }
   return 0xFFu;
}

bool is_mesa_rt_stage(mesa_shader_stage stage) {
   return stage == MESA_SHADER_RAYGEN || stage == MESA_SHADER_ANY_HIT ||
          stage == MESA_SHADER_CLOSEST_HIT || stage == MESA_SHADER_MISS ||
          stage == MESA_SHADER_INTERSECTION || stage == MESA_SHADER_CALLABLE;
}

nir_function_impl *find_rt_callee_impl(nir_shader *nir) {
   if (!nir)
      return nullptr;
   nir_foreach_function_impl (impl, nir) {
      return impl;
   }
   return nullptr;
}

void clone_traversal_decl_into(nir_shader *dst, const nir_function *src_decl) {
   if (!dst || !src_decl)
      return;
   nir_function *decl = nir_function_create(dst, src_decl->name ? src_decl->name : "__gm_rt_traversal_decl");
   decl->is_exported = true;
   decl->is_entrypoint = false;
   decl->driver_attributes = src_decl->driver_attributes;
   decl->num_params = src_decl->num_params;
   if (src_decl->num_params > 0 && src_decl->params) {
      decl->params = static_cast<nir_parameter *>(
          rzalloc_array_size(dst, src_decl->num_params, sizeof(nir_parameter)));
      std::memcpy(decl->params, src_decl->params, src_decl->num_params * sizeof(nir_parameter));
   }
}

void init_rt_table_params(nir_shader *mem_ctx,
                          nir_function *fn,
                          const std::vector<gm_rt_param_spec> &payload_specs,
                          unsigned ret_components,
                          unsigned ret_bit_size) {
   const bool has_ret = (ret_components > 0u);
   const unsigned base_args = ACO_NIR_CALL_SYSTEM_ARG_COUNT + 2u;
   const unsigned nparams = base_args + static_cast<unsigned>(payload_specs.size()) + (has_ret ? 1u : 0u);
   fn->num_params = nparams;
   fn->params = static_cast<nir_parameter *>(
       rzalloc_array_size(mem_ctx, nparams, sizeof(nir_parameter)));
   fn->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC].num_components = 1;
   fn->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC].bit_size = 64;
   fn->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC].driver_attributes = ACO_NIR_PARAM_ATTRIB_DISCARDABLE;
   fn->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].num_components = 1;
   fn->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].bit_size = 64;
   fn->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].is_uniform = true;
   fn->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].driver_attributes = ACO_NIR_PARAM_ATTRIB_DISCARDABLE;
   fn->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + 0u].num_components = 1;
   fn->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + 0u].bit_size = 64;
   fn->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + 1u].num_components = 1;
   fn->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + 1u].bit_size = 32;
   for (size_t i = 0; i < payload_specs.size(); ++i) {
      fn->params[base_args + i].num_components = payload_specs[i].num_components;
      fn->params[base_args + i].bit_size = payload_specs[i].bit_size;
      fn->params[base_args + i].is_uniform = payload_specs[i].is_uniform;
   }
   if (has_ret) {
      const unsigned ret_idx = base_args + static_cast<unsigned>(payload_specs.size());
      fn->params[ret_idx].num_components = static_cast<uint8_t>(ret_components);
      fn->params[ret_idx].bit_size = static_cast<uint8_t>(ret_bit_size);
      fn->params[ret_idx].is_return = true;
      fn->params[ret_idx].is_uniform = false;
   }
}

void init_rt_ahit_isec_traversal_decl_params(nir_shader *mem_ctx, nir_function *fn) {
   /* Minimum canonical Mesa 27 ACO traversal ABI required by get_ahit_isec_param_hints(). */
   const unsigned nparams =
       static_cast<unsigned>(ACO_NIR_CALL_SYSTEM_ARG_COUNT) +
       static_cast<unsigned>(TRAVERSAL_ARG_PAYLOAD_BASE);
   fn->num_params = nparams;
   fn->params = static_cast<nir_parameter *>(
       rzalloc_array_size(mem_ctx, nparams, sizeof(nir_parameter)));
   auto set = [&](unsigned idx, uint8_t comps, uint8_t bits, bool unif, uint32_t attr = 0u) {
      fn->params[idx].num_components = comps;
      fn->params[idx].bit_size = bits;
      fn->params[idx].is_uniform = unif;
      fn->params[idx].driver_attributes = attr;
   };
   set(ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC, 1, 64, false, ACO_NIR_PARAM_ATTRIB_DISCARDABLE);
   set(ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC, 1, 64, true, ACO_NIR_PARAM_ATTRIB_DISCARDABLE);
   const unsigned b = ACO_NIR_CALL_SYSTEM_ARG_COUNT;
   set(b + RT_ARG_LAUNCH_ID, 3, 32, false);
   set(b + RT_ARG_LAUNCH_SIZE, 3, 32, true);
   set(b + RT_ARG_DESCRIPTORS, 1, 32, true);
   set(b + RT_ARG_DYNAMIC_DESCRIPTORS, 1, 32, true);
   set(b + RT_ARG_PUSH_CONSTANTS, 1, 64, true);
   set(b + RT_ARG_SBT_DESCRIPTORS, 1, 64, true);
   set(b + RT_ARG_IS_COMPUTE_QUEUE, 1, 32, true);
   set(b + TRAVERSAL_ARG_TRAVERSAL_ADDR, 1, 64, true);
   set(b + TRAVERSAL_ARG_SHADER_RECORD_PTR, 1, 64, false);
   set(b + TRAVERSAL_ARG_ACCEL_STRUCT, 1, 64, false);
   set(b + TRAVERSAL_ARG_CULL_MASK_AND_FLAGS, 1, 32, false);
   set(b + TRAVERSAL_ARG_SBT_OFFSET, 1, 32, false);
   set(b + TRAVERSAL_ARG_SBT_STRIDE, 1, 32, false);
   set(b + TRAVERSAL_ARG_MISS_INDEX, 1, 32, false);
   set(b + TRAVERSAL_ARG_RAY_ORIGIN, 3, 32, false);
   set(b + TRAVERSAL_ARG_RAY_TMIN, 1, 32, false);
   set(b + TRAVERSAL_ARG_RAY_DIRECTION, 3, 32, false);
   set(b + TRAVERSAL_ARG_RAY_TMAX, 1, 32, false);
   set(b + TRAVERSAL_ARG_PRIMITIVE_ADDR, 1, 64, false);
   set(b + TRAVERSAL_ARG_PRIMITIVE_ID, 1, 32, false);
   set(b + TRAVERSAL_ARG_INSTANCE_ADDR, 1, 64, false);
   set(b + TRAVERSAL_ARG_GEOMETRY_ID_AND_FLAGS, 1, 32, false);
   set(b + TRAVERSAL_ARG_HIT_KIND, 1, 32, false);
}

void init_rt_ahit_isec_entry_params(nir_shader *mem_ctx,
                                    nir_function *fn,
                                    const std::vector<gm_rt_param_spec> &payload_specs,
                                    unsigned ret_components,
                                    unsigned ret_bit_size) {
   /* Canonical Mesa 27 ACO ahit/isec ABI matching get_ahit_isec_param_hints() slot-for-slot. */
   const bool has_ret = (ret_components > 0u);
   const unsigned base =
       static_cast<unsigned>(ACO_NIR_CALL_SYSTEM_ARG_COUNT) +
       static_cast<unsigned>(AHIT_ISEC_ARG_HIT_ATTRIB_PAYLOAD_BASE);
   const unsigned nparams = base + static_cast<unsigned>(payload_specs.size()) + (has_ret ? 1u : 0u);
   fn->num_params = nparams;
   fn->params = static_cast<nir_parameter *>(
       rzalloc_array_size(mem_ctx, nparams, sizeof(nir_parameter)));
   auto set = [&](unsigned idx, uint8_t comps, uint8_t bits, bool unif, uint32_t attr = 0u) {
      fn->params[idx].num_components = comps;
      fn->params[idx].bit_size = bits;
      fn->params[idx].is_uniform = unif;
      fn->params[idx].driver_attributes = attr;
   };
   set(ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC, 1, 64, false, ACO_NIR_PARAM_ATTRIB_DISCARDABLE);
   set(ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC, 1, 64, true, ACO_NIR_PARAM_ATTRIB_DISCARDABLE);
   const unsigned b = ACO_NIR_CALL_SYSTEM_ARG_COUNT;
   set(b + RT_ARG_LAUNCH_ID, 3, 32, false);
   set(b + RT_ARG_LAUNCH_SIZE, 3, 32, true);
   set(b + RT_ARG_DESCRIPTORS, 1, 32, true);
   set(b + RT_ARG_DYNAMIC_DESCRIPTORS, 1, 32, true);
   set(b + RT_ARG_PUSH_CONSTANTS, 1, 64, true);
   set(b + RT_ARG_SBT_DESCRIPTORS, 1, 64, true);
   set(b + RT_ARG_IS_COMPUTE_QUEUE, 1, 32, true);
   set(b + AHIT_ISEC_ARG_SHADER_RECORD_PTR, 1, 64, false);
   set(b + AHIT_ISEC_ARG_CULL_MASK_AND_FLAGS, 1, 32, false);
   set(b + AHIT_ISEC_ARG_SBT_INDEX, 1, 32, false);
   set(b + AHIT_ISEC_ARG_RAY_ORIGIN, 3, 32, false);
   set(b + AHIT_ISEC_ARG_RAY_TMIN, 1, 32, false);
   set(b + AHIT_ISEC_ARG_RAY_DIRECTION, 3, 32, false);
   set(b + AHIT_ISEC_ARG_CANDIDATE_RAY_TMAX, 1, 32, false);
   set(b + AHIT_ISEC_ARG_PRIMITIVE_ADDR, 1, 64, false);
   set(b + AHIT_ISEC_ARG_PRIMITIVE_ID, 1, 32, false);
   set(b + AHIT_ISEC_ARG_INSTANCE_ADDR, 1, 64, false);
   set(b + AHIT_ISEC_ARG_GEOMETRY_ID_AND_FLAGS, 1, 32, false);
   set(b + AHIT_ISEC_ARG_OPAQUE, 1, 1, false);
   set(b + AHIT_ISEC_ARG_HIT_KIND, 1, 32, false);
   set(b + AHIT_ISEC_ARG_ACCEPT, 1, 1, false);
   set(b + AHIT_ISEC_ARG_TERMINATE, 1, 1, false);
   set(b + AHIT_ISEC_ARG_COMMITTED_RAY_TMAX, 1, 32, false);
   for (size_t i = 0; i < payload_specs.size(); ++i) {
      set(base + static_cast<unsigned>(i), payload_specs[i].num_components,
          payload_specs[i].bit_size, payload_specs[i].is_uniform);
   }
   if (has_ret) {
      const unsigned ret_idx = base + static_cast<unsigned>(payload_specs.size());
      set(ret_idx, static_cast<uint8_t>(ret_components), static_cast<uint8_t>(ret_bit_size), false);
      fn->params[ret_idx].is_return = true;
   }
}

} // namespace

nir_shader *
gm_mesa_create_rt_table_callee_nir(const nir_shader_compiler_options *nir_opts,
                                   const char *name,
                                   bool is_ift,
                                   const std::vector<gm_rt_param_spec> &payload_specs,
                                   unsigned ret_components,
                                   unsigned ret_bit_size,
                                   gm_gfx12_rt_callee_abi abi)
{
   if (!nir_opts)
      return nullptr;
   const uint32_t nir_abi = rt_callee_abi_to_nir(abi);
   if (nir_abi == 0xFFu)
      return nullptr;

   mesa_shader_stage stage = MESA_SHADER_CALLABLE;
   if (abi == GM_GFX12_RT_CALLEE_ABI_AHIT_ISEC)
      stage = MESA_SHADER_INTERSECTION;
   else if (abi == GM_GFX12_RT_CALLEE_ABI_TRAVERSAL || is_ift)
      stage = MESA_SHADER_CALLABLE;

   nir_shader *nir = nir_shader_create(nullptr, stage, nir_opts);
   if (!nir)
      return nullptr;
   nir->info.name = ralloc_strdup(nir, name ? name : "gm_rt_callee");
   nir->info.internal = true;

   nir_function *entry = nir_function_create(nir, "main");
   /* Standalone RT callees have parameters (num_params > 0), so they must NOT set
    * is_entrypoint=true (Mesa's nir_shader_get_entrypoint asserts num_params == 0). */
   entry->is_entrypoint = false;
   entry->is_exported = true;
   entry->driver_attributes = nir_abi | ACO_NIR_FUNCTION_ATTRIB_DIVERGENT_CALL;
   if (abi == GM_GFX12_RT_CALLEE_ABI_AHIT_ISEC)
      init_rt_ahit_isec_entry_params(nir, entry, payload_specs, ret_components, ret_bit_size);
   else
      init_rt_table_params(nir, entry, payload_specs, ret_components, ret_bit_size);
   nir_function_impl_create(entry);

   if (abi == GM_GFX12_RT_CALLEE_ABI_AHIT_ISEC) {
      /* ACO select_program_rt asserts a full traversal function declaration exists in the
       * nir_shader so get_ahit_isec_param_hints() matches the traversal caller ABI. */
      nir_function *trav = nir_function_create(nir, "__gm_rt_traversal_decl");
      trav->is_entrypoint = false;
      trav->is_exported = true;
      trav->driver_attributes =
          static_cast<uint32_t>(ACO_NIR_CALL_ABI_TRAVERSAL) | ACO_NIR_FUNCTION_ATTRIB_DIVERGENT_CALL;
      init_rt_ahit_isec_traversal_decl_params(nir, trav);
   }

   return nir;
}

void
gm_mesa_emit_rt_callee_return(nir_builder *b,
                              nir_def *ret_val,
                              unsigned ret_param_idx)
{
   if (!b)
      return;
   if (ret_val)
      nir_store_param_amd(b, ret_val, .param_idx = ret_param_idx);
   nir_def *ret_addr = nir_load_call_return_address_amd(b);
   nir_set_next_call_pc_amd(b, ret_addr, ret_addr);
}

gm_aco_compiled_shader
gm_mesa_compile_rt_callee_nir(nir_shader *nir,
                              const struct radeon_info *rad_info,
                              const gm_aco_rt_callee_compile_options &opts)
{
   gm_aco_compiled_shader result;
   if (!nir || !rad_info) {
      result.error = "gm_mesa_compile_rt_callee_nir: null nir or radeon_info";
      return result;
   }
   if (rad_info->gfx_level < GFX12) {
      result.error = "gm_mesa_compile_rt_callee_nir: requires GFX12+ target";
      return result;
   }
   if (opts.wave_size != 32u && opts.wave_size != 64u) {
      result.error = "gm_mesa_compile_rt_callee_nir: wave_size must be 32 or 64";
      return result;
   }
   if (!is_mesa_rt_stage(nir->info.stage)) {
      result.error = "gm_mesa_compile_rt_callee_nir: nir stage must be a ray tracing stage";
      return result;
   }

   const uint32_t want_abi = rt_callee_abi_to_nir(opts.abi);
   if (want_abi == 0xFFu) {
      result.error = "gm_mesa_compile_rt_callee_nir: invalid callee ABI";
      return result;
   }

   nir_function_impl *entry_impl = find_rt_callee_impl(nir);
   if (!entry_impl || !entry_impl->function) {
      result.error = "gm_mesa_compile_rt_callee_nir: missing entrypoint function_impl";
      return result;
   }
   nir_function *entry_fn = entry_impl->function;
   if (entry_fn->num_params < ACO_NIR_CALL_SYSTEM_ARG_COUNT || !entry_fn->params ||
       entry_fn->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC].bit_size != 64 ||
       entry_fn->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].bit_size != 64 ||
       !entry_fn->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].is_uniform) {
      result.error = "gm_mesa_compile_rt_callee_nir: invalid ACO system PC parameters";
      return result;
   }
   for (unsigned i = 0; i < entry_fn->num_params; ++i) {
      if (entry_fn->params[i].is_return && entry_fn->params[i].is_uniform) {
         result.error = "gm_mesa_compile_rt_callee_nir: return parameters must not be uniform";
         return result;
      }
   }

   /* Reject conflicting pre-set ABI attribute; otherwise keep/apply requested ABI. */
   const uint32_t existing_abi = entry_fn->driver_attributes & ACO_NIR_FUNCTION_ATTRIB_ABI_MASK;
   if (entry_fn->driver_attributes != 0u && existing_abi != want_abi) {
      result.error = "gm_mesa_compile_rt_callee_nir: callee driver_attributes ABI mismatch";
      return result;
   }
   entry_fn->driver_attributes =
       want_abi |
       (opts.divergent_call ? static_cast<uint32_t>(ACO_NIR_FUNCTION_ATTRIB_DIVERGENT_CALL) : 0u) |
       (entry_fn->driver_attributes & static_cast<uint32_t>(ACO_NIR_FUNCTION_ATTRIB_NORETURN));
   const bool is_noreturn = (entry_fn->driver_attributes & ACO_NIR_FUNCTION_ATTRIB_NORETURN) != 0u;

   /* AHIT_ISEC requires a traversal declaration for ACO get_ahit_isec_param_hints(). */
   if (want_abi == ACO_NIR_CALL_ABI_AHIT_ISEC) {
      nir_function *trav_fn = nullptr;
      nir_foreach_function (f, nir) {
         if ((f->driver_attributes & ACO_NIR_FUNCTION_ATTRIB_ABI_MASK) == ACO_NIR_CALL_ABI_TRAVERSAL) {
            trav_fn = f;
            break;
         }
      }
      if (!trav_fn && opts.traversal_decl) {
         clone_traversal_decl_into(nir, opts.traversal_decl);
         nir_foreach_function (f, nir) {
            if ((f->driver_attributes & ACO_NIR_FUNCTION_ATTRIB_ABI_MASK) == ACO_NIR_CALL_ABI_TRAVERSAL) {
               trav_fn = f;
               break;
            }
         }
      }
      const unsigned min_trav_params =
          static_cast<unsigned>(ACO_NIR_CALL_SYSTEM_ARG_COUNT) +
          static_cast<unsigned>(TRAVERSAL_ARG_GEOMETRY_ID_AND_FLAGS) + 1u;
      if (!trav_fn || trav_fn->num_params < min_trav_params) {
         result.error =
             "gm_mesa_compile_rt_callee_nir: ACO_NIR_CALL_ABI_AHIT_ISEC requires a full "
             "traversal declaration (>= " + std::to_string(min_trav_params) + " params)";
         return result;
      }
   }

   nir_validate_shader(nir, "gm_mesa_compile_rt_callee_nir: entry");

   /* Verify the callee explicitly sets a return PC unless NORETURN is declared, so we
    * fail closed instead of emitting s_endpgm and terminating the caller wave. */
   bool has_set_next_pc = false;
   nir_foreach_block (block, entry_impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_set_next_call_pc_amd) {
            has_set_next_pc = true;
            break;
         }
      }
      if (has_set_next_pc)
         break;
   }
   if (!is_noreturn && !has_set_next_pc) {
      result.error =
          "gm_mesa_compile_rt_callee_nir: callee missing set_next_call_pc_amd return epilogue";
      return result;
   }

   gm_gfx12_rt_lower_result rt_res;
   if (opts.enable_rt_lowering) {
      if (!gm_mesa_lower_ray_queries_gfx12(nir, rad_info, opts.rt_opts, &rt_res)) {
         result.error = rt_res.error.empty() ? "gm_mesa_lower_ray_queries_gfx12 failed"
                                             : rt_res.error;
         result.rt = std::move(rt_res);
         return result;
      }
   }

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp | nir_var_shader_temp);
   NIR_PASS(_, nir, nir_lower_continue_constructs);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_vars_to_scratch, 64,
            glsl_get_natural_size_align_bytes, glsl_get_natural_size_align_bytes);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp),
            UINT32_MAX);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp),
            nullptr);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dead_cf);
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_lower_doubles, nullptr, nir->options->lower_doubles_options);
   NIR_PASS(_, nir, nir_normalize_sin_cos);
   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32 | 64, false);
   NIR_PASS(_, nir, nir_lower_pack);

   ac_nir_lower_tex_coords_options tex_coord_opts = {};
   tex_coord_opts.lower_array_layer_round_even = !rad_info->compiler_info.conformant_trunc_coord;
   NIR_PASS(_, nir, ac_nir_lower_tex_coords, &tex_coord_opts);

   ac_nir_lower_image_tex_options img_tex_opts = {};
   img_tex_opts.gfx_level = rad_info->gfx_level;
   NIR_PASS(_, nir, ac_nir_lower_image_tex, &img_tex_opts);
   NIR_PASS(_, nir, ac_nir_lower_resinfo, rad_info->gfx_level);
   gm_mesa_resolve_descriptor_ops(nir);

   nir_lower_subgroups_options subgroup_opts = gm_mesa_default_subgroup_opts(opts.wave_size);
   NIR_PASS(_, nir, nir_lower_subgroups, &subgroup_opts);
   NIR_PASS(_, nir, nir_opt_uniform_subgroup, &subgroup_opts);
   NIR_PASS(_, nir, nir_opt_constant_folding);

   struct ac_shader_args callee_empty_args = {};
   const ac_nir_lower_intrinsics_to_args_options intr_args_opts = {
       .gfx_level = rad_info->gfx_level,
       .hw_stage = AC_HW_COMPUTE_SHADER,
       .wave_size = static_cast<uint8_t>(opts.wave_size),
       .workgroup_size = static_cast<uint16_t>(opts.wave_size),
   };
   NIR_PASS(_, nir, ac_nir_lower_intrinsics_to_args, &callee_empty_args, &intr_args_opts);

   NIR_PASS(_, nir, nir_opt_idiv_const, 8);
   nir_lower_idiv_options idiv_opts = {};
   idiv_opts.allow_fp16 = true;
   NIR_PASS(_, nir, nir_lower_idiv, &idiv_opts);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_lower_phis_to_scalar, ac_nir_lower_phis_to_scalar_cb, nullptr);
   NIR_PASS(_, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
   NIR_PASS(_, nir, nir_opt_shrink_vectors, true);

   NIR_PASS(_, nir, nir_lower_memory_model);
   NIR_PASS(_, nir, ac_nir_flag_smem_for_loads, rad_info->gfx_level, false);
   NIR_PASS(_, nir, ac_nir_lower_mem_access_bit_sizes, rad_info->gfx_level, false);

   struct ac_nir_config ac_cfg = {rad_info->gfx_level, true};
   nir_load_store_vectorize_options vec_opts = {};
   vec_opts.modes = nir_var_mem_global | nir_var_mem_shared;
   vec_opts.callback = ac_nir_mem_vectorize_callback;
   vec_opts.cb_data = &ac_cfg;
   vec_opts.bounds_checked_modes = nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_shared;
   vec_opts.has_shared2_amd = true;
   NIR_PASS(_, nir, nir_opt_load_store_vectorize, &vec_opts);

   NIR_PASS(_, nir, ac_nir_lower_mem_access_bit_sizes, rad_info->gfx_level, false);
   ac_nir_lower_global_access(nir, rad_info->gfx_level);
   NIR_PASS(_, nir, nir_lower_int64);
   /* Scalarize vector ALU before nir_opt_algebraic (pack_32_2x16 assumes scalar ALU). */
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, nullptr, nullptr);

   enum amd_gfx_level gfx_level = rad_info->gfx_level;
   auto run_rt_algebraic = [&](nir_shader *s) {
      bool progress = true;
      for (int iter = 0; progress && iter < 12; ++iter) {
         progress = false;
         NIR_PASS(_, s, nir_opt_copy_prop);
         NIR_PASS(_, s, nir_opt_dce);
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_opt_cse);
         NIR_PASS(progress, s, nir_opt_algebraic);
         NIR_PASS(progress, s, nir_lower_pack);
      }
      NIR_PASS(_, s, nir_opt_uadd_carry, 32 | 64);
      bool late_progress = true;
      for (int iter = 0; late_progress && iter < 8; ++iter) {
         late_progress = false;
         NIR_PASS(late_progress, s, nir_opt_algebraic_late);
         NIR_PASS(late_progress, s, nir_lower_pack);
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_opt_copy_prop);
         NIR_PASS(_, s, nir_opt_dce);
         NIR_PASS(_, s, nir_opt_cse);
      }
   };

   run_rt_algebraic(nir);
   NIR_PASS(_, nir, nir_lower_fp16_casts, nir_lower_fp16_split_fp64);
   if (ac_nir_might_lower_bit_size(nir)) {
      nir_divergence_analysis(nir);
      NIR_PASS(_, nir, nir_lower_bit_size, ac_nir_lower_bit_size_callback, &gfx_level);
      NIR_PASS(_, nir, nir_lower_alu_to_scalar, nullptr, nullptr);
      run_rt_algebraic(nir);
   }

   gm_mesa_scalarize_bool_vectors_pre_aco(nir);

   nir_shader_gather_info(nir, entry_impl);
   nir_divergence_analysis(nir);

   {
      uint32_t call_cnt = 0u;
      std::string call_err;
      if (!gm_mesa_validate_rt_indirect_calls_gfx12(nir, &call_cnt, &call_err)) {
         result.error = call_err.empty() ? "gm_mesa_validate_rt_indirect_calls_gfx12 failed"
                                         : call_err;
         result.rt = std::move(rt_res);
         return result;
      }
      rt_res.indirect_call_count = call_cnt;
   }

   nir_validate_shader(nir, "gm_mesa_compile_rt_callee_nir: pre-aco");

   if (nir->info.shared_size > kGfx12MaxLdsBytes) {
      result.error = "RT callee LDS size (" + std::to_string(nir->info.shared_size) +
                     " B) exceeds GFX12 65536 B per-workgroup hardware limit";
      return result;
   }

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = true;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_COMPUTE_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(opts.wave_size);
   aco_info.lds_size = nir->info.shared_size;
   aco_info.workgroup_size = opts.wave_size;

   /* Mesa 27 ACO add_startpgm(ctx, is_callee=true) asserts empty shader args (def_count == 0). */
   struct ac_shader_args empty_args = {};
   void *raw_out = nullptr;
   nir_shader *shaders[1] = {nir};
   aco_compile_shader(&aco_opts, &aco_info, 1, shaders, &empty_args,
                      &gm_aco_build_binary_cb, &raw_out);
   if (!raw_out) {
      result.error = "gm_mesa_compile_rt_callee_nir: aco_compile_shader did not invoke callback";
      return result;
   }

   auto *cb = static_cast<gm_aco_cb_result *>(raw_out);
   result.config = cb->config;
   result.wave_size = cb->wave_size;
   result.exec_size = cb->exec_size;
   result.code = std::move(cb->code);
   result.disasm = std::move(cb->disasm);
   result.ir = std::move(cb->ir);
   delete cb;

   if (result.code.empty() || result.exec_size == 0u) {
      result.error = "gm_mesa_compile_rt_callee_nir: aco_compile_shader produced empty binary";
      return result;
   }
   if (result.config.lds_size > kGfx12MaxLdsBytes) {
      result.code.clear();
      result.exec_size = 0u;
      result.error = "RT callee final LDS size exceeds GFX12 65536 B limit";
      return result;
   }
   if (!is_noreturn && opts.record_asm && result.disasm.find("s_setpc_b64") == std::string::npos) {
      result.code.clear();
      result.exec_size = 0u;
      result.error = "RT callee binary missing s_setpc_b64 return epilogue";
      return result;
   }

   result.rt = std::move(rt_res);
   result.ok = true;
   return result;
}
