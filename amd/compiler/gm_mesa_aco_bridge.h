/*
 * Copyright (c) 2026 Garnet Contributors
 *
 * SPDX-License-Identifier: MIT
 *
 * C++20 bridge between Garnet's native Metal compiler frontend and Mesa 27's
 * standalone zero-libvtn NIR/ACO static libraries.
 */

#ifndef GM_MESA_ACO_BRIDGE_H
#define GM_MESA_ACO_BRIDGE_H

/* Lock exact Mesa preprocessor ABI macros BEFORE including any Mesa header. */
#include "garnet_mesa_abi_flags.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

/* Mesa headers manage their own extern "C" linkage and include C++ helpers. */
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "amd/common/ac_binary.h"
#include "amd/common/ac_gpu_info.h"
#include "amd/common/ac_shader_args.h"
#include "amd/common/amd_family.h"
#include "amd/common/nir/ac_nir.h"
#include "amd/compiler/aco_interface.h"
#include "amd/compiler/aco_shader_info.h"

/*
 * Compile-time C++20 <-> Mesa C struct layout ABI lock.
 * Any drift in HAVE_FUNC_ATTRIBUTE_PACKED, endianness, or Mesa struct layout
 * fails compilation immediately instead of silently corrupting NIR IR.
 */
static_assert(HAVE_FUNC_ATTRIBUTE_PACKED == 1,
              "Mesa ABI mismatch: HAVE_FUNC_ATTRIBUTE_PACKED must be 1");
static_assert(UTIL_ARCH_LITTLE_ENDIAN == 1,
              "Mesa ABI mismatch: UTIL_ARCH_LITTLE_ENDIAN must be 1");
static_assert(sizeof(nir_instr_type) == 1,
              "Mesa ABI mismatch: nir_instr_type must be packed to 1 byte");
static_assert(offsetof(nir_instr, node) == 0,
              "Mesa ABI mismatch: nir_instr::node must be at offset 0");
static_assert(offsetof(nir_instr, type) >= sizeof(struct exec_node) + sizeof(nir_block *),
              "Mesa ABI mismatch: nir_instr::type layout unexpected");
static_assert(sizeof(nir_instr) >= offsetof(nir_instr, pass_flags) + sizeof(uint8_t),
              "Mesa ABI mismatch: nir_instr size invalid");
static_assert(offsetof(nir_def, uses) == 0,
              "Mesa ABI mismatch: nir_def::uses must be at offset 0");
static_assert(sizeof(nir_def) >= offsetof(nir_def, loop_invariant) + sizeof(bool),
              "Mesa ABI mismatch: nir_def size invalid");
static_assert(offsetof(nir_intrinsic_instr, instr) == 0,
              "Mesa ABI mismatch: nir_intrinsic_instr::instr must be at offset 0");
static_assert(offsetof(nir_intrinsic_instr, def) >= sizeof(nir_instr),
              "Mesa ABI mismatch: nir_intrinsic_instr::def overlaps nir_instr");
static_assert(offsetof(nir_intrinsic_instr, intrinsic) >=
                  offsetof(nir_intrinsic_instr, def) + sizeof(nir_def),
              "Mesa ABI mismatch: nir_intrinsic_instr::intrinsic overlaps nir_def");
static_assert(offsetof(nir_alu_instr, instr) == 0,
              "Mesa ABI mismatch: nir_alu_instr::instr must be at offset 0");
static_assert(offsetof(nir_alu_instr, def) >= sizeof(nir_instr),
              "Mesa ABI mismatch: nir_alu_instr::def overlaps nir_instr");
static_assert(offsetof(nir_alu_instr, op) >=
                  offsetof(nir_alu_instr, def) + sizeof(nir_def),
              "Mesa ABI mismatch: nir_alu_instr::op overlaps nir_def");
static_assert(offsetof(nir_shader, gctx) == 0,
              "Mesa ABI mismatch: nir_shader::gctx must be at offset 0");
static_assert(sizeof(nir_shader) > sizeof(struct shader_info),
              "Mesa ABI mismatch: nir_shader size invalid");
static_assert(offsetof(struct glsl_type, gl_type) == 0,
              "Mesa ABI mismatch: glsl_type::gl_type must be at offset 0");
static_assert(sizeof(struct glsl_type) > sizeof(struct glsl_cmat_description),
              "Mesa ABI mismatch: glsl_type size invalid");

struct gm_mesa_abi_snapshot {
   uint64_t abi_hash;
   bool debug_validation_enabled;
   size_t sizeof_nir_instr_type;
   size_t sizeof_nir_instr;
   size_t offsetof_nir_instr_type;
   size_t sizeof_nir_def;
   size_t offsetof_nir_def_bit_size;
   size_t sizeof_nir_intrinsic_instr;
   size_t offsetof_nir_intrinsic_op;
   size_t sizeof_nir_alu_instr;
   size_t offsetof_nir_alu_op;
   size_t sizeof_nir_shader;
   size_t offsetof_nir_shader_info;
   size_t sizeof_glsl_type;
   size_t offsetof_glsl_type_cmat_desc;
};

static constexpr uint32_t kGmGfx12MaxInlineBuffers = 6u;
static constexpr uint32_t kGmGfx12MaxUserSgprs = 16u;
static constexpr uint32_t kGmStageTableGridSizeOffset = 400u;
static constexpr uint32_t kGmStageTableTier2HeapCountOffset = 412u;
/* s3[31:16] holds the Tier-2 heap size in this unit, so 16 bits reach 1M descriptors. */
static constexpr uint32_t kGmTier2HeapCountUnit = 16u;
static constexpr uint32_t kGmStageTableNumWorkgroupsOffset = 416u;
static constexpr uint32_t kGmStageTableLocalSizeOffset = 432u;
static constexpr uint32_t kGmStageTableTotalBytes = 448u;

/*
 * GFX12 compute User-Data SGPR ABI (16 user SGPRs s[0..15]):
 *   s[0:1]  : Stage Binding Table 64-bit GPU VA (always present)
 *   s[2:3]  : Tier-2 Global Resource Heap 48-bit GPU VA + packed 16-bit heap count
 *             (s[2] = VA[31:0], s[3][15:0] = VA[47:32], s[3][31:16] = count;
 *              if count == 0, reads 32-bit count from Stage Table offset 412)
 *   s[4:15] : Up to 6 inline 64-bit buffer VAs for hot buffer slots 0..5
 *             (slot mapping reflected in inline_buffer_mask / inline_buffer_slots[6]).
 * Hardware supplies workgroup IDs in TTMP9/TTMP7 and packed local IDs in v0.
 */
struct gm_gfx12_compute_args {
   struct ac_shader_args ac = {};
   struct ac_arg stage_table_va = {};
   struct ac_arg tier2_heap_va = {};
   struct ac_arg inline_buffer_vas[kGmGfx12MaxInlineBuffers] = {};
   uint32_t inline_buffer_mask = 0;
   uint8_t inline_buffer_slots[kGmGfx12MaxInlineBuffers] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
   uint8_t num_inline_buffers = 0;
   uint8_t num_user_sgprs = 0;
   bool uses_tg_size_sgpr = false;
   bool uses_stage_table = false;
   bool uses_tier2_heap = false;
   /* Memory reached through pointers or resource IDs loaded from memory. */
   bool reads_memory_pointers = false;
   bool writes_memory_pointers = false;
};

/*
 * GFX12 Hardware Ray Tracing lowering configuration & reflection metadata:
 *   - Single-level HW LDS stack: bvh8_intersect_ray_amd + bvh_stack_rtn_amd
 *     (ds_bvh_stack_push8_pop1_rtn_b32, max 16384 dwords base, 32-thread stride).
 *   - Multi-level / MLAS software stack: bvh8_intersect_ray_amd + explicit
 *     software stack in scratch (256B odd-interleaved stride) or LDS, NEVER
 *     mixing HW LDS bvh_stack_rtn_amd into multi-level MLAS.
 */
enum gm_gfx12_rt_stack_mode : uint8_t {
   GM_GFX12_RT_STACK_AUTO = 0u,
   GM_GFX12_RT_STACK_HW_LDS = 1u,
   GM_GFX12_RT_STACK_SW_MLAS = 2u,
};

struct gm_gfx12_rt_lower_options {
   gm_gfx12_rt_stack_mode stack_mode = GM_GFX12_RT_STACK_AUTO;
   bool allow_multi_level = false;
   uint32_t max_mlas_levels = 1u;
   uint32_t hw_stack_entries = 0u;        /* 0 = auto (16 for 1 RQ, 8 for >1 RQs) */
   uint32_t sw_scratch_stack_entries = 64u; /* Power-of-2: folds umod to & 63, offset:0 */
   uint32_t ift_inline_max = 4u;
   bool use_sw_lds_stack_when_fitting = true;
   bool force_scratch_stack = false;
};

struct gm_gfx12_rt_lower_result {
   bool ok = false;
   std::string error;
   bool lowered_ray_queries = false;
   uint32_t ray_query_count = 0u;
   bool used_hw_lds_stack = false;
   bool used_sw_mlas_stack = false;
   bool used_scratch_stack = false;
   uint32_t stack_entries = 0u;
   uint32_t stack_lds_bytes = 0u;
   uint32_t scratch_stack_bytes_per_lane = 0u;
   uint32_t scratch_odd_stride_bytes = 0u;
   uint32_t mlas_levels = 1u;
   uint32_t indirect_call_count = 0u;
};

struct gm_aco_compute_compile_options {
   enum radeon_family family = CHIP_GFX1200;
   bool requires_simdgroup_32 = false;
   bool gfx12_cs_divergent_wave32 = true; /* Kill-switch: GARNET_GFX12_CS_DIVERGENT_WAVE32=0 */
   bool gfx12_cs_private_stack_opt = true;
   bool partial_threadgroups = false;
   bool dynamic_workgroup_size = false; /* ICB: runtime tg size + stage-table tail guard */
   bool enable_inline_buffer_sgprs = true;
   bool enable_wmma_coalesce = true; /* Kill-switch: GARNET_NO_SIMD_WMMA=1 sets false */
   bool enable_lds_read_b128 = true; /* Kill-switch: allow 16B-aligned ds_read_b128 on GFX12 */
   bool enable_rt_lowering = true;
   gm_gfx12_rt_lower_options rt_opts = {};
   uint32_t tier2_desc_heap_count = 0;
   struct ac_arg stage_table_va_arg = {};
   bool record_asm = true;
   bool record_ir = false;
   unsigned num_inline_user_sgprs = 0;
};

struct gm_aco_compiled_shader {
   struct ac_shader_config config = {};
   unsigned wave_size = 0;
   uint32_t exec_size = 0;
   /* Inline User-SGPR & ABI reflection metadata */
   uint32_t inline_buffer_mask = 0;
   uint8_t inline_buffer_slots[kGmGfx12MaxInlineBuffers] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
   uint8_t num_inline_buffers = 0;
   uint8_t num_user_sgprs = 0;
   bool uses_tg_size_sgpr = false;
   bool uses_stage_table = false;
   bool uses_tier2_heap = false;
   /* Memory reached through pointers or resource IDs loaded from memory. */
   bool reads_memory_pointers = false;
   bool writes_memory_pointers = false;
   /* Software partial_threadgroups reflection metadata (never hardware PARTIAL_TG_EN) */
   bool uses_grid_tiles = false;
   bool has_partial_tg_guard = false;
   uint32_t lowered_workgroup_size[3] = {0, 0, 0};
   /* Hardware Ray Tracing lowering reflection metadata */
   gm_gfx12_rt_lower_result rt = {};
   std::vector<uint32_t> code;
   std::string disasm;
   std::string ir;
   std::string error;
   bool ok = false;
};

using GmAcoComputeResult = gm_aco_compiled_shader;
using GmAcoComputeOptions = gm_aco_compute_compile_options;

/* Initialize a standalone radeon_info + NIR compiler options pair for GFX1200 / GFX1201. */
bool gm_mesa_init_gfx12_target(enum radeon_family family,
                               struct radeon_info *out_rad_info,
                               nir_shader_compiler_options *out_nir_opts);

/* Capture compile-time ABI sizes/offsets and validate runtime consistency. */
gm_mesa_abi_snapshot gm_mesa_get_abi_snapshot();

/*
 * Run Garnet's hoisted wave-size selection policy on a compute NIR shader:
 * - Enforces Metal simdgroup=32 when requires_simdgroup_32 is true.
 * - Preserves GFX12 default Wave64 (64) otherwise, delegating to Mesa's
 *   hoisted ac_nir_choose_subgroup_size().
 */
unsigned gm_mesa_choose_compute_wave_size(nir_shader *nir,
                                          const struct radeon_info *rad_info,
                                          bool requires_simdgroup_32,
                                          bool gfx12_cs_divergent_wave32,
                                          bool gfx12_cs_private_stack_opt);

/*
 * Run Garnet's mandatory post-AIR-frontend NIR cleanup sequence
 * (nir_lower_vars_to_ssa -> copy_prop -> constant_folding -> dead_cf -> dce)
 * so cross-BB temp vars reconstruct SSA PHIs and structured loops eliminate
 * synthetic cfg_pc variables.
 */
void gm_mesa_cleanup_air_nir(nir_shader *nir);

/*
 * Scalarize all remaining 1-bit boolean vectors (phis, undefs, load_consts, ALUs)
 * and fold vecN swizzles away before ACO instruction selection so ACO's
 * get_alu_src() / extract_8_16_bit_sgpr_element() never sees bit_size==1 vectors.
 */
void gm_mesa_scalarize_bool_vectors_pre_aco(nir_shader *nir);

/* Returns true if any function implementation in nir contains a CF loop (including inside ifs). */
bool gm_mesa_nir_shader_has_loops(const nir_shader *nir);

/* Shared GFX12 subgroup lowering options matching RADV (radv_shader.c). */
inline nir_lower_subgroups_options gm_mesa_default_subgroup_opts(unsigned wave_size) {
   nir_lower_subgroups_options o = {};
   o.subgroup_size = wave_size;
   o.ballot_bit_size = wave_size;
   o.ballot_components = 1;
   o.lower_to_scalar = true;
   o.lower_subgroup_masks = true;
   o.lower_relative_shuffle = true;
   o.lower_rotate_to_shuffle = false;
   o.lower_shuffle_to_32bit = true;
   o.lower_vote_feq = true;
   o.lower_vote_ieq = true;
   o.lower_vote_bool_eq = true;
   o.lower_quad_broadcast_dynamic = true;
   o.lower_shuffle_to_swizzle_amd = true;
   o.lower_ballot_bit_count_to_mbcnt_amd = true;
   o.lower_boolean_reduce = true;
   o.lower_boolean_shuffle = true;
   return o;
}

/* Default-ON optimization toggle: returns false if pos_env=="0" or neg_env=="1". */
inline bool gm_mesa_opt_env_enabled(const char *pos_env, const char *neg_env = nullptr) {
   if (pos_env) {
      if (const char *v = std::getenv(pos_env)) {
         if (v[0] == '0' && v[1] == '\0')
            return false;
      }
   }
   if (neg_env) {
      if (const char *v = std::getenv(neg_env)) {
         if (v[0] == '1' && v[1] == '\0')
            return false;
      }
   }
   return true;
}

/* Re-merge 16-byte aligned non-volatile GFX12 load_shared/store_shared pairs (2x32) and
 * quads (4x1x32) into 4x32 (ds_read_b128 / ds_store_b128) after mem access bit-size lowering. */
bool gm_mesa_coalesce_shared_b128_gfx12(nir_shader *nir);

/*
 * Unroll short loops that index private arrays, so that nir_lower_vars_to_scratch only moves the
 * arrays that really have variable indices. Internal and ray traversal shaders are left alone.
 */
void gm_mesa_unroll_private_array_loops(nir_shader *nir);

/*
 * Analyze whether a compute NIR shader is partition-oblivious (no shared memory,
 * no barriers, no subgroup/quad ops, no local/workgroup-id or workgroup-size
 * dependence) so ragged dispatches can run on fixed [256,1,1] grid tiles.
 */
bool gm_mesa_is_partition_oblivious(const nir_shader *nir);

/*
 * Single-variant software partial_threadgroups lowering (never hardware PARTIAL_TG_EN):
 * - Partition-oblivious (*out_uses_grid_tiles = true): sets [256,1,1] workgroup,
 *   reconstructs 3D (gx,gy,gz) from dispatch_grid_dims in Stage Binding Table
 *   (offset 400), and early-returns out-of-grid threads.
 * - Partition-observing (*out_uses_grid_tiles = false): preserves nominal workgroup
 *   size, predicates global side-effects/loads on active = (g < grid_dims), keeps
 *   threadgroup_barrier() uniform/convergent, and masks subgroup ballots/reductions.
 */
bool gm_mesa_lower_partial_threadgroups(nir_shader *nir,
                                        const struct ac_shader_args *args,
                                        struct ac_arg stage_table_va_arg,
                                        bool *out_uses_grid_tiles,
                                        bool force_partition_observing = false);

/* Lower nir_intrinsic_load_workgroup_size to the runtime [tx,ty,tz] published by
 * the ICB expander at kGmStageTableLocalSizeOffset in the Stage Binding Table. */
bool gm_mesa_lower_dynamic_workgroup_size(nir_shader *nir,
                                          const struct ac_shader_args *args,
                                          struct ac_arg stage_table_va_arg);

/*
 * Inspect a compute NIR shader and populate the GFX12 16-SGPR compute argument ABI
 * (s[0:1] Stage Table, s[2:3] Tier-2 Heap, s[4:15] up to 6 inline buffer VAs).
 */
bool gm_mesa_build_gfx12_compute_args(const nir_shader *nir,
                                      const struct radeon_info *rad_info,
                                      bool enable_inline_buffers,
                                      gm_gfx12_compute_args *out_args);

/*
 * Lower backend-neutral NIR resource handles (nir_intrinsic_vulkan_resource_index
 * + load_ssbo/store_ssbo/load_ubo/tex/bindless_image) emitted by gm_air_to_nir into
 * GFX12 inline User-SGPRs (for inlined buffer slots 0..5), Tier-2 Global Resource
 * Heap (s[2:3] with min(id, heap_count - 1) clamping), and Stage Binding Table
 * (s[0:1]) accesses. Preserves K$ coherence by never adding ACCESS_CAN_REORDER to
 * device SSBO or Tier-2 data loads.
 */
bool gm_mesa_lower_stage_table_descriptors_ex(nir_shader *nir,
                                              const gm_gfx12_compute_args *gargs,
                                              uint32_t tier2_desc_heap_count = 0);

/* Replaces descriptor queries (left by ac_nir_lower_image_tex and ac_nir_lower_resinfo)
 * with the T#/V#/S# values that Stage Table lowering already loaded. */
void gm_mesa_resolve_descriptor_ops(nir_shader *nir);

bool gm_mesa_lower_stage_table_descriptors(nir_shader *nir,
                                           const struct ac_shader_args *args,
                                           struct ac_arg stage_table_va_arg);

/*
 * Validate, lower, and compile a compute nir_shader through Mesa NIR + ACO for
 * GFX1200 / GFX1201 using the caller-provided ac_shader_args layout.
 */
gm_aco_compiled_shader gm_mesa_compile_compute_nir(
    nir_shader *nir,
    const struct radeon_info *rad_info,
    const struct ac_shader_args *args,
    const gm_aco_compute_compile_options &opts);

/*
 * High-level GFX12 compute compilation entry point using the full 16-SGPR Inline
 * User-SGPR ABI, optional software partial_threadgroups lowering, Tier-2 heap
 * clamping, and complete GmAcoComputeResult reflection metadata.
 */
gm_aco_compiled_shader gm_mesa_compile_compute_nir_gfx12(
    nir_shader *nir,
    const struct radeon_info *rad_info,
    const gm_aco_compute_compile_options &opts);

/*
 * Serialize/deserialize a canonical nir_shader using Mesa nir_serialize /
 * nir_deserialize (used by build-time GMNIRB1 baking and zero-SPIR-V runtime loading).
 */
bool gm_mesa_serialize_nir(const nir_shader *nir,
                           bool strip,
                           std::vector<uint8_t> &out_bytes,
                           std::string &out_error);

nir_shader *gm_mesa_deserialize_nir(const uint8_t *bytes,
                                    size_t len,
                                    const nir_shader_compiler_options *nir_opts,
                                    std::string &out_error);

/*
 * Cooperative-matrix optimization / coalescing pass for GFX12 WMMA compute shaders.
 * Respects GARNET_NO_SIMD_WMMA=1 via enable_wmma_coalesce=false.
 */
bool gm_mesa_opt_wmma_coalesce(nir_shader *nir,
                               enum amd_gfx_level gfx_level,
                               bool enable_wmma_coalesce);

/*
 * Pre-ACO deref-to-Stage-Table lowering adapter for deserialized FSR 3.1.6 compute NIR
 * shaders (zero libvtn, zero SPIR-V at runtime):
 *   - Lowers UBO/SSBO/shared derefs via nir_lower_explicit_io
 *   - Unwraps 32x2 load_vulkan_descriptor(vulkan_resource_index) into Stage Table buffer slots
 *   - Remaps texture/sampler derefs and image_deref_* intrinsics into bindless Stage Table
 *     handles matching NativeMetal-AMD's GFX12 descriptor layout
 */
struct gm_fsr3_stage_table_map {
   /* Buffer slots come from gm_fsr3_buffer_slot(), shared with the runtime. */
   uint32_t sampled_image_slot_base = 32u;  /* Stage Table texture base slot (32 + bind) */
   uint32_t storage_image_slot_base = 32u;  /* Stage Table storage image base slot (32 + bind) */
   uint32_t sampler_binding_base = 192u;    /* Sampler bindings >= 192 map to sampler slots */
   uint32_t sampler_slot_base = 160u;       /* Stage Table sampler base slot (160 + (bind - 192)) */
};

bool gm_mesa_lower_fsr3_nir_for_gfx12(nir_shader *nir,
                                      const gm_fsr3_stage_table_map &map = {},
                                      std::string *out_error = nullptr);

/*
 * Lower NIR ray query intrinsics (nir_intrinsic_rq_*) to GFX12 BVH8 hardware
 * traversal (image_bvh8_intersect_ray) with strict dual-stack separation:
 *   - Single-level HW LDS stack (ds_bvh_stack_push8_pop1_rtn_b32 via bvh_stack_rtn_amd)
 *   - Multi-level MLAS software stack (scratch/LDS, zero bvh_stack_rtn_amd, up to 3 levels)
 * Fails closed on invalid stack/MLAS combinations or LDS/base overflow.
 */
bool gm_mesa_lower_ray_queries_gfx12(nir_shader *nir,
                                     const struct radeon_info *rad_info,
                                     const gm_gfx12_rt_lower_options &opts,
                                     gm_gfx12_rt_lower_result *out_result);

/*
 * Validate and normalize ACO native indirect-call instructions (IFT/VFT dispatch)
 * before ACO instruction selection: checks ABI attributes, system PC parameters,
 * and synchronizes nir_intrinsic_load_return_param_amd call_idx indices.
 */
bool gm_mesa_validate_rt_indirect_calls_gfx12(nir_shader *nir,
                                              uint32_t *out_call_count,
                                              std::string *out_error);

/*
 * Build a guarded ACO native indirect call against a 64B NativeRtFnTableGpuEntry
 * descriptor table (strict bounds clamp + 256B aligned canonical VA check, zero SBT).
 */
nir_def *gm_mesa_emit_rt_table_indirect_call(nir_builder *b,
                                             nir_def *table_base_va,
                                             nir_def *slot_index,
                                             uint32_t slot_count,
                                             bool is_ift,
                                             const std::vector<nir_def *> &payload_args,
                                             unsigned ret_components,
                                             unsigned ret_bit_size,
                                             uint32_t call_idx);

/*
 * Standalone GFX12 RT callee compilation (matching Mesa 27 ACO select_program_rt ABI):
 *   - Supports ACO_NIR_CALL_ABI_RT_RECURSIVE, ACO_NIR_CALL_ABI_TRAVERSAL, and
 *     ACO_NIR_CALL_ABI_AHIT_ISEC (with matching traversal declaration hints).
 *   - Compiles into standalone GFX12 machine code ending in p_return + s_setpc_b64
 *     (never s_endpgm unless NORETURN is explicitly set).
 *   - Uses empty ac_shader_args (is_callee = true) so inputs/outputs match caller
 *     s_swappc_b64 physical SGPR/VGPR/scratch assignments identically.
 */
enum gm_gfx12_rt_callee_abi : uint8_t {
   GM_GFX12_RT_CALLEE_ABI_RT_RECURSIVE = 0u,
   GM_GFX12_RT_CALLEE_ABI_TRAVERSAL = 1u,
   GM_GFX12_RT_CALLEE_ABI_AHIT_ISEC = 2u,
};

struct gm_rt_param_spec {
   uint8_t num_components = 1u;
   uint8_t bit_size = 32u;
   bool is_uniform = false;
};

struct gm_aco_rt_callee_compile_options {
   enum radeon_family family = CHIP_GFX1200;
   gm_gfx12_rt_callee_abi abi = GM_GFX12_RT_CALLEE_ABI_RT_RECURSIVE;
   unsigned wave_size = 64u; /* Must match caller wave_size (32 or 64) */
   bool divergent_call = true;
   bool enable_rt_lowering = true;
   gm_gfx12_rt_lower_options rt_opts = {};
   bool record_asm = true;
   bool record_ir = false;
   /* Optional traversal caller declaration (cloned when abi == AHIT_ISEC). */
   const nir_function *traversal_decl = nullptr;
};

nir_shader *gm_mesa_create_rt_table_callee_nir(
    const nir_shader_compiler_options *nir_opts,
    const char *name,
    bool is_ift,
    const std::vector<gm_rt_param_spec> &payload_specs,
    unsigned ret_components,
    unsigned ret_bit_size,
    gm_gfx12_rt_callee_abi abi = GM_GFX12_RT_CALLEE_ABI_RT_RECURSIVE);

void gm_mesa_emit_rt_callee_return(nir_builder *b,
                                   nir_def *ret_val,
                                   unsigned ret_param_idx);

gm_aco_compiled_shader gm_mesa_compile_rt_callee_nir(
    nir_shader *nir,
    const struct radeon_info *rad_info,
    const gm_aco_rt_callee_compile_options &opts);

#endif /* GM_MESA_ACO_BRIDGE_H */
