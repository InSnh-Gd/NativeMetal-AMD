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
static constexpr uint32_t kGmStageTableNumWorkgroupsOffset = 416u;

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
};

struct gm_aco_compute_compile_options {
   enum radeon_family family = CHIP_GFX1200;
   bool requires_simdgroup_32 = false;
   bool gfx12_cs_divergent_wave32 = false;
   bool gfx12_cs_private_stack_opt = true;
   bool partial_threadgroups = false;
   bool enable_inline_buffer_sgprs = true;
   bool enable_wmma_coalesce = true; /* Kill-switch: GARNET_NO_SIMD_WMMA=1 sets false */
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
   /* Software partial_threadgroups reflection metadata (never hardware PARTIAL_TG_EN) */
   bool uses_grid_tiles = false;
   bool has_partial_tg_guard = false;
   uint32_t lowered_workgroup_size[3] = {0, 0, 0};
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
                                        bool *out_uses_grid_tiles);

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
   uint32_t ubo_ssbo_binding_offset = 128u; /* Bindings >= 128 map to buffer slots (bind - 128) */
   uint32_t sampled_image_slot_base = 32u;  /* Stage Table texture base slot (32 + bind) */
   uint32_t storage_image_slot_base = 32u;  /* Stage Table storage image base slot (32 + bind) */
   uint32_t sampler_binding_base = 192u;    /* Sampler bindings >= 192 map to sampler slots */
   uint32_t sampler_slot_base = 160u;       /* Stage Table sampler base slot (160 + (bind - 192)) */
};

bool gm_mesa_lower_fsr3_nir_for_gfx12(nir_shader *nir,
                                      const gm_fsr3_stage_table_map &map = {},
                                      std::string *out_error = nullptr);

#endif /* GM_MESA_ACO_BRIDGE_H */
