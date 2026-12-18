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

struct gm_aco_compute_compile_options {
   enum radeon_family family = CHIP_GFX1200;
   bool requires_simdgroup_32 = false;
   bool gfx12_cs_divergent_wave32 = false;
   bool gfx12_cs_private_stack_opt = true;
   bool record_asm = true;
   bool record_ir = false;
   unsigned num_inline_user_sgprs = 0;
};

struct gm_aco_compiled_shader {
   struct ac_shader_config config = {};
   unsigned wave_size = 0;
   uint32_t exec_size = 0;
   std::vector<uint32_t> code;
   std::string disasm;
   std::string ir;
   std::string error;
   bool ok = false;
};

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
 * Lower backend-neutral NIR resource handles (nir_intrinsic_vulkan_resource_index
 * + load_ssbo/store_ssbo/load_ubo) emitted by gm_air_to_nir into GFX12 global
 * memory accesses routed through the Stage Binding Table VA in `stage_table_va_arg`.
 * Preserves K$ coherence by never adding ACCESS_CAN_REORDER to device SSBO loads.
 */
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

#endif /* GM_MESA_ACO_BRIDGE_H */
