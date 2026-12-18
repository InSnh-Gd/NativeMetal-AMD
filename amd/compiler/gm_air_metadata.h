// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#pragma once

#include "gm_air_module.h"

#include <string>

namespace gm::air {

// Extracts !air.vertex / !air.fragment / !air.kernel / !air.visible / !air.mesh /
// !air.object / !air.intersection / !air.function_constants / !air.sampler_states /
// air.static_init global->FC mappings and simdgroup=32 requirements into `mod`.
bool parse_air_metadata(AirModule &mod, std::string &err);

// Returns true if an intrinsic or callee name requires Metal's 32-lane simdgroup
// semantics (air.simd_*, air.quad_*, air.simdgroup.barrier, air.simdgroup_matrix_*).
bool is_simdgroup_intrinsic_name(const std::string &name);

// Returns true if an intrinsic or callee name belongs to Metal Ray Tracing or
// IFT/VFT dispatch (air.ray_*, air.intersector_*, air.intersect_*,
// air.acceleration_structure_*, air.intersection_function_table_*,
// air.visible_function_table_*).
bool is_rt_intrinsic_name(const std::string &name);

} // namespace gm::air
