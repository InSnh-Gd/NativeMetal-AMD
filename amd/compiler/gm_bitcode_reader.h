// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#pragma once

#include "gm_air_module.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace gm::air {

// Self-contained zero-LLVM-dependency Apple AIR LLVM Bitcode Reader.
// Decodes LLVM Bitstream (BC 0xC0 0xDE or 0x0B17C0DE wrapper) into AirModule,
// preserving typed pointers, half (FP16) & bfloat types, constants, functions, CFG,
// and !air.* metadata.
bool parse_air_bitcode(const uint8_t *data, size_t size, AirModule &out, std::string &err);

} // namespace gm::air
