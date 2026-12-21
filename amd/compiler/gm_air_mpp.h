// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include "gm_air_module.h"

namespace gm::air {

// Logical Metal dispatch geometry. The backend may retile only a full output grid.
struct MppMatmul {
    uint32_t tile_m = 0;
    uint32_t tile_n = 0;
    uint32_t simdgroups = 0;
    bool output_fp32 = false;
    uint8_t dtype_tag = 0; // gm_wmma_gemm_dtype
};

bool match_mpp_matmul(const AirModule &mod, const AirEntryPointMeta &entry, MppMatmul &out);

} // namespace gm::air
