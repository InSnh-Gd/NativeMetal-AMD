// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Built-in GFX12 compute meta shaders constructed directly with Mesa nir_builder
// and compiled through ACO (buffer copy, buffer fill, buffer<->tex2d, tex2d copy).

#ifndef GM_NIR_META_COMPUTE_H
#define GM_NIR_META_COMPUTE_H

#include "gm_mesa_aco_bridge.h"

struct gm_meta_compile_options {
   bool record_asm = true;
   bool record_ir = false;
};

/*
 * Vectorized 16B/lane (uint4) buffer-to-buffer copy with unaligned & tail handling.
 * Workgroup: [64, 1, 1] (Wave64, 0 LDS, 0 scratch).
 * Dispatch:  num_wg_x = ceil(byte_count / 1024), num_wg_y = 1, num_wg_z = 1.
 * User SGPRs (6):
 *   s[0:1] : 64-bit src GPU VA (src_buf_va + src_offset)
 *   s[2:3] : 64-bit dst GPU VA (dst_buf_va + dst_offset)
 *   s[4:5] : 64-bit byte_count
 */
gm_aco_compiled_shader gm_meta_compile_buffer_copy(enum radeon_family family,
                                                   const gm_meta_compile_options &opts = {});

/*
 * Vectorized 16B/lane buffer fill supporting 8-bit fillBuffer:range:value:
 * (caller replicates byte as v * 0x01010101u) and 32-bit pattern fills, with
 * byte-granular unaligned head/tail handling.
 * Workgroup: [64, 1, 1] (Wave64, 0 LDS, 0 scratch).
 * Dispatch:  num_wg_x = ceil(byte_count / 1024), num_wg_y = 1, num_wg_z = 1.
 * User SGPRs (5):
 *   s[0:1] : 64-bit dst GPU VA (buf_va + range.location)
 *   s[2:3] : 64-bit byte_count (range.length)
 *   s[4]   : uint32 fill_pattern_u32
 */
gm_aco_compiled_shader gm_meta_compile_buffer_fill(enum radeon_family family,
                                                   const gm_meta_compile_options &opts = {});

/*
 * Staging buffer -> 2D texture blit using destination SQ_IMG_RSRC (8 DW T#).
 * Supports 1, 2, 4, 8, and 16 bytes/pixel via uniform SGPR bytes_per_pixel.
 * Workgroup: [8, 8, 1] (Wave64, 0 LDS, 0 scratch).
 * Dispatch:  num_wg = {ceil(width / 8), ceil(height / 8), 1}.
 * User SGPRs (9):
 *   s[0:1] : 64-bit descriptor VA holding dst SQ_IMG_RSRC (32B at offset 0)
 *   s[2:3] : 64-bit src staging buffer GPU VA
 *   s[4]   : dst_origin_xy (x | (y << 16))
 *   s[5]   : extent_wh (width | (height << 16))
 *   s[6]   : src_row_pitch_bytes
 *   s[7]   : bytes_per_pixel (1, 2, 4, 8, or 16)
 *   s[8]   : dst_slice_and_lod (slice | (lod << 16))
 */
gm_aco_compiled_shader gm_meta_compile_buf_to_tex2d(enum radeon_family family,
                                                    const gm_meta_compile_options &opts = {});

/*
 * 2D texture -> staging buffer readback blit using source SQ_IMG_RSRC (8 DW T#).
 * Supports 1, 2, 4, 8, and 16 bytes/pixel via uniform SGPR bytes_per_pixel.
 * Workgroup: [8, 8, 1] (Wave64, 0 LDS, 0 scratch).
 * Dispatch:  num_wg = {ceil(width / 8), ceil(height / 8), 1}.
 * User SGPRs (9):
 *   s[0:1] : 64-bit descriptor VA holding src SQ_IMG_RSRC (32B at offset 0)
 *   s[2:3] : 64-bit dst staging buffer GPU VA
 *   s[4]   : src_origin_xy (x | (y << 16))
 *   s[5]   : extent_wh (width | (height << 16))
 *   s[6]   : dst_row_pitch_bytes
 *   s[7]   : bytes_per_pixel (1, 2, 4, 8, or 16)
 *   s[8]   : src_slice_and_lod (slice | (lod << 16))
 */
gm_aco_compiled_shader gm_meta_compile_tex2d_to_buf(enum radeon_family family,
                                                    const gm_meta_compile_options &opts = {});

/*
 * 2D texture -> 2D texture copy using src and dst SQ_IMG_RSRC descriptors.
 * Workgroup: [8, 8, 1] (Wave64, 0 LDS, 0 scratch).
 * Dispatch:  num_wg = {ceil(width / 8), ceil(height / 8), 1}.
 * User SGPRs (7):
 *   s[0:1] : 64-bit descriptor table VA (src SQ_IMG_RSRC @ +0, dst SQ_IMG_RSRC @ +32)
 *   s[2]   : src_origin_xy (x | (y << 16))
 *   s[3]   : dst_origin_xy (x | (y << 16))
 *   s[4]   : extent_wh (width | (height << 16))
 *   s[5]   : src_slice_and_lod (slice | (lod << 16))
 *   s[6]   : dst_slice_and_lod (slice | (lod << 16))
 */
gm_aco_compiled_shader gm_meta_compile_tex2d_copy(enum radeon_family family,
                                                  const gm_meta_compile_options &opts = {});

#endif /* GM_NIR_META_COMPUTE_H */
