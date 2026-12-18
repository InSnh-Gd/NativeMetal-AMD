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
 * 64-byte push-constant ABI for 4-byte-element 2D/3D pitched buffer copy
 * (buf_copy_plane4), matching Garnet's `gm_native_buf_copy_plane4_push_t`
 * (ABI version 1).
 *
 * User SGPRs (2):
 *   s[0:1] : 64-bit GPU VA pointing to `gm_buf_copy_plane4_push` (64B, 16B-aligned)
 *
 * Each invocation copies one 4-byte DWORD at (x_dw, y_row, z_slice):
 *   src_dw = z_slice * src_slice_pitch_dwords + y_row * src_row_pitch_dwords + x_dw
 *   dst_dw = z_slice * dst_slice_pitch_dwords + y_row * dst_row_pitch_dwords + x_dw
 *
 * Workgroup: [64, 1, 1] (Wave64, 0 LDS, 0 scratch, 0 VGPR spills).
 * Dispatch:  num_wg_x = ceil(row_dwords / 64), num_wg_y = row_count, num_wg_z = slice_count.
 * Access:    coalesced 4B/lane contiguous reads/writes across Wave64 (256B/wave).
 */
static constexpr uint32_t kGmBufCopyPlane4AbiVersion = 1u;
static constexpr uint32_t kGmPlane4FlagTemporalNt = 1u << 0;
static constexpr uint32_t kGmPlane4FlagNonOverlapVerified = 1u << 1;
static constexpr uint32_t kGmPlane4FlagHas3dSlices = 1u << 2;

struct gm_buf_copy_plane4_push {
   uint64_t src_va;                 /* offset  0: 4B-aligned canonical 48-bit source VA */
   uint64_t dst_va;                 /* offset  8: 4B-aligned canonical 48-bit dest VA */
   uint32_t row_dwords;             /* offset 16: width per row in 4B words (>= 1) */
   uint32_t row_count;              /* offset 20: rows per slice (>= 1) */
   uint32_t src_row_pitch_dwords;   /* offset 24: source row stride in 4B words (>= row_dwords) */
   uint32_t dst_row_pitch_dwords;   /* offset 28: dest row stride in 4B words (>= row_dwords) */
   uint32_t src_slice_pitch_dwords; /* offset 32: source slice stride in 4B words */
   uint32_t dst_slice_pitch_dwords; /* offset 36: dest slice stride in 4B words */
   uint32_t slice_count;            /* offset 40: number of slices (>= 1) */
   uint32_t flags;                  /* offset 44: kGmPlane4Flag* */
   uint32_t reserved[4];            /* offset 48: ABI zero-padding */
};
static_assert(sizeof(gm_buf_copy_plane4_push) == 64u,
              "gm_buf_copy_plane4_push must remain exactly 64 bytes");
static_assert(offsetof(gm_buf_copy_plane4_push, src_va) == 0u, "src_va offset");
static_assert(offsetof(gm_buf_copy_plane4_push, dst_va) == 8u, "dst_va offset");
static_assert(offsetof(gm_buf_copy_plane4_push, row_dwords) == 16u, "row_dwords offset");
static_assert(offsetof(gm_buf_copy_plane4_push, row_count) == 20u, "row_count offset");
static_assert(offsetof(gm_buf_copy_plane4_push, src_row_pitch_dwords) == 24u,
              "src_row_pitch_dwords offset");
static_assert(offsetof(gm_buf_copy_plane4_push, dst_row_pitch_dwords) == 28u,
              "dst_row_pitch_dwords offset");
static_assert(offsetof(gm_buf_copy_plane4_push, src_slice_pitch_dwords) == 32u,
              "src_slice_pitch_dwords offset");
static_assert(offsetof(gm_buf_copy_plane4_push, dst_slice_pitch_dwords) == 36u,
              "dst_slice_pitch_dwords offset");
static_assert(offsetof(gm_buf_copy_plane4_push, slice_count) == 40u, "slice_count offset");
static_assert(offsetof(gm_buf_copy_plane4_push, flags) == 44u, "flags offset");

nir_shader *gm_nir_meta_build_buf_copy_plane4(const nir_shader_compiler_options *nir_opts,
                                              const struct radeon_info *rad_info,
                                              struct ac_shader_args *out_ac);
gm_aco_compiled_shader gm_meta_compile_buf_copy_plane4(enum radeon_family family,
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

/* ---- Class A & Class B Pure nir_builder Shaders (Zero SPIR-V Even at Build Time) ---- */

enum gm_wmma_gemm_dtype : uint8_t {
   GM_WMMA_DTYPE_FP16 = 0,
   GM_WMMA_DTYPE_BF16 = 1,
   GM_WMMA_DTYPE_INT8 = 2,
   GM_WMMA_DTYPE_UINT8 = 3,
   GM_WMMA_DTYPE_FP8_E4M3 = 4,
   GM_WMMA_DTYPE_FP8_E5M2 = 5,
};

struct gm_mlx_wmma_nir_key {
   gm_wmma_gemm_dtype dtype = GM_WMMA_DTYPE_FP16;
   bool trans_a = false;
   bool trans_b = false;
   bool aligned_64x64x32 = false;
   bool tile_128x128 = false; /* true: 128x128 8-wave double-buffered BDirect fast path (aligned M/N%128, K%BK) */
   bool output_fp32 = false;  /* false: write dtype (FP16/BF16/INT32); true: write FP32 */
   bool has_bias = false;     /* true: add FP32 bias[gn] from slot 4 before activation */
   bool apply_relu = false;   /* true: clamp output >= 0.0f (FP32/FP16/BF16) */
   bool accum_fp16 = false;   /* true: use 16-bit FP16/BF16 WMMA accumulator when !output_fp32/!has_bias/!apply_relu */
};

/*
 * Class A: 1-thread Metal 4 indirect thread-grid -> threadgroup-grid expander.
 * Replaces garnet_mtl4_indirect_spv.h with zero SPIR-V.
 * Canonical NIR slots:
 *   slot 0 (params UBO/SSBO, 32B): { uint64 src_addr; uint64 dst_addr; uint32 local_override[3]; uint32 pad; }
 */
nir_shader *gm_meta_build_mtl4_indirect_threads_nir(const nir_shader_compiler_options *nir_opts);
gm_aco_compiled_shader gm_meta_compile_mtl4_indirect_threads(enum radeon_family family,
                                                             const gm_meta_compile_options &opts = {});

/*
 * Class A: Native argument-summary compaction shader (slot 0 = src args, slot 1 = dst summary,
 * slot 2 = params { uint32 count; uint32 stride_dw; }).
 */
nir_shader *gm_meta_build_arg_summary_nir(const nir_shader_compiler_options *nir_opts);
gm_aco_compiled_shader gm_meta_compile_arg_summary(enum radeon_family family,
                                                   const gm_meta_compile_options &opts = {});

/*
 * Class B (build-time nir_serialize or direct ACO):
 * High-performance GFX12 Wave32 16x16x16 cooperative-matrix 64x64 GEMM
 * (local_size_x = 128 = 4 Wave32 subgroups, bank-conflict-free LDS 40/72 stride).
 * Canonical NIR buffer slots:
 *   slot 0: A buffer, slot 1: B buffer, slot 2: D buffer,
 *   slot 3: 64-byte gm_mlx_wmma_push_t params { m, n, k, lda, ldb, ldd, a_base_el, b_base_el,
 *           d_base_el, batch_stride_a, batch_stride_b, batch_stride_d, tiles_m, tiles_n, pad0, pad1 }.
 */
nir_shader *gm_meta_build_mlx_gemm_wmma_nir(const nir_shader_compiler_options *nir_opts,
                                            const gm_mlx_wmma_nir_key &key);
gm_aco_compiled_shader gm_meta_compile_mlx_gemm_wmma(enum radeon_family family,
                                                     const gm_mlx_wmma_nir_key &key,
                                                     const gm_meta_compile_options &opts = {});

/*
 * Class B: MLFG Wave32 16x16x16 WMMA refinement block (FP16 or FP8) matching
 * src/garnet-fx/shaders/mlfg_wmma_block_{f16,fp8}.comp without SPIR-V.
 * Canonical NIR slots: 0=InFeat, 1=Weights, 2=Bias, 3=OutFeat, 4=WmmaPC (32B).
 */
nir_shader *gm_meta_build_mlfg_wmma_block_nir(const nir_shader_compiler_options *nir_opts,
                                              bool fp8_weights);

/*
 * Class B: Spatial (5x5 edge-stopping) and Temporal denoiser compute shaders for
 * pure-native garnet-fx / MetalFX without SPIR-V.
 * Canonical NIR slots: 0=Params, 1=Color/In, 2=History/Guide, 3=Out (RGBA16F linear buffer).
 */
nir_shader *gm_meta_build_spatial_denoise_nir(const nir_shader_compiler_options *nir_opts);
nir_shader *gm_meta_build_temporal_denoise_nir(const nir_shader_compiler_options *nir_opts);

/*
 * Class B: MPS 1x1 / im2col 2D Convolution Wave32 16x16x16 WMMA kernel (FP16/BF16).
 * Canonical NIR slots: 0=A(Src/im2col), 1=B(Weights), 2=D(Out), 3=Params(64B),
 *                      4=Bias (FP32[N], used when epilogue_mode & 2u).
 * epilogue_mode bits: bit 0 = ReLU clamp (>= 0), bit 1 = add FP32 per-channel bias[gn],
 *                     bit 2 = write FP32 output (else FP16/BF16).
 */
nir_shader *gm_meta_build_mps_conv2d_wmma_nir(const nir_shader_compiler_options *nir_opts,
                                              bool bfloat16,
                                              uint32_t epilogue_mode);

/*
 * Class A: Pure nir_builder GPU Indirect Command Buffer (ICB) PM4 expanders
 * (zero SPIR-V even at build time), matching Garnet's GFX12 ICB ABI:
 *   - "icb_expand_compute": expands NativeIcbComputeSlot (384B) + NativeIcbComputePsoMirror (64B)
 *     into fixed 56-dw GFX12 compute PM4 windows (SET_SH_REG, optional L0 barrier,
 *     DISPATCH_DIRECT with PARTIAL_TG_EN=0, multi-dw NOP for invalid/empty slots, IB chain tail).
 *   - "icb_expand_draw": expands NativeIcbDrawSlot (640B) + NativeIcbRenderPsoMirror (96B)
 *     into fixed 96-dw GFX12 graphics PM4 windows (GS/PS SH regs, UCONFIG prim/index/offset regs,
 *     DRAW_INDEX_AUTO / DRAW_INDEX_2, optional VRS BOP WA, multi-dw NOP, IB chain tail).
 * Canonical NIR slots:
 *   slot 0: NativeIcbRangeParams (128B)
 *   slot 1: optional parent compute/vertex buffer VA table (31 x uint64)
 *   slot 2: optional parent fragment buffer VA table (31 x uint64, draw only)
 */
nir_shader *gm_meta_build_icb_expand_compute_nir(const nir_shader_compiler_options *nir_opts);
gm_aco_compiled_shader gm_meta_compile_icb_expand_compute(enum radeon_family family,
                                                          const gm_meta_compile_options &opts = {});

nir_shader *gm_meta_build_icb_expand_draw_nir(const nir_shader_compiler_options *nir_opts);
gm_aco_compiled_shader gm_meta_compile_icb_expand_draw(enum radeon_family family,
                                                       const gm_meta_compile_options &opts = {});

#endif /* GM_NIR_META_COMPUTE_H */
