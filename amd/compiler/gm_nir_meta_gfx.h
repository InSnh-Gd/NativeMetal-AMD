// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Built-in GFX12 graphics meta shaders constructed directly with Mesa nir_builder
// and compiled through ACO (fullscreen triangle VS, MSAA 2x/4x/8x color resolve,
// and color/depth render-pass clear; zero SPIR-V, zero MSL).

#ifndef GM_NIR_META_GFX_H
#define GM_NIR_META_GFX_H

#include "gm_mesa_gfx_bridge.h"

enum GmMetaResolveOp : uint8_t {
   GM_META_RESOLVE_AVERAGE = 0,
   GM_META_RESOLVE_MIN = 1,
   GM_META_RESOLVE_MAX = 2,
};

struct GmMetaGfxCompileOptions {
   bool flip_y_in_vs = false;
   bool record_asm = true;
   bool record_ir = false;
};

struct GmMetaMsaaResolveOptions {
   uint32_t sample_count = 4; /* 2, 4, or 8 */
   GmMetaResolveOp resolve_op = GM_META_RESOLVE_AVERAGE;
   GmColorAttachmentFormat color_format = GM_COLOR_FMT_BGRA8_UNORM;
   bool flip_y_in_vs = false;
   bool record_asm = true;
   bool record_ir = false;
};

struct GmMetaClearOptions {
   uint8_t color_rt_mask = 0x1; /* bit i => clear MRT i */
   std::array<GmColorAttachmentFormat, kGmGfx12MaxColorTargets> color_formats = {
       GM_COLOR_FMT_BGRA8_UNORM, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE,
       GM_COLOR_FMT_NONE,        GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE,
   };
   bool clear_depth = false;
   bool flip_y_in_vs = false;
   bool record_asm = true;
   bool record_ir = false;
};

/*
 * Fullscreen triangle NGG VS covering NDC [-1, 1] x [-1, 1] with 3 vertices and
 * zero vertex buffer fetches. When export_uv is true, exports float2 UV in VAR0.
 */
GmGfxCompiledPipeline gm_meta_compile_fullscreen_tri_vs(
    enum radeon_family family,
    bool export_uv = false,
    const GmMetaGfxCompileOptions &opts = {});

/*
 * Fullscreen MSAA color resolve pipeline (NGG VS + PS):
 *   - Sample count: 2, 4, or 8
 *   - Resolve op: average, min, or max
 *   - Source MSAA texture descriptor bound at FS Stage Binding Table texture(0)
 *     (slot 32 -> stage_table_va + 1024).
 */
GmGfxCompiledPipeline gm_meta_compile_msaa_resolve(
    enum radeon_family family,
    const GmMetaMsaaResolveOptions &opts = {});

/*
 * Fullscreen color and/or depth clear pipeline (NGG VS + PS):
 *   - Clear parameters bound at FS [[buffer(0)]] (inline User-SGPR s[4:5]):
 *       bytes [0..127]   : float4 clear_color[8]
 *       bytes [128..131] : float  clear_depth
 */
GmGfxCompiledPipeline gm_meta_compile_color_depth_clear(
    enum radeon_family family,
    const GmMetaClearOptions &opts = {});

#endif /* GM_NIR_META_GFX_H */
