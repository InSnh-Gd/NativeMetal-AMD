// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// GFX12 (Navi 44 / Navi 48) graphics compiler bridge:
//   - VS stage: Metal vertex descriptor lowering (dynamic stride, per-vertex /
//     per-instance / stepRate divisor, zero-page bounds), system values, clip-space
//     Y-flip & [0,1] Z semantics, point_size / clip_distance, and NGG primitive +
//     attribute-ring lowering via ac_nir_lower_ngg_nogs (never legacy VS export).
//   - VS -> FS I/O linking: deterministic attribute slot assignment producing
//     exact GFX12 SPI/PA/DB register programming (GmGfxIoLinkInfo).
//   - FS stage: barycentric & varying interpolation, frag_coord, discard/demote,
//     Stage Binding Table + Tier-2 descriptor lowering (K$ coherent), early/late
//     PS lowering, color/depth/dual-source/alpha-to-coverage export, plus ACO
//     VS prolog / PS prolog / PS epilog part compilation.

#ifndef GM_MESA_GFX_BRIDGE_H
#define GM_MESA_GFX_BRIDGE_H

#include "gm_mesa_aco_bridge.h"
#include "gm_ngg_cull_state.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

/* Stage Binding Table extension offsets for graphics stages (relative to stage_table_va):
 *   [0..255]     : 32 x 8B buffer VAs ([[buffer(0..30)]], slot 31 = Stage Table self)
 *   [256..431]   : stage metadata (shared with compute; [412] = tier2_heap_count)
 *   [512..1023]  : 32 x 4B buffer byte lengths (slot * 4; 0 = unbound -> zero-page guard)
 *   [1024..5119] : 128 x 32B T# / V# image descriptors (tex slot = 32 + idx)
 *   [5120..5631] : 32 x 16B S# sampler descriptors (direct 160..175, inline 176..191)
 *   [5632..5759] : 32 x 4B dynamic vertex buffer strides (buffer_index * 4)
 *   [6144..]     : extended / Tier-1 argument buffer descriptors
 */
static constexpr uint32_t kGmStageTableNggcSettingsOffset = 432u;
static constexpr uint32_t kGmStageTableNggcViewportOffset = 448u;
static constexpr uint32_t kGmStageTableAmplificationIdOffset = 464u;
static constexpr uint32_t kGmStageTableVertexStrideBase = 5632u;
/* Unified ring_offsets_bo_ V# descriptor byte offsets (16B each; zero collision across all 6 rings):
 *   +0  : NGG attribute ring
 *   +16 : Task draw ring
 *   +32 : Task payload ring
 *   +48 : Mesh scratch ring
 *   +64 : Tessellation factor ring
 *   +80 : Tessellation offchip ring
 */
static constexpr uint32_t kGmRingOffTessFactorDesc = 64u;
static constexpr uint32_t kGmRingOffTessOffchipDesc = 80u;
static constexpr uint32_t kGmNggcCullFaceNegativeDet = 1u << 0;
static constexpr uint32_t kGmNggcCullFacePositiveDet = 1u << 1;
static constexpr uint32_t kGmNggcSmallPrimitives = 1u << 2;
static_assert(kGmNggcCullFaceNegativeDet == 1u && kGmNggcCullFacePositiveDet == 2u &&
                  kGmNggcSmallPrimitives == 4u,
              "gm_ngg_cull_state.h writes these bits");
static constexpr uint32_t kGmGfx12MaxVsInlineBuffers = 4u;
static constexpr uint32_t kGmGfx12MaxFsInlineBuffers = 5u;
static constexpr uint32_t kGmGfx12MaxColorTargets = 8u;
static constexpr uint32_t kGmGfx12MaxVertexAttribs = 32u;
static constexpr uint32_t kGmGfx12MaxVertexBuffers = 32u;
static constexpr uint32_t kGmGfx12MaxPsInputs = 32u;

enum GmVertexStepFunction : uint8_t {
   GM_VERTEX_STEP_CONSTANT = 0,
   GM_VERTEX_STEP_PER_VERTEX = 1,
   GM_VERTEX_STEP_PER_INSTANCE = 2,
   GM_VERTEX_STEP_PER_PATCH = 3,
   GM_VERTEX_STEP_PER_PATCH_CONTROL_POINT = 4,
};

enum GmVertexFormat : uint8_t {
   GM_VTX_FMT_INVALID = 0,
   GM_VTX_FMT_FLOAT = 1,
   GM_VTX_FMT_FLOAT2 = 2,
   GM_VTX_FMT_FLOAT3 = 3,
   GM_VTX_FMT_FLOAT4 = 4,
   GM_VTX_FMT_HALF2 = 5,
   GM_VTX_FMT_HALF4 = 6,
   GM_VTX_FMT_UCHAR4 = 7,
   GM_VTX_FMT_UCHAR4_NORM = 8,
   GM_VTX_FMT_CHAR4 = 9,
   GM_VTX_FMT_CHAR4_NORM = 10,
   GM_VTX_FMT_USHORT2 = 11,
   GM_VTX_FMT_USHORT2_NORM = 12,
   GM_VTX_FMT_USHORT4 = 13,
   GM_VTX_FMT_USHORT4_NORM = 14,
   GM_VTX_FMT_SHORT2 = 15,
   GM_VTX_FMT_SHORT2_NORM = 16,
   GM_VTX_FMT_SHORT4 = 17,
   GM_VTX_FMT_SHORT4_NORM = 18,
   GM_VTX_FMT_UINT = 19,
   GM_VTX_FMT_UINT2 = 20,
   GM_VTX_FMT_UINT3 = 21,
   GM_VTX_FMT_UINT4 = 22,
   GM_VTX_FMT_INT = 23,
   GM_VTX_FMT_INT2 = 24,
   GM_VTX_FMT_INT3 = 25,
   GM_VTX_FMT_INT4 = 26,
   GM_VTX_FMT_UINT1010102_NORM = 27,
   GM_VTX_FMT_INT1010102_NORM = 28,
   GM_VTX_FMT_BGRA8_NORM = 29,
   GM_VTX_FMT_UCHAR2 = 30,
   GM_VTX_FMT_UCHAR3 = 31,
   GM_VTX_FMT_CHAR2 = 32,
   GM_VTX_FMT_CHAR3 = 33,
   GM_VTX_FMT_UCHAR2_NORM = 34,
   GM_VTX_FMT_UCHAR3_NORM = 35,
   GM_VTX_FMT_CHAR2_NORM = 36,
   GM_VTX_FMT_CHAR3_NORM = 37,
   GM_VTX_FMT_USHORT3 = 38,
   GM_VTX_FMT_SHORT3 = 39,
   GM_VTX_FMT_USHORT3_NORM = 40,
   GM_VTX_FMT_SHORT3_NORM = 41,
   GM_VTX_FMT_HALF3 = 42,
   GM_VTX_FMT_UCHAR = 43,
   GM_VTX_FMT_CHAR = 44,
   GM_VTX_FMT_UCHAR_NORM = 45,
   GM_VTX_FMT_CHAR_NORM = 46,
   GM_VTX_FMT_USHORT = 47,
   GM_VTX_FMT_SHORT = 48,
   GM_VTX_FMT_USHORT_NORM = 49,
   GM_VTX_FMT_SHORT_NORM = 50,
   GM_VTX_FMT_HALF = 51,
   GM_VTX_FMT_FLOATRG11B10 = 52,
   GM_VTX_FMT_FLOATRGB9E5 = 53,
};

enum GmColorAttachmentFormat : uint8_t {
   GM_COLOR_FMT_NONE = 0,
   GM_COLOR_FMT_BGRA8_UNORM = 1,
   GM_COLOR_FMT_RGBA8_UNORM = 2,
   GM_COLOR_FMT_RGB10A2_UNORM = 3,
   GM_COLOR_FMT_RGBA16_FLOAT = 4,
   GM_COLOR_FMT_RGBA32_FLOAT = 5,
   GM_COLOR_FMT_R32_FLOAT = 6,
   GM_COLOR_FMT_RG32_FLOAT = 7,
   GM_COLOR_FMT_RGBA8_UINT = 8,
   GM_COLOR_FMT_RGBA8_SINT = 9,
   GM_COLOR_FMT_RGBA16_UINT = 10,
   GM_COLOR_FMT_RGBA16_SINT = 11,
   GM_COLOR_FMT_RGBA32_UINT = 12,
   GM_COLOR_FMT_RGBA32_SINT = 13,
   GM_COLOR_FMT_A8_UNORM = 14,
};

struct GmVertexBufferLayout {
   uint32_t stride = 0;
   bool dynamic_stride = false;
   GmVertexStepFunction step_function = GM_VERTEX_STEP_PER_VERTEX;
   uint32_t step_rate = 1;
};

struct GmVertexAttribute {
   uint32_t attribute_index = 0; /* Metal [[attribute(N)]] */
   uint32_t buffer_index = 0;    /* Metal [[buffer(B)]] */
   uint32_t offset = 0;          /* Byte offset within vertex stride */
   GmVertexFormat format = GM_VTX_FMT_INVALID;
};

struct GmVertexDescriptor {
   std::array<GmVertexBufferLayout, kGmGfx12MaxVertexBuffers> layouts = {};
   std::vector<GmVertexAttribute> attributes;
};

/*
 * GFX12 NGG Vertex Shader SGPR/VGPR ABI (AC_HW_NEXT_GEN_GEOMETRY_SHADER):
 *   Hardware system SGPRs s[0..7]:
 *     s[0:1] : ring_offsets (64-bit VA; offset 0 holds 16B SQ_BUF_RSRC Attribute Ring V#)
 *     s[2]   : gs_tg_info ([0:11] ordered_id, [12:20] num_verts, [22:30] num_prims)
 *     s[3]   : merged_wave_info ([0:7] es_threads, [8:15] gs_threads, [16:23] gs_wave_id)
 *     s[4]   : tess_offchip_offset
 *     s[5]   : gs_attr_offset (attribute ring offset in 512B increments)
 *     s[6:7] : reserved merged NGG system SGPRs
 *   User-Data SGPRs starting at SPI_SHADER_USER_DATA_GS_0 (s[8..23], max 16 User SGPRs):
 *     s[8:9]   (UD 0..1) : stage_table_va (64-bit VS Stage Binding Table GPU VA)
 *     s[10:11] (UD 2..3) : tier2_heap_va (48-bit VA + packed 16-bit heap count)
 *     s[12]    (UD 4)    : base_vertex (first_vertex)
 *     s[13]    (UD 5)    : start_instance (base_instance)
 *     s[14]    (UD 6)    : draw_id
 *     s[15]    (UD 7)    : ngg_state (bit 0: provoking_vtx_last)
 *     s[16:23] (UD 8..15): up to 4 inline 64-bit buffer VAs for hot VS slots 0..3
 *   Hardware system VGPRs:
 *     v[0] : gs_vtx_offset[0] (packed GFX12 NGG passthrough prim indices + edgeflags)
 *     v[1] : gs_prim_id
 *     v[2] : gs_vtx_offset[1]
 *     v[3] : vertex_id (zero-based)
 *     v[4] : instance_id (zero-based)
 */
struct gm_gfx12_vs_args {
   struct ac_shader_args ac = {};
   struct ac_arg stage_table_va = {};
   struct ac_arg tier2_heap_va = {};
   struct ac_arg ngg_state = {};
   struct ac_arg inline_buffer_vas[kGmGfx12MaxVsInlineBuffers] = {};
   uint32_t inline_buffer_mask = 0;
   uint8_t inline_buffer_slots[kGmGfx12MaxVsInlineBuffers] = {0xFF, 0xFF, 0xFF, 0xFF};
   uint8_t num_inline_buffers = 0;
   uint8_t num_user_sgprs = 0;
   bool uses_stage_table = false;
   bool uses_tier2_heap = false;
};

/*
 * GFX12 Pixel Shader SGPR/VGPR ABI (AC_HW_PIXEL_SHADER):
 *   User-Data SGPRs starting at SPI_SHADER_USER_DATA_PS_0 (s[0..15], max 16 User SGPRs):
 *     s[0:1]   (UD 0..1)  : stage_table_va (64-bit FS Stage Binding Table GPU VA)
 *     s[2:3]   (UD 2..3)  : tier2_heap_va (48-bit VA + packed 16-bit heap count)
 *     s[4:13]  (UD 4..13) : up to 5 inline 64-bit buffer VAs for hot FS slots 0..4
 *     s[14]    (UD 14)    : optional epilog_pc (only when has_epilog == true)
 *   Hardware system SGPRs (immediately following user SGPRs):
 *     prim_mask (1 SGPR, always present; m0 register value + bit 31 bc_optimize)
 *     load_provoking_vtx (1 SGPR, present only when FS uses [[barycentric_coord]])
 *   Hardware VGPRs:
 *     Compact silicon-ordered PS inputs controlled by SPI_PS_INPUT_ENA/ADDR.
 */
struct gm_gfx12_fs_args {
   struct ac_shader_args ac = {};
   struct ac_arg stage_table_va = {};
   struct ac_arg tier2_heap_va = {};
   struct ac_arg epilog_pc = {};
   struct ac_arg inline_buffer_vas[kGmGfx12MaxFsInlineBuffers] = {};
   uint32_t inline_buffer_mask = 0;
   uint8_t inline_buffer_slots[kGmGfx12MaxFsInlineBuffers] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
   uint8_t num_inline_buffers = 0;
   uint8_t num_user_sgprs = 0;
   bool uses_stage_table = false;
   bool uses_tier2_heap = false;
   bool uses_load_provoking_vtx = false;
};

/*
 * Deterministic VS -> FS I/O linking and GFX12 SPI/PA/DB register payload.
 * Register bitfields match GFX12 silicon definitions (amdgfxregs.h >= gfx12):
 *   - spi_vs_out_config     : R_00B0C4_SPI_SHADER_GS_OUT_CONFIG_PS / R_00B2C4_SPI_SHADER_GS_OUT_CONFIG_PS_GS
 *   - spi_ps_input_ena      : R_02865C_SPI_PS_INPUT_ENA
 *   - spi_ps_input_addr     : R_028660_SPI_PS_INPUT_ADDR
 *   - spi_ps_in_control     : R_028640_SPI_PS_IN_CONTROL
 *   - spi_interp_control_0  : R_028644_SPI_INTERP_CONTROL_0
 *   - spi_shader_pos_format : R_02864C_SPI_SHADER_POS_FORMAT
 *   - spi_shader_z_format   : R_028650_SPI_SHADER_Z_FORMAT
 *   - spi_shader_col_format : one R_028654_SPI_SHADER_COL_FORMAT nibble per attachment, zero for
 *     attachments the shader leaves unwritten; exports are packed, so drop the zero nibbles on emit
 *   - pa_cl_vs_out_cntl     : R_028818_PA_CL_VS_OUT_CNTL
 *   - db_shader_control     : R_02806C_DB_SHADER_CONTROL
 *   - ps_input_map[0..31]   : R_028664_SPI_PS_INPUT_CNTL_0..31
 */
struct GmGfxIoLinkInfo {
   uint32_t spi_vs_out_config = 0;
   uint32_t spi_ps_input_ena = 0;
   uint32_t spi_ps_input_addr = 0;
   uint32_t spi_ps_in_control = 0;
   uint32_t spi_interp_control_0 = 0;
   uint32_t spi_shader_idx_format = 1; /* 1COMP; 2COMP when a mesh writes layer/viewport per primitive */
   uint32_t spi_shader_pos_format = 0;
   uint32_t spi_shader_z_format = 0;
   uint32_t spi_shader_col_format = 0;
   uint32_t cb_shader_mask = 0;
   uint32_t pa_cl_vs_out_cntl = 0;
   uint32_t db_shader_control = 0;

   uint32_t vs_out_count = 0; /* attribute ring slots per vertex/primitive, including the reserved one */
   uint32_t num_ps_inputs = 0;
   uint32_t ps_input_map[kGmGfx12MaxPsInputs] = {};
   uint8_t vs_output_param_offset[NUM_TOTAL_VARYING_SLOTS] = {};

   uint32_t ngg_lds_vertex_size = 0;
   uint8_t ngg_lds_scratch_size = 0;
   uint32_t ngg_max_workgroup_size = 128;
   uint32_t vs_attr_ring_stride_bytes = 16;

   uint8_t clip_dist_mask = 0;
   bool vs_writes_point_size = false;
   bool vs_writes_layer = false;
   bool vs_writes_viewport = false;
   bool vs_exports_prim_id = false;
   bool metal_dx_clip_space_z = true;
   bool metal_y_flip_viewport = true;

   bool fs_uses_point_coord = false;
   bool fs_uses_front_face = false;
   bool fs_uses_sample_id = false;
   bool fs_uses_sample_mask_in = false;
   bool fs_uses_barycentric_coord = false;
   bool fs_uses_load_provoking_vtx = false;
   bool fs_uses_discard = false;
   bool fs_writes_depth = false;
   bool fs_writes_stencil = false;
   bool fs_writes_sample_mask = false;
   bool fs_early_z = false;
   bool fs_writes_memory = false;
   bool fs_ordered = false;            /* raster order groups: overlapping fragments run in order */
   bool fs_ordered_per_sample = false; /* the order holds per sample instead of per pixel */
   bool fs_dual_src_blend = false;
   bool fs_alpha_to_coverage = false;

   bool link_opt_varyings_applied = false;
   bool ngg_culling_enabled = false;
   /* Subgroup limits of a culling pipeline, for GE_CNTL and GE_MAX_OUTPUT_PER_SUBGROUP. */
   uint32_t ngg_max_esverts = 0;
   uint32_t ngg_max_gsprims = 0;
   uint32_t ngg_max_out_verts = 0;
   uint32_t pre_link_vs_output_stores = 0;
   uint32_t post_link_vs_output_stores = 0;
};

struct GmGfxCompileOptions {
   enum radeon_family family = CHIP_GFX1200;
   GmVertexDescriptor vertex_descriptor = {};
   std::array<GmColorAttachmentFormat, kGmGfx12MaxColorTargets> color_formats = {
       GM_COLOR_FMT_BGRA8_UNORM, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE,
       GM_COLOR_FMT_NONE,        GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE,
   };
   uint8_t color_write_masks[kGmGfx12MaxColorTargets] = {
       0xF, 0xF, 0xF, 0xF, 0xF, 0xF, 0xF, 0xF,
   };
   uint32_t num_vertices_per_primitive = 3; /* 1=point, 2=line, 3=triangle */
   uint32_t raster_sample_count = 1;
   bool sample_shading = false;
   bool dual_src_blend = false;
   bool alpha_to_coverage = false;
   bool alpha_to_one = false;
   bool flip_y_in_vs = false; /* false => viewport handles Metal Y-flip (default) */
   bool enable_inline_buffer_sgprs = true;
   bool enable_link_opt_varyings = true; /* Kill-switch: GARNET_LINK_OPT_VARYINGS=0 */
   bool enable_ngg_culling = false;      /* The caller fills the stage table cull settings; GARNET_NGGC=0 overrides */
   bool enable_rt_lowering = true;       /* Lower ray_query (rq_*) in VS/FS stages */
   gm_gfx12_rt_lower_options rt_opts = {};
   bool fs_has_epilog = false;
   bool vs_wave32 = false; /* GFX12 default Wave64 unless forced Wave32 */
   bool fs_wave32 = false; /* GFX12 default Wave64 unless simdgroup=32 or forced */
   bool vs_requires_simdgroup_32 = false;
   bool fs_requires_simdgroup_32 = false;
   uint32_t tier2_desc_heap_count = 0;
   bool record_asm = true;
   bool record_ir = false;
};

struct GmGfxCompiledPipeline {
   gm_aco_compiled_shader vs;
   gm_aco_compiled_shader fs;
   gm_aco_compiled_shader fs_epilog;
   GmGfxIoLinkInfo io_link;
   bool ok = false;
   std::string error;
};

/* Map a Metal color attachment format to GFX12 SPI_SHADER_COL_FORMAT nibble (0..9). */
uint32_t gm_gfx12_spi_col_format_for(GmColorAttachmentFormat fmt, bool alpha_to_coverage_rt0 = false);

/* Run Mesa 27 link-time nir_opt_varyings + dead-variable/algebraic/DCE cleanup
 * between a pre-raster producer (VS/MS/TES) and consumer (FS). */
bool gm_mesa_opt_link_varyings_gfx12(nir_shader *producer_nir,
                                     nir_shader *consumer_nir,
                                     bool enable_opt = true,
                                     uint32_t *out_pre_stores = nullptr,
                                     uint32_t *out_post_stores = nullptr);

/* Compute deterministic VS -> FS I/O linking and GFX12 SPI/PA/DB register values. */
bool gm_mesa_link_graphics_io_gfx12(nir_shader *vs_nir,
                                    nir_shader *fs_nir,
                                    const GmGfxCompileOptions &opts,
                                    GmGfxIoLinkInfo *out_link,
                                    std::string *out_err = nullptr);

/*
 * Compile a linked VS + FS NIR shader pair to GFX1200 / GFX1201 machine code via ACO.
 * Both vs_nir and fs_nir are mutated in place (caller retains ownership for ralloc_free).
 * fs_nir may be nullptr for depth-only / rasterizer-discard vertex pipelines.
 */
GmGfxCompiledPipeline gm_mesa_compile_graphics_gfx12(nir_shader *vs_nir,
                                                     nir_shader *fs_nir,
                                                     const struct radeon_info *rad_info,
                                                     const GmGfxCompileOptions &opts);

/* Compile a standalone GFX12 NGG vertex-fetch prolog via aco_compile_vs_prolog(). */
struct GmVsPrologOptions {
   enum radeon_family family = CHIP_GFX1200;
   GmVertexDescriptor vertex_descriptor = {};
   unsigned wave_size = 64;
   bool record_asm = true;
   bool record_ir = false;
};
gm_aco_compiled_shader gm_mesa_compile_vs_prolog_gfx12(const struct radeon_info *rad_info,
                                                       const GmVsPrologOptions &opts);

/* Compile a standalone GFX12 fragment export epilog via aco_compile_ps_epilog(). */
struct GmPsEpilogOptions {
   enum radeon_family family = CHIP_GFX1200;
   std::array<GmColorAttachmentFormat, kGmGfx12MaxColorTargets> color_formats = {
       GM_COLOR_FMT_BGRA8_UNORM, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE,
       GM_COLOR_FMT_NONE,        GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE,
   };
   uint8_t colors_written_mask = 0x1; /* bit i => MRT i written (4 components) */
   bool dual_src_blend = false;
   bool alpha_to_coverage = false;
   bool alpha_to_one = false;
   bool writes_depth = false;
   bool writes_stencil = false;
   bool writes_sample_mask = false;
   unsigned wave_size = 64;
   bool record_asm = true;
   bool record_ir = false;
};
gm_aco_compiled_shader gm_mesa_compile_ps_epilog_gfx12(const struct radeon_info *rad_info,
                                                       const GmPsEpilogOptions &opts);

/* Compile a standalone GFX12 fragment prolog via aco_compile_ps_prolog(). */
struct GmPsPrologOptions {
   enum radeon_family family = CHIP_GFX1200;
   bool bc_optimize_for_persp = false;
   bool bc_optimize_for_linear = false;
   bool force_persp_sample_interp = false;
   bool force_linear_sample_interp = false;
   bool force_persp_center_interp = false;
   bool force_linear_center_interp = false;
   bool uses_persp_centroid = false;
   bool uses_linear_centroid = false;
   uint32_t spi_ps_input_ena = 0x2; /* PERSP_CENTER_ENA */
   uint32_t spi_ps_input_addr = 0x2;
   unsigned wave_size = 64;
   bool record_asm = true;
   bool record_ir = false;
};
gm_aco_compiled_shader gm_mesa_compile_ps_prolog_gfx12(const struct radeon_info *rad_info,
                                                       const GmPsPrologOptions &opts);

/* ---- GFX12 Task / Mesh (NGG MS) & Post-Tessellation Vertex (NGG TES) Compilation ---- */

static constexpr uint32_t kGmGfx12HardwareMaxMeshVertices = 256u;
static constexpr uint32_t kGmGfx12HardwareMaxMeshPrimitives = 256u;

struct GmTaskCompileOptions {
   enum radeon_family family = CHIP_GFX1200;
   bool requires_simdgroup_32 = false;
   bool enable_inline_buffer_sgprs = true;
   uint32_t tier2_desc_heap_count = 0;
   bool record_asm = true;
   bool record_ir = false;
};

struct GmMeshCompileOptions {
   enum radeon_family family = CHIP_GFX1200;
   bool has_task_shader = false;
   std::array<GmColorAttachmentFormat, kGmGfx12MaxColorTargets> color_formats = {
       GM_COLOR_FMT_BGRA8_UNORM, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE,
       GM_COLOR_FMT_NONE,        GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE,
   };
   uint8_t color_write_masks[kGmGfx12MaxColorTargets] = {
       0xF, 0xF, 0xF, 0xF, 0xF, 0xF, 0xF, 0xF,
   };
   uint32_t raster_sample_count = 1;
   bool sample_shading = false;
   bool alpha_to_coverage = false;
   bool alpha_to_one = false;
   bool enable_inline_buffer_sgprs = true;
   bool enable_link_opt_varyings = true; /* Kill-switch: GARNET_LINK_OPT_VARYINGS=0 */
   bool ms_wave32 = false;
   bool fs_wave32 = false;
   bool ms_requires_simdgroup_32 = false;
   bool fs_requires_simdgroup_32 = false;
   uint32_t tier2_desc_heap_count = 0;
   bool record_asm = true;
   bool record_ir = false;
};

struct GmMeshCompiledPipeline {
   gm_aco_compiled_shader mesh;
   gm_aco_compiled_shader fs;
   GmGfxIoLinkInfo io_link;
   bool needs_scratch_ring = false;
   uint32_t hw_workgroup_size = 0;
   bool ok = false;
   std::string error;
};

struct GmTessCompileOptions {
   enum radeon_family family = CHIP_GFX1200;
   uint32_t num_tess_patches = 32;
   uint32_t patch_control_points = 3;
   uint32_t num_vertices_per_primitive = 3;
   std::array<GmColorAttachmentFormat, kGmGfx12MaxColorTargets> color_formats = {
       GM_COLOR_FMT_BGRA8_UNORM, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE,
       GM_COLOR_FMT_NONE,        GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE, GM_COLOR_FMT_NONE,
   };
   uint8_t color_write_masks[kGmGfx12MaxColorTargets] = {
       0xF, 0xF, 0xF, 0xF, 0xF, 0xF, 0xF, 0xF,
   };
   uint32_t raster_sample_count = 1;
   bool sample_shading = false;
   bool alpha_to_coverage = false;
   bool alpha_to_one = false;
   bool enable_inline_buffer_sgprs = true;
   bool enable_link_opt_varyings = true; /* Kill-switch: GARNET_LINK_OPT_VARYINGS=0 */
   bool enable_ngg_culling = false;      /* Opt-in: GARNET_NGGC=1 (default false on GFX12) */
   bool tes_wave32 = false;
   bool fs_wave32 = false;
   bool tes_requires_simdgroup_32 = false;
   bool fs_requires_simdgroup_32 = false;
   uint32_t tier2_desc_heap_count = 0;
   bool record_asm = true;
   bool record_ir = false;
};

/*
 * Compile a Metal Object shader (MESA_SHADER_TASK) to GFX12 ACE compute ISA via
 * ac_nir_lower_task_outputs_to_mem + ACO.
 */
gm_aco_compiled_shader gm_mesa_compile_task_gfx12(nir_shader *task_nir,
                                                  const struct radeon_info *rad_info,
                                                  const GmTaskCompileOptions &opts);

/*
 * Compile a Metal Mesh shader (MESA_SHADER_MESH) (+ optional paired FS) to GFX12 NGG MS
 * ISA via ac_nir_lower_mesh_inputs_to_mem + ac_nir_lower_ngg_mesh + ACO (wgp_mode = false).
 * Strictly enforces GFX12 hardware limits (<= 256 vertices, <= 256 primitives per pass).
 */
GmMeshCompiledPipeline gm_mesa_compile_mesh_gfx12(nir_shader *mesh_nir,
                                                  nir_shader *fs_nir,
                                                  const struct radeon_info *rad_info,
                                                  const GmMeshCompileOptions &opts);

/*
 * GFX12 merged LS+HS (MESA_SHADER_TESS_CTRL) ABI:
 *
 * System SGPRs (s[0..5], hardware-populated on GFX12):
 *   s0: ac.tess_offchip_offset (per-WG offchip ring byte offset)
 *   s1: ac.merged_wave_info    ([15:8] = HS thread count, [7:0] = LS thread count)
 *   s2: ac.tcs_factor_offset   (per-WG tess factor ring byte offset)
 *   s3: ac.tcs_wave_id         ([2:0] = subgroup ID within WG, GFX11+)
 *   s4: reserved (null)
 *   s5: reserved (null)
 *
 * User-Data SGPRs (SPI_SHADER_USER_DATA_HS_0..10 = 0x00B430..0x00B458, s[6..16]):
 *   HS_0..1  (s[6:7]):   ring_offsets (u64 VA: caller passes ring_offsets_bo_ + kGmRingOffTessFactorDesc (64u);
 *                                      +0 = TF ring 16B V# (+64u), +16 = offchip ring 16B V# (+80u))
 *   HS_2..3  (s[8:9]):   tess_factor_va (u64 VA: MTL{Triangle,Quad}TessellationFactorsHalf base)
 *   HS_4..5  (s[10:11]): patch_index_va (u64 VA: patchIndexBuffer base when has_patch_index_buf, else 0)
 *   HS_6     (s12):      tess_factor_instance_stride (u32: per-instance byte stride; 0 when !factor_per_instance)
 *   HS_7     (s13):      tess_factor_scale_bits (u32: IEEE-754 float32 bit pattern of tessFactorScale)
 *   HS_8     (s14):      tcs_offchip_layout (u32: matches TES ac.tcs_offchip_layout)
 *   HS_9     (s15):      patch_base (u32: patchStart added to tcs_patch_id)
 *   HS_10    (s16):      factor_stride_bytes (u32: per-patch byte stride: 0=Constant/PerInstance, 8=Tri, 12=Quad)
 */
struct GmTessCtrlUserSgprLayout {
   static constexpr uint32_t kNumSystemSgprs = 6u;
   static constexpr uint32_t kRingOffsets = 0u;              /* HS_0..1 (2 SGPRs, u64) */
   static constexpr uint32_t kTessFactorVa = 2u;             /* HS_2..3 (2 SGPRs, u64) */
   static constexpr uint32_t kPatchIndexVa = 4u;             /* HS_4..5 (2 SGPRs, u64) */
   static constexpr uint32_t kTessFactorInstanceStride = 6u; /* HS_6    (1 SGPR,  u32) */
   static constexpr uint32_t kTessFactorScaleBits = 7u;      /* HS_7    (1 SGPR,  u32) */
   static constexpr uint32_t kTcsOffchipLayout = 8u;         /* HS_8    (1 SGPR,  u32) */
   static constexpr uint32_t kPatchBase = 9u;                /* HS_9    (1 SGPR,  u32) */
   static constexpr uint32_t kFactorStrideBytes = 10u;       /* HS_10   (1 SGPR,  u32) */
   static constexpr uint32_t kBaseVertexSink = 11u;          /* HS_11   (CP write on indirect draws; unused) */
   static constexpr uint32_t kBaseInstance = 12u;            /* HS_12   (1 SGPR,  u32) */
   static constexpr uint32_t kFetchTableVa = 13u;            /* HS_13..14 (2 SGPRs, u64) */
   static constexpr uint32_t kNumUserSgprs = 15u;            /* HS_0..HS_14 */
};

/*
 * Per-draw table the hull shader reads control points and per-patch data from:
 * bytes 0..7 hold the control point index buffer VA, then one 16 byte entry per
 * vertex buffer binding at 16 + binding * 16: u64 VA, u32 length, u32 stride.
 */
inline constexpr uint32_t kGmTessFetchTableBytes = 16u + kGmGfx12MaxVertexBuffers * 16u;

/* Tessellation patches per group so that the patch data fits one off-chip block. */
inline constexpr uint32_t gm_tess_patches_per_offchip_block(uint32_t patches,
                                                            uint32_t control_points,
                                                            uint32_t per_vertex_slots,
                                                            uint32_t per_patch_slots,
                                                            uint32_t block_bytes)
{
   while (patches &&
          per_vertex_slots * ((patches * control_points * 16u + 255u) & ~255u) +
              per_patch_slots * ((patches * 16u + 255u) & ~255u) > block_bytes)
      --patches;
   return patches;
}

struct GmTessCtrlPassthroughOptions {
   uint32_t patch_type = 1u;              /* 1 = Tri (8B half factors), 2 = Quad (12B half factors) */
   uint32_t control_point_count = 1u;     /* 1..32 */
   uint32_t tcs_num_patches = 1u;         /* patches per threadgroup */
   uint32_t max_tess_factor = 64u;        /* 1..64 */
   bool     factor_per_instance = false;  /* true if MTLTessellationFactorStepFunctionPerInstance / PerPatchAndPerInstance */
   bool     has_patch_index_buf = false;  /* true if indirect patchIndexBuffer is bound */
   uint8_t  patch_index_bytes = 2u;       /* 2 (UInt16) or 4 (UInt32) when has_patch_index_buf */
   bool     record_asm = true;
   bool     record_ir = false;
   /* Attributes the post-tessellation vertex function reads, by [[attribute(n)]]:
    * per control point (patch_control_point<T>) and per patch. The hull shader
    * fetches them through the vertex descriptor and hands them on. */
   const GmVertexDescriptor *vertex_descriptor = nullptr;
   uint32_t per_vertex_mask = 0u;
   uint32_t per_patch_mask = 0u;
   uint8_t  control_point_index_bytes = 0u; /* 0, 2 or 4 */
   /* The per-patch slot gm_mesa_lower_tes_instance_id() returned, or -1. */
   int      instance_id_patch_slot = -1;
};

/*
 * The tessellator hands a post-tessellation vertex shader no instance id. Rewrite
 * [[instance_id]] and [[base_instance]] to read a per-patch value that the hull
 * shader writes, in the first patch slot above the shader's own. Returns that slot,
 * -1 if the shader reads neither, -2 if no slot is free. Call before compiling.
 */
int gm_mesa_lower_tes_instance_id(nir_shader *tes_nir);

/*
 * Compile a pure nir_builder GFX12 merged LS+HS (MESA_SHADER_TESS_CTRL) passthrough
 * Hull Shader that reads Metal half-precision tessellation factors from tess_factor_va,
 * scales and clamps them to [0, max_tess_factor], and writes the GFX12 TF ring via
 * ac_nir_lower_hs_outputs_to_mem + ACO (Wave32, wgp_mode = false).
 */
gm_aco_compiled_shader gm_mesa_compile_tess_ctrl_passthrough_gfx12(
    const struct radeon_info *rad_info,
    const GmTessCtrlPassthroughOptions &opts);

/*
 * Compile a Metal Post-Tessellation Vertex shader (MESA_SHADER_TESS_EVAL) (+ optional FS)
 * to GFX12 NGG TES ISA via ac_nir_lower_tes_inputs_to_mem + ac_nir_lower_ngg_nogs + ACO
 * (wgp_mode = false).
 */
GmGfxCompiledPipeline gm_mesa_compile_tess_eval_gfx12(nir_shader *tes_nir,
                                                      nir_shader *fs_nir,
                                                      const struct radeon_info *rad_info,
                                                      const GmTessCompileOptions &opts);

struct GmOcclusionResolveOptions {
   uint32_t rb_count = 0u;    /* 0 -> auto (8 on GFX1200, 16 on GFX1201); valid [1, 32] */
   bool boolean_mode = false; /* true: write (sum != 0) ? 1ULL : 0ULL; false: exact 64-bit sum */
   bool record_asm = true;
   bool record_ir = false;
};

/*
 * Pure nir_builder compute meta-shader resolving per-RB 16B ZPASS_DONE
 * [begin_u64, end_u64] pairs into Metal visibilityResultBuffer slots:
 *   slot 0 (SSBO ro): per-RB ZPASS_DONE raw buffer (16B per RB per query)
 *   slot 1 (SSBO wo): destination visibilityResultBuffer (8B per query)
 *   slot 2 (UBO  ro): { uint32 query_count, uint32 dst_base_qword, uint32 src_base_qword, uint32 reserved }
 */
gm_aco_compiled_shader gm_nir_meta_occlusion_resolve_gfx12(
    enum radeon_family family,
    const GmOcclusionResolveOptions &opts = {});

/*
 * Pure nir_builder compute meta-shader transposing Metal instance descriptors
 * (Default min stride 64B / UserID min stride 68B) into 64B GFX12/RADV
 * Bvh8VkInstance records (bit-for-bit identical to pack_metal_instances_to_vk):
 *   slot 0 (SSBO ro): Metal MTLAccelerationStructure{,UserID}InstanceDescriptor[]
 *   slot 1 (SSBO wo): 64B row-major Bvh8VkInstance[]
 *                     (+0..47 mat3x4, +48 id|mask, +52 sbt|flags, +56..63 blas_va)
 *   slot 2 (SSBO ro): uint64_t blas_va_table[] (writes 0ull when index >= blas_count)
 *   slot 3 (UBO  ro, 32B): GmRtInstanceTransposeParams
 * workgroup_size = (64, 1, 1), 0 LDS, 0 scratch.
 */
struct GmRtInstanceTransposeParams {
   uint32_t instance_count = 0u;
   uint32_t src_stride = 64u;
   uint32_t desc_type = 0u;        /* 0 = Default (min stride 64), 1 = UserID (min stride 68) */
   uint32_t blas_count = 0u;
   uint64_t src_byte_offset = 0ull;
   uint32_t reserved0 = 0u;
   uint32_t reserved1 = 0u;
};
static_assert(sizeof(GmRtInstanceTransposeParams) == 32u,
              "GmRtInstanceTransposeParams must be exactly 32 bytes");

gm_aco_compiled_shader gm_nir_meta_rt_instance_transpose_gfx12(
    enum radeon_family family,
    bool record_asm = true,
    bool record_ir = false);

#endif /* GM_MESA_GFX_BRIDGE_H */
