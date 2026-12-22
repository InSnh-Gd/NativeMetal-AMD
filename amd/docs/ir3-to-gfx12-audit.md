# IR3/Adreno Implicit Assumption Audit & CFG Structurizer Assessment

> **Audit Target**: `UniXNU/NativeMetal` pinned at commit `677cdbbbf86035ee912ffb716b95d8339c5664fe` (`cpp/air-to-nir/`)
> **Target Backend**: Garnet NativeMetal-AMD GFX12 (`ac_nir_set_options()` + `libnir` + `libamd_common` + `libaco`; Navi 44 / GFX1200 verified offline and against live RX 9060 XT RADV oracle; **Navi 48 / GFX1201 hardware & FP8 WMMA remain `UNTESTED / RELEASE-BLOCKING`**)
> **Scope**: Exhaustive audit of IR3/Adreno implicit architectural assumptions beyond explicit symbols, plus primary-source verification of cyclic CFG structurization for GFX12 ACO.

---

## 1. Executive Summary & Quantitative Count

Systematic regex and manual source audit of all 7 upstream frontend files (`air_to_nir.cpp` 14,724 LOC, `air_to_nir_internal.hpp` 57 LOC, `air_imageblock.inc` 101 LOC, `air_to_nir.hpp` 198 LOC, `air_to_nir_cabi.h` 604 LOC, `air_module.hpp` 400 LOC, `air_metadata.cpp` 636 LOC) identified **15 distinct architectural coupling categories** spanning **~312 source sites**:

| # | Category | Source Sites | Severity on GFX12 | AMD GFX12 / `ac_nir_set_options()` Disposition |
| :-: | :--- | :-: | :---: | :--- |
| 1 | Freedreno/IR3 headers & `ir3_compiler*` plumbing | 10 | **Blocker (Compile)** | Remove all 4 `freedreno/` includes; replace `struct ir3_compiler *` with backend-neutral `GmAirCompilerOptions` populated by `ac_nir_set_options()`. |
| 2 | `nir_shader_compiler_options` divergence (`ir3_base_options` vs `ac_nir_set_options`) | 11 opts | **High (Correctness)** | Drive `nir_builder_init_simple_shader` from `ac_nir_set_options(GFX12, use_llvm=false)`; handle `vertex_id_zero_based=true`, `has_ffma`, `lower_layer_fs_input_to_sysval=true`, `support_16bit_alu`, `lower_int64_options`. |
| 3 | `_nir_build_bindless_resource_ir3` & `desc_set` 0/1/2/3 model | 112 `bindless`, 43 `desc_set` | **Blocker (Compile/ABI)** | Replace with backend-neutral `nir_vulkan_resource_index(desc_set, slot)` lowered to GFX12 Stage Binding Table (`s[0:1]`) / Tier-2 Heap (`s[2:3]`) with mandatory `min(id, heap_count-1)` clamp. |
| 4 | Hardcoded A740 slot map & reserved Slot 31 internal UBO | 37 | **High (ABI)** | Replace Adreno slot map (`31` VA/TG/imageblock UBO, `192..199` FB fetch, `200..231` TP promo, `256+B*32+F` argbuf) with Garnet Stage Binding Table ABI (`GM_AIR_BIND_STAGE_TABLE`). |
| 5 | Adreno 7xx `CAT5_BINDLESS_IMM` (<16, zero `mova1`) compact slot allocator | 18 | **Medium (Complexity)** | Disable/remove on GFX12 (`s_load_b256`/`s_load_b128` has 21-bit signed byte offsets, not a 4-bit CAT5 immediate); promote hot buffers to User SGPRs `s[0..15]` instead. |
| 6 | Adreno Direct `ST6_UBO` (`0..13`), `0xFF` desc_set, `0x80000000` encoding & `spvDynamicOffsets` folding | 36 | **High (ABI)** | Remove `ST6_UBO` 14-slot cap and bit-31 slot encoding. On GFX12, Metal `constant` buffers (`addrspace(2)`) lower to scalar loads (`s_load`) via Stage Binding Table / inline User SGPRs. |
| 7 | Adreno 750 TP L1 (`32 KiB/SP`) promo (`FMT6_8_UINT`/`FMT6_16_UINT`, `isam.1d`/`isam.v`/`ldib`) & **`ACCESS_CAN_REORDER` K$ Coherence Hazard** | 56 | **Critical (Correctness)** | **Disable all Adreno TP L1 / `FMT6_*` / `ldib` promotion.** Restrict `ACCESS_CAN_REORDER` strictly to Metal `constant` (`addrspace(2)`) & Stage Binding Table. Never tag `device const` or Tier-2 `GlobalAddr` with `ACCESS_CAN_REORDER` (prevents GFX12 K$ stale reads on writable aliases). |
| 8 | Hardcoded 32 KiB Adreno threadgroup shared memory limit | 2 | **High (Functionality)** | Parameterize via `GmAirCompilerOptions::max_shared_memory_bytes` (**65,536 B / 64 KiB LDS** on GFX1200/GFX1201). |
| 9 | Subgroup / Wave size contract (Metal 32 vs Adreno 64/128 vs GFX12 Wave64 default) | 28 | **Critical (Correctness)** | Whenever any `simd_*`/`quad_*`/`threads_per_simdgroup`/`simdgroup_index_in_threadgroup`/`simdgroup.barrier`/`simdgroup_matrix` is used, set `meta_.requires_simdgroup_32 = true` and `shader->info.{min,max,api}_subgroup_size = 32` (CS & FS). Otherwise leave `0` so Mesa hoisted GFX12 wave policy (Wave64 default + divergent-wave32 heuristic) applies. |
| 10 | Compute `local_size` (`IR3_DP_CS`) & `GridSize` (`nir_load_base_workgroup_id` hijack) | 6 | **Critical (Correctness)** | Stop hijacking `nir_load_base_workgroup_id` for `[[threads_per_grid]]`. On GFX12, source dynamic `workgroup_size` and `threads_per_grid` from Stage Binding Table / compute system SGPRs, paired with single-variant partial-threadgroup bounds guard (never hardware `PARTIAL_TG_EN`). |
| 11 | Adreno VFD / VPC / SP / `ir3_nir` / GMEM `SB6_FS_TEX` stage I/O workarounds | 19 | **Medium–High (Graphics)** | Remove `NM_AIR_FLAG_BINNING_PASS` (TBDR VSC only). Keep 32-bit VS/FS I/O widening optional (`widen_io_to_32`). Re-route `[[color(i)]]` FB fetch from Adreno `SB6_FS_TEX` GMEM tiles to GFX12 Stage Binding Table `T#` / POPS interlock. Align `VARYING_SLOT_LAYER` & `VARYING_SLOT_PRIMITIVE_ID` with `ac_nir_lower_ps_early`. |
| 12 | Coordinate space, clip-Z `[0,1]`, Y-flip, winding, `PointCoord` | 10 | **High (Graphics Conformance)** | Frontend emits raw Metal semantics (Y-up, Z∈[0,1]); viewport Y-flip (`PA_CL_VPORT_YSCALE < 0`), `DX_CLIP_SPACE_DEF=1`, front-face winding flip, provoking vertex, and `PointCoord` origin are handled in GFX12 `ac_nir` + PM4 rasterizer state. |
| 13 | `ir3` instruction workarounds (shared atomic `base=0`, FP16 `DSX`/`DSY` widen, atomic NAND reject) | 6 | **Low (Safe)** | Shared atomic `base=0` fold is clean/valid on GFX12; FP16 `ddx`/`ddy` widen is safe (configurable via option; GFX12 sets `scalarize_ddx=true`); atomic NAND remains fail-closed rejected. |
| 14 | `ir3_spill.c` `B×D` matrix OOM guard & Adreno CABI reflection structs | 22 | **Medium (Cleanup)** | Replace `ir3_spill_matrix_limit_for_stage` with backend-neutral block-def DoS budget; strip all Adreno CABI structs (`vs_out_reg`, `vs_vpc_dst`, `vpc_interp_mode`, `max_half_reg`, `ir3_bytes`, `A740` linkage). |
| 15 | Remaining unsupported Metal 3/4 opcodes and stages (fail-closed audit) | 8 areas | **Required (Fail-Closed)** | Keep structured `GM_AIR_ERR_UNSUPPORTED_*` for tensor/matmul2d, mesh/object, tessellation, RT, vertex amplification, MSAA>1 arbitrary sample interpolation without the sample-positions ABI, and extended i64 atomic forms rejected by Apple's MSL compiler. Compute ICB's tested subset, barycentric/pull-model rendering, general bfloat arithmetic/casts with explicit RNE, and `air.simd_shuffle_and_fill_{up,down}` now pass on RX 9060 XT; bary/pull capability selectors remain unadvertised until API/capability conformance is complete. |

---

## 2. Detailed Category-by-Category Findings & Line-Number Inventory

### Category 1: Freedreno/IR3 Headers & `ir3_compiler*` Plumbing
- **Exact locations**:
  - `src/air_to_nir_internal.hpp:33-36`: `#include "freedreno/common/freedreno_dev_info.h"`, `ir3_compiler.h`, `ir3_nir.h`, `ir3_shader.h`.
  - `src/air_to_nir_internal.hpp:51`: `lower_air_to_nir(struct ir3_compiler *compiler, ...)`.
  - `src/air_to_nir.cpp:489, 705, 14714`: `struct ir3_compiler *compiler_` member & entrypoints.
  - `src/air_to_nir.cpp:512, 10011`: `nir_builder_init_simple_shader(stage, ir3_get_compiler_options(compiler_), ...)`.
- **GFX12 Disposition**: Delete all `freedreno/` includes. Introduce `GmAirCompilerOptions` containing `const nir_shader_compiler_options *nir_options` (populated by `ac_nir_set_options()` in `gm_mesa_aco_bridge`), `max_shared_memory_bytes = 65536`, `default_wave_size = 64`, `simdgroup_wave_size = 32`, `allow_fp16 = true`, `enable_direct_ubo_promotion = false`, `enable_tp_l1_promotion = false`.

### Category 2: `nir_shader_compiler_options` Divergences (`ir3_compiler.c` vs `ac_nir.c`)
Direct diff between Mesa `src/freedreno/ir3/ir3_compiler.c:118-178` vs `src/amd/common/nir/ac_nir.c:20-156`:

| Option Field | Adreno `ir3_base_options` | AMD GFX12 `ac_nir_set_options` | Impact on `gm_air_to_nir` |
| :--- | :--- | :--- | :--- |
| `vertex_id_zero_based` | **`false`** (`ir3_compiler.c:137`) | **`true`** (`ac_nir.c:56`) | **CRITICAL**: `air_to_nir.cpp:3421` emits `nir_load_vertex_id(&b_)`. On GFX12, `nir_lower_system_values` lowers `load_vertex_id` → `load_vertex_id_zero_base + load_base_vertex` (matching Metal `[[vertex_id]]`, which includes `baseVertex`). Must run `nir_lower_system_values` in the GFX12 NIR pipeline. |
| `float_mul_add{16,32,64}` | `has_fmad \| fuse` (`!has_ffma`) | **`has_ffma`** (`ac_nir.c:45-55`) | `air_to_nir.cpp:7652,8775` keep `nir_fp_no_reassoc \| nir_fp_no_transform` without `nir_fp_no_contract`; GFX12 fuses to full-rate `v_fma_f32` / `v_pk_fma_f16`. |
| `has_bfe` / `has_bfm` / `has_bitfield_select` | `false` (`air_to_nir.cpp:8214`) | **`true`** (`ac_nir.c:87-89`) | Shift-based extraction at `L8214` is valid NIR; `nir_opt_algebraic` folds to `ubfe`/`ibfe` on GFX12. |
| `lower_layer_fs_input_to_sysval` | `false` | **`true`** (`ac_nir.c:138`) | `air_to_nir.cpp:3462-3472` emits `load_input(VARYING_SLOT_LAYER)`; GFX12 NIR lowering converts it cleanly or frontend can emit sysval directly. |
| `lower_bfloat16_conversions` / `has_bfdot2_bfadd` | `false` | **`true`** (`ac_nir.c:85,101`) | Mesa's generic Vulkan conversion option may truncate, so AIR-originated Metal bfloat casts/arithmetic use `air_to_nir_f32_to_bfloat_rte` for round-to-nearest-even and NaN quieting; live MSL 3.2 exact-midpoint and bfloat arithmetic tests pass. GFX12 BF16 WMMA continues through the cooperative-matrix path. |
| `support_16bit_alu` / `vectorize_vec2_16bit` | Adreno half-reg file | **`true`** (`ac_nir.c:124-125`) | Native `half` 16-bit NIR SSA preserved (`allow_fp16 = true`) maps directly to GFX12 packed 16-bit VALU (`v_pk_*_f16`). |
| `io_options` | Adreno 32-bit VFD/VPC | `nir_io_16bit_input_output_support \| prefer_scalar_fs_inputs \| use_frag_result_dual_src_blend` (`ac_nir.c:129-137`) | Enables native 16-bit varying/RT packing; current 32-bit widening remains valid and safe. |
| `discard_is_demote` | `false` | **`true`** (`ac_nir.c:126`) | `nir_demote` / `nir_discard` both map cleanly to GFX12 `s_wqm` / demote semantics. |
| `optimize_quad_vote_to_reduce` / `scalarize_ddx` | `false` | **`true`** (`ac_nir.c:122,139`) | Optimizes quad ops and derivatives automatically in NIR opt loop. |
| `lower_int64_options` | Adreno int64 set | `imul64 \| imul_high64 \| divmod64 \| minmax64 \| iabs64 \| iadd_sat64 \| conv64 \| bfe64` (`ac_nir.c:114-116`) | Run `nir_lower_int64` in GFX12 NIR opt loop. |
| `max_workgroup_invocations` / `max_samples` | Adreno limits | `1024` / `8` (`ac_nir.c:148-152`) | Matches Metal `Mac2` (`1024` threads/TG, up to 8× MSAA). |

### Category 3: `_nir_build_bindless_resource_ir3` & `desc_set` 0/1/2/3 Model
- **Exact locations**:
  - `air_to_nir.cpp:2788-2802`: `stage_desc_set()`, `make_bindless_handle()`, `make_bindless_handle_dynamic()` emitting `_nir_build_bindless_resource_ir3`.
  - `air_to_nir.cpp:2957-2969`: `make_tex_bindless_handle()` (`desc_set=2u`) and `make_sampler_bindless_handle()` (`desc_set=3u`) for Tier-2 `PtrKind::GlobalAddr`, taking raw unclamped `nir_u2u32(effective_global_va(p))`.
  - `air_to_nir.cpp:686, 1144, 1203, 1208, 2655, 2932, 3050, 3230-3418, 5077, 5089, 5183, 5258, 6142, 6507, 6586, 6694, 6764, 6965-6966` + `air_imageblock.inc:6`.
  - `air_to_nir_cabi.h:53, 57, 61, 217-234, 261-274, 323`.
- **GFX12 Disposition**: Replace `_nir_build_bindless_resource_ir3` with standard backend-neutral `nir_vulkan_resource_index(desc_set, slot)` lowered by `gm_mesa_lower_stage_table_descriptors()` to GFX12 Stage Binding Table (`s[0:1]`) loads. For Tier-2 `GlobalAddr` (`desc_set=2/3`), clamp dynamic descriptor IDs via `nir_umin(id, tier2_desc_heap_count - 1)` when `tier2_desc_heap_count > 0`.

### Category 4: Hardcoded A740 Slot Map & Reserved Slot 31 Internal UBO
- **Exact locations**:
  - `air_to_nir_cabi.h:217-229`: `0..31` buffers (`31` reserved), `32..159` textures, `160..175` samplers, `176..191` inline `constexpr` samplers, `192..199` FB fetch, `200..231` Tier-2 TP promo, `256 + B*32 + F` Tier-1 argbuf fields.
  - `air_to_nir.cpp:681-687, 1021-1025, 2655-2662, 2915-2940, 3249-3253`: Slot 31 layout hardcoded as `[0..255] = 32×8B buffer VAs`, `[256..383] = 32×4B dynamic threadgroup offsets`, `[384..399] = imageblock {w, h, dyn_shared_base}` (`air_imageblock.inc:5-11`).
  - `air_to_nir.cpp:4623-4634`: Tier-1 argbuf hardcodes 32-slot-per-argbuf stride `256 + metal_index * 32 + field_id`.
- **GFX12 Disposition**: Retain clean logical binding records (`GmAirBinding` with `kind`, `metal_index`, `desc_set`, `desc_slot`, `address_space`, `access`) and designate `kGmStageTableSlot = 31u` as the logical **Stage Binding Table** handle (backed by `s[0:1]` on GFX12, never colliding with Metal `[[buffer(0..30)]]`).

### Category 5: Adreno 7xx `CAT5_BINDLESS_IMM` (<16, Zero `mova1`) Slot Compaction
- **Exact locations**: `air_to_nir.cpp:749-755, 993-1095, 1180-1190, 2176, 3349, 3367, 4004-4005, 4247`.
- **GFX12 Disposition**: Disable (`enable_adreno_compact_slots = false`). GFX12 SMEM `s_load_b256`/`s_load_b128` encodes 21-bit signed byte offsets directly without any `<16` slot threshold or `mova1` penalty.

### Category 6: Adreno Direct `ST6_UBO` (`0..13`), `NM_AIR_DIRECT_UBO_DESC_SET = 0xFF`, & `spvDynamicOffsets`
- **Exact locations**: `air_to_nir_cabi.h:225-227, 359`; `air_to_nir.cpp:108-109, 454, 963-991, 1137-1177, 1284-1294, 1820-1892, 2150-2154, 3311-3320, 3393-3398, 5063, 5076-5078, 5182-5184, 10361, 11536`.
- **GFX12 Disposition**: Remove `ST6_UBO` promotion and `0x80000000u | ubo_idx` encoding completely (`enable_direct_ubo_promotion = false`). On GFX12, all Metal `constant` (`addrspace(2)`) buffers uniformly emit `nir_intrinsic_load_ubo` lowered to scalar SMEM loads (`s_load`) with no 14-slot hardware cap.

### Category 7: Adreno 750 TP L1 (`32 KiB/SP`) Promotion, `FMT6_{8,16}_UINT`, `isam`/`ldib`, & K$ Coherence Hazard (CRITICAL)
- **Exact locations**:
  - `air_to_nir.cpp:105-107, 567-600`: `module_has_device_writes_` callgraph scan to unlock `ACCESS_CAN_REORDER` on `device` (`addrspace(1)`) buffers.
  - `air_to_nir.cpp:743, 914, 1097-1243, 1245-1600, 2129-2176`: `analyze_promotable_argbuf_tp_loads()` promoting Tier-2 argbuf 64-bit pointers to `ssbo_mode` 0 (UBO `ldc`), 1 (`FMT6_16_UINT` TP `isam.v`), 2 (`FMT6_8_UINT` 1D texbuf `isam.1d`), 3 (LSU `ldib` with `ACCESS_COHERENT` when FS texture ops saturate TP).
  - `air_to_nir.cpp:4998`: `GlobalAddr` load inside argbuf tagged `ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER`.
  - `air_to_nir.cpp:5095-5100, 5224-5226, 5260-5325`: Emits `nir_texop_txf(GLSL_SAMPLER_DIM_BUF)` for `FMT6_8_UINT` and `ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER` on `load_ssbo` and `load_global`.
- **Why this is CRITICAL on AMD GFX12**:
  - On RDNA 4, `ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER` allows ACO (`ac_nir_flag_smem_for_loads` / `ac_nir_lower_global_access`) to scalarize uniform loads into **`s_load` (SMEM / K$)**.
  - Imported argument buffers and `device const` buffers can have writable GPU aliases within the same command buffer or dispatch; GFX12 K$ is NOT coherent with VMEM writes unless explicitly invalidated with `GLK INV`.
- **GFX12 Disposition**:
  1. **Disable** `analyze_promotable_argbuf_tp_loads()` / `FMT6_8_UINT` / `FMT6_16_UINT` / `ldib` promotion entirely (`enable_tp_l1_promotion = false`).
  2. Restrict `ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER` **STRICTLY** to Metal `constant` address space (`addrspace(2)`) and internal Stage Binding Table loads.
  3. On `device` (`addrspace(1)`) and Tier-2 `GlobalAddr` loads: NEVER set `ACCESS_CAN_REORDER` unless `ptr.is_constant_space` (`addrspace(2)`). Set `ACCESS_NON_WRITEABLE` (without `ACCESS_CAN_REORDER`) on read-only `device` buffers so they stay on VMEM (`global_load_*`, coherent with L0/L1/GL2).

### Category 8: Hardcoded 32 KiB Adreno Threadgroup Shared Memory Limit
- **Exact locations**: `air_to_nir.cpp:2642-2645, 2670-2673` (`if (static_shared > 32768ULL ...)`).
- **GFX12 Disposition**: Replace literal `32768ULL` with `compiler_opts_.max_shared_memory_bytes` (**65536 bytes / 64 KiB LDS** on GFX1200/GFX1201).

### Category 9: Subgroup / Wave Size Contract (Metal 32 vs GFX12 Wave64 Default — CRITICAL)
- **Exact locations**:
  - `air_to_nir.cpp:3577-3620`: `ThreadIndexInSimdgroup`, `SimdgroupIndexInThreadgroup`, `ThreadsPerSimdgroup` (`nir_load_subgroup_size`), `SimdgroupsPerThreadgroup`, `ThreadIndexInQuadgroup`, `QuadgroupIndexInThreadgroup`, `ThreadsPerQuadgroup`, `QuadgroupsPerThreadgroup`.
  - `air_to_nir.cpp:7314-7327`: `air.simdgroup.barrier` (`SCOPE_SUBGROUP`).
  - `air_to_nir.cpp:8296-8510`: All `air.simd_*` and `air.quad_*` intrinsics (`_nir_build_ballot`, `_nir_build_reduce`, `_nir_build_inclusive_scan`, `_nir_build_exclusive_scan`, `_nir_build_shuffle*`, `_nir_build_quad_*`, `nir_load_subgroup_size`).
- **Gap in Upstream**: Sets `meta_.uses_subgroups = true`, but never sets `b_.shader->info.{min,max,api}_subgroup_size = 32` and has no detection for `simdgroup_matrix`. On GFX12 (default `cs_wave_size = 64`), compiling a Metal `simd_*` shader as Wave64 silently breaks 32-lane `simd_ballot`, lane-index math, and ML/MPS kernels.
- **GFX12 Disposition**:
  - Introduce explicit `meta_.requires_simdgroup_32` flag in `GmAirReflectionMeta` and `AirEntryPointMeta`.
  - Set `requires_simdgroup_32 = true` whenever a function uses ANY `simd_*`, `quad_*`, `threads_per_simdgroup`, `simdgroup_index_in_threadgroup`, `thread_index_in_simdgroup`, `simdgroups_per_threadgroup`, `simdgroup.barrier`, or `simdgroup_matrix*`.
  - When `requires_simdgroup_32 == true`, explicitly set `b_.shader->info.{min,max,api}_subgroup_size = 32` (both CS and FS). When `false`, leave `0` so Mesa hoisted GFX12 wave-size selection (`ac_nir_choose_subgroup_size`, Wave64 default + divergent-wave32 heuristic) applies.

### Category 10: Compute `local_size` & `GridSize` (`nir_load_base_workgroup_id` Hijack — CRITICAL)
- **Exact locations**:
  - `air_to_nir.cpp:520-542`: Comment references `IR3_DP_CS(local_group_size_x..z)`; sets `workgroup_size_variable = true` when no override or `reqd_workgroup_size`.
  - `air_to_nir.cpp:3621-3629`: `AirArgKind::GridSize` emits `nir_load_base_workgroup_id(&b_, 32)` and selects `bg != 0 ? bg : num_workgroups * workgroup_size`.
- **GFX12 Disposition**:
  - `nir_load_base_workgroup_id` is NOT `threads_per_grid` on AMD (`ac_nir_lower_intrinsics_to_args` maps it to `base_workgroup_id`, which is always 0 for non-base dispatches).
  - Read `threads_per_grid` (`uvec3`) from the Stage Binding Table (`kGmStageTableSlot`, `kGmStageTableGridSizeBase`) with fallback to `num_workgroups * workgroup_size`, paired with single-variant partial-threadgroup bounds guards (never hardware `PARTIAL_TG_EN`).

### Category 11: Adreno VFD / VPC / SP / `ir3_nir` / GMEM Stage I/O Workarounds
- **Exact locations**: `air_to_nir.cpp:3446-3554, 3636-3729, 8548-8551, 8615-8674`.
- **GFX12 Disposition**:
  - Delete `binning_pass` (`NM_AIR_FLAG_BINNING_PASS`) — IMR GPUs have no TBDR VSC binning VS.
  - For `RenderTargetInput` (`[[color(i)]]`), bind via Garnet's Stage Binding Table descriptor slot `kGmFbFetchSlotBase + rt_idx`, paired with GFX12 POPS / interlock semantics.
  - Keep 32-bit widening on VS inputs/outputs and FS flat varyings gated behind `compiler_opts_.widen_io_to_32` (default `true`, switchable to native 16-bit GFX12 I/O once VS→FS linkage is wired).

### Category 12: Coordinate Space, Clip-Z, Y-Flip, Winding, `PointCoord`
- **Exact locations**: `air_to_nir.cpp:3432-3460, 8632-8635, 8710-8750`.
- **Finding**: Zero Y-flip or Z-remap exists inside `air_to_nir.cpp`; upstream performed Y-flip, viewport scale, winding inversion, `PointCoord` origin, and depth clip/clamp inside its Adreno backend.
- **GFX12 Disposition**: Keep `gm_air_to_nir` emitting clean, unmodified Metal clip/window coordinates; enforce the full Metal Graphics Semantics Checklist (negative `PA_CL_VPORT_YSCALE`, `DX_CLIP_SPACE_DEF=1`, inverted front-face winding, provoking vertex, `point_coord` upper-left origin, `clip_distance[8]`, depth clip/clamp) in GFX12 `ac_nir` + PM4 rasterizer state.

### Category 13: `ir3` Instruction Workarounds (Shared Atomics, FP16 `ddx`/`ddy`, Atomic NAND)
- **Exact locations**: `air_to_nir.cpp:6122-6130, 7217-7238, 9387`.
- **GFX12 Disposition**: Shared atomic `base=0` fold is clean/valid on GFX12; FP16 `ddx`/`ddy` widen is safe and configurable (`widen_f16_derivs`); atomic NAND remains fail-closed rejected.

### Category 14: `ir3_spill.c` Budget & Adreno Reflection/CABI Structs
- **Exact locations**: `air_to_nir.hpp:126, 159-187`; `air_to_nir_cabi.h:2-430, 595`.
- **GFX12 Disposition**: Replace `ir3_spill_matrix_limit_for_stage` with backend-neutral `max_block_def_product` DoS ceiling. Replace Adreno reflection structs with clean `GmAir*` reflection types containing zero Adreno/A6XX/VPC/IR3 register fields.

### Category 15: Remaining Unsupported Metal 3/4 Features (Fail-Closed `UNSUPPORTED(reason)`)
- Keep deterministic `GM_AIR_ERR_UNSUPPORTED_*` diagnostics for:
  1. `air.tensor*` / `mpp::tensor_ops::matmul2d`
  2. `!air.mesh` / `!air.object` entry points and mesh intrinsics
  3. Tessellation (`air.patch*` / `air.position_in_patch`)
  4. Hardware Ray Tracing (`air.acceleration_structure`, `air.intersect_*`, `air.intersection_function_table`)
  5. Vertex amplification (`air.amplification_id`)
  6. MSAA>1 arbitrary-sample pull interpolation where sample positions are not available through the gfx_bridge/RADV ABI
  7. Extended i64 atomic declarations rejected by Apple's MSL compiler
  8. FP8 WMMA (`UNTESTED / RELEASE-BLOCKING`)
- Physical RX 9060 XT runs on 2026-12-22 passed the tested Compute ICB CPU/GPU encoding subset, barycentric and pull-model center/centroid/offset rendering, and MSL3 float atomics, u64 min/max, bfloat conversions/arithmetic, texture atomics, and SIMD shuffle/fill. Barycentric/pull capability selectors remain unadvertised until selector/capability conformance is wired. Apple MSL's extended-i64 atomic source note is a compiler limitation; those operations did not run.
- The bfloat test found an actual RNE mismatch: Mesa's generic Vulkan `f2bf` conversion may truncate, producing `0x3ee6` instead of the Metal RNE result `0x3ee4` for the exact test midpoint after multiply/add. AIR-originated bfloat casts now use `air_to_nir_f32_to_bfloat_rte`; the full live MSL test and Debug/Release AIR-to-ACO checks pass.
- `air.simd_shuffle_and_fill_{up,down}` lowers per component to one `nir_intrinsic_shuffle` after selecting `data`/`fill` per source lane within each width chunk, and sets `uses_subgroups` plus `requires_simdgroup_32`. Explicit-width and default-width cases pass the live `test-metal3-msl3-atomics.m` oracle.

---

## 3. Cyclic CFG Structurizer Assessment (`gm_air_to_nir.cpp` vs Mesa `nir_lower_goto_ifs`)

### Primary-Source Evidence (`gm_air_to_nir.cpp`, ported from `UniXNU/NativeMetal@677cdbbb`)

Direct inspection and live testing on real macOS 26.7.2 Apple Metal bitcode (nested tiled GEMM `loop_gemm_tiled` + framework kernels) confirm that the native structurizer produces canonical nested `nir_loop`s rather than PC-switch state machines:

1. **SCCP Pre-Pass**: Runs Sparse Conditional Constant Propagation over executable edges before CFG graph construction, pruning dead function-constant-guarded branches and dead loops even inside cyclic CFGs.
2. **Post-Dominator Structured DAG Emitter (`emit_structured_dag`)**:
   - Computes the exact immediate post-dominator tree (`ipdom`) over supernodes.
   - Emits true nested `nir_push_if` / `nir_push_else` for conditional branches and mutually-exclusive nested `if / else-if / else` for switches up to 16 arms.
   - Handles loop early-`break` / early-`continue` and triangle-with-early-exit patterns directly with `nir_jump_break` / `nir_jump_continue` and zero `pc_var` dispatch.
   - Falls back to `pc_var` only on unstructured multi-entry diamonds/switches, bounded strictly to `ipdom[u]` with immediate structured resumption.
3. **Reducible Cyclic CFG Decomposition**:
   - Computes exact bitset dominators and extracts all natural loops (`u -> h` backedges where `h` dominates `u`).
   - Verifies laminar loop nesting, collapses maximal child loops into `SuperNode`s, and emits true nested `nir_push_loop` + `nir_loop_add_continue_construct`.
4. **Irreducible CFG Tarjan SCC Decomposition**:
   - Decomposes irreducible regions into Tarjan SCCs in topological order, peeling single-entry cyclic SCCs recursively as nested `nir_loop`s.
   - Uses a balanced-binary-tree `pc_var` `nir_loop` only for genuinely multi-entry irreducible SCCs, and fails closed if any such SCC contains convergent ops (barriers, subgroups, derivatives).

### Remaining Caveats Under ACO (GFX12)

| Caveat | Mechanism in `gm_air_to_nir.cpp` | ACO / GFX12 Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| **A. Synthetic `pc_var` writes on structured loop edges** | Writes `pc_var` before `nir_jump_break`/`continue` and emits a tail guard if a loop body does not end in a jump. | On single-exit reducible loops (GEMM/conv K-loops), `gm_mesa_cleanup_air_nir()` (`nir_lower_vars_to_ssa` + `nir_opt_copy_prop` + `nir_opt_constant_folding` + `nir_opt_dead_cf` + `nir_opt_dce`) completely eliminates `pc_var`, yielding a pristine canonical `nir_loop`. | Mandatory `gm_mesa_cleanup_air_nir()` right after `lower_air_to_nir()`. Verified live on real Apple Metal `loop_gemm_tiled`: 2 nested `nir_loop`s (depth 2), 0 `cfg_pc` vars, 12 VGPRs, 0 scratch. |
| **B. Multi-exit loops (`break` to 2+ distinct post-loop targets)** | Writes `pc_var = exit_bb` before `nir_jump_break`, then dispatches post-loop exit blocks up to `ipdom[loop]`. | Hot loop body remains a native `nir_loop`; only cold post-loop dispatch checks 1 scalar/vector `pc_var`. | Monitored against RADV differential oracle. |
| **C. Cross-BB SSA & PHIs via `nir_local_variable_create`** | All LLVM PHIs and cross-BB values lower through temp vars. | Relies on `nir_lower_vars_to_ssa` to reconstruct SSA PHIs (including loop induction variables for ACO and unrolling). | Always run `nir_lower_vars_to_ssa` before ACO or loop passes. |

### Verdict

> **VERDICT: PASS / KEEP NATIVE STRUCTURIZER (no swap to `nir_lower_goto_ifs` needed).**
>
> Live verification on real macOS 26.7.2 compiled `loop_gemm_tiled` confirms `loops=2`, `max_loop_depth=2`, `cfg_pc=NO`, `scratch=0`, `vgpr=12` (vs 36 VGPRs on RADV 0.3.0), `code_dw=157` (vs 232 DW on RADV 0.3.0) with full Debug `nir_validate_shader` and `ACO_DEBUG=validateir,validatera`.
