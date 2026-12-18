# M0 Exhaustive IR3/Adreno Implicit Assumption Audit & S2 Structurizer Verdict

> **Audit Target**: `UniXNU/NativeMetal` pinned at commit `677cdbbbf86035ee912ffb716b95d8339c5664fe` (`cpp/air-to-nir/`)
> **Target Backend**: Garnet NativeMetal-AMD GFX12 (`InSnh-Gd/mesa@5df509ae`, `ac_nir_set_options()` + `libnir` + `libamd_common` + `libaco`)
> **Addresses**: Opus 5.5 Review **P1-13** (IR3/Adreno implicit assumptions beyond the ~49 explicit symbols) & **P0-4 / S2** (cyclic CFG structurizer verification).

---

## 1. Executive Summary & Quantitative Count

Systematic regex + manual source audit of all 7 frontend files (`air_to_nir.cpp` 14,724 LOC, `air_to_nir_internal.hpp` 57 LOC, `air_imageblock.inc` 101 LOC, `air_to_nir.hpp` 198 LOC, `air_to_nir_cabi.h` 604 LOC, `air_module.hpp` 400 LOC, `air_metadata.cpp` 636 LOC) identified **15 distinct architectural coupling categories** spanning **~312 source sites** (confirming Opus P1-13 that the earlier "~49 explicit symbols" figure was strictly a lower bound):

| # | Category | Source Sites | Severity on GFX12 | AMD GFX12 / `ac_nir_set_options()` Disposition |
| :-: | :--- | :-: | :---: | :--- |
| 1 | Freedreno/IR3 headers & `ir3_compiler*` plumbing | 10 | **Blocker (Compile)** | Remove all 4 `freedreno/` includes; replace `struct ir3_compiler *` with backend-neutral `gm_air_compiler_options` populated by `ac_nir_set_options()`. |
| 2 | `nir_shader_compiler_options` divergence (`ir3_base_options` vs `ac_nir_set_options`) | 11 opts | **High (Correctness)** | Drive `nir_builder_init_simple_shader` from `ac_nir_set_options(GFX12, use_llvm=false)`; handle `vertex_id_zero_based=true`, `has_ffma`, `lower_layer_fs_input_to_sysval=true`, `support_16bit_alu`, `lower_int64_options`. |
| 3 | `_nir_build_bindless_resource_ir3` & `desc_set` 0/1/2/3 model | 112 `bindless`, 43 `desc_set` | **Blocker (Compile/ABI)** | Replace with backend-neutral `gm_make_resource_handle(desc_set, slot)` lowered to GFX12 Stage Binding Table (`s[0:1]`) / Tier-2 Heap (`s[2:3]`) with mandatory `min(id, heap_count-1)` clamp (P1-10). |
| 4 | Hardcoded A740 slot map & reserved Slot 31 internal UBO | 37 | **High (ABI)** | Replace Adreno slot map (`31` VA/TG/imageblock UBO, `192..199` FB fetch, `200..231` TP promo, `256+B*32+F` argbuf) with Garnet Stage Binding Table ABI (`GM_AIR_BIND_STAGE_TABLE`). |
| 5 | Adreno 7xx `CAT5_BINDLESS_IMM` (<16, zero `mova1`) compact slot allocator | 18 | **Medium (Complexity)** | Disable/remove on GFX12 (`s_load_b256`/`s_load_b128` has 21-bit signed byte offsets, not a 4-bit CAT5 immediate); promote hot buffers to User SGPRs `s[0..15]` instead. |
| 6 | Adreno Direct `ST6_UBO` (`0..13`), `0xFF` desc_set, `0x80000000` encoding & `spvDynamicOffsets` folding | 36 | **High (ABI)** | Remove `ST6_UBO` 14-slot cap and bit-31 slot encoding. On GFX12, Metal `constant` buffers (`addrspace(2)`) lower to scalar loads (`s_load`) via Stage Binding Table / inline User SGPRs. |
| 7 | Adreno 750 TP L1 (`32 KiB/SP`) promo (`FMT6_8_UINT`/`FMT6_16_UINT`, `isam.1d`/`isam.v`/`ldib`) & **`ACCESS_CAN_REORDER` K$ Coherence Hazard** | 56 | **Critical (Correctness / P1-9)** | **Disable all Adreno TP L1 / `FMT6_*` / `ldib` promotion.** Restrict `ACCESS_CAN_REORDER` strictly to Metal `constant` (`addrspace(2)`) & Stage Binding Table. Never tag `device const` or Tier-2 `GlobalAddr` with `ACCESS_CAN_REORDER` (prevents GFX12 K$ stale reads on writable aliases, `INVARIANTS.md` L149). |
| 8 | Hardcoded 32 KiB Adreno threadgroup shared memory limit | 2 | **High (Functionality)** | Parameterize via `gm_air_compiler_options.max_shared_memory_bytes` (**65,536 B / 64 KiB LDS** on GFX1200/GFX1201). |
| 9 | Subgroup / Wave size contract (Metal 32 vs Adreno 64/128 vs GFX12 Wave64 default) | 28 | **Critical (Correctness / P1-1)** | Whenever any `simd_*`/`quad_*`/`threads_per_simdgroup`/`simdgroup_index_in_threadgroup`/`simdgroup.barrier`/`simdgroup_matrix` is used, set `meta_.requires_simdgroup_32 = true` and `shader->info.{min,max,api}_subgroup_size = 32` (CS & FS). Otherwise leave `0` so Mesa hoisted GFX12 wave policy (Wave64 default + `ac_nir_cs_should_use_divergent_wave32`) applies. |
| 10 | Compute `local_size` (`IR3_DP_CS`) & `GridSize` (`nir_load_base_workgroup_id` hijack) | 6 | **Critical (Correctness / Decision 6)** | Stop hijacking `nir_load_base_workgroup_id` for `[[threads_per_grid]]`! On GFX12, source dynamic `workgroup_size` and `threads_per_grid` from Stage Binding Table / compute system SGPRs, paired with single-variant `partial_threadgroups` bounds guard (NEVER hardware `PARTIAL_TG_EN`). |
| 11 | Adreno VFD / VPC / SP / `ir3_nir` / GMEM `SB6_FS_TEX` stage I/O workarounds | 19 | **Medium–High (M2)** | Remove `NM_AIR_FLAG_BINNING_PASS` (TBDR VSC only). Keep 32-bit VS/FS I/O widening optional (`widen_vs_inputs_to_32` / `widen_vs_outputs_to_32`). Re-route `[[color(i)]]` FB fetch from Adreno `SB6_FS_TEX` GMEM tiles to GFX12 Stage Binding Table `T#` / POPS interlock in M2. Align `VARYING_SLOT_LAYER` & `VARYING_SLOT_PRIMITIVE_ID` with `ac_nir_lower_ps_early`. |
| 12 | Coordinate space, clip-Z `[0,1]`, Y-flip, winding, `PointCoord` | 10 | **High (M2 Conformance / P1-12)** | Frontend emits raw Metal semantics (Y-up, Z∈[0,1]); all viewport Y-flip (`PA_CL_VPORT_YSCALE < 0`), `DX_CLIP_SPACE_DEF=1`, front-face winding flip, provoking vertex, and `PointCoord` origin are handled in M2 GFX12 `ac_nir` + PM4 rasterizer state (NativeMetal had them in Adreno `ir3_pipeline.cpp` + `pm4-a740`, 0% reused). |
| 13 | `ir3` instruction workarounds (shared atomic `base=0`, FP16 `DSX`/`DSY` widen, atomic NAND reject) | 6 | **Low (Safe)** | Shared atomic `base=0` fold is clean/valid on GFX12; FP16 `ddx`/`ddy` widen is safe (configurable via option; GFX12 sets `scalarize_ddx=true`); atomic NAND remains fail-closed rejected. |
| 14 | `ir3_spill.c` `B×D` matrix OOM guard & Adreno CABI reflection structs | 22 | **Medium (Cleanup)** | Replace `ir3_spill_matrix_limit_for_stage` with backend-neutral `gm_air_block_def_budget` sanity guard; strip all Adreno CABI structs (`vs_out_reg`, `vs_vpc_dst`, `vpc_interp_mode`, `max_half_reg`, `ir3_bytes`, `A740` linkage). |
| 15 | Unimplemented Metal 3/4 opcodes & stages (fail-closed audit) | 9 areas | **Required (Fail-Closed)** | Explicitly return `GM_AIR_ERR_UNSUPPORTED` + `UNSUPPORTED(<reason>)` for `bfloat16`, `simdgroup_matrix`/WMMA, `air.tensor`/`matmul2d`, `!air.mesh`/`!air.object`, tessellation `patch*`, RT `acceleration_structure`/IFT, ICB, barycentrics/pull-model/vertex-amplification, and `simd_shuffle_and_fill_*`. |

---

## 2. Detailed Category-by-Category Findings & Line-Number Inventory

### Category 1: Freedreno/IR3 Headers & `ir3_compiler*` Plumbing
- **Exact locations**:
  - `src/air_to_nir_internal.hpp:33-36`: `#include "freedreno/common/freedreno_dev_info.h"`, `ir3_compiler.h`, `ir3_nir.h`, `ir3_shader.h`.
  - `src/air_to_nir_internal.hpp:51`: `lower_air_to_nir(struct ir3_compiler *compiler, ...)`.
  - `src/air_to_nir.cpp:489, 705, 14714`: `struct ir3_compiler *compiler_` member & entrypoints.
  - `src/air_to_nir.cpp:512, 10011`: `nir_builder_init_simple_shader(stage, ir3_get_compiler_options(compiler_), ...)`.
- **GFX12 Disposition**: Delete all `freedreno/` includes. Introduce `gm_air_compiler_options` containing `const nir_shader_compiler_options *nir_options` (populated by `ac_nir_set_options()` in `gm_mesa_aco_bridge` or fallback GFX12 static table when compiled standalone), `max_shared_memory_bytes = 65536`, `default_wave_size = 64`, `simdgroup_wave_size = 32`, `allow_fp16 = true`, `enable_direct_ubo_promotion = false`, `enable_tp_l1_promotion = false`.

### Category 2: `nir_shader_compiler_options` Divergences (`ir3_compiler.c` vs `ac_nir.c`)
Direct diff between `InSnh-Gd/mesa@5df509ae`: `src/freedreno/ir3/ir3_compiler.c:118-178` vs `src/amd/common/nir/ac_nir.c:20-156`:

| Option Field | Adreno `ir3_base_options` | AMD GFX12 `ac_nir_set_options` | Impact on `gm_air_to_nir` |
| :--- | :--- | :--- | :--- |
| `vertex_id_zero_based` | **`false`** (`ir3_compiler.c:137`) | **`true`** (`ac_nir.c:56`) | **CRITICAL**: `air_to_nir.cpp:3421` emits `nir_load_vertex_id(&b_)`. On GFX12, `nir_lower_system_values` lowers `load_vertex_id` → `load_vertex_id_zero_base + load_base_vertex` (matching Metal `[[vertex_id]]`, which includes `baseVertex`). Must run `nir_lower_system_values` in the GFX12 NIR pipeline! |
| `float_mul_add{16,32,64}` | `has_fmad \| fuse` (`!has_ffma`) | **`has_ffma`** (`ac_nir.c:45-55`) | `air_to_nir.cpp:7652,8775` keep `nir_fp_no_reassoc \| nir_fp_no_transform` without `nir_fp_no_contract`; GFX12 fuses to full-rate `v_fma_f32` / `v_pk_fma_f16`. |
| `has_bfe` / `has_bfm` / `has_bitfield_select` | `false` (`air_to_nir.cpp:8214`) | **`true`** (`ac_nir.c:87-89`) | Shift-based extraction at `L8214` is valid NIR; `nir_opt_algebraic` folds to `ubfe`/`ibfe` on GFX12. |
| `lower_layer_fs_input_to_sysval` | `false` | **`true`** (`ac_nir.c:138`) | `air_to_nir.cpp:3462-3472` emits `load_input(VARYING_SLOT_LAYER)`; GFX12 NIR lowering converts it cleanly or frontend can emit sysval in M2. |
| `lower_bfloat16_conversions` / `has_bfdot2_bfadd` | `false` | **`true`** (`ac_nir.c:85,101`) | Ready for M3 BF16/WMMA; currently fail-closed rejected (`L4023,8758`). |
| `support_16bit_alu` / `vectorize_vec2_16bit` | Adreno half-reg file | **`true`** (`ac_nir.c:124-125`) | Native `half` 16-bit NIR SSA preserved (`allow_fp16 = true`) maps directly to GFX12 packed 16-bit VALU (`v_pk_*_f16`). |
| `io_options` | Adreno 32-bit VFD/VPC | `nir_io_16bit_input_output_support \| prefer_scalar_fs_inputs \| use_frag_result_dual_src_blend` (`ac_nir.c:129-137`) | Enables native 16-bit varying/RT packing in M2; current 32-bit widening remains valid and safe. |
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
- **GFX12 Disposition**: Replace `_nir_build_bindless_resource_ir3` with standard backend-neutral `nir_vulkan_resource_index` (or `gm_make_resource_handle(desc_set, slot)` producing a `{desc_set, slot}` index via `nir_vulkan_resource_index` / `nir_load_vulkan_descriptor` or Garnet's dedicated descriptor lowering pass in M1). For Tier-2 `GlobalAddr` (`desc_set=2/3`), emit explicit bounds-clamp metadata (`GM_AIR_BIND_TIER2_HEAP`) so M1 lowering clamps `nir_umin(id, heap_count - 1)` against the global descriptor heap sentinel (Opus P1-10).

### Category 4: Hardcoded A740 Slot Map & Reserved Slot 31 Internal UBO
- **Exact locations**:
  - `air_to_nir_cabi.h:217-229`: `0..31` buffers (`31` reserved), `32..159` textures, `160..175` samplers, `176..191` inline `constexpr` samplers, `192..199` FB fetch, `200..231` Tier-2 TP promo, `256 + B*32 + F` Tier-1 argbuf fields.
  - `air_to_nir.cpp:681-687, 1021-1025, 2655-2662, 2915-2940, 3249-3253`: Slot 31 layout hardcoded as `[0..255] = 32×8B buffer VAs`, `[256..383] = 32×4B dynamic threadgroup offsets`, `[384..399] = imageblock {w, h, dyn_shared_base}` (`air_imageblock.inc:5-11`).
  - `air_to_nir.cpp:4623-4634`: Tier-1 argbuf hardcodes 32-slot-per-argbuf stride `256 + metal_index * 32 + field_id`.
- **GFX12 Disposition**: Retain clean logical binding records (`GmAirBinding` with `kind`, `metal_index`, `desc_set`, `desc_slot`, `address_space`, `access`) and designate `GM_AIR_STAGE_TABLE_SLOT = 31u` as the logical **Stage Binding Table** handle (backed by `s[0:1]` on GFX12, NOT a real Metal buffer slot colliding with `[[buffer(31)]]`, which Metal allows only `0..30` anyway). Keep byte offsets in Stage Binding Table parameterized via `gm_air_stage_table_layout`.

### Category 5: Adreno 7xx `CAT5_BINDLESS_IMM` (<16, Zero `mova1`) Slot Compaction
- **Exact locations**: `air_to_nir.cpp:749-755, 993-1095, 1180-1190, 2176, 3349, 3367, 4004-4005, 4247`.
- **GFX12 Disposition**: Strip/disable (`enable_adreno_compact_slots = false`). GFX12 SMEM `s_load_b256`/`s_load_b128` encodes 21-bit signed byte offsets directly without any `<16` slot threshold or `mova1` penalty. Keeping direct logical slot numbering simplifies binding table packing and debugging.

### Category 6: Adreno Direct `ST6_UBO` (`0..13`), `NM_AIR_DIRECT_UBO_DESC_SET = 0xFF`, & `spvDynamicOffsets`
- **Exact locations**: `air_to_nir_cabi.h:225-227, 359`; `air_to_nir.cpp:108-109, 454, 963-991, 1137-1177, 1284-1294, 1820-1892, 2150-2154, 3311-3320, 3393-3398, 5063, 5076-5078, 5182-5184, 10361, 11536`.
- **GFX12 Disposition**: Remove `ST6_UBO` promotion and `0x80000000u | ubo_idx` encoding completely (`enable_direct_st6_ubo = false`). On GFX12, all Metal `constant` (`addrspace(2)`) buffers uniformly emit `nir_intrinsic_load_ubo` (which lowers to `s_load` from Stage Binding Table / inline User SGPRs with no 14-slot hardware cap).

### Category 7: Adreno 750 TP L1 (`32 KiB/SP`) Promotion, `FMT6_{8,16}_UINT`, `isam`/`ldib`, & K$ Coherence Hazard (CRITICAL — P1-9)
- **Exact locations**:
  - `air_to_nir.cpp:105-107, 567-600`: `module_has_device_writes_` callgraph scan to unlock `ACCESS_CAN_REORDER` on `device` (`addrspace(1)`) buffers.
  - `air_to_nir.cpp:743, 914, 1097-1243, 1245-1600, 2129-2176`: `analyze_promotable_argbuf_tp_loads()` promoting Tier-2 argbuf 64-bit pointers to `ssbo_mode` 0 (UBO `ldc`), 1 (`FMT6_16_UINT` TP `isam.v`), 2 (`FMT6_8_UINT` 1D texbuf `isam.1d`), 3 (LSU `ldib` with `ACCESS_COHERENT` when FS texture ops saturate TP).
  - `air_to_nir.cpp:4998`: `GlobalAddr` load inside argbuf tagged `ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER`.
  - `air_to_nir.cpp:5095-5100, 5224-5226, 5260-5325`: Emits `nir_texop_txf(GLSL_SAMPLER_DIM_BUF)` for `FMT6_8_UINT` (`L5260-5281`) and `ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER` on `load_ssbo` (`L5099, L5298`) and `load_global` (`L5225`).
- **Why this is CRITICAL on AMD GFX12 (Opus P1-9)**:
  - On RDNA 4, `ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER` allows ACO (`ac_nir_lower_global_access` / `aco_select_nir`) to scalarize uniform loads into **`s_load` (SMEM / K$)**.
  - Per `INVARIANTS.md` L149, imported argument buffers and `device const` buffers can have writable GPU aliases within the same CB/dispatch; GFX12 K$ is NOT coherent with VMEM writes unless explicitly invalidated with GLK INV!
- **GFX12 Disposition**:
  1. **Disable** `analyze_promotable_argbuf_tp_loads()` / `FMT6_8_UINT` / `FMT6_16_UINT` / `ldib` promotion entirely (`enable_adreno_tp_promotion = false`).
  2. Restrict `ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER` **STRICTLY** to Metal `constant` address space (`addrspace(2)`) and internal Stage Binding Table loads.
  3. On `device` (`addrspace(1)`) and Tier-2 `GlobalAddr` loads (`L4998, L5099, L5225, L5298`): NEVER set `ACCESS_CAN_REORDER` unless `ptr.is_constant_space` (`addrspace(2)`). Set `ACCESS_NON_WRITEABLE` (without `ACCESS_CAN_REORDER`) on read-only `device` buffers so they stay on VMEM (`global_load_*` / `buffer_load_*`, coherent with L0/L1/GL2).

### Category 8: Hardcoded 32 KiB Adreno Threadgroup Shared Memory Limit
- **Exact locations**: `air_to_nir.cpp:2642-2645, 2670-2673` (`if (static_shared > 32768ULL ...)`).
- **GFX12 Disposition**: Replace literal `32768ULL` with `compiler_opts_.max_shared_memory_bytes` (**65536 bytes / 64 KiB LDS** on GFX1200/GFX1201).

### Category 9: Subgroup / Wave Size Contract (Metal 32 vs GFX12 Wave64 Default — CRITICAL P1-1)
- **Exact locations**:
  - `air_to_nir.cpp:3577-3620`: `ThreadIndexInSimdgroup`, `SimdgroupIndexInThreadgroup`, `ThreadsPerSimdgroup` (`nir_load_subgroup_size`), `SimdgroupsPerThreadgroup`, `ThreadIndexInQuadgroup`, `QuadgroupIndexInThreadgroup`, `ThreadsPerQuadgroup`, `QuadgroupsPerThreadgroup`.
  - `air_to_nir.cpp:7314-7327`: `air.simdgroup.barrier` (`SCOPE_SUBGROUP`).
  - `air_to_nir.cpp:8296-8510`: All `air.simd_*` and `air.quad_*` intrinsics (`_nir_build_ballot`, `_nir_build_reduce`, `_nir_build_inclusive_scan`, `_nir_build_exclusive_scan`, `_nir_build_shuffle*`, `_nir_build_quad_*`, `nir_load_subgroup_size` at `L8377, L8456`).
- **Gap in NativeMetal**: Sets `meta_.uses_subgroups = true`, but NEVER sets `b_.shader->info.min_subgroup_size = 32`, `max_subgroup_size = 32`, or `api_subgroup_size = 32`, and has no detection for `simdgroup_matrix`. On GFX12 (where default `cs_wave_size = 64`), compiling a Metal `simd_*` shader as Wave64 silently breaks 32-lane `simd_ballot`, lane-index math, and MLX/MPS kernels!
- **GFX12 Disposition**:
  - Introduce explicit `meta_.requires_simdgroup_32` flag in `GmAirReflectionMeta` (and `AirEntryPointMeta` during metadata extraction).
  - Set `requires_simdgroup_32 = true` whenever a function uses ANY `simd_*`, `quad_*`, `threads_per_simdgroup`, `simdgroup_index_in_threadgroup`, `thread_index_in_simdgroup`, `simdgroups_per_threadgroup`, `simdgroup.barrier`, or `simdgroup_matrix*`.
  - When `requires_simdgroup_32 == true`, explicitly set `b_.shader->info.min_subgroup_size = 32`, `b_.shader->info.max_subgroup_size = 32`, `b_.shader->info.api_subgroup_size = 32` (both CS and FS!). When `false`, leave `0` so hoisted Mesa GFX12 wave-size selection (Wave64 default + `GARNET_GFX12_CS_DIVERGENT_WAVE32`) applies.

### Category 10: Compute `local_size` & `GridSize` (`nir_load_base_workgroup_id` Hijack — CRITICAL Decision 6)
- **Exact locations**:
  - `air_to_nir.cpp:520-542`: Comment references `IR3_DP_CS(local_group_size_x..z)`; sets `workgroup_size_variable = true` when no override or `reqd_workgroup_size`.
  - `air_to_nir.cpp:3621-3629`: `AirArgKind::GridSize` emits `nir_load_base_workgroup_id(&b_, 32)` and selects `bg != 0 ? bg : num_workgroups * workgroup_size`.
- **GFX12 Disposition**:
  - `nir_load_base_workgroup_id` is NOT `threads_per_grid` on AMD (`ac_nir_lower_intrinsics_to_args` maps it to `base_workgroup_id`, which is always 0 for non-base dispatches).
  - Read `threads_per_grid` (`uvec3`) from the Stage Binding Table (`GM_AIR_STAGE_TABLE_SLOT`, dedicated `grid_size` offset) or a clean `nir_load_workgroup_size` × `nir_load_num_workgroups` when uniform, and wire `meta_.uses_grid_size = true` + single-variant `partial_threadgroups` bounds-guard lowering in M1 (strictly honoring Decision 6: NEVER set hardware `GM_GFX12_DISP_PARTIAL_TG_EN`).

### Category 11: Adreno VFD / VPC / SP / `ir3_nir` / GMEM Stage I/O Workarounds
- **Exact locations**:
  - `air_to_nir.cpp:3446-3505`: `PointCoord` (`VARYING_SLOT_PNTC`), `LayerId` (`VARYING_SLOT_LAYER`), `ViewportIndex` (`VARYING_SLOT_VIEWPORT`), `PrimitiveId` (`VARYING_SLOT_PRIMITIVE_ID` comment cites `tu_shader.cc:248 / ir3_compiler_nir.c:5129`).
  - `air_to_nir.cpp:3506-3554`: `RenderTargetInput` (`[[color(i)]]`) lowered to non-bindless `SB6_FS_TEX` slot `0..7` for Adreno GMEM `TILE6_2 @ GMEM_BASE` (`tu_shader.cc:536`).
  - `air_to_nir.cpp:3636-3659`: VS input `<32-bit` widened to 32-bit (`VFD_DEST_CNTL_INSTR` workaround).
  - `air_to_nir.cpp:3703-3729`: FS flat `<32-bit` varying widened to 32-bit (`ir3_nir.c:1012-1018` `flat.b` workaround).
  - `air_to_nir.cpp:8548-8551`: Reserve `driver_location base=0` for `VARYING_SLOT_POS` (`ir3` `lower_binning` workaround).
  - `air_to_nir.cpp:8615-8631`: VS output `<32-bit` widened to 32-bit (`SP_VS_OUTPUT_REG` workaround).
  - `air_to_nir.cpp:8673-8674`: Dense FS `idx.base` (`ir3_find_output_regid` `FRAG_RESULT_DEPTH` collision workaround).
- **GFX12 Disposition**:
  - Delete `binning_pass` (`NM_AIR_FLAG_BINNING_PASS`) — IMR GPUs have no TBDR VSC binning VS.
  - For `RenderTargetInput` (`[[color(i)]]`), bind via Garnet's Stage Binding Table descriptor slot `GM_AIR_FB_FETCH_SLOT_BASE + rt_idx` (instead of Adreno non-bindless `SB6_FS_TEX` GMEM hack), paired with POPS / interlock semantics in M2.
  - Keep 32-bit widening on VS inputs/outputs and FS flat varyings gated behind `compiler_opts_.widen_io_to_32` (default `true` for M0 safety, switchable to native 16-bit GFX12 I/O in M2 once VS→FS linkage is live).

### Category 12: Coordinate Space, Clip-Z, Y-Flip, Winding, `PointCoord` (P1-12)
- **Exact locations**: `air_to_nir.cpp:3432-3460, 8632-8635, 8710-8750`.
- **Finding**: Zero Y-flip or Z-remap exists inside `air_to_nir.cpp`; `NativeMetal` performed Y-flip, viewport scale, winding inversion, `PointCoord` origin, and depth clip/clamp inside Adreno `ir3_pipeline.cpp` + `pm4-a740`.
- **GFX12 Disposition**: Keep `gm_air_to_nir` emitting clean, unmodified Metal clip/window coordinates; enforce the full Metal Graphics Semantics Checklist (negative `PA_CL_VPORT_YSCALE`, `DX_CLIP_SPACE_DEF=1`, inverted front-face winding, provoking vertex, `point_coord` upper-left origin, `clip_distance[8]`, depth clip/clamp) in M2 GFX12 `ac_nir` + PM4 rasterizer state.

### Category 13: `ir3` Instruction Workarounds (Shared Atomics, FP16 `ddx`/`ddy`, Atomic NAND)
- **Exact locations**:
  - `air_to_nir.cpp:6122-6130`: Folds `shared_base + off` into `src[0]` (`idx.base = 0`) because `ir3` ignored `base` on `shared_atomic`. Valid & clean on GFX12.
  - `air_to_nir.cpp:7217-7238`: Widens FP16 `ddx`/`ddy` to FP32 because `ir3` hardcoded `cat5.type = TYPE_F32`. Safe on GFX12; gate on `compiler_opts_.widen_f16_derivs` (default `true`, safe with `ac_nir`'s `scalarize_ddx = true`).
  - `air_to_nir.cpp:9387`: Rejects LLVM `AtomicRmw` opcode 4 (NAND). Keep fail-closed rejection on GFX12.

### Category 14: `ir3_spill.c` Budget & Adreno Reflection/CABI Structs
- **Exact locations**: `air_to_nir.hpp:126, 159-187`; `air_to_nir_cabi.h:2-430, 595`.
- **GFX12 Disposition**: Replace `ir3_spill_matrix_limit_for_stage` with backend-neutral `gm_air_block_def_budget` (configurable DoS ceiling; ACO does not allocate an `O(B×D)` spill matrix). Replace Adreno `NmAirReflection` / `NmAirIoSlot` / `NmAirBinding` with clean Garnet `GmAir*` reflection types containing zero Adreno/A6XX/VPC/IR3 register fields.

### Category 15: Unimplemented Metal 3/4 Features (Fail-Closed `UNSUPPORTED(reason)`)
- **Exact locations**: `air_to_nir.cpp:4023, 4064, 4114, 4731, 5515, 8758-8768` (`bfloat16`) + absent handling in `air_metadata.cpp` & `air_to_nir.cpp`.
- **GFX12 Disposition**: Explicitly detect and fail closed with `GM_AIR_ERR_UNSUPPORTED` and structured `UNSUPPORTED(<feature>)` diagnostics for:
  1. `bfloat16` (`TypeKind::BFloat16`)
  2. `air.simdgroup_matrix_*` (also flags `requires_simdgroup_32 = true` in metadata!)
  3. `air.tensor*` / `mpp::tensor_ops::matmul2d`
  4. `!air.mesh` / `!air.object` entry points & mesh intrinsics
  5. Tessellation (`air.patch*` / `air.position_in_patch`)
  6. Hardware Ray Tracing (`air.acceleration_structure`, `air.intersect_*`, `air.intersection_function_table`)
  7. Indirect Command Buffers (`air.indirect_command_buffer`, `air.render_command`, `air.compute_command`)
  8. Barycentrics (`air.barycentric_coord`), pull-model interpolation, vertex amplification (`air.amplification_id`)
  9. `air.simd_shuffle_and_fill_*`

---

## 3. S2 Structurizer Verdict (`air_to_nir.cpp` vs Mesa `nir_lower_goto_ifs`)

### Primary-Source Evidence (`UniXNU/NativeMetal@677cdbbb:src/air_to_nir.cpp:12044-14693`)

Opus P0-4 raised a critical S2 stop-loss risk based on a high-level summary ("cyclic CFGs emit a `nir_loop` + balanced binary-tree PC switch"), worrying that MLX `steel_gemm_fused` and path-tracing kernels would degrade into PC-switch state machines that break ACO loop analysis, uniformity analysis, unrolling, and EXEC-mask management.

**Direct inspection of `air_to_nir.cpp:12044-14693` proves that `NativeMetal@677cdbbb` has ALREADY evolved far beyond a naive PC-switch loop:**

1. **SCCP Pre-Pass (`L12380-12927`)**: Runs Sparse Conditional Constant Propagation over executable edges BEFORE CFG graph construction, pruning dead function-constant-guarded branches and dead loops even inside cyclic CFGs.
2. **Post-Dominator Structured DAG Emitter (`emit_structured_dag`, `L13244-14052`)**:
   - Computes the exact immediate post-dominator tree (`ipdom`) over supernodes (`L13310-13332`).
   - Emits **true nested `nir_push_if` / `nir_push_else`** for conditional branches (`L13777-13830`) and **mutually-exclusive nested `if / else-if / else`** for `InstKind::Switch` up to 16 arms (`L13900-14031`).
   - Handles loop **early-`break` / early-`continue`** directly (`L13675-13684, L13713-13754, L13801-13810`), including raymarch **triangle-with-early-exit** (`if (hit) { if (++hits >= max) break; } next_step;`, `L13832-13897`) with zero `pc_var` dispatch and real `nir_jump_break` / `nir_jump_continue`!
   - Falls back to `pc_var` ONLY on unstructured multi-entry diamonds/switches, bounded strictly to `ipdom[u]` with immediate structured resumption (`L13431-13536, L14033-14046`).
3. **Reducible Cyclic CFG Decomposition (`L14100-14472`)**:
   - Computes exact bitset **dominators** (`L14112-14143`) and extracts all **natural loops** (`u -> h` backedges where `h` dominates `u`, `L14145-14163`).
   - Verifies laminar loop nesting (`L14286-14327`), collapses maximal child loops into `SuperNode`s (`L14336-14397`), and emits **true nested `nir_push_loop` + `nir_loop_add_continue_construct`** (`L14406-14418`), invoking `emit_structured_dag` for each loop body!
4. **Irreducible CFG Tarjan SCC Decomposition (`L14474-14685`)**:
   - Decomposes irreducible regions into Tarjan SCCs in topological order.
   - Emits acyclic singleton SCCs outside any loop; peels single-entry cyclic SCCs recursively as nested `nir_loop`s (`L14613-14636`).
   - Uses a balanced-binary-tree `pc_var` `nir_loop` **ONLY** for genuinely multi-entry irreducible SCCs (`L14656-14684`), and fails closed if any such multi-entry SCC contains a convergent op (barrier, subgroup, or derivative, `L14638-14644`).

### Remaining Caveats to Watch Under ACO (GFX12)

| Caveat | Mechanism in `air_to_nir.cpp` | ACO / GFX12 Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| **A. Synthetic `pc_var` writes on structured loop edges** | `L13676, L13681, L13728, L13749` write `pc_var` before `nir_jump_break`/`continue`, and `L14410-14415` emits a tail guard `if (pc_var != ch) break;` if the loop body does not end in a jump. | On single-exit reducible loops (MLX `steel_gemm_fused`, GEMM/conv K-loops), `nir_lower_vars_to_ssa` + `nir_opt_constant_folding` + `nir_opt_dead_cf` + `nir_opt_dce` **completely eliminates `pc_var`**, yielding a pristine canonical `nir_loop`. | Mandatory NIR cleanup sequence right after `gm_air_to_nir`: `nir_lower_vars_to_ssa` → `nir_opt_copy_prop` → `nir_opt_constant_folding` → `nir_opt_dead_cf` → `nir_opt_dce`. Verify 0 `cfg_pc` references remain in S2 test! |
| **B. Multi-exit loops (`break` to 2+ distinct post-loop targets)** | Path-tracing loops with distinct miss/hit exit blocks write `pc_var = exit_bb` before `nir_jump_break`, then dispatch `if (pc == A) ... if (pc == B)` after the loop up to `ipdom[loop]`. | The **hot loop body itself IS a native `nir_loop`** (full ACO loop/uniformity/unroll support); only the cold post-loop exit dispatch checks 1 extra `pc_var` scalar/vector value. | Acceptable for M0; monitor VGPR/SGPR diff against RADV oracle in S2. |
| **C. Cross-BB SSA & PHIs via `nir_local_variable_create`** | All LLVM PHIs and cross-BB values lower through temp vars (`L11977-12305`). | Relies on `nir_lower_vars_to_ssa` to reconstruct SSA PHIs (including loop induction variables for `nir_opt_loop_unroll`). | Always run `nir_lower_vars_to_ssa` before any ACO or loop pass. |

### Final S2 Verdict

> **VERDICT: PASS / KEEP NATIVE STRUCTURIZER (No immediate swap to `nir_lower_goto_ifs` required).**
>
> `air_to_nir.cpp` (`677cdbbb`) already implements dominator-based natural-loop extraction + immediate-post-dominator structured DAG emission + Tarjan SCC isolation. Standard reducible loops (MLX `steel_gemm_fused`, GEMM/Conv K-loops, raymarch/path-tracing loops) emit **genuine nested `nir_loop`s with real `nir_jump_break`/`nir_jump_continue`**, NOT PC-switch loops.
>
> **Actionable S2 Verification Rule**: Once the full M0 NIR→ACO pipeline runs on MLX `steel_gemm_fused` and a path-tracing loop kernel, assert in NIR dump after `nir_lower_vars_to_ssa + nir_opt_dead_cf + nir_opt_dce` that:
> 1. Every natural loop is a native `nir_loop` with zero `cfg_pc` inside the loop body;
> 2. `ac_shader_config` (VGPR/SGPR/LDS/scratch/wave_size) stays within the M0 RADV differential oracle budget.
>
> Only if real-world multi-entry irreducible kernels fail that check should `nir_lower_goto_ifs` be substituted for Tier 3.
