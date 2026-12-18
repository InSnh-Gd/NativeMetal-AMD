# macOS 26.7.2 Corpus Sweep, RADV Differential Oracle & Cooperative-Matrix Verification

> **Scope**: Empirical verification of the zero-`libLLVM`, zero-SPIR-V (`libvtn`) `AIR -> NIR -> ACO -> GFX12 ISA` compiler against real macOS 26.7.2 system framework `.metallib` archives, real Apple-compiled Metal 2/3 shaders, and a live RX 9060 XT (GFX1200) RADV differential oracle.
> **Release-Blocking / Unverified Status**:
> - **Navi 48 (GFX1201) live hardware execution**: `UNTESTED / RELEASE-BLOCKING` (offline ACO ISA & validation verified on both GFX1200 and GFX1201; live oracle tested on RX 9060 XT / GFX1200 only).
> - **FP8 WMMA (`f8e4m3` / `f8e5m2`)**: `UNTESTED / RELEASE-BLOCKING` (fail-closed `UNSUPPORTED`).
> - **Live numeric 8×8 `simdgroup_matrix` execution**: `UNTESTED / RELEASE-BLOCKING` until bounds-safe 8×8 quadrant masking or 2×2 16×16 tile coalescing lands (current prototype maps 8×8 ops onto GFX12 16×16×16 WMMA for end-to-end codegen proof).

---

## 1. Real macOS 26.7.2 System Framework `.metallib` Sweep

All 25 `.metallib` binaries from macOS 26.7.2 (`SkyLight`, `QuartzCore`, `RenderBox`, `CoreImage`, `MPSCore`, `MPSFunctions`, `MPSImage`, `MPSMatrix`, `MPSNDArray`, `MPSNeuralNetwork`, `MPSRayIntersector`) were verified in-process with Debug `nir_validate_shader` and `ACO_DEBUG=validateir,validatera` (GFX1200):

- **AIR MTLB archives parsed**: **21 / 21 (100.00%)**, 0 parse errors (4 FAT32 precompiled GPU-only binary archives without an AIR slice cleanly skipped).
- **Total functions parsed**: **11,305** (0 crashes, 0 ASan/UBSan leaks).
- **Compute kernels -> GFX12 ACO ISA**: **3,156 / 3,762 (83.89% overall; 3,156 / 3,156 = 100.00% excluding structured `UNSUPPORTED(reason)`)**, 0 fails, 0 crashes.
- **Vertex & fragment shaders -> Debug `nir_validate_shader`**: **243 / 247 (98.38% overall; 243 / 243 = 100.00% excluding 4 `MISSING_LINKED` visible-function refs)**, 0 fails, 0 crashes.

### Key Architectural Decisions Recorded From Corpus Evidence

1. **CoreImage linkable library (`file_type == 1`) `HASH` semantics** (`amd/compiler/gm_mtlb_parser.cpp`):
   - All 18 `file_type == 0` (`MTLFileTypeExecutable`) macOS 26.7.2 archives match `HASH == sha256(wrapper_bytes)` 100%.
   - All 3 `file_type == 1` (`MTLFileTypeCoreImage`: `ci_filters`, `ci_stdlib`, `ci_stdlib_h`) store a non-wrapper content key in `HASH`. `parse_mtlb` enforces strict wrapper SHA-256 on `file_type != 1` while structurally validating `file_type == 1` archives.
2. **Pre-ACO NIR lowering order & scratch threshold** (`amd/compiler/gm_mesa_aco_bridge.cpp`):
   - Running `nir_lower_alu_to_scalar` **before** the fixed-point `nir_opt_algebraic` / `nir_opt_algebraic_late` loops is mandatory because `nir_lower_alu_width` expands `fdot3`/`fdot4` into `nir_op_ffma_weak`, which ACO rejects if left unlowered.
   - Running `nir_normalize_sin_cos` is mandatory for GFX12 ACO `v_sin_f32`/`v_cos_f32` (`nir_op_fsin_normalized_2_pi`/`nir_op_fcos_normalized_2_pi`).
   - Setting `nir_lower_vars_to_scratch` threshold to **64 bytes** (before `nir_lower_indirect_derefs_to_if_else_trees`) prevents exponential if-else tree blowup on large dynamically-indexed local arrays in `MPSNeuralNetwork` convolution kernels (reducing compilation time from >9 minutes to <40 seconds across 894 neural-network kernels with 0 fails).
   - Resolving `nir_texop_descriptor_amd` emitted by `ac_nir_lower_resinfo` directly to the Stage Binding Table `T#`/`V#` SSA handle enables full texture/image dimension queries (`txs` / `image_size`) without a separate Vulkan descriptor pass.

---

## 2. RADV Differential Oracle (Real Apple Metal Compiler, GFX1200)

Compiled via macOS 26.7.2 `MTLCompilerService` (`air64_v28-apple-macosx26.7.0`) and compared against live `RX 9060 XT` (GFX1200) RADV `shaderstats`:

| Kernel (Local Size) | NativeMetal-AMD (Wave / VGPR / SGPR / LDS / Scratch / CodeDW) | RADV Oracle (Wave / VGPR / SGPR / LDS / Scratch / CodeDW) | VGPR Delta | CodeDW Delta |
| :--- | :--- | :--- | ---: | ---: |
| `vec_add` (64×1) | W64 / 12 / 108 / 0 / 0 / 28 | W64 / 12 / 108 / 0 / 0 / 40 | 0.0% | -30.0% |
| `saxpy_const` (64×1) | W64 / 12 / 108 / 0 / 0 / 47 | W64 / 12 / 108 / 0 / 0 / 65 | 0.0% | -27.7% |
| `loop_gemm_tiled` (16×16) | W64 / 12 / 108 / 2048 / 0 / 157 | W64 / 36 / 108 / 1024 / 0 / 232 | -66.7% | -32.3% |
| `simd_ballot_reduce` (64×1) | W32 / 24 / 108 / 0 / 0 / 56 | W32 / 24 / 108 / 0 / 0 / 69 | 0.0% | -18.8% |
| `tex_sample_copy` (8×8) | W64 / 12 / 108 / 0 / 0 / 71 | W64 / 24 / 108 / 0 / 0 / 252 | -50.0% | -71.8% |
| `argbuf_tier1_tier2` (64×1) | W64 / 12 / 108 / 0 / 0 / 51 | W64 / 12 / 108 / 0 / 0 / 148 | 0.0% | -65.5% |
| `atomic_hist` (64×1) | W64 / 12 / 108 / 256 / 0 / 76 | W64 / 12 / 108 / 1024 / 0 / 84 | 0.0% | -9.5% |

- **Structured loop proof (`loop_gemm_tiled`)**: 2 nested `nir_loop`s (depth 2), 0 `cfg_pc` vars, 0 scratch, 12 VGPRs (GFX1200 & GFX1201).
- **Real AIR cooperative-matrix WMMA proof (`simdgroup_mm_f16`, `simdgroup_mm_bf16`)**: Both lower from real Apple `air.simdgroup_matrix_8x8_{init_filled,load,multiply_accumulate,store}` bitcode through `ac_nir_lower_cooperative_matrix` to Wave32, 48 VGPRs, 0 scratch, 225 DW emitting real `v_wmma_f32_16x16x16_f16` and `v_wmma_f32_16x16x16_bf16` instructions on both GFX1200 and GFX1201.
- **Vertex + Fragment (`basic_vs`, `basic_fs`)**: Pass Debug `nir_validate_shader` cleanly.
