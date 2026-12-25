# NativeMetal-AMD

Standalone AMD RDNA 4 (GFX1200 / GFX1201) fork of [`UniXNU/NativeMetal`](https://github.com/UniXNU/NativeMetal) implementing a C++20 `AIR -> NIR -> ACO -> GFX12 ISA` compiler pipeline without `libLLVM` or SPIR-V (`libvtn`) for [GarnetRX](https://github.com/InSnh-Gd/GarnetRX).

## Provenance & Licensing

- **Upstream provenance**: Forked from `UniXNU/NativeMetal` (`677cdbbbf86035ee912ffb716b95d8339c5664fe`). Upstream Adreno sources (`cpp/`, `objc/`, `rust/`, `schema/`, `tools/`) remain unmodified for clean upstream rebasing.
- **License**: `BSD-2-Clause-Patent` (preserved intact in [`LICENSE`](LICENSE) and per-file SPDX headers across `amd/compiler/`). The standalone Mesa 27 NIR/ACO bridge (`amd/compiler/gm_mesa_aco_bridge.{h,cpp}`) is MIT-licensed.

## AMD GFX12 Compiler Layout (`amd/`)

- `amd/compiler/`:
  - `gm_mtlb_parser.{h,cpp}`: Apple `.metallib` (MTLB) and FAT32 universal container parser with SHA-256 verification and bounds checks.
  - `gm_bitcode_reader.{h,cpp}`: standalone LLVM bitstream reader without `libLLVM` (opaque and typed pointers, `STRTAB_BLOCK`, DoS ceilings).
  - `gm_air_module.h`, `gm_air_metadata.{h,cpp}`: Apple AIR metadata extractor (`!air.kernel`, `!air.vertex`, `!air.fragment`, `!air.function_constants`, Metal `simdgroup=32` detection).
  - `gm_air_to_nir.{h,cpp}`: backend-neutral C++20 AIR-to-NIR frontend driven by Mesa `ac_nir_set_options()` (64 KiB GFX12 LDS, K$-coherent `device` vs `constant` access qualifiers, explicit fail-closed `UNSUPPORTED` diagnostics).
  - `gm_mesa_aco_bridge.{h,cpp}`: C++20 <-> Mesa 27 ABI lock (`garnet_mesa_abi_flags.h`), post-AIR NIR cleanup (`nir_lower_continue_constructs` + `nir_lower_vars_to_ssa` + dead-CF/DCE), Stage Binding Table descriptor lowering, hoisted `ac_nir_choose_subgroup_size` / `ac_nir_lower_cooperative_matrix`, and direct `aco_compile_shader` invocation.
- `amd/tests/`:
  - `test_air_parser.cpp`: ASan+UBSan unit tests for MTLB, bitcode, metadata, and fail-closed diagnostics.
  - `fuzz_bitcode_reader.cpp`: ASan+UBSan standalone and `libFuzzer` harness for untrusted `.metallib` / bitcode inputs.
  - `test_mesa_nir_aco_abi.cpp`: C++20 <-> Mesa C struct ABI lock, Wave64/Wave32 policy, and GFX1200/GFX1201 codegen verification.
  - `test_air_to_aco_e2e.cpp` + `fixtures/air_e2e_kernels.ll`: full end-to-end `.metallib` -> `AIR` -> Debug `nir_validate_shader` -> `ACO_DEBUG=validateir,validatera` GFX1200/GFX1201 ISA verification (vector add, reducible loop `nir_loop` structurization check, `air.simd_ballot` Wave32 lock) plus FP16/BF16 `16x16x16` cooperative matrix `v_wmma_f32_16x16x16_{f16,bf16}` offline codegen proof.
  - `test_corpus_and_oracle.cpp`: framework `.metallib` corpus sweep and real MSL compiler / RADV differential oracle verification harness.
- `amd/docs/ir3-to-gfx12-audit.md`: IR3/Adreno implicit assumption audit and structurizer evaluation for GFX12.

## Offline Build & Verification

```bash
cd amd/tests

# 1. Standalone parser and bitcode fuzzer tests (without Mesa, ASan + UBSan)
make test fuzz
make fuzz-libfuzzer

# 2. Full E2E AIR -> NIR -> ACO GFX1200/GFX1201 + WMMA tests against Mesa 27 builds (without libvtn)
make MESA_SRC=/path/to/mesa \
     MESA_BUILD_DEBUG=/path/to/mesa-build/debug \
     MESA_BUILD_RELEASE=/path/to/mesa-build/release \
     E2E_SAN_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
     abi-debug abi-release e2e-debug e2e-release
```
