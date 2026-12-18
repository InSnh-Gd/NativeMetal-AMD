# NativeMetal-AMD Local Workflow & Governance

## Scope & Upstream Boundary

- **Upstream preservation**: Keep upstream `UniXNU/NativeMetal` directories (`cpp/`, `objc/`, `rust/`, `schema/`, `manifests/`, `linux-busybox/`) untouched unless explicitly syncing upstream changes. All AMD RDNA 4 / GFX12 compiler work lives under `amd/`.
- **GitHub write boundary**: Never push, open PRs, tag, or comment on issues without explicit user permission.
- **Zero-SPIR-V & zero-LLVM runtime contract**: `amd/compiler/` MUST NEVER link or reference `libLLVM`, `libvtn`, `spirv_to_nir`, or emit/embed SPIR-V magic (`0x07230203` / `0x03022307`). Built-in shaders are constructed directly with Mesa `nir_builder` and serialized via Mesa `nir_serialize`.

## Codebase Navigation & Modularity

- **Architecture & invariants first**: Before modifying any lowering pass, ABI layout, or Mesa bridge code, read `amd/STRUCTURE.md` and `amd/docs/INVARIANTS.md`.
- **No monolithic `.cpp` files**: Keep every implementation file under `amd/compiler/` focused on a single subsystem responsibility and under **3,500 lines**. Shared private state belongs in a subdirectory `*_internal.h` header while public APIs remain stable in top-level `amd/compiler/gm_*.h` headers and listed in `amd/compiler/sources.mk`.
- **Feature preservation**: Never silently disable or delete existing lowering features, fail-closed checks, or kill-switches (`GARNET_NO_SIMD_WMMA=1`), and never add fake-success stubs. Record new bugfix invariants permanently in `amd/docs/INVARIANTS.md` alongside a regression test in `amd/tests/`.

## Public Repository Hygiene & Verification Gates

- **Hygiene gate**: Run `amd/tools/check-hygiene.sh` before every commit. Never put private home paths, usernames, RFC 1918 IP addresses, hardcoded Homebrew prefixes, legacy `C64_*` variables, or internal plan labels in tracked files.
- **Dual-Mesa verification**: Every compiler change MUST pass on **both** Debug Mesa (`nir_validate_shader` active) and Release Mesa (`-DNDEBUG`) with `ACO_DEBUG=validateir,validatera`, plus ASan+UBSan on `test_air_parser` and `fuzz_bitcode_reader_standalone`.
  - Linux (NixOS): wrap builds in `nix-shell -p clang gnumake python3 llvm libdrm libelf zstd zlib --run "..."` with `NIX_HARDENING_ENABLE=""` for `-O0` Debug targets.
  - Run `make -C amd/tests CXX=clang++ MESA_SRC=... MESA_BUILD_DEBUG=... MESA_BUILD_RELEASE=... test abi-debug abi-release e2e-debug e2e-release features-debug features-release graphics-debug graphics-release ai-wmma-debug ai-wmma-release`.
