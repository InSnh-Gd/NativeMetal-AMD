# NativeMetal-AMD GFX12 Compiler Structure (`amd/`)

`amd/` implements Garnet's zero-`libLLVM`, zero-SPIR-V, C++20 native `AIR -> Mesa NIR -> ACO -> GFX12 ISA` compiler targeting AMD RDNA 4 (`CHIP_GFX1200` / Navi 44 and `CHIP_GFX1201` / Navi 48).

Public headers stay flat under `amd/compiler/gm_*.h`, and the canonical compilation-unit list is maintained in `amd/compiler/sources.mk` so both `amd/tests/Makefile` and downstream Garnet builds stay synchronized.

## Public Headers (`amd/compiler/`)

| Header | Responsibilities |
| --- | --- |
| `gm_mtlb_parser.h` | Apple `MTLB` Metal library container parser (`MTLB` / fat32, SHA-256 function index, fail-closed bounds checks). |
| `gm_air_module.h` | In-memory LLVM/AIR IR data model (types, layouts, constants, globals, functions, basic blocks, instructions, metadata). |
| `gm_bitcode_reader.h` | Zero-`libLLVM` LLVM/AIR bitcode stream decoder entrypoint (`parse_air_bitcode`). |
| `gm_air_metadata.h` | Apple AIR metadata extractor (`!air.kernel`, `!air.vertex`, `!air.fragment`, function constants, inline samplers, `simdgroup=32` detection). |
| `gm_air_mpp.h` | Verified MPP matrix multiply shape, input type, output precision and logical SIMD group count. |
| `gm_air_to_nir.h` | Backend-neutral AIR-to-NIR lowering interface, Stage Binding Table slot contract, reflection metadata, and lowering options. |
| `gm_mesa_aco_bridge.h` | Compile-time Mesa 27 C++20 struct ABI locks, GFX12 16-SGPR compute ABI, software partial-threadgroup lowering, NIR/ACO compilation, `nir_serialize`/`nir_deserialize`, and WMMA coalescing. |
| `gm_mesa_gfx_bridge.h` | GFX12 NGG vertex and pixel shader I/O linking, attribute ring ABI, VS/FS ACO compilation, and standalone VS prolog / PS prolog / PS epilog parts. |
| `gm_air_log.{h,cpp}` | Records that `os_log` in a shader writes, and the string constants that the driver prints them with. |
| `gm_vertex_format.h` | The vertex format enum shared by the graphics bridge and kernel stage input. |
| `gm_vertex_fetch.h` | Vertex format decoding and the bounded buffer fetch, inline NIR builders shared by vertex, tessellation and kernel stage input. |
| `gm_nir_meta_compute.h` | Pure `nir_builder` compute meta shaders (blit/copy/fill, Metal 4 indirect/arg-summary, WMMA GEMM, MLFG, denoisers, MPS Conv2D). |
| `gm_nir_meta_gfx.h` | Pure `nir_builder` graphics meta shaders (fullscreen triangle, MSAA resolves, color/depth clears). |
| `sources.mk` | Canonical Make/shell-consumable source lists (`AIR_FRONTEND_SRCS`, `ACO_BRIDGE_SRCS`, `GFX_BRIDGE_SRCS`, `META_COMPUTE_SRCS`, `META_GFX_SRCS`). |

## Modular Implementation Units (`amd/compiler/`)

### 1. Container & Metadata Frontend (flat small units)
- `gm_mtlb_parser.cpp`: `MTLB` header, section directory, and function bitcode slice parser.
- `gm_air_mpp.cpp` checks whole-kernel MPP data flow before the Metal runtime selects an existing WMMA builder.
- `gm_air_metadata.cpp`: Apple AIR entry-point, resource binding, function-constant, and simdgroup-requirement extraction.

### 2. LLVM/AIR Bitcode Reader (`amd/compiler/bitcode/`)
| Unit | Responsibilities |
| --- | --- |
| `gm_bitcode_internal.h` | Bitstream IDs, `AbbrevOp`/`AbbrevDef`/`Record`, `BitReader`, and `BitcodeParser` declaration. |
| `gm_bitcode_stream.cpp` | Bit-level reader, VBR/Char6/Blob decoding, abbreviation parsing, block walker, `BLOCKINFO`, and `STRTAB`. |
| `gm_bitcode_tables.cpp` | `TYPE`, `CONSTANTS`, `METADATA`, `VALUE_SYMTAB`, and `MODULE` block decoders. |
| `gm_bitcode_func.cpp` | `FUNCTION` block instruction decoder, memoized type size/align layout cache, and `parse_air_bitcode()`. |

### 3. AIR-to-NIR Lowerer (`amd/compiler/air_to_nir/`)
| Unit | Responsibilities |
| --- | --- |
| `gm_air_to_nir_internal.h` | Private `PointerRef`, `AirVal`, `LocalPtrSlot`, `SpillSlot`, and `AirToNirLowerer` class definition. |
| `gm_air_to_nir_driver.cpp` | Top-level `run()`, redundant `u8` txf cast cleanup, Tier-1 argbuf pointer promotion, and `lower_air_to_nir()`. |
| `gm_air_to_nir_stitch.cpp` | Cross-module helper inlining, type remapping (`remap_val_types`), stitch graph resolution/inlining, and standalone stitch entrypoint. |
| `gm_air_to_nir_types_args.cpp` | Type/vector/`bfloat16` queries, dynamic threadgroup layout, and entry argument binding (buffers, textures, samplers, tensors, sysvals). |
| `gm_air_to_nir_constants.cpp` | Zero/scalar/aggregate constant materialization, global pointer materialization, constant flattening, `get_val()`, and function constant loading. |
| `gm_air_to_nir_mem_cast.cpp` | GEP calculation, Tier-1/Tier-2 argument-buffer pointer resolution, loads, stores, casts (including `bfloat16`), and atomics. |
| `gm_air_to_nir_tex_img.cpp` | Texture sample/fetch/read/write/query lowering (`1D`/`2D`/`2DArray`/`3D`/`Cube`/`Buffer`) and tile imageblock ops. |
| `gm_air_to_nir_intrinsics.cpp` | Scalar/vector math, `bfloat16` math intrinsics, bit manipulation, barriers, and subgroup/quad shuffles & reductions. |
| `gm_air_to_nir_wmma_tensor.cpp` | `classify_entry_tensor_slots` entry-slot semantics (`DATA_VA` vs `GPU_DESCRIPTOR_272`) and `air.tensor.*` / `air.tensor_ops.*` descriptor lowering. |
| `gm_air_to_nir_simd_matrix.cpp` | 8x8 simdgroup matrices: per-thread layout, hardware and software products, loads, stores and thread arrays. |
| `gm_air_to_nir_tensor_ops.{h,cpp}` | Metal tensor views: bound and argument-buffer descriptors, sliced handles and shader-allocated inline tensors; extent, stride, element, vector and slice intrinsics; constant sizes of tensor objects on the stack. |
| `gm_air_to_nir_tensor_matmul.cpp` | `mpp::tensor_ops::matmul2d` over those views: tile split between simdgroups, WMMA and scalar paths, cooperative tensors and their reductions. |
| `gm_air_to_nir_tensor_products.cpp` | Products without a matrix instruction (FP32, mixed floats, wide integers), and cooperative operands that move between threads. |
| `gm_air_to_nir_tensor_conv.cpp` | `mpp::tensor_ops::convolution2d` over tensor views and its cooperative results. |
| `gm_air_to_nir_mesh_tess_tile.cpp` | Metal 3 `!air.object` (`MESA_SHADER_TASK`), `!air.mesh` (`MESA_SHADER_MESH`, 512->256 primitive split/limit contract), Post-Tessellation Vertex (`MESA_SHADER_TESS_EVAL`), `!air.tile` LDS imageblock lowering, and kernel `[[stage_in]]` attributes. |
| `air_to_nir/gm_air_to_nir_log.cpp` | `air.os_log`: appends one record to the log buffer of the command buffer. |
| `gm_air_to_nir_rt.cpp` | Metal Hardware Ray Tracing frontend (`air.ray_*`, `air.intersector_*`, `air.intersect_*`, `air.acceleration_structure_*`, IFT/VFT dual-strategy inline vs ACO indirect call lowering). |
| `gm_air_to_nir_rt_cm.cpp` | Analytic sidecar ray-curve and ray-motion-blur intersection emitters (`'RTCV'`, `'RTMG'`, `'RTMT'`). |
| `gm_air_to_nir_insts.cpp` | Stage output emission and non-terminator LLVM instruction lowering (`BinOp`, `UnOp`, `Cast`, `Cmp`, `Select`, `Shuffle`, `Extract`/`Insert`, `Call`). |
| `gm_air_to_nir_ptr_prepass.cpp` | Spill-slot construction, constant pointer chain tracing, and pre-CFG pointer provenance analysis (`run_ptr_prepass`). |
| `gm_air_to_nir_sccp.cpp` | Sound Sparse Conditional Constant Propagation (SCCP) FC-pruning pre-pass (`run_cfg_sccp`, `eval_sccp_val`). |
| `gm_air_to_nir_cfg.cpp` | Structured control-flow, reducible loop, switch, and cross-BB PHI reconstruction (`lower_function`). |

### 4. Mesa NIR/ACO Compute Bridge (`amd/compiler/aco_bridge/`)
| Unit | Responsibilities |
| --- | --- |
| `gm_mesa_aco_internal.h` | Shared internal callback struct and ABI helpers. |
| `gm_mesa_aco_target_partial.cpp` | GFX12 target init (`glsl_type_singleton_init_or_ref`), ABI snapshot, wave-size policy, post-AIR NIR cleanup, and software partial-threadgroup lowering. |
| `gm_mesa_aco_descriptors.cpp` | 16-SGPR compute argument ABI builder and Stage Table / inline-SGPR / Tier-2 clamped descriptor lowering (preserving K$ coherence). |
| `gm_mesa_aco_compile.cpp` | Compute NIR optimization & ACO lowering pipeline, `nir_serialize`/`nir_deserialize`, and `gm_mesa_opt_wmma_coalesce()`. |
| `gm_mesa_aco_fsr3.cpp` | Reusable FSR 3.1.6 pre-ACO deref-to-Stage-Table lowering adapter (`gm_mesa_lower_fsr3_nir_for_gfx12()`) with zero `libvtn` / zero SPIR-V. `gm_fsr3_slots.h` maps buffer bindings to Stage Table slots for both compiler and runtime. |
| `gm_mesa_aco_rt.cpp` | GFX12 BVH8 dual-stack ray query lowering (single-level HW LDS `bvh_stack_rtn_amd` vs multi-level MLAS software scratch/LDS stack) and ACO native indirect-call IFT/VFT validator & builder. |

### 5. Mesa NIR/ACO GFX12 Graphics Bridge (`amd/compiler/gfx_bridge/`)
| Unit | Responsibilities |
| --- | --- |
| `gm_mesa_gfx_internal.h` | Internal graphics callback struct and VS/PS argument/lowering helpers. |
| `gm_mesa_gfx_abi_io.cpp` | ACO binary callback, GFX12 NGG VS / PS argument layouts, `SPI_SHADER_COL_FORMAT` mapping, and VS-to-PS I/O linking. |
| `gm_mesa_gfx_lower.cpp` | GFX12 NGG vertex & pixel shader NIR lowering and full paired `gm_mesa_compile_graphics_gfx12()` compilation (`wgp_mode = false`). |
| `gm_mesa_gfx_ordered.cpp` | Ordered section of pixel shaders with raster order groups. |
| `gm_mesa_gfx_mesh_tess.cpp` | GFX12 Task (`ac_nir_lower_task_outputs_to_mem`), NGG Mesh (`ac_nir_lower_mesh_inputs_to_mem` + `ac_nir_lower_ngg_mesh`, 256-prim cap), and NGG TES (`ac_nir_lower_tes_inputs_to_mem`) compilation. |
| `gm_mesa_gfx_parts.cpp` | Standalone GFX12 VS prolog, PS prolog, and PS epilog part compilation. |

### 6. Pure `nir_builder` Meta Shaders (`amd/compiler/meta_compute/` & `gm_nir_meta_gfx.cpp`)
| Unit | Responsibilities |
| --- | --- |
| `meta_compute/gm_nir_meta_internal.h` | Shared Stage-Table slot handle, SSBO helper, and workgroup/subgroup shared-memory barrier builders. |
| `meta_compute/gm_nir_meta_blit.cpp` | Vectorized `buffer_copy`, `buffer_fill`, and generic `image_copy` compute meta shaders. |
| `meta_compute/gm_nir_meta_mtl4.cpp` | Metal 4 `mtl4_indirect_threads` (24B -> 12B) and `arg_summary` canonical `nir_builder` shaders. |
| `meta_compute/gm_nir_meta_ai_fx.cpp` | GFX12 Wave32 16x16x16 WMMA `mlx_gemm_wmma` (FP16/BF16/INT8/UINT8/FP8 E4M3/FP8 E5M2, NN/NT/TN/TT, bias+ReLU), `mlfg_wmma_block`, `spatial_denoise`, `temporal_denoise`, and `mps_conv2d_wmma`. |
| `meta_compute/gm_nir_meta_icb.cpp` | Class A pure `nir_builder` GPU ICB PM4 expanders (`icb_expand_compute` 56-dw / `icb_expand_draw` 96-dw, `PARTIAL_TG_EN=0`, multi-dw `NOP` fail-closed slots, IB chain tail). |
| `gm_nir_meta_gfx.cpp` | Fullscreen triangle, MSAA resolve, and color/depth clear graphics meta shaders. |

## Verification & Governance (`amd/tests/`, `amd/docs/`, `amd/tools/`)

- `amd/tests/Makefile`: Builds and runs parser, fuzzer, ABI, E2E, compute features, GFX12 graphics, and AI/WMMA/Metal 4 suites on both Debug and Release Mesa.
- `amd/docs/INVARIANTS.md`: Permanent compiler invariants and regression test index.
- `amd/tools/check-hygiene.sh`: Public-hygiene, zero-SPIR-V/zero-LLVM, and file-size ceiling CI check.
