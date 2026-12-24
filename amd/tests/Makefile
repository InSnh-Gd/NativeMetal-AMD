# SPDX-License-Identifier: BSD-2-Clause-Patent
# Build & test harness for NativeMetal-AMD (zero-libLLVM, zero-SPIR-V AIR -> NIR -> ACO GFX12).

CXX ?= clang++
LLVM_AS ?= llvm-as
CXXFLAGS ?= -std=gnu++20 -O2 -g -Wall -Wextra -Werror
SAN_FLAGS ?= -fsanitize=address,undefined -fno-omit-frame-pointer

MESA_SRC ?=
MESA_BUILD_DEBUG ?=
MESA_BUILD_RELEASE ?=

COMPILER_DIR := ../compiler
include $(COMPILER_DIR)/sources.mk

BRIDGE_SRC := $(ACO_BRIDGE_SRCS)
GFX_BRIDGE_SRC := $(GFX_BRIDGE_SRCS)
META_SRC := $(META_COMPUTE_SRCS)
META_GFX_SRC := $(META_GFX_SRCS)

MESA_INC_FLAGS = \
	-isystem $(1) \
	-isystem $(1)/src \
	-isystem $(1)/src/compiler \
	-isystem $(1)/src/compiler/nir \
	-isystem $(1)/src/amd/common \
	-isystem $(MESA_SRC)/include \
	-isystem $(MESA_SRC)/src \
	-isystem $(MESA_SRC)/src/compiler \
	-isystem $(MESA_SRC)/src/compiler/nir \
	-isystem $(MESA_SRC)/src/amd \
	-isystem $(MESA_SRC)/src/amd/common \
	-isystem $(MESA_SRC)/src/amd/common/nir \
	-isystem $(MESA_SRC)/src/amd/compiler

MESA_SYS_LIBS ?= -ldrm -ldrm_amdgpu -lz -lzstd -lelf -lpthread -ldl -lm

.PHONY: all test fuzz fuzz-libfuzzer fixtures e2e-debug e2e-release abi-debug abi-release corpus-debug features-debug features-release graphics-debug graphics-release ai-wmma-debug ai-wmma-release m4a-debug m4a-release m4b-debug m4b-release bary-debug bary-release clean

all: test

fixtures/air_e2e_kernels.bc: fixtures/air_e2e_kernels.ll
	$(LLVM_AS) $< -o $@

fixtures/air_section1_intrinsics.bc: fixtures/air_section1_intrinsics.ll
	$(LLVM_AS) $< -o $@

TENSOR_FIXTURES := $(addprefix fixtures/air_tensor_,read_3d.bc write_2d.bc copy_2d.bc strided.bc negative.bc ops.bc fused_mlp.bc forms.bc access.bc mesh.bc) fixtures/air_simd_matrix.bc

fixtures/air_tensor_%.bc: fixtures/air_tensor_%.ll
	$(LLVM_AS) $< -o $@

fixtures/air_simd_matrix.bc: fixtures/air_simd_matrix.ll
	$(LLVM_AS) $< -o $@

fixtures/air_mpp_matmul.bc: fixtures/air_mpp_matmul.ll
	$(LLVM_AS) $< -o $@

fixtures/air_m3_ai_wmma_mtl4.bc: fixtures/air_m3_ai_wmma_mtl4.ll
	$(LLVM_AS) $< -o $@

fixtures/air_m4a_mesh_tess_tile.bc: fixtures/air_m4a_mesh_tess_tile.ll
	$(LLVM_AS) $< -o $@

fixtures/air_m4b_rt.bc: fixtures/air_m4b_rt.ll
	$(LLVM_AS) $< -o $@

fixtures/air_tess_stage_in.bc: fixtures/air_tess_stage_in.ll
	$(LLVM_AS) $< -o $@

fixtures/air_os_log.bc: fixtures/air_os_log.ll
	$(LLVM_AS) $< -o $@

fixtures/air_kernel_stage_in.bc: fixtures/air_kernel_stage_in.ll
	$(LLVM_AS) $< -o $@

fixtures/air_icb_render_commands.bc: fixtures/air_icb_render_commands.ll
	$(LLVM_AS) $< -o $@

fixtures/air_icb_compute_commands.bc: fixtures/air_icb_compute_commands.ll
	$(LLVM_AS) $< -o $@

fixtures/air_icb_compute_commands_bad.bc: fixtures/air_icb_compute_commands_bad.ll
	$(LLVM_AS) $< -o $@

fixtures/air_bary_pull.bc: fixtures/air_bary_pull.ll
	$(LLVM_AS) $< -o $@

fixtures/air_binding_regressions.bc: fixtures/air_binding_regressions.ll
	$(LLVM_AS) $< -o $@

fixtures: fixtures/air_mpp_matmul.bc fixtures/air_e2e_kernels.bc fixtures/air_section1_intrinsics.bc fixtures/air_m3_ai_wmma_mtl4.bc fixtures/air_m4a_mesh_tess_tile.bc fixtures/air_m4b_rt.bc fixtures/air_icb_compute_commands.bc fixtures/air_icb_compute_commands_bad.bc fixtures/air_icb_render_commands.bc fixtures/air_tess_stage_in.bc fixtures/air_kernel_stage_in.bc fixtures/air_os_log.bc fixtures/air_bary_pull.bc fixtures/air_binding_regressions.bc $(TENSOR_FIXTURES)

test_air_parser: test_air_parser.cpp $(AIR_FRONTEND_SRCS)
	$(CXX) $(CXXFLAGS) $(SAN_FLAGS) -I$(COMPILER_DIR) -o $@ test_air_parser.cpp $(AIR_FRONTEND_SRCS)

test: test_air_parser
	./test_air_parser

fuzz_bitcode_reader_standalone: fuzz_bitcode_reader.cpp $(COMPILER_DIR)/gm_mtlb_parser.cpp $(BITCODE_SRCS) $(COMPILER_DIR)/gm_air_metadata.cpp
	$(CXX) $(CXXFLAGS) $(SAN_FLAGS) -DGM_FUZZ_STANDALONE -I$(COMPILER_DIR) -o $@ \
		fuzz_bitcode_reader.cpp $(COMPILER_DIR)/gm_mtlb_parser.cpp $(BITCODE_SRCS) $(COMPILER_DIR)/gm_air_metadata.cpp

fuzz: fuzz_bitcode_reader_standalone
	./fuzz_bitcode_reader_standalone 25000

fuzz_bitcode_reader_libfuzzer: fuzz_bitcode_reader.cpp $(COMPILER_DIR)/gm_mtlb_parser.cpp $(BITCODE_SRCS) $(COMPILER_DIR)/gm_air_metadata.cpp
	$(CXX) $(CXXFLAGS) -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -I$(COMPILER_DIR) -o $@ \
		fuzz_bitcode_reader.cpp $(COMPILER_DIR)/gm_mtlb_parser.cpp $(BITCODE_SRCS) $(COMPILER_DIR)/gm_air_metadata.cpp

fuzz-libfuzzer: fuzz_bitcode_reader_libfuzzer
	./fuzz_bitcode_reader_libfuzzer -runs=25000 -max_len=1024

MESA_WARN_FLAGS := -Wall -Wextra -Werror -Wno-missing-field-initializers -Wno-c99-designator -Wno-gnu-zero-variadic-macro-arguments

test_mesa_nir_aco_abi_debug: test_mesa_nir_aco_abi.cpp $(BRIDGE_SRC)
	$(CXX) -std=gnu++20 -O0 -g -fvisibility=hidden $(MESA_WARN_FLAGS) \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_DEBUG)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_mesa_nir_aco_abi.cpp $(BRIDGE_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_DEBUG)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

abi-debug: test_mesa_nir_aco_abi_debug
	ACO_DEBUG=validateir,validatera ./test_mesa_nir_aco_abi_debug

test_mesa_nir_aco_abi_release: test_mesa_nir_aco_abi.cpp $(BRIDGE_SRC)
	$(CXX) -std=gnu++20 -O2 -DNDEBUG -fvisibility=hidden $(MESA_WARN_FLAGS) \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_RELEASE)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_mesa_nir_aco_abi.cpp $(BRIDGE_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_RELEASE)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

abi-release: test_mesa_nir_aco_abi_release
	ACO_DEBUG=validateir,validatera ./test_mesa_nir_aco_abi_release

test_bary_pull_air_debug: test_bary_pull_air.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) fixtures/air_bary_pull.bc fixtures/air_m4a_mesh_tess_tile.bc
	$(CXX) -std=gnu++20 -O0 -U_FORTIFY_SOURCE -g -fvisibility=hidden $(MESA_WARN_FLAGS) \
		$(E2E_SAN_FLAGS) -DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_DEBUG)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_bary_pull_air.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_DEBUG)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

bary-debug: test_bary_pull_air_debug
	ACO_DEBUG=validateir,validatera ./test_bary_pull_air_debug --bc fixtures/air_bary_pull.bc

test_bary_pull_air_release: test_bary_pull_air.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) fixtures/air_bary_pull.bc fixtures/air_m4a_mesh_tess_tile.bc
	$(CXX) -std=gnu++20 -O2 -DNDEBUG -fvisibility=hidden $(MESA_WARN_FLAGS) \
		-DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_RELEASE)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_bary_pull_air.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_RELEASE)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

bary-release: test_bary_pull_air_release
	ACO_DEBUG=validateir,validatera ./test_bary_pull_air_release --bc fixtures/air_bary_pull.bc

test_air_to_aco_e2e_debug: test_air_to_aco_e2e.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) fixtures/air_e2e_kernels.bc fixtures/air_section1_intrinsics.bc
	$(CXX) -std=gnu++20 -O0 -g -fvisibility=hidden $(MESA_WARN_FLAGS) \
		$(E2E_SAN_FLAGS) -DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_DEBUG)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_air_to_aco_e2e.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_DEBUG)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

e2e-debug: test_air_to_aco_e2e_debug fixtures/air_section1_intrinsics.bc
	ACO_DEBUG=validateir,validatera ./test_air_to_aco_e2e_debug --bc fixtures/air_e2e_kernels.bc
	ACO_DEBUG=validateir,validatera ./test_air_to_aco_e2e_debug --section1-bc fixtures/air_section1_intrinsics.bc

test_air_to_aco_e2e_release: test_air_to_aco_e2e.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) fixtures/air_e2e_kernels.bc fixtures/air_section1_intrinsics.bc
	$(CXX) -std=gnu++20 -O2 -DNDEBUG -fvisibility=hidden $(MESA_WARN_FLAGS) \
		-DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_RELEASE)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_air_to_aco_e2e.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_RELEASE)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

e2e-release: test_air_to_aco_e2e_release fixtures/air_section1_intrinsics.bc
	ACO_DEBUG=validateir,validatera ./test_air_to_aco_e2e_release --bc fixtures/air_e2e_kernels.bc
	ACO_DEBUG=validateir,validatera ./test_air_to_aco_e2e_release --section1-bc fixtures/air_section1_intrinsics.bc

test_corpus_and_oracle_debug: test_corpus_and_oracle.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC)
	$(CXX) -std=gnu++20 -O2 -g -fvisibility=hidden $(MESA_WARN_FLAGS) \
		$(E2E_SAN_FLAGS) -DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_DEBUG)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_corpus_and_oracle.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_DEBUG)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

corpus-debug: test_corpus_and_oracle_debug

test_compute_m1_features_debug: test_compute_m1_features.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(META_SRC) fixtures/air_e2e_kernels.bc fixtures/air_icb_compute_commands.bc fixtures/air_icb_compute_commands_bad.bc fixtures/air_icb_render_commands.bc
	$(CXX) -std=gnu++20 -O0 -g -fvisibility=hidden $(MESA_WARN_FLAGS) \
		$(E2E_SAN_FLAGS) -DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_DEBUG)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_compute_m1_features.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(META_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_DEBUG)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

features-debug: test_compute_m1_features_debug
	ACO_DEBUG=validateir,validatera ./test_compute_m1_features_debug --bc fixtures/air_e2e_kernels.bc --icb-bc fixtures/air_icb_compute_commands.bc --icb-render-bc fixtures/air_icb_render_commands.bc --icb-bad-bc fixtures/air_icb_compute_commands_bad.bc

test_compute_m1_features_release: test_compute_m1_features.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(META_SRC) fixtures/air_e2e_kernels.bc fixtures/air_icb_compute_commands.bc fixtures/air_icb_compute_commands_bad.bc fixtures/air_icb_render_commands.bc
	$(CXX) -std=gnu++20 -O2 -DNDEBUG -fvisibility=hidden $(MESA_WARN_FLAGS) \
		-DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_RELEASE)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_compute_m1_features.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(META_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_RELEASE)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

features-release: test_compute_m1_features_release
	ACO_DEBUG=validateir,validatera ./test_compute_m1_features_release --bc fixtures/air_e2e_kernels.bc --icb-bc fixtures/air_icb_compute_commands.bc --icb-render-bc fixtures/air_icb_render_commands.bc --icb-bad-bc fixtures/air_icb_compute_commands_bad.bc

test_graphics_gfx12_debug: test_graphics_gfx12.cpp test_ngg_cull_state.h nir_host_eval.h $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) $(META_GFX_SRC) fixtures/air_binding_regressions.bc fixtures/air_tensor_access.bc fixtures/air_tensor_ops.bc fixtures/air_tensor_mesh.bc
	$(CXX) -std=gnu++20 -O0 -g -fvisibility=hidden $(MESA_WARN_FLAGS) \
		$(E2E_SAN_FLAGS) -DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_DEBUG)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_graphics_gfx12.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) $(META_GFX_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_DEBUG)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

graphics-debug: test_graphics_gfx12_debug
	ACO_DEBUG=validateir,validatera ./test_graphics_gfx12_debug

test_graphics_gfx12_release: test_graphics_gfx12.cpp test_ngg_cull_state.h nir_host_eval.h $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) $(META_GFX_SRC) fixtures/air_binding_regressions.bc fixtures/air_tensor_access.bc fixtures/air_tensor_ops.bc fixtures/air_tensor_mesh.bc
	$(CXX) -std=gnu++20 -O2 -DNDEBUG -fvisibility=hidden $(MESA_WARN_FLAGS) \
		-DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_RELEASE)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_graphics_gfx12.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) $(META_GFX_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_RELEASE)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

graphics-release: test_graphics_gfx12_release
	ACO_DEBUG=validateir,validatera ./test_graphics_gfx12_release

test_m3_ai_wmma_mtl4_debug: test_m3_ai_wmma_mtl4.cpp test_tensor_ops.cpp nir_group_eval.h nir_host_eval.h $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(META_SRC) fixtures/air_m3_ai_wmma_mtl4.bc fixtures/air_mpp_matmul.bc $(TENSOR_FIXTURES)
	$(CXX) -std=gnu++20 -O0 -U_FORTIFY_SOURCE -g -fvisibility=hidden $(MESA_WARN_FLAGS) \
		$(E2E_SAN_FLAGS) -DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_DEBUG)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_m3_ai_wmma_mtl4.cpp test_tensor_ops.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(META_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_DEBUG)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

ai-wmma-debug: test_m3_ai_wmma_mtl4_debug
	ACO_DEBUG=validateir,validatera ./test_m3_ai_wmma_mtl4_debug --bc fixtures/air_m3_ai_wmma_mtl4.bc

test_m3_ai_wmma_mtl4_release: test_m3_ai_wmma_mtl4.cpp test_tensor_ops.cpp nir_group_eval.h nir_host_eval.h $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(META_SRC) fixtures/air_m3_ai_wmma_mtl4.bc fixtures/air_mpp_matmul.bc $(TENSOR_FIXTURES)
	$(CXX) -std=gnu++20 -O2 -DNDEBUG -fvisibility=hidden $(MESA_WARN_FLAGS) \
		-DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_RELEASE)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_m3_ai_wmma_mtl4.cpp test_tensor_ops.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(META_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_RELEASE)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

ai-wmma-release: test_m3_ai_wmma_mtl4_release
	ACO_DEBUG=validateir,validatera ./test_m3_ai_wmma_mtl4_release --bc fixtures/air_m3_ai_wmma_mtl4.bc

test_m4a_mesh_tess_tile_icb_debug: test_m4a_mesh_tess_tile_icb.cpp nir_host_eval.h $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) $(META_SRC) fixtures/air_m4a_mesh_tess_tile.bc fixtures/air_tess_stage_in.bc fixtures/air_kernel_stage_in.bc fixtures/air_os_log.bc
	$(CXX) -std=gnu++20 -O0 -U_FORTIFY_SOURCE -g -fvisibility=hidden $(MESA_WARN_FLAGS) \
		$(E2E_SAN_FLAGS) -DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_DEBUG)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_m4a_mesh_tess_tile_icb.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) $(META_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_DEBUG)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

m4a-debug: test_m4a_mesh_tess_tile_icb_debug
	ACO_DEBUG=validateir,validatera ./test_m4a_mesh_tess_tile_icb_debug --bc fixtures/air_m4a_mesh_tess_tile.bc

test_m4a_mesh_tess_tile_icb_release: test_m4a_mesh_tess_tile_icb.cpp nir_host_eval.h $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) $(META_SRC) fixtures/air_m4a_mesh_tess_tile.bc fixtures/air_tess_stage_in.bc fixtures/air_kernel_stage_in.bc fixtures/air_os_log.bc
	$(CXX) -std=gnu++20 -O2 -DNDEBUG -fvisibility=hidden $(MESA_WARN_FLAGS) \
		-DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_RELEASE)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_m4a_mesh_tess_tile_icb.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) $(META_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_RELEASE)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

m4a-release: test_m4a_mesh_tess_tile_icb_release
	ACO_DEBUG=validateir,validatera ./test_m4a_mesh_tess_tile_icb_release --bc fixtures/air_m4a_mesh_tess_tile.bc

test_m4b_rt_compiler_debug: test_m4b_rt_compiler.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) fixtures/air_m4b_rt.bc
	$(CXX) -std=gnu++20 -O0 -U_FORTIFY_SOURCE -g -fvisibility=hidden $(MESA_WARN_FLAGS) \
		$(E2E_SAN_FLAGS) -DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_DEBUG)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_m4b_rt_compiler.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_DEBUG)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

m4b-debug: test_m4b_rt_compiler_debug
	ACO_DEBUG=validateir,validatera ./test_m4b_rt_compiler_debug --bc fixtures/air_m4b_rt.bc

test_m4b_rt_compiler_release: test_m4b_rt_compiler.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) fixtures/air_m4b_rt.bc
	$(CXX) -std=gnu++20 -O2 -DNDEBUG -fvisibility=hidden $(MESA_WARN_FLAGS) \
		-DGM_AIR_HAS_MESA -DGM_AIR_USE_MESA_ABI_FLAGS \
		-I$(COMPILER_DIR) $(call MESA_INC_FLAGS,$(MESA_BUILD_RELEASE)) \
		-Wl,--gc-sections -Wl,-Map=$@.map \
		-o $@ test_m4b_rt_compiler.cpp $(AIR_FRONTEND_SRCS) $(BRIDGE_SRC) $(GFX_BRIDGE_SRC) \
		-Wl,--start-group $$(cat $(MESA_BUILD_RELEASE)/garnet_mesa_compiler_libs.txt) -Wl,--end-group \
		$(MESA_SYS_LIBS)

m4b-release: test_m4b_rt_compiler_release
	ACO_DEBUG=validateir,validatera ./test_m4b_rt_compiler_release --bc fixtures/air_m4b_rt.bc

clean:
	rm -f test_air_parser fuzz_bitcode_reader_standalone fuzz_bitcode_reader_libfuzzer \
		test_mesa_nir_aco_abi_debug test_mesa_nir_aco_abi_debug.map \
		test_mesa_nir_aco_abi_release test_mesa_nir_aco_abi_release.map \
		test_air_to_aco_e2e_debug test_air_to_aco_e2e_debug.map \
		test_air_to_aco_e2e_release test_air_to_aco_e2e_release.map \
		test_corpus_and_oracle_debug test_corpus_and_oracle_debug.map \
		test_compute_m1_features_debug test_compute_m1_features_debug.map \
		test_compute_m1_features_release test_compute_m1_features_release.map \
		test_graphics_gfx12_debug test_graphics_gfx12_debug.map \
		test_graphics_gfx12_release test_graphics_gfx12_release.map \
		test_m3_ai_wmma_mtl4_debug test_m3_ai_wmma_mtl4_debug.map \
		test_m3_ai_wmma_mtl4_release test_m3_ai_wmma_mtl4_release.map \
		test_m4a_mesh_tess_tile_icb_debug test_m4a_mesh_tess_tile_icb_debug.map \
		test_m4a_mesh_tess_tile_icb_release test_m4a_mesh_tess_tile_icb_release.map \
		test_m4b_rt_compiler_debug test_m4b_rt_compiler_debug.map \
		test_m4b_rt_compiler_release test_m4b_rt_compiler_release.map \
		test_bary_pull_air_debug test_bary_pull_air_debug.map \
		test_bary_pull_air_release test_bary_pull_air_release.map \
		fixtures/air_mpp_matmul.bc fixtures/air_e2e_kernels.bc fixtures/air_section1_intrinsics.bc fixtures/air_m3_ai_wmma_mtl4.bc fixtures/air_m4a_mesh_tess_tile.bc fixtures/air_m4b_rt.bc fixtures/air_bary_pull.bc fixtures/air_binding_regressions.bc $(TENSOR_FIXTURES)
