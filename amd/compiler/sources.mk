# SPDX-License-Identifier: BSD-2-Clause-Patent
# Canonical NativeMetal-AMD GFX12 compiler source lists.
# Set COMPILER_DIR before including (defaults to the directory containing this file).

COMPILER_DIR ?= $(patsubst %/,%,$(dir $(lastword $(MAKEFILE_LIST))))

BITCODE_SRCS := \
	$(COMPILER_DIR)/bitcode/gm_bitcode_stream.cpp \
	$(COMPILER_DIR)/bitcode/gm_bitcode_tables.cpp \
	$(COMPILER_DIR)/bitcode/gm_bitcode_func.cpp

AIR_TO_NIR_SRCS := \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_driver.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_stitch.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_types_args.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_constants.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_mem_cast.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_tex_img.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_intrinsics.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_icb_render.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_wmma_tensor.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_simd_matrix.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_tensor_ops.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_tensor_matmul.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_tensor_products.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_tensor_conv.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_mesh_tess_tile.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_log.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_rt.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_rt_cm.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_insts.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_ptr_prepass.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_sccp.cpp \
	$(COMPILER_DIR)/air_to_nir/gm_air_to_nir_cfg.cpp

AIR_FRONTEND_SRCS := \
	$(COMPILER_DIR)/gm_mtlb_parser.cpp \
	$(BITCODE_SRCS) \
	$(COMPILER_DIR)/gm_air_metadata.cpp \
	$(COMPILER_DIR)/gm_air_mpp.cpp \
	$(COMPILER_DIR)/gm_air_log.cpp \
	$(AIR_TO_NIR_SRCS)

ACO_BRIDGE_SRCS := \
	$(COMPILER_DIR)/aco_bridge/gm_mesa_aco_target_partial.cpp \
	$(COMPILER_DIR)/aco_bridge/gm_mesa_aco_descriptors.cpp \
	$(COMPILER_DIR)/aco_bridge/gm_mesa_aco_compile.cpp \
	$(COMPILER_DIR)/aco_bridge/gm_mesa_aco_fsr3.cpp \
	$(COMPILER_DIR)/aco_bridge/gm_mesa_aco_rt.cpp

GFX_BRIDGE_SRCS := \
	$(COMPILER_DIR)/gfx_bridge/gm_mesa_gfx_abi_io.cpp \
	$(COMPILER_DIR)/gfx_bridge/gm_mesa_gfx_ordered.cpp \
	$(COMPILER_DIR)/gfx_bridge/gm_mesa_gfx_lower.cpp \
	$(COMPILER_DIR)/gfx_bridge/gm_mesa_gfx_mesh_tess.cpp \
	$(COMPILER_DIR)/gfx_bridge/gm_mesa_gfx_parts.cpp

META_COMPUTE_SRCS := \
	$(COMPILER_DIR)/meta_compute/gm_nir_meta_blit.cpp \
	$(COMPILER_DIR)/meta_compute/gm_nir_meta_mtl4.cpp \
	$(COMPILER_DIR)/meta_compute/gm_nir_meta_ai_fx.cpp \
	$(COMPILER_DIR)/meta_compute/gm_nir_meta_icb.cpp

META_GFX_SRCS := \
	$(COMPILER_DIR)/gm_nir_meta_gfx.cpp
