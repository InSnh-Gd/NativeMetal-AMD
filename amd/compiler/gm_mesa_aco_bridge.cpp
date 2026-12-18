/*
 * Copyright (c) 2026 Garnet Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "gm_mesa_aco_bridge.h"

#include <cstring>

#include "compiler/nir/nir_worklist.h"

namespace {

struct gm_aco_cb_result {
   struct ac_shader_config config = {};
   unsigned wave_size = 0;
   uint32_t exec_size = 0;
   std::vector<uint32_t> code;
   std::string disasm;
   std::string ir;
};

void
gm_aco_build_binary_cb(void **priv_ptr, const aco_callback_params *params)
{
   auto *out = new gm_aco_cb_result();
   out->config = params->config;
   out->wave_size = params->wave_size;
   out->exec_size = params->exec_size;
   if (params->code && params->code_dw > 0) {
      out->code.assign(params->code, params->code + params->code_dw);
   }
   if (params->disasm_str && params->disasm_size > 0) {
      size_t len = params->disasm_size;
      while (len > 0 && params->disasm_str[len - 1] == '\0')
         --len;
      out->disasm.assign(params->disasm_str, len);
   }
   if (params->ir_str && params->ir_size > 0) {
      size_t len = params->ir_size;
      while (len > 0 && params->ir_str[len - 1] == '\0')
         --len;
      out->ir.assign(params->ir_str, len);
   }
   *priv_ptr = out;
}

} // namespace

bool
gm_mesa_init_gfx12_target(enum radeon_family family,
                          struct radeon_info *out_rad_info,
                          nir_shader_compiler_options *out_nir_opts)
{
   if (!out_rad_info || !out_nir_opts)
      return false;
   if (family != CHIP_GFX1200 && family != CHIP_GFX1201)
      return false;

   std::memset(out_rad_info, 0, sizeof(*out_rad_info));
   out_rad_info->gfx_level = GFX12;
   out_rad_info->family = family;
   ac_fill_compiler_info(out_rad_info, nullptr, false);

   std::memset(out_nir_opts, 0, sizeof(*out_nir_opts));
   ac_nir_set_options(&out_rad_info->compiler_info, false, out_nir_opts);
   return true;
}

gm_mesa_abi_snapshot
gm_mesa_get_abi_snapshot()
{
   gm_mesa_abi_snapshot s = {};
   s.abi_hash = GARNET_MESA_ABI_HASH;
   s.debug_validation_enabled = (GARNET_MESA_BUILD_DEBUG != 0);
   s.sizeof_nir_instr_type = sizeof(nir_instr_type);
   s.sizeof_nir_instr = sizeof(nir_instr);
   s.offsetof_nir_instr_type = offsetof(nir_instr, type);
   s.sizeof_nir_def = sizeof(nir_def);
   s.offsetof_nir_def_bit_size = offsetof(nir_def, bit_size);
   s.sizeof_nir_intrinsic_instr = sizeof(nir_intrinsic_instr);
   s.offsetof_nir_intrinsic_op = offsetof(nir_intrinsic_instr, intrinsic);
   s.sizeof_nir_alu_instr = sizeof(nir_alu_instr);
   s.offsetof_nir_alu_op = offsetof(nir_alu_instr, op);
   s.sizeof_nir_shader = sizeof(nir_shader);
   s.offsetof_nir_shader_info = offsetof(nir_shader, info);
   s.sizeof_glsl_type = sizeof(struct glsl_type);
   s.offsetof_glsl_type_cmat_desc = offsetof(struct glsl_type, cmat_desc);
   return s;
}

unsigned
gm_mesa_choose_compute_wave_size(nir_shader *nir,
                                 const struct radeon_info *rad_info,
                                 bool requires_simdgroup_32,
                                 bool gfx12_cs_divergent_wave32,
                                 bool gfx12_cs_private_stack_opt)
{
   if (requires_simdgroup_32) {
      /* Metal simdgroup/quadgroup/simdgroup_matrix contract: lock Wave32. */
      nir->info.min_subgroup_size = 32;
      nir->info.max_subgroup_size = 32;
      nir->info.api_subgroup_size = 32;
   } else {
      nir->info.min_subgroup_size = 32;
      nir->info.max_subgroup_size = 64;
      nir->info.api_subgroup_size = 0;
   }

   ac_nir_subgroup_size_options wave_opts = {};
   wave_opts.ac = &rad_info->compiler_info;
   wave_opts.cs_wave_size = 64;
   wave_opts.ps_wave_size = 64;
   wave_opts.ge_wave_size = 64;
   wave_opts.rt_wave_size = 32;
   wave_opts.default_subgroup_size = 64;
   wave_opts.gfx12_cs_divergent_wave32 = gfx12_cs_divergent_wave32;
   wave_opts.gfx12_cs_private_stack_opt = gfx12_cs_private_stack_opt;

   return ac_nir_choose_subgroup_size(nir, &wave_opts);
}

void
gm_mesa_cleanup_air_nir(nir_shader *nir)
{
   if (!nir)
      return;
   NIR_PASS(_, nir, nir_lower_continue_constructs);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp | nir_var_shader_temp);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dead_cf);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp, nullptr);
}

bool
gm_mesa_lower_stage_table_descriptors(nir_shader *nir,
                                      const struct ac_shader_args *args,
                                      struct ac_arg stage_table_va_arg)
{
   if (!nir || !args || !stage_table_va_arg.used)
      return false;

   constexpr uint32_t kStageTableSlot = 31u;
   /* Stage Binding Table layout (byte offsets relative to stage_table_va):
    *   [0..255]      : 32 x 8B buffer VAs (slot 0..30; slot 31 is table self)
    *   [256..415]    : internal metadata (dyn TG offsets, imageblock, grid_size)
    *   [512..1023]   : buffer byte lengths (slot * 4)
    *   [1024..5119]  : 128 x 32B T# / V# image descriptors (tex slot = 32 + idx)
    *   [5120..5631]  : 32 x 16B S# sampler descriptors (sampler slot = 160 + idx)
    *   [6144..]      : Tier-1 argbuf / Tier-2 heap descriptors (slot * 32)
    */
   constexpr uint32_t kBufLenBase = 512u;
   constexpr uint32_t kTexDescBase = 1024u;
   constexpr uint32_t kSamplerDescBase = 5120u;
   constexpr uint32_t kExtDescBase = 6144u;
   constexpr uint32_t kTexSlotBase = 32u;
   constexpr uint32_t kSamplerSlotBase = 160u;

   bool progress = false;

   auto decode_res_index = [](nir_def *handle, uint32_t &out_desc_set,
                              nir_def *&out_slot) -> bool {
      if (!handle)
         return false;
      nir_instr *h_instr = nir_def_instr(handle);
      if (!h_instr || h_instr->type != nir_instr_type_intrinsic)
         return false;
      nir_intrinsic_instr *h_intr = nir_instr_as_intrinsic(h_instr);
      if (h_intr->intrinsic != nir_intrinsic_vulkan_resource_index)
         return false;
      out_desc_set = nir_intrinsic_desc_set(h_intr);
      out_slot = h_intr->src[0].ssa;
      return true;
   };

   auto load_stage_va = [&](nir_builder &b) -> nir_def * {
      return nir_pack_64_2x32(&b, ac_nir_load_arg(&b, args, stage_table_va_arg));
   };

   auto load_buffer_va = [&](nir_builder &b, uint32_t desc_set, nir_def *slot) -> nir_def * {
      nir_def *stage_va = load_stage_va(b);
      if (desc_set <= 1u && nir_src_is_const(nir_src_for_ssa(slot)) &&
          nir_src_as_uint(nir_src_for_ssa(slot)) == kStageTableSlot) {
         return stage_va;
      }
      nir_def *slot_byte_off = nir_u2u64(&b, nir_ishl_imm(&b, slot, 3));
      nir_def *entry_addr = nir_iadd(&b, stage_va, slot_byte_off);
      const auto tbl_access = static_cast<enum gl_access_qualifier>(
          ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
      nir_def *va_pair = nir_load_global(
          &b, 2, 32, entry_addr, .access = tbl_access, .align_mul = 8);
      return nir_pack_64_2x32(&b, va_pair);
   };

   auto load_image_desc = [&](nir_builder &b, uint32_t desc_set, nir_def *slot,
                              bool is_buf_tex) -> nir_def * {
      nir_def *stage_va = load_stage_va(b);
      nir_def *byte_off = nullptr;
      if (desc_set >= 2u) {
         byte_off = nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 5), kExtDescBase);
      } else if (nir_src_is_const(nir_src_for_ssa(slot))) {
         uint32_t s = nir_src_as_uint(nir_src_for_ssa(slot));
         uint32_t off = (s >= kTexSlotBase && s < kSamplerSlotBase)
                            ? (kTexDescBase + (s - kTexSlotBase) * 32u)
                            : (kExtDescBase + s * 32u);
         byte_off = nir_imm_int(&b, off);
      } else {
         byte_off = nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 5), kExtDescBase);
      }
      nir_def *addr = nir_iadd(&b, stage_va, nir_u2u64(&b, byte_off));
      const auto desc_access = static_cast<enum gl_access_qualifier>(
          ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
      const unsigned comps = is_buf_tex ? 4u : 8u;
      return nir_load_global(&b, comps, 32, addr, .access = desc_access,
                             .align_mul = is_buf_tex ? 16u : 32u);
   };

   auto load_sampler_desc = [&](nir_builder &b, uint32_t desc_set, nir_def *slot) -> nir_def * {
      nir_def *stage_va = load_stage_va(b);
      nir_def *byte_off = nullptr;
      if (desc_set >= 2u) {
         byte_off = nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 4), kExtDescBase);
      } else if (nir_src_is_const(nir_src_for_ssa(slot))) {
         uint32_t s = nir_src_as_uint(nir_src_for_ssa(slot));
         uint32_t off = (s >= kSamplerSlotBase && s < kSamplerSlotBase + 32u)
                            ? (kSamplerDescBase + (s - kSamplerSlotBase) * 16u)
                            : (kExtDescBase + s * 16u);
         byte_off = nir_imm_int(&b, off);
      } else {
         byte_off = nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 4), kExtDescBase);
      }
      nir_def *addr = nir_iadd(&b, stage_va, nir_u2u64(&b, byte_off));
      const auto desc_access = static_cast<enum gl_access_qualifier>(
          ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
      return nir_load_global(&b, 4, 32, addr, .access = desc_access, .align_mul = 16u);
   };

   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               const bool is_buf_tex = (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF);
               for (unsigned i = 0; i < tex->num_srcs; ++i) {
                  if (tex->src[i].src_type == nir_tex_src_texture_handle) {
                     uint32_t desc_set = 0;
                     nir_def *slot = nullptr;
                     if (decode_res_index(tex->src[i].src.ssa, desc_set, slot)) {
                        b.cursor = nir_before_instr(instr);
                        nir_def *desc = load_image_desc(b, desc_set, slot, is_buf_tex);
                        nir_src_rewrite(&tex->src[i].src, desc);
                        progress = true;
                     }
                  } else if (tex->src[i].src_type == nir_tex_src_sampler_handle) {
                     uint32_t desc_set = 0;
                     nir_def *slot = nullptr;
                     if (decode_res_index(tex->src[i].src.ssa, desc_set, slot)) {
                        b.cursor = nir_before_instr(instr);
                        nir_def *desc = load_sampler_desc(b, desc_set, slot);
                        nir_src_rewrite(&tex->src[i].src, desc);
                        progress = true;
                     }
                  }
               }
               continue;
            }

            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const nir_intrinsic_op op = intr->intrinsic;

            if (op == nir_intrinsic_bindless_image_load ||
                op == nir_intrinsic_bindless_image_store ||
                op == nir_intrinsic_bindless_image_size ||
                op == nir_intrinsic_bindless_image_samples ||
                op == nir_intrinsic_bindless_image_atomic ||
                op == nir_intrinsic_bindless_image_atomic_swap) {
               uint32_t desc_set = 0;
               nir_def *slot = nullptr;
               if (decode_res_index(intr->src[0].ssa, desc_set, slot)) {
                  const bool is_buf_tex =
                      (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF);
                  b.cursor = nir_before_instr(instr);
                  nir_def *desc = load_image_desc(b, desc_set, slot, is_buf_tex);
                  nir_src_rewrite(&intr->src[0], desc);
                  progress = true;
               }
               continue;
            }

            if (op == nir_intrinsic_get_ssbo_size) {
               uint32_t desc_set = 0;
               nir_def *slot = nullptr;
               if (!decode_res_index(intr->src[0].ssa, desc_set, slot))
                  continue;
               b.cursor = nir_before_instr(instr);
               nir_def *stage_va = load_stage_va(b);
               nir_def *len_off = nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 2), kBufLenBase);
               nir_def *addr = nir_iadd(&b, stage_va, nir_u2u64(&b, len_off));
               const auto tbl_access = static_cast<enum gl_access_qualifier>(
                   ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
               nir_def *len = nir_load_global(&b, 1, 32, addr, .access = tbl_access, .align_mul = 4);
               nir_def_rewrite_uses(&intr->def, len);
               nir_instr_remove(instr);
               progress = true;
               continue;
            }

            if (op == nir_intrinsic_ssbo_atomic || op == nir_intrinsic_ssbo_atomic_swap) {
               uint32_t desc_set = 0;
               nir_def *slot = nullptr;
               if (!decode_res_index(intr->src[0].ssa, desc_set, slot))
                  continue;
               b.cursor = nir_before_instr(instr);
               nir_def *base_va = load_buffer_va(b, desc_set, slot);
               nir_def *byte_off = intr->src[1].ssa;
               nir_def *off64 = (byte_off->bit_size == 64) ? byte_off : nir_u2u64(&b, byte_off);
               nir_def *addr = nir_iadd(&b, base_va, off64);
               nir_def *res = nullptr;
               if (op == nir_intrinsic_ssbo_atomic) {
                  res = nir_global_atomic(&b, intr->def.bit_size, addr, intr->src[2].ssa,
                                          .atomic_op = nir_intrinsic_atomic_op(intr));
               } else {
                  res = nir_global_atomic_swap(&b, intr->def.bit_size, addr,
                                               intr->src[2].ssa, intr->src[3].ssa,
                                               .atomic_op = nir_intrinsic_atomic_op(intr));
               }
               nir_def_rewrite_uses(&intr->def, res);
               nir_instr_remove(instr);
               progress = true;
               continue;
            }

            const bool is_load_ssbo = (op == nir_intrinsic_load_ssbo);
            const bool is_store_ssbo = (op == nir_intrinsic_store_ssbo);
            const bool is_load_ubo = (op == nir_intrinsic_load_ubo);
            if (!is_load_ssbo && !is_store_ssbo && !is_load_ubo)
               continue;

            nir_def *handle = is_store_ssbo ? intr->src[1].ssa : intr->src[0].ssa;
            nir_def *byte_off = is_store_ssbo ? intr->src[2].ssa : intr->src[1].ssa;
            uint32_t desc_set = 0;
            nir_def *slot = nullptr;
            if (!byte_off || !decode_res_index(handle, desc_set, slot))
               continue;

            b.cursor = nir_before_instr(instr);
            nir_def *base_va = load_buffer_va(b, desc_set, slot);
            nir_def *off64 = (byte_off->bit_size == 64) ? byte_off : nir_u2u64(&b, byte_off);
            nir_def *addr = nir_iadd(&b, base_va, off64);

            unsigned align_mul = nir_intrinsic_align_mul(intr);
            unsigned align_off = nir_intrinsic_align_offset(intr);
            if (is_store_ssbo) {
               nir_def *val = intr->src[0].ssa;
               if (align_mul == 0)
                  align_mul = val->bit_size / 8u;
               align_off = (align_mul > 0) ? (align_off % align_mul) : 0u;
               nir_store_global(&b, val, addr,
                                .write_mask = nir_intrinsic_write_mask(intr),
                                .access = nir_intrinsic_access(intr),
                                .align_mul = align_mul,
                                .align_offset = align_off);
            } else {
               if (align_mul == 0)
                  align_mul = intr->def.bit_size / 8u;
               align_off = (align_mul > 0) ? (align_off % align_mul) : 0u;
               enum gl_access_qualifier acc = nir_intrinsic_access(intr);
               if (is_load_ubo) {
                  acc = static_cast<enum gl_access_qualifier>(
                      acc | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
               }
               nir_def *loaded = nir_load_global(
                   &b, intr->def.num_components, intr->def.bit_size, addr,
                   .access = acc, .align_mul = align_mul, .align_offset = align_off);
               nir_def_rewrite_uses(&intr->def, loaded);
            }

            nir_instr_remove(instr);
            progress = true;
         }
      }
   }

   if (progress) {
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_constant_folding);
   }
   return progress;
}

gm_aco_compiled_shader
gm_mesa_compile_compute_nir(nir_shader *nir,
                            const struct radeon_info *rad_info,
                            const struct ac_shader_args *args,
                            const gm_aco_compute_compile_options &opts)
{
   gm_aco_compiled_shader result;
   if (!nir || !rad_info || !args) {
      result.error = "null nir, radeon_info, or ac_shader_args";
      return result;
   }
   if (nir->info.stage != MESA_SHADER_COMPUTE) {
      result.error = "expected MESA_SHADER_COMPUTE shader";
      return result;
   }

   /* 1. Validate initial NIR IR (real validation in Debug Mesa builds). */
   nir_validate_shader(nir, "gm_mesa_compile_compute_nir: entry");

   /* 2. Split struct vars prior to wave-size selection per hoisted policy contract. */
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp | nir_var_shader_temp);

   /* 3. Select wave size via Mesa's hoisted ac_nir_choose_subgroup_size(). */
   const unsigned wave_size = gm_mesa_choose_compute_wave_size(
       nir, rad_info, opts.requires_simdgroup_32,
       opts.gfx12_cs_divergent_wave32, opts.gfx12_cs_private_stack_opt);

   /* 4. Lower cooperative matrices if present (shared hoisted pass). */
   if (nir->info.cs.has_cooperative_matrix) {
      NIR_PASS(_, nir, ac_nir_lower_cooperative_matrix, rad_info->gfx_level, wave_size);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, ac_nir_opt_cooperative_matrix, rad_info->gfx_level);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp, nullptr);
   } else {
      NIR_PASS(_, nir, nir_lower_continue_constructs);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 64,
               glsl_get_natural_size_align_bytes, glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp),
               UINT32_MAX);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp),
               nullptr);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   /* 5. Standard compute NIR lowering & optimization passes before ACO isel. */
   if (nir->info.workgroup_size[0] > 0) {
      nir->info.workgroup_size_variable = false;
   }
   nir_lower_compute_system_values_options csv_opts = {};
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_opts);
   NIR_PASS(_, nir, nir_lower_system_values);

   NIR_PASS(_, nir, nir_lower_doubles, nullptr, nir->options->lower_doubles_options);
   NIR_PASS(_, nir, nir_normalize_sin_cos);
   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32 | 64, false);
   NIR_PASS(_, nir, nir_lower_pack);
   NIR_PASS(_, nir, ac_nir_lower_resinfo, rad_info->gfx_level);

   /* Resolve descriptor_amd tex ops emitted by ac_nir_lower_resinfo directly to
    * the already-loaded T#/V#/S# descriptor SSA values in texture/sampler_handle. */
   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op != nir_texop_descriptor_amd &&
                tex->op != nir_texop_sampler_descriptor_amd)
               continue;
            const nir_tex_src_type want =
                (tex->op == nir_texop_sampler_descriptor_amd) ? nir_tex_src_sampler_handle
                                                              : nir_tex_src_texture_handle;
            int idx = nir_tex_instr_src_index(tex, want);
            if (idx < 0)
               continue;
            nir_def *desc = tex->src[idx].src.ssa;
            if (desc->num_components != tex->def.num_components) {
               b.cursor = nir_before_instr(instr);
               desc = nir_trim_vector(&b, desc, tex->def.num_components);
            }
            nir_def_rewrite_uses(&tex->def, desc);
            nir_instr_remove(instr);
         }
      }
   }

   nir_lower_subgroups_options subgroup_opts = {};
   subgroup_opts.subgroup_size = wave_size;
   subgroup_opts.ballot_bit_size = wave_size;
   subgroup_opts.ballot_components = 1;
   subgroup_opts.lower_to_scalar = true;
   subgroup_opts.lower_subgroup_masks = true;
   subgroup_opts.lower_relative_shuffle = true;
   subgroup_opts.lower_rotate_to_shuffle = false;
   subgroup_opts.lower_ballot_bit_count_to_mbcnt_amd = true;
   NIR_PASS(_, nir, nir_lower_subgroups, &subgroup_opts);
   NIR_PASS(_, nir, nir_opt_uniform_subgroup, &subgroup_opts);

   NIR_PASS(_, nir, nir_opt_idiv_const, 8);
   nir_lower_idiv_options idiv_opts = {};
   idiv_opts.allow_fp16 = true;
   NIR_PASS(_, nir, nir_lower_idiv, &idiv_opts);

   const unsigned wg_size =
       nir->info.workgroup_size[0] * nir->info.workgroup_size[1] * nir->info.workgroup_size[2];
   const ac_nir_lower_intrinsics_to_args_options args_opts = {
       .gfx_level = rad_info->gfx_level,
       .has_ls_vgpr_init_bug = false,
       .hw_stage = AC_HW_COMPUTE_SHADER,
       .wave_size = wave_size,
       .workgroup_size = wg_size ? wg_size : 1024,
       .use_llvm = false,
       .load_grid_size_from_user_sgpr = false,
   };
   NIR_PASS(_, nir, ac_nir_lower_intrinsics_to_args, args, &args_opts);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
   NIR_PASS(_, nir, nir_opt_shrink_vectors, true);

   NIR_PASS(_, nir, ac_nir_flag_smem_for_loads, rad_info->gfx_level, false);
   NIR_PASS(_, nir, ac_nir_lower_mem_access_bit_sizes, rad_info->gfx_level, false);

   struct ac_nir_config ac_cfg = {rad_info->gfx_level, true};
   nir_load_store_vectorize_options vec_opts = {};
   vec_opts.modes = nir_var_mem_global | nir_var_mem_shared;
   vec_opts.callback = ac_nir_mem_vectorize_callback;
   vec_opts.cb_data = &ac_cfg;
   vec_opts.bounds_checked_modes = nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_shared;
   vec_opts.has_shared2_amd = true;
   NIR_PASS(_, nir, nir_opt_load_store_vectorize, &vec_opts);

   NIR_PASS(_, nir, ac_nir_lower_mem_access_bit_sizes, rad_info->gfx_level, false);
   ac_nir_lower_global_access(nir, rad_info->gfx_level);
   NIR_PASS(_, nir, nir_lower_int64);

   auto run_algebraic_opt = [&](nir_shader *s) {
      bool progress = true;
      for (int iter = 0; progress && iter < 16; ++iter) {
         progress = false;
         NIR_PASS(_, s, nir_opt_copy_prop);
         NIR_PASS(_, s, nir_opt_dce);
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_opt_cse);
         NIR_PASS(progress, s, nir_opt_algebraic);
      }
      bool late_progress = true;
      for (int iter = 0; late_progress && iter < 8; ++iter) {
         late_progress = false;
         NIR_PASS(late_progress, s, nir_opt_algebraic_late);
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_opt_copy_prop);
         NIR_PASS(_, s, nir_opt_dce);
         NIR_PASS(_, s, nir_opt_cse);
      }
   };

   NIR_PASS(_, nir, nir_lower_alu_to_scalar, nullptr, nullptr);
   run_algebraic_opt(nir);

   NIR_PASS(_, nir, nir_lower_fp16_casts, nir_lower_fp16_split_fp64);
   enum amd_gfx_level gfx_level = rad_info->gfx_level;
   if (ac_nir_might_lower_bit_size(nir)) {
      nir_divergence_analysis(nir);
      NIR_PASS(_, nir, nir_lower_bit_size, ac_nir_lower_bit_size_callback, &gfx_level);
      NIR_PASS(_, nir, nir_lower_alu_to_scalar, nullptr, nullptr);
      run_algebraic_opt(nir);
   }

   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_move_vec_src_uses_to_dest, false);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);

   nir_move_options sink_opts = static_cast<nir_move_options>(
       nir_move_const_undef | nir_move_copies | nir_move_comparisons | nir_move_load_ubo |
       nir_move_load_ssbo | nir_move_alu);
   NIR_PASS(_, nir, nir_opt_sink, sink_opts);
   nir_move_options move_opts = static_cast<nir_move_options>(
       nir_move_const_undef | nir_move_load_ubo | nir_move_comparisons | nir_move_copies |
       nir_dont_move_byte_word_vecs | nir_move_alu);
   NIR_PASS(_, nir, nir_opt_move, move_opts);
   NIR_PASS(_, nir, nir_opt_move, nir_move_comparisons);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir_divergence_analysis(nir);

   /* 6. Validate lowered NIR right before ACO instruction selection. */
   nir_validate_shader(nir, "gm_mesa_compile_compute_nir: pre-aco");

   /* 7. Invoke ACO backend directly. */
   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = true;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_COMPUTE_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(wave_size);
   aco_info.lds_size = nir->info.shared_size;
   aco_info.workgroup_size = wg_size ? wg_size : 1024;
   aco_info.cs.uses_full_subgroups = (wg_size > 0 && (wg_size % wave_size) == 0);

   void *raw_out = nullptr;
   nir_shader *shaders[1] = {nir};
   aco_compile_shader(&aco_opts, &aco_info, 1, shaders, args, &gm_aco_build_binary_cb, &raw_out);

   if (!raw_out) {
      result.error = "aco_compile_shader did not invoke binary callback";
      return result;
   }

   auto *cb = static_cast<gm_aco_cb_result *>(raw_out);
   result.config = cb->config;
   result.wave_size = cb->wave_size;
   result.exec_size = cb->exec_size;
   result.code = std::move(cb->code);
   result.disasm = std::move(cb->disasm);
   result.ir = std::move(cb->ir);
   delete cb;

   if (result.code.empty() || result.exec_size == 0) {
      result.error = "aco_compile_shader produced empty binary";
      return result;
   }

   result.ok = true;
   return result;
}
