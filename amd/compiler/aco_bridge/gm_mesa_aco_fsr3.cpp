/*
 * Copyright (c) 2026 Garnet Contributors
 * SPDX-License-Identifier: MIT
 *
 * Pre-ACO deref-to-Stage-Table lowering adapter for deserialized FSR 3.1.6 compute
 * NIR shaders (zero libvtn, zero SPIR-V).
 */
#include "gm_mesa_aco_internal.h"
#include "gm_fsr3_slots.h"

namespace {

nir_def *
extract_deref_array_index(nir_builder &b, nir_deref_instr *deref)
{
   nir_def *idx = nir_imm_int(&b, 0);
   for (nir_deref_instr *cur = deref; cur; cur = nir_deref_instr_parent(cur)) {
      if (cur->deref_type == nir_deref_type_array) {
         nir_def *arr_i = nir_u2u32(&b, cur->arr.index.ssa);
         idx = nir_iadd(&b, idx, arr_i);
      }
   }
   return idx;
}

} // namespace

bool
gm_mesa_lower_fsr3_nir_for_gfx12(nir_shader *nir,
                                 const gm_fsr3_stage_table_map &map,
                                 std::string *out_error)
{
   auto set_err = [&](const std::string &msg) -> bool {
      if (out_error)
         *out_error = msg;
      return false;
   };

   if (!nir)
      return set_err("gm_mesa_lower_fsr3_nir_for_gfx12: null nir_shader");
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return set_err("gm_mesa_lower_fsr3_nir_for_gfx12: expected MESA_SHADER_COMPUTE shader");

   /* 1. Lower UBO, SSBO, and workgroup shared memory derefs to explicit IO. */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            glsl_get_natural_size_align_bytes);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);

   /* 2. Unwrap 32x2 load_vulkan_descriptor(vulkan_resource_index) -> vec2(remapped_vri, 0)
    *    so load_ubo/load_ssbo/store_ssbo consume Stage Binding Table buffer slots directly. */
   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor)
               continue;
            if (intr->def.bit_size != 32u || intr->def.num_components != 2u)
               continue;
            nir_instr *src_instr = nir_def_instr(intr->src[0].ssa);
            if (!src_instr || src_instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *vri = nir_instr_as_intrinsic(src_instr);
            if (vri->intrinsic != nir_intrinsic_vulkan_resource_index)
               continue;
            const uint32_t raw_bind = nir_intrinsic_binding(vri);
            const uint32_t buf_slot = gm_fsr3_buffer_slot(raw_bind);
            if (buf_slot == kGmFsr3InvalidSlot)
               return set_err("gm_mesa_lower_fsr3_nir_for_gfx12: buffer binding " +
                              std::to_string(raw_bind) + " has no Stage Table slot");
            b.cursor = nir_before_instr(instr);
            nir_def *arr_idx = vri->src[0].ssa ? vri->src[0].ssa : nir_imm_int(&b, 0);
            nir_def *slot_idx = buf_slot ? nir_iadd_imm(&b, arr_idx, buf_slot) : arr_idx;
            nir_def *idx1 = nir_vulkan_resource_index(
                &b, 1, 32, slot_idx, .desc_set = 0, .binding = 0,
                .desc_type = nir_intrinsic_desc_type(vri));
            nir_def *pair = nir_vec2(&b, idx1, nir_imm_int(&b, 0));
            nir_def_rewrite_uses(&intr->def, pair);
            nir_instr_remove(instr);
            changed = true;
         }
      }
      if (changed)
         nir_progress(true, impl, nir_metadata_none);
   }

   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);

   /* 3. Remap texture/sampler derefs & image_deref_* intrinsics to Stage Table
    *    vulkan_resource_index bindless handles:
    *      - Sampled images  (bank 0: 0..63)    -> sampled_image_slot_base + binding
    *      - Storage images  (bank 1: 64..127)  -> storage_image_slot_base + binding
    *      - Samplers        (192..)            -> sampler_slot_base + (binding - sampler_binding_base)
    */
   bool ok = true;
   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               for (unsigned i = 0; i < tex->num_srcs; ++i) {
                  if (tex->src[i].src_type != nir_tex_src_texture_deref &&
                      tex->src[i].src_type != nir_tex_src_sampler_deref)
                     continue;
                  nir_deref_instr *deref = nir_src_as_deref(tex->src[i].src);
                  nir_variable *var = deref ? nir_deref_instr_get_variable(deref) : nullptr;
                  if (!var) {
                     set_err("gm_mesa_lower_fsr3_nir_for_gfx12: unresolvable texture/sampler deref");
                     ok = false;
                     break;
                  }
                  b.cursor = nir_before_instr(instr);
                  const bool is_sampler = (tex->src[i].src_type == nir_tex_src_sampler_deref);
                  const uint32_t mapped_slot =
                      is_sampler
                          ? (map.sampler_slot_base +
                             (var->data.binding >= map.sampler_binding_base
                                  ? (var->data.binding - map.sampler_binding_base)
                                  : var->data.binding))
                          : (map.sampled_image_slot_base + var->data.binding);
                  nir_def *arr_idx = extract_deref_array_index(b, deref);
                  nir_def *slot_idx = mapped_slot ? nir_iadd_imm(&b, arr_idx, mapped_slot) : arr_idx;
                  nir_def *idx = nir_vulkan_resource_index(
                      &b, 1, 32, slot_idx, .desc_set = 0, .binding = 0,
                      .desc_type = static_cast<nir_descriptor_type>(is_sampler ? 0u : 2u));
                  tex->src[i].src_type = is_sampler ? nir_tex_src_sampler_handle
                                                    : nir_tex_src_texture_handle;
                  nir_src_rewrite(&tex->src[i].src, idx);
                  changed = true;
               }
               if (!ok)
                  break;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_intrinsic_op new_op = nir_num_intrinsics;
            switch (intr->intrinsic) {
            case nir_intrinsic_image_deref_load:        new_op = nir_intrinsic_bindless_image_load; break;
            case nir_intrinsic_image_deref_store:       new_op = nir_intrinsic_bindless_image_store; break;
            case nir_intrinsic_image_deref_size:        new_op = nir_intrinsic_bindless_image_size; break;
            case nir_intrinsic_image_deref_samples:     new_op = nir_intrinsic_bindless_image_samples; break;
            case nir_intrinsic_image_deref_atomic:      new_op = nir_intrinsic_bindless_image_atomic; break;
            case nir_intrinsic_image_deref_atomic_swap: new_op = nir_intrinsic_bindless_image_atomic_swap; break;
            default: break;
            }
            if (new_op == nir_num_intrinsics)
               continue;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            nir_variable *var = deref ? nir_deref_instr_get_variable(deref) : nullptr;
            if (!var) {
               set_err("gm_mesa_lower_fsr3_nir_for_gfx12: unresolvable image_deref variable");
               ok = false;
               break;
            }
            b.cursor = nir_before_instr(instr);
            const uint32_t mapped_slot = map.storage_image_slot_base + var->data.binding;
            nir_def *arr_idx = extract_deref_array_index(b, deref);
            nir_def *slot_idx = mapped_slot ? nir_iadd_imm(&b, arr_idx, mapped_slot) : arr_idx;
            nir_def *idx = nir_vulkan_resource_index(
                &b, 1, 32, slot_idx, .desc_set = 0, .binding = 0,
                .desc_type = static_cast<nir_descriptor_type>(3u));
            intr->intrinsic = new_op;
            nir_src_rewrite(&intr->src[0], idx);
            const struct glsl_type *img_type = glsl_without_array(var->type);
            nir_intrinsic_set_image_dim(intr, glsl_get_sampler_dim(img_type));
            nir_intrinsic_set_image_array(intr, glsl_sampler_type_is_array(img_type));
            nir_intrinsic_set_format(intr, var->data.image.format);
            changed = true;
         }
         if (!ok)
            break;
      }
      if (changed)
         nir_progress(true, impl, nir_metadata_none);
      if (!ok)
         break;
   }
   if (!ok)
      return false;

   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);
   nir_validate_shader(nir, "gm_mesa_lower_fsr3_nir_for_gfx12: post-lower");
   return true;
}
