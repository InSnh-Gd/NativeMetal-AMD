// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
#include "gm_mesa_gfx_internal.h"
#include "../gm_air_to_nir.h"

#include "nir_format_convert.h"

#include <cstdlib>

using namespace gm::gfx_detail;

namespace gm::gfx_detail {

void
lower_gfx_stage_table_descriptors(nir_shader *nir,
                                  const struct ac_shader_args *args,
                                  struct ac_arg stage_table_va_arg,
                                  struct ac_arg tier2_heap_va_arg,
                                  uint32_t inline_buffer_mask,
                                  const uint8_t *inline_buffer_slots,
                                  const struct ac_arg *inline_buffer_vas,
                                  uint8_t num_inline_buffers,
                                  uint32_t tier2_desc_heap_count)
{
   gm_gfx12_compute_args adapter;
   adapter.ac = *args;
   adapter.stage_table_va = stage_table_va_arg;
   adapter.tier2_heap_va = tier2_heap_va_arg;
   adapter.inline_buffer_mask = inline_buffer_mask;
   adapter.num_inline_buffers =
       std::min<uint8_t>(num_inline_buffers, static_cast<uint8_t>(kGmGfx12MaxInlineBuffers));
   for (uint8_t i = 0; i < adapter.num_inline_buffers; ++i) {
      adapter.inline_buffer_slots[i] = inline_buffer_slots[i];
      adapter.inline_buffer_vas[i] = inline_buffer_vas[i];
   }
   gm_mesa_lower_stage_table_descriptors_ex(nir, &adapter, tier2_desc_heap_count);
}

} // namespace gm::gfx_detail

namespace {

enum class VertexKind { Uint, Sint, Float, Unorm, Snorm, Packed };

struct VertexEncoding {
   unsigned components;
   unsigned bits;
   VertexKind kind;

   bool integer() const { return kind == VertexKind::Uint || kind == VertexKind::Sint; }
};

VertexEncoding
vertex_encoding(GmVertexFormat fmt)
{
   switch (fmt) {
   case GM_VTX_FMT_UCHAR: return {1, 8, VertexKind::Uint};
   case GM_VTX_FMT_UCHAR2: return {2, 8, VertexKind::Uint};
   case GM_VTX_FMT_UCHAR3: return {3, 8, VertexKind::Uint};
   case GM_VTX_FMT_UCHAR4: return {4, 8, VertexKind::Uint};
   case GM_VTX_FMT_UCHAR_NORM: return {1, 8, VertexKind::Unorm};
   case GM_VTX_FMT_UCHAR2_NORM: return {2, 8, VertexKind::Unorm};
   case GM_VTX_FMT_UCHAR3_NORM: return {3, 8, VertexKind::Unorm};
   case GM_VTX_FMT_UCHAR4_NORM: return {4, 8, VertexKind::Unorm};
   case GM_VTX_FMT_CHAR: return {1, 8, VertexKind::Sint};
   case GM_VTX_FMT_CHAR2: return {2, 8, VertexKind::Sint};
   case GM_VTX_FMT_CHAR3: return {3, 8, VertexKind::Sint};
   case GM_VTX_FMT_CHAR4: return {4, 8, VertexKind::Sint};
   case GM_VTX_FMT_CHAR_NORM: return {1, 8, VertexKind::Snorm};
   case GM_VTX_FMT_CHAR2_NORM: return {2, 8, VertexKind::Snorm};
   case GM_VTX_FMT_CHAR3_NORM: return {3, 8, VertexKind::Snorm};
   case GM_VTX_FMT_CHAR4_NORM: return {4, 8, VertexKind::Snorm};
   case GM_VTX_FMT_USHORT: return {1, 16, VertexKind::Uint};
   case GM_VTX_FMT_USHORT2: return {2, 16, VertexKind::Uint};
   case GM_VTX_FMT_USHORT3: return {3, 16, VertexKind::Uint};
   case GM_VTX_FMT_USHORT4: return {4, 16, VertexKind::Uint};
   case GM_VTX_FMT_USHORT_NORM: return {1, 16, VertexKind::Unorm};
   case GM_VTX_FMT_USHORT2_NORM: return {2, 16, VertexKind::Unorm};
   case GM_VTX_FMT_USHORT3_NORM: return {3, 16, VertexKind::Unorm};
   case GM_VTX_FMT_USHORT4_NORM: return {4, 16, VertexKind::Unorm};
   case GM_VTX_FMT_SHORT: return {1, 16, VertexKind::Sint};
   case GM_VTX_FMT_SHORT2: return {2, 16, VertexKind::Sint};
   case GM_VTX_FMT_SHORT3: return {3, 16, VertexKind::Sint};
   case GM_VTX_FMT_SHORT4: return {4, 16, VertexKind::Sint};
   case GM_VTX_FMT_SHORT_NORM: return {1, 16, VertexKind::Snorm};
   case GM_VTX_FMT_SHORT2_NORM: return {2, 16, VertexKind::Snorm};
   case GM_VTX_FMT_SHORT3_NORM: return {3, 16, VertexKind::Snorm};
   case GM_VTX_FMT_SHORT4_NORM: return {4, 16, VertexKind::Snorm};
   case GM_VTX_FMT_HALF: return {1, 16, VertexKind::Float};
   case GM_VTX_FMT_HALF2: return {2, 16, VertexKind::Float};
   case GM_VTX_FMT_HALF3: return {3, 16, VertexKind::Float};
   case GM_VTX_FMT_HALF4: return {4, 16, VertexKind::Float};
   case GM_VTX_FMT_FLOAT: return {1, 32, VertexKind::Float};
   case GM_VTX_FMT_FLOAT2: return {2, 32, VertexKind::Float};
   case GM_VTX_FMT_FLOAT3: return {3, 32, VertexKind::Float};
   case GM_VTX_FMT_FLOAT4: return {4, 32, VertexKind::Float};
   case GM_VTX_FMT_UINT: return {1, 32, VertexKind::Uint};
   case GM_VTX_FMT_UINT2: return {2, 32, VertexKind::Uint};
   case GM_VTX_FMT_UINT3: return {3, 32, VertexKind::Uint};
   case GM_VTX_FMT_UINT4: return {4, 32, VertexKind::Uint};
   case GM_VTX_FMT_INT: return {1, 32, VertexKind::Sint};
   case GM_VTX_FMT_INT2: return {2, 32, VertexKind::Sint};
   case GM_VTX_FMT_INT3: return {3, 32, VertexKind::Sint};
   case GM_VTX_FMT_INT4: return {4, 32, VertexKind::Sint};
   case GM_VTX_FMT_FLOATRG11B10:
   case GM_VTX_FMT_FLOATRGB9E5:
   case GM_VTX_FMT_BGRA8_NORM:
   case GM_VTX_FMT_UINT1010102_NORM:
   case GM_VTX_FMT_INT1010102_NORM:
      return {1, 32, VertexKind::Packed};
   default:
      return {};
   }
}

nir_def *
emit_vertex_format_load_vec4(nir_builder &b, GmVertexFormat fmt, nir_def *addr)
{
   /* Never mark vertex buffer loads ACCESS_CAN_REORDER/ACCESS_NON_WRITEABLE so
    * GPU-written vertex buffers (e.g. compute skinning) remain coherent via VMEM. */
   const auto vmem_acc = static_cast<enum gl_access_qualifier>(0);
   const VertexEncoding enc = vertex_encoding(fmt);
   if (enc.kind != VertexKind::Packed) {
      nir_def *v = nir_load_global(&b, enc.components, enc.bits, addr,
                                   .access = vmem_acc, .align_mul = enc.bits / 8);
      switch (enc.kind) {
      case VertexKind::Uint: v = nir_u2u32(&b, v); break;
      case VertexKind::Sint: v = nir_i2i32(&b, v); break;
      case VertexKind::Float: v = nir_f2f32(&b, v); break;
      case VertexKind::Unorm:
         v = nir_fmul_imm(&b, nir_u2f32(&b, v), enc.bits == 8 ? 1.0f / 255 : 1.0f / 65535);
         break;
      case VertexKind::Snorm:
         v = nir_fmul_imm(&b, nir_i2f32(&b, v), enc.bits == 8 ? 1.0f / 127 : 1.0f / 32767);
         v = nir_fmax(&b, v, nir_imm_float(&b, -1.0f));
         break;
      case VertexKind::Packed: UNREACHABLE("packed vertex attribute");
      }
      if (enc.components == 4)
         return v;
      nir_def *zero = nir_imm_int(&b, 0);
      return nir_vec4(&b, nir_channel(&b, v, 0),
                      enc.components >= 2 ? nir_channel(&b, v, 1) : zero,
                      enc.components >= 3 ? nir_channel(&b, v, 2) : zero,
                      enc.integer() ? nir_imm_int(&b, 1) : nir_imm_float(&b, 1.0f));
   }

   switch (fmt) {
   case GM_VTX_FMT_FLOATRG11B10:
   case GM_VTX_FMT_FLOATRGB9E5: {
      nir_def *raw = nir_load_global(&b, 1, 32, addr, .access = vmem_acc, .align_mul = 4);
      nir_def *rgb = fmt == GM_VTX_FMT_FLOATRG11B10 ? nir_format_unpack_11f11f10f(&b, raw)
                                                     : nir_format_unpack_r9g9b9e5(&b, raw);
      return nir_vec4(&b, nir_channel(&b, rgb, 0), nir_channel(&b, rgb, 1),
                      nir_channel(&b, rgb, 2), nir_imm_float(&b, 1.0f));
   }
   case GM_VTX_FMT_BGRA8_NORM: {
      nir_def *v = nir_load_global(&b, 4, 8, addr, .access = vmem_acc, .align_mul = 1);
      nir_def *f = nir_fmul_imm(&b, nir_u2f32(&b, v), 1.0f / 255.0f);
      return nir_vec4(&b, nir_channel(&b, f, 2), nir_channel(&b, f, 1),
                      nir_channel(&b, f, 0), nir_channel(&b, f, 3));
   }
   case GM_VTX_FMT_UINT1010102_NORM: {
      nir_def *raw = nir_load_global(&b, 1, 32, addr, .access = vmem_acc, .align_mul = 4);
      nir_def *r = nir_fmul_imm(&b, nir_u2f32(&b, nir_ubfe_imm(&b, raw, 0, 10)), 1.0f / 1023.0f);
      nir_def *g = nir_fmul_imm(&b, nir_u2f32(&b, nir_ubfe_imm(&b, raw, 10, 10)), 1.0f / 1023.0f);
      nir_def *bl = nir_fmul_imm(&b, nir_u2f32(&b, nir_ubfe_imm(&b, raw, 20, 10)), 1.0f / 1023.0f);
      nir_def *a = nir_fmul_imm(&b, nir_u2f32(&b, nir_ubfe_imm(&b, raw, 30, 2)), 1.0f / 3.0f);
      return nir_vec4(&b, r, g, bl, a);
   }
   case GM_VTX_FMT_INT1010102_NORM: {
      nir_def *raw = nir_load_global(&b, 1, 32, addr, .access = vmem_acc, .align_mul = 4);
      nir_def *r = nir_fmax(&b, nir_fmul_imm(&b, nir_i2f32(&b, nir_ibfe_imm(&b, raw, 0, 10)), 1.0f / 511.0f),
                            nir_imm_float(&b, -1.0f));
      nir_def *g = nir_fmax(&b, nir_fmul_imm(&b, nir_i2f32(&b, nir_ibfe_imm(&b, raw, 10, 10)), 1.0f / 511.0f),
                            nir_imm_float(&b, -1.0f));
      nir_def *bl = nir_fmax(&b, nir_fmul_imm(&b, nir_i2f32(&b, nir_ibfe_imm(&b, raw, 20, 10)), 1.0f / 511.0f),
                             nir_imm_float(&b, -1.0f));
      nir_def *a = nir_fmax(&b, nir_i2f32(&b, nir_ibfe_imm(&b, raw, 30, 2)), nir_imm_float(&b, -1.0f));
      return nir_vec4(&b, r, g, bl, a);
   }
   default:
      UNREACHABLE("invalid packed vertex format");
   }
}

bool
lower_vs_vertex_inputs(nir_shader *vs_nir,
                       const gm_gfx12_vs_args &vs_args,
                       const GmVertexDescriptor &vdesc,
                       bool &out_used_stage_table,
                       std::string &out_err)
{
   std::vector<nir_intrinsic_instr *> vtx_loads;
   nir_foreach_function_impl (impl, vs_nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_input)
               vtx_loads.push_back(intr);
         }
      }
   }
   if (vtx_loads.empty())
      return true;

   const auto tbl_acc = static_cast<enum gl_access_qualifier>(
       ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);

   auto find_attr = [&](uint32_t attr_idx) -> const GmVertexAttribute * {
      for (const auto &a : vdesc.attributes) {
         if (a.attribute_index == attr_idx)
            return &a;
      }
      return nullptr;
   };

   nir_function_impl *impl = nir_shader_get_entrypoint(vs_nir);
   nir_builder b = nir_builder_create(impl);

   for (nir_intrinsic_instr *intr : vtx_loads) {
      const unsigned loc = nir_intrinsic_io_semantics(intr).location;
      const uint32_t attr_idx =
          (loc >= VERT_ATTRIB_GENERIC0) ? static_cast<uint32_t>(loc - VERT_ATTRIB_GENERIC0) : loc;
      const GmVertexAttribute *attr = find_attr(attr_idx);
      if (!attr || attr->format == GM_VTX_FMT_INVALID) {
         out_err = "missing or invalid GmVertexAttribute for VS input attribute(" +
                   std::to_string(attr_idx) + ")";
         return false;
      }
      if (attr->buffer_index >= kGmGfx12MaxVertexBuffers) {
         out_err = "vertex attribute buffer_index out of range: " + std::to_string(attr->buffer_index);
         return false;
      }
      const GmVertexBufferLayout &layout = vdesc.layouts[attr->buffer_index];
      const VertexEncoding enc = vertex_encoding(attr->format);
      const uint32_t elem_bytes = enc.components * enc.bits / 8;
      if (elem_bytes == 0u) {
         out_err = "unsupported vertex attribute format";
         return false;
      }

      b.cursor = nir_before_instr(&intr->instr);
      out_used_stage_table = true;

      nir_def *stage_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &vs_args.ac, vs_args.stage_table_va));

      /* Buffer base GPU VA (inline User-SGPR if promoted, else Stage Table [buf*8]). */
      nir_def *buf_va = nullptr;
      for (uint8_t i = 0; i < vs_args.num_inline_buffers; ++i) {
         if (vs_args.inline_buffer_slots[i] == attr->buffer_index &&
             vs_args.inline_buffer_vas[i].used) {
            buf_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &vs_args.ac, vs_args.inline_buffer_vas[i]));
            break;
         }
      }
      if (!buf_va) {
         nir_def *va_addr = nir_iadd_imm(&b, stage_va, static_cast<uint64_t>(attr->buffer_index) * 8u);
         buf_va = nir_pack_64_2x32(&b, nir_load_global(&b, 2, 32, va_addr,
                                                       .access = tbl_acc, .align_mul = 8));
      }

      /* Buffer byte length from Stage Table [512 + buf*4] for zero-page safe bounds guard. */
      nir_def *len_addr = nir_iadd_imm(&b, stage_va, 512u + static_cast<uint64_t>(attr->buffer_index) * 4u);
      nir_def *buf_len = nir_load_global(&b, 1, 32, len_addr, .access = tbl_acc, .align_mul = 4);

      /* Dynamic or static vertex stride. */
      nir_def *stride = nullptr;
      if (layout.dynamic_stride) {
         nir_def *stride_addr = nir_iadd_imm(
             &b, stage_va, kGmStageTableVertexStrideBase + static_cast<uint64_t>(attr->buffer_index) * 4u);
         stride = nir_load_global(&b, 1, 32, stride_addr, .access = tbl_acc, .align_mul = 4);
      } else {
         stride = nir_imm_int(&b, static_cast<int>(layout.stride));
      }

      if (layout.step_function == GM_VERTEX_STEP_PER_PATCH ||
          layout.step_function == GM_VERTEX_STEP_PER_PATCH_CONTROL_POINT) {
         out_err = "per-patch vertex buffer layout needs a post-tessellation vertex function";
         return false;
      }

      /* Step function & stepRate divisor index computation. */
      nir_def *elem_idx = nullptr;
      if (layout.step_function == GM_VERTEX_STEP_CONSTANT) {
         elem_idx = nir_imm_int(&b, 0);
      } else if (layout.step_function == GM_VERTEX_STEP_PER_INSTANCE) {
         nir_def *base_inst = nir_load_base_instance(&b);
         if (layout.step_rate == 0u) {
            elem_idx = base_inst;
         } else if (layout.step_rate == 1u) {
            elem_idx = nir_iadd(&b, nir_load_instance_id(&b), base_inst);
         } else {
            nir_def *inst_div = nir_udiv(&b, nir_load_instance_id(&b),
                                         nir_imm_int(&b, static_cast<int>(layout.step_rate)));
            elem_idx = nir_iadd(&b, inst_div, base_inst);
         }
      } else {
         /* Per-vertex fetch uses Metal vertex_id = base_vertex + vertex_id_zero_base. */
         elem_idx = nir_iadd(&b, nir_load_vertex_id_zero_base(&b), nir_load_first_vertex(&b));
      }

      nir_def *byte_off64 = nir_iadd_imm(&b, nir_imul(&b, nir_u2u64(&b, elem_idx), nir_u2u64(&b, stride)),
                                         attr->offset);
      nir_def *val = emit_bounded_vertex_fetch(b, attr->format, buf_va, buf_len, byte_off64);

      const unsigned comp_off = nir_intrinsic_component(intr);
      const unsigned nc = intr->def.num_components;
      unsigned mask = ((1u << nc) - 1u) << comp_off;
      mask &= 0xFu;
      nir_def *sliced = (mask == 0xFu && nc == 4u) ? val : nir_channels(&b, val, mask);
      if (intr->def.bit_size == 16) {
         if (enc.integer())
            sliced = nir_u2u16(&b, sliced);
         else
            sliced = nir_f2f16(&b, sliced);
      }

      nir_def_rewrite_uses(&intr->def, sliced);
      nir_instr_remove(&intr->instr);
   }

   nir_progress(true, impl, nir_metadata_none);
   return true;
}

void
lower_vs_metal_sysvals_and_yflip(nir_shader *vs_nir, bool flip_y_in_vs)
{
   std::vector<nir_intrinsic_instr *> sysvals;
   std::vector<nir_intrinsic_instr *> pos_stores;
   nir_foreach_function_impl (impl, vs_nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_vertex_id ||
                intr->intrinsic == nir_intrinsic_load_instance_id ||
                intr->intrinsic == nir_intrinsic_load_base_vertex) {
               sysvals.push_back(intr);
            } else if (flip_y_in_vs && intr->intrinsic == nir_intrinsic_store_output &&
                       nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_POS) {
               pos_stores.push_back(intr);
            }
         }
      }
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(vs_nir);
   nir_builder b = nir_builder_create(impl);
   for (nir_intrinsic_instr *intr : sysvals) {
      b.cursor = nir_before_instr(&intr->instr);
      nir_def *rep = nullptr;
      if (intr->intrinsic == nir_intrinsic_load_vertex_id) {
         rep = nir_iadd(&b, nir_load_vertex_id_zero_base(&b), nir_load_first_vertex(&b));
      } else if (intr->intrinsic == nir_intrinsic_load_instance_id) {
         /* Metal [[instance_id]] includes base_instance. */
         rep = nir_iadd(&b, nir_load_instance_id(&b), nir_load_base_instance(&b));
      } else {
         rep = nir_load_first_vertex(&b);
      }
      nir_def_rewrite_uses(&intr->def, rep);
      nir_instr_remove(&intr->instr);
   }

   for (nir_intrinsic_instr *intr : pos_stores) {
      const unsigned comp = nir_intrinsic_component(intr);
      const unsigned wrmask = nir_intrinsic_write_mask(intr);
      if (comp <= 1u && ((wrmask >> (1u - comp)) & 1u) != 0u) {
         b.cursor = nir_before_instr(&intr->instr);
         nir_def *val = intr->src[0].ssa;
         const unsigned y_ch = 1u - comp;
         nir_def *neg_y = nir_fneg(&b, nir_channel(&b, val, y_ch));
         nir_def *updated =
             (val->num_components == 1) ? neg_y : nir_vector_insert_imm(&b, val, neg_y, y_ch);
         nir_src_rewrite(&intr->src[0], updated);
      }
   }

   if (!sysvals.empty() || !pos_stores.empty())
      nir_progress(true, impl, nir_metadata_none);
}

void
lower_vs_ngg_abi_intrinsics(nir_shader *vs_nir,
                            const gm_gfx12_vs_args &vs_args,
                            uint32_t vs_out_count,
                            uint32_t num_verts_per_prim)
{
   const uint32_t total_params = std::max<uint32_t>(1u, vs_out_count);
   const auto smem_acc = static_cast<enum gl_access_qualifier>(
       ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);

   nir_foreach_function_impl (impl, vs_nir) {
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_ring_attr_amd) {
               b.cursor = nir_before_instr(instr);
               nir_def *ring_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &vs_args.ac, vs_args.ac.ring_offsets));
               nir_def *rsrc = nir_load_global(&b, 4, 32, ring_va, .access = smem_acc, .align_mul = 16);
               nir_def *dw1 = nir_ior_imm(&b, nir_channel(&b, rsrc, 1),
                                          S_008F04_STRIDE(16u * total_params));
               rsrc = nir_vector_insert_imm(&b, rsrc, dw1, 1);
               nir_def_rewrite_uses(&intr->def, rsrc);
               nir_instr_remove(instr);
               changed = true;
            } else if (intr->intrinsic == nir_intrinsic_load_provoking_vtx_in_prim_amd) {
               b.cursor = nir_before_instr(instr);
               nir_def *st = ac_nir_load_arg(&b, &vs_args.ac, vs_args.ngg_state);
               nir_def *is_last = nir_ine_imm(&b, nir_iand_imm(&b, st, 1), 0);
               nir_def *pv = nir_bcsel(&b, is_last,
                                       nir_imm_int(&b, static_cast<int>(num_verts_per_prim - 1u)),
                                       nir_imm_int(&b, 0));
               nir_def_rewrite_uses(&intr->def, pv);
               nir_instr_remove(instr);
               changed = true;
            }
         }
      }
      if (changed)
         nir_progress(true, impl, nir_metadata_none);
   }
}

} // namespace

namespace gm::gfx_detail {

nir_def *
emit_bounded_vertex_fetch(nir_builder &b, GmVertexFormat fmt, nir_def *buf_va, nir_def *buf_len,
                          nir_def *byte_off64)
{
   const VertexEncoding enc = vertex_encoding(fmt);
   const uint32_t elem_bytes = enc.components * enc.bits / 8;
   if (elem_bytes == 0u)
      return nullptr;
   nir_def *end_off64 = nir_iadd_imm(&b, byte_off64, elem_bytes);
   nir_def *in_bounds = nir_uge(&b, nir_u2u64(&b, buf_len), end_off64);

   nir_if *bounds_if = nir_push_if(&b, in_bounds);
   nir_def *loaded_v4 = emit_vertex_format_load_vec4(b, fmt, nir_iadd(&b, buf_va, byte_off64));
   nir_push_else(&b, bounds_if);
   nir_def *fallback_v4 = enc.integer()
                              ? nir_imm_ivec4(&b, 0, 0, 0, 1)
                              : nir_vec4(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f),
                                         nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_pop_if(&b, bounds_if);
   return nir_if_phi(&b, loaded_v4, fallback_v4);
}

void
lower_fs_metal_pre_link_intrinsics(nir_shader *fs_nir, bool &out_uses_barycentric_coord)
{
   out_uses_barycentric_coord = false;
   nir_foreach_function_impl (impl, fs_nir) {
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_store_output: {
               nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
               if (sem.location == FRAG_RESULT_DATA0 && sem.dual_source_blend_index == 1u) {
                  sem.location = FRAG_RESULT_DUAL_SRC_BLEND;
                  nir_intrinsic_set_io_semantics(intr, sem);
                  changed = true;
               }
               break;
            }
            case nir_intrinsic_load_input: {
               nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
               if (sem.location == VARYING_SLOT_LAYER) {
                  b.cursor = nir_before_instr(instr);
                  nir_def *layer = nir_load_layer_id(&b);
                  if (intr->def.bit_size == 16)
                     layer = nir_u2u16(&b, layer);
                  nir_def_rewrite_uses(&intr->def, layer);
                  nir_instr_remove(instr);
                  changed = true;
               }
               break;
            }
            case nir_intrinsic_load_frag_coord: {
               b.cursor = nir_before_instr(instr);
               nir_def *xy = nir_load_frag_coord_xy(&b);
               nir_def *z = nir_load_frag_coord_z(&b);
               nir_def *w = nir_load_frag_coord_w_rcp(&b);
               nir_def *fc = nir_vec4(&b, nir_channel(&b, xy, 0), nir_channel(&b, xy, 1), z, w);
               nir_def_rewrite_uses(&intr->def, fc);
               nir_instr_remove(instr);
               changed = true;
               break;
            }
            case nir_intrinsic_load_barycentric_coord_pixel:
            case nir_intrinsic_load_barycentric_coord_centroid:
            case nir_intrinsic_load_barycentric_coord_sample: {
               out_uses_barycentric_coord = true;
               b.cursor = nir_before_instr(instr);
               const unsigned mode = nir_intrinsic_interp_mode(intr);
               nir_def *p = nullptr;
               if (intr->intrinsic == nir_intrinsic_load_barycentric_coord_sample) {
                  struct _nir_load_barycentric_sample_indices bi{};
                  bi.interp_mode = mode;
                  p = _nir_build_load_barycentric_sample(&b, 32, bi);
               } else if (intr->intrinsic == nir_intrinsic_load_barycentric_coord_centroid) {
                  struct _nir_load_barycentric_centroid_indices bi{};
                  bi.interp_mode = mode;
                  p = _nir_build_load_barycentric_centroid(&b, 32, bi);
               } else {
                  struct _nir_load_barycentric_pixel_indices bi{};
                  bi.interp_mode = mode;
                  p = _nir_build_load_barycentric_pixel(&b, 32, bi);
               }
               nir_def *p1 = nir_channel(&b, p, 0);
               nir_def *p2 = nir_channel(&b, p, 1);
               nir_def *p0 = nir_fsub(&b, nir_fsub_imm(&b, 1.0f, p2), p1);

               nir_def *quad_id = nir_ushr_imm(&b, nir_load_subgroup_invocation(&b), 2);
               nir_def *pv_word = nir_load_provoking_vtx_amd(&b);
               nir_def *pv_id = nir_ubfe(&b, pv_word, nir_ishl_imm(&b, quad_id, 1), nir_imm_int(&b, 2));

               nir_def *c0 = nir_bcsel(&b, nir_ieq_imm(&b, pv_id, 2), p2,
                                       nir_bcsel(&b, nir_ieq_imm(&b, pv_id, 1), p1, p0));
               nir_def *c1 = nir_bcsel(&b, nir_ieq_imm(&b, pv_id, 2), p0,
                                       nir_bcsel(&b, nir_ieq_imm(&b, pv_id, 1), p2, p1));
               nir_def *c2 = nir_bcsel(&b, nir_ieq_imm(&b, pv_id, 2), p1,
                                       nir_bcsel(&b, nir_ieq_imm(&b, pv_id, 1), p0, p2));
               nir_def *bc = nir_vec3(&b, c0, c1, c2);
               if (intr->def.bit_size == 16)
                  bc = nir_f2f16(&b, bc);
               nir_def_rewrite_uses(&intr->def, bc);
               nir_instr_remove(instr);
               changed = true;
               break;
            }
            default:
               break;
            }
         }
      }
      if (changed)
         nir_progress(true, impl, nir_metadata_none);
   }
}

void
lower_fs_provoking_vtx_arg(nir_shader *fs_nir, const gm_gfx12_fs_args &fs_args)
{
   if (!fs_args.ac.load_provoking_vtx.used)
      return;
   nir_foreach_function_impl (impl, fs_nir) {
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_provoking_vtx_amd) {
               b.cursor = nir_before_instr(instr);
               nir_def *pv = ac_nir_load_arg(&b, &fs_args.ac, fs_args.ac.load_provoking_vtx);
               nir_def_rewrite_uses(&intr->def, pv);
               nir_instr_remove(instr);
               changed = true;
            }
         }
      }
      if (changed)
         nir_progress(true, impl, nir_metadata_none);
   }
}

bool
effective_link_opt_varyings(bool opt_val)
{
   if (!opt_val)
      return false;
   const char *env = std::getenv("GARNET_LINK_OPT_VARYINGS");
   return !(env && std::strcmp(env, "0") == 0);
}

bool
effective_ngg_culling(bool opt_val)
{
   const char *env = std::getenv("GARNET_NGGC");
   if (env && std::strcmp(env, "0") == 0)
      return false;
   return opt_val || (env && std::strcmp(env, "1") == 0);
}

/* The vertex shaders that may run a second time with fewer vertices, after RADV's
 * radv_consider_culling: only triangles are culled; a shader that writes memory or reads the lane
 * it runs in would behave differently; and with many outputs the repacking costs more than it saves. */
static bool
vs_allows_ngg_culling(const nir_shader *nir, uint32_t verts_per_prim, uint32_t param_exports)
{
   return verts_per_prim == 3u && !nir->info.writes_memory &&
          !BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SUBGROUP_INVOCATION) &&
          param_exports <= 12u;
}

bool
lower_ngg_cull_abi_intrinsics(nir_shader *nir,
                              const struct ac_shader_args *ac,
                              struct ac_arg stage_table_va_arg)
{
   const auto smem_acc = static_cast<enum gl_access_qualifier>(
       ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_SMEM_AMD);
   bool any_lowered = false;

   auto load_settings = [&](nir_builder &b) -> nir_def * {
      nir_def *stage_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, ac, stage_table_va_arg));
      nir_def *addr = nir_iadd_imm(&b, stage_va, kGmStageTableNggcSettingsOffset);
      return nir_load_global(&b, 1, 32, addr, .access = smem_acc, .align_mul = 4);
   };

   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            b.cursor = nir_before_instr(instr);
            nir_def *rep = nullptr;

            switch (intr->intrinsic) {
            case nir_intrinsic_load_cull_any_enabled_amd: {
               nir_def *gs_tg_info = ac_nir_load_arg(&b, ac, ac->gs_tg_info);
               nir_def *small_wg = nir_ieq_imm(
                   &b, nir_iand_imm(&b, gs_tg_info, BITFIELD_RANGE(22 + 4, 9 - 4)), 0);
               if (nir->info.cull_distance_array_size) {
                  rep = nir_imm_true(&b);
               } else if (nir->info.clip_distance_array_size) {
                  rep = nir_inot(&b, small_wg);
               } else {
                  const uint32_t all_flags =
                      kGmNggcCullFaceNegativeDet | kGmNggcCullFacePositiveDet | kGmNggcSmallPrimitives;
                  nir_def *mask = nir_bcsel(&b, small_wg, nir_imm_int(&b, 0),
                                            nir_imm_int(&b, static_cast<int>(all_flags)));
                  rep = nir_ine_imm(&b, nir_iand(&b, load_settings(b), mask), 0);
               }
               break;
            }
            case nir_intrinsic_load_cull_face_negative_determinant_enabled_amd:
               rep = nir_ine_imm(&b, nir_iand_imm(&b, load_settings(b), kGmNggcCullFaceNegativeDet), 0);
               break;
            case nir_intrinsic_load_cull_face_positive_determinant_enabled_amd:
               rep = nir_ine_imm(&b, nir_iand_imm(&b, load_settings(b), kGmNggcCullFacePositiveDet), 0);
               break;
            case nir_intrinsic_load_cull_small_triangles_enabled_amd:
            case nir_intrinsic_load_cull_small_lines_enabled_amd:
               rep = nir_ine_imm(&b, nir_iand_imm(&b, load_settings(b), kGmNggcSmallPrimitives), 0);
               break;
            case nir_intrinsic_load_cull_small_triangle_precision_amd:
            case nir_intrinsic_load_cull_small_line_precision_amd: {
               nir_def *exp = nir_ishr_imm(&b, load_settings(b), 24u);
               rep = nir_ldexp(&b, nir_imm_float(&b, 1.0f), exp);
               break;
            }
            case nir_intrinsic_load_cull_triangle_viewport_xy_scale_and_offset_amd:
            case nir_intrinsic_load_cull_line_viewport_xy_scale_and_offset_amd: {
               nir_def *stage_va = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, ac, stage_table_va_arg));
               nir_def *addr = nir_iadd_imm(&b, stage_va, kGmStageTableNggcViewportOffset);
               rep = nir_load_global(&b, 4, 32, addr, .access = smem_acc, .align_mul = 16);
               break;
            }
            case nir_intrinsic_load_initial_edgeflags_amd:
               rep = nir_imm_int(&b, 0);
               break;
            default:
               break;
            }

            if (rep) {
               nir_def_rewrite_uses(&intr->def, rep);
               nir_instr_remove(instr);
               changed = true;
               any_lowered = true;
            }
         }
      }
      if (changed)
         nir_progress(true, impl, nir_metadata_none);
   }
   return any_lowered;
}

/* Moves an instruction chain above a loop. Only ALU math and constants move; anything else has to
 * be outside the loop already. */
bool
hoist_above_loop(nir_def *def, const nir_loop *loop, nir_cursor cursor)
{
   nir_instr *instr = nir_def_instr(def);
   const nir_cf_node *node = &instr->block->cf_node;
   while (node && node != &loop->cf_node)
      node = node->parent;
   if (!node)
      return true;
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!hoist_above_loop(alu->src[i].src.ssa, loop, cursor))
            return false;
      }
   } else if (instr->type != nir_instr_type_load_const && instr->type != nir_instr_type_undef) {
      return false;
   }
   nir_instr_move(cursor, instr);
   return true;
}

/*
 * A LOD query reads its quad neighbours' coordinate registers, even those of lanes that already left
 * a divergent descriptor loop. Compute the coordinates before the loop and use them again after it,
 * so no result inside the loop can be given their registers.
 */
void
keep_lod_query_coords_live(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_convert_to_lcssa, true, true);
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_divergence);
      std::vector<nir_tex_instr *> queries;
      nir_foreach_block (block, impl) {
         if (!block->divergent)
            continue;
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex && nir_instr_as_tex(instr)->op == nir_texop_lod &&
                nir_tex_instr_src_index(nir_instr_as_tex(instr), nir_tex_src_coord) >= 0)
               queries.push_back(nir_instr_as_tex(instr));
         }
      }
      bool progress = false;
      for (nir_tex_instr *tex : queries) {
         nir_cf_node *node = tex->instr.block->cf_node.parent;
         while (node->type != nir_cf_node_loop && node->type != nir_cf_node_function)
            node = node->parent;
         if (node->type != nir_cf_node_loop)
            continue;
         nir_loop *loop = nir_cf_node_as_loop(node);
         nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
         if (!hoist_above_loop(coord, loop, nir_before_cf_node(node)))
            continue;
         nir_block *after = nir_cf_node_as_block(nir_cf_node_next(node));
         nir_foreach_phi (phi, after) {
            bool from_query = false;
            nir_foreach_phi_src (src, phi)
               from_query |= src->src.ssa == &tex->def;
            if (!from_query)
               continue;
            nir_builder b = nir_builder_at(nir_after_phis(after));
            /* Flips nothing (an even number is never one), yet uses the coordinates here. The result
             * takes part too, so that two loops cannot share one use of them. */
            nir_def *bits = nir_u2u32(&b, nir_channel(&b, &phi->def, 0));
            for (unsigned i = 0; i < coord->num_components; ++i)
               bits = nir_ior(&b, bits, nir_u2u32(&b, nir_channel(&b, coord, i)));
            nir_def *never = nir_ieq_imm(&b, nir_ishl_imm(&b, bits, 1), 1);
            nir_def *kept = nir_ixor(&b, &phi->def, nir_b2iN(&b, never, phi->def.bit_size));
            nir_def_rewrite_uses_after(&phi->def, kept);
            progress = true;
            break;
         }
      }
      nir_progress(progress, impl, nir_metadata_control_flow);
   }
}

void
run_gfx12_common_nir_backend_passes(nir_shader *nir,
                                    const struct radeon_info *rad_info,
                                    const struct ac_shader_args *args,
                                    enum ac_hw_stage hw_stage,
                                    unsigned wave_size,
                                    unsigned workgroup_size)
{
   NIR_PASS(_, nir, nir_lower_continue_constructs);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   gm_mesa_unroll_private_array_loops(nir);
   NIR_PASS(_, nir, nir_lower_vars_to_scratch, 64,
            glsl_get_natural_size_align_bytes, glsl_get_natural_size_align_bytes);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp),
            UINT32_MAX);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp),
            nullptr);

   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_doubles, nullptr, nir->options->lower_doubles_options);
   NIR_PASS(_, nir, nir_normalize_sin_cos);
   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32 | 64, false);
   NIR_PASS(_, nir, nir_lower_pack);

   ac_nir_lower_tex_coords_options tex_coord_opts = {};
   tex_coord_opts.lower_array_layer_round_even = !rad_info->compiler_info.conformant_trunc_coord;
   tex_coord_opts.fix_derivs_in_divergent_cf = nir->info.stage == MESA_SHADER_FRAGMENT;
   tex_coord_opts.max_wqm_vgprs = 64;
   NIR_PASS(_, nir, ac_nir_lower_tex_coords, &tex_coord_opts);
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      keep_lod_query_coords_live(nir);

   ac_nir_lower_image_tex_options img_tex_opts = {};
   img_tex_opts.gfx_level = rad_info->gfx_level;
   NIR_PASS(_, nir, ac_nir_lower_image_tex, &img_tex_opts);
   NIR_PASS(_, nir, ac_nir_lower_resinfo, rad_info->gfx_level);
   gm_mesa_resolve_descriptor_ops(nir);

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

   const ac_nir_lower_intrinsics_to_args_options args_opts = {
       .gfx_level = rad_info->gfx_level,
       .has_ls_vgpr_init_bug = false,
       .hw_stage = hw_stage,
       .wave_size = wave_size,
       .workgroup_size = workgroup_size,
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

   auto run_algebraic = [&](nir_shader *s) {
      bool progress = true;
      for (int iter = 0; progress && iter < 16; ++iter) {
         progress = false;
         NIR_PASS(_, s, nir_opt_copy_prop);
         NIR_PASS(_, s, nir_opt_dce);
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_opt_cse);
         NIR_PASS(progress, s, nir_opt_algebraic);
         NIR_PASS(progress, s, nir_lower_pack);
      }
      bool late_progress = true;
      for (int iter = 0; late_progress && iter < 8; ++iter) {
         late_progress = false;
         NIR_PASS(late_progress, s, nir_opt_algebraic_late);
         NIR_PASS(late_progress, s, nir_lower_pack);
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_opt_copy_prop);
         NIR_PASS(_, s, nir_opt_dce);
         NIR_PASS(_, s, nir_opt_cse);
      }
   };

   NIR_PASS(_, nir, nir_lower_alu_to_scalar, nullptr, nullptr);
   run_algebraic(nir);

   NIR_PASS(_, nir, nir_lower_fp16_casts, nir_lower_fp16_split_fp64);
   enum amd_gfx_level gfx_level = rad_info->gfx_level;
   if (ac_nir_might_lower_bit_size(nir)) {
      nir_divergence_analysis(nir);
      NIR_PASS(_, nir, nir_lower_bit_size, ac_nir_lower_bit_size_callback, &gfx_level);
      NIR_PASS(_, nir, nir_lower_alu_to_scalar, nullptr, nullptr);
      run_algebraic(nir);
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
}

} // namespace gm::gfx_detail


namespace {

bool
is_non_varying_output_slot(unsigned loc)
{
   switch (loc) {
   case VARYING_SLOT_POS:
   case VARYING_SLOT_PSIZ:
   case VARYING_SLOT_LAYER:
   case VARYING_SLOT_VIEWPORT:
   case VARYING_SLOT_CLIP_DIST0:
   case VARYING_SLOT_CLIP_DIST1:
   case VARYING_SLOT_CULL_DIST0:
   case VARYING_SLOT_CULL_DIST1:
   case VARYING_SLOT_PRIMITIVE_INDICES:
   case VARYING_SLOT_PRIMITIVE_COUNT:
   case VARYING_SLOT_CULL_PRIMITIVE:
      return true;
   default:
      return false;
   }
}

uint32_t
count_varying_output_stores(const nir_shader *nir)
{
   uint32_t count = 0;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output &&
                intr->intrinsic != nir_intrinsic_store_per_vertex_output &&
                intr->intrinsic != nir_intrinsic_store_per_primitive_output) {
               continue;
            }
            const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (sem.no_varying || is_non_varying_output_slot(sem.location))
               continue;
            const unsigned wrmask = nir_intrinsic_write_mask(intr);
            count += static_cast<uint32_t>(__builtin_popcount(wrmask));
         }
      }
   }
   return count;
}

void
run_link_post_varying_cleanup(nir_shader *nir)
{
   bool progress = true;
   for (int iter = 0; progress && iter < 8; ++iter) {
      progress = false;
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_lower_pack);
      NIR_PASS(progress, nir, nir_opt_undef);
   }
   NIR_PASS(_, nir, nir_opt_dce);
}

} // namespace

bool
gm_mesa_opt_link_varyings_gfx12(nir_shader *producer_nir,
                                nir_shader *consumer_nir,
                                bool enable_opt,
                                uint32_t *out_pre_stores,
                                uint32_t *out_post_stores)
{
   if (out_pre_stores)
      *out_pre_stores = 0;
   if (out_post_stores)
      *out_post_stores = 0;
   if (!producer_nir || !consumer_nir)
      return false;
   if (producer_nir->info.stage != MESA_SHADER_VERTEX &&
       producer_nir->info.stage != MESA_SHADER_TESS_EVAL &&
       producer_nir->info.stage != MESA_SHADER_MESH) {
      return false;
   }
   if (consumer_nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   const uint32_t pre_stores = count_varying_output_stores(producer_nir);
   if (out_pre_stores)
      *out_pre_stores = pre_stores;

   if (!effective_link_opt_varyings(enable_opt)) {
      if (out_post_stores)
         *out_post_stores = pre_stores;
      return false;
   }

   /* nir_opt_varyings requires scalar I/O on the producer-consumer interface.
    * Keep VS inputs vector so lower_vs_vertex_inputs preserves vertex fetches. */
   const nir_variable_mode prod_scalar_modes =
       (producer_nir->info.stage == MESA_SHADER_TESS_EVAL)
           ? static_cast<nir_variable_mode>(nir_var_shader_in | nir_var_shader_out)
           : nir_var_shader_out;
   NIR_PASS(_, producer_nir, nir_lower_io_to_scalar, prod_scalar_modes, nullptr, nullptr);
   NIR_PASS(_, consumer_nir, nir_lower_io_to_scalar,
            static_cast<nir_variable_mode>(nir_var_shader_in | nir_var_shader_out),
            nullptr, nullptr);

   /* Pre-link prerequisites matching Mesa 27 RADV: no undef stores, folded
    * constant offsets, and refreshed load/store alignments. */
   NIR_PASS(_, producer_nir, nir_opt_copy_prop);
   NIR_PASS(_, producer_nir, nir_opt_constant_folding);
   NIR_PASS(_, producer_nir, nir_opt_dce);
   NIR_PASS(_, producer_nir, nir_opt_undef);
   NIR_PASS(_, producer_nir, nir_opt_load_store_update_alignments);
   nir_shader_gather_info(producer_nir, nir_shader_get_entrypoint(producer_nir));

   NIR_PASS(_, consumer_nir, nir_opt_copy_prop);
   NIR_PASS(_, consumer_nir, nir_opt_constant_folding);
   NIR_PASS(_, consumer_nir, nir_opt_dce);
   NIR_PASS(_, consumer_nir, nir_opt_undef);
   NIR_PASS(_, consumer_nir, nir_opt_load_store_update_alignments);
   nir_shader_gather_info(consumer_nir, nir_shader_get_entrypoint(consumer_nir));

   /* Pass uniform/UBO limits as 0 so cross-stage descriptor movement never
    * crosses Garnet's per-stage Stage Binding Table boundary. */
   const nir_opt_varyings_progress p =
       nir_opt_varyings(producer_nir, consumer_nir, true, 0, 0, false);

   if (p & nir_progress_producer)
      run_link_post_varying_cleanup(producer_nir);
   if (p & nir_progress_consumer)
      run_link_post_varying_cleanup(consumer_nir);

   NIR_PASS(_, producer_nir, nir_remove_dead_variables,
            static_cast<nir_variable_mode>(nir_var_shader_out | nir_var_function_temp |
                                           nir_var_shader_temp),
            nullptr);
   NIR_PASS(_, consumer_nir, nir_remove_dead_variables,
            static_cast<nir_variable_mode>(nir_var_shader_in | nir_var_shader_out |
                                           nir_var_function_temp | nir_var_shader_temp),
            nullptr);

   /* Always re-gather shader info: I/O-only edits may not set progress bits. */
   nir_shader_gather_info(producer_nir, nir_shader_get_entrypoint(producer_nir));
   nir_shader_gather_info(consumer_nir, nir_shader_get_entrypoint(consumer_nir));

   if (out_post_stores)
      *out_post_stores = count_varying_output_stores(producer_nir);
   return true;
}

namespace gm::gfx_detail {

nir_def *
load_sample_position(nir_builder &b, nir_def *sample_index)
{
   struct _nir_vulkan_resource_index_indices ri = {};
   nir_def *table = _nir_build_vulkan_resource_index(
       &b, 1, 32, nir_imm_int(&b, gm::air::kGmStageTableSlot), ri);
   struct _nir_load_ubo_indices li = {};
   li.align_mul = 8;
   li.range_base = gm::air::kGmStageTableSamplePositionsBase;
   li.range = 8u * 8u;
   return _nir_build_load_ubo(&b, 2, 32, table,
                              nir_iadd_imm(&b, nir_imul_imm(&b, sample_index, 8),
                                           gm::air::kGmStageTableSamplePositionsBase), li);
}

bool
lower_msaa_arbitrary_sample_interp(nir_shader *fs_nir,
                                   const GmGfxCompileOptions &opts,
                                   std::string &out_err)
{
   if (opts.raster_sample_count <= 1u)
      return true;

   const uint32_t sc = opts.raster_sample_count;
   const bool valid_count = sc == 2u || sc == 4u || sc == 8u;

   nir_foreach_function_impl (impl, fs_nir) {
      bool changed = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_barycentric_at_sample)
               continue;
            bool current_sample = false;
            if (opts.sample_shading && intr->src[0].ssa && nir_def_is_intrinsic(intr->src[0].ssa)) {
               nir_intrinsic_instr *si = nir_def_as_intrinsic(intr->src[0].ssa);
               current_sample = (si->intrinsic == nir_intrinsic_load_sample_id);
            }
            if (current_sample)
               continue;
            if (!valid_count) {
               out_err = "UNSUPPORTED(pull_model: unsupported MSAA sample count " +
                         std::to_string(sc) + ")";
               return false;
            }
            b.cursor = nir_before_instr(instr);
            nir_def *idx = intr->src[0].ssa ? intr->src[0].ssa : nir_imm_int(&b, 0);
            if (idx->bit_size != 32u)
               idx = nir_u2u32(&b, idx);
            idx = nir_umin(&b, idx, nir_imm_int(&b, static_cast<int>(sc - 1u)));
            /* The pass chooses the positions, so they come from the stage table. */
            nir_def *offset = nir_fadd_imm(&b, load_sample_position(b, idx), -0.5f);
            struct _nir_load_barycentric_at_offset_indices oidx = {};
            oidx.interp_mode = nir_intrinsic_interp_mode(intr);
            nir_def *rep = _nir_build_load_barycentric_at_offset(&b, 32, offset, oidx);
            nir_def_rewrite_uses(&intr->def, rep);
            nir_instr_remove(instr);
            changed = true;
         }
      }
      if (changed) {
         nir_progress(true, impl, nir_metadata_control_flow);
      }
   }
   return true;
}

} // namespace gm::gfx_detail

bool
lower_gfx_stage_ray_queries(nir_shader *nir,
                            const struct radeon_info *rad_info,
                            bool enable_rt_lowering,
                            const gm_gfx12_rt_lower_options &rt_opts,
                            gm_gfx12_rt_lower_result &out_rt,
                            const char *stage_tag,
                            std::string &out_err)
{
   if (!enable_rt_lowering) {
      if (nir->info.ray_queries > 0u) {
         out_err = std::string(stage_tag) + ": ray_queries require enable_rt_lowering = true";
         return false;
      }
      return true;
   }
   if (!gm_mesa_lower_ray_queries_gfx12(nir, rad_info, rt_opts, &out_rt)) {
      out_err = out_rt.error.empty()
                    ? (std::string(stage_tag) + ": gm_mesa_lower_ray_queries_gfx12 failed")
                    : out_rt.error;
      return false;
   }
   if (out_rt.lowered_ray_queries) {
      nir_validate_shader(nir, stage_tag);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_split_struct_vars,
               static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp));
   }
   return true;
}

GmGfxCompiledPipeline
gm_mesa_compile_graphics_gfx12(nir_shader *vs_nir,
                               nir_shader *fs_nir,
                               const struct radeon_info *rad_info,
                               const GmGfxCompileOptions &opts)
{
   GmGfxCompiledPipeline pipe;
   if (!vs_nir || !rad_info) {
      pipe.error = "null vs_nir or radeon_info";
      return pipe;
   }
   if (rad_info->family != CHIP_GFX1200 && rad_info->family != CHIP_GFX1201) {
      pipe.error = "unsupported GFX12 family (expected CHIP_GFX1200 or CHIP_GFX1201)";
      return pipe;
   }
   if (opts.num_vertices_per_primitive < 1u || opts.num_vertices_per_primitive > 3u) {
      pipe.error = "invalid num_vertices_per_primitive (expected 1, 2, or 3)";
      return pipe;
   }

   /* 1. Cleanup AIR frontend temporaries and validate entry NIR. */
   gm_mesa_cleanup_air_nir(vs_nir);
   nir_validate_shader(vs_nir, "gm_mesa_compile_graphics_gfx12: vs entry");

   gm_gfx12_rt_lower_result vs_rt;
   if (!lower_gfx_stage_ray_queries(vs_nir, rad_info, opts.enable_rt_lowering, opts.rt_opts,
                                    vs_rt, "gm_mesa_compile_graphics_gfx12: vs post-rq-lower",
                                    pipe.error)) {
      return pipe;
   }

   bool fs_uses_barycentric = false;
   gm_gfx12_rt_lower_result fs_rt;
   if (fs_nir) {
      gm_mesa_cleanup_air_nir(fs_nir);
      nir_validate_shader(fs_nir, "gm_mesa_compile_graphics_gfx12: fs entry");
      lower_fs_metal_pre_link_intrinsics(fs_nir, fs_uses_barycentric);
      if (!lower_msaa_arbitrary_sample_interp(fs_nir, opts, pipe.error)) {
         return pipe;
      }
      if (!lower_gfx_stage_ray_queries(fs_nir, rad_info, opts.enable_rt_lowering, opts.rt_opts,
                                       fs_rt, "gm_mesa_compile_graphics_gfx12: fs post-rq-lower",
                                       pipe.error)) {
         return pipe;
      }
      NIR_PASS(_, fs_nir, nir_lower_io_to_scalar,
               static_cast<nir_variable_mode>(nir_var_shader_in | nir_var_shader_out),
               nullptr, nullptr);
      NIR_PASS(_, fs_nir, nir_opt_dce);
   }

   /* 2. Link-time nir_opt_varyings + dead-varying/constant propagation before I/O slot synthesis. */
   uint32_t pre_link_stores = 0;
   uint32_t post_link_stores = 0;
   bool link_opt_applied = false;
   if (fs_nir) {
      link_opt_applied = gm_mesa_opt_link_varyings_gfx12(
          vs_nir, fs_nir, opts.enable_link_opt_varyings, &pre_link_stores, &post_link_stores);
   }

   /* 3. Deterministic VS -> FS I/O linking & GFX12 SPI/PA/DB register synthesis. */
   if (!gm_mesa_link_graphics_io_gfx12(vs_nir, fs_nir, opts, &pipe.io_link, &pipe.error))
      return pipe;
   pipe.io_link.fs_uses_barycentric_coord = fs_uses_barycentric;
   pipe.io_link.link_opt_varyings_applied = link_opt_applied;
   pipe.io_link.pre_link_vs_output_stores = pre_link_stores;
   pipe.io_link.post_link_vs_output_stores = post_link_stores;

   /* ============================= VS (GFX12 NGG) ============================= */
   {
      const unsigned vs_wave_size = (opts.vs_wave32 || opts.vs_requires_simdgroup_32) ? 32u : 64u;
      const unsigned ngg_wg_size = 128u;
      pipe.io_link.ngg_max_workgroup_size = ngg_wg_size;

      gm_gfx12_vs_args vs_args;
      build_gfx12_vs_args(vs_nir, opts, vs_args);

      lower_vs_metal_sysvals_and_yflip(vs_nir, opts.flip_y_in_vs);

      std::string vtx_err;
      if (!lower_vs_vertex_inputs(vs_nir, vs_args, opts.vertex_descriptor,
                                  vs_args.uses_stage_table, vtx_err)) {
         pipe.error = vtx_err;
         return pipe;
      }

      lower_gfx_stage_table_descriptors(vs_nir, &vs_args.ac, vs_args.stage_table_va,
                                        vs_args.tier2_heap_va, vs_args.inline_buffer_mask,
                                        vs_args.inline_buffer_slots, vs_args.inline_buffer_vas,
                                        vs_args.num_inline_buffers, opts.tier2_desc_heap_count);

      NIR_PASS(_, vs_nir, nir_lower_io_to_scalar, nir_var_shader_out, nullptr, nullptr);
      nir_shader_gather_info(vs_nir, nir_shader_get_entrypoint(vs_nir));

      const bool use_ngg_culling =
          effective_ngg_culling(opts.enable_ngg_culling) &&
          vs_allows_ngg_culling(vs_nir, opts.num_vertices_per_primitive, pipe.io_link.vs_out_count);
      pipe.io_link.ngg_culling_enabled = use_ngg_culling;

      ac_nir_lower_ngg_options ngg_opts = {};
      ngg_opts.compiler_info = &rad_info->compiler_info;
      ngg_opts.max_workgroup_size = ngg_wg_size;
      ngg_opts.wave_size = vs_wave_size;
      ngg_opts.export_clipdist_mask = pipe.io_link.clip_dist_mask;
      ngg_opts.cull_clipdist_mask = use_ngg_culling ? pipe.io_link.clip_dist_mask : 0u;
      ngg_opts.vs_output_param_offset = pipe.io_link.vs_output_param_offset;
      ngg_opts.has_param_exports = (pipe.io_link.vs_out_count > 0);
      ngg_opts.can_cull = use_ngg_culling;
      ngg_opts.skip_viewport_state_culling = use_ngg_culling && pipe.io_link.vs_writes_viewport;
      ngg_opts.disable_streamout = true;
      ngg_opts.num_vertices_per_primitive = opts.num_vertices_per_primitive;
      ngg_opts.early_prim_export = !use_ngg_culling;
      ngg_opts.passthrough = !use_ngg_culling;
      ngg_opts.export_primitive_id = pipe.io_link.vs_exports_prim_id;

      NIR_PASS(_, vs_nir, ac_nir_lower_ngg_nogs, &ngg_opts,
               &pipe.io_link.ngg_lds_vertex_size, &pipe.io_link.ngg_lds_scratch_size);

      lower_vs_ngg_abi_intrinsics(vs_nir, vs_args, pipe.io_link.vs_out_count,
                                  opts.num_vertices_per_primitive);
      if (use_ngg_culling) {
         if (lower_ngg_cull_abi_intrinsics(vs_nir, &vs_args.ac, vs_args.stage_table_va))
            vs_args.uses_stage_table = true;
      }

      run_gfx12_common_nir_backend_passes(vs_nir, rad_info, &vs_args.ac,
                                          AC_HW_NEXT_GEN_GEOMETRY_SHADER, vs_wave_size,
                                          ngg_wg_size);
      nir_validate_shader(vs_nir, "gm_mesa_compile_graphics_gfx12: vs pre-aco");

      struct aco_compiler_options aco_opts = {};
      aco_opts.compiler_info = &rad_info->compiler_info;
      aco_opts.record_asm = opts.record_asm;
      aco_opts.record_ir = opts.record_ir;
      /* GFX11/GFX12 NGG disables WGP mode (matching radv_should_use_wgp_mode). */
      aco_opts.wgp_mode = false;
      aco_opts.family = rad_info->family;
      aco_opts.gfx_level = rad_info->gfx_level;

      struct aco_shader_info aco_info = {};
      aco_info.hw_stage = AC_HW_NEXT_GEN_GEOMETRY_SHADER;
      aco_info.wave_size = static_cast<uint8_t>(vs_wave_size);
      aco_info.workgroup_size = ngg_wg_size;
      aco_info.lds_size = vs_nir->info.shared_size;
      aco_info.schedule_ngg_pos_exports = true;

      void *raw_vs = nullptr;
      nir_shader *vs_arr[1] = {vs_nir};
      aco_compile_shader(&aco_opts, &aco_info, 1, vs_arr, &vs_args.ac,
                         &gm_gfx_aco_build_binary_cb, &raw_vs);
      pipe.vs = extract_aco_result(raw_vs, "GFX12 NGG VS");
      if (!pipe.vs.ok) {
         pipe.error = pipe.vs.error;
         return pipe;
      }
      if (use_ngg_culling) {
         /* Culling keeps each vertex in LDS until the surviving primitives are known, so the
          * subgroup is sized by that and no longer by the fixed passthrough limits. */
         ac_ngg_subgroup_info sub = {};
         if (!ac_ngg_compute_subgroup_info(rad_info->gfx_level, MESA_SHADER_VERTEX, false,
                                           MESA_PRIM_TRIANGLES, 0, 1, ngg_wg_size, 256, vs_wave_size,
                                           0, pipe.io_link.ngg_lds_vertex_size,
                                           pipe.io_link.ngg_lds_scratch_size, false, 0, &sub)) {
            pipe.error = "no NGG subgroup layout fits this culling vertex shader";
            return pipe;
         }
         pipe.io_link.ngg_max_esverts = sub.hw_max_esverts;
         pipe.io_link.ngg_max_gsprims = sub.max_gsprims;
         pipe.io_link.ngg_max_out_verts = sub.max_out_verts;
         pipe.vs.config.lds_size =
             std::max<uint32_t>(
             pipe.vs.config.lds_size,
             (pipe.io_link.ngg_lds_scratch_size +
              pipe.io_link.ngg_lds_vertex_size * sub.hw_max_esverts + 1023u) &
                 ~1023u);
      }
      pipe.vs.inline_buffer_mask = vs_args.inline_buffer_mask;
      for (uint8_t i = 0; i < kGmGfx12MaxVsInlineBuffers; ++i)
         pipe.vs.inline_buffer_slots[i] = vs_args.inline_buffer_slots[i];
      pipe.vs.num_inline_buffers = vs_args.num_inline_buffers;
      pipe.vs.num_user_sgprs = vs_args.num_user_sgprs;
      pipe.vs.uses_stage_table = vs_args.uses_stage_table;
      pipe.vs.uses_tier2_heap = vs_args.uses_tier2_heap;
      pipe.vs.rt = std::move(vs_rt);
   }

   /* ============================= FS (GFX12 PS) ============================= */
   if (fs_nir) {
      const unsigned fs_wave_size = (opts.fs_wave32 || opts.fs_requires_simdgroup_32) ? 32u : 64u;

      uint32_t color_mask_32 = 0;
      for (uint32_t i = 0; i < kGmGfx12MaxColorTargets; ++i) {
         color_mask_32 |= (static_cast<uint32_t>(opts.color_write_masks[i] & 0xFu) << (i * 4u));
      }

      insert_raster_order_section(fs_nir, opts.sample_shading);

      ac_nir_lower_ps_early_options early_opts = {};
      early_opts.msaa_disabled = (opts.raster_sample_count <= 1u);
      early_opts.vrs_disabled = true;
      early_opts.custom_sample_locations_disabled = true;
      early_opts.sample_shading = opts.sample_shading;
      early_opts.alpha_to_one = opts.alpha_to_one;
      early_opts.alpha_func = COMPARE_FUNC_ALWAYS;
      early_opts.keep_alpha_for_mrtz = opts.alpha_to_coverage;
      early_opts.color_mask = color_mask_32;
      NIR_PASS(_, fs_nir, ac_nir_lower_ps_early, &early_opts);

      NIR_PASS(_, fs_nir, nir_opt_dce);
      nir_shader_gather_info(fs_nir, nir_shader_get_entrypoint(fs_nir));
      NIR_PASS(_, fs_nir, ac_nir_assign_fs_input_locations);

      bool uses_provoking_vtx = false;
      const uint32_t spi_ps_ena = compute_fs_spi_ps_input_ena(fs_nir, uses_provoking_vtx);
      pipe.io_link.spi_ps_input_ena = spi_ps_ena;
      pipe.io_link.spi_ps_input_addr = spi_ps_ena;
      pipe.io_link.fs_uses_load_provoking_vtx = uses_provoking_vtx;
      pipe.io_link.spi_ps_in_control = S_028640_PS_W32_EN(fs_wave_size == 32u ? 1u : 0u);

      gm_gfx12_fs_args fs_args;
      build_gfx12_fs_args(fs_nir, opts, spi_ps_ena, uses_provoking_vtx, fs_args);

      lower_gfx_stage_table_descriptors(fs_nir, &fs_args.ac, fs_args.stage_table_va,
                                        fs_args.tier2_heap_va, fs_args.inline_buffer_mask,
                                        fs_args.inline_buffer_slots, fs_args.inline_buffer_vas,
                                        fs_args.num_inline_buffers, opts.tier2_desc_heap_count);

      lower_fs_provoking_vtx_arg(fs_nir, fs_args);

      uint8_t color_is_int8 = 0, color_is_int10 = 0;
      const uint32_t spi_col_fmt =
          build_color_format_masks(opts.color_formats, fs_nir->info.outputs_written,
                                   pipe.io_link.fs_dual_src_blend,
                                   pipe.io_link.fs_alpha_to_coverage, color_is_int8, color_is_int10);
      pipe.io_link.spi_shader_col_format = spi_col_fmt;
      pipe.io_link.cb_shader_mask = ac_get_cb_shader_mask(spi_col_fmt);

      ac_nir_lower_ps_late_options late_opts = {};
      late_opts.gfx_level = rad_info->gfx_level;
      late_opts.use_aco = true;
      late_opts.bc_optimize_for_persp =
          (spi_ps_ena & S_02865C_PERSP_CENTER_ENA(1)) && (spi_ps_ena & S_02865C_PERSP_CENTROID_ENA(1));
      late_opts.bc_optimize_for_linear =
          (spi_ps_ena & S_02865C_LINEAR_CENTER_ENA(1)) && (spi_ps_ena & S_02865C_LINEAR_CENTROID_ENA(1));
      late_opts.uses_discard = pipe.io_link.fs_uses_discard;
      late_opts.alpha_to_coverage_via_mrtz =
          pipe.io_link.fs_alpha_to_coverage &&
          (pipe.io_link.fs_writes_depth || pipe.io_link.fs_writes_stencil ||
           pipe.io_link.fs_writes_sample_mask);
      late_opts.dual_src_blend = pipe.io_link.fs_dual_src_blend;
      late_opts.spi_shader_col_format = spi_col_fmt;
      late_opts.color_is_int8 = color_is_int8;
      late_opts.color_is_int10 = color_is_int10;
      late_opts.alpha_to_one = opts.alpha_to_one;
      late_opts.no_color_export = opts.fs_has_epilog;
      late_opts.no_depth_export = opts.fs_has_epilog;

      uint8_t colors_written_mask = 0;
      for (unsigned i = 0; i < kGmGfx12MaxColorTargets; ++i) {
         if ((fs_nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DATA0 + i)) != 0)
            colors_written_mask |= static_cast<uint8_t>(1u << i);
      }
      if ((fs_nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DUAL_SRC_BLEND)) != 0)
         colors_written_mask |= 0x3u;

      NIR_PASS(_, fs_nir, ac_nir_lower_ps_late, &late_opts);
      NIR_PASS(_, fs_nir, ac_nir_lower_fs_input_loads, &fs_args.ac);

      run_gfx12_common_nir_backend_passes(fs_nir, rad_info, &fs_args.ac,
                                          AC_HW_PIXEL_SHADER, fs_wave_size, fs_wave_size);
      nir_validate_shader(fs_nir, "gm_mesa_compile_graphics_gfx12: fs pre-aco");

      struct aco_compiler_options aco_opts = {};
      aco_opts.compiler_info = &rad_info->compiler_info;
      aco_opts.record_asm = opts.record_asm;
      aco_opts.record_ir = opts.record_ir;
      /* GFX11/GFX12 NGG disables WGP mode (matching radv_should_use_wgp_mode). */
      aco_opts.wgp_mode = false;
      aco_opts.family = rad_info->family;
      aco_opts.gfx_level = rad_info->gfx_level;

      struct aco_shader_info aco_info = {};
      aco_info.hw_stage = AC_HW_PIXEL_SHADER;
      aco_info.wave_size = static_cast<uint8_t>(fs_wave_size);
      aco_info.workgroup_size = fs_wave_size;
      aco_info.ps.num_inputs = pipe.io_link.num_ps_inputs;
      aco_info.ps.spi_ps_input_ena = pipe.io_link.spi_ps_input_ena;
      aco_info.ps.spi_ps_input_addr = pipe.io_link.spi_ps_input_addr;
      aco_info.ps.has_epilog = opts.fs_has_epilog;
      if (opts.fs_has_epilog)
         aco_info.epilog_pc = fs_args.epilog_pc;

      void *raw_fs = nullptr;
      nir_shader *fs_arr[1] = {fs_nir};
      aco_compile_shader(&aco_opts, &aco_info, 1, fs_arr, &fs_args.ac,
                         &gm_gfx_aco_build_binary_cb, &raw_fs);
      pipe.fs = extract_aco_result(raw_fs, "GFX12 PS");
      if (!pipe.fs.ok) {
         pipe.error = pipe.fs.error;
         return pipe;
      }
      pipe.fs.inline_buffer_mask = fs_args.inline_buffer_mask;
      for (uint8_t i = 0; i < kGmGfx12MaxFsInlineBuffers; ++i)
         pipe.fs.inline_buffer_slots[i] = fs_args.inline_buffer_slots[i];
      pipe.fs.num_inline_buffers = fs_args.num_inline_buffers;
      pipe.fs.num_user_sgprs = fs_args.num_user_sgprs;
      pipe.fs.uses_stage_table = fs_args.uses_stage_table;
      pipe.fs.uses_tier2_heap = fs_args.uses_tier2_heap;
      pipe.fs.rt = std::move(fs_rt);

      if (opts.fs_has_epilog) {
         GmPsEpilogOptions ep_opts;
         ep_opts.family = rad_info->family;
         ep_opts.color_formats = opts.color_formats;
         ep_opts.colors_written_mask = colors_written_mask;
         ep_opts.dual_src_blend = pipe.io_link.fs_dual_src_blend;
         ep_opts.alpha_to_coverage = pipe.io_link.fs_alpha_to_coverage;
         ep_opts.alpha_to_one = opts.alpha_to_one;
         ep_opts.writes_depth = pipe.io_link.fs_writes_depth;
         ep_opts.writes_stencil = pipe.io_link.fs_writes_stencil;
         ep_opts.writes_sample_mask = pipe.io_link.fs_writes_sample_mask;
         ep_opts.wave_size = fs_wave_size;
         ep_opts.record_asm = opts.record_asm;
         ep_opts.record_ir = opts.record_ir;
         pipe.fs_epilog = gm_mesa_compile_ps_epilog_gfx12(rad_info, ep_opts);
         if (!pipe.fs_epilog.ok) {
            pipe.error = pipe.fs_epilog.error;
            return pipe;
         }
      }
   }

   pipe.ok = true;
   return pipe;
}
