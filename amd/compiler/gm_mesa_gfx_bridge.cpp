// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors

#include "gm_mesa_gfx_bridge.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "amd/common/amdgfxregs.h"
#include "compiler/nir/nir_control_flow.h"

namespace {

struct gm_gfx_aco_cb_result {
   struct ac_shader_config config = {};
   unsigned wave_size = 0;
   uint32_t exec_size = 0;
   std::vector<uint32_t> code;
   std::string disasm;
   std::string ir;
};

void
gm_gfx_aco_build_binary_cb(void **priv_ptr, const aco_callback_params *params)
{
   auto *out = new gm_gfx_aco_cb_result();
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

gm_aco_compiled_shader
extract_aco_result(void *raw_out, const char *stage_tag)
{
   gm_aco_compiled_shader res;
   if (!raw_out) {
      res.error = std::string(stage_tag) + ": ACO did not invoke binary callback";
      return res;
   }
   auto *cb = static_cast<gm_gfx_aco_cb_result *>(raw_out);
   res.config = cb->config;
   res.wave_size = cb->wave_size;
   res.exec_size = cb->exec_size;
   res.code = std::move(cb->code);
   res.disasm = std::move(cb->disasm);
   res.ir = std::move(cb->ir);
   delete cb;
   if (res.code.empty() || res.exec_size == 0) {
      res.error = std::string(stage_tag) + ": ACO produced empty binary";
      return res;
   }
   res.ok = true;
   return res;
}

bool
decode_res_index(nir_def *handle, uint32_t &out_desc_set, nir_def *&out_slot)
{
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
}

void
scan_stage_resource_usage(const nir_shader *nir,
                          uint32_t max_inline_bufs,
                          bool enable_inline_bufs,
                          uint32_t &out_hot_buf_mask,
                          bool &out_uses_stage_table,
                          bool &out_uses_tier2_heap)
{
   out_hot_buf_mask = 0;
   out_uses_stage_table = false;
   out_uses_tier2_heap = false;

   auto record_buf = [&](nir_def *handle) {
      uint32_t ds = 0;
      nir_def *slot = nullptr;
      if (!decode_res_index(handle, ds, slot))
         return;
      if (ds <= 1u && nir_src_is_const(nir_src_for_ssa(slot))) {
         const uint32_t s = nir_src_as_uint(nir_src_for_ssa(slot));
         if (s < max_inline_bufs && enable_inline_bufs) {
            out_hot_buf_mask |= (1u << s);
            return;
         }
      }
      out_uses_stage_table = true;
   };

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               for (unsigned i = 0; i < tex->num_srcs; ++i) {
                  if (tex->src[i].src_type == nir_tex_src_texture_handle ||
                      tex->src[i].src_type == nir_tex_src_sampler_handle) {
                     uint32_t ds = 0;
                     nir_def *slot = nullptr;
                     if (decode_res_index(tex->src[i].src.ssa, ds, slot)) {
                        if (ds >= 2u)
                           out_uses_tier2_heap = true;
                        else
                           out_uses_stage_table = true;
                     }
                  }
               }
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_ssbo:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_ssbo_atomic:
            case nir_intrinsic_ssbo_atomic_swap:
               record_buf(intr->src[0].ssa);
               break;
            case nir_intrinsic_store_ssbo:
               record_buf(intr->src[1].ssa);
               break;
            case nir_intrinsic_get_ssbo_size:
               out_uses_stage_table = true;
               break;
            case nir_intrinsic_bindless_image_load:
            case nir_intrinsic_bindless_image_store:
            case nir_intrinsic_bindless_image_size:
            case nir_intrinsic_bindless_image_samples:
            case nir_intrinsic_bindless_image_atomic:
            case nir_intrinsic_bindless_image_atomic_swap: {
               uint32_t ds = 0;
               nir_def *slot = nullptr;
               if (decode_res_index(intr->src[0].ssa, ds, slot)) {
                  if (ds >= 2u)
                     out_uses_tier2_heap = true;
                  else
                     out_uses_stage_table = true;
               }
               break;
            }
            default:
               break;
            }
         }
      }
   }
}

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

uint32_t
vertex_format_byte_size(GmVertexFormat fmt)
{
   switch (fmt) {
   case GM_VTX_FMT_FLOAT:
   case GM_VTX_FMT_HALF2:
   case GM_VTX_FMT_UCHAR4:
   case GM_VTX_FMT_UCHAR4_NORM:
   case GM_VTX_FMT_CHAR4:
   case GM_VTX_FMT_CHAR4_NORM:
   case GM_VTX_FMT_USHORT2:
   case GM_VTX_FMT_USHORT2_NORM:
   case GM_VTX_FMT_SHORT2:
   case GM_VTX_FMT_SHORT2_NORM:
   case GM_VTX_FMT_UINT:
   case GM_VTX_FMT_INT:
   case GM_VTX_FMT_UINT1010102_NORM:
   case GM_VTX_FMT_INT1010102_NORM:
   case GM_VTX_FMT_BGRA8_NORM:
      return 4u;
   case GM_VTX_FMT_FLOAT2:
   case GM_VTX_FMT_HALF4:
   case GM_VTX_FMT_USHORT4:
   case GM_VTX_FMT_USHORT4_NORM:
   case GM_VTX_FMT_SHORT4:
   case GM_VTX_FMT_SHORT4_NORM:
   case GM_VTX_FMT_UINT2:
   case GM_VTX_FMT_INT2:
      return 8u;
   case GM_VTX_FMT_FLOAT3:
   case GM_VTX_FMT_UINT3:
   case GM_VTX_FMT_INT3:
      return 12u;
   case GM_VTX_FMT_FLOAT4:
   case GM_VTX_FMT_UINT4:
   case GM_VTX_FMT_INT4:
      return 16u;
   default:
      return 0u;
   }
}

bool
vertex_format_is_int(GmVertexFormat fmt)
{
   switch (fmt) {
   case GM_VTX_FMT_UCHAR4:
   case GM_VTX_FMT_CHAR4:
   case GM_VTX_FMT_USHORT2:
   case GM_VTX_FMT_SHORT2:
   case GM_VTX_FMT_USHORT4:
   case GM_VTX_FMT_SHORT4:
   case GM_VTX_FMT_UINT:
   case GM_VTX_FMT_UINT2:
   case GM_VTX_FMT_UINT3:
   case GM_VTX_FMT_UINT4:
   case GM_VTX_FMT_INT:
   case GM_VTX_FMT_INT2:
   case GM_VTX_FMT_INT3:
   case GM_VTX_FMT_INT4:
      return true;
   default:
      return false;
   }
}

nir_def *
emit_vertex_format_load_vec4(nir_builder &b, GmVertexFormat fmt, nir_def *addr)
{
   /* Never mark vertex buffer loads ACCESS_CAN_REORDER/ACCESS_NON_WRITEABLE so
    * GPU-written vertex buffers (e.g. compute skinning) remain coherent via VMEM. */
   const auto vmem_acc = static_cast<enum gl_access_qualifier>(0);
   nir_def *f0 = nir_imm_float(&b, 0.0f);
   nir_def *f1 = nir_imm_float(&b, 1.0f);
   nir_def *i0 = nir_imm_int(&b, 0);
   nir_def *i1 = nir_imm_int(&b, 1);

   switch (fmt) {
   case GM_VTX_FMT_FLOAT: {
      nir_def *x = nir_load_global(&b, 1, 32, addr, .access = vmem_acc, .align_mul = 4);
      return nir_vec4(&b, x, f0, f0, f1);
   }
   case GM_VTX_FMT_FLOAT2: {
      nir_def *v = nir_load_global(&b, 2, 32, addr, .access = vmem_acc, .align_mul = 4);
      return nir_vec4(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1), f0, f1);
   }
   case GM_VTX_FMT_FLOAT3: {
      nir_def *v = nir_load_global(&b, 3, 32, addr, .access = vmem_acc, .align_mul = 4);
      return nir_vec4(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1), nir_channel(&b, v, 2), f1);
   }
   case GM_VTX_FMT_FLOAT4:
      return nir_load_global(&b, 4, 32, addr, .access = vmem_acc, .align_mul = 4);
   case GM_VTX_FMT_HALF2: {
      nir_def *v = nir_load_global(&b, 2, 16, addr, .access = vmem_acc, .align_mul = 2);
      nir_def *f = nir_f2f32(&b, v);
      return nir_vec4(&b, nir_channel(&b, f, 0), nir_channel(&b, f, 1), f0, f1);
   }
   case GM_VTX_FMT_HALF4: {
      nir_def *v = nir_load_global(&b, 4, 16, addr, .access = vmem_acc, .align_mul = 2);
      return nir_f2f32(&b, v);
   }
   case GM_VTX_FMT_UCHAR4: {
      nir_def *v = nir_load_global(&b, 4, 8, addr, .access = vmem_acc, .align_mul = 1);
      return nir_u2u32(&b, v);
   }
   case GM_VTX_FMT_UCHAR4_NORM: {
      nir_def *v = nir_load_global(&b, 4, 8, addr, .access = vmem_acc, .align_mul = 1);
      return nir_fmul_imm(&b, nir_u2f32(&b, v), 1.0f / 255.0f);
   }
   case GM_VTX_FMT_BGRA8_NORM: {
      nir_def *v = nir_load_global(&b, 4, 8, addr, .access = vmem_acc, .align_mul = 1);
      nir_def *f = nir_fmul_imm(&b, nir_u2f32(&b, v), 1.0f / 255.0f);
      return nir_vec4(&b, nir_channel(&b, f, 2), nir_channel(&b, f, 1),
                      nir_channel(&b, f, 0), nir_channel(&b, f, 3));
   }
   case GM_VTX_FMT_CHAR4: {
      nir_def *v = nir_load_global(&b, 4, 8, addr, .access = vmem_acc, .align_mul = 1);
      return nir_i2i32(&b, v);
   }
   case GM_VTX_FMT_CHAR4_NORM: {
      nir_def *v = nir_load_global(&b, 4, 8, addr, .access = vmem_acc, .align_mul = 1);
      nir_def *f = nir_fmul_imm(&b, nir_i2f32(&b, v), 1.0f / 127.0f);
      return nir_fmax(&b, f, nir_imm_float(&b, -1.0f));
   }
   case GM_VTX_FMT_USHORT2: {
      nir_def *v = nir_u2u32(&b, nir_load_global(&b, 2, 16, addr, .access = vmem_acc, .align_mul = 2));
      return nir_vec4(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1), i0, i1);
   }
   case GM_VTX_FMT_USHORT2_NORM: {
      nir_def *v = nir_load_global(&b, 2, 16, addr, .access = vmem_acc, .align_mul = 2);
      nir_def *f = nir_fmul_imm(&b, nir_u2f32(&b, v), 1.0f / 65535.0f);
      return nir_vec4(&b, nir_channel(&b, f, 0), nir_channel(&b, f, 1), f0, f1);
   }
   case GM_VTX_FMT_USHORT4:
      return nir_u2u32(&b, nir_load_global(&b, 4, 16, addr, .access = vmem_acc, .align_mul = 2));
   case GM_VTX_FMT_USHORT4_NORM: {
      nir_def *v = nir_load_global(&b, 4, 16, addr, .access = vmem_acc, .align_mul = 2);
      return nir_fmul_imm(&b, nir_u2f32(&b, v), 1.0f / 65535.0f);
   }
   case GM_VTX_FMT_SHORT2: {
      nir_def *v = nir_i2i32(&b, nir_load_global(&b, 2, 16, addr, .access = vmem_acc, .align_mul = 2));
      return nir_vec4(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1), i0, i1);
   }
   case GM_VTX_FMT_SHORT2_NORM: {
      nir_def *v = nir_load_global(&b, 2, 16, addr, .access = vmem_acc, .align_mul = 2);
      nir_def *f = nir_fmax(&b, nir_fmul_imm(&b, nir_i2f32(&b, v), 1.0f / 32767.0f),
                            nir_imm_float(&b, -1.0f));
      return nir_vec4(&b, nir_channel(&b, f, 0), nir_channel(&b, f, 1), f0, f1);
   }
   case GM_VTX_FMT_SHORT4:
      return nir_i2i32(&b, nir_load_global(&b, 4, 16, addr, .access = vmem_acc, .align_mul = 2));
   case GM_VTX_FMT_SHORT4_NORM: {
      nir_def *v = nir_load_global(&b, 4, 16, addr, .access = vmem_acc, .align_mul = 2);
      return nir_fmax(&b, nir_fmul_imm(&b, nir_i2f32(&b, v), 1.0f / 32767.0f),
                      nir_imm_float(&b, -1.0f));
   }
   case GM_VTX_FMT_UINT:
   case GM_VTX_FMT_INT: {
      nir_def *x = nir_load_global(&b, 1, 32, addr, .access = vmem_acc, .align_mul = 4);
      return nir_vec4(&b, x, i0, i0, i1);
   }
   case GM_VTX_FMT_UINT2:
   case GM_VTX_FMT_INT2: {
      nir_def *v = nir_load_global(&b, 2, 32, addr, .access = vmem_acc, .align_mul = 4);
      return nir_vec4(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1), i0, i1);
   }
   case GM_VTX_FMT_UINT3:
   case GM_VTX_FMT_INT3: {
      nir_def *v = nir_load_global(&b, 3, 32, addr, .access = vmem_acc, .align_mul = 4);
      return nir_vec4(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1), nir_channel(&b, v, 2), i1);
   }
   case GM_VTX_FMT_UINT4:
   case GM_VTX_FMT_INT4:
      return nir_load_global(&b, 4, 32, addr, .access = vmem_acc, .align_mul = 4);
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
      return nir_vec4(&b, f0, f0, f0, f1);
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
      const uint32_t elem_bytes = vertex_format_byte_size(attr->format);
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
      nir_def *end_off64 = nir_iadd_imm(&b, byte_off64, elem_bytes);
      nir_def *in_bounds = nir_uge(&b, nir_u2u64(&b, buf_len), end_off64);

      nir_if *bounds_if = nir_push_if(&b, in_bounds);
      nir_def *loaded_v4 = emit_vertex_format_load_vec4(b, attr->format, nir_iadd(&b, buf_va, byte_off64));
      nir_push_else(&b, bounds_if);
      nir_def *fallback_v4 = vertex_format_is_int(attr->format)
                                 ? nir_imm_ivec4(&b, 0, 0, 0, 1)
                                 : nir_vec4(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f),
                                            nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
      nir_pop_if(&b, bounds_if);
      nir_def *val = nir_if_phi(&b, loaded_v4, fallback_v4);

      const unsigned comp_off = nir_intrinsic_component(intr);
      const unsigned nc = intr->def.num_components;
      unsigned mask = ((1u << nc) - 1u) << comp_off;
      mask &= 0xFu;
      nir_def *sliced = (mask == 0xFu && nc == 4u) ? val : nir_channels(&b, val, mask);
      if (intr->def.bit_size == 16) {
         if (vertex_format_is_int(attr->format))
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

void
resolve_amd_tex_descriptor_ops(nir_shader *nir)
{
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
   NIR_PASS(_, nir, ac_nir_lower_tex_coords, &tex_coord_opts);

   ac_nir_lower_image_tex_options img_tex_opts = {};
   img_tex_opts.gfx_level = rad_info->gfx_level;
   NIR_PASS(_, nir, ac_nir_lower_image_tex, &img_tex_opts);
   NIR_PASS(_, nir, ac_nir_lower_resinfo, rad_info->gfx_level);
   resolve_amd_tex_descriptor_ops(nir);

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

void
build_gfx12_vs_args(const nir_shader *vs_nir,
                    const GmGfxCompileOptions &opts,
                    gm_gfx12_vs_args &out)
{
   out = gm_gfx12_vs_args{};

   uint32_t hot_buf_mask = 0;
   scan_stage_resource_usage(vs_nir, kGmGfx12MaxVsInlineBuffers, opts.enable_inline_buffer_sgprs,
                             hot_buf_mask, out.uses_stage_table, out.uses_tier2_heap);

   /* Merged GFX12 NGG system SGPRs s[0..7] */
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.ac.ring_offsets);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.gs_tg_info);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.merged_wave_info);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.tess_offchip_offset);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.gs_attr_offset);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);

   /* User-Data SGPRs starting at SPI_SHADER_USER_DATA_GS_0 (s[8..23], max 16) */
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.stage_table_va);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.tier2_heap_va);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.base_vertex);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.start_instance);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.draw_id);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ngg_state);

   uint8_t n_inline = 0;
   for (uint32_t s = 0; s < kGmGfx12MaxVsInlineBuffers; ++s) {
      if ((hot_buf_mask & (1u << s)) != 0u) {
         ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.inline_buffer_vas[n_inline]);
         out.inline_buffer_slots[n_inline] = static_cast<uint8_t>(s);
         out.inline_buffer_mask |= (1u << s);
         ++n_inline;
      }
   }
   out.num_inline_buffers = n_inline;
   out.num_user_sgprs = static_cast<uint8_t>(8u + 2u * n_inline);

   /* Hardware GFX12 NGG VGPRs: gs_vtx_offset[0], gs_prim_id, gs_vtx_offset[1], vertex_id, instance_id */
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.gs_vtx_offset[0]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.gs_prim_id);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.gs_vtx_offset[1]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.vertex_id);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.instance_id);
}

uint32_t
compute_fs_spi_ps_input_ena(const nir_shader *fs_nir, bool &out_uses_provoking_vtx)
{
   uint32_t ena = 0;
   out_uses_provoking_vtx = false;

   nir_foreach_function_impl (impl, fs_nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_barycentric_pixel:
               if (nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE)
                  ena |= S_02865C_LINEAR_CENTER_ENA(1);
               else
                  ena |= S_02865C_PERSP_CENTER_ENA(1);
               break;
            case nir_intrinsic_load_barycentric_centroid:
               if (nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE)
                  ena |= S_02865C_LINEAR_CENTROID_ENA(1);
               else
                  ena |= S_02865C_PERSP_CENTROID_ENA(1);
               break;
            case nir_intrinsic_load_barycentric_sample:
               if (nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE)
                  ena |= S_02865C_LINEAR_SAMPLE_ENA(1);
               else
                  ena |= S_02865C_PERSP_SAMPLE_ENA(1);
               break;
            case nir_intrinsic_load_barycentric_model:
               ena |= S_02865C_PERSP_PULL_MODEL_ENA(1);
               break;
            case nir_intrinsic_load_frag_coord_xy:
               ena |= S_02865C_POS_X_FLOAT_ENA(1) | S_02865C_POS_Y_FLOAT_ENA(1);
               break;
            case nir_intrinsic_load_frag_coord_z:
               ena |= S_02865C_POS_Z_FLOAT_ENA(1);
               break;
            case nir_intrinsic_load_frag_coord_w_rcp:
               ena |= S_02865C_POS_W_FLOAT_ENA(1);
               break;
            case nir_intrinsic_load_frag_coord:
               ena |= S_02865C_POS_X_FLOAT_ENA(1) | S_02865C_POS_Y_FLOAT_ENA(1) |
                      S_02865C_POS_Z_FLOAT_ENA(1) | S_02865C_POS_W_FLOAT_ENA(1);
               break;
            case nir_intrinsic_load_pixel_coord:
               ena |= S_02865C_POS_FIXED_PT_ENA(1);
               break;
            case nir_intrinsic_load_front_face:
            case nir_intrinsic_load_front_face_fsign:
               ena |= S_02865C_FRONT_FACE_ENA(1);
               break;
            case nir_intrinsic_load_sample_id:
            case nir_intrinsic_load_layer_id:
            case nir_intrinsic_load_frag_shading_rate:
               ena |= S_02865C_ANCILLARY_ENA(1);
               break;
            case nir_intrinsic_load_sample_mask_in:
               ena |= S_02865C_SAMPLE_COVERAGE_ENA(1);
               break;
            case nir_intrinsic_load_provoking_vtx_amd:
               out_uses_provoking_vtx = true;
               break;
            default:
               break;
            }
         }
      }
   }

   /* GFX12 hardware requires at least one PS input VGPR enabled in SPI_PS_INPUT_ENA. */
   if (ena == 0u)
      ena = S_02865C_PERSP_CENTER_ENA(1);
   return ena;
}

void
build_gfx12_fs_args(const nir_shader *fs_nir,
                    const GmGfxCompileOptions &opts,
                    uint32_t spi_ps_input_ena,
                    bool uses_load_provoking_vtx,
                    gm_gfx12_fs_args &out)
{
   out = gm_gfx12_fs_args{};
   out.uses_load_provoking_vtx = uses_load_provoking_vtx;

   uint32_t hot_buf_mask = 0;
   scan_stage_resource_usage(fs_nir, kGmGfx12MaxFsInlineBuffers, opts.enable_inline_buffer_sgprs,
                             hot_buf_mask, out.uses_stage_table, out.uses_tier2_heap);

   /* User-Data SGPRs starting at SPI_SHADER_USER_DATA_PS_0 (s[0..15]) */
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.stage_table_va);
   ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.tier2_heap_va);

   uint8_t n_inline = 0;
   for (uint32_t s = 0; s < kGmGfx12MaxFsInlineBuffers; ++s) {
      if ((hot_buf_mask & (1u << s)) != 0u) {
         ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.inline_buffer_vas[n_inline]);
         out.inline_buffer_slots[n_inline] = static_cast<uint8_t>(s);
         out.inline_buffer_mask |= (1u << s);
         ++n_inline;
      }
   }
   out.num_inline_buffers = n_inline;
   uint8_t user_sgprs = static_cast<uint8_t>(4u + 2u * n_inline);

   if (opts.fs_has_epilog) {
      ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.epilog_pc);
      ++user_sgprs;
   }
   out.num_user_sgprs = user_sgprs;

   /* Hardware PS system SGPRs */
   ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.prim_mask);
   if (uses_load_provoking_vtx) {
      ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.load_provoking_vtx);
   }

   /* Hardware PS VGPRs in exact silicon bit order, then compacted via SPI_PS_INPUT_ENA */
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.persp_sample);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.persp_center);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.persp_centroid);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 3, AC_ARG_VALUE, &out.ac.pull_model);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.linear_sample);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.linear_center);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &out.ac.linear_centroid);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.line_stipple_tex_ena);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.frag_pos[0]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.frag_pos[1]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.frag_pos[2]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.frag_pos[3]);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.front_face);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.ancillary);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.sample_coverage);
   ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.pos_fixed_pt);

   ac_compact_ps_vgpr_args(&out.ac, spi_ps_input_ena);
}

uint32_t
build_color_format_masks(const std::array<GmColorAttachmentFormat, kGmGfx12MaxColorTargets> &fmts,
                         bool dual_src_blend,
                         bool alpha_to_coverage,
                         uint8_t &out_is_int8,
                         uint8_t &out_is_int10)
{
   uint32_t spi_col = 0;
   out_is_int8 = 0;
   out_is_int10 = 0;
   for (uint32_t i = 0; i < kGmGfx12MaxColorTargets; ++i) {
      const uint32_t nib = gm_gfx12_spi_col_format_for(fmts[i], alpha_to_coverage && i == 0u);
      spi_col |= (nib << (i * 4u));
      if (fmts[i] == GM_COLOR_FMT_RGBA8_UINT || fmts[i] == GM_COLOR_FMT_RGBA8_SINT)
         out_is_int8 |= static_cast<uint8_t>(1u << i);
   }
   if (dual_src_blend) {
      uint32_t c0 = spi_col & 0xFu;
      if (c0 == V_028654_SPI_SHADER_ZERO)
         c0 = V_028654_SPI_SHADER_FP16_ABGR;
      spi_col = (spi_col & ~0xFFu) | c0 | (c0 << 4u);
   }
   return spi_col;
}

} // namespace

uint32_t
gm_gfx12_spi_col_format_for(GmColorAttachmentFormat fmt, bool alpha_to_coverage_rt0)
{
   switch (fmt) {
   case GM_COLOR_FMT_NONE:
      return alpha_to_coverage_rt0 ? V_028654_SPI_SHADER_32_AR : V_028654_SPI_SHADER_ZERO;
   case GM_COLOR_FMT_BGRA8_UNORM:
   case GM_COLOR_FMT_RGBA8_UNORM:
   case GM_COLOR_FMT_RGBA16_FLOAT:
      return V_028654_SPI_SHADER_FP16_ABGR;
   case GM_COLOR_FMT_RGB10A2_UNORM:
   case GM_COLOR_FMT_RGBA32_FLOAT:
   case GM_COLOR_FMT_RGBA32_UINT:
   case GM_COLOR_FMT_RGBA32_SINT:
      return V_028654_SPI_SHADER_32_ABGR;
   case GM_COLOR_FMT_R32_FLOAT:
      return alpha_to_coverage_rt0 ? V_028654_SPI_SHADER_32_AR : V_028654_SPI_SHADER_32_R;
   case GM_COLOR_FMT_RG32_FLOAT:
      return alpha_to_coverage_rt0 ? V_028654_SPI_SHADER_32_ABGR : V_028654_SPI_SHADER_32_GR;
   case GM_COLOR_FMT_RGBA8_UINT:
   case GM_COLOR_FMT_RGBA16_UINT:
      return V_028654_SPI_SHADER_UINT16_ABGR;
   case GM_COLOR_FMT_RGBA8_SINT:
   case GM_COLOR_FMT_RGBA16_SINT:
      return V_028654_SPI_SHADER_SINT16_ABGR;
   default:
      return V_028654_SPI_SHADER_ZERO;
   }
}

bool
gm_mesa_link_graphics_io_gfx12(nir_shader *vs_nir,
                               nir_shader *fs_nir,
                               const GmGfxCompileOptions &opts,
                               GmGfxIoLinkInfo *out_link,
                               std::string *out_err)
{
   if (!vs_nir || !out_link) {
      if (out_err)
         *out_err = "null vs_nir or out_link";
      return false;
   }
   if (vs_nir->info.stage != MESA_SHADER_VERTEX) {
      if (out_err)
         *out_err = "vs_nir must have MESA_SHADER_VERTEX stage";
      return false;
   }
   if (fs_nir && fs_nir->info.stage != MESA_SHADER_FRAGMENT) {
      if (out_err)
         *out_err = "fs_nir must have MESA_SHADER_FRAGMENT stage";
      return false;
   }

   *out_link = GmGfxIoLinkInfo{};
   std::memset(out_link->vs_output_param_offset, AC_EXP_PARAM_UNDEFINED,
               sizeof(out_link->vs_output_param_offset));

   nir_shader_gather_info(vs_nir, nir_shader_get_entrypoint(vs_nir));
   if (fs_nir)
      nir_shader_gather_info(fs_nir, nir_shader_get_entrypoint(fs_nir));

   const uint64_t vs_written = vs_nir->info.outputs_written;

   /* Position & clip/cull/misc exports (PA_CL_VS_OUT_CNTL + SPI_SHADER_POS_FORMAT) */
   uint8_t clip_mask = 0;
   if (vs_nir->info.clip_distance_array_size > 0) {
      const unsigned n = std::min<unsigned>(vs_nir->info.clip_distance_array_size, 8u);
      clip_mask = static_cast<uint8_t>((1u << n) - 1u);
   } else {
      if (vs_written & VARYING_BIT_CLIP_DIST0)
         clip_mask |= 0x0Fu;
      if (vs_written & VARYING_BIT_CLIP_DIST1)
         clip_mask |= 0xF0u;
   }
   out_link->clip_dist_mask = clip_mask;
   out_link->vs_writes_point_size = (vs_written & VARYING_BIT_PSIZ) != 0;
   out_link->vs_writes_layer = (vs_written & VARYING_BIT_LAYER) != 0;
   out_link->vs_writes_viewport = (vs_written & VARYING_BIT_VIEWPORT) != 0;
   out_link->metal_dx_clip_space_z = true;
   out_link->metal_y_flip_viewport = !opts.flip_y_in_vs;

   const bool has_misc_vec =
       out_link->vs_writes_point_size || out_link->vs_writes_layer || out_link->vs_writes_viewport;
   const bool has_ccdist0 = (clip_mask & 0x0Fu) != 0;
   const bool has_ccdist1 = (clip_mask & 0xF0u) != 0;

   uint32_t pa_cl_vs_out_cntl = 0;
   pa_cl_vs_out_cntl |= (clip_mask & 0xFFu); /* CLIP_DIST_ENA_0..7 at bits [0..7] */
   pa_cl_vs_out_cntl |= S_028818_USE_VTX_POINT_SIZE(out_link->vs_writes_point_size ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_USE_VTX_RENDER_TARGET_INDX(out_link->vs_writes_layer ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_USE_VTX_VIEWPORT_INDX(out_link->vs_writes_viewport ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_VS_OUT_MISC_VEC_ENA(has_misc_vec ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_VS_OUT_MISC_SIDE_BUS_ENA(has_misc_vec ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_VS_OUT_CCDIST0_VEC_ENA(has_ccdist0 ? 1u : 0u);
   pa_cl_vs_out_cntl |= S_028818_VS_OUT_CCDIST1_VEC_ENA(has_ccdist1 ? 1u : 0u);
   out_link->pa_cl_vs_out_cntl = pa_cl_vs_out_cntl;

   unsigned pos_exports = 1u; /* POS0 always exported */
   if (has_misc_vec)
      ++pos_exports;
   if (has_ccdist0)
      ++pos_exports;
   if (has_ccdist1)
      ++pos_exports;
   uint32_t pos_fmt = S_02864C_POS0_EXPORT_FORMAT(V_02864C_SPI_SHADER_4COMP);
   if (pos_exports >= 2u)
      pos_fmt |= S_02864C_POS1_EXPORT_FORMAT(V_02864C_SPI_SHADER_4COMP);
   if (pos_exports >= 3u)
      pos_fmt |= S_02864C_POS2_EXPORT_FORMAT(V_02864C_SPI_SHADER_4COMP);
   if (pos_exports >= 4u)
      pos_fmt |= S_02864C_POS3_EXPORT_FORMAT(V_02864C_SPI_SHADER_4COMP);
   out_link->spi_shader_pos_format = pos_fmt;

   /* Deterministic VS output parameter slot assignment (VARYING_SLOT_VAR0..VAR31, etc.) */
   uint32_t param_count = 0;
   uint64_t param_mask = vs_written & ~(VARYING_BIT_POS | VARYING_BIT_PSIZ | VARYING_BIT_LAYER |
                                        VARYING_BIT_VIEWPORT | VARYING_BIT_CLIP_DIST0 |
                                        VARYING_BIT_CLIP_DIST1 | VARYING_BIT_CULL_DIST0 |
                                        VARYING_BIT_CULL_DIST1);

   if (fs_nir) {
      const uint64_t fs_reads = fs_nir->info.inputs_read;
      if ((fs_reads & VARYING_BIT_PRIMITIVE_ID) != 0)
         out_link->vs_exports_prim_id = true;
      /* Export only varyings consumed by FS (keeping deterministic slot order). */
      param_mask &= fs_reads;
   }

   for (unsigned slot = 0; slot < 64u; ++slot) {
      if ((param_mask & (UINT64_C(1) << slot)) == 0)
         continue;
      if (param_count >= kGmGfx12MaxPsInputs) {
         if (out_err)
            *out_err = "VS parameter export count exceeds 32 GFX12 attribute slots";
         return false;
      }
      out_link->vs_output_param_offset[slot] = static_cast<uint8_t>(param_count++);
   }
   if (out_link->vs_exports_prim_id) {
      if (param_count >= kGmGfx12MaxPsInputs) {
         if (out_err)
            *out_err = "VS parameter export count exceeds 32 slots with primitive_id";
         return false;
      }
      out_link->vs_output_param_offset[VARYING_SLOT_PRIMITIVE_ID] = static_cast<uint8_t>(param_count++);
   }

   out_link->vs_out_count = param_count;
   out_link->vs_attr_ring_stride_bytes = 16u * std::max<uint32_t>(1u, param_count);

   /* Build FS input mapping (SPI_PS_INPUT_CNTL_0..N-1) matching ac_nir_get_io_driver_location */
   uint32_t num_ps_inputs = 0;
   if (fs_nir) {
      /* Track flat-shaded inputs (load_input vs load_interpolated_input). */
      uint64_t flat_inputs_mask = 0;
      nir_foreach_function_impl (impl, fs_nir) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_input) {
                  unsigned loc = nir_intrinsic_io_semantics(intr).location;
                  if (loc < 64u)
                     flat_inputs_mask |= (UINT64_C(1) << loc);
               }
            }
         }
      }

      const uint64_t fs_reads = fs_nir->info.inputs_read;
      out_link->fs_uses_point_coord = (fs_reads & VARYING_BIT_PNTC) != 0;
      out_link->fs_uses_front_face = BITSET_TEST(fs_nir->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      out_link->fs_uses_sample_id = BITSET_TEST(fs_nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID);
      out_link->fs_uses_sample_mask_in =
          BITSET_TEST(fs_nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);
      out_link->fs_uses_discard = fs_nir->info.fs.uses_discard;
      out_link->fs_writes_depth = (fs_nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)) != 0;
      out_link->fs_writes_stencil = (fs_nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_STENCIL)) != 0;
      out_link->fs_writes_sample_mask =
          (fs_nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)) != 0;
      out_link->fs_early_z = fs_nir->info.fs.early_fragment_tests;
      out_link->fs_dual_src_blend =
          opts.dual_src_blend ||
          ((fs_nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DUAL_SRC_BLEND)) != 0);
      out_link->fs_alpha_to_coverage = opts.alpha_to_coverage;

      for (unsigned slot = 0; slot < 64u; ++slot) {
         if ((fs_reads & (UINT64_C(1) << slot)) == 0)
            continue;
         if (slot == VARYING_SLOT_LAYER)
            continue;
         const unsigned ps_idx = ac_nir_get_io_driver_location(fs_nir, slot, true);
         if (ps_idx >= kGmGfx12MaxPsInputs) {
            if (out_err)
               *out_err = "FS input driver location exceeds 32 slots";
            return false;
         }
         num_ps_inputs = std::max<uint32_t>(num_ps_inputs, ps_idx + 1u);

         uint32_t cntl = 0;
         if (slot == VARYING_SLOT_PNTC) {
            cntl = S_028664_OFFSET(AC_EXP_PARAM_DEFAULT_VAL_0000 & 0x3Fu) |
                   S_028664_PT_SPRITE_TEX(1u) |
                   S_028664_DEFAULT_VAL(0u);
         } else if (out_link->vs_output_param_offset[slot] != AC_EXP_PARAM_UNDEFINED) {
            const uint32_t vs_off = out_link->vs_output_param_offset[slot];
            const bool is_flat = ((flat_inputs_mask & (UINT64_C(1) << slot)) != 0) ||
                                 slot == VARYING_SLOT_PRIMITIVE_ID ||
                                 slot == VARYING_SLOT_VIEWPORT;
            cntl = S_028664_OFFSET(vs_off) | S_028664_FLAT_SHADE(is_flat ? 1u : 0u);
         } else {
            /* Unwritten varying defaults to (0, 0, 0, 1). */
            cntl = S_028664_OFFSET(32u) | S_028664_DEFAULT_VAL(1u);
         }
         out_link->ps_input_map[ps_idx] = cntl;
      }

      if (out_link->fs_uses_point_coord) {
         out_link->spi_interp_control_0 = S_028644_PNT_SPRITE_ENA(1u) |
                                          S_028644_PNT_SPRITE_OVRD_X(V_028644_SPI_PNT_SPRITE_SEL_S) |
                                          S_028644_PNT_SPRITE_OVRD_Y(V_028644_SPI_PNT_SPRITE_SEL_T) |
                                          S_028644_PNT_SPRITE_OVRD_Z(V_028644_SPI_PNT_SPRITE_SEL_0) |
                                          S_028644_PNT_SPRITE_OVRD_W(V_028644_SPI_PNT_SPRITE_SEL_1) |
                                          S_028644_PNT_SPRITE_TOP_1(0u);
      }

      uint8_t int8_mask = 0, int10_mask = 0;
      out_link->spi_shader_col_format =
          build_color_format_masks(opts.color_formats, out_link->fs_dual_src_blend,
                                   out_link->fs_alpha_to_coverage, int8_mask, int10_mask);
      out_link->cb_shader_mask = ac_get_cb_shader_mask(out_link->spi_shader_col_format);

      const bool mrtz_alpha =
          out_link->fs_alpha_to_coverage &&
          (out_link->fs_writes_depth || out_link->fs_writes_stencil || out_link->fs_writes_sample_mask);
      out_link->spi_shader_z_format = ac_get_spi_shader_z_format(
          out_link->fs_writes_depth, out_link->fs_writes_stencil, out_link->fs_writes_sample_mask,
          mrtz_alpha);

      /* GFX12 DB_SHADER_CONTROL (R_02806C_DB_SHADER_CONTROL) */
      uint32_t z_order = V_02806C_EARLY_Z_THEN_LATE_Z;
      uint32_t cons_z = V_02806C_EXPORT_ANY_Z;
      if (out_link->fs_writes_depth) {
         if (fs_nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_GREATER) {
            cons_z = V_02806C_EXPORT_GREATER_THAN_Z;
            z_order = V_02806C_EARLY_Z_THEN_RE_Z;
         } else if (fs_nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_LESS) {
            cons_z = V_02806C_EXPORT_LESS_THAN_Z;
            z_order = V_02806C_EARLY_Z_THEN_RE_Z;
         } else {
            cons_z = V_02806C_EXPORT_ANY_Z;
            z_order = V_02806C_LATE_Z;
         }
      }
      if (out_link->fs_early_z) {
         z_order = V_02806C_EARLY_Z_THEN_LATE_Z;
      }

      uint32_t db_ctrl = 0;
      db_ctrl |= S_02806C_Z_EXPORT_ENABLE(out_link->fs_writes_depth ? 1u : 0u);
      db_ctrl |= S_02806C_STENCIL_TEST_VAL_EXPORT_ENABLE(out_link->fs_writes_stencil ? 1u : 0u);
      db_ctrl |= S_02806C_MASK_EXPORT_ENABLE(out_link->fs_writes_sample_mask ? 1u : 0u);
      db_ctrl |= S_02806C_KILL_ENABLE(out_link->fs_uses_discard ? 1u : 0u);
      db_ctrl |= S_02806C_Z_ORDER(z_order);
      db_ctrl |= S_02806C_DEPTH_BEFORE_SHADER(out_link->fs_early_z ? 1u : 0u);
      db_ctrl |= S_02806C_CONSERVATIVE_Z_EXPORT(cons_z);
      db_ctrl |= S_02806C_ALPHA_TO_MASK_DISABLE(out_link->fs_alpha_to_coverage ? 0u : 1u);
      out_link->db_shader_control = db_ctrl;
   }

   out_link->num_ps_inputs = num_ps_inputs;

   /* GFX12 SPI_SHADER_GS_OUT_CONFIG_PS / _PS_GS (R_00B0C4 / R_00B2C4) */
   const uint32_t vs_exp_cnt = (param_count > 0) ? (param_count - 1u) : 0u;
   out_link->spi_vs_out_config = S_00B0C4_VS_EXPORT_COUNT(vs_exp_cnt) |
                                 S_00B0C4_PRIM_EXPORT_COUNT(0u) |
                                 S_00B0C4_NO_PC_EXPORT(param_count == 0 ? 1u : 0u) |
                                 S_00B0C4_NUM_INTERP(num_ps_inputs) |
                                 S_00B0C4_NUM_PRIM_INTERP(0u);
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

   bool fs_uses_barycentric = false;
   if (fs_nir) {
      gm_mesa_cleanup_air_nir(fs_nir);
      nir_validate_shader(fs_nir, "gm_mesa_compile_graphics_gfx12: fs entry");
      lower_fs_metal_pre_link_intrinsics(fs_nir, fs_uses_barycentric);
      NIR_PASS(_, fs_nir, nir_lower_io_to_scalar,
               static_cast<nir_variable_mode>(nir_var_shader_in | nir_var_shader_out),
               nullptr, nullptr);
      NIR_PASS(_, fs_nir, nir_opt_dce);
   }

   /* 2. Deterministic VS -> FS I/O linking & GFX12 SPI/PA/DB register synthesis. */
   if (!gm_mesa_link_graphics_io_gfx12(vs_nir, fs_nir, opts, &pipe.io_link, &pipe.error))
      return pipe;
   pipe.io_link.fs_uses_barycentric_coord = fs_uses_barycentric;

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

      ac_nir_lower_ngg_options ngg_opts = {};
      ngg_opts.compiler_info = &rad_info->compiler_info;
      ngg_opts.max_workgroup_size = ngg_wg_size;
      ngg_opts.wave_size = vs_wave_size;
      ngg_opts.export_clipdist_mask = pipe.io_link.clip_dist_mask;
      ngg_opts.vs_output_param_offset = pipe.io_link.vs_output_param_offset;
      ngg_opts.has_param_exports = (pipe.io_link.vs_out_count > 0);
      ngg_opts.disable_streamout = true;
      ngg_opts.num_vertices_per_primitive = opts.num_vertices_per_primitive;
      ngg_opts.early_prim_export = true;
      ngg_opts.passthrough = true;
      ngg_opts.export_primitive_id = pipe.io_link.vs_exports_prim_id;

      NIR_PASS(_, vs_nir, ac_nir_lower_ngg_nogs, &ngg_opts,
               &pipe.io_link.ngg_lds_vertex_size, &pipe.io_link.ngg_lds_scratch_size);

      lower_vs_ngg_abi_intrinsics(vs_nir, vs_args, pipe.io_link.vs_out_count,
                                  opts.num_vertices_per_primitive);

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
      pipe.vs.inline_buffer_mask = vs_args.inline_buffer_mask;
      for (uint8_t i = 0; i < kGmGfx12MaxVsInlineBuffers; ++i)
         pipe.vs.inline_buffer_slots[i] = vs_args.inline_buffer_slots[i];
      pipe.vs.num_inline_buffers = vs_args.num_inline_buffers;
      pipe.vs.num_user_sgprs = vs_args.num_user_sgprs;
      pipe.vs.uses_stage_table = vs_args.uses_stage_table;
      pipe.vs.uses_tier2_heap = vs_args.uses_tier2_heap;
   }

   /* ============================= FS (GFX12 PS) ============================= */
   if (fs_nir) {
      const unsigned fs_wave_size = (opts.fs_wave32 || opts.fs_requires_simdgroup_32) ? 32u : 64u;

      uint32_t color_mask_32 = 0;
      for (uint32_t i = 0; i < kGmGfx12MaxColorTargets; ++i) {
         color_mask_32 |= (static_cast<uint32_t>(opts.color_write_masks[i] & 0xFu) << (i * 4u));
      }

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
          build_color_format_masks(opts.color_formats, pipe.io_link.fs_dual_src_blend,
                                   pipe.io_link.fs_alpha_to_coverage, color_is_int8, color_is_int10);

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

      if (opts.fs_has_epilog) {
         GmPsEpilogOptions ep_opts;
         ep_opts.family = rad_info->family;
         ep_opts.color_formats = opts.color_formats;
         ep_opts.colors_written_mask = colors_written_mask ? colors_written_mask : 0x1u;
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

gm_aco_compiled_shader
gm_mesa_compile_vs_prolog_gfx12(const struct radeon_info *rad_info,
                                const GmVsPrologOptions &opts)
{
   gm_aco_compiled_shader err;
   if (!rad_info || (rad_info->family != CHIP_GFX1200 && rad_info->family != CHIP_GFX1201)) {
      err.error = "gm_mesa_compile_vs_prolog_gfx12: unsupported GFX12 family";
      return err;
   }
   if (opts.vertex_descriptor.attributes.empty()) {
      err.error = "gm_mesa_compile_vs_prolog_gfx12: requires at least one vertex attribute";
      return err;
   }

   struct ac_shader_args ac = {};
   struct ac_arg prolog_inputs = {};
   /* Merged GFX12 NGG system SGPRs s[0..7] */
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &ac.ring_offsets);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.gs_tg_info);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.merged_wave_info);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.tess_offchip_offset);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.gs_attr_offset);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, nullptr);
   /* VS prolog User-Data SGPRs */
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_VALUE, &prolog_inputs);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_CONST_ADDR, &ac.vertex_buffers);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.base_vertex);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.start_instance);
   /* GFX12 NGG VGPRs */
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.gs_vtx_offset[0]);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.gs_prim_id);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.gs_vtx_offset[1]);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.vertex_id);
   ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.instance_id);

   struct aco_vs_prolog_info pinfo = {};
   pinfo.inputs = prolog_inputs;
   pinfo.is_ngg = true;
   pinfo.next_stage = MESA_SHADER_FRAGMENT;

   unsigned max_attr = 0;
   for (const auto &attr : opts.vertex_descriptor.attributes) {
      if (attr.attribute_index >= ACO_MAX_VERTEX_ATTRIBS ||
          attr.buffer_index >= kGmGfx12MaxVertexBuffers)
         continue;
      max_attr = std::max<unsigned>(max_attr, attr.attribute_index + 1u);
      const GmVertexBufferLayout &layout = opts.vertex_descriptor.layouts[attr.buffer_index];
      if (layout.step_function == GM_VERTEX_STEP_PER_INSTANCE) {
         pinfo.instance_rate_inputs |= (1u << attr.attribute_index);
         if (layout.step_rate == 0u)
            pinfo.zero_divisors |= (1u << attr.attribute_index);
         else if (layout.step_rate > 1u)
            pinfo.nontrivial_divisors |= (1u << attr.attribute_index);
      } else if (layout.step_function == GM_VERTEX_STEP_CONSTANT) {
         pinfo.instance_rate_inputs |= (1u << attr.attribute_index);
         pinfo.zero_divisors |= (1u << attr.attribute_index);
      }
      if (attr.format == GM_VTX_FMT_BGRA8_NORM)
         pinfo.post_shuffle |= (1u << attr.attribute_index);
   }
   pinfo.num_attributes = max_attr ? max_attr : 1u;

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = true;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_NEXT_GEN_GEOMETRY_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(opts.wave_size == 32u ? 32u : 64u);
   aco_info.vs.has_prolog = true;

   void *raw = nullptr;
   aco_compile_vs_prolog(&aco_opts, &aco_info, &pinfo, &ac, &gm_gfx_aco_build_binary_cb, &raw);
   gm_aco_compiled_shader res = extract_aco_result(raw, "GFX12 VS Prolog");
   res.num_user_sgprs = 5u;
   return res;
}

gm_aco_compiled_shader
gm_mesa_compile_ps_epilog_gfx12(const struct radeon_info *rad_info,
                                const GmPsEpilogOptions &opts)
{
   gm_aco_compiled_shader err;
   if (!rad_info || (rad_info->family != CHIP_GFX1200 && rad_info->family != CHIP_GFX1201)) {
      err.error = "gm_mesa_compile_ps_epilog_gfx12: unsupported GFX12 family";
      return err;
   }

   struct ac_shader_args ac = {};
   struct aco_ps_epilog_info einfo = {};

   if (opts.writes_depth)
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &einfo.depth);
   if (opts.writes_stencil)
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &einfo.stencil);
   if (opts.writes_sample_mask)
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &einfo.samplemask);

   for (unsigned i = 0; i < MAX_DRAW_BUFFERS; ++i) {
      einfo.color_map[i] = static_cast<uint8_t>(i);
      if ((opts.colors_written_mask & (1u << i)) != 0u) {
         ac_add_arg(&ac, AC_ARG_VGPR, 4, AC_ARG_VALUE, &einfo.colors[i]);
      } else {
         ac_add_arg(&ac, AC_ARG_VGPR, 4, AC_ARG_VALUE, nullptr);
      }
   }

   uint8_t int8_mask = 0, int10_mask = 0;
   einfo.spi_shader_col_format = build_color_format_masks(
       opts.color_formats, opts.dual_src_blend, opts.alpha_to_coverage, int8_mask, int10_mask);
   einfo.color_is_int8 = int8_mask;
   einfo.color_is_int10 = int10_mask;
   einfo.mrt0_is_dual_src = opts.dual_src_blend;
   einfo.alpha_to_coverage_via_mrtz =
       opts.alpha_to_coverage && (opts.writes_depth || opts.writes_stencil || opts.writes_sample_mask);
   einfo.alpha_to_one = opts.alpha_to_one;
   einfo.alpha_func = COMPARE_FUNC_ALWAYS;
   einfo.spi_shader_z_format = static_cast<uint8_t>(ac_get_spi_shader_z_format(
       opts.writes_depth, opts.writes_stencil, opts.writes_sample_mask,
       einfo.alpha_to_coverage_via_mrtz));

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = true;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_PIXEL_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(opts.wave_size == 32u ? 32u : 64u);
   aco_info.workgroup_size = aco_info.wave_size;

   void *raw = nullptr;
   aco_compile_ps_epilog(&aco_opts, &aco_info, &einfo, &ac, &gm_gfx_aco_build_binary_cb, &raw);
   return extract_aco_result(raw, "GFX12 PS Epilog");
}

gm_aco_compiled_shader
gm_mesa_compile_ps_prolog_gfx12(const struct radeon_info *rad_info,
                                const GmPsPrologOptions &opts)
{
   gm_aco_compiled_shader err;
   if (!rad_info || (rad_info->family != CHIP_GFX1200 && rad_info->family != CHIP_GFX1201)) {
      err.error = "gm_mesa_compile_ps_prolog_gfx12: unsupported GFX12 family";
      return err;
   }

   struct ac_shader_args ac = {};
   struct ac_arg stage_table_va = {};
   ac_add_arg(&ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &stage_table_va);
   ac_add_arg(&ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &ac.prim_mask);

   const uint32_t ena = opts.spi_ps_input_ena ? opts.spi_ps_input_ena : S_02865C_PERSP_CENTER_ENA(1);
   if (ena & S_02865C_PERSP_SAMPLE_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.persp_sample);
   if (ena & S_02865C_PERSP_CENTER_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.persp_center);
   if (ena & S_02865C_PERSP_CENTROID_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.persp_centroid);
   if (ena & S_02865C_PERSP_PULL_MODEL_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 3, AC_ARG_VALUE, &ac.pull_model);
   if (ena & S_02865C_LINEAR_SAMPLE_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.linear_sample);
   if (ena & S_02865C_LINEAR_CENTER_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.linear_center);
   if (ena & S_02865C_LINEAR_CENTROID_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 2, AC_ARG_VALUE, &ac.linear_centroid);
   if (ena & S_02865C_LINE_STIPPLE_TEX_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.line_stipple_tex_ena);
   if (ena & S_02865C_POS_X_FLOAT_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.frag_pos[0]);
   if (ena & S_02865C_POS_Y_FLOAT_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.frag_pos[1]);
   if (ena & S_02865C_POS_Z_FLOAT_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.frag_pos[2]);
   if (ena & S_02865C_POS_W_FLOAT_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.frag_pos[3]);
   if (ena & S_02865C_FRONT_FACE_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.front_face);
   if (ena & S_02865C_ANCILLARY_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.ancillary);
   if (ena & S_02865C_SAMPLE_COVERAGE_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.sample_coverage);
   if (ena & S_02865C_POS_FIXED_PT_ENA(1))
      ac_add_arg(&ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &ac.pos_fixed_pt);

   struct aco_ps_prolog_info pinfo = {};
   pinfo.bc_optimize_for_persp = opts.bc_optimize_for_persp;
   pinfo.bc_optimize_for_linear = opts.bc_optimize_for_linear;
   pinfo.force_persp_sample_interp = opts.force_persp_sample_interp;
   pinfo.force_linear_sample_interp = opts.force_linear_sample_interp;
   pinfo.force_persp_center_interp = opts.force_persp_center_interp;
   pinfo.force_linear_center_interp = opts.force_linear_center_interp;
   pinfo.uses_persp_centroid = opts.uses_persp_centroid;
   pinfo.uses_linear_centroid = opts.uses_linear_centroid;
   pinfo.internal_bindings = stage_table_va;

   struct aco_compiler_options aco_opts = {};
   aco_opts.compiler_info = &rad_info->compiler_info;
   aco_opts.record_asm = opts.record_asm;
   aco_opts.record_ir = opts.record_ir;
   aco_opts.wgp_mode = true;
   aco_opts.family = rad_info->family;
   aco_opts.gfx_level = rad_info->gfx_level;

   struct aco_shader_info aco_info = {};
   aco_info.hw_stage = AC_HW_PIXEL_SHADER;
   aco_info.wave_size = static_cast<uint8_t>(opts.wave_size == 32u ? 32u : 64u);
   aco_info.workgroup_size = aco_info.wave_size;
   aco_info.ps.spi_ps_input_ena = opts.spi_ps_input_ena;
   aco_info.ps.spi_ps_input_addr = opts.spi_ps_input_addr;
   aco_info.ps.has_prolog = true;

   void *raw = nullptr;
   aco_compile_ps_prolog(&aco_opts, &aco_info, &pinfo, &ac, &gm_gfx_aco_build_binary_cb, &raw);
   return extract_aco_result(raw, "GFX12 PS Prolog");
}
