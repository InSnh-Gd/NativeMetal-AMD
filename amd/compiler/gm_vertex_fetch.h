// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
#pragma once

#include "gm_vertex_format.h"

#include "nir_builder.h"
#include "nir_format_convert.h"

namespace gm::gfx_detail {

enum class VertexKind { Uint, Sint, Float, Unorm, Snorm, Packed };

struct VertexEncoding {
   unsigned components;
   unsigned bits;
   VertexKind kind;

   bool integer() const { return kind == VertexKind::Uint || kind == VertexKind::Sint; }
};

inline VertexEncoding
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

inline nir_def *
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

/* Bounds-checked fetch of one element as a vec4; nullptr if the format is unknown. */
inline nir_def *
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

} // namespace gm::gfx_detail
