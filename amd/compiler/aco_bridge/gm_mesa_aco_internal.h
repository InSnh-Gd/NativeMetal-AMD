/*
 * Copyright (c) 2026 Garnet Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "../gm_mesa_aco_bridge.h"

#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#include "compiler/nir/nir_control_flow.h"
#include "compiler/nir/nir_serialize.h"
#include "compiler/nir/nir_worklist.h"
#include "util/blob.h"

namespace gm::aco_detail {


struct gm_aco_cb_result {
   struct ac_shader_config config = {};
   unsigned wave_size = 0;
   uint32_t exec_size = 0;
   std::vector<uint32_t> code;
   std::string disasm;
   std::string ir;
};

inline void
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

inline bool
decode_vulkan_res_index(nir_def *handle, uint32_t &out_desc_set, nir_def *&out_slot)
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

inline nir_def *
make_reduction_identity(nir_builder &b, nir_op op, unsigned num_components, unsigned bit_size)
{
   nir_def *scalar = nullptr;
   switch (op) {
   case nir_op_iadd:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_umax:
      scalar = nir_imm_intN_t(&b, 0, bit_size);
      break;
   case nir_op_fadd:
      scalar = nir_imm_floatN_t(&b, 0.0, bit_size);
      break;
   case nir_op_imul:
      scalar = nir_imm_intN_t(&b, 1, bit_size);
      break;
   case nir_op_fmul:
      scalar = nir_imm_floatN_t(&b, 1.0, bit_size);
      break;
   case nir_op_iand:
   case nir_op_umin:
      scalar = nir_imm_intN_t(&b, ~UINT64_C(0), bit_size);
      break;
   case nir_op_imax:
      scalar = nir_imm_intN_t(&b, UINT64_C(1) << (bit_size - 1u), bit_size);
      break;
   case nir_op_imin:
      scalar = nir_imm_intN_t(&b, (UINT64_C(1) << (bit_size - 1u)) - 1u, bit_size);
      break;
   case nir_op_fmin:
      scalar = nir_imm_floatN_t(&b, static_cast<double>(INFINITY), bit_size);
      break;
   case nir_op_fmax:
      scalar = nir_imm_floatN_t(&b, -static_cast<double>(INFINITY), bit_size);
      break;
   default:
      scalar = nir_imm_intN_t(&b, 0, bit_size);
      break;
   }
   return (num_components > 1) ? nir_replicate(&b, scalar, num_components) : scalar;
}


} // namespace gm::aco_detail
