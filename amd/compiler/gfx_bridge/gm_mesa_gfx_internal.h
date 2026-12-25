// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
#pragma once

#include "../gm_mesa_gfx_bridge.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "amd/common/ac_shader_util.h"
#include "amd/common/amdgfxregs.h"
#include "compiler/nir/nir_control_flow.h"

namespace gm::gfx_detail {

struct gm_gfx_aco_cb_result {
   struct ac_shader_config config = {};
   unsigned wave_size = 0;
   uint32_t exec_size = 0;
   std::vector<uint32_t> code;
   std::string disasm;
   std::string ir;
};

inline void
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

inline gm_aco_compiled_shader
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

void
build_gfx12_vs_args(const nir_shader *vs_nir,
                    const GmGfxCompileOptions &opts,
                    gm_gfx12_vs_args &out);

uint32_t
compute_fs_spi_ps_input_ena(const nir_shader *fs_nir, bool &out_uses_provoking_vtx);

void
build_gfx12_fs_args(const nir_shader *fs_nir,
                    const GmGfxCompileOptions &opts,
                    uint32_t spi_ps_input_ena,
                    bool uses_load_provoking_vtx,
                    gm_gfx12_fs_args &out);

uint32_t
build_color_format_masks(const std::array<GmColorAttachmentFormat, kGmGfx12MaxColorTargets> &fmts,
                         uint64_t outputs_written, /* FRAG_RESULT_* bits */
                         bool dual_src_blend,
                         bool alpha_to_coverage,
                         uint8_t &out_is_int8,
                         uint8_t &out_is_int10);

void
refresh_fs_outputs_after_ps_early(const nir_shader *fs_nir,
                                  const GmGfxCompileOptions &opts,
                                  GmGfxIoLinkInfo &io_link,
                                  uint8_t &out_is_int8,
                                  uint8_t &out_is_int10);

void
lower_gfx_stage_table_descriptors(nir_shader *nir,
                                  const struct ac_shader_args *args,
                                  struct ac_arg stage_table_va_arg,
                                  struct ac_arg tier2_heap_va_arg,
                                  uint32_t inline_buffer_mask,
                                  const uint8_t *inline_buffer_slots,
                                  const struct ac_arg *inline_buffer_vas,
                                  uint8_t num_inline_buffers,
                                  uint32_t tier2_desc_heap_count);

void
run_gfx12_common_nir_backend_passes(nir_shader *nir,
                                    const struct radeon_info *rad_info,
                                    const struct ac_shader_args *args,
                                    enum ac_hw_stage hw_stage,
                                    unsigned wave_size,
                                    unsigned workgroup_size);

void
lower_fs_metal_pre_link_intrinsics(nir_shader *fs_nir, bool &out_uses_barycentric_coord);

bool
lower_msaa_arbitrary_sample_interp(nir_shader *fs_nir,
                                   const GmGfxCompileOptions &opts,
                                   std::string &out_err);

/* Opens the ordered section of a fragment shader that uses raster order groups. */
void
insert_raster_order_section(nir_shader *fs_nir, bool sample_shading);

void
lower_fs_provoking_vtx_arg(nir_shader *fs_nir, const gm_gfx12_fs_args &fs_args);

bool
effective_link_opt_varyings(bool opt_val);

bool
effective_ngg_culling(bool opt_val);

bool
lower_ngg_cull_abi_intrinsics(nir_shader *nir,
                              const struct ac_shader_args *ac,
                              struct ac_arg stage_table_va_arg);

bool
lower_gfx_stage_ray_queries(nir_shader *nir,
                            const struct radeon_info *rad_info,
                            bool enable_rt_lowering,
                            const gm_gfx12_rt_lower_options &rt_opts,
                            gm_gfx12_rt_lower_result &out_rt,
                            const char *stage_tag,
                            std::string &out_err);

} // namespace gm::gfx_detail
