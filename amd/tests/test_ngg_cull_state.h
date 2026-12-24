// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Executes Mesa's NGG triangle culling, with its draw state lowered to the
// stage table, on the host: gm_ngg_cull_state() must reject what Metal would
// not draw and nothing else.
#ifndef GM_TESTS_NGG_CULL_STATE_H
#define GM_TESTS_NGG_CULL_STATE_H

#include "nir_host_eval.h"

#include "gfx_bridge/gm_mesa_gfx_internal.h"
#include "amd/common/nir/ac_nir_helpers.h"

namespace gm_test {

inline void
ngg_cull_accept(nir_builder *b, void *state)
{
   nir_store_global(b, nir_imm_int(b, 1), static_cast<nir_def *>(state), .align_mul = 4);
}

/* Whether the triangle with these clip-space x, y (w = 1) survives. */
inline bool
ngg_cull_keeps(const nir_shader_compiler_options &nir_opts, const gm::air::GmNggCullState &state,
               const float (&tri)[3][2], bool &ok)
{
   constexpr uint64_t kTableVa = 0x10000u, kResultVa = 0x20000u;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "ngg_cull");
   ac_shader_args args = {};
   ac_arg table = {};
   ac_add_arg(&args, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &table);
   ac_add_arg(&args, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.gs_tg_info);
   nir_def *pos[3][4];
   for (unsigned v = 0; v < 3; ++v) {
      pos[v][0] = nir_imm_float(&b, tri[v][0]);
      pos[v][1] = nir_imm_float(&b, tri[v][1]);
      pos[v][2] = nir_imm_float(&b, 0.5f);
      pos[v][3] = nir_imm_float(&b, 1.0f);
   }
   nir_def *result = nir_imm_int64(&b, kResultVa);
   /* NGG lowering only culls when any test is enabled, and keeps everything otherwise. */
   nir_if *cull = nir_push_if(&b, nir_load_cull_any_enabled_amd(&b));
   {
      ac_nir_cull_primitive(&b, false, false, false, nir_imm_true(&b), pos, 3, ngg_cull_accept,
                            result);
   }
   nir_push_else(&b, cull);
   {
      nir_store_global(&b, nir_imm_int(&b, 1), result, .align_mul = 4);
   }
   nir_pop_if(&b, cull);
   ok = gm::gfx_detail::lower_ngg_cull_abi_intrinsics(b.shader, &args, table);

   uint8_t stage_table[512] = {};
   std::memcpy(stage_table + kGmStageTableNggcSettingsOffset, &state.settings, 4);
   std::memcpy(stage_table + kGmStageTableNggcViewportOffset, state.viewport, 16);
   HostMemory mem;
   mem.add(kTableVa, stage_table, sizeof(stage_table));
   const uint32_t zero = 0;
   mem.add(kResultVa, &zero, 4);
   NirHostEval eval(b.shader, mem, nullptr, 0);
   eval.args[{table.arg_index, 0u}] = static_cast<uint32_t>(kTableVa);
   eval.args[{table.arg_index, 1u}] = 0u;
   eval.args[{args.gs_tg_info.arg_index, 0u}] = 64u << 22; /* a subgroup of 64 primitives */
   ok = ok && eval.run(0);
   uint32_t accepted = 0;
   std::memcpy(&accepted, mem.at(kResultVa, 4), 4);
   ralloc_free(b.shader);
   return accepted != 0u;
}

inline bool
test_ngg_cull_state(const nir_shader_compiler_options &nir_opts, std::string &error)
{
   gm::air::GmNggCullInput base;
   base.width = 64.0f;
   base.height = 64.0f;

   /* Counter-clockwise on screen (Metal NDC has Y up), and its mirror. */
   const float ccw[3][2] = {{-0.5f, -0.5f}, {0.5f, -0.5f}, {0.0f, 0.5f}};
   const float cw[3][2] = {{-0.5f, -0.5f}, {0.0f, 0.5f}, {0.5f, -0.5f}};
   const float flat[3][2] = {{-0.5f, -0.5f}, {0.0f, 0.0f}, {0.5f, 0.5f}};
   const float outside[3][2] = {{1.5f, -0.5f}, {2.5f, -0.5f}, {2.0f, 0.5f}};
   const float straddling[3][2] = {{0.5f, -0.5f}, {1.5f, -0.5f}, {1.0f, 0.5f}};
   /* Between pixel centers: a 64 pixel viewport has 1/32 NDC per pixel. */
   const float tiny[3][2] = {{0.001f, 0.001f}, {0.004f, 0.001f}, {0.002f, 0.004f}};
   /* Around the center of the pixel right of and above the middle. */
   const float covering[3][2] = {{0.01f, 0.01f}, {0.025f, 0.01f}, {0.0156f, 0.028f}};

   struct Case {
      const char *what;
      gm::air::GmNggCullInput in;
      const float (*tri)[3][2];
      bool keep;
   };
   std::vector<Case> cases;
   auto add = [&](const char *what, const gm::air::GmNggCullInput &in, const float (&tri)[3][2], bool keep) {
      cases.push_back({what, in, &tri, keep});
   };
   for (const bool front_ccw : {false, true}) {
      for (const bool front : {false, true}) {
         gm::air::GmNggCullInput in = base;
         in.front_ccw = front_ccw;
         in.cull_front = front;
         in.cull_back = !front;
         const bool ccw_survives = front_ccw != front;
         add("ccw face", in, ccw, ccw_survives);
         add("cw face", in, cw, !ccw_survives);
         /* A viewport of negative height mirrors the image. */
         in.height = -64.0f;
         in.origin_y = 64.0f;
         add("ccw face, mirrored", in, ccw, !ccw_survives);
      }
   }
   add("front, cull none", base, ccw, true);
   add("back, cull none", base, cw, true);
   add("zero area", base, flat, false);
   add("outside", base, outside, false);
   add("straddling the edge", base, straddling, true);
   add("between samples", base, tiny, false);
   add("covering a sample", base, covering, true);
   gm::air::GmNggCullInput msaa = base;
   msaa.samples = 4;
   add("covering a sample, 4x", msaa, covering, true);
   gm::air::GmNggCullInput custom = base;
   custom.custom_sample_positions = true;
   add("between samples, custom positions", custom, tiny, true);
   gm::air::GmNggCullInput lines = base;
   lines.fill_lines = true;
   lines.cull_back = true;
   add("lines, zero area", lines, flat, true);
   add("lines, between samples", lines, tiny, true);
   gm::air::GmNggCullInput discard = base;
   discard.rasterizer_discard = true;
   add("discard", discard, ccw, false);
   gm::air::GmNggCullInput mixed = base;
   mixed.cull_back = mixed.cull_front = true;
   mixed.viewports_disagree = true;
   add("viewports disagree, ccw", mixed, ccw, true);
   add("viewports disagree, cw", mixed, cw, true);

   for (const Case &c : cases) {
      bool ok = false;
      const bool keep = ngg_cull_keeps(nir_opts, gm::air::gm_ngg_cull_state(c.in), *c.tri, ok);
      if (!ok || keep != c.keep) {
         error = std::string("ngg cull state, ") + c.what + (ok ? (keep ? ": kept" : ": culled")
                                                                : ": not evaluated") +
                 " (case " + std::to_string(&c - cases.data()) + ", settings " +
                 std::to_string(gm::air::gm_ngg_cull_state(c.in).settings) + ")";
         return false;
      }
   }
   return true;
}

} // namespace gm_test
#endif
