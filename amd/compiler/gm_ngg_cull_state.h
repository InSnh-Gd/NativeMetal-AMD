// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Draw state read by a culling vertex shader from the stage table, at
// kGmStageTableNggcSettingsOffset and kGmStageTableNggcViewportOffset.
// Follows RADV's radv_get_nggc_settings and radv_emit_nggc_viewport for
// Metal, whose clip space has Y up and whose winding is as seen on screen.
#ifndef GM_NGG_CULL_STATE_H
#define GM_NGG_CULL_STATE_H

#include <cstdint>

namespace gm::air {

/* All zero keeps every primitive, so a table nobody filled in is safe. */
struct GmNggCullState {
   uint32_t settings = 0;
   float viewport[4] = {}; /* scale x, y, translate x, y, in samples */
};

struct GmNggCullInput {
   bool front_ccw = false;
   bool cull_front = false;
   bool cull_back = false;
   bool fill_lines = false;              /* either face drawn as lines */
   bool rasterizer_discard = false;
   bool custom_sample_positions = false;
   bool viewports_disagree = false;      /* mirrored differently: no face test */
   uint32_t samples = 1;
   float origin_x = 0, origin_y = 0, width = 0, height = 0; /* Metal viewport */
};

/* The bit values are those of kGmNggcCull*; the header of the ABI asserts it. */
inline GmNggCullState
gm_ngg_cull_state(const GmNggCullInput &in)
{
   constexpr uint32_t kNegativeDet = 1u << 0, kPositiveDet = 1u << 1, kSmallPrims = 1u << 2;
   GmNggCullState out;
   /* Lines of a triangle that covers no sample are still drawn. */
   if (in.fill_lines)
      return out;
   if (in.rasterizer_discard) {
      out.settings = kNegativeDet | kPositiveDet;
      return out;
   }
   if (!in.viewports_disagree) {
      /* Counter-clockwise on screen is a negative determinant; a viewport of
       * negative size mirrors the image. */
      const bool front_negative = in.front_ccw != ((in.width < 0.0f) != (in.height < 0.0f));
      if (in.cull_front)
         out.settings |= front_negative ? kNegativeDet : kPositiveDet;
      if (in.cull_back)
         out.settings |= front_negative ? kPositiveDet : kNegativeDet;
   }
   const uint32_t samples = in.samples ? in.samples : 1u;
   uint32_t log2_samples = 0;
   while ((1u << (log2_samples + 1u)) <= samples)
      ++log2_samples;
   const float n = static_cast<float>(samples);
   /* Window Y negated, which keeps the scale positive and pixel centers in place. */
   out.viewport[0] = in.width * 0.5f * n;
   out.viewport[1] = in.height * 0.5f * n;
   out.viewport[2] = (in.origin_x + in.width * 0.5f) * n;
   out.viewport[3] = -(in.origin_y + in.height * 0.5f) * n;
   /* The small-primitive test assumes the standard sample pattern and a viewport that is not
    * mirrored. */
   if (!in.custom_sample_positions && !in.viewports_disagree && in.width > 0.0f && in.height > 0.0f) {
      const int32_t precision_log2 = static_cast<int32_t>(log2_samples) - 8;
      out.settings |= kSmallPrims | (static_cast<uint32_t>(precision_log2) << 24u);
   }
   return out;
}

} // namespace gm::air
#endif
