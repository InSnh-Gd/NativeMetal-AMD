/*
 * Copyright (c) 2026 Garnet Contributors
 * SPDX-License-Identifier: MIT
 *
 * Buffer slots for FidelityFX compute shaders. The shaders number resources by
 * bank (SRV 0..63, UAV 64..127, CB 128..191), while the Stage Table holds only
 * 31 buffer addresses, so storage buffers need their own compact ranges. The
 * compiler and the runtime must both use this function.
 */
#ifndef GM_FSR3_SLOTS_H
#define GM_FSR3_SLOTS_H

#include <cstdint>

inline constexpr uint32_t kGmFsr3InvalidSlot = UINT32_MAX;
inline constexpr uint32_t kGmFsr3SrvBufferBase = 2u;
inline constexpr uint32_t kGmFsr3UavBufferBase = 16u;
inline constexpr uint32_t kGmFsr3BufferSlots = 31u;

/* Returns kGmFsr3InvalidSlot when the binding does not fit its range. */
constexpr uint32_t gm_fsr3_buffer_slot(uint32_t binding)
{
   if (binding < 64u) {
      const uint32_t slot = kGmFsr3SrvBufferBase + binding;
      return slot < kGmFsr3UavBufferBase ? slot : kGmFsr3InvalidSlot;
   }
   if (binding < 128u) {
      const uint32_t slot = kGmFsr3UavBufferBase + (binding - 64u);
      return slot < kGmFsr3BufferSlots ? slot : kGmFsr3InvalidSlot;
   }
   const uint32_t slot = binding - 128u;
   return slot < kGmFsr3SrvBufferBase ? slot : kGmFsr3InvalidSlot;
}

#endif /* GM_FSR3_SLOTS_H */
