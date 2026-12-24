// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

/* air.*_render_command intrinsics write the 640-byte NativeIcbDrawSlot
 * (gm_native_icb.h). A render_pipeline_state handle is the GPU VA of a 64-byte
 * record whose dword 15 is the pipeline id, as for compute pipelines. Mesh and
 * patch draws and the per-command state setters are not handled here. */
bool AirToNirLowerer::lower_icb_render_intrinsic(const std::string &name, const std::string &op,
                                                 const std::vector<AirVal> &args, AirVal &out,
                                                 bool &handled) {
    handled = false;
    const bool is_reset = (op == "air.reset_render_command");
    const bool is_copy = (op == "air.copy_render_command");
    const bool is_pso = (op == "air.set_pipeline_state_render_command");
    const bool is_vbuf = starts_with(op, "air.set_vertex_buffer_render_command");
    const bool is_fbuf = starts_with(op, "air.set_fragment_buffer_render_command");
    const bool is_set_bar = (op == "air.set_barrier_render_command");
    const bool is_clr_bar = (op == "air.clear_barrier_render_command");
    const bool is_draw = (op == "air.draw_primitives_render_command");
    const bool is_indexed = starts_with(op, "air.draw_indexed_primitives_render_command");
    if (!is_reset && !is_copy && !is_pso && !is_vbuf && !is_fbuf && !is_set_bar && !is_clr_bar &&
        !is_draw && !is_indexed)
        return false;
    handled = true;

    constexpr uint32_t kSlotBytes = 640u;
    constexpr uint32_t kOffKind = 0u, kOffPrim = 4u, kOffIndexType = 8u, kOffFlags = 12u;
    constexpr uint32_t kOffPsoId = 16u, kOffVertexMask = 20u, kOffFragmentMask = 24u;
    constexpr uint32_t kOffCount = 28u, kOffInstances = 32u, kOffFirst = 36u;
    constexpr uint32_t kOffBaseVertex = 40u, kOffBaseInstance = 44u, kOffMaxIndex = 48u;
    constexpr uint32_t kOffIndexVa = 56u, kOffVertexVas = 80u, kOffFragmentVas = 328u;
    constexpr uint32_t kMaxSlots = 65536u, kMaxBind = 31u;
    constexpr uint32_t kFlagPipelineSet = 1u << 0, kFlagInvalid = 1u << 1, kFlagBarrier = 1u << 2;
    constexpr uint32_t kKindDraw = 1u, kKindDrawIndexed = 2u;
    constexpr uint32_t kRecordIdOff = 60u;

    const size_t need = is_reset || is_set_bar || is_clr_bar ? 2u
                        : is_pso                             ? 3u
                        : is_copy || is_fbuf                 ? 4u
                        : is_vbuf                            ? 5u
                        : is_draw                            ? 7u
                                                             : 8u;
    if (args.size() < need || !args[1].ssa)
        return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing operands");
    auto scalar = [&](size_t i) -> nir_def * { return args[i].ssa ? as_u32(args[i].ssa) : nullptr; };

    auto resolve_va = [&](const AirVal &v) -> nir_def * {
        if (v.is_ptr) {
            if (v.ptr.kind == PtrKind::GlobalAddr) return effective_global_va(v.ptr);
            if (v.ptr.kind == PtrKind::DeviceBuffer || v.ptr.kind == PtrKind::ConstantBuffer ||
                v.ptr.kind == PtrKind::ArgumentBuffer)
                return materialize_buffer_va(v.ptr);
        }
        if (v.ssa)
            return v.ssa->bit_size == 64 ? v.ssa : nir_u2u64(&b_, as_u32(v.ssa));
        return nullptr;
    };
    auto at = [&](nir_def *base, uint32_t off) {
        return nir_iadd_imm(&b_, base, static_cast<int>(off));
    };
    auto load = [&](nir_def *base, uint32_t off) {
        return nir_load_global(&b_, 1, 32, at(base, off), .align_mul = 4);
    };
    auto store = [&](nir_def *base, uint32_t off, nir_def *val) {
        nir_store_global(&b_, val, at(base, off), .write_mask = 1, .align_mul = 4);
    };
    auto store_imm = [&](nir_def *base, uint32_t off, uint32_t val) {
        store(base, off, nir_imm_int(&b_, static_cast<int>(val)));
    };
    auto store_va = [&](nir_def *base, nir_def *off64, nir_def *va) {
        nir_def *dst = nir_iadd(&b_, base, off64);
        nir_store_global(&b_, nir_unpack_64_2x32_split_x(&b_, va), dst, .write_mask = 1,
                         .align_mul = 4);
        nir_store_global(&b_, nir_unpack_64_2x32_split_y(&b_, va), at(dst, 4u), .write_mask = 1,
                         .align_mul = 4);
    };
    auto slot_va = [&](nir_def *icb, nir_def *slot) {
        return nir_iadd(&b_, icb,
                        nir_u2u64(&b_, nir_imul_imm(&b_, slot, static_cast<int>(kSlotBytes))));
    };
    auto usable = [&](nir_def *icb, nir_def *slot) {
        return nir_iand(&b_, nir_ine_imm(&b_, icb, 0),
                        nir_ult_imm(&b_, slot, static_cast<int>(kMaxSlots)));
    };
    /* Zeroes the slot, or copies another one over it. */
    auto fill = [&](nir_def *dst, nir_def *src) {
        nir_variable *iv = create_temp_var(glsl_uint_type(), "icb_slot_i");
        nir_store_var(&b_, iv, nir_imm_int(&b_, 0), 1);
        nir_loop *loop = nir_push_loop(&b_);
        nir_def *i = nir_load_var(&b_, iv);
        nir_if *done = nir_push_if(&b_, nir_uge_imm(&b_, i, static_cast<int>(kSlotBytes / 4u)));
        nir_jump(&b_, nir_jump_break);
        nir_pop_if(&b_, done);
        nir_def *off = nir_u2u64(&b_, nir_ishl_imm(&b_, i, 2));
        nir_def *value = src ? nir_load_global(&b_, 1, 32, nir_iadd(&b_, src, off), .align_mul = 4)
                             : nir_imm_int(&b_, 0);
        nir_store_global(&b_, value, nir_iadd(&b_, dst, off), .write_mask = 1, .align_mul = 4);
        nir_store_var(&b_, iv, nir_iadd_imm(&b_, i, 1), 1);
        nir_pop_loop(&b_, loop);
    };

    nir_def *icb = resolve_va(args[0]);
    if (!icb) return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid ICB handle");
    nir_def *slot = scalar(1);
    out.ssa = nullptr;

    if (is_copy) {
        nir_def *src_icb = resolve_va(args[2]);
        nir_def *src_slot = scalar(3);
        if (!src_icb || !src_slot)
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid source");
        nir_if *guard =
            nir_push_if(&b_, nir_iand(&b_, usable(icb, slot), usable(src_icb, src_slot)));
        fill(slot_va(icb, slot), slot_va(src_icb, src_slot));
        nir_pop_if(&b_, guard);
        return true;
    }

    /* Operands are resolved ahead of the guard so their defs dominate later uses. */
    nir_def *va = nullptr;
    if (is_pso || is_vbuf || is_fbuf || is_indexed) {
        const size_t arg = is_indexed ? 4u : 2u;
        va = resolve_va(args[arg]);
        if (!va && args[arg].is_ptr)
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "UNSUPPORTED(icb: unaddressable pointer: " + name + ")");
        if (!va) va = nir_imm_int64(&b_, 0);
    }

    nir_if *guard = nir_push_if(&b_, usable(icb, slot));
    nir_def *sva = slot_va(icb, slot);
    auto flag_or = [&](nir_def *bits) {
        store(sva, kOffFlags, nir_ior(&b_, load(sva, kOffFlags), bits));
    };

    if (is_reset) {
        fill(sva, nullptr);
    } else if (is_pso) {
        nir_variable *id = create_temp_var(glsl_uint_type(), "icb_pso_id");
        nir_store_var(&b_, id, nir_imm_int(&b_, -1), 1);
        nir_if *known = nir_push_if(&b_, nir_ine_imm(&b_, va, 0));
        nir_store_var(&b_, id, load(va, kRecordIdOff), 1);
        nir_pop_if(&b_, known);
        store(sva, kOffPsoId, nir_load_var(&b_, id));
        flag_or(nir_imm_int(&b_, kFlagPipelineSet));
    } else if (is_vbuf || is_fbuf) {
        const size_t index_arg = is_vbuf ? 4u : 3u;
        nir_def *index = scalar(index_arg);
        if (!index) return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing buffer index");
        nir_if *bound = nir_push_if(&b_, nir_ult_imm(&b_, index, static_cast<int>(kMaxBind)));
        const uint32_t table = is_vbuf ? kOffVertexVas : kOffFragmentVas;
        const uint32_t mask = is_vbuf ? kOffVertexMask : kOffFragmentMask;
        store_va(sva, nir_iadd_imm(&b_, nir_ishl_imm(&b_, nir_u2u64(&b_, index), 3),
                                   static_cast<int>(table)),
                 va);
        store(sva, mask, nir_ior(&b_, load(sva, mask), nir_ishl(&b_, nir_imm_int(&b_, 1), index)));
        nir_pop_if(&b_, bound);
        if (is_vbuf && args[3].ssa) {
            /* -1 means no attribute stride; per-command strides are unsupported. */
            nir_def *has_stride = nir_ine_imm(&b_, as_u32(args[3].ssa), -1);
            flag_or(nir_bcsel(&b_, has_stride, nir_imm_int(&b_, kFlagInvalid), nir_imm_int(&b_, 0)));
        }
    } else if (is_set_bar) {
        flag_or(nir_imm_int(&b_, kFlagBarrier));
    } else if (is_clr_bar) {
        store(sva, kOffFlags,
              nir_iand_imm(&b_, load(sva, kOffFlags), ~static_cast<int>(kFlagBarrier)));
    } else if (is_draw) {
        nir_def *prim = scalar(2), *first = scalar(3), *count = scalar(4), *instances = scalar(5),
                *base_instance = scalar(6);
        if (!prim || !first || !count || !instances || !base_instance)
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing draw operands");
        store(sva, kOffPrim, prim);
        store(sva, kOffFirst, first);
        store(sva, kOffCount, count);
        store(sva, kOffInstances, instances);
        store(sva, kOffBaseInstance, base_instance);
        store_imm(sva, kOffBaseVertex, 0u);
        store_imm(sva, kOffKind, kKindDraw);
    } else {
        nir_def *prim = scalar(2), *count = scalar(3), *instances = scalar(5),
                *base_vertex = scalar(6), *base_instance = scalar(7);
        if (!prim || !count || !instances || !base_vertex || !base_instance)
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing draw operands");
        const bool wide = contains(name, "i32");
        store(sva, kOffPrim, prim);
        store_imm(sva, kOffIndexType, wide ? 1u : 0u);
        store_va(sva, nir_imm_int64(&b_, kOffIndexVa), va);
        store(sva, kOffMaxIndex, count);
        store_imm(sva, kOffFirst, 0u);
        store(sva, kOffCount, count);
        store(sva, kOffInstances, instances);
        store(sva, kOffBaseVertex, base_vertex);
        store(sva, kOffBaseInstance, base_instance);
        store_imm(sva, kOffKind, kKindDrawIndexed);
    }
    nir_pop_if(&b_, guard);
    return true;
}

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
