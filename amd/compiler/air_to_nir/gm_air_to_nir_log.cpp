// SPDX-License-Identifier: BSD-2-Clause-Patent
// os_log in shaders: append one record to the command buffer's log buffer.
#include "gm_air_to_nir_internal.h"
#include "../gm_air_log.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

/* The key of a string constant, or the address when the pointer came from elsewhere. */
nir_def *AirToNirLowerer::log_pointer(const AirVal &v) {
    if (!v.is_ptr) return nir_imm_int64(&b_, 0);
    if (v.ptr.kind == PtrKind::GlobalAddr) return effective_global_va(v.ptr);
    if (v.ptr.kind == PtrKind::ConstGlobalData) {
        auto it = const_global_shadow_.find(v.ptr.local_var);
        uint64_t offset = 0;
        if (it == const_global_shadow_.end() ||
            (v.ptr.byte_offset && !eval_const_u64(v.ptr.byte_offset, offset)) || offset != 0u)
            return nir_imm_int64(&b_, 0);
        std::string text;
        for (size_t i = 0; i < it->second.size() * 4u; ++i) {
            const char c = static_cast<char>(it->second[i / 4u] >> (8u * (i % 4u)));
            if (!c) break;
            text.push_back(c);
        }
        return nir_imm_int64(&b_, static_cast<int64_t>(air_log_key(text.data(), text.size())));
    }
    return nir_imm_int64(&b_, 0);
}

/* air.os_log(subsystem, category, type, format, va_list, bytes); the variable arguments are those
 * of the function being inlined. */
bool AirToNirLowerer::lower_os_log(const std::vector<AirVal> &args) {
    uint64_t os_type = 0;
    if (args.size() != 6u || !args[2].ssa || !eval_const_u64(args[2].ssa, os_type))
        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "air.os_log: unknown form");
    const uint32_t level = os_type == 1u ? GM_AIR_LOG_INFO : os_type == 2u ? GM_AIR_LOG_DEBUG
                         : os_type == 16u ? GM_AIR_LOG_ERROR : os_type == 17u ? GM_AIR_LOG_FAULT
                                                                              : GM_AIR_LOG_NOTICE;
    uses_buffer_va_table_ = true;
    meta_.uses_stage_table = true;
    meta_.uses_log = true;
    struct _nir_load_ubo_indices idx{};
    idx.align_mul = 8u;
    idx.range = kGmStageTableLogBase + 8u;
    nir_def *ring = nir_pack_64_2x32(
        &b_, _nir_build_load_ubo(&b_, 2, 32, make_bindless_handle(stage_desc_set(), kGmStageTableSlot),
                                 nir_imm_int(&b_, static_cast<int>(kGmStageTableLogBase)), idx));

    auto word = [&](nir_def *base, uint32_t offset) {
        return nir_load_global(&b_, 1, 32, nir_iadd_imm(&b_, base, offset), .align_mul = 4u);
    };
    nir_if *bound = nir_push_if(&b_, nir_ine_imm(&b_, ring, 0));
    nir_def *min_level = word(ring, kGmAirLogMinLevel);
    nir_if *wanted = nir_push_if(
        &b_, nir_iand(&b_, nir_ine_imm(&b_, min_level, 0),
                      nir_uge(&b_, nir_imm_int(&b_, static_cast<int>(level)), min_level)));

    std::vector<nir_def *> slots;
    uint64_t types = 0;
    auto push = [&](nir_def *v64, GmAirLogType type) {
        if (slots.size() == kGmAirLogMaxArgs) return;
        types |= uint64_t{type} << (4u * slots.size());
        slots.push_back(v64);
    };
    for (const AirVal &v : va_args_) {
        if (v.is_ptr) {
            push(log_pointer(v), GM_AIR_LOG_POINTER);
            continue;
        }
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!v.ssa || !get_vec_info(v.type_id, nc, bs, fp))
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "air.os_log: unsupported argument type");
        for (uint32_t c = 0; c < nc && c < v.ssa->num_components; ++c) {
            nir_def *x = nir_channel(&b_, v.ssa, c);
            if (fp && x->bit_size == 64u) push(x, GM_AIR_LOG_F64);
            else if (fp) push(nir_u2u64(&b_, nir_f2fN(&b_, x, 32)), GM_AIR_LOG_F32);
            else if (x->bit_size == 64u) push(x, GM_AIR_LOG_I64);
            else if (x->bit_size == 1u) push(nir_u2u64(&b_, nir_b2i32(&b_, x)), GM_AIR_LOG_I32);
            else push(nir_u2u64(&b_, nir_i2iN(&b_, x, 32)), GM_AIR_LOG_I32);
        }
    }
    const uint32_t bytes = static_cast<uint32_t>(sizeof(GmAirLogRecord) + slots.size() * 8u);

    /* Once full the offset stays put, so it cannot wrap around however often the shader logs. */
    nir_def *capacity = word(ring, kGmAirLogCapacity);
    nir_def *full = nir_imm_int(&b_, -1);
    nir_if *space = nir_push_if(&b_, nir_ult(&b_, word(ring, kGmAirLogWriteOffset), capacity));
    nir_def *reserved = nir_global_atomic(&b_, 32, nir_iadd_imm(&b_, ring, kGmAirLogWriteOffset),
                                          nir_imm_int(&b_, static_cast<int>(bytes)),
                                          .atomic_op = nir_atomic_op_iadd);
    nir_pop_if(&b_, space);
    nir_def *at = nir_if_phi(&b_, reserved, full);
    nir_def *end = nir_iadd_imm(&b_, nir_u2u64(&b_, at), bytes);
    nir_if *fits = nir_push_if(&b_, nir_uge(&b_, nir_u2u64(&b_, capacity), end));
    nir_def *record = nir_iadd_imm(&b_, nir_iadd(&b_, ring, nir_u2u64(&b_, at)), kGmAirLogHeaderBytes);
    auto store64 = [&](uint32_t offset, nir_def *v) {
        nir_store_global(&b_, v, nir_iadd_imm(&b_, record, offset), .write_mask = 1, .align_mul = 8u);
    };
    store64(offsetof(GmAirLogRecord, types), nir_imm_int64(&b_, static_cast<int64_t>(types)));
    store64(offsetof(GmAirLogRecord, format), log_pointer(args[3]));
    store64(offsetof(GmAirLogRecord, subsystem), log_pointer(args[0]));
    store64(offsetof(GmAirLogRecord, category), log_pointer(args[1]));
    for (size_t i = 0; i < slots.size(); ++i)
        store64(static_cast<uint32_t>(sizeof(GmAirLogRecord) + i * 8u), slots[i]);
    nir_store_global(&b_, nir_imm_ivec4(&b_, static_cast<int>(kGmAirLogMagic), static_cast<int>(bytes),
                                        static_cast<int>(level), static_cast<int>(slots.size())),
                     record, .write_mask = 0xF, .align_mul = 8u);
    nir_push_else(&b_, fits);
    nir_global_atomic(&b_, 32, nir_iadd_imm(&b_, ring, kGmAirLogDropped), nir_imm_int(&b_, 1),
                      .atomic_op = nir_atomic_op_iadd);
    nir_pop_if(&b_, fits);
    nir_pop_if(&b_, wanted);
    nir_pop_if(&b_, bound);
    return true;
}

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
