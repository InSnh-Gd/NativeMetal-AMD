// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Modular AIR-to-NIR lowering for Metal Hardware Ray Tracing:
//   - Acceleration structure & IFT/VFT entry arguments
//   - Ray Query / Intersector lifecycle & payload queries (triangle, AABB, curve, motion, MLAS)
//   - Dual-strategy IFT/VFT dispatch (small inline switch vs large ACO native indirect call)
#include "gm_air_to_nir_internal.h"

#ifdef GM_AIR_HAS_MESA
#include "aco_nir_call_attribs.h"
#endif

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

namespace {

constexpr uint32_t kRtFnEntryOffsetCodeVa = 0u;
constexpr uint32_t kRtFnEntryOffsetArgBufVa = 8u;
constexpr uint32_t kRtFnEntryOffsetSlotFlags = 48u;
constexpr uint32_t kRtFnSlotFlagValid = 1u << 0;

enum class IftTargetKind : uint8_t { Unknown = 0, BoundingBox = 1, Triangle = 2, Curve = 3 };

struct IftTargetSig {
    IftTargetKind kind = IftTargetKind::Unknown;
    std::vector<std::string> arg_tags;
    std::vector<uint32_t> arg_buffer_slots;
    int32_t ret_accept_field = -1;
    int32_t ret_distance_field = -1;
};

IftTargetSig inspect_ift_target_sig(const AirModule &tm, const AirFunction &tf) {
    IftTargetSig sig;
    auto get_md = [&](uint32_t id) -> const AirMetadata * {
        return (id > 0u && id < tm.metadata.size()) ? &tm.metadata[id] : nullptr;
    };
    auto md_str = [&](uint32_t id, std::string &out) -> bool {
        const AirMetadata *m = get_md(id);
        if (!m || m->kind != MdKind::String) return false;
        out = m->str;
        return true;
    };
    auto md_uint = [&](uint32_t id, uint32_t &out) -> bool {
        const AirMetadata *m = get_md(id);
        if (!m || m->kind != MdKind::Value) return false;
        const AirConstant *c = tm.lookup_constant(nullptr, m->val_id);
        if (!c) return false;
        if (c->kind == ValueKind::ConstInt) {
            out = static_cast<uint32_t>(c->int_val);
            return true;
        }
        if (c->kind == ValueKind::ConstNull) {
            out = 0u;
            return true;
        }
        return false;
    };
    if (auto nit = tm.named_metadata.find("air.intersection");
        nit != tm.named_metadata.end()) {
        for (uint32_t mid : nit->second) {
            const AirMetadata *en = get_md(mid);
            if (!en || en->kind != MdKind::Node || en->operands.empty()) continue;
            const AirMetadata *fn_md = get_md(en->operands[0]);
            if (!fn_md || fn_md->kind != MdKind::Value || fn_md->val_id != tf.value_id) continue;
            if (en->operands.size() >= 2u) {
                const AirMetadata *outs_md = get_md(en->operands[1]);
                if (outs_md && outs_md->kind == MdKind::Node) {
                    for (size_t oi = 0; oi < outs_md->operands.size(); ++oi) {
                        const AirMetadata *on = get_md(outs_md->operands[oi]);
                        if (!on || on->kind != MdKind::Node || on->operands.empty()) continue;
                        uint32_t fidx = static_cast<uint32_t>(oi);
                        size_t start_op = 0u;
                        if (md_uint(on->operands[0], fidx)) {
                            start_op = 1u;
                        }
                        for (size_t k = start_op; k < on->operands.size(); ++k) {
                            std::string s;
                            if (!md_str(on->operands[k], s)) continue;
                            if (s == "air.accept_intersection" || s == "air.accept") {
                                sig.ret_accept_field = static_cast<int32_t>(fidx);
                            } else if (s == "air.distance") {
                                sig.ret_distance_field = static_cast<int32_t>(fidx);
                            }
                        }
                    }
                }
            }
            if (en->operands.size() >= 3u) {
                const AirMetadata *args_md = get_md(en->operands[2]);
                if (args_md && args_md->kind == MdKind::Node) {
                    sig.arg_tags.assign(tf.arg_value_ids.size(), std::string{});
                    sig.arg_buffer_slots.assign(tf.arg_value_ids.size(), UINT32_MAX);
                    for (uint32_t aid : args_md->operands) {
                        const AirMetadata *an = get_md(aid);
                        if (!an || an->kind != MdKind::Node || an->operands.empty()) continue;
                        uint32_t aidx = 0u;
                        (void)md_uint(an->operands[0], aidx);
                        if (aidx >= sig.arg_tags.size()) continue;
                        for (size_t oi = 1; oi < an->operands.size(); ++oi) {
                            std::string s;
                            if (!md_str(an->operands[oi], s)) continue;
                            if (s == "air.origin" || s == "air.direction" ||
                                s == "air.world_space_origin" || s == "air.world_space_direction" ||
                                s == "air.min_distance" || s == "air.max_distance" ||
                                s == "air.distance" || s == "air.time" ||
                                s == "air.barycentric_coord" || s == "air.curve_parameter" ||
                                s == "air.primitive_id" || s == "air.geometry_id" ||
                                s == "air.instance_id" || s == "air.user_instance_id" ||
                                s == "air.front_facing") {
                                sig.arg_tags[aidx] = s;
                                break;
                            }
                            if (s == "air.buffer") {
                                sig.arg_tags[aidx] = s;
                            } else if (s == "air.location_index" && oi + 1 < an->operands.size()) {
                                uint32_t slot = UINT32_MAX;
                                if (md_uint(an->operands[oi + 1], slot)) {
                                    sig.arg_buffer_slots[aidx] = slot;
                                    ++oi;
                                }
                            }
                        }
                    }
                }
            }
            for (size_t oi = 3; oi < en->operands.size(); ++oi) {
                const AirMetadata *ext = get_md(en->operands[oi]);
                if (!ext) continue;
                auto apply_kind_tag = [&](const std::string &ts) {
                    if (ts == "bounding_box" || ts == "air.bounding_box") {
                        sig.kind = IftTargetKind::BoundingBox;
                    } else if (ts == "curve" || ts == "air.curve") {
                        sig.kind = IftTargetKind::Curve;
                    } else if ((ts == "triangle" || ts == "air.triangle") &&
                               sig.kind == IftTargetKind::Unknown) {
                        sig.kind = IftTargetKind::Triangle;
                    }
                };
                if (ext->kind == MdKind::String) {
                    apply_kind_tag(ext->str);
                    continue;
                }
                if (ext->kind != MdKind::Node || ext->operands.empty()) continue;
                std::string tag;
                if (!md_str(ext->operands[0], tag) || tag != "air.intersection_tags") continue;
                for (size_t ti = 1; ti < ext->operands.size(); ++ti) {
                    std::string ts;
                    if (!md_str(ext->operands[ti], ts)) continue;
                    apply_kind_tag(ts);
                }
            }
            break;
        }
    }

    /* Apple macOS 26.7 metalfe omits !air.intersection metadata on linked intersection
     * functions in some bitcode units (e.g. aabb_sphere, curve_accept_upper_half).
     * Keep !air.intersection primary; when absent, fall back deterministically only on
     * exact canonical Metal intersection function AIR signatures (fail closed otherwise). */
    if (sig.kind == IftTargetKind::Unknown && tf.func_type_id < tm.types.size() &&
        tm.types[tf.func_type_id].kind == TypeKind::Function) {
        const AirType &ft = tm.types[tf.func_type_id];
        const uint32_t ret_tid = ft.elem_type;
        const auto &params = tf.arg_type_ids.empty() ? ft.fields : tf.arg_type_ids;
        auto is_f32 = [&](uint32_t tid) -> bool {
            return tid < tm.types.size() && tm.types[tid].kind == TypeKind::Float;
        };
        auto is_i1 = [&](uint32_t tid) -> bool {
            return tid < tm.types.size() && tm.types[tid].kind == TypeKind::Integer &&
                   tm.types[tid].bit_width == 1u;
        };
        auto is_vec_f32 = [&](uint32_t tid, uint32_t n) -> bool {
            return tid < tm.types.size() && tm.types[tid].kind == TypeKind::Vector &&
                   tm.types[tid].count == n && is_f32(tm.types[tid].elem_type);
        };
        auto is_i1_ret = [&](uint32_t tid) -> bool {
            if (is_i1(tid)) return true;
            return tid < tm.types.size() && tm.types[tid].kind == TypeKind::Struct &&
                   tm.types[tid].fields.size() == 1u && is_i1(tm.types[tid].fields[0]);
        };
        auto match_bbox_ret = [&](uint32_t tid, int32_t &out_acc, int32_t &out_dist) -> bool {
            if (tid >= tm.types.size() || tm.types[tid].kind != TypeKind::Struct) return false;
            const auto &fs = tm.types[tid].fields;
            if (fs.size() == 2u) {
                if (is_i1(fs[0]) && is_f32(fs[1])) { out_acc = 0; out_dist = 1; return true; }
                if (is_f32(fs[0]) && is_i1(fs[1])) { out_acc = 1; out_dist = 0; return true; }
            } else if (fs.size() == 3u) {
                if (is_i1(fs[0]) && is_i1(fs[1]) && is_f32(fs[2])) {
                    out_acc = 0; out_dist = 2; return true;
                }
                if (is_f32(fs[0]) && is_i1(fs[1]) && is_i1(fs[2])) {
                    out_acc = 1; out_dist = 0; return true;
                }
            }
            return false;
        };

        int32_t acc_f = -1, dist_f = -1;
        if (params.size() == 4u && is_vec_f32(params[0], 3u) && is_vec_f32(params[1], 3u) &&
            is_f32(params[2]) && is_f32(params[3]) && match_bbox_ret(ret_tid, acc_f, dist_f)) {
            sig.kind = IftTargetKind::BoundingBox;
            sig.arg_tags = {"air.origin", "air.direction", "air.min_distance", "air.max_distance"};
            sig.arg_buffer_slots.assign(4u, UINT32_MAX);
            sig.ret_accept_field = acc_f;
            sig.ret_distance_field = dist_f;
        } else if (params.size() == 1u && is_f32(params[0]) && is_i1_ret(ret_tid)) {
            sig.kind = IftTargetKind::Curve;
            sig.arg_tags = {"air.curve_parameter"};
            sig.arg_buffer_slots.assign(1u, UINT32_MAX);
        } else if (params.size() == 2u && is_f32(params[0]) && is_vec_f32(params[1], 2u) &&
                   is_i1_ret(ret_tid)) {
            sig.kind = IftTargetKind::Triangle;
            sig.arg_tags = {"air.distance", "air.barycentric_coord"};
            sig.arg_buffer_slots.assign(2u, UINT32_MAX);
        } else if (params.size() == 1u && is_vec_f32(params[0], 2u) && is_i1_ret(ret_tid)) {
            sig.kind = IftTargetKind::Triangle;
            sig.arg_tags = {"air.barycentric_coord"};
            sig.arg_buffer_slots.assign(1u, UINT32_MAX);
        } else if (params.empty() && is_i1_ret(ret_tid)) {
            sig.kind = IftTargetKind::Triangle;
            sig.arg_tags.clear();
            sig.arg_buffer_slots.clear();
        }
    }
    return sig;
}

bool ends_with(const std::string &s, const char *suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

} // namespace

bool AirToNirLowerer::validate_rt_options() {
    if (opts_.rt_max_instancing_levels == 0u ||
        opts_.rt_max_instancing_levels > kGmNativeRtMaxMlasDepth) {
        return fail(GM_AIR_ERR_INVALID_ARGUMENT,
                    "rt_max_instancing_levels must be in [1, 4]");
    }
    if (opts_.rt_ift_inline_max == 0u ||
        opts_.rt_ift_inline_max > kGmNativeRtIftMaxInlineThreshold) {
        return fail(GM_AIR_ERR_INVALID_ARGUMENT,
                    "rt_ift_inline_max must be in [1, 8]");
    }
    for (const auto &[loc, cnt] : opts_.ift_slot_counts) {
        if (cnt > kGmNativeRtFnMaxTableSlots) {
            return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                        "IFT slot count exceeds 65536 at location " + std::to_string(loc));
        }
    }
    for (const auto &[loc, cnt] : opts_.vft_slot_counts) {
        if (cnt > kGmNativeRtFnMaxTableSlots) {
            return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                        "VFT slot count exceeds 65536 at location " + std::to_string(loc));
        }
    }
    if (opts_.rt_enable_sidecar_curves_motion && opts_.rt_sidecar_slot >= kGmStageTableSlot) {
        return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                    "rt_sidecar_slot exceeds Stage Table direct buffer slots (0..30)");
    }
    return true;
}

nir_def *AirToNirLowerer::load_stage_table_slot_va(uint32_t slot) {
    uses_buffer_va_table_ = true;
    meta_.uses_stage_table = true;
    nir_def *tbl = make_bindless_handle(stage_desc_set(), kGmStageTableSlot);
    struct _nir_load_ubo_indices idx{};
    idx.align_mul = 8u;
    idx.align_offset = 0u;
    idx.range_base = 0u;
    idx.range = kGmStageTableTotalBytes;
    nir_def *va_pair = _nir_build_load_ubo(
        &b_, 2, 32, tbl,
        nir_imm_int(&b_, static_cast<int>(kGmStageTableBufVaBase + slot * 8u)), idx);
    return nir_pack_64_2x32(&b_, va_pair);
}

nir_def *AirToNirLowerer::load_vft_remap_target_id(uint32_t loc, nir_def *slot_idx) {
    nir_def *vft_va = load_stage_table_slot_va(loc);
    nir_variable *tid_var =
        nir_local_variable_create(b_.impl, glsl_uint_type(), "vft_remap_tid");
    nir_store_var(&b_, tid_var, nir_imm_int(&b_, static_cast<int>(kGmNativeVftEmptySlot)), 1);
    const auto acc = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE);
    nir_def *va_ok = nir_ine_imm(&b_, vft_va, 0);
    nir_if *if_va = nir_push_if(&b_, va_ok);
    {
        nir_def *cnt = nir_load_global(&b_, 1, 32, vft_va, .access = acc, .align_mul = 4u);
        nir_def *magic = nir_load_global(
            &b_, 1, 32, nir_iadd_imm(&b_, vft_va, 4), .access = acc, .align_mul = 4u);
        nir_def *in_b = nir_iand(
            &b_, nir_ieq_imm(&b_, magic, static_cast<int>(kGmNativeVftRemapMagic)),
            nir_ult(&b_, slot_idx, cnt));
        nir_if *if_b = nir_push_if(&b_, in_b);
        {
            nir_def *off = nir_iadd_imm(
                &b_, nir_u2u64(&b_, nir_imul_imm(&b_, slot_idx, 4u)),
                static_cast<int64_t>(kGmNativeVftRemapHeaderBytes));
            nir_def *tid = nir_load_global(
                &b_, 1, 32, nir_iadd(&b_, vft_va, off), .access = acc, .align_mul = 4u);
            nir_store_var(&b_, tid_var, tid, 1);
        }
        nir_pop_if(&b_, if_b);
    }
    nir_pop_if(&b_, if_va);
    return nir_load_var(&b_, tid_var);
}

nir_def *AirToNirLowerer::load_vft_table_private_buf_va(uint32_t table_loc, uint32_t buf_slot) {
    nir_def *fallback_va = load_stage_table_slot_va(buf_slot);
    if (buf_slot >= kGmNativeVftMaxBufferSlots) {
        return fallback_va;
    }
    nir_def *table_va = load_stage_table_slot_va(table_loc);
    nir_variable *va_var =
        nir_local_variable_create(b_.impl, glsl_uint64_t_type(), "vft_priv_buf_va");
    nir_store_var(&b_, va_var, fallback_va, 1);
    const auto acc = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE);

    nir_if *if_va = nir_push_if(&b_, nir_ine_imm(&b_, table_va, 0));
    {
        nir_def *entry_cnt = nir_load_global(&b_, 1, 32, table_va, .access = acc, .align_mul = 4u);
        nir_def *magic = nir_load_global(
            &b_, 1, 32, nir_iadd_imm(&b_, table_va, 4), .access = acc, .align_mul = 4u);
        nir_def *buf_off = nir_load_global(
            &b_, 1, 32, nir_iadd_imm(&b_, table_va, static_cast<int64_t>(kGmNativeVftBufTableOffsetField)),
            .access = acc, .align_mul = 4u);
        nir_def *buf_cnt = nir_load_global(
            &b_, 1, 32, nir_iadd_imm(&b_, table_va, static_cast<int64_t>(kGmNativeVftBufSlotCountField)),
            .access = acc, .align_mul = 4u);

        nir_def *min_off64 = nir_iadd_imm(
            &b_, nir_imul_imm(&b_, nir_u2u64(&b_, entry_cnt), 4),
            static_cast<int64_t>(kGmNativeVftRemapHeaderBytes));
        nir_def *buf_off64 = nir_u2u64(&b_, buf_off);
        nir_def *slot_off64 = nir_iadd_imm(&b_, buf_off64, static_cast<int64_t>(buf_slot) * 8);
        nir_def *max_off64 = nir_isub(&b_, nir_imm_int64(&b_, ~0ull), table_va);

        nir_def *hdr_ok = nir_iand(
            &b_,
            nir_iand(&b_, nir_ieq_imm(&b_, magic, static_cast<int>(kGmNativeVftRemapMagic)),
                     nir_ine_imm(&b_, buf_off, 0)),
            nir_iand(&b_, nir_ieq_imm(&b_, nir_iand_imm(&b_, buf_off, 7), 0),
                     nir_iand(&b_, nir_uge(&b_, buf_off64, min_off64),
                              nir_iand(&b_, nir_uge(&b_, nir_imm_int(&b_, static_cast<int>(kGmNativeVftMaxBufferSlots)), buf_cnt),
                                       nir_ult(&b_, nir_imm_int(&b_, static_cast<int>(buf_slot)), buf_cnt)))));
        nir_def *bounds_ok = nir_iand(&b_, hdr_ok,
                                      nir_iand(&b_, nir_uge(&b_, max_off64, slot_off64),
                                               nir_uge(&b_, nir_imm_int64(&b_, ~0ull - 8ull),
                                                       nir_iadd(&b_, table_va, slot_off64))));
        nir_if *if_ok = nir_push_if(&b_, bounds_ok);
        {
            nir_def *pair = nir_load_global(&b_, 2, 32, nir_iadd(&b_, table_va, slot_off64),
                                            .access = acc, .align_mul = 8u);
            nir_def *priv_va = nir_pack_64_2x32(&b_, pair);
            nir_def *chosen = nir_bcsel(&b_, nir_ine_imm(&b_, priv_va, 0), priv_va, fallback_va);
            nir_store_var(&b_, va_var, chosen, 1);
        }
        nir_pop_if(&b_, if_ok);
    }
    nir_pop_if(&b_, if_va);
    return nir_load_var(&b_, va_var);
}

bool AirToNirLowerer::bind_rt_arg(const AirArgMeta &arg, uint32_t tid, AirVal &av) {
    (void)tid;
    if (arg.location_index >= kGmStageTableSlot) {
        return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                    "RT resource binding index exceeds Stage Table direct buffer slots (0..30)");
    }
    if (arg.kind == AirArgKind::AccelerationStructure) {
        av.is_ptr = true;
        av.ptr.kind = PtrKind::AccelStruct;
        av.ptr.metal_index = arg.location_index;
        av.ptr.desc_slot = arg.location_index;
        av.ptr.access = GM_AIR_ACCESS_READ;
        av.ptr.address_space = 1u;
        av.ptr.byte_offset = nir_imm_int(&b_, 0);
        mark_compact_slot_used(arg.location_index);
        record_binding(GM_AIR_BIND_ACCEL_STRUCT, arg, arg.location_index);
        meta_.uses_rt = true;
        return true;
    }
    if (arg.kind == AirArgKind::IntersectionFunctionTable) {
        av.is_ptr = true;
        av.ptr.kind = PtrKind::IntersectionFuncTable;
        av.ptr.metal_index = arg.location_index;
        av.ptr.vft_location = arg.location_index;
        av.ptr.desc_slot = arg.location_index;
        av.ptr.rt_is_ift = true;
        av.ptr.byte_offset = nir_imm_int(&b_, 0);
        auto sc_it = opts_.ift_slot_counts.find(arg.location_index);
        if (sc_it != opts_.ift_slot_counts.end()) {
            av.ptr.rt_table_slot_count = sc_it->second;
        } else if (auto tb_it = opts_.intersection_function_tables.find(arg.location_index);
                   tb_it != opts_.intersection_function_tables.end()) {
            av.ptr.rt_table_slot_count = static_cast<uint32_t>(tb_it->second.size());
        }
        mark_compact_slot_used(arg.location_index);
        record_binding(GM_AIR_BIND_INTERSECTION_FN_TABLE, arg, arg.location_index);
        meta_.uses_rt = true;
        meta_.rt_uses_ift = true;
        return true;
    }
    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unexpected RT argument kind");
}

bool AirToNirLowerer::lower_rt_indirect_fn_call(const PointerRef &fp,
                                                const AirInst &inst,
                                                const std::vector<AirVal> &cargs,
                                                AirVal &out_ret) {
    const bool is_ift = fp.rt_is_ift;
    const uint32_t loc = fp.vft_location;
    meta_.uses_rt |= is_ift;
    if (is_ift) meta_.rt_uses_ift = true;
    else meta_.rt_uses_vft = true;

    const auto &linked_map = is_ift ? opts_.intersection_function_tables
                                    : opts_.visible_function_tables;
    const auto &slot_map = is_ift ? opts_.ift_slot_counts : opts_.vft_slot_counts;
    const bool force_indirect = is_ift ? opts_.rt_force_indirect_ift : opts_.rt_force_indirect_vft;

    auto linked_it = linked_map.find(loc);
    const uint32_t linked_cnt =
        (linked_it != linked_map.end()) ? static_cast<uint32_t>(linked_it->second.size()) : 0u;
    uint32_t slot_count = fp.rt_table_slot_count;
    if (auto sc_it = slot_map.find(loc); sc_it != slot_map.end()) {
        slot_count = sc_it->second;
    }
    if (slot_count == 0u) {
        slot_count = linked_cnt;
    }

    if (slot_count == 0u) {
        return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                    std::string(is_ift ? "unbound intersection_function_table"
                                       : "unbound visible_function_table") +
                        " at location_index=" + std::to_string(loc));
    }
    if (slot_count > kGmNativeRtFnMaxTableSlots) {
        return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                    "RT function table slot_count exceeds 65536");
    }

    nir_def *idx_def = fp.vft_index ? as_u32(fp.vft_index) : nir_imm_int(&b_, 0);

    // Strategy A: Small table (<= rt_ift_inline_max) with linked AIR definitions -> inline switch
    const bool can_inline =
        !force_indirect && linked_cnt > 0u && slot_count <= opts_.rt_ift_inline_max &&
        linked_cnt == slot_count;
    if (can_inline) {
        const auto &table = linked_it->second;
        struct Target {
            const AirModule *mod = nullptr;
            const AirFunction *fn = nullptr;
            const std::unordered_map<uint32_t, GmAirFuncConstBinding> *fcs = nullptr;
            bool is_empty = false;
        };
        std::vector<Target> targets;
        targets.reserve(table.size());
        for (size_t ti = 0; ti < table.size(); ++ti) {
            if (table[ti].is_empty_slot) {
                targets.push_back(Target{nullptr, nullptr, nullptr, true});
                continue;
            }
            const AirModule *tm = table[ti].module.get();
            const AirFunction *tf = tm ? tm->find_function_by_name(table[ti].entry_name) : nullptr;
            if (!tm || !tf || tf->is_declaration) {
                return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                            "inline RT function table[" + std::to_string(loc) + "][" +
                                std::to_string(ti) + "] missing definition: " + table[ti].entry_name);
            }
            targets.push_back(Target{tm, tf, &table[ti].func_constants, false});
        }

        const bool use_remap =
            is_ift ? opts_.rt_ift_use_remap_table : opts_.rt_vft_use_remap_table;
        if (use_remap) {
            if (loc >= kGmStageTableSlot) {
                return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                            std::string(is_ift ? "IFT" : "VFT") +
                                " location_index exceeds Stage Table direct buffer slots (0..30)");
            }
            idx_def = load_vft_remap_target_id(loc, idx_def);
        }

        uint64_t const_idx = 0;
        if (!use_remap &&
            (targets.size() == 1u ||
             (eval_const_u64(idx_def, const_idx) && const_idx < targets.size()))) {
            const size_t pick = (targets.size() == 1u) ? 0u : static_cast<size_t>(const_idx);
            if (targets[pick].is_empty) {
                out_ret = make_zero_val(inst.type_id);
                return true;
            }
            return inline_call_target(*targets[pick].mod, *targets[pick].fn, cargs,
                                      inst.type_id, out_ret, targets[pick].fcs);
        }

        SpillSlot ret_slot;
        const bool has_ret = (inst.value_id != 0) &&
                             create_spill_slot(inst.type_id, is_ift ? "ift_ret" : "vft_ret", ret_slot);
        if (has_ret && ret_slot.var) {
            AirVal z = make_zero_val(inst.type_id);
            if (z.ssa) {
                nir_store_var(&b_, ret_slot.var, z.ssa, (1u << z.ssa->num_components) - 1u);
            }
        }
        std::vector<nir_if *> opened;
        for (size_t ti = 0; ti < targets.size(); ++ti) {
            nir_if *nif = nir_push_if(&b_, nir_ieq_imm(&b_, idx_def, static_cast<int>(ti)));
            opened.push_back(nif);
            AirVal sub_ret;
            if (targets[ti].is_empty) {
                sub_ret = make_zero_val(inst.type_id);
            } else if (!inline_call_target(*targets[ti].mod, *targets[ti].fn, cargs,
                                           inst.type_id, sub_ret, targets[ti].fcs)) {
                return false;
            }
            if (has_ret && ret_slot.var && sub_ret.ssa) {
                nir_store_var(&b_, ret_slot.var, sub_ret.ssa,
                              (1u << sub_ret.ssa->num_components) - 1u);
            }
            nir_push_else(&b_, nif);
        }
        for (auto it = opened.rbegin(); it != opened.rend(); ++it) {
            nir_pop_if(&b_, *it);
        }
        if (has_ret && ret_slot.var) {
            out_ret = AirVal{};
            out_ret.type_id = inst.type_id;
            out_ret.ssa = nir_load_var(&b_, ret_slot.var);
        } else {
            out_ret = make_zero_val(inst.type_id);
        }
        return true;
    }

    // Strategy B: Large/dynamic table (> threshold or forced) -> ACO native indirect call
    // Reads 64B NativeRtFnTableGpuEntry from Stage Table slot with strict bounds clamp
    // and 256B aligned canonical VA guard; zero Vulkan SBT.
    if (is_ift) meta_.rt_uses_indirect_ift = true;
    else meta_.rt_uses_indirect_vft = true;

    nir_def *table_va = load_stage_table_slot_va(loc);
    nir_def *in_bounds = nir_ult_imm(&b_, idx_def, slot_count);
    nir_def *clamped_idx = nir_umin(&b_, idx_def, nir_imm_int(&b_, static_cast<int>(slot_count - 1u)));
    nir_def *entry_off = nir_u2u64(&b_, nir_imul_imm(&b_, clamped_idx, kGmNativeRtFnTableEntryBytes));
    nir_def *entry_va = nir_iadd(&b_, table_va, entry_off);

    const auto tbl_access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE);
    nir_def *code_va_pair = nir_load_global(
        &b_, 2, 32, nir_iadd_imm(&b_, entry_va, kRtFnEntryOffsetCodeVa),
        .access = tbl_access, .align_mul = 8u);
    nir_def *code_va = nir_pack_64_2x32(&b_, code_va_pair);
    nir_def *arg_buf_pair = nir_load_global(
        &b_, 2, 32, nir_iadd_imm(&b_, entry_va, kRtFnEntryOffsetArgBufVa),
        .access = tbl_access, .align_mul = 8u);
    nir_def *arg_buf_va = nir_pack_64_2x32(&b_, arg_buf_pair);
    nir_def *slot_flags = nir_load_global(
        &b_, 1, 32, nir_iadd_imm(&b_, entry_va, kRtFnEntryOffsetSlotFlags),
        .access = tbl_access, .align_mul = 4u);

    // Fail-closed GPU guard: in-bounds, valid slot flag, non-null, 256B aligned, canonical 48-bit VA
    nir_def *code_lo = nir_channel(&b_, code_va_pair, 0);
    nir_def *code_hi = nir_channel(&b_, code_va_pair, 1);
    nir_def *non_null = nir_ine_imm(&b_, nir_ior(&b_, code_lo, code_hi), 0);
    nir_def *aligned_256 = nir_ieq_imm(&b_, nir_iand_imm(&b_, code_lo, 0xFFu), 0);
    nir_def *canonical_48 = nir_ieq_imm(&b_, nir_ushr_imm(&b_, code_hi, 16), 0);
    nir_def *slot_valid = nir_ine_imm(&b_, nir_iand_imm(&b_, slot_flags, kRtFnSlotFlagValid), 0);
    nir_def *can_call = nir_iand(&b_, in_bounds,
                                 nir_iand(&b_, nir_iand(&b_, non_null, aligned_256),
                                          nir_iand(&b_, canonical_48, slot_valid)));

    // Collect scalar/vector SSA payload arguments
    std::vector<nir_def *> call_args;
    call_args.push_back(arg_buf_va);
    call_args.push_back(clamped_idx);
    for (const auto &ca : cargs) {
        if (ca.ssa) {
            nir_def *v = ca.ssa;
            if (v->bit_size == 1u) v = nir_b2i32(&b_, v);
            call_args.push_back(v);
        }
    }

    // Determine return shape
    uint32_t ret_nc = 0u, ret_bs = 32u;
    bool ret_fp = false;
    const bool has_ret = (inst.value_id != 0 && inst.type_id < cur_mod_->types.size() &&
                          cur_mod_->types[inst.type_id].kind != TypeKind::Void);
    if (has_ret) {
        get_vec_info(inst.type_id, ret_nc, ret_bs, ret_fp);
        if (ret_nc == 0u || ret_nc > 4u) ret_nc = 1u;
        if (ret_bs == 1u) ret_bs = 32u;
    }

    const uint32_t call_idx = rt_indirect_call_counter_++;
    const std::string callee_name =
        std::string(is_ift ? "__gm_aco_ift_callee_" : "__gm_aco_vft_callee_") +
        std::to_string(loc) + "_" + std::to_string(call_idx);
    nir_function *callee = nir_function_create(b_.shader, callee_name.c_str());
    callee->is_exported = true;
    callee->is_entrypoint = false;
    callee->driver_attributes =
        static_cast<uint32_t>(is_ift ? ACO_NIR_CALL_ABI_TRAVERSAL : ACO_NIR_CALL_ABI_RT_RECURSIVE) |
        ACO_NIR_FUNCTION_ATTRIB_DIVERGENT_CALL;

    const unsigned num_params =
        ACO_NIR_CALL_SYSTEM_ARG_COUNT + static_cast<unsigned>(call_args.size()) + (has_ret ? 1u : 0u);
    callee->num_params = num_params;
    callee->params = static_cast<nir_parameter *>(
        rzalloc_array_size(b_.shader, num_params, sizeof(nir_parameter)));

    callee->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC].num_components = 1;
    callee->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC].bit_size = 64;
    callee->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC].driver_attributes =
        ACO_NIR_PARAM_ATTRIB_DISCARDABLE;

    callee->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].num_components = 1;
    callee->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].bit_size = 64;
    callee->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].is_uniform = true;
    callee->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC].driver_attributes =
        ACO_NIR_PARAM_ATTRIB_DISCARDABLE;

    for (size_t i = 0; i < call_args.size(); ++i) {
        const unsigned pi = ACO_NIR_CALL_SYSTEM_ARG_COUNT + static_cast<unsigned>(i);
        callee->params[pi].num_components = call_args[i]->num_components;
        callee->params[pi].bit_size = call_args[i]->bit_size;
    }
    const unsigned ret_param_idx =
        ACO_NIR_CALL_SYSTEM_ARG_COUNT + static_cast<unsigned>(call_args.size());
    if (has_ret) {
        callee->params[ret_param_idx].num_components = static_cast<uint8_t>(ret_nc);
        callee->params[ret_param_idx].bit_size = static_cast<uint8_t>(ret_bs);
        callee->params[ret_param_idx].is_return = true;
    }

    nir_def *zero_ret = has_ret ? nir_imm_zero(&b_, ret_nc, ret_bs) : nullptr;
    nir_def *called_ret = zero_ret;
    nir_def *masked_pc = nir_bcsel(&b_, can_call, code_va, nir_imm_int64(&b_, 0));
    nir_def *any_valid = nir_vote_any(&b_, 1, can_call);

    nir_if *call_if = nir_push_if(&b_, any_valid);
    {
        nir_def *lane = nir_load_subgroup_invocation(&b_);
        nir_def *cand_lane = nir_bcsel(&b_, can_call, lane, nir_imm_int(&b_, 0x7FFFFFFF));
        nir_def *first_valid = nir_reduce(&b_, cand_lane, .reduction_op = nir_op_umin);
        nir_def *uniform_pc = nir_read_invocation(&b_, masked_pc, first_valid);
        nir_call_instr *call = nir_call_instr_create(b_.shader, callee);
        call->indirect_callee = nir_src_for_ssa(masked_pc);
        call->params[ACO_NIR_CALL_SYSTEM_ARG_DIVERGENT_PC] = nir_src_for_ssa(masked_pc);
        call->params[ACO_NIR_CALL_SYSTEM_ARG_UNIFORM_PC] = nir_src_for_ssa(uniform_pc);
        for (size_t i = 0; i < call_args.size(); ++i) {
            call->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + i] = nir_src_for_ssa(call_args[i]);
        }
        if (has_ret) {
            call->params[ret_param_idx] = nir_src_for_ssa(zero_ret);
        }
        nir_builder_instr_insert(&b_, &call->instr);
        if (has_ret) {
            called_ret = nir_load_return_param_amd(&b_, ret_nc, ret_bs,
                                                   .call_idx = call_idx,
                                                   .param_idx = ret_param_idx);
        }
    }
    nir_pop_if(&b_, call_if);

    if (has_ret) {
        nir_def *phi_ret = nir_if_phi(&b_, called_ret, zero_ret);
        nir_def *final_ret = nir_bcsel(&b_, can_call, phi_ret, zero_ret);
        if (cur_mod_->types[inst.type_id].kind == TypeKind::Integer &&
            cur_mod_->types[inst.type_id].bit_width == 1u) {
            final_ret = nir_ine_imm(&b_, final_ret, 0);
        }
        out_ret = AirVal{};
        out_ret.type_id = inst.type_id;
        out_ret.ssa = final_ret;
    } else {
        out_ret = make_zero_val(inst.type_id);
    }
    return true;
}

bool AirToNirLowerer::lower_rt_intrinsic(const std::string &name,
                                         const std::string &op,
                                         const AirInst &inst,
                                         const std::vector<AirVal> &args,
                                         AirVal &out,
                                         bool &handled) {
    handled = false;
    const bool is_rt_op =
        starts_with(op, "air.ray_") || starts_with(op, "air.intersector_") ||
        starts_with(op, "air.intersect_") || starts_with(op, "air.intersect.") ||
        (starts_with(op, "air.") && op.find("_intersection_query") != std::string::npos) ||
        starts_with(op, "air.acceleration_structure_") ||
        starts_with(op, "air.intersection_function_table_") ||
        starts_with(op, "air.visible_function_table_") ||
        op == "air.get_function_pointer_intersection_function_table" ||
        op == "air.get_null_intersection_function_table";
    if (!is_rt_op) return true;

    handled = true;
    meta_.uses_rt = true;

    auto resolve_accel_va = [&](const AirVal &av) -> nir_def * {
        if (av.is_ptr && av.ptr.kind == PtrKind::AccelStruct) {
            if (av.ptr.global_va) return av.ptr.global_va;
            return load_stage_table_slot_va(av.ptr.metal_index);
        }
        if (av.is_ptr && av.ptr.kind == PtrKind::GlobalAddr && av.ptr.global_va) {
            return av.ptr.global_va;
        }
        if (av.ssa && av.ssa->bit_size == 64u && av.ssa->num_components == 1u) {
            return av.ssa;
        }
        return nullptr;
    };

    auto resolve_rq_deref = [&](const AirVal &av) -> nir_deref_instr * {
        if (!av.is_ptr || av.ptr.kind != PtrKind::RayQuery || !av.ptr.rq_var) return nullptr;
        return nir_build_deref_var(&b_, av.ptr.rq_var);
    };

    auto make_new_rq = [&](const char *tag) -> PointerRef {
        const uint32_t qid = meta_.ray_query_count++;
        b_.shader->info.ray_queries = static_cast<uint8_t>(
            std::min<uint32_t>(255u, static_cast<uint32_t>(b_.shader->info.ray_queries) + 1u));
        std::string vname = std::string("gm_rq_") + tag + "_" + std::to_string(qid);
        nir_variable *rq_var =
            nir_variable_create(b_.shader, nir_var_shader_temp, glsl_uint_type(), vname.c_str());
        rq_var->data.ray_query = true;

        std::string mt_name = vname + "_motion_time";
        nir_variable *mt_var =
            nir_variable_create(b_.shader, nir_var_shader_temp, glsl_float_type(), mt_name.c_str());
        nir_store_var(&b_, mt_var, nir_imm_float(&b_, 0.0f), 1);

        std::string cp_name = vname + "_curve_param";
        nir_variable *cp_var =
            nir_variable_create(b_.shader, nir_var_shader_temp, glsl_float_type(), cp_name.c_str());
        nir_store_var(&b_, cp_var, nir_imm_float(&b_, 0.0f), 1);

        std::string cseg_name = vname + "_curve_seg_id";
        nir_variable *cseg_var =
            nir_variable_create(b_.shader, nir_var_shader_temp, glsl_uint_type(), cseg_name.c_str());
        nir_store_var(&b_, cseg_var, nir_imm_int(&b_, 0), 1);

        std::string mb_name = vname + "_motion_bary";
        nir_variable *mb_var =
            nir_variable_create(b_.shader, nir_var_shader_temp, glsl_vec2_type(), mb_name.c_str());
        nir_store_var(&b_, mb_var, nir_imm_vec2(&b_, 0.0f, 0.0f), 3);

        std::string mff_name = vname + "_motion_ff";
        nir_variable *mff_var =
            nir_variable_create(b_.shader, nir_var_shader_temp, glsl_bool_type(), mff_name.c_str());
        nir_store_var(&b_, mff_var, nir_imm_false(&b_), 1);

        std::string mtri_name = vname + "_motion_is_tri";
        nir_variable *mtri_var =
            nir_variable_create(b_.shader, nir_var_shader_temp, glsl_bool_type(), mtri_name.c_str());
        nir_store_var(&b_, mtri_var, nir_imm_false(&b_), 1);

        std::string wd_name = vname + "_winding_ccw";
        nir_variable *wd_var =
            nir_variable_create(b_.shader, nir_var_shader_temp, glsl_bool_type(), wd_name.c_str());
        nir_store_var(&b_, wd_var, nir_imm_false(&b_), 1);

        PointerRef ref;
        ref.kind = PtrKind::RayQuery;
        ref.rq_var = rq_var;
        ref.rq_motion_time_var = mt_var;
        ref.rq_curve_param_var = cp_var;
        ref.rq_curve_seg_id_var = cseg_var;
        ref.rq_motion_bary_var = mb_var;
        ref.rq_motion_front_face_var = mff_var;
        ref.rq_motion_is_tri_var = mtri_var;
        ref.rq_winding_ccw_var = wd_var;
        ref.byte_offset = nir_imm_int(&b_, 0);
        return ref;
    };

    if (op == "air.get_null_intersection_function_table") {
        out.is_ptr = true;
        out.ptr.kind = PtrKind::GlobalAddr;
        out.ptr.global_va = nir_imm_int64(&b_, 0);
        out.ptr.byte_offset = nir_imm_int(&b_, 0);
        return true;
    }

    // 1. Acceleration structure metadata/address queries
    if (starts_with(op, "air.acceleration_structure_")) {
        if (args.empty()) return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing AS argument");
        nir_def *as_va = resolve_accel_va(args[0]);
        if (!as_va) return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid AS handle");
        if (op == "air.acceleration_structure_is_null") {
            out.ssa = cast_sysval_to_type(nir_ieq_imm(&b_, as_va, 0), inst.type_id);
            return true;
        }
        if (op == "air.acceleration_structure_get_va") {
            out.ssa = as_va;
            return true;
        }
        if (op == "air.acceleration_structure_get_bvh_offset" ||
            op == "air.acceleration_structure_get_root_flags") {
            const uint32_t field_off =
                (op == "air.acceleration_structure_get_root_flags") ? 4u : 0u;
            nir_def *zero = nir_imm_int(&b_, 0);
            nir_def *non_null = nir_ine_imm(&b_, as_va, 0);
            nir_if *nif = nir_push_if(&b_, non_null);
            nir_def *loaded = nir_load_global(
                &b_, 1, 32, nir_iadd_imm(&b_, as_va, field_off),
                .access = ACCESS_NON_WRITEABLE, .align_mul = 4u);
            nir_pop_if(&b_, nif);
            nir_def *res = nir_if_phi(&b_, loaded, zero);
            out.ssa = cast_sysval_to_type(res, inst.type_id);
            return true;
        }
        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(raytracing: " + name + ")");
    }

    // 2. IFT / VFT pointer lookup & direct invoke intrinsics
    if (op == "air.get_function_pointer_intersection_function_table" ||
        op == "air.intersection_function_table_get_function_pointer") {
        if (args.size() < 2 || !args[0].is_ptr ||
            args[0].ptr.kind != PtrKind::IntersectionFuncTable || !args[1].ssa) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid IFT operands");
        }
        meta_.rt_uses_ift = true;
        out.is_ptr = true;
        out.ptr.kind = PtrKind::IntersectionFuncPtr;
        out.ptr.vft_location = args[0].ptr.vft_location;
        out.ptr.vft_index = as_u32(args[1].ssa);
        out.ptr.rt_table_slot_count = args[0].ptr.rt_table_slot_count;
        out.ptr.rt_is_ift = true;
        out.ptr.byte_offset = out.ptr.vft_index;
        return true;
    }
    if (op == "air.visible_function_table_get_function_pointer") {
        if (args.size() < 2 || !args[0].is_ptr ||
            args[0].ptr.kind != PtrKind::VisibleFuncTable || !args[1].ssa) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid VFT operands");
        }
        meta_.rt_uses_vft = true;
        out.is_ptr = true;
        out.ptr.kind = PtrKind::VisibleFuncPtr;
        out.ptr.vft_location = args[0].ptr.vft_location;
        out.ptr.vft_index = as_u32(args[1].ssa);
        out.ptr.rt_is_ift = false;
        out.ptr.byte_offset = out.ptr.vft_index;
        return true;
    }
    if (starts_with(op, "air.intersection_function_table_invoke") ||
        starts_with(op, "air.intersection_function_table_call") ||
        starts_with(op, "air.visible_function_table_invoke") ||
        starts_with(op, "air.visible_function_table_call")) {
        const bool is_ift = starts_with(op, "air.intersection_function_table_");
        if (args.size() < 2 || !args[0].is_ptr || !args[1].ssa ||
            args[0].ptr.kind != (is_ift ? PtrKind::IntersectionFuncTable
                                        : PtrKind::VisibleFuncTable)) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid function table operands");
        }
        PointerRef fp;
        fp.kind = is_ift ? PtrKind::IntersectionFuncPtr : PtrKind::VisibleFuncPtr;
        fp.vft_location = args[0].ptr.vft_location;
        fp.vft_index = as_u32(args[1].ssa);
        fp.rt_table_slot_count = args[0].ptr.rt_table_slot_count;
        fp.rt_is_ift = is_ift;
        std::vector<AirVal> call_args(args.begin() + 2, args.end());
        return lower_rt_indirect_fn_call(fp, inst, call_args, out);
    }

    // 3. Ray query / intersector creation
    if (op == "air.ray_query_create" || op == "air.intersector_create" ||
        starts_with(op, "air.ray_query_create.") || starts_with(op, "air.intersector_create.")) {
        if (contains(op, "triangle")) meta_.rt_uses_triangle = true;
        if (contains(op, "bounding_box") || contains(op, "aabb")) meta_.rt_uses_bounding_box = true;
        if (contains(op, "curve")) meta_.rt_uses_curve = true;
        if (contains(op, "motion")) meta_.rt_uses_motion = true;
        if (contains(op, "multi_level") || contains(op, "mlas")) {
            meta_.rt_uses_multi_level = true;
            meta_.rt_mlas_levels = std::max(meta_.rt_mlas_levels, 2u);
        }
        out.is_ptr = true;
        out.ptr = make_new_rq("q");
        return true;
    }

    // 4. Ray query initialization: (rq, accel_struct, flags, cull_mask, origin, tmin, dir, tmax[, time])
    if (op == "air.ray_initialize" || op == "air.intersector_initialize" ||
        op == "air.intersect_initialize" || op == "air.ray_query_initialize") {
        if (args.size() < 8) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " expects >= 8 arguments");
        }
        nir_deref_instr *rq = resolve_rq_deref(args[0]);
        nir_def *as_va = resolve_accel_va(args[1]);
        if (!rq || !as_va || !args[2].ssa || !args[3].ssa || !args[4].ssa ||
            !args[5].ssa || !args[6].ssa || !args[7].ssa) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid operands");
        }
        nir_def *origin = args[4].ssa;
        nir_def *dir = args[6].ssa;
        if (origin->num_components < 3u || dir->num_components < 3u) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " origin/direction must be vec3");
        }
        if (origin->num_components > 3u) origin = nir_trim_vector(&b_, origin, 3);
        if (dir->num_components > 3u) dir = nir_trim_vector(&b_, dir, 3);
        nir_rq_initialize(&b_, &rq->def, as_va, as_u32(args[2].ssa), as_u32(args[3].ssa),
                          origin, args[5].ssa, dir, args[7].ssa);
        if (args.size() >= 9 && args[8].ssa && args[0].ptr.rq_motion_time_var) {
            meta_.rt_uses_motion = true;
            nir_store_var(&b_, args[0].ptr.rq_motion_time_var, args[8].ssa, 1);
        }
        return true;
    }

    // Helper: encode Apple AIR intersection_params operands into GFX12/NIR ray_flags bitmask.
    // Layout verified against macOS 26 <metal_raytracing>:
    //   p_base + 0: i32 winding (0=cw, 1=ccw)
    //   p_base + 1: i32 tri_cull (0=none, 1=front, 2=back)
    //   p_base + 2: i32 geom_cull (0=none, 1=tri, 2=bbox)
    //   p_base + 3: i32 opacity_cull (0=none, 1=opaque, 2=non_opaque)
    //   p_base + 4: i32 forced_opacity (0=none, 1=opaque, 2=non_opaque)
    //   p_base + 5: i32 geom_type (bit0=tri, bit1=bbox, bit2=curve)
    //   p_base + 6..8: curve_basis, curve_type, curve_cp_count
    //   if has_instancing: p_base + 9 = assume_identity_transforms, p_base + 10 = accept_any
    //   else:              p_base + 9 = accept_any
    auto encode_air_intersection_params = [&](size_t p_base, bool has_instancing,
                                              nir_def **out_is_ccw,
                                              bool allow_sidecar_aabb = false) -> nir_def * {
        const size_t accept_idx = p_base + (has_instancing ? 10u : 9u);
        if (accept_idx >= args.size()) {
            if (out_is_ccw) *out_is_ccw = nir_imm_false(&b_);
            return nir_imm_int(&b_, 0);
        }
        auto u32_arg = [&](size_t idx) -> nir_def * {
            return (idx < args.size() && args[idx].ssa) ? as_u32(args[idx].ssa) : nir_imm_int(&b_, 0);
        };
        nir_def *winding = u32_arg(p_base + 0u);
        nir_def *tri_cull = u32_arg(p_base + 1u);
        nir_def *geom_cull = u32_arg(p_base + 2u);
        nir_def *opacity_cull = u32_arg(p_base + 3u);
        nir_def *forced_opacity = u32_arg(p_base + 4u);
        nir_def *geom_type = u32_arg(p_base + 5u);
        nir_def *accept_any = args[accept_idx].ssa
                                  ? nir_ine_imm(&b_, as_u32(args[accept_idx].ssa), 0)
                                  : nir_imm_false(&b_);

        uint64_t gtype_const = 0;
        if (eval_const_u64(geom_type, gtype_const)) {
            if (gtype_const & 1u) meta_.rt_uses_triangle = true;
            if (gtype_const & 2u) meta_.rt_uses_bounding_box = true;
            if (gtype_const & 4u) meta_.rt_uses_curve = true;
        }

        nir_def *is_ccw = nir_ieq_imm(&b_, winding, 1);
        if (out_is_ccw) *out_is_ccw = is_ccw;

        nir_def *flags = nir_imm_int(&b_, 0);
        auto add_flag = [&](nir_def *cond, uint32_t bit) {
            flags = nir_bcsel(&b_, cond, nir_ior_imm(&b_, flags, static_cast<int>(bit)), flags);
        };
        add_flag(nir_ieq_imm(&b_, forced_opacity, 1), 1u << 0);  /* kRayFlagForceOpaque */
        add_flag(nir_ieq_imm(&b_, forced_opacity, 2), 1u << 1);  /* kRayFlagForceNotOpaque */
        add_flag(accept_any, 1u << 2);                           /* kRayFlagTerminateOnFirstHit */
        nir_def *cull_back = nir_bcsel(&b_, is_ccw, nir_ieq_imm(&b_, tri_cull, 1),
                                       nir_ieq_imm(&b_, tri_cull, 2));
        nir_def *cull_front = nir_bcsel(&b_, is_ccw, nir_ieq_imm(&b_, tri_cull, 2),
                                        nir_ieq_imm(&b_, tri_cull, 1));
        add_flag(cull_back, 1u << 4);                            /* kRayFlagCullBack */
        add_flag(cull_front, 1u << 5);                           /* kRayFlagCullFront */
        add_flag(nir_ieq_imm(&b_, opacity_cull, 1), 1u << 6);    /* kRayFlagCullOpaque */
        add_flag(nir_ieq_imm(&b_, opacity_cull, 2), 1u << 7);    /* kRayFlagCullNoOpaque */
        nir_def *skip_tri = nir_ior(&b_, nir_ieq_imm(&b_, geom_cull, 1),
                                    nir_ieq_imm(&b_, nir_iand_imm(&b_, geom_type, 1), 0));
        /* Curves and motion triangles live inside BVH8 AABB leaves: never set SkipAabbs when
         * triangle/bbox/curve geometry is enabled under sidecar lowering. */
        nir_def *skip_aabb = allow_sidecar_aabb
                                 ? nir_ieq_imm(&b_, nir_iand_imm(&b_, geom_type, 7), 0)
                                 : nir_ior(&b_, nir_ieq_imm(&b_, geom_cull, 2),
                                           nir_ieq_imm(&b_, nir_iand_imm(&b_, geom_type, 6), 0));
        add_flag(skip_tri, 1u << 8);                             /* kRayFlagSkipTriangles */
        add_flag(skip_aabb, 1u << 9);                            /* kRayFlagSkipAabbs */
        return flags;
    };

    // Shared one-shot traversal loop body for both Apple real AIR @air.intersect.<tags> (5a)
    // and synthetic @air.intersector_intersect* (5c): supports RT04 sidecar curves/motion,
    // inline IFT remap dispatch (triangle, bounding_box, curve), and fail-closed return decoding.
    auto emit_oneshot_traversal_loop = [&](PointerRef &rq_ref, nir_deref_instr *rq,
                                           bool is_bbox, bool is_curve, bool is_motion,
                                           bool is_inst_motion, bool has_instancing,
                                           nir_def *outer_ray_flags, nir_def *outer_cull_mask,
                                           const AirVal *ift_arg) -> bool {
        const bool use_ift_remap = (ift_arg != nullptr && opts_.rt_ift_use_remap_table);
        uint32_t ift_loc = 0u;
        const std::vector<GmAirLinkedFunctionTarget> *ift_tbl = nullptr;
        if (use_ift_remap) {
            ift_loc = ift_arg->ptr.vft_location;
            if (ift_loc >= kGmStageTableSlot) {
                return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                            "IFT location_index exceeds Stage Table direct buffer slots (0..30)");
            }
            meta_.rt_uses_ift = true;
            if (auto it_tbl = opts_.intersection_function_tables.find(ift_loc);
                it_tbl != opts_.intersection_function_tables.end()) {
                if (it_tbl->second.size() > opts_.rt_ift_inline_max) {
                    return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                                "IFT remap table exceeds rt_ift_inline_max at location " +
                                    std::to_string(ift_loc));
                }
                ift_tbl = &it_tbl->second;
            }
        }

        const bool use_sidecar =
            opts_.rt_enable_sidecar_curves_motion && (is_curve || is_motion);
        if (use_sidecar && is_curve && is_motion) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "UNSUPPORTED(RT04 sidecar: combined curve+motion intersector not implemented)");
        }
        nir_def *sidecar_va = use_sidecar ? load_stage_table_slot_va(opts_.rt_sidecar_slot) : nullptr;
        const bool enable_rtmt = (use_sidecar && is_motion && is_inst_motion);
        PointerRef inner_rq_ref{};
        nir_deref_instr *inner_rq = nullptr;
        nir_def *is_rtmt = nullptr;
        if (enable_rtmt) {
            inner_rq_ref = make_new_rq("rtmt_inner");
            inner_rq = nir_build_deref_var(&b_, inner_rq_ref.rq_var);
            const std::string pfx = std::string(rq_ref.rq_var->name) + "_rtmt_";
            rq_ref.rq_rtmt_used_var = nir_variable_create(
                b_.shader, nir_var_shader_temp, glsl_bool_type(), (pfx + "used").c_str());
            rq_ref.rq_rtmt_htype_var = nir_variable_create(
                b_.shader, nir_var_shader_temp, glsl_uint_type(), (pfx + "htype").c_str());
            rq_ref.rq_rtmt_prim_id_var = nir_variable_create(
                b_.shader, nir_var_shader_temp, glsl_uint_type(), (pfx + "prim").c_str());
            rq_ref.rq_rtmt_geom_id_var = nir_variable_create(
                b_.shader, nir_var_shader_temp, glsl_uint_type(), (pfx + "geom").c_str());
            rq_ref.rq_rtmt_bary_var = nir_variable_create(
                b_.shader, nir_var_shader_temp, glsl_vec2_type(), (pfx + "bary").c_str());
            rq_ref.rq_rtmt_ff_var = nir_variable_create(
                b_.shader, nir_var_shader_temp, glsl_bool_type(), (pfx + "ff").c_str());
            nir_store_var(&b_, rq_ref.rq_rtmt_used_var, nir_imm_false(&b_), 1);
            nir_store_var(&b_, rq_ref.rq_rtmt_htype_var, nir_imm_int(&b_, 0), 1);
            nir_store_var(&b_, rq_ref.rq_rtmt_prim_id_var, nir_imm_int(&b_, 0), 1);
            nir_store_var(&b_, rq_ref.rq_rtmt_geom_id_var, nir_imm_int(&b_, 0), 1);
            nir_store_var(&b_, rq_ref.rq_rtmt_bary_var, nir_imm_vec2(&b_, 0.0f, 0.0f), 3);
            nir_store_var(&b_, rq_ref.rq_rtmt_ff_var, nir_imm_false(&b_), 1);
            for (unsigned c = 0u; c < 4u; ++c) {
                nir_def *id_col = nir_imm_vec3(&b_, c == 0u ? 1.0f : 0.0f,
                                               c == 1u ? 1.0f : 0.0f,
                                               c == 2u ? 1.0f : 0.0f);
                rq_ref.rq_rtmt_otw_var[c] = nir_variable_create(
                    b_.shader, nir_var_shader_temp, glsl_vec_type(3),
                    (pfx + "otw_" + std::to_string(c)).c_str());
                rq_ref.rq_rtmt_wto_var[c] = nir_variable_create(
                    b_.shader, nir_var_shader_temp, glsl_vec_type(3),
                    (pfx + "wto_" + std::to_string(c)).c_str());
                nir_store_var(&b_, rq_ref.rq_rtmt_otw_var[c], id_col, 7);
                nir_store_var(&b_, rq_ref.rq_rtmt_wto_var[c], id_col, 7);
            }
            rq_ref.rq_has_rtmt_override = true;

            nir_def *sc_zero = nir_imm_int(&b_, 0);
            nir_if *if_sc = nir_push_if(&b_, nir_ine_imm(&b_, sidecar_va, 0));
            nir_def *sc_magic = nir_load_global(
                &b_, 1, 32, sidecar_va, .access = ACCESS_NON_WRITEABLE, .align_mul = 4u);
            nir_pop_if(&b_, if_sc);
            is_rtmt = nir_ieq_imm(&b_, nir_if_phi(&b_, sc_magic, sc_zero), 0x52544D54);
        }

        struct IftSidecarOverrides {
            nir_deref_instr *src_rq = nullptr;
            nir_def *curve_param = nullptr;
            nir_def *prim_id = nullptr;
            nir_def *dist = nullptr;
            nir_def *bary = nullptr;
            nir_def *front_face = nullptr;
        };

        auto build_ift_call_args = [&](const IftTargetSig &sig,
                                       const AirFunction &tf,
                                       const IftSidecarOverrides &ov,
                                       std::vector<AirVal> &out_args) -> bool {
            nir_deref_instr *geom_rq = ov.src_rq ? ov.src_rq : rq;
            out_args.clear();
            out_args.reserve(tf.arg_value_ids.size());
            if (sig.arg_tags.size() != tf.arg_value_ids.size()) {
                return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                            "IFT intersection function missing !air.intersection arg metadata: " +
                                tf.name);
            }
            for (size_t ai = 0; ai < sig.arg_tags.size(); ++ai) {
                const std::string &tag = sig.arg_tags[ai];
                AirVal av{};
                av.type_id = (ai < tf.arg_type_ids.size()) ? tf.arg_type_ids[ai] : 0u;
                if (tag == "air.origin") {
                    av.ssa = nir_rq_load(
                        &b_, 3, 32, &geom_rq->def, .committed = false,
                        .ray_query_value = (has_instancing || ov.src_rq != nullptr)
                                               ? nir_ray_query_value_intersection_object_ray_origin
                                               : nir_ray_query_value_world_ray_origin);
                } else if (tag == "air.direction") {
                    av.ssa = nir_rq_load(
                        &b_, 3, 32, &geom_rq->def, .committed = false,
                        .ray_query_value = (has_instancing || ov.src_rq != nullptr)
                                               ? nir_ray_query_value_intersection_object_ray_direction
                                               : nir_ray_query_value_world_ray_direction);
                } else if (tag == "air.world_space_origin") {
                    av.ssa = nir_rq_load(&b_, 3, 32, &rq->def, .committed = false,
                                         .ray_query_value = nir_ray_query_value_world_ray_origin);
                } else if (tag == "air.world_space_direction") {
                    av.ssa = nir_rq_load(&b_, 3, 32, &rq->def, .committed = false,
                                         .ray_query_value = nir_ray_query_value_world_ray_direction);
                } else if (tag == "air.min_distance") {
                    av.ssa = nir_rq_load(&b_, 1, 32, &geom_rq->def, .committed = false,
                                         .ray_query_value = nir_ray_query_value_tmin);
                } else if (tag == "air.max_distance") {
                    av.ssa = nir_rq_load(&b_, 1, 32, &geom_rq->def, .committed = true,
                                         .ray_query_value = nir_ray_query_value_intersection_t);
                } else if (tag == "air.distance") {
                    av.ssa = ov.dist ? ov.dist
                                     : nir_rq_load(&b_, 1, 32, &geom_rq->def, .committed = false,
                                                   .ray_query_value = nir_ray_query_value_intersection_t);
                } else if (tag == "air.time") {
                    av.ssa = rq_ref.rq_motion_time_var
                                 ? nir_load_var(&b_, rq_ref.rq_motion_time_var)
                                 : nir_imm_float(&b_, 0.0f);
                } else if (tag == "air.barycentric_coord") {
                    av.ssa = ov.bary ? ov.bary
                                     : nir_rq_load(&b_, 2, 32, &geom_rq->def, .committed = false,
                                                   .ray_query_value = nir_ray_query_value_intersection_barycentrics);
                } else if (tag == "air.curve_parameter") {
                    if (ov.curve_param) {
                        av.ssa = ov.curve_param;
                    } else {
                        nir_def *bary = nir_rq_load(&b_, 2, 32, &geom_rq->def, .committed = false,
                                                    .ray_query_value = nir_ray_query_value_intersection_barycentrics);
                        av.ssa = nir_fsat(&b_, nir_channel(&b_, bary, 0));
                    }
                } else if (tag == "air.primitive_id") {
                    av.ssa = ov.prim_id ? ov.prim_id
                                        : nir_rq_load(&b_, 1, 32, &geom_rq->def, .committed = false,
                                                      .ray_query_value = nir_ray_query_value_intersection_primitive_index);
                } else if (tag == "air.geometry_id") {
                    av.ssa = nir_rq_load(&b_, 1, 32, &geom_rq->def, .committed = false,
                                         .ray_query_value = nir_ray_query_value_intersection_geometry_index);
                } else if (tag == "air.instance_id") {
                    av.ssa = nir_rq_load(&b_, 1, 32, &rq->def, .committed = false,
                                         .ray_query_value = nir_ray_query_value_intersection_instance_id);
                } else if (tag == "air.user_instance_id") {
                    av.ssa = nir_rq_load(&b_, 1, 32, &rq->def, .committed = false,
                                         .ray_query_value = nir_ray_query_value_intersection_instance_custom_index);
                } else if (tag == "air.front_facing") {
                    av.ssa = ov.front_face ? ov.front_face
                                           : nir_rq_load(&b_, 1, 1, &rq->def, .committed = false,
                                                         .ray_query_value = nir_ray_query_value_intersection_front_face);
                } else if (tag == "air.buffer") {
                    const uint32_t bslot =
                        (ai < sig.arg_buffer_slots.size()) ? sig.arg_buffer_slots[ai] : UINT32_MAX;
                    if (bslot >= kGmStageTableSlot) {
                        return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                                    "IFT buffer location_index exceeds direct slots (0..30) in " +
                                        tf.name);
                    }
                    nir_def *va = use_ift_remap ? load_vft_table_private_buf_va(ift_loc, bslot)
                                                : load_stage_table_slot_va(bslot);
                    av.is_ptr = true;
                    av.ptr.kind = PtrKind::GlobalAddr;
                    av.ptr.global_va = va;
                    av.ptr.byte_offset = nir_imm_int(&b_, 0);
                    av.ptr.metal_index = bslot;
                } else {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                "UNSUPPORTED(IFT intersection arg '" + tag + "' in " + tf.name + ")");
                }
                out_args.push_back(std::move(av));
            }
            return true;
        };

        auto decode_bbox_ift_return = [&](const AirModule &tm, const IftTargetSig &sig,
                                          const AirFunction &tf, const AirVal &b_ret,
                                          nir_def *&out_acc, nir_def *&out_hit_t) -> bool {
            out_acc = nullptr;
            out_hit_t = nullptr;
            if (b_ret.is_agg && b_ret.agg.size() >= 2u) {
                size_t acc_idx = 0u;
                size_t dist_idx = 1u;
                if (sig.ret_accept_field >= 0 && sig.ret_distance_field >= 0 &&
                    static_cast<size_t>(sig.ret_accept_field) < b_ret.agg.size() &&
                    static_cast<size_t>(sig.ret_distance_field) < b_ret.agg.size()) {
                    acc_idx = static_cast<size_t>(sig.ret_accept_field);
                    dist_idx = static_cast<size_t>(sig.ret_distance_field);
                } else {
                    int32_t first_int = -1;
                    int32_t first_fp = -1;
                    for (size_t fi = 0; fi < b_ret.agg.size(); ++fi) {
                        const uint32_t ft = b_ret.agg[fi].type_id;
                        if (ft >= tm.types.size()) continue;
                        if (first_int < 0 && tm.types[ft].kind == TypeKind::Integer)
                            first_int = static_cast<int32_t>(fi);
                        if (first_fp < 0 && tm.types[ft].kind == TypeKind::Float)
                            first_fp = static_cast<int32_t>(fi);
                    }
                    if (first_int >= 0 && first_fp >= 0) {
                        acc_idx = static_cast<size_t>(first_int);
                        dist_idx = static_cast<size_t>(first_fp);
                    }
                }
                out_acc = b_ret.agg[acc_idx].ssa;
                out_hit_t = b_ret.agg[dist_idx].ssa;
                if (!out_acc || !out_hit_t) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                "UNSUPPORTED(IFT bounding_box aggregate return missing accept/distance in " +
                                    tf.name + ")");
                }
            } else if (b_ret.is_agg && b_ret.agg.size() == 1u && b_ret.agg[0].ssa &&
                       b_ret.agg[0].ssa->num_components == 1u && b_ret.agg[0].ssa->bit_size == 1u) {
                out_acc = b_ret.agg[0].ssa;
                out_hit_t = nir_rq_load(&b_, 1, 32, &rq->def, .committed = false,
                                        .ray_query_value = nir_ray_query_value_intersection_t);
            } else if (!b_ret.is_agg && b_ret.ssa) {
                if (b_ret.ssa->num_components == 1u && b_ret.ssa->bit_size == 1u) {
                    out_acc = b_ret.ssa;
                    out_hit_t = nir_rq_load(&b_, 1, 32, &rq->def, .committed = false,
                                            .ray_query_value = nir_ray_query_value_intersection_t);
                } else if (b_ret.ssa->num_components == 1u && b_ret.ssa->bit_size == 64u) {
                    nir_def *lo = nir_unpack_64_2x32_split_x(&b_, b_ret.ssa);
                    nir_def *hi = nir_unpack_64_2x32_split_y(&b_, b_ret.ssa);
                    out_acc = nir_ine_imm(&b_, nir_iand_imm(&b_, lo, 0xFF), 0);
                    out_hit_t = hi;
                } else if (b_ret.ssa->num_components == 2u && b_ret.ssa->bit_size == 32u) {
                    out_acc = nir_ine_imm(&b_, nir_channel(&b_, b_ret.ssa, 0), 0);
                    out_hit_t = nir_channel(&b_, b_ret.ssa, 1);
                } else {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                "UNSUPPORTED(IFT bounding_box return layout in " + tf.name + ")");
                }
            } else {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(IFT bounding_box empty/non-SSA return in " + tf.name + ")");
            }
            if (out_acc->bit_size != 1u) out_acc = nir_ine_imm(&b_, out_acc, 0);
            return true;
        };

        nir_push_loop(&b_);
        {
            nir_def *cont = nir_rq_proceed(&b_, 1, &rq->def);
            nir_if *if_done = nir_push_if(&b_, nir_inot(&b_, cont));
            nir_jump(&b_, nir_jump_break);
            nir_pop_if(&b_, if_done);

            if (use_sidecar) {
                nir_if *if_rtmt = nullptr;
                if (enable_rtmt) {
                    if_rtmt = nir_push_if(&b_, is_rtmt);
                    {
                        /* 'RTMT' motion-instance TLAS traversal: evaluate the instance transform
                         * at ray_time (MTLPackedFloat4x3 or MTLComponentTransform SLERP), invert
                         * to local ray space, and run inner_rq against ev.blas_bda (supporting
                         * both static BLAS/MDLAS children and nested 'RTMG'/'RTDT'/'RTTS' sidecars). */
                        nir_def *inst_id = nir_rq_load(
                            &b_, 1, 32, &rq->def, .committed = false,
                            .ray_query_value = nir_ray_query_value_intersection_instance_id);
                        nir_def *world_ro = nir_rq_load(
                            &b_, 3, 32, &rq->def, .committed = false,
                            .ray_query_value = nir_ray_query_value_world_ray_origin);
                        nir_def *world_rd = nir_rq_load(
                            &b_, 3, 32, &rq->def, .committed = false,
                            .ray_query_value = nir_ray_query_value_world_ray_direction);
                        nir_def *cand_tmin = nir_rq_load(
                            &b_, 1, 32, &rq->def, .committed = false,
                            .ray_query_value = nir_ray_query_value_tmin);
                        nir_def *cur_tmax = nir_rq_load(
                            &b_, 1, 32, &rq->def, .committed = true,
                            .ray_query_value = nir_ray_query_value_intersection_t);
                        nir_def *mt = nir_load_var(&b_, rq_ref.rq_motion_time_var);

                        RtMotionTlasEvalResult ev{};
                        emit_rt_sidecar_motion_tlas_eval(sidecar_va, inst_id, world_ro, world_rd,
                                                         outer_cull_mask, mt, ev);
                        nir_if *if_ev = nir_push_if(&b_, ev.valid);
                        {
                            /* Derive child ray_flags from outer_ray_flags + MTLInstanceOptions. */
                            nir_def *disable_cull = nir_ine_imm(&b_, nir_iand_imm(&b_, ev.options, 1), 0);
                            nir_def *inst_ccw = nir_ine_imm(&b_, nir_iand_imm(&b_, ev.options, 2), 0);
                            nir_def *inst_opaque = nir_ine_imm(&b_, nir_iand_imm(&b_, ev.options, 4), 0);
                            nir_def *inst_non_opaque = nir_ine_imm(&b_, nir_iand_imm(&b_, ev.options, 8), 0);

                            nir_def *in_flags = outer_ray_flags;
                            nir_def *cb_set = nir_ine_imm(&b_, nir_iand_imm(&b_, in_flags, 1u << 4), 0);
                            nir_def *cf_set = nir_ine_imm(&b_, nir_iand_imm(&b_, in_flags, 1u << 5), 0);
                            nir_def *no_cull_bits = nir_iand_imm(
                                &b_, in_flags, ~static_cast<int>((1u << 4) | (1u << 5)));
                            nir_def *swapped = no_cull_bits;
                            swapped = nir_bcsel(&b_, cb_set, nir_ior_imm(&b_, swapped, 1u << 5), swapped);
                            swapped = nir_bcsel(&b_, cf_set, nir_ior_imm(&b_, swapped, 1u << 4), swapped);
                            in_flags = nir_bcsel(&b_, disable_cull, no_cull_bits,
                                                 nir_bcsel(&b_, inst_ccw, swapped, in_flags));
                            nir_def *ray_no_force = nir_ieq_imm(&b_, nir_iand_imm(&b_, outer_ray_flags, 3), 0);
                            in_flags = nir_bcsel(&b_, nir_iand(&b_, ray_no_force, inst_opaque),
                                                 nir_ior_imm(&b_, in_flags, 1u << 0), in_flags);
                            in_flags = nir_bcsel(&b_, nir_iand(&b_, ray_no_force, inst_non_opaque),
                                                 nir_ior_imm(&b_, in_flags, 1u << 1), in_flags);

                            nir_store_var(&b_, inner_rq_ref.rq_motion_is_tri_var, nir_imm_false(&b_), 1);
                            nir_store_var(&b_, inner_rq_ref.rq_motion_bary_var, nir_imm_vec2(&b_, 0.0f, 0.0f), 3);
                            nir_store_var(&b_, inner_rq_ref.rq_motion_front_face_var, nir_imm_false(&b_), 1);

                            nir_rq_initialize(&b_, &inner_rq->def, ev.blas_bda, in_flags, outer_cull_mask,
                                              ev.local_ro, cand_tmin, ev.local_rd, cur_tmax);

                            std::vector<std::pair<size_t, IftTargetSig>> in_tri_targets;
                            std::vector<std::pair<size_t, IftTargetSig>> in_bbox_targets;
                            if (use_ift_remap && ift_tbl) {
                                for (size_t ti = 0; ti < ift_tbl->size(); ++ti) {
                                    if ((*ift_tbl)[ti].is_empty_slot) continue;
                                    const AirModule *tm = (*ift_tbl)[ti].module.get();
                                    const AirFunction *tf =
                                        tm ? tm->find_function_by_name((*ift_tbl)[ti].entry_name) : nullptr;
                                    if (!tm || !tf || tf->is_declaration) {
                                        return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                                    "IFT RTMT remap target missing definition: " +
                                                        (*ift_tbl)[ti].entry_name);
                                    }
                                    IftTargetSig sig = inspect_ift_target_sig(*tm, *tf);
                                    if (sig.kind == IftTargetKind::BoundingBox ||
                                        sig.kind == IftTargetKind::Curve) {
                                        in_bbox_targets.emplace_back(ti, std::move(sig));
                                    } else if (sig.kind == IftTargetKind::Triangle) {
                                        in_tri_targets.emplace_back(ti, std::move(sig));
                                    } else {
                                        return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                                    "IFT RTMT remap target missing !air.intersection tag: " +
                                                        (*ift_tbl)[ti].entry_name);
                                    }
                                }
                            }

                            nir_push_loop(&b_);
                            {
                                nir_def *in_cont = nir_rq_proceed(&b_, 1, &inner_rq->def);
                                nir_if *if_in_done = nir_push_if(&b_, nir_inot(&b_, in_cont));
                                nir_jump(&b_, nir_jump_break);
                                nir_pop_if(&b_, if_in_done);

                                nir_def *in_blas_va = resolve_rt_sidecar_blas_va(ev.child_sc_va, inner_rq);
                                nir_if *if_in_sc = nir_push_if(&b_, nir_ine_imm(&b_, in_blas_va, 0));
                                {
                                    nir_def *in_prim = nir_rq_load(
                                        &b_, 1, 32, &inner_rq->def, .committed = false,
                                        .ray_query_value = nir_ray_query_value_intersection_primitive_index);
                                    nir_def *in_geom = nir_rq_load(
                                        &b_, 1, 32, &inner_rq->def, .committed = false,
                                        .ray_query_value = nir_ray_query_value_intersection_geometry_index);
                                    nir_def *in_ro = nir_rq_load(
                                        &b_, 3, 32, &inner_rq->def, .committed = false,
                                        .ray_query_value = nir_ray_query_value_intersection_object_ray_origin);
                                    nir_def *in_rd = nir_rq_load(
                                        &b_, 3, 32, &inner_rq->def, .committed = false,
                                        .ray_query_value = nir_ray_query_value_intersection_object_ray_direction);
                                    nir_def *in_tmin = nir_rq_load(
                                        &b_, 1, 32, &inner_rq->def, .committed = false,
                                        .ray_query_value = nir_ray_query_value_tmin);
                                    nir_def *in_tmax = nir_rq_load(
                                        &b_, 1, 32, &inner_rq->def, .committed = true,
                                        .ray_query_value = nir_ray_query_value_intersection_t);

                                    nir_def *in_hit = nullptr, *in_t = nullptr, *in_bary = nullptr;
                                    nir_def *in_ff = nullptr, *in_is_tri = nullptr;
                                    emit_rt_sidecar_motion_intersect(
                                        in_blas_va, in_geom, in_prim, in_ro, in_rd,
                                        in_tmin, in_tmax, mt, in_hit, in_t,
                                        in_bary, in_ff, in_is_tri);

                                    nir_def *in_ff_adj = nir_ixor(&b_, in_ff, inst_ccw);
                                    nir_def *in_cb = nir_ine_imm(&b_, nir_iand_imm(&b_, in_flags, 1u << 4), 0);
                                    nir_def *in_cf = nir_ine_imm(&b_, nir_iand_imm(&b_, in_flags, 1u << 5), 0);
                                    nir_def *tri_face_ok = nir_bcsel(
                                        &b_, in_is_tri,
                                        nir_bcsel(&b_, in_ff_adj, nir_inot(&b_, in_cf), nir_inot(&b_, in_cb)),
                                        nir_imm_true(&b_));
                                    nir_if *if_in_hit = nir_push_if(&b_, nir_iand(&b_, in_hit, tri_face_ok));
                                    {
                                        auto commit_inner_sc = [&](nir_def *ct, nir_def *c_is_tri) {
                                            nir_def *ir = nir_iand(&b_, nir_fge(&b_, in_tmax, ct),
                                                                   nir_fge(&b_, ct, in_tmin));
                                            nir_if *if_ir = nir_push_if(&b_, ir);
                                            nir_store_var(&b_, inner_rq_ref.rq_motion_bary_var, in_bary, 3);
                                            nir_store_var(&b_, inner_rq_ref.rq_motion_front_face_var, in_ff_adj, 1);
                                            nir_store_var(&b_, inner_rq_ref.rq_motion_is_tri_var, c_is_tri, 1);
                                            nir_pop_if(&b_, if_ir);
                                            nir_rq_generate_intersection(&b_, &inner_rq->def, ct);
                                        };
                                        if (use_ift_remap) {
                                            nir_def *sbt_slot = nir_rq_load(
                                                &b_, 1, 32, &rq->def, .committed = false,
                                                .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
                                            nir_def *tid = load_vft_remap_target_id(ift_loc, sbt_slot);
                                            nir_def *is_empty =
                                                nir_ieq_imm(&b_, tid, static_cast<int>(kGmNativeVftEmptySlot));
                                            nir_def *is_opaque =
                                                nir_ieq_imm(&b_, tid, static_cast<int>(kGmNativeIftOpaqueTriSlot));
                                            nir_if *if_imtri = nir_push_if(&b_, in_is_tri);
                                            {
                                                std::vector<nir_if *> opened;
                                                opened.push_back(nir_push_if(&b_, nir_ior(&b_, is_empty, is_opaque)));
                                                commit_inner_sc(in_t, nir_imm_bool(&b_, true));
                                                nir_push_else(&b_, opened.back());
                                                for (const auto &[ti, sig] : in_tri_targets) {
                                                    const auto &ent = (*ift_tbl)[ti];
                                                    const AirModule *tm = ent.module.get();
                                                    const AirFunction *tf = tm->find_function_by_name(ent.entry_name);
                                                    opened.push_back(nir_push_if(&b_, nir_ieq_imm(&b_, tid, static_cast<int>(ti))));
                                                    IftSidecarOverrides ov{};
                                                    ov.src_rq = inner_rq;
                                                    ov.dist = in_t;
                                                    ov.bary = in_bary;
                                                    ov.front_face = in_ff_adj;
                                                    std::vector<AirVal> t_args;
                                                    if (!build_ift_call_args(sig, *tf, ov, t_args)) return false;
                                                    AirVal t_ret;
                                                    if (!inline_call_target(*tm, *tf, t_args, UINT32_MAX, t_ret,
                                                                            &ent.func_constants)) {
                                                        return false;
                                                    }
                                                    nir_def *acc = t_ret.ssa ? t_ret.ssa
                                                                             : (t_ret.is_agg && !t_ret.agg.empty() ? t_ret.agg[0].ssa : nullptr);
                                                    if (acc) {
                                                        if (acc->bit_size != 1u) acc = nir_ine_imm(&b_, acc, 0);
                                                        nir_if *if_acc = nir_push_if(&b_, acc);
                                                        commit_inner_sc(in_t, nir_imm_bool(&b_, true));
                                                        nir_pop_if(&b_, if_acc);
                                                    }
                                                    nir_push_else(&b_, opened.back());
                                                }
                                                for (auto it = opened.rbegin(); it != opened.rend(); ++it) {
                                                    nir_pop_if(&b_, *it);
                                                }
                                            }
                                            nir_push_else(&b_, if_imtri);
                                            {
                                                std::vector<nir_if *> opened;
                                                for (const auto &[ti, sig] : in_bbox_targets) {
                                                    const auto &ent = (*ift_tbl)[ti];
                                                    const AirModule *tm = ent.module.get();
                                                    const AirFunction *tf = tm->find_function_by_name(ent.entry_name);
                                                    opened.push_back(nir_push_if(&b_, nir_ieq_imm(&b_, tid, static_cast<int>(ti))));
                                                    IftSidecarOverrides ov{};
                                                    ov.src_rq = inner_rq;
                                                    std::vector<AirVal> b_args;
                                                    if (!build_ift_call_args(sig, *tf, ov, b_args)) return false;
                                                    AirVal b_ret;
                                                    if (!inline_call_target(*tm, *tf, b_args, UINT32_MAX, b_ret,
                                                                            &ent.func_constants)) {
                                                        return false;
                                                    }
                                                    nir_def *acc = nullptr, *hit_t = nullptr;
                                                    if (!decode_bbox_ift_return(*tm, sig, *tf, b_ret, acc, hit_t)) return false;
                                                    nir_if *if_acc = nir_push_if(&b_, acc);
                                                    commit_inner_sc(hit_t, nir_imm_bool(&b_, false));
                                                    nir_pop_if(&b_, if_acc);
                                                    nir_push_else(&b_, opened.back());
                                                }
                                                for (auto it = opened.rbegin(); it != opened.rend(); ++it) {
                                                    nir_pop_if(&b_, *it);
                                                }
                                            }
                                            nir_pop_if(&b_, if_imtri);
                                        } else {
                                            commit_inner_sc(in_t, in_is_tri);
                                        }
                                    }
                                    nir_pop_if(&b_, if_in_hit);
                                }
                                nir_push_else(&b_, if_in_sc);
                                {
                                    /* Static child BLAS or promoted static MDLAS (e.g. Depth-2 motion MLAS). */
                                    nir_def *in_ctype = nir_rq_load(
                                        &b_, 1, 32, &inner_rq->def, .committed = false,
                                        .ray_query_value = nir_ray_query_value_intersection_type);
                                    nir_if *if_in_tri = nir_push_if(&b_, nir_ieq_imm(&b_, in_ctype, 1));
                                    {
                                        nir_rq_confirm_intersection(&b_, &inner_rq->def);
                                    }
                                    if (use_ift_remap) {
                                        nir_push_else(&b_, if_in_tri);
                                        nir_def *sbt_slot = nir_rq_load(
                                            &b_, 1, 32, &rq->def, .committed = false,
                                            .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
                                        nir_def *tid = load_vft_remap_target_id(ift_loc, sbt_slot);
                                        std::vector<nir_if *> opened;
                                        for (const auto &[ti, sig] : in_bbox_targets) {
                                            const auto &ent = (*ift_tbl)[ti];
                                            const AirModule *tm = ent.module.get();
                                            const AirFunction *tf = tm->find_function_by_name(ent.entry_name);
                                            opened.push_back(nir_push_if(&b_, nir_ieq_imm(&b_, tid, static_cast<int>(ti))));
                                            IftSidecarOverrides ov{};
                                            ov.src_rq = inner_rq;
                                            std::vector<AirVal> b_args;
                                            if (!build_ift_call_args(sig, *tf, ov, b_args)) return false;
                                            AirVal b_ret;
                                            if (!inline_call_target(*tm, *tf, b_args, UINT32_MAX, b_ret,
                                                                    &ent.func_constants)) {
                                                return false;
                                            }
                                            nir_def *acc = nullptr, *hit_t = nullptr;
                                            if (!decode_bbox_ift_return(*tm, sig, *tf, b_ret, acc, hit_t)) return false;
                                            nir_if *if_acc = nir_push_if(&b_, acc);
                                            nir_rq_generate_intersection(&b_, &inner_rq->def, hit_t);
                                            nir_pop_if(&b_, if_acc);
                                            nir_push_else(&b_, opened.back());
                                        }
                                        for (auto it = opened.rbegin(); it != opened.rend(); ++it) {
                                            nir_pop_if(&b_, *it);
                                        }
                                    }
                                    nir_pop_if(&b_, if_in_tri);
                                }
                                nir_pop_if(&b_, if_in_sc);
                            }
                            nir_pop_loop(&b_, nullptr);

                            nir_def *in_htype_raw = nir_rq_load(
                                &b_, 1, 32, &inner_rq->def, .committed = true,
                                .ray_query_value = nir_ray_query_value_intersection_type);
                            nir_def *in_hit_t = nir_rq_load(
                                &b_, 1, 32, &inner_rq->def, .committed = true,
                                .ray_query_value = nir_ray_query_value_intersection_t);
                            nir_def *in_closer = nir_iand(
                                &b_, nir_ine_imm(&b_, in_htype_raw, 0),
                                nir_iand(&b_, nir_fge(&b_, cur_tmax, in_hit_t),
                                         nir_fge(&b_, in_hit_t, cand_tmin)));
                            nir_if *if_in_cl = nir_push_if(&b_, in_closer);
                            {
                                nir_def *in_prim_c = nir_rq_load(
                                    &b_, 1, 32, &inner_rq->def, .committed = true,
                                    .ray_query_value = nir_ray_query_value_intersection_primitive_index);
                                nir_def *in_geom_c = nir_rq_load(
                                    &b_, 1, 32, &inner_rq->def, .committed = true,
                                    .ray_query_value = nir_ray_query_value_intersection_geometry_index);
                                nir_def *in_bary_raw = nir_rq_load(
                                    &b_, 2, 32, &inner_rq->def, .committed = true,
                                    .ray_query_value = nir_ray_query_value_intersection_barycentrics);
                                nir_def *in_ff_raw = nir_rq_load(
                                    &b_, 1, 1, &inner_rq->def, .committed = true,
                                    .ray_query_value = nir_ray_query_value_intersection_front_face);
                                nir_def *is_in_sc_tri = nir_iand(
                                    &b_, nir_ieq_imm(&b_, in_htype_raw, 2),
                                    nir_load_var(&b_, inner_rq_ref.rq_motion_is_tri_var));
                                nir_def *in_htype = nir_bcsel(&b_, is_in_sc_tri, nir_imm_int(&b_, 1), in_htype_raw);
                                nir_def *in_bary = nir_bcsel(
                                    &b_, is_in_sc_tri, nir_load_var(&b_, inner_rq_ref.rq_motion_bary_var), in_bary_raw);
                                nir_def *in_ff = nir_bcsel(
                                    &b_, is_in_sc_tri, nir_load_var(&b_, inner_rq_ref.rq_motion_front_face_var),
                                    nir_ixor(&b_, in_ff_raw, inst_ccw));

                                nir_store_var(&b_, rq_ref.rq_rtmt_used_var, nir_imm_true(&b_), 1);
                                nir_store_var(&b_, rq_ref.rq_rtmt_htype_var, in_htype, 1);
                                nir_store_var(&b_, rq_ref.rq_rtmt_prim_id_var, in_prim_c, 1);
                                nir_store_var(&b_, rq_ref.rq_rtmt_geom_id_var, in_geom_c, 1);
                                nir_store_var(&b_, rq_ref.rq_rtmt_bary_var, in_bary, 3);
                                nir_store_var(&b_, rq_ref.rq_rtmt_ff_var, in_ff, 1);
                                for (unsigned c = 0u; c < 4u; ++c) {
                                    nir_store_var(&b_, rq_ref.rq_rtmt_otw_var[c], ev.otw_cols[c], 7);
                                    nir_store_var(&b_, rq_ref.rq_rtmt_wto_var[c], ev.wto_cols[c], 7);
                                }
                                nir_rq_generate_intersection(&b_, &rq->def, in_hit_t);
                            }
                            nir_pop_if(&b_, if_in_cl);
                        }
                        nir_pop_if(&b_, if_ev);
                    }
                    nir_push_else(&b_, if_rtmt);
                }
                nir_def *blas_va = resolve_rt_sidecar_blas_va(sidecar_va, rq);
                nir_if *if_blas = nir_push_if(&b_, nir_ine_imm(&b_, blas_va, 0));
                {
                    nir_def *prim_id = nir_rq_load(
                        &b_, 1, 32, &rq->def, .committed = false,
                        .ray_query_value = nir_ray_query_value_intersection_primitive_index);
                    nir_def *cand_ro = nir_rq_load(
                        &b_, 3, 32, &rq->def, .committed = false,
                        .ray_query_value = has_instancing
                                               ? nir_ray_query_value_intersection_object_ray_origin
                                               : nir_ray_query_value_world_ray_origin);
                    nir_def *cand_rd = nir_rq_load(
                        &b_, 3, 32, &rq->def, .committed = false,
                        .ray_query_value = has_instancing
                                               ? nir_ray_query_value_intersection_object_ray_direction
                                               : nir_ray_query_value_world_ray_direction);
                    nir_def *cand_tmin = nir_rq_load(
                        &b_, 1, 32, &rq->def, .committed = false,
                        .ray_query_value = nir_ray_query_value_tmin);
                    nir_def *cur_tmax = nir_rq_load(
                        &b_, 1, 32, &rq->def, .committed = true,
                        .ray_query_value = nir_ray_query_value_intersection_t);

                    nir_def *geom_idx = nir_rq_load(
                        &b_, 1, 32, &rq->def, .committed = false,
                        .ray_query_value = nir_ray_query_value_intersection_geometry_index);
                    nir_def *sc_hit = nullptr;
                    nir_def *sc_t = nullptr;
                    nir_def *sc_u = nullptr;
                    nir_def *sc_seg_id = nullptr;
                    nir_def *sc_bary = nullptr;
                    nir_def *sc_ff = nullptr;
                    nir_def *sc_is_tri = nullptr;
                    if (is_curve) {
                        emit_rt_sidecar_curve_intersect(blas_va, geom_idx, prim_id, cand_ro, cand_rd,
                                                        cand_tmin, cur_tmax, sc_hit, sc_t, sc_u,
                                                        sc_seg_id);
                    } else {
                        nir_def *mt = nir_load_var(&b_, rq_ref.rq_motion_time_var);
                        emit_rt_sidecar_motion_intersect(blas_va, geom_idx, prim_id, cand_ro, cand_rd,
                                                         cand_tmin, cur_tmax, mt, sc_hit, sc_t,
                                                         sc_bary, sc_ff, sc_is_tri);
                    }

                    auto commit_sidecar_hit = [&](nir_def *commit_t, nir_def *commit_is_tri) {
                        nir_def *in_range = nir_iand(&b_, nir_fge(&b_, cur_tmax, commit_t),
                                                     nir_fge(&b_, commit_t, cand_tmin));
                        if (is_curve) {
                            nir_if *if_cp = nir_push_if(&b_, in_range);
                            nir_store_var(&b_, rq_ref.rq_curve_param_var, sc_u, 1);
                            if (rq_ref.rq_curve_seg_id_var && sc_seg_id) {
                                nir_store_var(&b_, rq_ref.rq_curve_seg_id_var, sc_seg_id, 1);
                            }
                            nir_pop_if(&b_, if_cp);
                            rq_ref.rq_has_sidecar_curve_param = true;
                        } else if (is_motion) {
                            nir_if *if_mh = nir_push_if(&b_, in_range);
                            if (rq_ref.rq_motion_bary_var && sc_bary) {
                                nir_store_var(&b_, rq_ref.rq_motion_bary_var, sc_bary, 3);
                            }
                            if (rq_ref.rq_motion_front_face_var && sc_ff) {
                                nir_store_var(&b_, rq_ref.rq_motion_front_face_var, sc_ff, 1);
                            }
                            if (rq_ref.rq_motion_is_tri_var && commit_is_tri) {
                                nir_store_var(&b_, rq_ref.rq_motion_is_tri_var, commit_is_tri, 1);
                            }
                            nir_pop_if(&b_, if_mh);
                            rq_ref.rq_has_sidecar_motion_hit = true;
                        }
                        nir_rq_generate_intersection(&b_, &rq->def, commit_t);
                    };

                    nir_if *if_hit = nir_push_if(&b_, sc_hit);
                    {
                        if (use_ift_remap && is_curve) {
                            nir_def *sbt_slot = nir_rq_load(
                                &b_, 1, 32, &rq->def, .committed = false,
                                .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
                            nir_def *tid = load_vft_remap_target_id(ift_loc, sbt_slot);
                            nir_def *is_empty =
                                nir_ieq_imm(&b_, tid, static_cast<int>(kGmNativeVftEmptySlot));
                            nir_def *is_opaque =
                                nir_ieq_imm(&b_, tid, static_cast<int>(kGmNativeIftOpaqueTriSlot));
                            std::vector<nir_if *> opened;
                            opened.push_back(nir_push_if(&b_, nir_ior(&b_, is_empty, is_opaque)));
                            commit_sidecar_hit(sc_t, nir_imm_bool(&b_, false));
                            nir_push_else(&b_, opened.back());
                            if (ift_tbl) {
                                for (size_t ti = 0; ti < ift_tbl->size(); ++ti) {
                                    const auto &ent = (*ift_tbl)[ti];
                                    if (ent.is_empty_slot) continue;
                                    const AirModule *tm = ent.module.get();
                                    const AirFunction *tf =
                                        tm ? tm->find_function_by_name(ent.entry_name) : nullptr;
                                    if (!tm || !tf || tf->is_declaration) {
                                        return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                                    "IFT curve remap target missing definition: " +
                                                        ent.entry_name);
                                    }
                                    IftTargetSig sig = inspect_ift_target_sig(*tm, *tf);
                                    if (sig.kind != IftTargetKind::Curve &&
                                        sig.kind != IftTargetKind::BoundingBox) {
                                        continue;
                                    }
                                    opened.push_back(nir_push_if(&b_, nir_ieq_imm(&b_, tid, static_cast<int>(ti))));
                                    IftSidecarOverrides ov{};
                                    ov.curve_param = sc_u;
                                    ov.prim_id = sc_seg_id;
                                    ov.dist = sc_t;
                                    std::vector<AirVal> c_args;
                                    if (!build_ift_call_args(sig, *tf, ov, c_args)) return false;
                                    AirVal c_ret;
                                    if (!inline_call_target(*tm, *tf, c_args, UINT32_MAX, c_ret,
                                                            &ent.func_constants)) {
                                        return false;
                                    }
                                    nir_def *acc = c_ret.ssa ? c_ret.ssa
                                                             : (c_ret.is_agg && !c_ret.agg.empty() ? c_ret.agg[0].ssa : nullptr);
                                    if (acc) {
                                        if (acc->bit_size != 1u) acc = nir_ine_imm(&b_, acc, 0);
                                        nir_if *if_acc = nir_push_if(&b_, acc);
                                        commit_sidecar_hit(sc_t, nir_imm_bool(&b_, false));
                                        nir_pop_if(&b_, if_acc);
                                    }
                                    nir_push_else(&b_, opened.back());
                                }
                            }
                            for (auto it = opened.rbegin(); it != opened.rend(); ++it) {
                                nir_pop_if(&b_, *it);
                            }
                        } else if (use_ift_remap && is_motion) {
                            nir_def *sbt_slot = nir_rq_load(
                                &b_, 1, 32, &rq->def, .committed = false,
                                .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
                            nir_def *tid = load_vft_remap_target_id(ift_loc, sbt_slot);
                            nir_def *is_empty =
                                nir_ieq_imm(&b_, tid, static_cast<int>(kGmNativeVftEmptySlot));
                            nir_def *is_opaque =
                                nir_ieq_imm(&b_, tid, static_cast<int>(kGmNativeIftOpaqueTriSlot));
                            std::vector<std::pair<size_t, IftTargetSig>> m_tri_targets;
                            std::vector<std::pair<size_t, IftTargetSig>> m_bbox_targets;
                            if (ift_tbl) {
                                for (size_t ti = 0; ti < ift_tbl->size(); ++ti) {
                                    if ((*ift_tbl)[ti].is_empty_slot) continue;
                                    const AirModule *tm = (*ift_tbl)[ti].module.get();
                                    const AirFunction *tf =
                                        tm ? tm->find_function_by_name((*ift_tbl)[ti].entry_name) : nullptr;
                                    if (!tm || !tf || tf->is_declaration) {
                                        return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                                    "IFT motion remap target missing definition: " +
                                                        (*ift_tbl)[ti].entry_name);
                                    }
                                    IftTargetSig sig = inspect_ift_target_sig(*tm, *tf);
                                    if (sig.kind == IftTargetKind::BoundingBox ||
                                        sig.kind == IftTargetKind::Curve) {
                                        m_bbox_targets.emplace_back(ti, std::move(sig));
                                    } else if (sig.kind == IftTargetKind::Triangle) {
                                        m_tri_targets.emplace_back(ti, std::move(sig));
                                    } else {
                                        return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                                    "IFT motion remap target missing !air.intersection tag: " +
                                                        (*ift_tbl)[ti].entry_name);
                                    }
                                }
                            }
                            nir_if *if_mtri = nir_push_if(&b_, sc_is_tri);
                            {
                                std::vector<nir_if *> opened;
                                opened.push_back(nir_push_if(&b_, nir_ior(&b_, is_empty, is_opaque)));
                                commit_sidecar_hit(sc_t, nir_imm_bool(&b_, true));
                                nir_push_else(&b_, opened.back());
                                for (const auto &[ti, sig] : m_tri_targets) {
                                    const auto &ent = (*ift_tbl)[ti];
                                    const AirModule *tm = ent.module.get();
                                    const AirFunction *tf = tm->find_function_by_name(ent.entry_name);
                                    opened.push_back(nir_push_if(&b_, nir_ieq_imm(&b_, tid, static_cast<int>(ti))));
                                    IftSidecarOverrides ov{};
                                    ov.dist = sc_t;
                                    ov.bary = sc_bary;
                                    ov.front_face = sc_ff;
                                    std::vector<AirVal> t_args;
                                    if (!build_ift_call_args(sig, *tf, ov, t_args)) return false;
                                    AirVal t_ret;
                                    if (!inline_call_target(*tm, *tf, t_args, UINT32_MAX, t_ret,
                                                            &ent.func_constants)) {
                                        return false;
                                    }
                                    nir_def *acc = t_ret.ssa ? t_ret.ssa
                                                             : (t_ret.is_agg && !t_ret.agg.empty() ? t_ret.agg[0].ssa : nullptr);
                                    if (acc) {
                                        if (acc->bit_size != 1u) acc = nir_ine_imm(&b_, acc, 0);
                                        nir_if *if_acc = nir_push_if(&b_, acc);
                                        commit_sidecar_hit(sc_t, nir_imm_bool(&b_, true));
                                        nir_pop_if(&b_, if_acc);
                                    }
                                    nir_push_else(&b_, opened.back());
                                }
                                for (auto it = opened.rbegin(); it != opened.rend(); ++it) {
                                    nir_pop_if(&b_, *it);
                                }
                            }
                            nir_push_else(&b_, if_mtri);
                            {
                                /* Motion AABB: invoke bound bounding_box IFT target and commit returned hit_t. */
                                std::vector<nir_if *> opened;
                                for (const auto &[ti, sig] : m_bbox_targets) {
                                    const auto &ent = (*ift_tbl)[ti];
                                    const AirModule *tm = ent.module.get();
                                    const AirFunction *tf = tm->find_function_by_name(ent.entry_name);
                                    opened.push_back(nir_push_if(&b_, nir_ieq_imm(&b_, tid, static_cast<int>(ti))));
                                    IftSidecarOverrides ov{};
                                    std::vector<AirVal> b_args;
                                    if (!build_ift_call_args(sig, *tf, ov, b_args)) return false;
                                    AirVal b_ret;
                                    if (!inline_call_target(*tm, *tf, b_args, UINT32_MAX, b_ret,
                                                            &ent.func_constants)) {
                                        return false;
                                    }
                                    nir_def *acc = nullptr;
                                    nir_def *hit_t = nullptr;
                                    if (!decode_bbox_ift_return(*tm, sig, *tf, b_ret, acc, hit_t)) return false;
                                    nir_if *if_acc = nir_push_if(&b_, acc);
                                    commit_sidecar_hit(hit_t, nir_imm_bool(&b_, false));
                                    nir_pop_if(&b_, if_acc);
                                    nir_push_else(&b_, opened.back());
                                }
                                for (auto it = opened.rbegin(); it != opened.rend(); ++it) {
                                    nir_pop_if(&b_, *it);
                                }
                            }
                            nir_pop_if(&b_, if_mtri);
                        } else {
                            commit_sidecar_hit(sc_t, is_motion ? sc_is_tri : nir_imm_bool(&b_, false));
                        }
                    }
                    nir_pop_if(&b_, if_hit);
                }
                if (is_motion && !is_curve) {
                    /* Mixed static + motion TLAS: confirm static hardware triangle candidates when
                     * the instance has no motion sidecar (blas_va == 0). */
                    nir_push_else(&b_, if_blas);
                    nir_def *cand_type = nir_rq_load(
                        &b_, 1, 32, &rq->def, .committed = false,
                        .ray_query_value = nir_ray_query_value_intersection_type);
                    nir_if *if_st_tri = nir_push_if(&b_, nir_ieq_imm(&b_, cand_type, 1));
                    nir_rq_confirm_intersection(&b_, &rq->def);
                    nir_pop_if(&b_, if_st_tri);
                }
                nir_pop_if(&b_, if_blas);
                if (if_rtmt) {
                    nir_pop_if(&b_, if_rtmt);
                }
            } else if (use_ift_remap) {
                nir_def *sbt_slot = nir_rq_load(
                    &b_, 1, 32, &rq->def, .committed = false,
                    .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
                nir_def *tid = load_vft_remap_target_id(ift_loc, sbt_slot);
                nir_def *cand_type = nir_rq_load(
                    &b_, 1, 32, &rq->def, .committed = false,
                    .ray_query_value = nir_ray_query_value_intersection_type);
                /* gm_mesa_aco_rt.cpp returns Metal intersection_type (1=triangle, 2=AABB)
                 * for both candidate and committed queries. */
                nir_def *is_cand_tri = nir_ieq_imm(&b_, cand_type, 1);

                std::vector<std::pair<size_t, IftTargetSig>> tri_targets;
                std::vector<std::pair<size_t, IftTargetSig>> bbox_targets;
                if (ift_tbl) {
                    for (size_t ti = 0; ti < ift_tbl->size(); ++ti) {
                        if ((*ift_tbl)[ti].is_empty_slot) continue;
                        const AirModule *tm = (*ift_tbl)[ti].module.get();
                        const AirFunction *tf =
                            tm ? tm->find_function_by_name((*ift_tbl)[ti].entry_name) : nullptr;
                        if (!tm || !tf || tf->is_declaration) {
                            return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                        "IFT remap target missing definition: " +
                                            (*ift_tbl)[ti].entry_name);
                        }
                        IftTargetSig sig = inspect_ift_target_sig(*tm, *tf);
                        if (sig.kind == IftTargetKind::BoundingBox ||
                            sig.kind == IftTargetKind::Curve) {
                            bbox_targets.emplace_back(ti, std::move(sig));
                        } else if (sig.kind == IftTargetKind::Triangle) {
                            tri_targets.emplace_back(ti, std::move(sig));
                        } else {
                            return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                        "IFT remap target missing !air.intersection tag: " +
                                            (*ift_tbl)[ti].entry_name);
                        }
                    }
                }

                nir_if *if_tri = nir_push_if(&b_, is_cand_tri);
                {
                    /* Triangle: empty (0xFFFFFFFF) or opaque override (0xFFFFFFFE) confirms. */
                    nir_def *is_empty =
                        nir_ieq_imm(&b_, tid, static_cast<int>(kGmNativeVftEmptySlot));
                    nir_def *is_opaque =
                        nir_ieq_imm(&b_, tid, static_cast<int>(kGmNativeIftOpaqueTriSlot));
                    nir_def *confirm_default = nir_ior(&b_, is_empty, is_opaque);
                    std::vector<nir_if *> opened;
                    opened.push_back(nir_push_if(&b_, confirm_default));
                    nir_rq_confirm_intersection(&b_, &rq->def);
                    nir_push_else(&b_, opened.back());
                    for (const auto &[ti, sig] : tri_targets) {
                        const auto &ent = (*ift_tbl)[ti];
                        const AirModule *tm = ent.module.get();
                        const AirFunction *tf = tm->find_function_by_name(ent.entry_name);
                        opened.push_back(nir_push_if(&b_, nir_ieq_imm(&b_, tid, static_cast<int>(ti))));
                        std::vector<AirVal> t_args;
                        if (!build_ift_call_args(sig, *tf, IftSidecarOverrides{}, t_args)) return false;
                        AirVal t_ret;
                        if (!inline_call_target(*tm, *tf, t_args, UINT32_MAX, t_ret,
                                                &ent.func_constants)) {
                            return false;
                        }
                        nir_def *acc = t_ret.ssa ? t_ret.ssa
                                                 : (t_ret.is_agg && !t_ret.agg.empty() ? t_ret.agg[0].ssa : nullptr);
                        if (acc) {
                            if (acc->bit_size != 1u) acc = nir_ine_imm(&b_, acc, 0);
                            nir_if *if_acc = nir_push_if(&b_, acc);
                            nir_rq_confirm_intersection(&b_, &rq->def);
                            nir_pop_if(&b_, if_acc);
                        }
                        nir_push_else(&b_, opened.back());
                    }
                    for (auto it = opened.rbegin(); it != opened.rend(); ++it) {
                        nir_pop_if(&b_, *it);
                    }
                }
                nir_push_else(&b_, if_tri);
                {
                    /* AABB: only bound bounding_box targets call generate_intersection;
                     * empty (0xFFFFFFFF) and opaque-tri (0xFFFFFFFE) safely miss. */
                    std::vector<nir_if *> opened;
                    for (const auto &[ti, sig] : bbox_targets) {
                        const auto &ent = (*ift_tbl)[ti];
                        const AirModule *tm = ent.module.get();
                        const AirFunction *tf = tm->find_function_by_name(ent.entry_name);
                        opened.push_back(nir_push_if(&b_, nir_ieq_imm(&b_, tid, static_cast<int>(ti))));
                        std::vector<AirVal> b_args;
                        if (!build_ift_call_args(sig, *tf, IftSidecarOverrides{}, b_args)) return false;
                        AirVal b_ret;
                        if (!inline_call_target(*tm, *tf, b_args, UINT32_MAX, b_ret,
                                                &ent.func_constants)) {
                            return false;
                        }
                        nir_def *acc = nullptr;
                        nir_def *hit_t = nullptr;
                        if (!decode_bbox_ift_return(*tm, sig, *tf, b_ret, acc, hit_t)) return false;
                        nir_if *if_acc = nir_push_if(&b_, acc);
                        nir_rq_generate_intersection(&b_, &rq->def, hit_t);
                        nir_pop_if(&b_, if_acc);
                        nir_push_else(&b_, opened.back());
                    }
                    for (auto it = opened.rbegin(); it != opened.rend(); ++it) {
                        nir_pop_if(&b_, *it);
                    }
                }
                nir_pop_if(&b_, if_tri);
            } else if (is_bbox || is_curve) {
                nir_def *cand_t = nir_rq_load(&b_, 1, 32, &rq->def,
                                              .committed = false,
                                              .ray_query_value = nir_ray_query_value_intersection_t);
                nir_rq_generate_intersection(&b_, &rq->def, cand_t);
            } else {
                nir_def *cand_type = nir_rq_load(
                    &b_, 1, 32, &rq->def, .committed = false,
                    .ray_query_value = nir_ray_query_value_intersection_type);
                nir_if *if_tri = nir_push_if(&b_, nir_ieq_imm(&b_, cand_type, 1));
                nir_rq_confirm_intersection(&b_, &rq->def);
                nir_pop_if(&b_, if_tri);
            }
        }
        nir_pop_loop(&b_, nullptr);
        return true;
    };

    // 5a. Apple real AIR one-shot intersector: @air.intersect.<tags>(origin, dir, tmin, tmax, as, [mask], [time], [ift], ...)
    if (starts_with(op, "air.intersect.")) {
        if (args.size() < 5) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " expects >= 5 arguments");
        }
        const bool is_bbox = contains(op, "bounding_box") || contains(op, "aabb");
        const bool is_curve = contains(op, "curve");
        const bool is_motion = contains(op, "motion");
        const bool is_inst_motion = contains(op, "instance_motion");
        const bool has_multi_level = contains(op, "multi_level_instancing") || contains(op, "multi_level");
        const bool has_single_instancing = !has_multi_level && contains(op, "instancing");
        const bool has_any_instancing = has_multi_level || has_single_instancing;
        const bool has_tri_data = contains(op, "triangle_data");
        const bool has_curve_data = contains(op, "curve_data");
        const bool has_world_space_data = contains(op, "world_space_data");
        if (is_bbox) meta_.rt_uses_bounding_box = true;
        else if (is_curve) meta_.rt_uses_curve = true;
        else meta_.rt_uses_triangle = true;
        if (is_motion) meta_.rt_uses_motion = true;

        auto arg_is_i1 = [&](size_t idx) -> bool {
            return idx < args.size() && !args[idx].is_ptr && args[idx].ssa &&
                   args[idx].ssa->num_components == 1u && args[idx].ssa->bit_size == 1u;
        };
        auto arg_is_scalar_i32 = [&](size_t idx) -> bool {
            return idx < args.size() && !args[idx].is_ptr && args[idx].ssa &&
                   args[idx].ssa->num_components == 1u && args[idx].ssa->bit_size == 32u &&
                   (args[idx].type_id >= cur_mod_->types.size() ||
                    cur_mod_->types[args[idx].type_id].kind == TypeKind::Integer);
        };
        auto arg_is_scalar_f32 = [&](size_t idx) -> bool {
            return idx < args.size() && !args[idx].is_ptr && args[idx].ssa &&
                   args[idx].ssa->num_components == 1u && args[idx].ssa->bit_size == 32u &&
                   args[idx].type_id < cur_mod_->types.size() &&
                   cur_mod_->types[args[idx].type_id].kind == TypeKind::Float;
        };

        /* Detect trailing intersection_params block (9 x i32 + 1 or 2 x i1). */
        const size_t param_count = has_any_instancing ? 11u : 10u;
        bool has_params_tail = false;
        size_t p_base = args.size();
        if (args.size() >= 5u + param_count) {
            const size_t cand_base = args.size() - param_count;
            bool ok = arg_is_i1(args.size() - 1u) &&
                      (!has_any_instancing || arg_is_i1(args.size() - 2u));
            for (size_t pi = 0; ok && pi < 9u; ++pi) {
                ok = arg_is_scalar_i32(cand_base + pi);
            }
            if (ok) {
                has_params_tail = true;
                p_base = cand_base;
            }
        }
        const size_t mid_end = has_params_tail ? p_base : args.size();

        nir_def *mask_raw = nullptr;
        nir_def *motion_time_val = nullptr;
        const AirVal *ift_arg = nullptr;
        size_t mlas_lv_idx = args.size();
        for (size_t ai = 5u; ai < mid_end; ++ai) {
            if (has_any_instancing && !mask_raw && arg_is_scalar_i32(ai)) {
                mask_raw = args[ai].ssa;
            } else if (is_motion && !motion_time_val && arg_is_scalar_f32(ai)) {
                motion_time_val = args[ai].ssa;
            } else if (!ift_arg && args[ai].is_ptr &&
                       args[ai].ptr.kind == PtrKind::IntersectionFuncTable) {
                ift_arg = &args[ai];
            } else if (has_multi_level && mlas_lv_idx == args.size() &&
                       !args[ai].is_ptr && args[ai].ssa &&
                       args[ai].ssa->num_components == 1u && args[ai].ssa->bit_size == 8u) {
                mlas_lv_idx = ai;
            }
        }

        uint32_t mlas_max_levels = 1u;
        if (has_multi_level) {
            mlas_max_levels = 2u;
            if (mlas_lv_idx < args.size() && args[mlas_lv_idx].ssa) {
                uint64_t lv = 0;
                if (eval_const_u64(args[mlas_lv_idx].ssa, lv) && lv >= 1u) {
                    mlas_max_levels = static_cast<uint32_t>(lv);
                }
            }
            if (mlas_max_levels > kGmNativeRtMaxMlasDepth) {
                return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                            name + ": max_levels " + std::to_string(mlas_max_levels) +
                                " exceeds GFX12 MLAS limit (" +
                                std::to_string(kGmNativeRtMaxMlasDepth) + ")");
            }
            meta_.rt_uses_multi_level = true;
            meta_.rt_mlas_levels = std::max(meta_.rt_mlas_levels, std::max(2u, mlas_max_levels));
        }

        nir_def *origin = args[0].ssa;
        nir_def *dir = args[1].ssa;
        nir_def *tmin = args[2].ssa;
        nir_def *tmax = args[3].ssa;
        nir_def *as_va = resolve_accel_va(args[4]);
        if (!origin || !dir || !tmin || !tmax || !as_va) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid operands");
        }
        if (origin->num_components < 3u || dir->num_components < 3u) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " origin/direction must be vec3");
        }
        if (origin->num_components > 3u) origin = nir_trim_vector(&b_, origin, 3);
        if (dir->num_components > 3u) dir = nir_trim_vector(&b_, dir, 3);

        nir_def *cull_mask = mask_raw ? nir_iand_imm(&b_, as_u32(mask_raw), 0xFF)
                                      : nir_imm_int(&b_, 0xFF);
        nir_def *is_ccw = nir_imm_false(&b_);
        nir_def *ray_flags = nir_imm_int(&b_, 0);
        const bool allow_sc_aabb =
            opts_.rt_enable_sidecar_curves_motion && (is_curve || is_motion);
        if (has_params_tail) {
            ray_flags = encode_air_intersection_params(p_base, has_any_instancing, &is_ccw,
                                                       allow_sc_aabb);
        }

        PointerRef rq_ref = make_new_rq("air_intersect");
        nir_deref_instr *rq = nir_build_deref_var(&b_, rq_ref.rq_var);
        nir_rq_initialize(&b_, &rq->def, as_va, ray_flags, cull_mask, origin, tmin, dir, tmax);
        if (motion_time_val && rq_ref.rq_motion_time_var) {
            nir_store_var(&b_, rq_ref.rq_motion_time_var, motion_time_val, 1);
        }

        if (!emit_oneshot_traversal_loop(rq_ref, rq, is_bbox, is_curve, is_motion,
                                         is_inst_motion, has_any_instancing,
                                         ray_flags, cull_mask, ift_arg)) {
            return false;
        }

        nir_def *htype = nir_rq_load(&b_, 1, 32, &rq->def, .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_type);
        nir_def *hit_t = nir_rq_load(&b_, 1, 32, &rq->def, .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_t);
        nir_def *prim_id = nir_rq_load(&b_, 1, 32, &rq->def, .committed = true,
                                       .ray_query_value = nir_ray_query_value_intersection_primitive_index);
        nir_def *geom_id = nir_rq_load(&b_, 1, 32, &rq->def, .committed = true,
                                       .ray_query_value = nir_ray_query_value_intersection_geometry_index);
        nir_def *bary = nir_rq_load(&b_, 2, 32, &rq->def, .committed = true,
                                    .ray_query_value = nir_ray_query_value_intersection_barycentrics);
        nir_def *front_face = nir_rq_load(&b_, 1, 1, &rq->def, .committed = true,
                                          .ray_query_value = nir_ray_query_value_intersection_front_face);
        nir_def *use_rtmt_hit = nullptr;
        if (rq_ref.rq_has_rtmt_override && rq_ref.rq_rtmt_used_var) {
            use_rtmt_hit = nir_iand(&b_, nir_ine_imm(&b_, htype, 0),
                                    nir_load_var(&b_, rq_ref.rq_rtmt_used_var));
        }
        if (is_curve) {
            /* Apple Metal intersection_type::curve is 3 (GFX12 BVH8 stores curves in AABB leaves = 2). */
            htype = nir_bcsel(&b_, nir_ieq_imm(&b_, htype, 2), nir_imm_int(&b_, 3), htype);
            if (rq_ref.rq_has_sidecar_curve_param && rq_ref.rq_curve_seg_id_var) {
                prim_id = nir_load_var(&b_, rq_ref.rq_curve_seg_id_var);
            }
        } else if (rq_ref.rq_has_sidecar_motion_hit && rq_ref.rq_motion_is_tri_var) {
            /* Motion triangles live in BVH8 AABB leaves (= 2): restore triangle hit type (= 1),
             * barycentrics, and CW front-face from sidecar Moller-Trumbore state. */
            nir_def *is_sc_tri = nir_iand(&b_, nir_ieq_imm(&b_, htype, 2),
                                          nir_load_var(&b_, rq_ref.rq_motion_is_tri_var));
            htype = nir_bcsel(&b_, is_sc_tri, nir_imm_int(&b_, 1), htype);
            if (rq_ref.rq_motion_bary_var) {
                bary = nir_bcsel(&b_, is_sc_tri, nir_load_var(&b_, rq_ref.rq_motion_bary_var), bary);
            }
            if (rq_ref.rq_motion_front_face_var) {
                front_face = nir_bcsel(&b_, is_sc_tri,
                                       nir_load_var(&b_, rq_ref.rq_motion_front_face_var), front_face);
            }
        }
        if (use_rtmt_hit) {
            htype = nir_bcsel(&b_, use_rtmt_hit, nir_load_var(&b_, rq_ref.rq_rtmt_htype_var), htype);
            prim_id = nir_bcsel(&b_, use_rtmt_hit, nir_load_var(&b_, rq_ref.rq_rtmt_prim_id_var), prim_id);
            geom_id = nir_bcsel(&b_, use_rtmt_hit, nir_load_var(&b_, rq_ref.rq_rtmt_geom_id_var), geom_id);
            bary = nir_bcsel(&b_, use_rtmt_hit, nir_load_var(&b_, rq_ref.rq_rtmt_bary_var), bary);
            front_face = nir_bcsel(&b_, use_rtmt_hit, nir_load_var(&b_, rq_ref.rq_rtmt_ff_var), front_face);
        }
        front_face = nir_ixor(&b_, front_face, is_ccw);

        nir_def *inst_id = nullptr;
        nir_def *user_inst_id = nullptr;
        nir_def *inst_level = nullptr;
        if (has_multi_level) {
            inst_level = nir_rq_load(&b_, 1, 32, &rq->def, .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_instance_level);
            /* Populate out_instance_ids (mlas_lv_idx + 1) and out_user_instance_ids (mlas_lv_idx + 2) per level. */
            auto write_level_ids = [&](size_t dst_idx, nir_ray_query_value qv) -> bool {
                if (dst_idx >= args.size()) return true;
                const AirVal &dst = args[dst_idx];
                if (!dst.is_ptr || dst.ptr.kind == PtrKind::Invalid || dst.ptr.is_null_or_dead_const)
                    return true;
                const uint32_t out_slots = (mlas_max_levels > 1u) ? (mlas_max_levels - 1u) : 1u;
                nir_if *if_hit = nir_push_if(&b_, nir_ine_imm(&b_, htype, 0));
                for (uint32_t lv = 0u; lv < out_slots; ++lv) {
                    nir_if *if_lv = nir_push_if(&b_, nir_ult(&b_, nir_imm_int(&b_, static_cast<int>(lv)), inst_level));
                    PointerRef ep = dst.ptr;
                    nir_def *base_off = ep.byte_offset ? as_u32(ep.byte_offset) : nir_imm_int(&b_, 0);
                    ep.byte_offset = nir_iadd_imm(&b_, base_off, static_cast<int>(lv * 4u));
                    AirVal elem{};
                    elem.ssa = nir_rq_load_at_level_amdx(
                        &b_, 1, 32, &rq->def, nir_imm_int(&b_, static_cast<int>(lv)),
                        .committed = true, .ray_query_value = qv);
                    if (!lower_store(ep, elem, 4u)) return false;
                    nir_pop_if(&b_, if_lv);
                }
                nir_pop_if(&b_, if_hit);
                return true;
            };
            const size_t out_inst_idx = (mlas_lv_idx < args.size()) ? (mlas_lv_idx + 1u) : 10u;
            const size_t out_user_idx = (mlas_lv_idx < args.size()) ? (mlas_lv_idx + 2u) : 11u;
            if (!write_level_ids(out_inst_idx, nir_ray_query_value_intersection_instance_id)) return false;
            if (!write_level_ids(out_user_idx, nir_ray_query_value_intersection_instance_custom_index)) return false;
        } else if (has_single_instancing) {
            inst_id = nir_rq_load(&b_, 1, 32, &rq->def, .committed = true,
                                  .ray_query_value = nir_ray_query_value_intersection_instance_id);
            user_inst_id = nir_rq_load(&b_, 1, 32, &rq->def, .committed = true,
                                       .ray_query_value = nir_ray_query_value_intersection_instance_custom_index);
        }

        if (inst.type_id < cur_mod_->types.size() &&
            cur_mod_->types[inst.type_id].kind == TypeKind::Struct) {
            const AirType &st = cur_mod_->types[inst.type_id];
            out.is_agg = true;
            out.type_id = inst.type_id;
            out.agg.resize(st.fields.size());
            // Apple AIR intersection_result struct layout:
            //   { i32 type, float distance, i32 primitive_id, i32 geometry_id,
            //     [ptr primitive_data],
            //     [i8 instance_count (multi_level) OR i32 instance_id, i32 user_instance_id (instancing)],
            //     [<2 x float> barycentrics, i1 front_facing (triangle_data)],
            //     [float curve_parameter (curve_data)],
            //     [float4x3 world_to_object, float4x3 object_to_world (world_space_data)] }
            size_t fi = 0;
            auto set_ssa = [&](size_t idx, nir_def *v) {
                if (idx >= st.fields.size()) return;
                out.agg[idx].type_id = st.fields[idx];
                out.agg[idx].ssa = v;
            };
            auto is_vec3_f32_tid = [&](uint32_t tid) -> bool {
                if (tid >= cur_mod_->types.size()) return false;
                const AirType &t = cur_mod_->types[tid];
                return t.kind == TypeKind::Vector && t.count == 3u &&
                       t.elem_type < cur_mod_->types.size() &&
                       cur_mod_->types[t.elem_type].kind == TypeKind::Float;
            };
            auto is_vec2_f32_tid = [&](uint32_t tid) -> bool {
                if (tid >= cur_mod_->types.size()) return false;
                const AirType &t = cur_mod_->types[tid];
                return t.kind == TypeKind::Vector && t.count == 2u &&
                       t.elem_type < cur_mod_->types.size() &&
                       cur_mod_->types[t.elem_type].kind == TypeKind::Float;
            };
            auto is_scalar_f32_tid = [&](uint32_t tid) -> bool {
                return tid < cur_mod_->types.size() &&
                       cur_mod_->types[tid].kind == TypeKind::Float;
            };
            auto load_mat_col = [&](bool is_otw, unsigned col) -> nir_def * {
                if (!has_any_instancing) {
                    return nir_imm_vec3(&b_, col == 0u ? 1.0f : 0.0f,
                                        col == 1u ? 1.0f : 0.0f,
                                        col == 2u ? 1.0f : 0.0f);
                }
                const nir_ray_query_value qv = is_otw
                                                   ? nir_ray_query_value_intersection_object_to_world
                                                   : nir_ray_query_value_intersection_world_to_object;
                nir_def *hw_col = nir_rq_load(&b_, 3, 32, &rq->def, .column = col, .committed = true,
                                              .ray_query_value = qv);
                if (use_rtmt_hit && col < 4u) {
                    nir_variable *mv = is_otw ? rq_ref.rq_rtmt_otw_var[col]
                                              : rq_ref.rq_rtmt_wto_var[col];
                    if (mv) {
                        return nir_bcsel(&b_, use_rtmt_hit, nir_load_var(&b_, mv), hw_col);
                    }
                }
                return hw_col;
            };
            auto try_build_mat4x3 = [&](uint32_t tid, bool is_otw, AirVal &dst) -> bool {
                if (tid >= cur_mod_->types.size()) return false;
                const AirType &t = cur_mod_->types[tid];
                if (t.kind == TypeKind::Array && t.count == 4u && is_vec3_f32_tid(t.elem_type)) {
                    dst = AirVal{};
                    dst.type_id = tid;
                    dst.is_agg = true;
                    dst.agg.resize(4u);
                    for (unsigned c = 0u; c < 4u; ++c) {
                        dst.agg[c].type_id = t.elem_type;
                        dst.agg[c].ssa = load_mat_col(is_otw, c);
                    }
                    return true;
                }
                if (t.kind == TypeKind::Struct && t.fields.size() == 4u &&
                    is_vec3_f32_tid(t.fields[0]) && is_vec3_f32_tid(t.fields[1]) &&
                    is_vec3_f32_tid(t.fields[2]) && is_vec3_f32_tid(t.fields[3])) {
                    dst = AirVal{};
                    dst.type_id = tid;
                    dst.is_agg = true;
                    dst.agg.resize(4u);
                    for (unsigned c = 0u; c < 4u; ++c) {
                        dst.agg[c].type_id = t.fields[c];
                        dst.agg[c].ssa = load_mat_col(is_otw, c);
                    }
                    return true;
                }
                if (t.kind == TypeKind::Struct && t.fields.size() == 1u) {
                    AirVal inner;
                    const uint32_t f0 = t.fields[0];
                    if (f0 < cur_mod_->types.size() && cur_mod_->types[f0].kind == TypeKind::Array &&
                        cur_mod_->types[f0].count == 4u &&
                        is_vec3_f32_tid(cur_mod_->types[f0].elem_type)) {
                        inner.type_id = f0;
                        inner.is_agg = true;
                        inner.agg.resize(4u);
                        for (unsigned c = 0u; c < 4u; ++c) {
                            inner.agg[c].type_id = cur_mod_->types[f0].elem_type;
                            inner.agg[c].ssa = load_mat_col(is_otw, c);
                        }
                        dst = AirVal{};
                        dst.type_id = tid;
                        dst.is_agg = true;
                        dst.agg.push_back(std::move(inner));
                        return true;
                    }
                }
                return false;
            };

            if (fi < st.fields.size()) set_ssa(fi++, htype);
            if (fi < st.fields.size()) set_ssa(fi++, hit_t);
            if (fi < st.fields.size()) set_ssa(fi++, prim_id);
            if (fi < st.fields.size()) set_ssa(fi++, geom_id);
            if (fi < st.fields.size() && st.fields[fi] < cur_mod_->types.size() &&
                cur_mod_->types[st.fields[fi]].kind == TypeKind::Pointer) {
                out.agg[fi].type_id = st.fields[fi];
                out.agg[fi].is_ptr = true;
                out.agg[fi].ptr.kind = PtrKind::GlobalAddr;
                out.agg[fi].ptr.global_va = nir_imm_int64(&b_, 0);
                out.agg[fi].ptr.byte_offset = nir_imm_int(&b_, 0);
                ++fi;
            }
            if (has_multi_level) {
                if (fi < st.fields.size()) {
                    set_ssa(fi, cast_sysval_to_type(inst_level, st.fields[fi]));
                    ++fi;
                }
            } else if (has_single_instancing) {
                if (fi < st.fields.size()) set_ssa(fi++, inst_id);
                if (fi < st.fields.size()) set_ssa(fi++, user_inst_id);
            }

            /* Populate optional tag-dependent tail fields (triangle_data, curve_data, world_space_data)
             * by matching their LLVM IR field types so any tag ordering works cleanly. */
            bool filled_tri = !has_tri_data;
            bool filled_curve = !has_curve_data;
            uint32_t world_mats_filled = 0u;
            while (fi < st.fields.size()) {
                const uint32_t ftid = st.fields[fi];
                if (!filled_tri && is_vec2_f32_tid(ftid)) {
                    set_ssa(fi++, bary);
                    if (fi < st.fields.size()) set_ssa(fi++, front_face);
                    filled_tri = true;
                    continue;
                }
                if (!filled_curve && is_scalar_f32_tid(ftid)) {
                    nir_def *cparam = (rq_ref.rq_has_sidecar_curve_param && rq_ref.rq_curve_param_var)
                                          ? nir_load_var(&b_, rq_ref.rq_curve_param_var)
                                          : nir_fsat(&b_, nir_channel(&b_, bary, 0));
                    set_ssa(fi++, cparam);
                    filled_curve = true;
                    continue;
                }
                if (has_world_space_data && world_mats_filled < 2u) {
                    /* Verified on macOS 26.7 metalfe: world_space_data emits world_to_object_transform
                     * FIRST (fields 9..12) and object_to_world_transform SECOND (fields 13..16). */
                    const bool is_otw = (world_mats_filled == 1u);
                    AirVal mat_val;
                    if (try_build_mat4x3(ftid, is_otw, mat_val)) {
                        out.agg[fi++] = std::move(mat_val);
                        ++world_mats_filled;
                        continue;
                    }
                    if (fi + 3u < st.fields.size() &&
                        is_vec3_f32_tid(st.fields[fi]) && is_vec3_f32_tid(st.fields[fi + 1u]) &&
                        is_vec3_f32_tid(st.fields[fi + 2u]) && is_vec3_f32_tid(st.fields[fi + 3u])) {
                        for (unsigned c = 0u; c < 4u; ++c) {
                            set_ssa(fi++, load_mat_col(is_otw, c));
                        }
                        ++world_mats_filled;
                        continue;
                    }
                }
                out.agg[fi] = make_zero_val(ftid);
                ++fi;
            }
            return true;
        }
        out.ssa = hit_t;
        return true;
    }

    // 5b. Apple real AIR intersection_query<tags...>: @air.<op>_intersection_query[.<tags>]
    {
        constexpr const char kIqSuffix[] = "_intersection_query";
        const size_t iq_pos = starts_with(op, "air.") ? op.find(kIqSuffix) : std::string::npos;
        const size_t iq_after = (iq_pos != std::string::npos) ? (iq_pos + sizeof(kIqSuffix) - 1u) : 0u;
        if (iq_pos != std::string::npos && (iq_after == op.size() || op[iq_after] == '.')) {
            const std::string iq_op = op.substr(4u, iq_pos - 4u);
            const std::string iq_tags = (iq_after < op.size()) ? op.substr(iq_after + 1u) : std::string{};
            auto has_iq_tag = [&](const char *tag) -> bool {
                const size_t tlen = std::strlen(tag);
                size_t p = 0u;
                while (p < iq_tags.size()) {
                    const size_t dot = iq_tags.find('.', p);
                    const size_t end = (dot == std::string::npos) ? iq_tags.size() : dot;
                    if (end - p == tlen && iq_tags.compare(p, tlen, tag) == 0) return true;
                    if (dot == std::string::npos) break;
                    p = dot + 1u;
                }
                return false;
            };
            const bool has_multi_level = has_iq_tag("multi_level_instancing");
            const bool has_instancing = has_multi_level || has_iq_tag("instancing");
            const bool has_motion_tag =
                has_iq_tag("motion_data") || has_iq_tag("primitive_motion") || has_iq_tag("instance_motion");
            if (has_iq_tag("triangle_data")) meta_.rt_uses_triangle = true;
            if (has_iq_tag("curve_data")) meta_.rt_uses_curve = true;
            if (has_motion_tag) meta_.rt_uses_motion = true;
            if (has_multi_level) {
                meta_.rt_uses_multi_level = true;
                if (meta_.rt_mlas_levels < 2u) meta_.rt_mlas_levels = 2u;
            }

            auto validate_mlas_level_arg = [&](size_t idx) -> bool {
                if (!has_multi_level || idx >= args.size() || !args[idx].ssa) return true;
                uint64_t lv = 0;
                if (eval_const_u64(args[idx].ssa, lv) && lv >= 1u) {
                    if (lv > kGmNativeRtMaxMlasDepth) {
                        return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                                    name + ": max_levels " + std::to_string(lv) +
                                        " exceeds GFX12 MLAS limit (" +
                                        std::to_string(kGmNativeRtMaxMlasDepth) + ")");
                    }
                    meta_.rt_mlas_levels = std::max(meta_.rt_mlas_levels,
                                                    std::max(2u, static_cast<uint32_t>(lv)));
                }
                return true;
            };

            if (iq_op == "allocate") {
                if (!validate_mlas_level_arg(0u)) return false;
                out.is_ptr = true;
                out.ptr = make_new_rq("iq");
                return true;
            }

            if (args.empty()) {
                return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing intersection_query handle");
            }
            nir_deref_instr *rq = resolve_rq_deref(args[0]);
            if (!rq) {
                return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid intersection_query handle");
            }

            if (iq_op == "deallocate") {
                return true;
            }
            if (iq_op == "reset") {
                if (args.size() < 6u) {
                    return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " expects >= 6 arguments");
                }
                nir_def *origin = args[1].ssa;
                nir_def *dir = args[2].ssa;
                nir_def *tmin = args[3].ssa;
                nir_def *tmax = args[4].ssa;
                nir_def *as_va = resolve_accel_va(args[5]);
                if (!origin || !dir || !tmin || !tmax || !as_va) {
                    return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid ray/AS operands");
                }
                if (origin->num_components < 3u || dir->num_components < 3u) {
                    return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " origin/direction must be vec3");
                }
                if (origin->num_components > 3u) origin = nir_trim_vector(&b_, origin, 3);
                if (dir->num_components > 3u) dir = nir_trim_vector(&b_, dir, 3);

                nir_def *cull_mask = nir_imm_int(&b_, 0xFF);
                size_t p_base = 6u;
                if (has_instancing && p_base < args.size() && args[p_base].ssa) {
                    cull_mask = nir_iand_imm(&b_, as_u32(args[p_base].ssa), 0xFF);
                    ++p_base;
                }
                if (has_motion_tag && p_base < args.size() && args[p_base].ssa &&
                    args[p_base].type_id < cur_mod_->types.size() &&
                    cur_mod_->types[args[p_base].type_id].kind == TypeKind::Float) {
                    if (args[0].ptr.rq_motion_time_var) {
                        nir_store_var(&b_, args[0].ptr.rq_motion_time_var, args[p_base].ssa, 1);
                    }
                    ++p_base;
                }
                nir_def *is_ccw = nir_imm_false(&b_);
                nir_def *ray_flags = encode_air_intersection_params(
                    p_base, has_instancing, &is_ccw,
                    opts_.rt_enable_sidecar_curves_motion && (has_iq_tag("curve_data") || has_motion_tag));
                if (args[0].ptr.rq_winding_ccw_var) {
                    nir_store_var(&b_, args[0].ptr.rq_winding_ccw_var, is_ccw, 1);
                }
                nir_rq_initialize(&b_, &rq->def, as_va, ray_flags, cull_mask,
                                  origin, tmin, dir, tmax);
                return true;
            }
            if (iq_op == "next") {
                if (!validate_mlas_level_arg(1u)) return false;
                nir_def *cont = nir_rq_proceed(&b_, 1, &rq->def);
                out.ssa = cast_sysval_to_type(cont, inst.type_id);
                return true;
            }
            if (iq_op == "abort") {
                nir_rq_terminate(&b_, &rq->def);
                return true;
            }
            if (iq_op == "commit_triangle_intersection") {
                meta_.rt_uses_triangle = true;
                nir_rq_confirm_intersection(&b_, &rq->def);
                return true;
            }
            if (iq_op == "commit_bounding_box_intersection" ||
                iq_op == "commit_curve_intersection") {
                if (args.size() < 2u || !args[1].ssa) {
                    return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing hit distance");
                }
                if (iq_op == "commit_curve_intersection") meta_.rt_uses_curve = true;
                else meta_.rt_uses_bounding_box = true;
                nir_rq_generate_intersection(&b_, &rq->def, args[1].ssa);
                return true;
            }

            const bool committed =
                starts_with(iq_op, "get_committed_") || starts_with(iq_op, "is_committed_");
            auto emit_iq_load = [&](nir_ray_query_value qv, unsigned nc, unsigned bs) -> bool {
                nir_def *v = nir_rq_load(&b_, nc, bs, &rq->def, .committed = committed,
                                         .ray_query_value = qv);
                if (nc == 1u && inst.type_id < cur_mod_->types.size() &&
                    cur_mod_->types[inst.type_id].kind == TypeKind::Integer) {
                    out.ssa = cast_sysval_to_type(v, inst.type_id);
                } else {
                    out.ssa = v;
                }
                return true;
            };
            auto emit_iq_load_level = [&](nir_ray_query_value qv, nir_def *lvl_def) -> bool {
                meta_.rt_uses_multi_level = true;
                meta_.rt_mlas_levels = std::max(meta_.rt_mlas_levels, 2u);
                nir_def *v = nir_rq_load_at_level_amdx(
                    &b_, 1, 32, &rq->def, as_u32(lvl_def), .committed = committed,
                    .ray_query_value = qv);
                out.ssa = cast_sysval_to_type(v, inst.type_id);
                return true;
            };

            if (iq_op == "get_candidate_intersection_type" ||
                iq_op == "get_committed_intersection_type") {
                return emit_iq_load(nir_ray_query_value_intersection_type, 1, 32);
            }
            if (iq_op == "get_candidate_triangle_distance" ||
                iq_op == "get_candidate_curve_distance" ||
                iq_op == "get_committed_distance") {
                return emit_iq_load(nir_ray_query_value_intersection_t, 1, 32);
            }
            if (iq_op == "get_candidate_triangle_barycentric_coord" ||
                iq_op == "get_committed_triangle_barycentric_coord") {
                meta_.rt_uses_triangle = true;
                return emit_iq_load(nir_ray_query_value_intersection_barycentrics, 2, 32);
            }
            if (iq_op == "is_candidate_triangle_front_facing" ||
                iq_op == "is_committed_triangle_front_facing") {
                meta_.rt_uses_triangle = true;
                nir_def *ff = nir_rq_load(&b_, 1, 1, &rq->def, .committed = committed,
                                          .ray_query_value = nir_ray_query_value_intersection_front_face);
                if (args[0].ptr.rq_winding_ccw_var) {
                    ff = nir_ixor(&b_, ff, nir_load_var(&b_, args[0].ptr.rq_winding_ccw_var));
                }
                out.ssa = cast_sysval_to_type(ff, inst.type_id);
                return true;
            }
            if (iq_op == "is_candidate_non_opaque_bounding_box") {
                meta_.rt_uses_bounding_box = true;
                nir_def *opq = nir_rq_load(
                    &b_, 1, 1, &rq->def, .committed = false,
                    .ray_query_value = nir_ray_query_value_intersection_candidate_aabb_opaque);
                out.ssa = cast_sysval_to_type(nir_inot(&b_, opq), inst.type_id);
                return true;
            }
            if (iq_op == "get_candidate_primitive_id" || iq_op == "get_committed_primitive_id") {
                return emit_iq_load(nir_ray_query_value_intersection_primitive_index, 1, 32);
            }
            if (iq_op == "get_candidate_geometry_id" || iq_op == "get_committed_geometry_id") {
                return emit_iq_load(nir_ray_query_value_intersection_geometry_index, 1, 32);
            }
            if (iq_op == "get_candidate_instance_id" || iq_op == "get_committed_instance_id") {
                if (args.size() >= 2u && args[1].ssa) {
                    return emit_iq_load_level(nir_ray_query_value_intersection_instance_id, args[1].ssa);
                }
                if (!has_instancing) {
                    out.ssa = cast_sysval_to_type(nir_imm_int(&b_, 0), inst.type_id);
                    return true;
                }
                return emit_iq_load(nir_ray_query_value_intersection_instance_id, 1, 32);
            }
            if (iq_op == "get_candidate_user_instance_id" ||
                iq_op == "get_committed_user_instance_id") {
                if (args.size() >= 2u && args[1].ssa) {
                    return emit_iq_load_level(nir_ray_query_value_intersection_instance_custom_index,
                                              args[1].ssa);
                }
                if (!has_instancing) {
                    out.ssa = cast_sysval_to_type(nir_imm_int(&b_, 0), inst.type_id);
                    return true;
                }
                return emit_iq_load(nir_ray_query_value_intersection_instance_custom_index, 1, 32);
            }
            if (iq_op == "get_candidate_instance_id_at_level" ||
                iq_op == "get_committed_instance_id_at_level") {
                if (args.size() < 2u || !args[1].ssa) {
                    return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing MLAS level operand");
                }
                return emit_iq_load_level(nir_ray_query_value_intersection_instance_id, args[1].ssa);
            }
            if (iq_op == "get_candidate_user_instance_id_at_level" ||
                iq_op == "get_committed_user_instance_id_at_level") {
                if (args.size() < 2u || !args[1].ssa) {
                    return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing MLAS level operand");
                }
                return emit_iq_load_level(nir_ray_query_value_intersection_instance_custom_index,
                                          args[1].ssa);
            }
            if (iq_op == "get_candidate_instance_count" ||
                iq_op == "get_committed_instance_count") {
                if (!has_instancing) {
                    out.ssa = cast_sysval_to_type(nir_imm_int(&b_, 0), inst.type_id);
                    return true;
                }
                return emit_iq_load(nir_ray_query_value_intersection_instance_level, 1, 32);
            }
            if (iq_op == "get_candidate_ray_origin") {
                return emit_iq_load(has_instancing
                                        ? nir_ray_query_value_intersection_object_ray_origin
                                        : nir_ray_query_value_world_ray_origin,
                                    3, 32);
            }
            if (iq_op == "get_candidate_ray_direction") {
                return emit_iq_load(has_instancing
                                        ? nir_ray_query_value_intersection_object_ray_direction
                                        : nir_ray_query_value_world_ray_direction,
                                    3, 32);
            }
            if (iq_op == "get_world_space_ray_origin") {
                return emit_iq_load(nir_ray_query_value_world_ray_origin, 3, 32);
            }
            if (iq_op == "get_world_space_ray_direction") {
                return emit_iq_load(nir_ray_query_value_world_ray_direction, 3, 32);
            }
            if (iq_op == "get_ray_min_distance") {
                return emit_iq_load(nir_ray_query_value_tmin, 1, 32);
            }
            if (iq_op == "get_candidate_curve_parameter" ||
                iq_op == "get_committed_curve_parameter") {
                meta_.rt_uses_curve = true;
                if (opts_.rt_enable_sidecar_curves_motion) {
                    if (!args[0].ptr.rq_has_sidecar_curve_param || !args[0].ptr.rq_curve_param_var) {
                        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                    "UNSUPPORTED(RT04 sidecar: get_curve_parameter requires sidecar curve intersector write)");
                    }
                    out.ssa = nir_load_var(&b_, args[0].ptr.rq_curve_param_var);
                    return true;
                }
                nir_def *bary = nir_rq_load(&b_, 2, 32, &rq->def, .committed = committed,
                                            .ray_query_value = nir_ray_query_value_intersection_barycentrics);
                out.ssa = nir_fsat(&b_, nir_channel(&b_, bary, 0));
                return true;
            }
            if (iq_op == "get_candidate_object_to_world_transform" ||
                iq_op == "get_committed_object_to_world_transform" ||
                iq_op == "get_candidate_world_to_object_transform" ||
                iq_op == "get_committed_world_to_object_transform") {
                const bool is_otw = contains(iq_op, "object_to_world");
                const nir_ray_query_value qv = is_otw
                                                   ? nir_ray_query_value_intersection_object_to_world
                                                   : nir_ray_query_value_intersection_world_to_object;
                const bool use_level = (args.size() >= 2u && args[1].ssa != nullptr);
                if (use_level) {
                    meta_.rt_uses_multi_level = true;
                    meta_.rt_mlas_levels = std::max(meta_.rt_mlas_levels, 2u);
                }
                auto load_col = [&](unsigned col) -> nir_def * {
                    if (!has_instancing) {
                        return nir_imm_vec3(&b_, col == 0u ? 1.0f : 0.0f,
                                            col == 1u ? 1.0f : 0.0f,
                                            col == 2u ? 1.0f : 0.0f);
                    }
                    if (use_level) {
                        return nir_rq_load_at_level_amdx(
                            &b_, 3, 32, &rq->def, as_u32(args[1].ssa),
                            .column = col, .committed = committed, .ray_query_value = qv);
                    }
                    return nir_rq_load(&b_, 3, 32, &rq->def, .column = col,
                                       .committed = committed, .ray_query_value = qv);
                };
                if (inst.type_id < cur_mod_->types.size() &&
                    cur_mod_->types[inst.type_id].kind == TypeKind::Struct) {
                    const AirType &st = cur_mod_->types[inst.type_id];
                    out.is_agg = true;
                    out.type_id = inst.type_id;
                    out.agg.resize(st.fields.size());
                    for (size_t c = 0; c < st.fields.size(); ++c) {
                        out.agg[c].type_id = st.fields[c];
                        out.agg[c].ssa = (c < 4u) ? load_col(static_cast<unsigned>(c))
                                                  : nir_imm_vec3(&b_, 0.0f, 0.0f, 0.0f);
                    }
                    return true;
                }
                out.ssa = load_col(0u);
                return true;
            }
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "UNSUPPORTED(intersection_query: " + name + ")");
        }
    }

    // 5. One-shot intersector::intersect helpers (triangle / bounding_box / curve / motion)
    if (starts_with(op, "air.intersector_intersect") ||
        op == "air.intersect_triangle" || op == "air.intersect_bounding_box" ||
        op == "air.intersect_curve" || starts_with(op, "air.intersect_motion")) {
        if (args.size() < 7) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " expects >= 7 arguments");
        }
        const bool is_bbox = contains(op, "bounding_box") || contains(op, "aabb");
        const bool is_curve = contains(op, "curve");
        const bool is_motion = contains(op, "motion");
        const bool is_inst_motion =
            is_motion && (contains(op, "instance_motion") || contains(op, "motion_inst"));
        if (is_bbox) meta_.rt_uses_bounding_box = true;
        else if (is_curve) meta_.rt_uses_curve = true;
        else meta_.rt_uses_triangle = true;
        if (is_motion) meta_.rt_uses_motion = true;

        nir_def *as_va = resolve_accel_va(args[0]);
        if (!as_va || !args[1].ssa || !args[2].ssa || !args[3].ssa ||
            !args[4].ssa || !args[5].ssa || !args[6].ssa) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid operands");
        }
        nir_def *origin = args[3].ssa;
        nir_def *dir = args[5].ssa;
        if (origin->num_components < 3u || dir->num_components < 3u) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " origin/direction must be vec3");
        }
        if (origin->num_components > 3u) origin = nir_trim_vector(&b_, origin, 3);
        if (dir->num_components > 3u) dir = nir_trim_vector(&b_, dir, 3);

        PointerRef rq_ref = make_new_rq("oneshot");
        nir_deref_instr *rq = nir_build_deref_var(&b_, rq_ref.rq_var);
        nir_rq_initialize(&b_, &rq->def, as_va, as_u32(args[1].ssa), as_u32(args[2].ssa),
                          origin, args[4].ssa, dir, args[6].ssa);
        if (is_motion && args.size() >= 8 && args[7].ssa) {
            nir_store_var(&b_, rq_ref.rq_motion_time_var, args[7].ssa, 1);
        }

        const AirVal *ift_arg = nullptr;
        for (size_t ai = 7; ai < args.size(); ++ai) {
            if (args[ai].is_ptr && args[ai].ptr.kind == PtrKind::IntersectionFuncTable) {
                ift_arg = &args[ai];
                break;
            }
        }
        nir_def *oneshot_flags = as_u32(args[1].ssa);
        nir_def *oneshot_mask = nir_iand_imm(&b_, as_u32(args[2].ssa), 0xFF);
        if (!emit_oneshot_traversal_loop(rq_ref, rq, is_bbox, is_curve, is_motion,
                                         is_inst_motion, true, oneshot_flags, oneshot_mask,
                                         ift_arg)) {
            return false;
        }

        nir_def *hit_t = nir_rq_load(&b_, 1, 32, &rq->def,
                                     .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_t);
        uint32_t rnc = 1u, rbs = 32u;
        bool rfp = true;
        get_vec_info(inst.type_id, rnc, rbs, rfp);
        if (rnc == 4u) {
            nir_def *htype = nir_rq_load(&b_, 1, 32, &rq->def,
                                         .committed = true,
                                         .ray_query_value = nir_ray_query_value_intersection_type);
            nir_def *bary = nir_rq_load(&b_, 2, 32, &rq->def,
                                        .committed = true,
                                        .ray_query_value = nir_ray_query_value_intersection_barycentrics);
            if (rq_ref.rq_has_rtmt_override && rq_ref.rq_rtmt_used_var) {
                nir_def *use_rtmt = nir_iand(&b_, nir_ine_imm(&b_, htype, 0),
                                             nir_load_var(&b_, rq_ref.rq_rtmt_used_var));
                htype = nir_bcsel(&b_, use_rtmt, nir_load_var(&b_, rq_ref.rq_rtmt_htype_var), htype);
                bary = nir_bcsel(&b_, use_rtmt, nir_load_var(&b_, rq_ref.rq_rtmt_bary_var), bary);
            }
            out.ssa = nir_vec4(&b_, nir_u2f32(&b_, htype), hit_t,
                               nir_channel(&b_, bary, 0), nir_channel(&b_, bary, 1));
        } else {
            out.ssa = hit_t;
        }
        return true;
    }

    // 6. Ray query control & payload query intrinsics (arg[0] is RayQuery)
    if (args.empty()) return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing ray query handle");
    nir_deref_instr *rq = resolve_rq_deref(args[0]);
    if (!rq) return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid ray query handle");

    if (op == "air.ray_proceed" || op == "air.intersector_proceed" ||
        op == "air.intersect_proceed" || op == "air.ray_query_proceed") {
        nir_def *cont = nir_rq_proceed(&b_, 1, &rq->def);
        out.ssa = cast_sysval_to_type(cont, inst.type_id);
        return true;
    }
    if (op == "air.ray_terminate" || op == "air.intersector_terminate" ||
        op == "air.intersect_terminate") {
        nir_rq_terminate(&b_, &rq->def);
        return true;
    }
    if (op == "air.ray_confirm_intersection" || op == "air.intersect_confirm_intersection" ||
        op == "air.intersector_accept_intersection") {
        nir_rq_confirm_intersection(&b_, &rq->def);
        return true;
    }
    if (op == "air.ray_generate_intersection" || op == "air.intersect_generate_intersection" ||
        op == "air.intersector_commit_bounding_box_intersection") {
        if (args.size() < 2 || !args[1].ssa) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing hit distance");
        }
        meta_.rt_uses_bounding_box = true;
        nir_rq_generate_intersection(&b_, &rq->def, args[1].ssa);
        return true;
    }
    if (op == "air.ray_set_motion_time" || op == "air.intersect_set_motion_time") {
        if (args.size() < 2 || !args[1].ssa || !args[0].ptr.rq_motion_time_var) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid motion time operand");
        }
        meta_.rt_uses_motion = true;
        nir_store_var(&b_, args[0].ptr.rq_motion_time_var, args[1].ssa, 1);
        return true;
    }
    if (op == "air.ray_get_motion_time" || op == "air.intersect_get_motion_time") {
        meta_.rt_uses_motion = true;
        out.ssa = args[0].ptr.rq_motion_time_var
                      ? nir_load_var(&b_, args[0].ptr.rq_motion_time_var)
                      : nir_imm_float(&b_, 0.0f);
        return true;
    }

    const bool committed = !contains(op, "candidate");

    // Multi-level MLAS instance ID query at explicit level
    if (starts_with(op, "air.intersect_get_instance_id_at_level") ||
        starts_with(op, "air.ray_get_instance_id_at_level")) {
        if (args.size() < 2 || !args[1].ssa) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing MLAS level operand");
        }
        meta_.rt_uses_multi_level = true;
        meta_.rt_mlas_levels = std::max(meta_.rt_mlas_levels, 2u);
        nir_def *v = nir_rq_load_at_level_amdx(
            &b_, 1, 32, &rq->def, as_u32(args[1].ssa),
            .committed = committed,
            .ray_query_value = nir_ray_query_value_intersection_instance_id);
        out.ssa = cast_sysval_to_type(v, inst.type_id);
        return true;
    }

    // Standard ray query payload loads
    auto emit_rq_load = [&](nir_ray_query_value qv, unsigned nc, unsigned bs,
                            unsigned col = 0u) -> bool {
        nir_def *v = nir_rq_load(&b_, nc, bs, &rq->def,
                                 .column = col, .committed = committed,
                                 .ray_query_value = qv);
        if (nc == 1u && bs != 32u && cur_mod_->types[inst.type_id].kind == TypeKind::Integer) {
            out.ssa = cast_sysval_to_type(v, inst.type_id);
        } else {
            out.ssa = v;
        }
        return true;
    };

    if (starts_with(op, "air.intersect_get_type") ||
        starts_with(op, "air.ray_get_intersection_type")) {
        return emit_rq_load(nir_ray_query_value_intersection_type, 1, 32);
    }
    if (starts_with(op, "air.intersect_get_distance") ||
        starts_with(op, "air.ray_get_distance")) {
        return emit_rq_load(nir_ray_query_value_intersection_t, 1, 32);
    }
    if (starts_with(op, "air.intersect_get_barycentric") ||
        starts_with(op, "air.ray_get_triangle_barycentric")) {
        meta_.rt_uses_triangle = true;
        return emit_rq_load(nir_ray_query_value_intersection_barycentrics, 2, 32);
    }
    if (starts_with(op, "air.intersect_get_curve_parameter") ||
        starts_with(op, "air.ray_get_curve_parameter")) {
        meta_.rt_uses_curve = true;
        if (opts_.rt_enable_sidecar_curves_motion) {
            if (!args[0].ptr.rq_has_sidecar_curve_param || !args[0].ptr.rq_curve_param_var) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(RT04 sidecar: get_curve_parameter requires sidecar curve intersector write)");
            }
            out.ssa = nir_load_var(&b_, args[0].ptr.rq_curve_param_var);
            return true;
        }
        nir_def *bary = nir_rq_load(&b_, 2, 32, &rq->def,
                                    .committed = committed,
                                    .ray_query_value = nir_ray_query_value_intersection_barycentrics);
        out.ssa = nir_fsat(&b_, nir_channel(&b_, bary, 0));
        return true;
    }
    if (starts_with(op, "air.intersect_get_front_facing") ||
        starts_with(op, "air.ray_get_triangle_front_facing")) {
        meta_.rt_uses_triangle = true;
        return emit_rq_load(nir_ray_query_value_intersection_front_face, 1, 1);
    }
    if (starts_with(op, "air.intersect_get_primitive_id") ||
        starts_with(op, "air.ray_get_primitive_id")) {
        return emit_rq_load(nir_ray_query_value_intersection_primitive_index, 1, 32);
    }
    if (starts_with(op, "air.intersect_get_geometry_id") ||
        starts_with(op, "air.ray_get_geometry_id")) {
        return emit_rq_load(nir_ray_query_value_intersection_geometry_index, 1, 32);
    }
    if (starts_with(op, "air.intersect_get_user_instance_id") ||
        starts_with(op, "air.ray_get_user_instance_id")) {
        return emit_rq_load(nir_ray_query_value_intersection_instance_custom_index, 1, 32);
    }
    if (starts_with(op, "air.intersect_get_instance_id") ||
        starts_with(op, "air.ray_get_instance_id")) {
        return emit_rq_load(nir_ray_query_value_intersection_instance_id, 1, 32);
    }
    if (starts_with(op, "air.intersect_get_instance_level") ||
        starts_with(op, "air.ray_get_instance_level")) {
        meta_.rt_uses_multi_level = true;
        return emit_rq_load(nir_ray_query_value_intersection_instance_level, 1, 32);
    }
    if (starts_with(op, "air.intersect_get_object_ray_origin")) {
        return emit_rq_load(nir_ray_query_value_intersection_object_ray_origin, 3, 32);
    }
    if (starts_with(op, "air.intersect_get_object_ray_direction")) {
        return emit_rq_load(nir_ray_query_value_intersection_object_ray_direction, 3, 32);
    }
    if (starts_with(op, "air.intersect_get_world_ray_origin") ||
        starts_with(op, "air.ray_get_origin")) {
        return emit_rq_load(nir_ray_query_value_world_ray_origin, 3, 32);
    }
    if (starts_with(op, "air.intersect_get_world_ray_direction") ||
        starts_with(op, "air.ray_get_direction")) {
        return emit_rq_load(nir_ray_query_value_world_ray_direction, 3, 32);
    }
    if (starts_with(op, "air.ray_get_tmin")) {
        return emit_rq_load(nir_ray_query_value_tmin, 1, 32);
    }
    if (starts_with(op, "air.intersect_get_candidate_aabb_opaque")) {
        meta_.rt_uses_bounding_box = true;
        return emit_rq_load(nir_ray_query_value_intersection_candidate_aabb_opaque, 1, 1);
    }
    if (starts_with(op, "air.intersect_get_object_to_world") ||
        starts_with(op, "air.intersect_get_world_to_object")) {
        uint32_t col = 0u;
        if (args.size() >= 2 && args[1].ssa) {
            uint64_t cv = 0;
            if (eval_const_u64(args[1].ssa, cv) && cv < 4u) col = static_cast<uint32_t>(cv);
        }
        const nir_ray_query_value qv =
            starts_with(op, "air.intersect_get_object_to_world")
                ? nir_ray_query_value_intersection_object_to_world
                : nir_ray_query_value_intersection_world_to_object;
        return emit_rq_load(qv, 3, 32, col);
    }

    (void)ends_with;
    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(raytracing: " + name + ")");
}

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
