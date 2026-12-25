// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"
#include "../gm_air_log.h"

namespace gm::air {

#ifdef GM_AIR_HAS_MESA
void decode_air_sampler_state(uint64_t raw0, uint64_t raw1, GmAirInlineSamplerInfo &out) {
    out.address_s = static_cast<uint32_t>(raw0 & 0x7u);
    out.address_t = static_cast<uint32_t>((raw0 >> 3) & 0x7u);
    out.address_r = static_cast<uint32_t>((raw0 >> 6) & 0x7u);
    out.mag_filter = static_cast<uint32_t>((raw0 >> 9) & 0x3u);
    out.min_filter = static_cast<uint32_t>((raw0 >> 11) & 0x3u);
    out.mip_filter = static_cast<uint32_t>((raw0 >> 13) & 0x3u);
    out.unnormalized_coords = static_cast<uint32_t>((raw0 >> 15) & 0x1u);
    out.compare_func = static_cast<uint32_t>((raw0 >> 16) & 0xFu);
    out.max_anisotropy = static_cast<uint32_t>(((raw0 >> 20) & 0xFu) + 1u);
    out.lod_min = detail::fp16_bits_to_float32(static_cast<uint16_t>((raw0 >> 24) & 0xFFFFu));
    out.lod_max = detail::fp16_bits_to_float32(static_cast<uint16_t>((raw0 >> 40) & 0xFFFFu));
    out.border_color = static_cast<uint32_t>((raw0 >> 56) & 0x3u);
    out.reduction_mode = static_cast<uint32_t>((raw0 >> 58) & 0x3u); /* average, minimum, maximum */
    out.lod_bias = detail::fp16_bits_to_float32(static_cast<uint16_t>(raw1 & 0xFFFFu));
    out.raw_state[0] = raw0;
    out.raw_state[1] = raw1;
}

namespace detail {

AirVal AirToNirLowerer::make_zero_val(uint32_t tid) {
        AirVal av;
        av.type_id = tid;
        if (tid >= cur_mod_->types.size()) {
            av.ssa = nir_imm_int(&b_, 0);
            return av;
        }
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Struct) {
            av.is_agg = true;
            av.agg.reserve(t.fields.size());
            for (uint32_t f : t.fields) av.agg.push_back(make_zero_val(f));
            return av;
        }
        if (t.kind == TypeKind::Array || is_wide_vector_type(tid)) {
            av.is_agg = true;
            const size_t n = std::min<size_t>(static_cast<size_t>(t.count), 256);
            av.agg.reserve(n);
            for (size_t i = 0; i < n; ++i) av.agg.push_back(make_zero_val(t.elem_type));
            return av;
        }
        if (t.kind == TypeKind::Pointer) {
            av.is_ptr = true;
            av.ptr.kind = PtrKind::Invalid;
            av.ptr.is_null_or_dead_const = true;
            av.ptr.pointee_tid = t.elem_type;
            av.ptr.byte_offset = nir_imm_int(&b_, 0);
            return av;
        }
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        get_vec_info(tid, nc, bs, fp);
        av.ssa = nir_imm_zero(&b_, nc, bs);
        return av;
    }

nir_def * AirToNirLowerer::make_scalar_const_float(uint32_t tid, uint64_t raw_bits) {
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::BFloat16) {
            return nir_imm_intN_t(&b_, static_cast<uint16_t>(raw_bits & 0xFFFFu), 16);
        }
        if (t.kind == TypeKind::Half) {
            const uint16_t h = static_cast<uint16_t>(raw_bits & 0xFFFFu);
            if (opts_.allow_fp16) return nir_imm_intN_t(&b_, h, 16);
            float f = fp16_bits_to_float32(h);
            return nir_imm_float(&b_, f);
        }
        if (t.kind == TypeKind::Double) {
            double d = 0.0;
            std::memcpy(&d, &raw_bits, 8);
            return nir_imm_double(&b_, d);
        }
        const uint32_t u = static_cast<uint32_t>(raw_bits & 0xFFFFFFFFu);
        return nir_imm_int(&b_, static_cast<int>(u));
    }

AirVal AirToNirLowerer::materialize_constant(const AirFunction &fn, const AirConstant &c) {
        AirVal av;
        av.type_id = c.type_id;
        if (c.kind == ValueKind::ConstNull) {
            AirVal zv = make_zero_val(c.type_id);
            if (zv.is_ptr) zv.ptr.is_null_or_dead_const = true;
            return zv;
        }
        if (c.kind == ValueKind::ConstUndef || c.kind == ValueKind::ConstPoison) {
            const AirType &t = cur_mod_->types[c.type_id];
            if (t.kind == TypeKind::Struct || t.kind == TypeKind::Array || t.kind == TypeKind::Pointer) {
                AirVal zv = make_zero_val(c.type_id);
                if (zv.is_ptr) zv.ptr.is_null_or_dead_const = true;
                return zv;
            }
            auto make_safe_undef = [&](uint32_t unc, uint32_t ubs) -> nir_def * {
                if (ubs == 1u && unc > 1u && unc <= NIR_MAX_VEC_COMPONENTS) {
                    nir_def *cs[NIR_MAX_VEC_COMPONENTS];
                    for (uint32_t ci = 0; ci < unc; ++ci) cs[ci] = nir_undef(&b_, 1, 1);
                    return nir_vec(&b_, cs, unc);
                }
                return nir_undef(&b_, unc, ubs);
            };
            if (is_wide_vector_type(c.type_id)) {
                const AirType &wt = cur_mod_->types[c.type_id];
                uint32_t enc = 1, ebs = 32;
                bool efp = false;
                get_vec_info(wt.elem_type, enc, ebs, efp);
                av.is_agg = true;
                av.agg.reserve(static_cast<size_t>(wt.count));
                for (size_t i = 0; i < static_cast<size_t>(wt.count); ++i) {
                    AirVal ev;
                    ev.type_id = wt.elem_type;
                    ev.ssa = make_safe_undef(enc, ebs);
                    av.agg.push_back(std::move(ev));
                }
                return av;
            }
            uint32_t nc = 1, bs = 32;
            bool fp = false;
            get_vec_info(c.type_id, nc, bs, fp);
            av.ssa = make_safe_undef(nc, bs);
            return av;
        }
        if (c.kind == ValueKind::ConstInt) {
            const uint32_t bs = nir_bit_size_for_scalar(cur_mod_->types[c.type_id]);
            if (bs == 1) av.ssa = nir_imm_bool(&b_, (c.int_val & 1u) != 0);
            else av.ssa = nir_imm_intN_t(&b_, c.int_val, bs);
            return av;
        }
        if (c.kind == ValueKind::ConstFloat) {
            av.ssa = make_scalar_const_float(c.type_id, c.int_val);
            return av;
        }
        if (c.kind == ValueKind::ConstDataSeq) {
            const AirType &t = cur_mod_->types[c.type_id];
            if (t.kind == TypeKind::Vector && t.count > 0 && t.count <= 16) {
                const AirType &et = cur_mod_->types[t.elem_type];
                nir_def *lanes[16];
                for (size_t i = 0; i < t.count; ++i) {
                    const uint64_t dv = i < c.data.size() ? c.data[i] : 0;
                    if (is_fp_type(t.elem_type)) {
                        lanes[i] = make_scalar_const_float(t.elem_type, dv);
                    } else {
                        const uint32_t bs = nir_bit_size_for_scalar(et);
                        lanes[i] = (bs == 1) ? nir_imm_bool(&b_, (dv & 1u) != 0)
                                             : nir_imm_intN_t(&b_, dv, bs);
                    }
                }
                av.ssa = nir_vec(&b_, lanes, static_cast<unsigned>(t.count));
                return av;
            }
            if (t.kind == TypeKind::Array || is_wide_vector_type(c.type_id)) {
                av.is_agg = true;
                const size_t n = static_cast<size_t>(t.count);
                av.agg.reserve(n);
                for (size_t i = 0; i < n; ++i) {
                    const uint64_t dv = i < c.data.size() ? c.data[i] : 0;
                    AirVal ev;
                    ev.type_id = t.elem_type;
                    if (is_fp_type(t.elem_type)) {
                        ev.ssa = make_scalar_const_float(t.elem_type, dv);
                    } else {
                        const uint32_t bs = nir_bit_size_for_scalar(cur_mod_->types[t.elem_type]);
                        ev.ssa = (bs == 1) ? nir_imm_bool(&b_, (dv & 1u) != 0)
                                           : nir_imm_intN_t(&b_, dv, bs);
                    }
                    av.agg.push_back(std::move(ev));
                }
                return av;
            }
        }
        if (c.kind == ValueKind::ConstAggregate) {
            const AirType &t = cur_mod_->types[c.type_id];
            if (t.kind == TypeKind::Vector && t.count > 0 && t.count <= 16) {
                nir_def *lanes[16];
                for (size_t i = 0; i < t.count; ++i) {
                    AirVal ev = get_val(fn, empty_map_, i < c.elems.size() ? c.elems[i] : 0);
                    lanes[i] = ev.ssa ? nir_channel(&b_, ev.ssa, 0)
                                      : nir_imm_zero(&b_, 1, nir_bit_size_for_scalar(cur_mod_->types[t.elem_type]));
                }
                av.ssa = nir_vec(&b_, lanes, static_cast<unsigned>(t.count));
                return av;
            }
            av.is_agg = true;
            for (uint32_t eid : c.elems) {
                av.agg.push_back(get_val(fn, empty_map_, eid));
            }
            return av;
        }
        if (c.kind == ValueKind::ConstExprCast && !c.elems.empty()) {
            // Apple AIR folds GEP off a null constant/device pointer in dead/FC-guarded branches
            // (e.g. VideoToolbox VTMTSComputeFunction) into `inttoptr (i64 offset to ptr addrspace(2))`.
            if (c.opcode == 10u && c.type_id < cur_mod_->types.size() &&
                cur_mod_->types[c.type_id].kind == TypeKind::Pointer) {
                AirVal zv = make_zero_val(c.type_id);
                zv.ptr.is_null_or_dead_const = true;
                return zv;
            }
            AirVal src = get_val(fn, empty_map_, c.elems[0]);
            if (src.is_ptr) {
                src.type_id = c.type_id;
                if (c.type_id < cur_mod_->types.size() && cur_mod_->types[c.type_id].kind == TypeKind::Pointer) {
                    src.ptr.pointee_tid = cur_mod_->types[c.type_id].elem_type;
                }
                return src;
            }
            AirVal dst;
            if (lower_cast_val(src, c.type_id, c.opcode, dst)) return dst;
        }
        if (c.kind == ValueKind::ConstExprGep && !c.elems.empty()) {
            AirVal base = get_val(fn, empty_map_, c.elems[0]);
            if (base.is_ptr) {
                uint32_t src_t = c.gep_src_type ? c.gep_src_type : base.ptr.pointee_tid;
                std::vector<uint32_t> idx_ids(c.elems.begin() + 1, c.elems.end());
                AirVal out_v;
                if (compute_gep(fn, empty_map_, base.ptr, src_t, idx_ids, c.type_id, out_v)) {
                    return out_v;
                }
            }
        }
        return make_zero_val(c.type_id);
    }

PointerRef AirToNirLowerer::materialize_global_ptr(uint32_t val_id, const AirGlobalVar &gv) {
        auto fc_it = cur_mod_->global_to_fc_index.find(val_id);
        if (fc_it != cur_mod_->global_to_fc_index.end()) {
            PointerRef pr;
            pr.kind = PtrKind::FuncConstGlobal;
            pr.fc_index = fc_it->second;
            pr.pointee_tid = gv.value_type_id;
            pr.byte_offset = nir_imm_int(&b_, 0);
            return pr;
        }
        const std::pair<const AirModule *, uint32_t> gkey{cur_mod_, val_id};
        if (auto it = const_global_ptrs_.find(gkey); it != const_global_ptrs_.end()) {
            PointerRef pr = it->second;
            pr.byte_offset = nir_imm_int(&b_, 0);
            return pr;
        }
        // Inline constexpr sampler global (@__air_sampler_state* from !air.sampler_states)
        auto sit = cur_mod_->inline_sampler_global_idx.find(val_id);
        const bool is_inline_smp = (sit != cur_mod_->inline_sampler_global_idx.end()) ||
                                   starts_with(gv.name, "__air_sampler_state");
        if (is_inline_smp) {
            // Decode Apple AIR [2 x i64] constexpr sampler bitfield first, then deduplicate and
            // allocate dense stage-wide bindless slots [176..191] across main + linked/stitched modules
            // so separate AIR modules never collide on slot 176 or wrap modulo 16!
            uint64_t raw0 = 0x007bff0000080049ull, raw1 = 0;
            if (gv.init_val_id > 0) {
                const AirConstant *ic = cur_mod_->lookup_constant(nullptr, gv.init_val_id - 1u);
                if (ic) {
                    std::vector<uint32_t> words(4, 0);
                    flatten_const_to_words(*ic, words, 0);
                    raw0 = static_cast<uint64_t>(words[0]) | (static_cast<uint64_t>(words[1]) << 32);
                    raw1 = static_cast<uint64_t>(words[2]) | (static_cast<uint64_t>(words[3]) << 32);
                }
            }
            const std::pair<uint64_t, uint64_t> raw_key{raw0, raw1};
            uint32_t slot = 0;
            uint32_t stage_idx = 0;
            if (auto rkit = inline_sampler_slot_by_raw_.find(raw_key); rkit != inline_sampler_slot_by_raw_.end()) {
                slot = rkit->second;
            } else {
                stage_idx = static_cast<uint32_t>(meta_.inline_samplers.size());
                if (stage_idx >= 16u) {
                    fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                         "shader exceeds 16 distinct inline constexpr sampler slots (176..191)");
                    return PointerRef{};
                }
                slot = 176u + stage_idx;
                if (compact_slots_enabled_) {
                    const uint32_t cs = alloc_compact_cat5_slot(2);
                    if (cs != UINT32_MAX) slot = cs;
                }
                mark_compact_slot_used(slot);
                inline_sampler_slot_by_raw_[raw_key] = slot;

                GmAirInlineSamplerInfo si{};
                si.desc_slot = slot;
                si.desc_set = stage_desc_set();
                decode_air_sampler_state(raw0, raw1, si);
                std::snprintf(si.global_name, sizeof(si.global_name), "%s", gv.name.c_str());
                meta_.inline_samplers.push_back(si);

                AirArgMeta fake_arg{};
                fake_arg.location_index = stage_idx;
                fake_arg.address_space = 2;
                fake_arg.arg_name = gv.name;
                record_binding(GM_AIR_BIND_INLINE_SAMPLER, fake_arg, slot);
            }

            PointerRef pr;
            pr.kind = PtrKind::InlineSampler;
            pr.metal_index = stage_idx;
            pr.desc_slot = slot;
            pr.pointee_tid = gv.value_type_id;
            pr.byte_offset = nir_imm_int(&b_, 0);

            const_global_ptrs_[gkey] = pr;
            return pr;
        }
        if (gv.addr_space == 3) {
            PointerRef pr;
            pr.kind = PtrKind::ThreadgroupBuffer;
            meta_.uses_shared_mem = true;
            pr.pointee_tid = gv.value_type_id;
            pr.byte_offset = nir_imm_int(&b_, 0);

            /* Promote pure static 1D/multi-D threadgroup arrays (strictly GEP + typed Load/Store
             * of matching element size, no escapes/atomics/casts) to a typed 1D nir_var_mem_shared
             * variable so Mesa's nir_opt_shared_vars_to_subgroup can fold them into DPP row_share. */
            uint32_t elem_tid = gv.value_type_id;
            uint64_t total_elems = 1ull;
            bool is_array_shape = false;
            while (elem_tid < cur_mod_->types.size() &&
                   cur_mod_->types[elem_tid].kind == TypeKind::Array &&
                   cur_mod_->types[elem_tid].count > 0u) {
                is_array_shape = true;
                total_elems *= cur_mod_->types[elem_tid].count;
                if (total_elems > 16384ull) break;
                elem_tid = cur_mod_->types[elem_tid].elem_type;
            }
            uint32_t nc = 1u, bs = 32u;
            bool fp = false;
            const uint32_t elem_bytes =
                (is_array_shape && total_elems >= 2ull && total_elems <= 16384ull &&
                 get_vec_info(elem_tid, nc, bs, fp) && bs >= 8u && nc <= 4u)
                    ? ((bs / 8u) * nc)
                    : 0u;
            const bool pow2_elem =
                (elem_bytes == 1u || elem_bytes == 2u || elem_bytes == 4u ||
                 elem_bytes == 8u || elem_bytes == 16u);
            bool pure_typed_uses =
                (pow2_elem && cur_fn_ != nullptr && dyn_tg_base_lcs_.empty() && inline_depth_ == 0u);
            if (pure_typed_uses) {
                /* Reject if any other function in the module references this TG global
                 * (e.g. an inlined callee or helper that could escape/alias it). */
                for (const auto &other_fn : cur_mod_->functions) {
                    if (&other_fn == cur_fn_) continue;
                    for (const auto &bb : other_fn.blocks) {
                        for (const auto &inst : bb.insts) {
                            for (uint32_t op : inst.operands) {
                                if (op == val_id) {
                                    pure_typed_uses = false;
                                    break;
                                }
                            }
                            if (!pure_typed_uses) break;
                        }
                        if (!pure_typed_uses) break;
                    }
                    if (!pure_typed_uses) break;
                }
            }
            if (pure_typed_uses) {
                auto check_elem_shape = [&](uint32_t tid) -> bool {
                    uint32_t unc = 0u, ubs = 0u;
                    bool ufp = false;
                    return get_vec_info(tid, unc, ubs, ufp) &&
                           unc == nc && ubs == bs &&
                           cur_mod_->type_size_bytes(tid) == elem_bytes;
                };
                auto check_gep_strides = [&](const AirInst &gep) -> bool {
                    if (gep.operands.size() < 2u || gep.aux_type_id >= cur_mod_->types.size())
                        return false;
                    uint32_t cur_tid = gep.aux_type_id;
                    const uint32_t base_stride = cur_mod_->type_size_bytes(cur_tid);
                    if (base_stride == 0u || (base_stride % elem_bytes) != 0u)
                        return false;
                    for (size_t i = 2u; i < gep.operands.size(); ++i) {
                        if (cur_tid >= cur_mod_->types.size())
                            return false;
                        const AirType &ct = cur_mod_->types[cur_tid];
                        if (ct.kind == TypeKind::Array || ct.kind == TypeKind::Vector) {
                            cur_tid = ct.elem_type;
                            const uint32_t st = cur_mod_->type_size_bytes(cur_tid);
                            if (st == 0u || (st % elem_bytes) != 0u)
                                return false;
                        } else if (ct.kind == TypeKind::Struct) {
                            const AirConstant *fc =
                                cur_mod_->lookup_constant(cur_fn_, gep.operands[i]);
                            if (!fc || fc->kind != ValueKind::ConstInt ||
                                fc->int_val >= ct.fields.size())
                                return false;
                            const uint32_t foff =
                                cur_mod_->struct_field_offset(cur_tid, static_cast<size_t>(fc->int_val));
                            if ((foff % elem_bytes) != 0u)
                                return false;
                            cur_tid = ct.fields[static_cast<size_t>(fc->int_val)];
                        } else {
                            return false;
                        }
                    }
                    return true;
                };
                std::unordered_set<uint32_t> tracked_ptrs;
                tracked_ptrs.insert(val_id);
                bool grown = true;
                while (grown && pure_typed_uses) {
                    grown = false;
                    for (const auto &bb : cur_fn_->blocks) {
                        for (const auto &inst : bb.insts) {
                            bool uses_tracked = false;
                            for (uint32_t op : inst.operands) {
                                if (tracked_ptrs.count(op)) {
                                    uses_tracked = true;
                                    break;
                                }
                            }
                            if (!uses_tracked) continue;
                            if (inst.kind == InstKind::Gep) {
                                if (inst.operands.empty() || !tracked_ptrs.count(inst.operands[0]) ||
                                    !check_gep_strides(inst)) {
                                    pure_typed_uses = false;
                                    break;
                                }
                                if (inst.value_id != 0u && tracked_ptrs.insert(inst.value_id).second) {
                                    grown = true;
                                }
                            } else if (inst.kind == InstKind::Load) {
                                if (!check_elem_shape(inst.type_id)) {
                                    pure_typed_uses = false;
                                    break;
                                }
                            } else if (inst.kind == InstKind::Store) {
                                /* AirInst::Store operand order is [ptr, val]. */
                                if (inst.operands.size() < 2u ||
                                    !tracked_ptrs.count(inst.operands[0]) ||
                                    tracked_ptrs.count(inst.operands[1])) {
                                    pure_typed_uses = false;
                                    break;
                                }
                                uint32_t vtid = 0u;
                                bool found_vtid = false;
                                if (const AirInst *vi = cur_fn_->get_inst(inst.operands[1])) {
                                    vtid = vi->type_id;
                                    found_vtid = true;
                                } else if (const AirConstant *vc = cur_mod_->lookup_constant(cur_fn_, inst.operands[1])) {
                                    vtid = vc->type_id;
                                    found_vtid = true;
                                } else {
                                    for (size_t ai = 0; ai < cur_fn_->arg_value_ids.size(); ++ai) {
                                        if (cur_fn_->arg_value_ids[ai] == inst.operands[1] &&
                                            ai < cur_fn_->arg_type_ids.size()) {
                                            vtid = cur_fn_->arg_type_ids[ai];
                                            found_vtid = true;
                                            break;
                                        }
                                    }
                                }
                                if (!found_vtid || !check_elem_shape(vtid)) {
                                    pure_typed_uses = false;
                                    break;
                                }
                            } else {
                                pure_typed_uses = false;
                                break;
                            }
                        }
                        if (!pure_typed_uses) break;
                    }
                }
                /* Reject if any ConstExprGep/ConstExprCast in module or function references a tracked ptr. */
                auto has_const_expr_ref = [&](const std::vector<AirConstant> &consts) -> bool {
                    for (const auto &c : consts) {
                        if (c.kind != ValueKind::ConstExprGep && c.kind != ValueKind::ConstExprCast)
                            continue;
                        for (uint32_t e : c.elems) {
                            if (tracked_ptrs.count(e))
                                return true;
                        }
                    }
                    return false;
                };
                if (pure_typed_uses &&
                    (has_const_expr_ref(cur_mod_->constants) ||
                     has_const_expr_ref(cur_fn_->local_constants))) {
                    pure_typed_uses = false;
                }
            }

            if (pure_typed_uses) {
                const glsl_type *arr_ty =
                    glsl_array_type(glsl_type_for(elem_tid), static_cast<unsigned>(total_elems), 0);
                nir_variable *svar = nir_variable_create(
                    b_.shader, nir_var_mem_shared, arr_ty,
                    gv.name.empty() ? "tg_arr" : gv.name.c_str());
                pr.shared_var = svar;
                pr.shared_elem_bytes = elem_bytes;
            } else {
                pr.shared_base = b_.shader->info.shared_size;
                const uint32_t sz = std::max(4u, cur_mod_->type_size_bytes(gv.value_type_id));
                b_.shader->info.shared_size = (b_.shader->info.shared_size + sz + 15u) & ~15u;
            }
            const_global_ptrs_[gkey] = pr;
            return pr;
        }
        // Materialize constant global initializer into local temp array so nir_opt_large_constants lifts it!
        PointerRef pr;
        pr.kind = PtrKind::ConstGlobalData;
        pr.pointee_tid = gv.value_type_id;
        pr.byte_offset = nir_imm_int(&b_, 0);
        const uint32_t total_bytes = std::max(4u, cur_mod_->type_size_bytes(gv.value_type_id));
        const uint32_t nwords = (total_bytes + 3u) / 4u;
        nir_variable *var = create_temp_var(glsl_array_type(glsl_uint_type(), nwords, 0), "cglob");
        pr.local_var = var;
        pr.local_elem_stride = 4;
        std::vector<uint32_t> words(nwords, 0);
        if (gv.init_val_id > 0) {
            const AirConstant *ic = cur_mod_->lookup_constant(nullptr, gv.init_val_id - 1u);
            if (ic) {
                flatten_const_to_words(*ic, words, 0);
                nir_cursor saved = b_.cursor;
                b_.cursor = nir_before_impl(b_.impl);
                for (uint32_t wi = 0; wi < nwords; ++wi) {
                    nir_deref_instr *d = nir_build_deref_array_imm(&b_, nir_build_deref_var(&b_, var), wi);
                    nir_store_deref(&b_, d, nir_imm_int(&b_, static_cast<int>(words[wi])), 1);
                }
                b_.cursor = saved;
            }
        }
        const_global_shadow_[var] = std::move(words);
        const_global_ptrs_[gkey] = pr;
        return pr;
    }

void AirToNirLowerer::flatten_const_to_words(const AirConstant &c, std::vector<uint32_t> &words, uint32_t byte_off) const {
        if (c.kind == ValueKind::ConstNull || c.kind == ValueKind::ConstUndef || c.kind == ValueKind::ConstPoison) {
            return;
        }
        auto write_bytes = [&](uint32_t off, const void *src, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                const uint32_t bidx = off + static_cast<uint32_t>(i);
                const uint32_t wi = bidx / 4u;
                const uint32_t sh = (bidx % 4u) * 8u;
                if (wi < words.size()) {
                    const uint8_t byte = static_cast<const uint8_t *>(src)[i];
                    words[wi] = (words[wi] & ~(0xFFu << sh)) | (static_cast<uint32_t>(byte) << sh);
                }
            }
        };
        const AirType &t = cur_mod_->types[c.type_id];
        if (c.kind == ValueKind::ConstInt || c.kind == ValueKind::ConstFloat) {
            const uint32_t sz = cur_mod_->type_size_bytes(c.type_id);
            write_bytes(byte_off, &c.int_val, std::min<size_t>(sz, 8));
        } else if (c.kind == ValueKind::ConstDataSeq) {
            const uint32_t esz = cur_mod_->type_size_bytes(t.elem_type);
            for (size_t i = 0; i < c.data.size(); ++i) {
                write_bytes(byte_off + static_cast<uint32_t>(i) * esz, &c.data[i], std::min<size_t>(esz, 8));
            }
        } else if (c.kind == ValueKind::ConstAggregate) {
            if (t.kind == TypeKind::Struct) {
                for (size_t i = 0; i < c.elems.size() && i < t.fields.size(); ++i) {
                    const uint32_t at = byte_off + cur_mod_->struct_field_offset(c.type_id, static_cast<uint32_t>(i));
                    /* The strings of an os_log object. */
                    std::string text;
                    if (const AirGlobalVar *gv = air_constant_base(*cur_mod_, c.elems[i]);
                        gv && module_logs() && air_string_constant(*cur_mod_, *gv, text)) {
                        const uint64_t key = air_log_key(text.data(), text.size());
                        write_bytes(at, &key, sizeof(key));
                        continue;
                    }
                    const AirConstant *ec = cur_mod_->lookup_constant(nullptr, c.elems[i]);
                    if (ec) flatten_const_to_words(*ec, words, at);
                }
            } else {
                const uint32_t esz = cur_mod_->type_size_bytes(t.elem_type);
                for (size_t i = 0; i < c.elems.size(); ++i) {
                    const AirConstant *ec = cur_mod_->lookup_constant(nullptr, c.elems[i]);
                    if (ec) flatten_const_to_words(*ec, words, byte_off + static_cast<uint32_t>(i) * esz);
                }
            }
        }
    }

AirVal AirToNirLowerer::get_val(const AirFunction &fn, const std::unordered_map<uint32_t, AirVal> &vals, uint32_t val_id) {
        if (auto it = vals.find(val_id); it != vals.end()) {
            return it->second;
        }
        if (const AirConstant *c = cur_mod_->lookup_constant(&fn, val_id)) {
            return materialize_constant(fn, *c);
        }
        if (const AirGlobalVar *gv = cur_mod_->lookup_global(val_id)) {
            AirVal av;
            av.is_ptr = true;
            av.type_id = gv->ptr_type_id;
            av.ptr = materialize_global_ptr(val_id, *gv);
            return av;
        }
        if (const AirFunction *f = cur_mod_->lookup_function(val_id)) {
            AirVal av;
            av.is_ptr = true;
            av.type_id = f->ptr_type_id;
            av.ptr.kind = PtrKind::FunctionRef;
            av.ptr.fn_ref_mod = cur_mod_;
            av.ptr.fn_ref = f;
            av.ptr.byte_offset = nir_imm_int(&b_, 0);
            return av;
        }
        return AirVal{};
    }

nir_def * AirToNirLowerer::load_func_constant(uint32_t fc_index, uint32_t dst_tid, nir_def *byte_offset) {
        auto it = cur_func_constants_->find(fc_index);
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        get_vec_info(dst_tid, nc, bs, fp);
        const uint32_t cnt = std::min<uint32_t>(nc, 4u);
        if (it == cur_func_constants_->end()) {
            return nir_imm_zero(&b_, cnt, bs);
        }
        const GmAirFuncConstBinding &fb = it->second;
        const uint32_t elem_tid =
            (dst_tid < cur_mod_->types.size() && cur_mod_->types[dst_tid].kind == TypeKind::Vector)
                ? cur_mod_->types[dst_tid].elem_type
                : dst_tid;
        const bool is_half_elem =
            (elem_tid < cur_mod_->types.size() && cur_mod_->types[elem_tid].kind == TypeKind::Half);
        const uint32_t src_elem_sz = (bs == 1u) ? 1u : (is_half_elem ? 2u : std::max<uint32_t>(1u, bs / 8u));
        const size_t valid_bytes =
            (fb.size > 0 && fb.size <= sizeof(fb.data)) ? static_cast<size_t>(fb.size) : sizeof(fb.data);

        auto load_lane_at = [&](size_t off) -> nir_def * {
            if (bs == 1u) {
                const bool bv = (off < valid_bytes) && (fb.data[off] != 0);
                return nir_imm_bool(&b_, bv);
            }
            uint64_t raw = 0;
            if (off + src_elem_sz <= valid_bytes) {
                std::memcpy(&raw, fb.data + off, std::min<size_t>(src_elem_sz, 8u));
            }
            if (fp && is_half_elem) {
                return make_scalar_const_float(elem_tid, raw);
            }
            return nir_imm_intN_t(&b_, raw, bs);
        };

        if (!byte_offset || nir_src_is_const(nir_src_for_ssa(byte_offset))) {
            const size_t base_off =
                byte_offset ? static_cast<size_t>(nir_src_as_uint(nir_src_for_ssa(byte_offset))) : 0u;
            nir_def *lanes[4];
            for (uint32_t i = 0; i < cnt; ++i) {
                lanes[i] = load_lane_at(base_off + static_cast<size_t>(i) * src_elem_sz);
            }
            return (cnt == 1u) ? lanes[0] : nir_vec(&b_, lanes, cnt);
        }

        nir_def *off32 = as_u32(byte_offset);
        auto load_dyn_lane = [&](nir_def *lane_off) -> nir_def * {
            nir_def *acc = load_lane_at(0u);
            for (size_t off = src_elem_sz; off + src_elem_sz <= valid_bytes; off += src_elem_sz) {
                nir_def *eq = nir_ieq_imm(&b_, lane_off, static_cast<int>(off));
                acc = nir_bcsel(&b_, eq, load_lane_at(off), acc);
            }
            return acc;
        };
        nir_def *lanes[4];
        for (uint32_t i = 0; i < cnt; ++i) {
            nir_def *lo = (i == 0u) ? off32 : nir_iadd_imm(&b_, off32, static_cast<int>(i * src_elem_sz));
            lanes[i] = load_dyn_lane(lo);
        }
        return (cnt == 1u) ? lanes[0] : nir_vec(&b_, lanes, cnt);
    }

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
