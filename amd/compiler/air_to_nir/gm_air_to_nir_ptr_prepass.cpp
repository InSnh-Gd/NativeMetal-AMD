// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

bool AirToNirLowerer::create_spill_slot_rec(uint32_t tid, const char *prefix, SpillSlot &out, uint32_t &leaf_budget, int depth) {
        out = SpillSlot{};
        out.type_id = tid;
        if (depth > 12 || leaf_budget == 0 || tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Pointer) {
            --leaf_budget;
            out.is_ptr_offset = true;
            out.var = create_temp_var(glsl_uint_type(), prefix);
            out.global_va_var = create_temp_var(glsl_uint64_t_type(), "pva");
            out.null_tex_var = create_temp_var(glsl_bool_type(), "ptexnull");
            return true;
        }
        if (t.kind == TypeKind::Struct && !t.fields.empty() && t.fields.size() <= 256) {
            out.is_agg = true;
            out.agg_children.resize(t.fields.size());
            for (size_t fi = 0; fi < t.fields.size(); ++fi) {
                if (!create_spill_slot_rec(t.fields[fi], prefix, out.agg_children[fi], leaf_budget, depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        if (is_simd_matrix_type(tid) && leaf_budget) {
            --leaf_budget;
            out.is_cmat = simd_matrix_elem(tid, out.cmat_elem);
            out.var = create_temp_var(glsl_vector_type(out.cmat_elem, 2), prefix);
            return true;
        }
        if ((t.kind == TypeKind::Array && t.count > 0 && t.count <= 256) ||
            is_wide_vector_type(tid)) {
            out.is_agg = true;
            out.agg_children.resize(static_cast<size_t>(t.count));
            for (size_t ei = 0; ei < static_cast<size_t>(t.count); ++ei) {
                if (!create_spill_slot_rec(t.elem_type, prefix, out.agg_children[ei], leaf_budget, depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        uint32_t nc = 1, bs = 32; bool fp = false;
        if (get_vec_info(tid, nc, bs, fp)) {
            --leaf_budget;
            out.var = create_temp_var(glsl_type_for(tid), prefix);
            return true;
        }
        return false;
    }

void AirToNirLowerer::append_ptr_ref_sig(std::string &out, const PointerRef &p, uint32_t depth) {
        append_u64_sig(out, static_cast<uint64_t>(p.kind));
        append_u64_sig(out, (static_cast<uint64_t>(p.metal_index) << 32) | p.desc_slot);
        append_u64_sig(out, (static_cast<uint64_t>(p.array_length) << 32) | p.buffer_size);
        append_u64_sig(out, (static_cast<uint64_t>(p.pointee_tid) << 32) | p.tex_dim);
        const uint64_t flags =
            (p.tex_array ? 1ULL : 0ULL) |
            (p.tex_depth ? 2ULL : 0ULL) |
            (p.is_resource_array_ptr ? 4ULL : 0ULL) |
            (p.local_is_typed_array ? 8ULL : 0ULL) |
            (p.local_is_scalar_or_vec ? 16ULL : 0ULL) |
            (p.is_null_tex ? 32ULL : 0ULL) |
            (p.is_null_or_dead_const ? 64ULL : 0ULL) |
            (p.is_constant_space ? 128ULL : 0ULL) |
            (p.is_direct_ubo ? 256ULL : 0ULL);
        append_u64_sig(out, (flags << 40) | (static_cast<uint64_t>(p.access) << 20) | p.address_space);
        append_u64_sig(out, (static_cast<uint64_t>(p.fc_index) << 32) | p.shared_base);
        append_u64_sig(out, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.local_var)));
        append_u64_sig(out, (static_cast<uint64_t>(p.local_elem_tid) << 32) | p.local_elem_stride);
        append_u64_sig(out, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.argbuf_fields.get())));
        append_u64_sig(out, p.vft_location);
        append_u64_sig(out, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.fn_ref_mod)));
        append_u64_sig(out, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.fn_ref)));
        if (depth < 4u && (p.sel_true || p.sel_false)) {
            append_u64_sig(out, (p.sel_true ? 1ULL : 0ULL) | (p.sel_false ? 2ULL : 0ULL));
            if (p.sel_true) append_ptr_ref_sig(out, *p.sel_true, depth + 1u);
            if (p.sel_false) append_ptr_ref_sig(out, *p.sel_false, depth + 1u);
        }
    }

bool AirToNirLowerer::merge_pre_summary(PrePtrSummary &dst, const PrePtrSummary &src, bool &changed, bool filter_synth) {
        if (src.maybe_null && !dst.maybe_null) {
            dst.maybe_null = true;
            changed = true;
        }
        if (src.has_tmpl && !(filter_synth && is_synth_local_alloca(src.tmpl)) &&
            is_better_ptr_tmpl(src.tmpl, dst.has_tmpl ? &dst.tmpl : nullptr)) {
            dst.tmpl = src.tmpl;
            dst.tmpl.byte_offset = nullptr;
            dst.tmpl.null_tex_cond = nullptr;
            dst.tmpl.sel_cond = nullptr;
            dst.has_tmpl = true;
            changed = true;
        }
        const size_t prev = dst.bases.size();
        for (const auto &b : src.bases) {
            if (filter_synth && is_synth_local_alloca(b)) continue;
            if (!collect_ptr_active_bases(b, dst.bases)) return false;
        }
        if (dst.bases.size() > prev) changed = true;
        return true;
    }

bool AirToNirLowerer::compute_agg_path_byte_offset(uint32_t agg_tid, const std::vector<uint32_t> &path, uint64_t &out_off) const {
        out_off = 0u;
        uint32_t cur_tid = agg_tid;
        for (uint32_t idx : path) {
            if (cur_tid >= cur_mod_->types.size()) return false;
            const AirType &ct = cur_mod_->types[cur_tid];
            if (ct.kind == TypeKind::Struct) {
                if (idx >= ct.fields.size()) return false;
                out_off += cur_mod_->struct_field_offset(cur_tid, idx);
                cur_tid = ct.fields[idx];
            } else if (ct.kind == TypeKind::Array) {
                if (idx >= ct.count) return false;
                const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                const uint32_t str = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                out_off += static_cast<uint64_t>(idx) * str;
                cur_tid = ct.elem_type;
            } else {
                return false;
            }
        }
        return true;
    }

void AirToNirLowerer::collect_agg_ptr_paths(uint32_t tid, std::vector<uint32_t> &cur_path, uint64_t cur_off, std::vector<std::pair<std::vector<uint32_t>, uint64_t>> &out, uint32_t depth) const {
        if (!cur_mod_ || tid >= cur_mod_->types.size() || depth > 8u || out.size() >= 64u) return;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Pointer) {
            out.push_back({cur_path, cur_off});
            return;
        }
        if (t.kind == TypeKind::Struct) {
            for (uint32_t fi = 0; fi < t.fields.size() && out.size() < 64u; ++fi) {
                cur_path.push_back(fi);
                collect_agg_ptr_paths(t.fields[fi], cur_path, cur_off + cur_mod_->struct_field_offset(tid, fi), out, depth + 1u);
                cur_path.pop_back();
            }
        } else if (t.kind == TypeKind::Array && t.count > 0 && t.count <= 256u) {
            const uint32_t esz = cur_mod_->type_size_bytes(t.elem_type);
            const uint32_t eal = cur_mod_->type_align_bytes(t.elem_type);
            const uint32_t str = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
            for (uint32_t ei = 0; ei < static_cast<uint32_t>(t.count) && out.size() < 256u; ++ei) {
                cur_path.push_back(ei);
                collect_agg_ptr_paths(t.elem_type, cur_path, cur_off + static_cast<uint64_t>(ei) * str, out, depth + 1u);
                cur_path.pop_back();
            }
        }
    }

void AirToNirLowerer::seed_pre_agg_from_airval(const AirVal &av, std::vector<uint32_t> &path, std::map<std::vector<uint32_t>, PrePtrSummary> &out, uint32_t depth) const {
        if (depth > 12u || out.size() >= 256u) return;
        if (av.is_ptr) {
            PrePtrSummary sum;
            sum.tmpl = av.ptr;
            sum.tmpl.byte_offset = nullptr;
            sum.tmpl.null_tex_cond = nullptr;
            sum.tmpl.sel_cond = nullptr;
            sum.has_tmpl = (av.ptr.kind != PtrKind::Invalid);
            collect_ptr_active_bases(av.ptr, sum.bases);
            sum.maybe_null = (av.ptr.null_tex_cond != nullptr || av.ptr.is_null_tex || av.ptr.kind == PtrKind::Invalid);
            out[path] = std::move(sum);
            return;
        }
        if (av.is_agg) {
            for (uint32_t fi = 0; fi < av.agg.size() && out.size() < 256u; ++fi) {
                path.push_back(fi);
                seed_pre_agg_from_airval(av.agg[fi], path, out, depth + 1u);
                path.pop_back();
            }
        }
    }

void AirToNirLowerer::trace_const_ptr_chain(const AirFunction &fn, uint32_t start_vid, uint32_t fallback_pointee_tid, uint64_t &out_bo, bool &out_is_const, uint32_t &out_root_vid) const {
        out_bo = 0u;
        out_is_const = true;
        uint32_t cur_vid = start_vid;
        for (uint32_t step = 0; step < 16u; ++step) {
            if (const AirInst *si = fn.get_inst(cur_vid)) {
                if (si->kind == InstKind::Cast && !si->operands.empty() &&
                    (si->opcode == 11 || si->opcode == 12 || si->opcode == 0xFFFFu)) {
                    cur_vid = si->operands[0];
                    continue;
                }
                if (si->kind == InstKind::Gep && si->operands.size() >= 2) {
                    uint32_t ct_id = si->aux_type_id;
                    if (ct_id == 0u) {
                        if (const AirValueRef *op0 = cur_mod_->lookup_value(&fn, si->operands[0]);
                            op0 && op0->type_id < cur_mod_->types.size() &&
                            cur_mod_->types[op0->type_id].kind == TypeKind::Pointer) {
                            ct_id = cur_mod_->types[op0->type_id].elem_type;
                        } else {
                            ct_id = fallback_pointee_tid;
                        }
                    }
                    uint32_t step_bo = 0u;
                    for (size_t gi = 1; gi < si->operands.size(); ++gi) {
                        const AirConstant *ic = cur_mod_->lookup_constant(&fn, si->operands[gi]);
                        uint32_t iv = 0u;
                        if (ic && ic->kind == ValueKind::ConstNull) {
                            iv = 0u;
                        } else if (ic && ic->kind == ValueKind::ConstInt) {
                            iv = static_cast<uint32_t>(ic->int_val);
                        } else {
                            out_is_const = false;
                            break;
                        }
                        if (gi == 1) {
                            step_bo += iv * cur_mod_->type_size_bytes(ct_id);
                        } else if (ct_id < cur_mod_->types.size()) {
                            const AirType &ct = cur_mod_->types[ct_id];
                            if (ct.kind == TypeKind::Struct) {
                                step_bo += cur_mod_->struct_field_offset(ct_id, iv);
                                if (iv < ct.fields.size()) ct_id = ct.fields[iv];
                            } else if (ct.kind == TypeKind::Array) {
                                const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                                const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                                const uint32_t str = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                                step_bo += iv * str;
                                ct_id = ct.elem_type;
                            } else if (ct.kind == TypeKind::Vector) {
                                step_bo += iv * cur_mod_->type_size_bytes(ct.elem_type);
                                ct_id = ct.elem_type;
                            }
                        }
                    }
                    out_bo += step_bo;
                    cur_vid = si->operands[0];
                    continue;
                }
                break;
            }
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, cur_vid)) {
                if (c->kind == ValueKind::ConstExprCast && !c->elems.empty() &&
                    (c->opcode == 11 || c->opcode == 12)) {
                    cur_vid = c->elems[0];
                    continue;
                }
                if (c->kind == ValueKind::ConstExprGep && c->elems.size() >= 2) {
                    uint32_t ct_id = c->gep_src_type;
                    if (ct_id == 0u) {
                        if (const AirValueRef *op0 = cur_mod_->lookup_value(&fn, c->elems[0]);
                            op0 && op0->type_id < cur_mod_->types.size() &&
                            cur_mod_->types[op0->type_id].kind == TypeKind::Pointer) {
                            ct_id = cur_mod_->types[op0->type_id].elem_type;
                        } else {
                            ct_id = fallback_pointee_tid;
                        }
                    }
                    uint32_t step_bo = 0u;
                    for (size_t gi = 1; gi < c->elems.size(); ++gi) {
                        const AirConstant *ic = cur_mod_->lookup_constant(&fn, c->elems[gi]);
                        uint32_t iv = 0u;
                        if (ic && ic->kind == ValueKind::ConstNull) {
                            iv = 0u;
                        } else if (ic && ic->kind == ValueKind::ConstInt) {
                            iv = static_cast<uint32_t>(ic->int_val);
                        } else {
                            out_is_const = false;
                            break;
                        }
                        if (gi == 1) {
                            step_bo += iv * cur_mod_->type_size_bytes(ct_id);
                        } else if (ct_id < cur_mod_->types.size()) {
                            const AirType &ct = cur_mod_->types[ct_id];
                            if (ct.kind == TypeKind::Struct) {
                                step_bo += cur_mod_->struct_field_offset(ct_id, iv);
                                if (iv < ct.fields.size()) ct_id = ct.fields[iv];
                            } else if (ct.kind == TypeKind::Array) {
                                const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                                const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                                const uint32_t str = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                                step_bo += iv * str;
                                ct_id = ct.elem_type;
                            } else if (ct.kind == TypeKind::Vector) {
                                step_bo += iv * cur_mod_->type_size_bytes(ct.elem_type);
                                ct_id = ct.elem_type;
                            }
                        }
                    }
                    out_bo += step_bo;
                    cur_vid = c->elems[0];
                    continue;
                }
            }
            break;
        }
        out_root_vid = cur_vid;
    }

bool AirToNirLowerer::run_ptr_prepass(const AirFunction &fn, PrePtrAnalysis &an, PreAllocaState &alloca_state, std::unordered_set<const AirFunction *> &visiting, uint32_t depth) {
        const size_t nbb = fn.blocks.size();
        const uint32_t entry_synth_id = alloca_state.next_synth_id;
        std::vector<uint64_t> local_synth_keys;
        struct LocalSynthCleanup {
            PreAllocaState &st;
            const std::vector<uint64_t> &keys;
            bool enabled;
            ~LocalSynthCleanup() {
                if (!enabled) return;
                for (uint64_t k : keys) {
                    st.slot_summaries.erase(k);
                    st.all_summaries.erase(k);
                    st.has_dyn_store.erase(k);
                    st.alloca_ver.erase(k);
                }
                // Keep next_synth_id strictly monotonic so sibling callees never collide in callee_memo.
            }
        } local_synth_cleanup{alloca_state, local_synth_keys, depth > 0u};
        auto note_alloca_mut = [&](const PointerRef &dp) {
            ++alloca_state.alloca_ver[pre_alloca_key(dp)];
            ++alloca_state.any_mut_gen;
            if (depth == 0u || dp.local_var != nullptr || dp.metal_index < entry_synth_id) {
                ++alloca_state.mutations;
            }
        };
        std::unordered_set<uint32_t> known_alloca_roots;
        std::unordered_set<uint32_t> known_argbuf_roots;
        for (const auto &[vid, pr] : an.ptr_templates) {
            if (pr.kind == PtrKind::LocalAlloca) known_alloca_roots.insert(vid);
            if (pr.kind == PtrKind::ArgumentBuffer) known_argbuf_roots.insert(vid);
        }
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.kind == InstKind::Alloca && inst.value_id != 0) {
                    known_alloca_roots.insert(inst.value_id);
                    if (!an.ptr_templates.count(inst.value_id)) {
                        PointerRef sp{};
                        sp.kind = PtrKind::LocalAlloca;
                        sp.local_var = nullptr;
                        sp.metal_index = alloca_state.next_synth_id++;
                        sp.pointee_tid = inst.aux_type_id;
                        local_synth_keys.push_back(pre_alloca_key(sp));
                        an.ptr_templates[inst.value_id] = sp;
                        an.ptr_multi_bases[inst.value_id] = {sp};
                    }
                }
            }
        }

        auto is_vid_maybe_null = [&](uint32_t vid) -> bool {
            if (an.ptr_maybe_null.count(vid)) return true;
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
                if (c->kind == ValueKind::ConstNull || c->kind == ValueKind::ConstUndef ||
                    c->kind == ValueKind::ConstPoison ||
                    (c->kind == ValueKind::ConstExprCast && c->opcode == 10u &&
                     c->type_id < cur_mod_->types.size() &&
                     cur_mod_->types[c->type_id].kind == TypeKind::Pointer)) {
                    return true;
                }
            }
            return false;
        };
        auto lookup_ptr_tmpl = [&](uint32_t vid, PointerRef &out_p) -> bool {
            if (auto it = an.ptr_templates.find(vid); it != an.ptr_templates.end()) {
                out_p = it->second;
                return true;
            }
            if (const AirGlobalVar *gv = cur_mod_->lookup_global(vid)) {
                out_p = materialize_global_ptr(vid, *gv);
                an.ptr_templates[vid] = out_p;
                std::vector<PointerRef> bases;
                if (collect_ptr_active_bases(out_p, bases) && !bases.empty()) an.ptr_multi_bases[vid] = std::move(bases);
                return true;
            }
            if (const AirFunction *f = cur_mod_->lookup_function(vid)) {
                out_p = PointerRef{};
                out_p.kind = PtrKind::FunctionRef;
                out_p.fn_ref_mod = cur_mod_;
                out_p.fn_ref = f;
                an.ptr_templates[vid] = out_p;
                an.ptr_multi_bases[vid] = {out_p};
                return true;
            }
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
                if (c->kind == ValueKind::ConstExprCast || c->kind == ValueKind::ConstExprGep) {
                    AirVal cv = materialize_constant(fn, *c);
                    if (cv.is_ptr && cv.ptr.kind != PtrKind::Invalid) {
                        out_p = cv.ptr;
                        an.ptr_templates[vid] = out_p;
                        std::vector<PointerRef> bases;
                        if (collect_ptr_active_bases(out_p, bases) && !bases.empty()) {
                            an.ptr_multi_bases[vid] = std::move(bases);
                        }
                        return true;
                    }
                }
            }
            return false;
        };
        auto lookup_ptr_bases = [&](uint32_t vid, std::vector<PointerRef> &out_bases) -> bool {
            if (auto it = an.ptr_multi_bases.find(vid); it != an.ptr_multi_bases.end()) {
                for (const auto &b : it->second) {
                    if (!collect_ptr_active_bases(b, out_bases)) return false;
                }
                return true;
            }
            PointerRef p;
            if (lookup_ptr_tmpl(vid, p)) {
                return collect_ptr_active_bases(p, out_bases);
            }
            return true;
        };
        auto build_vid_summary = [&](uint32_t vid, PrePtrSummary &out_sum) -> bool {
            out_sum = PrePtrSummary{};
            PointerRef tp;
            if (lookup_ptr_tmpl(vid, tp)) {
                out_sum.tmpl = tp;
                out_sum.has_tmpl = (tp.kind != PtrKind::Invalid);
            }
            if (!lookup_ptr_bases(vid, out_sum.bases)) return false;
            out_sum.maybe_null = is_vid_maybe_null(vid);
            return true;
        };
        auto resolve_internal_callee = [&](const AirInst &inst) -> const AirFunction * {
            const AirFunction *callee = cur_mod_->lookup_function(inst.callee_val_id);
            if (!callee) {
                PointerRef fp;
                if (lookup_ptr_tmpl(inst.callee_val_id, fp) && fp.kind == PtrKind::FunctionRef &&
                    fp.fn_ref && (fp.fn_ref_mod == nullptr || fp.fn_ref_mod == cur_mod_)) {
                    callee = fp.fn_ref;
                }
            }
            if (callee && !callee->is_declaration && !callee->blocks.empty()) {
                return callee;
            }
            return nullptr;
        };
        auto append_arg_alloca_vers = [&](std::string &out, const PointerRef &pr) {
            if (pr.kind == PtrKind::LocalAlloca) {
                const uint64_t ak = pre_alloca_key(pr);
                auto vit = alloca_state.alloca_ver.find(ak);
                append_u64_sig(out, ak);
                append_u64_sig(out, (vit != alloca_state.alloca_ver.end()) ? vit->second : 0ULL);
                // Include unconditional alloca mutation generation so non-root transitive LocalAlloca->LocalAlloca reads stay 100% sound.
                append_u64_sig(out, alloca_state.any_mut_gen);
            }
        };
        auto run_callee_prepass = [&](const AirFunction *callee,
                                      const AirInst &call_inst,
                                      PrePtrAnalysis &sub_an) -> bool {
            std::string memo_key;
            memo_key.reserve(128u);
            append_u64_sig(memo_key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(callee)));
            const size_t nargs = std::min(callee->arg_value_ids.size(), call_inst.operands.size());
            append_u64_sig(memo_key, nargs);
            for (size_t ai = 0; ai < nargs; ++ai) {
                const uint32_t caller_vid = call_inst.operands[ai];
                const uint32_t callee_vid = callee->arg_value_ids[ai];
                uint64_t arg_bits = 0u;
                PointerRef tp;
                const bool has_tp = lookup_ptr_tmpl(caller_vid, tp);
                if (has_tp) {
                    sub_an.ptr_templates[callee_vid] = tp;
                    arg_bits |= 1u;
                }
                std::vector<PointerRef> bases;
                if (!lookup_ptr_bases(caller_vid, bases)) return false;
                if (!bases.empty()) {
                    arg_bits |= 2u;
                }
                const bool mnull = is_vid_maybe_null(caller_vid);
                if (mnull) {
                    sub_an.ptr_maybe_null.insert(callee_vid);
                    arg_bits |= 4u;
                }
                auto ait = an.agg_ptr_fields.find(caller_vid);
                const bool has_agg = (ait != an.agg_ptr_fields.end() && !ait->second.empty());
                if (has_agg) {
                    sub_an.agg_ptr_fields[callee_vid] = ait->second;
                    arg_bits |= 8u;
                }
                append_u64_sig(memo_key, (static_cast<uint64_t>(callee_vid) << 32) | arg_bits);
                if (has_tp) {
                    append_ptr_ref_sig(memo_key, tp);
                    append_arg_alloca_vers(memo_key, tp);
                }
                if (!bases.empty()) {
                    append_u64_sig(memo_key, bases.size());
                    for (const auto &b : bases) {
                        append_ptr_ref_sig(memo_key, b);
                        append_arg_alloca_vers(memo_key, b);
                    }
                    sub_an.ptr_multi_bases[callee_vid] = std::move(bases);
                }
                if (has_agg) {
                    append_u64_sig(memo_key, ait->second.size());
                    for (const auto &[path, fsum] : ait->second) {
                        append_u64_sig(memo_key, path.size());
                        for (uint32_t pi : path) append_u64_sig(memo_key, pi);
                        append_pre_summary_sig(memo_key, fsum);
                        if (fsum.has_tmpl) append_arg_alloca_vers(memo_key, fsum.tmpl);
                        for (const auto &b : fsum.bases) append_arg_alloca_vers(memo_key, b);
                    }
                }
            }
            if (auto mit = alloca_state.callee_memo.find(memo_key); mit != alloca_state.callee_memo.end()) {
                const CalleePrepassMemo &ce = mit->second;
                sub_an.ptr_templates = ce.ret_ptr_templates;
                sub_an.ptr_multi_bases = ce.ret_ptr_multi_bases;
                sub_an.ptr_maybe_null = ce.ret_ptr_maybe_null;
                sub_an.agg_ptr_fields = ce.ret_agg_ptr_fields;
                return true;
            }
            // Bound total interprocedural prepass work on pathological deep C++ template trees
            // (e.g. 360 KiB Apple tensorops matmul kernels) to prevent >180s compile timeouts.
            if (alloca_state.callee_calls >= 2048u) {
                ++alloca_state.cycles_seen;
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                            "interprocedural pointer prepass exceeded call budget");
            }
            ++alloca_state.callee_calls;
            const uint64_t pre_mut = alloca_state.mutations;
            const uint64_t pre_cyc = alloca_state.cycles_seen;
            visiting.insert(callee);
            const bool ok = run_ptr_prepass(*callee, sub_an, alloca_state, visiting, depth + 1u);
            visiting.erase(callee);
            if (ok && alloca_state.mutations == pre_mut && alloca_state.cycles_seen == pre_cyc &&
                alloca_state.callee_memo.size() < 16384u) {
                CalleePrepassMemo ce;
                for (const auto &cbb : callee->blocks) {
                    for (const auto &ci : cbb.insts) {
                        if (ci.kind != InstKind::Ret || ci.operands.empty()) continue;
                        const uint32_t rvid = ci.operands[0];
                        if (auto it = sub_an.ptr_templates.find(rvid); it != sub_an.ptr_templates.end()) {
                            ce.ret_ptr_templates[rvid] = it->second;
                        }
                        if (auto it = sub_an.ptr_multi_bases.find(rvid); it != sub_an.ptr_multi_bases.end()) {
                            ce.ret_ptr_multi_bases[rvid] = it->second;
                        }
                        if (sub_an.ptr_maybe_null.count(rvid)) {
                            ce.ret_ptr_maybe_null.insert(rvid);
                        }
                        if (auto it = sub_an.agg_ptr_fields.find(rvid); it != sub_an.agg_ptr_fields.end()) {
                            ce.ret_agg_ptr_fields[rvid] = it->second;
                        }
                    }
                }
                alloca_state.callee_memo.emplace(std::move(memo_key), std::move(ce));
            }
            return ok;
        };

        const size_t max_ptr_passes = (depth == 0u) ? std::max<size_t>(32u, nbb * 2u)
                                                    : std::min<size_t>(16u, std::max<size_t>(4u, nbb * 2u));
        for (size_t pass = 0; pass < max_ptr_passes; ++pass) {
            bool changed = false;
            for (uint32_t bi = 0; bi < nbb; ++bi) {
                for (const auto &inst : fn.blocks[bi].insts) {
                    // (b) Scan Store into LocalAlloca so subsequent pointer / aggregate Loads see stored bases.
                    if (inst.kind == InstKind::Store && inst.operands.size() >= 2) {
                        const uint32_t dst_vid = inst.operands[0];
                        const uint32_t val_vid = inst.operands[1];
                        const AirValueRef *vref = cur_mod_->lookup_value(&fn, val_vid);
                        const uint32_t vtid = vref ? vref->type_id : UINT32_MAX;
                        const bool is_ptr_store = (vtid < cur_mod_->types.size() &&
                                                   cur_mod_->types[vtid].kind == TypeKind::Pointer);
                        auto ait = an.agg_ptr_fields.find(val_vid);
                        const bool is_agg_ptr_store = (!is_ptr_store && ait != an.agg_ptr_fields.end() && !ait->second.empty());
                        if (!is_ptr_store && !is_agg_ptr_store) continue;

                        std::vector<PointerRef> dst_bases;
                        lookup_ptr_bases(dst_vid, dst_bases);
                        if (dst_bases.empty()) {
                            PointerRef dp;
                            if (lookup_ptr_tmpl(dst_vid, dp)) dst_bases.push_back(dp);
                        }
                        uint64_t dst_bo = 0u;
                        bool is_const_off = false;
                        uint32_t root_vid = 0u;
                        trace_const_ptr_chain(fn, dst_vid, 0u, dst_bo, is_const_off, root_vid);
                        const bool exact_off = is_const_off && (known_alloca_roots.count(root_vid) != 0u);

                        for (const auto &dp : dst_bases) {
                            if (dp.kind != PtrKind::LocalAlloca) continue;
                            const uint64_t akey = pre_alloca_key(dp);
                            if (is_ptr_store) {
                                PrePtrSummary vsum;
                                if (!build_vid_summary(val_vid, vsum)) {
                                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "local pointer store exceeds max distinct storage bases");
                                }
                                bool m = false;
                                if (!merge_pre_summary(alloca_state.all_summaries[akey], vsum, m)) {
                                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "local alloca exceeds max distinct storage bases");
                                }
                                if (exact_off) {
                                    if (!merge_pre_summary(alloca_state.slot_summaries[akey][dst_bo], vsum, m)) {
                                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "local pointer slot exceeds max distinct storage bases");
                                    }
                                } else {
                                    if (alloca_state.has_dyn_store.insert(akey).second) m = true;
                                }
                                if (m) {
                                    note_alloca_mut(dp);
                                    changed = true;
                                }
                            } else {
                                for (const auto &[path, fsum] : ait->second) {
                                    bool m = false;
                                    if (!merge_pre_summary(alloca_state.all_summaries[akey], fsum, m)) {
                                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "local alloca exceeds max distinct storage bases");
                                    }
                                    uint64_t fbo = 0u;
                                    if (exact_off && compute_agg_path_byte_offset(vtid, path, fbo)) {
                                        if (!merge_pre_summary(alloca_state.slot_summaries[akey][dst_bo + fbo], fsum, m)) {
                                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "local pointer slot exceeds max distinct storage bases");
                                        }
                                    } else {
                                        if (alloca_state.has_dyn_store.insert(akey).second) m = true;
                                    }
                                    if (m) {
                                        note_alloca_mut(dp);
                                        changed = true;
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // Void-returning Call: trace llvm.memcpy/memmove pointer copies into LocalAlloca AND
                    // internal Call with LocalAlloca out-parameter.
                    if (inst.kind == InstKind::Call && inst.type_id < cur_mod_->types.size() &&
                        cur_mod_->types[inst.type_id].kind == TypeKind::Void) {
                        const AirFunction *decl_callee = cur_mod_->lookup_function(inst.callee_val_id);
                        if (decl_callee && (starts_with(decl_callee->name, "llvm.memcpy.") ||
                                            starts_with(decl_callee->name, "llvm.memmove.")) &&
                            inst.operands.size() >= 3) {
                            const AirConstant *len_c = cur_mod_->lookup_constant(&fn, inst.operands[2]);
                            if (len_c && len_c->kind == ValueKind::ConstInt && len_c->int_val <= 4096u) {
                                const uint64_t nbytes = len_c->int_val;
                                std::vector<PointerRef> dst_bases, src_bases;
                                lookup_ptr_bases(inst.operands[0], dst_bases);
                                lookup_ptr_bases(inst.operands[1], src_bases);
                                uint64_t dst_bo = 0u, src_bo = 0u;
                                bool dst_const = false, src_const = false;
                                uint32_t dst_root = 0u, src_root = 0u;
                                trace_const_ptr_chain(fn, inst.operands[0], 0u, dst_bo, dst_const, dst_root);
                                trace_const_ptr_chain(fn, inst.operands[1], 0u, src_bo, src_const, src_root);
                                const bool dst_exact = dst_const && (known_alloca_roots.count(dst_root) != 0u);
                                for (const auto &dp : dst_bases) {
                                    if (dp.kind != PtrKind::LocalAlloca) continue;
                                    const uint64_t dkey = pre_alloca_key(dp);
                                    for (const auto &sp : src_bases) {
                                        if (sp.kind == PtrKind::Texture || sp.kind == PtrKind::Sampler || sp.is_resource_array_ptr) {
                                            const uint32_t cnt = std::min<uint32_t>(std::max(1u, sp.array_length), 64u);
                                            for (uint64_t off = 0; off + 8u <= nbytes; off += 8u) {
                                                PrePtrSummary esum;
                                                if (sp.is_resource_array_ptr) {
                                                    if (src_const) {
                                                        const uint32_t ei = static_cast<uint32_t>((src_bo + off) / 8u);
                                                        if (ei < cnt) {
                                                            PointerRef ep = make_resource_array_elem(sp, ei, 0u, false);
                                                            esum.tmpl = ep;
                                                            esum.has_tmpl = true;
                                                            collect_ptr_active_bases(ep, esum.bases);
                                                        }
                                                    } else {
                                                        for (uint32_t ei = 0; ei < cnt; ++ei) {
                                                            PointerRef ep = make_resource_array_elem(sp, ei, 0u, false);
                                                            if (!esum.has_tmpl) { esum.tmpl = ep; esum.has_tmpl = true; }
                                                            collect_ptr_active_bases(ep, esum.bases);
                                                        }
                                                    }
                                                } else {
                                                    PointerRef ep = sp;
                                                    ep.byte_offset = nullptr;
                                                    esum.tmpl = ep;
                                                    esum.has_tmpl = true;
                                                    collect_ptr_active_bases(ep, esum.bases);
                                                }
                                                bool m = false;
                                                if (!merge_pre_summary(alloca_state.all_summaries[dkey], esum, m)) return false;
                                                if (dst_exact) {
                                                    if (!merge_pre_summary(alloca_state.slot_summaries[dkey][dst_bo + off], esum, m)) return false;
                                                } else if (alloca_state.has_dyn_store.insert(dkey).second) {
                                                    m = true;
                                                }
                                                if (m) { note_alloca_mut(dp); changed = true; }
                                            }
                                        } else if (sp.kind == PtrKind::LocalAlloca) {
                                            const uint64_t skey = pre_alloca_key(sp);
                                            const bool src_exact = src_const && (known_alloca_roots.count(src_root) != 0u) &&
                                                                   !alloca_state.has_dyn_store.count(skey);
                                            if (src_exact) {
                                                if (auto sit = alloca_state.slot_summaries.find(skey); sit != alloca_state.slot_summaries.end()) {
                                                    for (const auto &[soff, ssum] : sit->second) {
                                                        if (soff < src_bo || soff >= src_bo + nbytes) continue;
                                                        bool m = false;
                                                        if (!merge_pre_summary(alloca_state.all_summaries[dkey], ssum, m)) return false;
                                                        if (dst_exact) {
                                                            if (!merge_pre_summary(alloca_state.slot_summaries[dkey][dst_bo + (soff - src_bo)], ssum, m)) return false;
                                                        } else if (alloca_state.has_dyn_store.insert(dkey).second) {
                                                            m = true;
                                                        }
                                                        if (m) { note_alloca_mut(dp); changed = true; }
                                                    }
                                                }
                                            } else if (auto ait = alloca_state.all_summaries.find(skey); ait != alloca_state.all_summaries.end()) {
                                                bool m = false;
                                                if (!merge_pre_summary(alloca_state.all_summaries[dkey], ait->second, m)) return false;
                                                if (alloca_state.has_dyn_store.insert(dkey).second) m = true;
                                                if (m) { note_alloca_mut(dp); changed = true; }
                                            }
                                        } else if (!opts_.tier2_argbuf && sp.kind == PtrKind::ArgumentBuffer && sp.argbuf_fields) {
                                            for (const auto &f : *sp.argbuf_fields) {
                                                if (f.kind == AirArgKind::Unknown) continue;
                                                const uint32_t span = std::max(std::max(1u, f.array_length) * 8u, f.byte_size);
                                                for (uint32_t foff = f.byte_offset; foff + 8u <= f.byte_offset + span; foff += 8u) {
                                                    if (src_const && (foff < src_bo || foff >= src_bo + nbytes)) continue;
                                                    PointerRef resolved;
                                                    if (!resolve_argbuf_ptr_field(sp, foff, 0u, resolved, false)) continue;
                                                    PrePtrSummary esum;
                                                    esum.tmpl = resolved;
                                                    esum.has_tmpl = true;
                                                    collect_ptr_active_bases(resolved, esum.bases);
                                                    bool m = false;
                                                    if (!merge_pre_summary(alloca_state.all_summaries[dkey], esum, m)) return false;
                                                    if (dst_exact && src_const) {
                                                        if (!merge_pre_summary(alloca_state.slot_summaries[dkey][dst_bo + (foff - src_bo)], esum, m)) return false;
                                                    } else if (alloca_state.has_dyn_store.insert(dkey).second) {
                                                        m = true;
                                                    }
                                                    if (m) { note_alloca_mut(dp); changed = true; }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                        if (const AirFunction *callee = resolve_internal_callee(inst)) {
                            if (depth >= 8u || visiting.count(callee)) { ++alloca_state.cycles_seen; continue; }
                            bool has_alloca_arg = false;
                            for (uint32_t op_vid : inst.operands) {
                                std::vector<PointerRef> ob;
                                lookup_ptr_bases(op_vid, ob);
                                for (const auto &p : ob) {
                                    if (p.kind == PtrKind::LocalAlloca) { has_alloca_arg = true; break; }
                                }
                                if (has_alloca_arg) break;
                            }
                            if (has_alloca_arg) {
                                const uint64_t prev_mut = alloca_state.mutations;
                                PrePtrAnalysis sub_an;
                                if (!run_callee_prepass(callee, inst, sub_an)) return false;
                                if (alloca_state.mutations > prev_mut) changed = true;
                            }
                        }
                        continue;
                    }

                    if (inst.value_id == 0 || inst.type_id >= cur_mod_->types.size()) continue;
                    const TypeKind inst_tk = cur_mod_->types[inst.type_id].kind;

                    // (c) Aggregate (Struct/Array) pointer-field tracking through InsertValue / ExtractValue / Phi / Select / Load / Call.
                    if (inst_tk == TypeKind::Struct || inst_tk == TypeKind::Array) {
                        auto &dst_map = an.agg_ptr_fields[inst.value_id];
                        auto merge_agg_map = [&](const std::map<std::vector<uint32_t>, PrePtrSummary> &src_map,
                                                 bool filter_synth = false) -> bool {
                            for (const auto &[path, sum] : src_map) {
                                bool m = false;
                                if (!merge_pre_summary(dst_map[path], sum, m, filter_synth)) {
                                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "aggregate pointer field exceeds max distinct storage bases");
                                }
                                if (m) changed = true;
                            }
                            return true;
                        };
                        if (inst.kind == InstKind::InsertValue && inst.operands.size() >= 2) {
                            std::map<std::vector<uint32_t>, PrePtrSummary> next_map;
                            if (auto bit = an.agg_ptr_fields.find(inst.operands[0]); bit != an.agg_ptr_fields.end()) {
                                for (const auto &[p, s] : bit->second) {
                                    const bool overwritten = (p.size() >= inst.indices.size() &&
                                                              std::equal(inst.indices.begin(), inst.indices.end(), p.begin()));
                                    if (!overwritten) next_map[p] = s;
                                }
                            }
                            const uint32_t ins_vid = inst.operands[1];
                            const AirValueRef *iref = cur_mod_->lookup_value(&fn, ins_vid);
                            const uint32_t itid = iref ? iref->type_id : UINT32_MAX;
                            if (itid < cur_mod_->types.size() && cur_mod_->types[itid].kind == TypeKind::Pointer) {
                                PrePtrSummary isum;
                                if (!build_vid_summary(ins_vid, isum)) {
                                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "InsertValue pointer exceeds max distinct storage bases");
                                }
                                if (isum.has_tmpl || !isum.bases.empty() || isum.maybe_null) {
                                    next_map[inst.indices] = std::move(isum);
                                }
                            } else if (auto iit = an.agg_ptr_fields.find(ins_vid); iit != an.agg_ptr_fields.end()) {
                                for (const auto &[sub_p, sub_s] : iit->second) {
                                    std::vector<uint32_t> full_p = inst.indices;
                                    full_p.insert(full_p.end(), sub_p.begin(), sub_p.end());
                                    next_map[std::move(full_p)] = sub_s;
                                }
                            }
                            if (!merge_agg_map(next_map)) return false;
                        } else if (inst.kind == InstKind::ExtractValue && !inst.operands.empty()) {
                            if (auto sit = an.agg_ptr_fields.find(inst.operands[0]); sit != an.agg_ptr_fields.end()) {
                                for (const auto &[p, s] : sit->second) {
                                    if (p.size() > inst.indices.size() &&
                                        std::equal(inst.indices.begin(), inst.indices.end(), p.begin())) {
                                        std::vector<uint32_t> suf(p.begin() + inst.indices.size(), p.end());
                                        bool m = false;
                                        if (!merge_pre_summary(dst_map[suf], s, m)) {
                                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractValue aggregate exceeds max distinct storage bases");
                                        }
                                        if (m) changed = true;
                                    }
                                }
                            }
                        } else if (inst.kind == InstKind::Select && inst.operands.size() >= 3) {
                            if (auto tit = an.agg_ptr_fields.find(inst.operands[1]); tit != an.agg_ptr_fields.end()) {
                                if (!merge_agg_map(tit->second)) return false;
                            }
                            if (auto fit = an.agg_ptr_fields.find(inst.operands[2]); fit != an.agg_ptr_fields.end()) {
                                if (!merge_agg_map(fit->second)) return false;
                            }
                        } else if (inst.kind == InstKind::Phi) {
                            for (const auto &inc : inst.phi) {
                                if (auto iit = an.agg_ptr_fields.find(inc.val_id); iit != an.agg_ptr_fields.end()) {
                                    if (!merge_agg_map(iit->second)) return false;
                                }
                            }
                        } else if (inst.kind == InstKind::Load && !inst.operands.empty()) {
                            std::vector<std::pair<std::vector<uint32_t>, uint64_t>> ptr_paths;
                            std::vector<uint32_t> cur_path;
                            collect_agg_ptr_paths(inst.type_id, cur_path, 0u, ptr_paths);
                            if (!ptr_paths.empty()) {
                                std::vector<PointerRef> src_bases;
                                lookup_ptr_bases(inst.operands[0], src_bases);
                                if (src_bases.empty()) {
                                    PointerRef bp;
                                    if (lookup_ptr_tmpl(inst.operands[0], bp)) src_bases.push_back(bp);
                                }
                                uint64_t load_bo = 0u;
                                bool is_const_off = false;
                                uint32_t root_vid = 0u;
                                trace_const_ptr_chain(fn, inst.operands[0], 0u, load_bo, is_const_off, root_vid);
                                const bool exact_off = is_const_off && (known_alloca_roots.count(root_vid) != 0u);
                                for (const auto &base_p : src_bases) {
                                    if (base_p.kind != PtrKind::LocalAlloca) continue;
                                    const uint64_t akey = pre_alloca_key(base_p);
                                    const bool use_slot = exact_off && !alloca_state.has_dyn_store.count(akey);
                                    for (const auto &[path, fbo] : ptr_paths) {
                                        const PrePtrSummary *src_s = nullptr;
                                        if (use_slot) {
                                            if (auto sit = alloca_state.slot_summaries.find(akey); sit != alloca_state.slot_summaries.end()) {
                                                if (auto oit = sit->second.find(load_bo + fbo); oit != sit->second.end()) {
                                                    src_s = &oit->second;
                                                }
                                            }
                                        } else {
                                            if (auto ait = alloca_state.all_summaries.find(akey); ait != alloca_state.all_summaries.end()) {
                                                src_s = &ait->second;
                                            }
                                        }
                                        if (src_s) {
                                            bool m = false;
                                            if (!merge_pre_summary(dst_map[path], *src_s, m)) {
                                                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "aggregate LocalAlloca load exceeds max distinct storage bases");
                                            }
                                            if (m) changed = true;
                                        }
                                    }
                                }
                            }
                        } else if (inst.kind == InstKind::Call) {
                            if (const AirFunction *callee = resolve_internal_callee(inst)) {
                                if (depth >= 8u || visiting.count(callee)) { ++alloca_state.cycles_seen; continue; }
                                const uint64_t prev_mut = alloca_state.mutations;
                                PrePtrAnalysis sub_an;
                                if (!run_callee_prepass(callee, inst, sub_an)) return false;
                                if (alloca_state.mutations > prev_mut) changed = true;
                                for (const auto &cbb : callee->blocks) {
                                    for (const auto &ci : cbb.insts) {
                                        if (ci.kind != InstKind::Ret || ci.operands.empty()) continue;
                                        if (auto rit = sub_an.agg_ptr_fields.find(ci.operands[0]); rit != sub_an.agg_ptr_fields.end()) {
                                            if (!merge_agg_map(rit->second, true)) return false;
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    if (inst_tk != TypeKind::Pointer) continue;

                    const PointerRef *cur = an.ptr_templates.count(inst.value_id) ? &an.ptr_templates[inst.value_id] : nullptr;
                    PointerRef cand;
                    bool have_cand = false;
                    std::vector<PointerRef> cand_bases;
                    if (auto bit = an.ptr_multi_bases.find(inst.value_id); bit != an.ptr_multi_bases.end()) {
                        cand_bases = bit->second;
                    }
                    const size_t prev_base_count = cand_bases.size();
                    bool maybe_null = false;

                    auto merge_summary_into_cand = [&](const PrePtrSummary &sum, bool filter_synth = false) -> bool {
                        if (sum.maybe_null) maybe_null = true;
                        if (sum.has_tmpl && !(filter_synth && is_synth_local_alloca(sum.tmpl)) &&
                            is_better_ptr_tmpl(sum.tmpl, have_cand ? &cand : nullptr)) {
                            cand = sum.tmpl;
                            have_cand = true;
                        }
                        for (const auto &b : sum.bases) {
                            if (filter_synth && is_synth_local_alloca(b)) continue;
                            if (!collect_ptr_active_bases(b, cand_bases)) return false;
                        }
                        return true;
                    };

                    if (inst.kind == InstKind::Gep && !inst.operands.empty()) {
                        have_cand = lookup_ptr_tmpl(inst.operands[0], cand);
                        if (!lookup_ptr_bases(inst.operands[0], cand_bases)) {
                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "pointer GEP exceeds max distinct storage bases");
                        }
                        if (is_vid_maybe_null(inst.operands[0])) maybe_null = true;
                    } else if (inst.kind == InstKind::Cast && !inst.operands.empty() &&
                               (inst.opcode == 11 || inst.opcode == 12 || inst.opcode == 0xFFFFu)) {
                        have_cand = lookup_ptr_tmpl(inst.operands[0], cand);
                        if (!lookup_ptr_bases(inst.operands[0], cand_bases)) {
                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "pointer cast exceeds max distinct storage bases");
                        }
                        if (is_vid_maybe_null(inst.operands[0])) maybe_null = true;
                    } else if (inst.kind == InstKind::Select && inst.operands.size() >= 3) {
                        PointerRef tp, fp;
                        bool ht = lookup_ptr_tmpl(inst.operands[1], tp);
                        bool hf = lookup_ptr_tmpl(inst.operands[2], fp);
                        if (!lookup_ptr_bases(inst.operands[1], cand_bases) ||
                            !lookup_ptr_bases(inst.operands[2], cand_bases)) {
                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "pointer Select exceeds max distinct storage bases");
                        }
                        if (is_vid_maybe_null(inst.operands[1]) || is_vid_maybe_null(inst.operands[2])) maybe_null = true;
                        if (ht && hf && tp.kind != PtrKind::Invalid && fp.kind != PtrKind::Invalid &&
                            !tp.is_null_tex && !fp.is_null_tex && !ptr_same_storage_base(tp, fp)) {
                            cand.kind = PtrKind::Selected;
                            cand.sel_true = std::make_shared<PointerRef>(tp);
                            cand.sel_false = std::make_shared<PointerRef>(fp);
                            cand.sel_true->byte_offset = nullptr;
                            cand.sel_false->byte_offset = nullptr;
                            have_cand = true;
                        } else if (ht && (!hf || (!tp.is_null_tex && tp.kind != PtrKind::Invalid))) {
                            cand = tp;
                            have_cand = true;
                        } else if (hf) {
                            cand = fp;
                            have_cand = true;
                        }
                    } else if (inst.kind == InstKind::Phi) {
                        for (const auto &inc : inst.phi) {
                            PointerRef ip;
                            if (lookup_ptr_tmpl(inc.val_id, ip) && is_better_ptr_tmpl(ip, have_cand ? &cand : nullptr)) {
                                cand = ip;
                                have_cand = true;
                            }
                            if (!lookup_ptr_bases(inc.val_id, cand_bases)) {
                                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "pointer PHI exceeds max distinct storage bases");
                            }
                            if (is_vid_maybe_null(inc.val_id)) maybe_null = true;
                        }
                    } else if (inst.kind == InstKind::ExtractValue && !inst.operands.empty()) {
                        if (auto sit = an.agg_ptr_fields.find(inst.operands[0]); sit != an.agg_ptr_fields.end()) {
                            if (auto fit = sit->second.find(inst.indices); fit != sit->second.end()) {
                                if (!merge_summary_into_cand(fit->second)) {
                                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractValue pointer exceeds max distinct storage bases");
                                }
                            }
                        }
                    } else if (inst.kind == InstKind::Load && !inst.operands.empty()) {
                        std::vector<PointerRef> src_bases;
                        lookup_ptr_bases(inst.operands[0], src_bases);
                        if (src_bases.empty()) {
                            PointerRef bp;
                            if (lookup_ptr_tmpl(inst.operands[0], bp)) src_bases.push_back(bp);
                        }
                        uint64_t load_bo = 0u;
                        bool is_const_off = false;
                        uint32_t root_vid = 0u;
                        trace_const_ptr_chain(fn, inst.operands[0], 0u, load_bo, is_const_off, root_vid);
                        const bool exact_alloca_off = is_const_off && (known_alloca_roots.count(root_vid) != 0u);
                        for (const auto &base_p : src_bases) {
                            if (base_p.kind == PtrKind::BufferArray) {
                                const uint32_t ptid = (inst.type_id < cur_mod_->types.size() &&
                                                       cur_mod_->types[inst.type_id].kind == TypeKind::Pointer)
                                                          ? cur_mod_->types[inst.type_id].elem_type
                                                          : 0u;
                                auto add_buf_elem = [&](uint32_t elem_idx) -> bool {
                                    const uint32_t slot = base_p.metal_index + elem_idx;
                                    if (elem_idx >= base_p.array_length || slot >= 31u) {
                                        maybe_null = true;
                                        return true;
                                    }
                                    PointerRef dp{};
                                    dp.kind = PtrKind::DeviceBuffer;
                                    dp.metal_index = slot;
                                    dp.desc_slot = slot;
                                    dp.access = base_p.access ? base_p.access
                                                              : static_cast<uint32_t>(GM_AIR_ACCESS_READ | GM_AIR_ACCESS_WRITE);
                                    dp.pointee_tid = ptid;
                                    if (is_better_ptr_tmpl(dp, have_cand ? &cand : nullptr)) {
                                        cand = dp;
                                        have_cand = true;
                                    }
                                    return collect_ptr_active_bases(dp, cand_bases);
                                };
                                if (is_const_off) {
                                    if (!add_buf_elem(static_cast<uint32_t>(load_bo / 8u))) {
                                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                    "buffer array pointer load exceeds max distinct storage bases");
                                    }
                                } else {
                                    for (uint32_t k = 0; k < base_p.array_length; ++k) {
                                        if (!add_buf_elem(k)) {
                                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                        "buffer array pointer load exceeds max distinct storage bases");
                                        }
                                    }
                                }
                                continue;
                            }
                            if (base_p.is_resource_array_ptr &&
                                (base_p.kind == PtrKind::Texture || base_p.kind == PtrKind::Sampler ||
                                 base_p.kind == PtrKind::DeviceBuffer || base_p.kind == PtrKind::ConstantBuffer)) {
                                const uint32_t cnt = std::min<uint32_t>(std::max(1u, base_p.array_length), 64u);
                                const bool exact_arr_off = is_const_off && (an.ptr_templates.count(root_vid) != 0u &&
                                    an.ptr_templates[root_vid].is_resource_array_ptr);
                                if (exact_arr_off) {
                                    const uint32_t ei = static_cast<uint32_t>(load_bo / 8u);
                                    if (ei < cnt) {
                                        PointerRef ep = make_resource_array_elem(base_p, ei, cur_mod_->types[inst.type_id].elem_type, false);
                                        if (is_better_ptr_tmpl(ep, have_cand ? &cand : nullptr)) {
                                            cand = ep;
                                            have_cand = true;
                                        }
                                        if (!collect_ptr_active_bases(ep, cand_bases)) {
                                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                        "resource array pointer load exceeds max distinct storage bases");
                                        }
                                    }
                                } else {
                                    for (uint32_t ei = 0; ei < cnt; ++ei) {
                                        PointerRef ep = make_resource_array_elem(base_p, ei, cur_mod_->types[inst.type_id].elem_type, false);
                                        if (is_better_ptr_tmpl(ep, have_cand ? &cand : nullptr)) {
                                            cand = ep;
                                            have_cand = true;
                                        }
                                        if (!collect_ptr_active_bases(ep, cand_bases)) {
                                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                        "resource array pointer load exceeds max distinct storage bases");
                                        }
                                    }
                                }
                                continue;
                            }
                            if (!opts_.tier2_argbuf && base_p.kind == PtrKind::ArgumentBuffer) {
                                uint64_t ab_bo = load_bo;
                                bool ab_const = is_const_off;
                                uint32_t ab_root = root_vid;
                                if (!ab_const && base_p.pointee_tid != 0u) {
                                    trace_const_ptr_chain(fn, inst.operands[0], base_p.pointee_tid, ab_bo, ab_const, ab_root);
                                }
                                const bool ab_exact = ab_const && (known_argbuf_roots.count(ab_root) != 0u);
                                bool matched_any_ab = false;
                                auto accept_ab_resolved = [&](const PointerRef &resolved) -> bool {
                                    if (!ptr_base_matches_result_ptr_type(resolved, inst.type_id)) return true;
                                    matched_any_ab = true;
                                    if (is_better_ptr_tmpl(resolved, have_cand ? &cand : nullptr)) {
                                        cand = resolved;
                                        have_cand = true;
                                    }
                                    if (!collect_ptr_active_bases(resolved, cand_bases)) {
                                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                    "argument buffer pointer load exceeds max distinct storage bases");
                                    }
                                    return true;
                                };
                                if (ab_exact) {
                                    PointerRef resolved;
                                    if (resolve_argbuf_ptr_field(base_p, static_cast<uint32_t>(ab_bo),
                                                                 inst.type_id, resolved, false)) {
                                        if (!accept_ab_resolved(resolved)) return false;
                                    }
                                } else if (base_p.argbuf_fields) {
                                    for (const auto &f : *base_p.argbuf_fields) {
                                        if (f.kind == AirArgKind::Unknown) continue;
                                        const uint32_t span = std::max(std::max(1u, f.array_length) * 8u, f.byte_size);
                                        for (uint32_t foff = f.byte_offset; foff + 8u <= f.byte_offset + span; foff += 8u) {
                                            PointerRef resolved;
                                            if (resolve_argbuf_ptr_field(base_p, foff, inst.type_id, resolved, false)) {
                                                if (!accept_ab_resolved(resolved)) return false;
                                            }
                                        }
                                    }
                                }
                                if (matched_any_ab) continue;
                            } else if (base_p.kind == PtrKind::LocalAlloca) {
                                const uint64_t akey = pre_alloca_key(base_p);
                                const PrePtrSummary *src_s = nullptr;
                                if (exact_alloca_off && !alloca_state.has_dyn_store.count(akey)) {
                                    if (auto sit = alloca_state.slot_summaries.find(akey); sit != alloca_state.slot_summaries.end()) {
                                        if (auto oit = sit->second.find(load_bo); oit != sit->second.end()) {
                                            src_s = &oit->second;
                                        }
                                    }
                                } else {
                                    if (auto ait = alloca_state.all_summaries.find(akey); ait != alloca_state.all_summaries.end()) {
                                        src_s = &ait->second;
                                    }
                                }
                                if (src_s) {
                                    PrePtrSummary filtered;
                                    filtered.maybe_null = src_s->maybe_null;
                                    if (src_s->has_tmpl && ptr_base_matches_result_ptr_type(src_s->tmpl, inst.type_id)) {
                                        filtered.tmpl = src_s->tmpl;
                                        filtered.has_tmpl = true;
                                    }
                                    for (const auto &b : src_s->bases) {
                                        if (ptr_base_matches_result_ptr_type(b, inst.type_id)) {
                                            if (!filtered.has_tmpl && b.kind != PtrKind::Invalid) {
                                                filtered.tmpl = b;
                                                filtered.has_tmpl = true;
                                            }
                                            collect_ptr_active_bases(b, filtered.bases);
                                        }
                                    }
                                    const PrePtrSummary &use_s = (!filtered.bases.empty() || filtered.has_tmpl) ? filtered : *src_s;
                                    if (!merge_summary_into_cand(use_s)) {
                                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                    "LocalAlloca pointer load exceeds max distinct storage bases");
                                    }
                                }
                                continue;
                            }
                            if (depth == 0u && src_bases.size() == 1u &&
                                (base_p.kind == PtrKind::ArgumentBuffer || base_p.kind == PtrKind::ConstantBuffer) &&
                                !base_p.is_promoted_tp_argbuf &&
                                base_p.metal_index < 31u && can_promote_argbuf_tp_in_stage()) {
                                auto ait = promotable_argbuf_tp_loads_.find(inst.value_id);
                                if (ait != promotable_argbuf_tp_loads_.end()) {
                                    uint64_t ab_bo = load_bo;
                                    bool ab_const = is_const_off;
                                    uint32_t ab_root = root_vid;
                                    if (!ab_const && base_p.pointee_tid != 0u) {
                                        trace_const_ptr_chain(fn, inst.operands[0], base_p.pointee_tid, ab_bo, ab_const, ab_root);
                                    }
                                    if (ab_const && ab_bo <= 0xFFFFu &&
                                        an.ptr_templates.count(ab_root) != 0u &&
                                        !an.ptr_templates[ab_root].is_promoted_tp_argbuf &&
                                        (an.ptr_templates[ab_root].kind == PtrKind::ArgumentBuffer ||
                                         an.ptr_templates[ab_root].kind == PtrKind::ConstantBuffer)) {
                                        const uint8_t ssbo_mode = ait->second.ssbo_mode;
                                        const bool is_ssbo = (ssbo_mode != 0u);
                                        const uint32_t tp_slot = get_or_alloc_argbuf_tp_slot(
                                            base_p.metal_index, static_cast<uint32_t>(ab_bo),
                                            cur_mod_->types[inst.type_id].addr_space,
                                            ait->second.dyn_buf_idx, ait->second.dyn_byte_off,
                                            ait->second.max_bytes, ssbo_mode);
                                        const bool is_valid_tp = (tp_slot != UINT32_MAX);
                                        const bool is_direct_ubo = (is_valid_tp && (tp_slot & 0x80000000u) != 0u);
                                        if (is_direct_ubo || (is_valid_tp && tp_slot < 232u)) {
                                            const bool has_dyn = (ait->second.dyn_buf_idx < 31u);
                                            promoted_load_slot_[inst.value_id] = tp_slot;
                                            promoted_load_has_dyn_[inst.value_id] = has_dyn;
                                            promoted_load_ssbo_mode_[inst.value_id] = ssbo_mode;
                                            PointerRef dp{};
                                            if (!is_direct_ubo && (ssbo_mode == 4u || ssbo_mode == 5u)) {
                                                dp.kind = (ssbo_mode == 4u) ? PtrKind::Texture : PtrKind::Sampler;
                                                dp.metal_index = base_p.metal_index;
                                                dp.desc_slot = tp_slot;
                                                dp.access = GM_AIR_ACCESS_READ;
                                                dp.is_promoted_tp_argbuf = true;
                                                dp.pointee_tid = cur_mod_->types[inst.type_id].elem_type;
                                                if (ssbo_mode == 4u &&
                                                    dp.pointee_tid < cur_mod_->types.size() &&
                                                    cur_mod_->types[dp.pointee_tid].kind == TypeKind::Opaque) {
                                                    parse_tex_type_from_opaque_name(
                                                        cur_mod_->types[dp.pointee_tid].name,
                                                        dp.tex_dim, dp.tex_array, dp.tex_depth);
                                                }
                                            } else {
                                                dp.kind = (!is_direct_ubo && is_ssbo) ? PtrKind::DeviceBuffer : PtrKind::ConstantBuffer;
                                                dp.metal_index = base_p.metal_index;
                                                dp.desc_slot = is_direct_ubo ? (tp_slot & 0xFFu) : tp_slot;
                                                dp.is_direct_ubo = is_direct_ubo;
                                                dp.address_space = (!is_direct_ubo && is_ssbo) ? 1u : 2u;
                                                dp.access = GM_AIR_ACCESS_READ;
                                                dp.is_constant_space = is_direct_ubo || !is_ssbo;
                                                dp.is_promoted_tp_argbuf = true;
                                                dp.is_promoted_tp_u8_buf = (!is_direct_ubo && ssbo_mode == 2u);
                                                dp.is_promoted_lsu_ssbo = (!is_direct_ubo && ssbo_mode == 3u);
                                                dp.has_folded_dyn_off = has_dyn;
                                            }
                                            if (is_better_ptr_tmpl(dp, have_cand ? &cand : nullptr)) {
                                                cand = dp;
                                                have_cand = true;
                                            }
                                            collect_ptr_active_bases(dp, cand_bases);
                                            continue;
                                        }
                                    } else if (log_argbuf_ubo_verbose()) {
                                        std::fprintf(stderr, "[NM-AIR-UBO-PRE-MISS] fn=%s v=%u ab_const=%d ab_bo=%llu ab_root=%u has_tmpl=%d kind=%u\n",
                                                     entry_.func_name.c_str(), inst.value_id, ab_const ? 1 : 0,
                                                     static_cast<unsigned long long>(ab_bo), ab_root,
                                                     an.ptr_templates.count(ab_root) ? 1 : 0,
                                                     an.ptr_templates.count(ab_root) ? static_cast<unsigned>(an.ptr_templates[ab_root].kind) : 99u);
                                    }
                                }
                            } else if (log_argbuf_ubo_verbose() && promotable_argbuf_tp_loads_.count(inst.value_id)) {
                                std::fprintf(stderr, "[NM-AIR-UBO-PRE-SKIP] fn=%s v=%u depth=%u nbase=%zu bkind=%u mi=%u\n",
                                             entry_.func_name.c_str(), inst.value_id, depth, src_bases.size(),
                                             static_cast<unsigned>(base_p.kind), base_p.metal_index);
                            }
                            if (base_p.kind == PtrKind::ArgumentBuffer ||
                                base_p.kind == PtrKind::GlobalAddr ||
                                base_p.kind == PtrKind::DeviceBuffer ||
                                base_p.kind == PtrKind::ConstantBuffer ||
                                base_p.kind == PtrKind::ThreadgroupBuffer) {
                                PointerRef ga{};
                                ga.kind = PtrKind::GlobalAddr;
                                if (is_better_ptr_tmpl(ga, have_cand ? &cand : nullptr)) {
                                    cand = ga;
                                    have_cand = true;
                                }
                                collect_ptr_active_bases(ga, cand_bases);
                            }
                        }
                    } else if (inst.kind == InstKind::Call) {
                        const AirFunction *callee = cur_mod_->lookup_function(inst.callee_val_id);
                        if (callee && starts_with(callee->name, "air.get_null_texture_")) {
                            cand.kind = PtrKind::Texture;
                            cand.is_null_tex = true;
                            have_cand = true;
                            maybe_null = true;
                        } else if (callee && callee->name == "air.get_null_simdgroup_event") {
                            cand.kind = PtrKind::PredicatedOff;
                            cand.is_null_tex = true;
                            have_cand = true;
                            maybe_null = true;
                        } else if (callee && starts_with(callee->name, "air.simdgroup_async_copy_2d")) {
                            cand.kind = PtrKind::PredicatedOff;
                            cand.is_null_tex = false;
                            have_cand = true;
                        } else if (callee && (callee->name == "air.get_function_pointer_visible_function_table" ||
                                              callee->name == "air.visible_function_table_get_function_pointer") &&
                                   !inst.operands.empty()) {
                            PointerRef vft_p;
                            if (lookup_ptr_tmpl(inst.operands[0], vft_p) && vft_p.kind == PtrKind::VisibleFuncTable) {
                                cand.kind = PtrKind::VisibleFuncPtr;
                                cand.vft_location = vft_p.vft_location;
                                cand.rt_is_ift = false;
                                have_cand = true;
                                collect_ptr_active_bases(cand, cand_bases);
                            }
                        } else if (callee && (callee->name == "air.get_function_pointer_intersection_function_table" ||
                                              callee->name == "air.intersection_function_table_get_function_pointer") &&
                                   !inst.operands.empty()) {
                            PointerRef ift_p;
                            if (lookup_ptr_tmpl(inst.operands[0], ift_p) &&
                                ift_p.kind == PtrKind::IntersectionFuncTable) {
                                cand.kind = PtrKind::IntersectionFuncPtr;
                                cand.vft_location = ift_p.vft_location;
                                cand.rt_table_slot_count = ift_p.rt_table_slot_count;
                                cand.rt_is_ift = true;
                                have_cand = true;
                                collect_ptr_active_bases(cand, cand_bases);
                            }
                        } else if (callee && (callee->name == "air.ray_query_create" ||
                                              callee->name == "air.intersector_create" ||
                                              callee->name == "air.allocate_intersection_query" ||
                                              starts_with(callee->name, "air.intersector_create.") ||
                                              starts_with(callee->name, "air.ray_query_create.") ||
                                              starts_with(callee->name, "air.allocate_intersection_query."))) {
                            cand.kind = PtrKind::RayQuery;
                            have_cand = true;
                            collect_ptr_active_bases(cand, cand_bases);
                        } else if (const AirFunction *icallee = resolve_internal_callee(inst)) {
                            if (depth >= 8u || visiting.count(icallee)) { ++alloca_state.cycles_seen; } else {
                            const uint64_t prev_mut = alloca_state.mutations;
                            PrePtrAnalysis sub_an;
                            if (!run_callee_prepass(icallee, inst, sub_an)) return false;
                            if (alloca_state.mutations > prev_mut) changed = true;
                            for (const auto &cbb : icallee->blocks) {
                                for (const auto &ci : cbb.insts) {
                                    if (ci.kind != InstKind::Ret || ci.operands.empty()) continue;
                                    const uint32_t rvid = ci.operands[0];
                                    PrePtrSummary rsum;
                                    if (auto tit = sub_an.ptr_templates.find(rvid); tit != sub_an.ptr_templates.end()) {
                                        rsum.tmpl = tit->second;
                                        rsum.has_tmpl = (tit->second.kind != PtrKind::Invalid);
                                    }
                                    if (auto bit = sub_an.ptr_multi_bases.find(rvid); bit != sub_an.ptr_multi_bases.end()) {
                                        for (const auto &b : bit->second) {
                                            if (!is_synth_local_alloca(b) && !collect_ptr_active_bases(b, rsum.bases)) {
                                                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                            "internal call pointer return exceeds max distinct storage bases");
                                            }
                                        }
                                    } else if (rsum.has_tmpl && !is_synth_local_alloca(rsum.tmpl)) {
                                        if (!collect_ptr_active_bases(rsum.tmpl, rsum.bases)) {
                                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                        "internal call pointer return exceeds max distinct storage bases");
                                        }
                                    }
                                    if (sub_an.ptr_maybe_null.count(rvid)) {
                                        rsum.maybe_null = true;
                                    } else if (const AirConstant *rc = cur_mod_->lookup_constant(icallee, rvid)) {
                                        if (rc->kind == ValueKind::ConstNull || rc->kind == ValueKind::ConstUndef ||
                                            rc->kind == ValueKind::ConstPoison ||
                                            (rc->kind == ValueKind::ConstExprCast && rc->opcode == 10u &&
                                             rc->type_id < cur_mod_->types.size() &&
                                             cur_mod_->types[rc->type_id].kind == TypeKind::Pointer)) {
                                            rsum.maybe_null = true;
                                        }
                                    }
                                    if (!merge_summary_into_cand(rsum, true)) {
                                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                    "internal call pointer return exceeds max distinct storage bases");
                                    }
                                }
                            }
                            }
                        }
                    }
                    if (maybe_null && an.ptr_maybe_null.insert(inst.value_id).second) {
                        changed = true;
                    }
                    if (have_cand && is_better_ptr_tmpl(cand, cur)) {
                        cand.pointee_tid = cur_mod_->types[inst.type_id].elem_type;
                        cand.byte_offset = nullptr;
                        cand.null_tex_cond = nullptr;
                        cand.sel_cond = nullptr;
                        an.ptr_templates[inst.value_id] = cand;
                        changed = true;
                    }
                    if (cand_bases.size() > prev_base_count) {
                        for (auto &b : cand_bases) b.pointee_tid = cur_mod_->types[inst.type_id].elem_type;
                        an.ptr_multi_bases[inst.value_id] = std::move(cand_bases);
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
        return true;
    }

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
