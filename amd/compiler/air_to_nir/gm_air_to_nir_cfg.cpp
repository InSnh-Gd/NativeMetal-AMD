// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

bool AirToNirLowerer::lower_function(const AirFunction &fn, std::unordered_map<uint32_t, AirVal> &vals, bool is_entry, AirVal &out_ret) {
        // Inlined callees re-enter lower_function; restore the caller's CFG diagnostics on return.
        struct CfgMetaGuard {
            bool &is_dag_ref;
            uint32_t &live_ref;
            uint32_t &total_ref;
            bool saved_is_dag;
            uint32_t saved_live;
            uint32_t saved_total;
            CfgMetaGuard(bool &d, uint32_t &l, uint32_t &t)
                : is_dag_ref(d), live_ref(l), total_ref(t), saved_is_dag(d), saved_live(l), saved_total(t) {}
            ~CfgMetaGuard() {
                is_dag_ref = saved_is_dag;
                live_ref = saved_live;
                total_ref = saved_total;
            }
        } cfg_meta_guard(cur_fn_is_dag_, cur_fn_live_bbs_, cur_fn_total_bbs_);
        cur_fn_ = &fn;
        cur_fn_is_dag_ = true;
        cur_fn_total_bbs_ = static_cast<uint32_t>(fn.blocks.size());
        cur_fn_live_bbs_ = cur_fn_total_bbs_;
        struct ArgbufTpGuard {
            bool &has_pre_ref;
            uint32_t &cfg_ro_ref;
            std::unordered_map<uint32_t, PromotedArgbufDynInfo> &prom_ref;
            std::unordered_map<uint32_t, uint32_t> &slot_ref;
            std::unordered_map<uint32_t, bool> &dyn_ref;
            std::unordered_map<uint32_t, uint8_t> &ssbo_ref;
            std::unordered_map<uint32_t, uint32_t> &gep_ref;
            bool saved_has_pre;
            uint32_t saved_cfg_ro;
            std::unordered_map<uint32_t, PromotedArgbufDynInfo> saved_prom;
            std::unordered_map<uint32_t, uint32_t> saved_slot;
            std::unordered_map<uint32_t, bool> saved_dyn;
            std::unordered_map<uint32_t, uint8_t> saved_ssbo;
            std::unordered_map<uint32_t, uint32_t> saved_gep;
            ArgbufTpGuard(bool &hp,
                          uint32_t &cr,
                          std::unordered_map<uint32_t, PromotedArgbufDynInfo> &pr,
                          std::unordered_map<uint32_t, uint32_t> &sl,
                          std::unordered_map<uint32_t, bool> &dr,
                          std::unordered_map<uint32_t, uint8_t> &sr,
                          std::unordered_map<uint32_t, uint32_t> &gr)
                : has_pre_ref(hp), cfg_ro_ref(cr), prom_ref(pr), slot_ref(sl), dyn_ref(dr), ssbo_ref(sr), gep_ref(gr),
                  saved_has_pre(hp), saved_cfg_ro(cr), saved_prom(std::move(pr)), saved_slot(std::move(sl)),
                  saved_dyn(std::move(dr)), saved_ssbo(std::move(sr)), saved_gep(std::move(gr)) {
                hp = false;
                cr = 0u;
                pr.clear();
                sl.clear();
                dr.clear();
                sr.clear();
                gr.clear();
            }
            ~ArgbufTpGuard() {
                has_pre_ref = saved_has_pre;
                cfg_ro_ref = saved_cfg_ro;
                prom_ref = std::move(saved_prom);
                slot_ref = std::move(saved_slot);
                dyn_ref = std::move(saved_dyn);
                ssbo_ref = std::move(saved_ssbo);
                gep_ref = std::move(saved_gep);
            }
        } argbuf_tp_guard(has_pre_an_, cfg_ro_direct_dev_mask_, promotable_argbuf_tp_loads_, promoted_load_slot_,
                          promoted_load_has_dyn_, promoted_load_ssbo_mode_, folded_argbuf_dyn_geps_);
        analyze_promotable_argbuf_tp_loads(fn, vals, is_entry);
        if (fn.blocks.empty()) return true;

        // Fast path: single basic block (straight-line shader — zero temp vars, zero loops!)
        if (fn.blocks.size() == 1) {
            for (const auto &inst : fn.blocks[0].insts) {
                if (inst.kind == InstKind::Ret) {
                    if (!inst.operands.empty()) {
                        AirVal rv = get_val(fn, vals, inst.operands[0]);
                        if (is_entry) { if (!emit_stage_outputs(rv)) return false; }
                        else out_ret = std::move(rv);
                    }
                    return true;
                }
                if (inst.kind == InstKind::Unreachable) return true;
                if (!lower_non_term_inst(fn, inst, vals)) return false;
            }
            return true;
        }

        // Multi-block CFG:
        // Step 1: Hoist all static Allocas in BB0 so they dominate all blocks.
        std::unordered_set<uint32_t> hoisted_allocas;
        for (const auto &inst : fn.blocks[0].insts) {
            if (inst.kind == InstKind::Alloca) {
                if (!lower_non_term_inst(fn, inst, vals)) return false;
                hoisted_allocas.insert(inst.value_id);
            }
        }

        const size_t nbb = fn.blocks.size();

        // Step 2: Pre-resolve base PointerRef templates, multi-base sets, aggregate pointer fields,
        // LocalAlloca pointer slots & nullability across the entire CFG (fixed-point) so pointer PHIs,
        // cross-BB pointer/struct spills, LocalAlloca dynamic loads, and internal helper calls work
        // across loop back-edges AND never silently drop alternate storage bases or null states!
        has_pre_an_ = true;
        PrePtrAnalysis pre_an;
        PreAllocaState pre_alloca;
        for (const auto &[vid, av] : vals) {
            if (av.is_ptr) {
                pre_an.ptr_templates[vid] = av.ptr;
                std::vector<PointerRef> bases;
                if (collect_ptr_active_bases(av.ptr, bases) && !bases.empty()) {
                    pre_an.ptr_multi_bases[vid] = std::move(bases);
                }
                if (av.ptr.null_tex_cond || av.ptr.is_null_tex || av.ptr.kind == PtrKind::Invalid) {
                    pre_an.ptr_maybe_null.insert(vid);
                }
            } else if (av.is_agg) {
                std::vector<uint32_t> path;
                std::map<std::vector<uint32_t>, PrePtrSummary> fmap;
                seed_pre_agg_from_airval(av, path, fmap);
                if (!fmap.empty()) pre_an.agg_ptr_fields[vid] = std::move(fmap);
            }
        }
        std::unordered_set<const AirFunction *> pre_visiting;
        pre_visiting.insert(&fn);
        if (!run_ptr_prepass(fn, pre_an, pre_alloca, pre_visiting, 0u)) return false;

        // Pre-seed LocalAlloca pointer slots for hoisted allocas from pre-pass summaries so loops and
        // forward/dynamic-offset loads see all storage bases stored anywhere in the CFG before lowering BBs.
        for (uint32_t avid : hoisted_allocas) {
            auto vit = vals.find(avid);
            if (vit == vals.end() || !vit->second.is_ptr || vit->second.ptr.kind != PtrKind::LocalAlloca ||
                !vit->second.ptr.local_var) {
                continue;
            }
            nir_variable *lvar = vit->second.ptr.local_var;
            const uint64_t akey = pre_alloca_key(vit->second.ptr);
            const bool has_dyn = (pre_alloca.has_dyn_store.count(akey) != 0u);
            auto seed_slot = [&](uint64_t bo, const PrePtrSummary &sum) -> bool {
                if (sum.bases.empty() && !sum.maybe_null) return true;
                LocalPtrSlot &lps = local_alloca_ptrs_[lvar][bo];
                if (!lps.base_id_var) {
                    lps.base_id_var = create_temp_var(glsl_uint_type(), "lptr_bid");
                    lps.offset_var = create_temp_var(glsl_uint_type(), "lptr_off");
                    lps.null_var = create_temp_var(glsl_bool_type(), "lptr_null");
                }
                for (const auto &b : sum.bases) {
                    if (is_synth_local_alloca(b)) continue;
                    if (!collect_ptr_active_bases(b, lps.bases)) {
                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "local pointer slot exceeded max distinct storage bases");
                    }
                }
                if (sum.maybe_null) lps.has_null_state = true;
                return true;
            };
            if (auto sit = pre_alloca.slot_summaries.find(akey); sit != pre_alloca.slot_summaries.end()) {
                for (const auto &[bo, sum] : sit->second) {
                    if (!seed_slot(bo, sum)) return false;
                }
            }
            if (has_dyn) {
                if (auto ait = pre_alloca.all_summaries.find(akey); ait != pre_alloca.all_summaries.end()) {
                    std::vector<uint64_t> dyn_offs;
                    if (auto oit = local_alloca_ptr_offsets_.find(lvar); oit != local_alloca_ptr_offsets_.end()) {
                        dyn_offs = oit->second;
                    }
                    if (auto sit = pre_alloca.slot_summaries.find(akey); sit != pre_alloca.slot_summaries.end()) {
                        for (const auto &[bo, _] : sit->second) {
                            if (std::find(dyn_offs.begin(), dyn_offs.end(), bo) == dyn_offs.end()) {
                                dyn_offs.push_back(bo);
                            }
                        }
                    }
                    if (dyn_offs.empty() && glsl_type_is_array(lvar->type)) {
                        const uint32_t total_bytes = glsl_get_length(lvar->type) * 4u;
                        if (total_bytes >= 8u && total_bytes / 8u <= 64u) {
                            for (uint32_t so = 0; so + 8u <= total_bytes; so += 8u) dyn_offs.push_back(so);
                        }
                    }
                    for (uint64_t bo : dyn_offs) {
                        if (!seed_slot(bo, ait->second)) return false;
                    }
                }
            }
        }

        auto &ptr_templates = pre_an.ptr_templates;
        auto &ptr_multi_bases = pre_an.ptr_multi_bases;
        auto &ptr_maybe_null = pre_an.ptr_maybe_null;
        auto &agg_ptr_fields = pre_an.agg_ptr_fields;
        auto is_better_tmpl = [](const PointerRef &cand, const PointerRef *cur) -> bool {
            return is_better_ptr_tmpl(cand, cur);
        };
        auto is_vid_maybe_null = [&](uint32_t vid) -> bool {
            if (ptr_maybe_null.count(vid)) return true;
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
            if (auto it = ptr_templates.find(vid); it != ptr_templates.end()) {
                out_p = it->second;
                return true;
            }
            if (const AirGlobalVar *gv = cur_mod_->lookup_global(vid)) {
                out_p = materialize_global_ptr(vid, *gv);
                ptr_templates[vid] = out_p;
                std::vector<PointerRef> bases;
                if (collect_ptr_active_bases(out_p, bases) && !bases.empty()) ptr_multi_bases[vid] = std::move(bases);
                return true;
            }
            if (const AirFunction *f = cur_mod_->lookup_function(vid)) {
                out_p = PointerRef{};
                out_p.kind = PtrKind::FunctionRef;
                out_p.fn_ref_mod = cur_mod_;
                out_p.fn_ref = f;
                ptr_templates[vid] = out_p;
                ptr_multi_bases[vid] = {out_p};
                return true;
            }
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
                if (c->kind == ValueKind::ConstExprCast || c->kind == ValueKind::ConstExprGep) {
                    AirVal cv = materialize_constant(fn, *c);
                    if (cv.is_ptr && cv.ptr.kind != PtrKind::Invalid) {
                        out_p = cv.ptr;
                        ptr_templates[vid] = out_p;
                        std::vector<PointerRef> bases;
                        if (collect_ptr_active_bases(out_p, bases) && !bases.empty()) {
                            ptr_multi_bases[vid] = std::move(bases);
                        }
                        return true;
                    }
                }
            }
            return false;
        };
        auto lookup_ptr_bases = [&](uint32_t vid, std::vector<PointerRef> &out_bases) -> bool {
            if (auto it = ptr_multi_bases.find(vid); it != ptr_multi_bases.end()) {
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

        auto attach_agg_ptr_slots = [&](auto &self,
                                        const std::map<std::vector<uint32_t>, PrePtrSummary> &fields,
                                        std::vector<uint32_t> &path,
                                        SpillSlot &ss) -> void {
            if (ss.is_ptr_offset) {
                auto fit = fields.find(path);
                if (fit != fields.end()) {
                    const PrePtrSummary &sum = fit->second;
                    if (sum.maybe_null) ss.has_null_state = true;
                    if (sum.has_tmpl && sum.tmpl.kind != PtrKind::Invalid && !is_synth_local_alloca(sum.tmpl)) {
                        ss.ptr_tmpl = sum.tmpl;
                        ss.ptr_tmpl.byte_offset = nullptr;
                        ss.ptr_tmpl.null_tex_cond = nullptr;
                        ss.ptr_tmpl.sel_cond = nullptr;
                        ss.has_ptr_tmpl = true;
                    }
                    std::vector<PointerRef> clean_bases;
                    for (const auto &b : sum.bases) {
                        if (!is_synth_local_alloca(b)) collect_ptr_active_bases(b, clean_bases);
                    }
                    if (clean_bases.size() >= 2u) {
                        ss.multi_bases = std::move(clean_bases);
                        ss.base_id_var = create_temp_var(glsl_uint_type(), "pbase");
                    }
                }
                return;
            }
            if (ss.is_agg) {
                for (uint32_t fi = 0; fi < ss.agg_children.size(); ++fi) {
                    path.push_back(fi);
                    self(self, fields, path, ss.agg_children[fi]);
                    path.pop_back();
                }
            }
        };

        auto attach_multi_base_slot = [&](uint32_t vid, SpillSlot &ss) {
            if (ss.is_agg) {
                if (auto ait = agg_ptr_fields.find(vid); ait != agg_ptr_fields.end() && !ait->second.empty()) {
                    std::vector<uint32_t> path;
                    attach_agg_ptr_slots(attach_agg_ptr_slots, ait->second, path, ss);
                }
                return;
            }
            if (!ss.is_ptr_offset) return;
            if (ptr_maybe_null.count(vid)) ss.has_null_state = true;
            auto bit = ptr_multi_bases.find(vid);
            if (bit != ptr_multi_bases.end() && bit->second.size() >= 2u) {
                ss.multi_bases = bit->second;
                ss.base_id_var = create_temp_var(glsl_uint_type(), "pbase");
            }
        };

        // Allocate NIR temp slots for ALL PHI nodes (lowered to pure SSA by nir_lower_vars_to_ssa!).
        std::unordered_map<uint32_t, SpillSlot> phi_slots;
        // Map (pred_bb, succ_bb) -> list of (phi_vid, incoming_val_id)
        std::map<std::pair<uint32_t, uint32_t>, std::vector<std::pair<uint32_t, uint32_t>>> edge_copies;
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.kind != InstKind::Phi) continue;
                SpillSlot ss;
                if (!create_spill_slot(inst.type_id, "phi", ss)) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                "unsupported aggregate/value type in PHI node");
                }
                attach_multi_base_slot(inst.value_id, ss);
                phi_slots[inst.value_id] = std::move(ss);
                for (const auto &inc : inst.phi) {
                    edge_copies[{inc.bb_idx, bi}].push_back({inst.value_id, inc.val_id});
                }
            }
        }

        // Identify all non-PHI values (SSA, Pointer, or Struct/Array) defined in one BB and referenced in another BB.
        std::unordered_map<uint32_t, uint32_t> def_bb;
        std::unordered_map<uint32_t, uint32_t> def_tid;
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.value_id != 0 && !hoisted_allocas.count(inst.value_id)) {
                    def_bb[inst.value_id] = bi;
                    def_tid[inst.value_id] = inst.type_id;
                }
            }
        }
        std::unordered_map<uint32_t, SpillSlot> cross_bb_spills;
        auto mark_use = [&](uint32_t use_bb, uint32_t vid) -> bool {
            auto it = def_bb.find(vid);
            if (it == def_bb.end() || it->second == use_bb) return true;
            if (phi_slots.count(vid) || cross_bb_spills.count(vid)) return true;
            const uint32_t dt = def_tid[vid];
            if (dt < cur_mod_->types.size() && cur_mod_->types[dt].kind == TypeKind::Void) return true;
            SpillSlot ss;
            if (!create_spill_slot(dt, "xbb", ss)) {
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                            "unsupported aggregate/value type spilled across basic blocks");
            }
            attach_multi_base_slot(vid, ss);
            cross_bb_spills[vid] = std::move(ss);
            return true;
        };
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.kind == InstKind::Phi) {
                    for (const auto &inc : inst.phi) {
                        if (!mark_use(inc.bb_idx, inc.val_id)) return false;
                    }
                } else {
                    for (uint32_t op : inst.operands) {
                        if (!mark_use(bi, op)) return false;
                    }
                    if (inst.kind == InstKind::Call && !cur_mod_->lookup_function(inst.callee_val_id)) {
                        if (!mark_use(bi, inst.callee_val_id)) return false;
                    }
                    if (inst.kind == InstKind::Br && inst.br_is_cond) {
                        if (!mark_use(bi, inst.br_cond_val)) return false;
                    }
                }
            }
        }

        // Structured CFG Emitter:
        //  - Acyclic DAGs emit as flat depth-1 `if (pc == bi)` with zero nir_loop overhead.
        //  - Reducible cyclic CFGs decompose into nested natural-loop nir_loops so all lanes
        //    reconverge at every loop exit BEFORE any post-loop barrier / implicit-LOD sam / ddx/ddy!
        //  - Irreducible regions decompose via Tarjan SCCs so post-SCC tails reconverge outside the loop,
        //    and multi-entry SCCs containing barriers/subgroups/derivatives are rejected (strict fail-closed policy).
        nir_variable *pc_var = create_temp_var(glsl_uint_type(), "cfg_pc");
        nir_store_var(&b_, pc_var, nir_imm_int(&b_, 0), 1);

        // Unified return spill slot (multi-exit pointer return multi-exit pointer returns & nested aggregate return nested struct/array returns).
        constexpr uint32_t kRetSlotVid = 0xFFFFFFFEu;
        bool has_ret_slot = false;
        SpillSlot ret_slot{};
        uint32_t ret_tid = 0;
        if (fn.func_type_id < cur_mod_->types.size()) {
            ret_tid = cur_mod_->types[fn.func_type_id].elem_type;
            if (ret_tid < cur_mod_->types.size() && cur_mod_->types[ret_tid].kind != TypeKind::Void) {
                if (create_spill_slot(ret_tid, "fn_ret", ret_slot)) {
                    has_ret_slot = true;
                    if (ret_slot.is_ptr_offset) {
                        std::vector<PointerRef> ret_bases;
                        PointerRef ret_tmpl{};
                        bool have_ret_tmpl = false;
                        for (uint32_t bi = 0; bi < nbb; ++bi) {
                            for (const auto &inst : fn.blocks[bi].insts) {
                                if (inst.kind != InstKind::Ret || inst.operands.empty()) continue;
                                const uint32_t rvid = inst.operands[0];
                                PointerRef rp;
                                if (lookup_ptr_tmpl(rvid, rp) && is_better_tmpl(rp, have_ret_tmpl ? &ret_tmpl : nullptr)) {
                                    ret_tmpl = rp;
                                    have_ret_tmpl = true;
                                }
                                if (!lookup_ptr_bases(rvid, ret_bases)) {
                                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                "helper pointer return exceeds max distinct storage bases");
                                }
                                if (is_vid_maybe_null(rvid)) ret_slot.has_null_state = true;
                            }
                        }
                        if (have_ret_tmpl) {
                            ret_tmpl.byte_offset = nullptr;
                            ret_tmpl.null_tex_cond = nullptr;
                            ret_tmpl.sel_cond = nullptr;
                            ptr_templates[kRetSlotVid] = ret_tmpl;
                            ret_slot.ptr_tmpl = ret_tmpl;
                            ret_slot.has_ptr_tmpl = true;
                        }
                        if (ret_bases.size() >= 2u) {
                            ret_slot.multi_bases = std::move(ret_bases);
                            ret_slot.base_id_var = create_temp_var(glsl_uint_type(), "ret_pbase");
                        }
                    } else if (ret_slot.is_agg) {
                        std::map<std::vector<uint32_t>, PrePtrSummary> merged_ret_fields;
                        for (uint32_t bi = 0; bi < nbb; ++bi) {
                            for (const auto &inst : fn.blocks[bi].insts) {
                                if (inst.kind != InstKind::Ret || inst.operands.empty()) continue;
                                if (auto ait = agg_ptr_fields.find(inst.operands[0]); ait != agg_ptr_fields.end()) {
                                    for (const auto &[path, sum] : ait->second) {
                                        bool dummy = false;
                                        if (!merge_pre_summary(merged_ret_fields[path], sum, dummy, true)) {
                                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                        "helper aggregate pointer return exceeds max distinct storage bases");
                                        }
                                    }
                                }
                            }
                        }
                        if (!merged_ret_fields.empty()) {
                            std::vector<uint32_t> path;
                            attach_agg_ptr_slots(attach_agg_ptr_slots, merged_ret_fields, path, ret_slot);
                        }
                    }
                }
            }
        }

        // null pointer check: Check null_tex_cond FIRST before recursing into Selected leaves!
        auto eval_ptr_null_flag = [&](auto &self, const PointerRef &p) -> nir_def * {
            if (p.null_tex_cond) return p.null_tex_cond;
            if (p.kind == PtrKind::Selected && p.sel_cond && p.sel_true && p.sel_false) {
                return nir_bcsel(&b_, p.sel_cond, self(self, *p.sel_true), self(self, *p.sel_false));
            }
            return nir_imm_bool(&b_, p.is_null_tex || p.kind == PtrKind::Invalid);
        };
        auto resolve_ptr_base_id = [&](auto &self, const PointerRef &p,
                                       const std::vector<PointerRef> &bases,
                                       nir_def *&out_id) -> bool {
            if (p.kind == PtrKind::Invalid || (p.kind == PtrKind::Texture && p.is_null_tex)) {
                out_id = nir_imm_int(&b_, 0);
                return true;
            }
            if (p.kind == PtrKind::Selected && p.sel_cond && p.sel_true && p.sel_false) {
                nir_def *tid_v = nullptr, *fid_v = nullptr;
                if (!self(self, *p.sel_true, bases, tid_v) || !self(self, *p.sel_false, bases, fid_v)) return false;
                out_id = nir_bcsel(&b_, p.sel_cond, tid_v, fid_v);
                return true;
            }
            for (size_t k = 0; k < bases.size(); ++k) {
                if (ptr_same_storage_base(p, bases[k])) {
                    out_id = nir_imm_int(&b_, static_cast<int>(k));
                    return true;
                }
            }
            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "multi-base pointer PHI/spill received untracked storage base");
        };
        auto build_selected_ptr_tree = [&](auto &self,
                                           const std::vector<PointerRef> &bases,
                                           size_t lo, size_t hi,
                                           nir_def *bid,
                                           nir_def *bo,
                                           nir_def *gva,
                                           uint32_t pointee_tid) -> PointerRef {
            if (lo + 1 >= hi) {
                PointerRef leaf = bases[lo];
                if (leaf.kind == PtrKind::GlobalAddr && gva) {
                    leaf.global_va = gva;
                    leaf.byte_offset = nir_imm_int(&b_, 0);
                } else {
                    leaf.byte_offset = bo;
                }
                if (pointee_tid) leaf.pointee_tid = pointee_tid;
                return leaf;
            }
            const size_t mid = lo + (hi - lo) / 2u;
            PointerRef sel{};
            sel.kind = PtrKind::Selected;
            sel.pointee_tid = pointee_tid ? pointee_tid : bases[lo].pointee_tid;
            sel.byte_offset = bo;
            sel.sel_cond = (lo + 1 == mid) ? nir_ieq_imm(&b_, bid, static_cast<int>(lo))
                                           : nir_ult_imm(&b_, bid, static_cast<int>(mid));
            sel.sel_true = std::make_shared<PointerRef>(self(self, bases, lo, mid, bid, nullptr, gva, pointee_tid));
            sel.sel_false = std::make_shared<PointerRef>(self(self, bases, mid, hi, bid, nullptr, gva, pointee_tid));
            return sel;
        };

        std::function<bool(uint32_t, SpillSlot &, const AirVal &)> store_to_slot =
            [&](uint32_t vid, SpillSlot &ss, const AirVal &dv) -> bool {
            if (ss.is_ptr_offset && dv.is_ptr) {
                const PointerRef *cur = ss.has_ptr_tmpl
                                            ? &ss.ptr_tmpl
                                            : ((vid != 0u && ptr_templates.count(vid)) ? &ptr_templates[vid] : nullptr);
                if (is_better_tmpl(dv.ptr, cur)) {
                    PointerRef tmpl = dv.ptr;
                    tmpl.byte_offset = nullptr;
                    tmpl.null_tex_cond = nullptr;
                    tmpl.sel_cond = nullptr;
                    ss.ptr_tmpl = tmpl;
                    ss.has_ptr_tmpl = true;
                    if (vid != 0u) ptr_templates[vid] = tmpl;
                }
                if (dv.ptr.null_tex_cond || dv.ptr.is_null_tex || dv.ptr.kind == PtrKind::Invalid) {
                    ss.has_null_state = true;
                }
                nir_store_var(&b_, ss.var, dv.ptr.byte_offset ? dv.ptr.byte_offset : nir_imm_int(&b_, 0), 1);
                if (ss.global_va_var) {
                    if (dv.ptr.kind == PtrKind::GlobalAddr) {
                        nir_store_var(&b_, ss.global_va_var, effective_global_va(dv.ptr), 1);
                    } else if (dv.ptr.kind == PtrKind::Invalid) {
                        nir_store_var(&b_, ss.global_va_var, nir_imm_int64(&b_, 0), 1);
                    }
                }
                if (ss.base_id_var && !ss.multi_bases.empty()) {
                    nir_def *bid = nullptr;
                    if (!resolve_ptr_base_id(resolve_ptr_base_id, dv.ptr, ss.multi_bases, bid)) return false;
                    nir_store_var(&b_, ss.base_id_var, bid, 1);
                    if (ss.null_tex_var) {
                        nir_store_var(&b_, ss.null_tex_var, eval_ptr_null_flag(eval_ptr_null_flag, dv.ptr), 1);
                    }
                } else if (ss.null_tex_var) {
                    nir_def *flag = nullptr;
                    if (dv.ptr.kind == PtrKind::Selected) {
                        flag = dv.ptr.sel_cond ? dv.ptr.sel_cond : nir_imm_false(&b_);
                    } else {
                        flag = eval_ptr_null_flag(eval_ptr_null_flag, dv.ptr);
                    }
                    nir_store_var(&b_, ss.null_tex_var, flag, 1);
                }
            } else if (dv.is_cmat) {
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                            "cannot spill simdgroup_matrix (cmat) across PHI/basic-block slot");
            } else if (ss.is_agg && dv.is_agg) {
                for (size_t fi = 0; fi < ss.agg_children.size() && fi < dv.agg.size(); ++fi) {
                    if (!store_to_slot(0u, ss.agg_children[fi], dv.agg[fi])) return false;
                }
            } else if (ss.var && dv.ssa) {
                nir_store_var(&b_, ss.var, dv.ssa, (1u << dv.ssa->num_components) - 1u);
            }
            return true;
        };

        std::function<bool(uint32_t, const SpillSlot &, AirVal &)> load_from_slot =
            [&](uint32_t vid, const SpillSlot &ss, AirVal &out_av) -> bool {
            out_av = AirVal{};
            out_av.type_id = ss.type_id;
            if (ss.is_ptr_offset) {
                if (ss.base_id_var && ss.multi_bases.size() >= 2u) {
                    nir_def *bid = nir_load_var(&b_, ss.base_id_var);
                    nir_def *bo = nir_load_var(&b_, ss.var);
                    nir_def *gva = ss.global_va_var ? nir_load_var(&b_, ss.global_va_var) : nullptr;
                    const uint32_t ptid = (ss.type_id < cur_mod_->types.size() &&
                                           cur_mod_->types[ss.type_id].kind == TypeKind::Pointer)
                                              ? cur_mod_->types[ss.type_id].elem_type
                                              : 0u;
                    out_av.is_ptr = true;
                    out_av.ptr = build_selected_ptr_tree(build_selected_ptr_tree,
                                                         ss.multi_bases, 0u, ss.multi_bases.size(),
                                                         bid, bo, gva, ptid);
                    if (ss.null_tex_var && ss.has_null_state) {
                        out_av.ptr.null_tex_cond = nir_load_var(&b_, ss.null_tex_var);
                    }
                    return true;
                }
                const PointerRef *tmpl_p = nullptr;
                if (ss.has_ptr_tmpl) {
                    tmpl_p = &ss.ptr_tmpl;
                } else if (vid != 0u) {
                    auto tit = ptr_templates.find(vid);
                    if (tit != ptr_templates.end()) tmpl_p = &tit->second;
                }
                if (!tmpl_p) {
                    if (ss.has_null_state || (vid != 0u && ptr_maybe_null.count(vid))) {
                        out_av.is_ptr = true;
                        out_av.ptr.kind = PtrKind::Invalid;
                        out_av.ptr.is_null_or_dead_const = true;
                        out_av.ptr.byte_offset = nir_imm_int(&b_, 0);
                        if (ss.null_tex_var) {
                            out_av.ptr.null_tex_cond = nir_load_var(&b_, ss.null_tex_var);
                        }
                        return true;
                    }
                    return false;
                }
                out_av.is_ptr = true;
                out_av.ptr = *tmpl_p;
                if (out_av.ptr.kind == PtrKind::GlobalAddr && ss.global_va_var) {
                    out_av.ptr.global_va = nir_load_var(&b_, ss.global_va_var);
                    out_av.ptr.byte_offset = nir_imm_int(&b_, 0);
                } else {
                    out_av.ptr.byte_offset = nir_load_var(&b_, ss.var);
                }
                if (out_av.ptr.kind == PtrKind::VisibleFuncPtr) {
                    out_av.ptr.vft_index = out_av.ptr.byte_offset;
                } else if (out_av.ptr.kind == PtrKind::Selected && ss.null_tex_var) {
                    out_av.ptr.sel_cond = nir_load_var(&b_, ss.null_tex_var);
                } else if (ss.null_tex_var && (ss.has_null_state || out_av.ptr.kind == PtrKind::Texture)) {
                    out_av.ptr.null_tex_cond = nir_load_var(&b_, ss.null_tex_var);
                }
                return true;
            }
            if (ss.is_agg) {
                out_av.is_agg = true;
                out_av.agg.resize(ss.agg_children.size());
                for (size_t fi = 0; fi < ss.agg_children.size(); ++fi) {
                    if (!load_from_slot(0u, ss.agg_children[fi], out_av.agg[fi])) {
                        out_av.agg[fi] = make_zero_val(ss.agg_children[fi].type_id);
                    }
                }
                return true;
            }
            if (ss.var) {
                out_av.ssa = nir_load_var(&b_, ss.var);
                return true;
            }
            return false;
        };

        struct ConstScalar {
            uint64_t val = 0;
            uint32_t bit_size = 32;
        };
        struct PhiConstState {
            bool has_val = false;
            bool dynamic = false;
            uint64_t val = 0;
            uint32_t bit_size = 32;
        };
        std::unordered_map<uint32_t, ConstScalar> xbb_const_scalar;
        std::unordered_map<uint32_t, ConstScalar> finalized_const_phis;
        std::unordered_map<uint32_t, PhiConstState> phi_const_state;

        auto emit_edge_copies = [&](uint32_t from_bb, uint32_t to_bb,
                                    const std::unordered_map<uint32_t, AirVal> &bb_vals,
                                    bool track_const) -> bool {
            auto it = edge_copies.find({from_bb, to_bb});
            if (it == edge_copies.end()) return true;
            for (const auto &[phi_vid, inc_vid] : it->second) {
                auto ps = phi_slots.find(phi_vid);
                if (ps == phi_slots.end()) continue;
                AirVal av = get_val(fn, bb_vals, inc_vid);
                if (!store_to_slot(phi_vid, ps->second, av)) return false;
                if (track_const && !ps->second.is_ptr_offset && !ps->second.is_agg && ps->second.var) {
                    auto &st = phi_const_state[phi_vid];
                    uint64_t cv = 0;
                    if (!st.dynamic && av.ssa && av.ssa->num_components == 1 && eval_const_u64(av.ssa, cv)) {
                        if (!st.has_val) {
                            st.has_val = true;
                            st.val = cv;
                            st.bit_size = av.ssa->bit_size;
                        } else if (st.val != cv || st.bit_size != av.ssa->bit_size) {
                            st.dynamic = true;
                        }
                    } else {
                        st.dynamic = true;
                    }
                } else {
                    phi_const_state[phi_vid].dynamic = true;
                }
            }
            return true;
        };

        // Compute exact per-block needed PHI & cross-BB spill sets so we ONLY load variables
        // actually used in block `bi` (avoids O(B * V) dead nir_load_vars on 750-block uber-shaders!).
        std::vector<std::vector<uint32_t>> bb_needed_phis(nbb);
        std::vector<std::vector<uint32_t>> bb_needed_spills(nbb);
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            std::unordered_set<uint32_t> seen_phi, seen_spill;
            auto need = [&](uint32_t vid) {
                if (phi_slots.count(vid) && seen_phi.insert(vid).second) bb_needed_phis[bi].push_back(vid);
                else if (cross_bb_spills.count(vid) && seen_spill.insert(vid).second) bb_needed_spills[bi].push_back(vid);
            };
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.kind == InstKind::Phi) continue;
                for (uint32_t op : inst.operands) need(op);
                if (inst.kind == InstKind::Call && !cur_mod_->lookup_function(inst.callee_val_id)) {
                    need(inst.callee_val_id);
                }
                if (inst.kind == InstKind::Br && inst.br_is_cond) need(inst.br_cond_val);
            }
            // Outgoing edge copies from `bi` also read `inc_vid` at the end of `bi`!
            for (auto it = edge_copies.lower_bound({bi, 0u});
                 it != edge_copies.end() && it->first.first == bi; ++it) {
                for (const auto &[phi_vid, inc_vid] : it->second) {
                    (void)phi_vid;
                    need(inc_vid);
                }
            }
        }

        // Sound Sparse Conditional Constant Propagation (SCCP) FC-pruning pre-pass:
        // Evaluates scalar constants (incoming constant args, AirConstant, FuncConstGlobal,
        // immutable static-init const_global_shadow_ predicates, air.is_function_constant_defined,
        // air.normalize_function_constant_predicate, and scalar BinOp/Cmp/Cast/Select/Phi) strictly
        // over executable CFG edges BEFORE constructing cfg_succs. This prunes dead FC-guarded
        // branches (including dead external/visible function calls & dead loops) even in cyclic CFGs!
        enum class SccpKind : uint8_t { Top = 0, Const = 1, Bottom = 2 };
        struct SccpVal {
            SccpKind kind = SccpKind::Top;
            uint64_t val = 0;
            uint32_t bit_size = 32;
        };
        auto sccp_int_bits = [&](uint32_t tid) -> uint32_t {
            if (tid >= cur_mod_->types.size()) return 0u;
            const AirType &t = cur_mod_->types[tid];
            if (t.kind != TypeKind::Integer || t.bit_width == 0u || t.bit_width > 64u) return 0u;
            return t.bit_width;
        };
        auto sccp_sext = [](uint64_t v, uint32_t bs) -> int64_t {
            if (bs == 0u || bs >= 64u) return static_cast<int64_t>(v);
            const uint64_t m = (uint64_t(1) << bs) - 1u;
            v &= m;
            if (v & (uint64_t(1) << (bs - 1u))) v |= ~m;
            return static_cast<int64_t>(v);
        };
        auto sccp_meet = [](const SccpVal &a, const SccpVal &b) -> SccpVal {
            if (a.kind == SccpKind::Top) return b;
            if (b.kind == SccpKind::Top) return a;
            if (a.kind == SccpKind::Bottom || b.kind == SccpKind::Bottom) {
                return SccpVal{SccpKind::Bottom, 0, a.bit_size};
            }
            if (a.val == b.val && a.bit_size == b.bit_size) return a;
            return SccpVal{SccpKind::Bottom, 0, a.bit_size};
        };

        std::unordered_map<uint32_t, SccpVal> sccp_vals;
        std::unordered_map<uint32_t, uint32_t> sccp_global_ptr;
        auto resolve_sccp_global = [&](auto &self, uint32_t vid, int depth) -> uint32_t {
            if (depth > 8) return UINT32_MAX;
            if (cur_mod_->lookup_global(vid)) return vid;
            if (auto it = sccp_global_ptr.find(vid); it != sccp_global_ptr.end()) return it->second;
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
                if (c->kind == ValueKind::ConstExprCast && !c->elems.empty()) {
                    return self(self, c->elems[0], depth + 1);
                }
                if (c->kind == ValueKind::ConstExprGep && !c->elems.empty()) {
                    bool all_zero = true;
                    for (size_t i = 1; i < c->elems.size(); ++i) {
                        const AirConstant *ic = cur_mod_->lookup_constant(&fn, c->elems[i]);
                        if (!ic || (ic->kind != ValueKind::ConstNull &&
                                    !(ic->kind == ValueKind::ConstInt && ic->int_val == 0))) {
                            all_zero = false;
                            break;
                        }
                    }
                    if (all_zero) return self(self, c->elems[0], depth + 1);
                }
            }
            return UINT32_MAX;
        };

        // Track any non-FC globals potentially written inside `fn` (including through Cast/Gep/Select/Phi)
        // so const_global_shadow_ folds stay 100% sound.
        std::unordered_map<uint32_t, std::unordered_set<uint32_t>> pre_gptr;
        auto collect_pre_g = [&](uint32_t vid, std::unordered_set<uint32_t> &dst) {
            const uint32_t g = resolve_sccp_global(resolve_sccp_global, vid, 0);
            if (g != UINT32_MAX) dst.insert(g);
            if (auto it = pre_gptr.find(vid); it != pre_gptr.end()) {
                dst.insert(it->second.begin(), it->second.end());
            }
        };
        for (int pass = 0; pass < 4; ++pass) {
            bool ch = false;
            for (uint32_t bi = 0; bi < nbb; ++bi) {
                for (const auto &inst : fn.blocks[bi].insts) {
                    if (inst.value_id == 0u) continue;
                    std::unordered_set<uint32_t> tmp;
                    if ((inst.kind == InstKind::Cast || inst.kind == InstKind::Gep) && !inst.operands.empty()) {
                        collect_pre_g(inst.operands[0], tmp);
                    } else if (inst.kind == InstKind::Select && inst.operands.size() >= 3u) {
                        collect_pre_g(inst.operands[1], tmp);
                        collect_pre_g(inst.operands[2], tmp);
                    } else if (inst.kind == InstKind::Phi) {
                        for (const auto &inc : inst.phi) collect_pre_g(inc.val_id, tmp);
                    }
                    if (!tmp.empty()) {
                        auto &dst = pre_gptr[inst.value_id];
                        const size_t before = dst.size();
                        dst.insert(tmp.begin(), tmp.end());
                        if (dst.size() != before) ch = true;
                    }
                }
            }
            if (!ch) break;
        }
        std::unordered_set<uint32_t> sccp_mutated_globals;
        auto mark_mut_g = [&](uint32_t vid) { collect_pre_g(vid, sccp_mutated_globals); };
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            for (const auto &inst : fn.blocks[bi].insts) {
                if ((inst.kind == InstKind::Store || inst.kind == InstKind::AtomicRmw ||
                     inst.kind == InstKind::CmpXchg) &&
                    !inst.operands.empty()) {
                    mark_mut_g(inst.operands[0]);
                } else if (inst.kind == InstKind::Call) {
                    const AirFunction *cf = cur_mod_->lookup_function(inst.callee_val_id);
                    if (!cf || cf->name != "air.is_function_constant_defined") {
                        for (uint32_t op : inst.operands) mark_mut_g(op);
                    }
                }
            }
        }

        auto try_eval_sccp_global = [&](uint32_t gvid, uint32_t dst_tid, SccpVal &out_sv) -> bool {
            const uint32_t bs = sccp_int_bits(dst_tid);
            if (bs == 0u) return false;
            const uint32_t nbytes = (bs == 1u) ? 1u : std::max<uint32_t>(1u, (bs + 7u) / 8u);
            const uint64_t mask = mask_for_bits(bs);

            // 1. Direct function constant global (always immutable)
            if (auto fcit = cur_mod_->global_to_fc_index.find(gvid); fcit != cur_mod_->global_to_fc_index.end()) {
                auto it = cur_func_constants_->find(fcit->second);
                uint64_t raw = 0u;
                if (it != cur_func_constants_->end()) {
                    const GmAirFuncConstBinding &fb = it->second;
                    const size_t valid = (fb.size > 0 && fb.size <= sizeof(fb.data))
                                             ? static_cast<size_t>(fb.size)
                                             : sizeof(fb.data);
                    const size_t cp = std::min<size_t>(std::min<size_t>(nbytes, 8u), valid);
                    if (cp > 0) std::memcpy(&raw, fb.data, cp);
                }
                const uint64_t v = (bs == 1u) ? ((raw & 0xFFu) ? 1u : 0u) : (raw & mask);
                out_sv = SccpVal{SccpKind::Const, v, bs};
                return true;
            }
            if (in_static_init_ || sccp_mutated_globals.count(gvid)) return false;

            // 2. Derived static_init global tracked in const_global_shadow_ (e.g. __metal_implicit_fc_pred_*)
            const std::pair<const AirModule *, uint32_t> gkey{cur_mod_, gvid};
            if (auto pit = const_global_ptrs_.find(gkey); pit != const_global_ptrs_.end() && pit->second.local_var) {
                auto sit = const_global_shadow_.find(pit->second.local_var);
                if (sit != const_global_shadow_.end() && static_cast<size_t>(nbytes) <= sit->second.size() * 4u) {
                    uint64_t raw = 0u;
                    for (uint32_t bi = 0; bi < nbytes && bi < 8u; ++bi) {
                        const uint32_t w = sit->second[bi / 4u];
                        const uint8_t b = static_cast<uint8_t>((w >> ((bi % 4u) * 8u)) & 0xFFu);
                        raw |= static_cast<uint64_t>(b) << (bi * 8u);
                    }
                    const uint64_t v = (bs == 1u) ? ((raw & 0xFFu) ? 1u : 0u) : (raw & mask);
                    out_sv = SccpVal{SccpKind::Const, v, bs};
                    return true;
                }
                return false;
            }

            // 3. Immutable static constant global with scalar integer initializer
            const AirGlobalVar *gv = cur_mod_->lookup_global(gvid);
            if (gv && gv->is_const && gv->init_val_id > 0) {
                if (const AirConstant *ic = cur_mod_->lookup_constant(nullptr, gv->init_val_id - 1u)) {
                    if (ic->kind == ValueKind::ConstNull) {
                        out_sv = SccpVal{SccpKind::Const, 0u, bs};
                        return true;
                    }
                    if (ic->kind == ValueKind::ConstInt) {
                        const uint64_t raw = static_cast<uint64_t>(ic->int_val);
                        const uint64_t v = (bs == 1u) ? ((raw & 0xFFu) ? 1u : 0u) : (raw & mask);
                        out_sv = SccpVal{SccpKind::Const, v, bs};
                        return true;
                    }
                }
            }
            return false;
        };

        // Seed SCCP from constant incoming arguments in `vals` (enables FC pruning inside inlined helpers!).
        for (const auto &[vid, av] : vals) {
            if (!av.is_ptr && !av.is_agg && av.ssa && av.ssa->num_components == 1) {
                uint64_t cv = 0;
                if (eval_const_u64(av.ssa, cv)) {
                    uint32_t bs = sccp_int_bits(av.type_id);
                    if (bs == 0u && av.ssa->bit_size >= 1u && av.ssa->bit_size <= 64u) bs = av.ssa->bit_size;
                    if (bs > 0u) {
                        sccp_vals[vid] = SccpVal{SccpKind::Const, cv & mask_for_bits(bs), bs};
                        continue;
                    }
                }
            }
            sccp_vals[vid] = SccpVal{SccpKind::Bottom, 0, 32};
        }

        auto get_sccp_val = [&](uint32_t vid) -> SccpVal {
            if (auto it = sccp_vals.find(vid); it != sccp_vals.end()) return it->second;
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
                const uint32_t bs = sccp_int_bits(c->type_id);
                if (bs > 0u) {
                    if (c->kind == ValueKind::ConstInt) {
                        return SccpVal{SccpKind::Const, static_cast<uint64_t>(c->int_val) & mask_for_bits(bs), bs};
                    }
                    if (c->kind == ValueKind::ConstNull) {
                        return SccpVal{SccpKind::Const, 0u, bs};
                    }
                }
                return SccpVal{SccpKind::Bottom, 0, 32};
            }
            if (def_bb.count(vid)) return SccpVal{SccpKind::Top, 0, 32};
            return SccpVal{SccpKind::Bottom, 0, 32};
        };

        auto update_sccp_val = [&](uint32_t vid, const SccpVal &nv) -> bool {
            if (vid == 0u || nv.kind == SccpKind::Top) return false;
            auto it = sccp_vals.find(vid);
            if (it == sccp_vals.end()) {
                sccp_vals.emplace(vid, nv);
                return true;
            }
            const SccpVal merged = sccp_meet(it->second, nv);
            if (merged.kind != it->second.kind || merged.val != it->second.val || merged.bit_size != it->second.bit_size) {
                it->second = merged;
                return true;
            }
            return false;
        };

        std::vector<uint8_t> sccp_bb_exec(nbb, 0);
        std::set<std::pair<uint32_t, uint32_t>> sccp_exec_edges;
        if (nbb > 0) sccp_bb_exec[0] = 1;

        auto mark_sccp_edge = [&](uint32_t u, uint32_t v) -> bool {
            if (v >= nbb) return false;
            bool ch = sccp_exec_edges.insert({u, v}).second;
            if (!sccp_bb_exec[v]) {
                sccp_bb_exec[v] = 1;
                ch = true;
            }
            return ch;
        };

        const size_t sccp_max_iters = std::min<size_t>(nbb * 16u + 64u, 2048u);
        bool sccp_converged = false;
        for (size_t iter = 0; iter < sccp_max_iters; ++iter) {
            bool changed = false;
            for (uint32_t bi = 0; bi < nbb; ++bi) {
                if (!sccp_bb_exec[bi]) continue;
                for (const auto &inst : fn.blocks[bi].insts) {
                    switch (inst.kind) {
                        case InstKind::Phi: {
                            const uint32_t bs = sccp_int_bits(inst.type_id);
                            if (bs == 0u) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                                break;
                            }
                            SccpVal acc{SccpKind::Top, 0, bs};
                            for (const auto &inc : inst.phi) {
                                if (!sccp_exec_edges.count({inc.bb_idx, bi})) continue;
                                SccpVal iv = get_sccp_val(inc.val_id);
                                if (iv.kind == SccpKind::Const) {
                                    iv.bit_size = bs;
                                    iv.val &= mask_for_bits(bs);
                                }
                                acc = sccp_meet(acc, iv);
                            }
                            changed |= update_sccp_val(inst.value_id, acc);
                            break;
                        }
                        case InstKind::Load: {
                            SccpVal lv{SccpKind::Bottom, 0, 32};
                            if (!inst.operands.empty()) {
                                const uint32_t g = resolve_sccp_global(resolve_sccp_global, inst.operands[0], 0);
                                if (g != UINT32_MAX) {
                                    (void)try_eval_sccp_global(g, inst.type_id, lv);
                                }
                            }
                            changed |= update_sccp_val(inst.value_id, lv);
                            break;
                        }
                        case InstKind::Gep: {
                            if (!inst.operands.empty() && inst.value_id != 0u) {
                                const uint32_t g = resolve_sccp_global(resolve_sccp_global, inst.operands[0], 0);
                                if (g != UINT32_MAX) {
                                    bool all_zero = true;
                                    for (size_t i = 1; i < inst.operands.size(); ++i) {
                                        const SccpVal iv = get_sccp_val(inst.operands[i]);
                                        if (iv.kind != SccpKind::Const || iv.val != 0u) {
                                            all_zero = false;
                                            break;
                                        }
                                    }
                                    if (all_zero && sccp_global_ptr.emplace(inst.value_id, g).second) changed = true;
                                }
                            }
                            changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                            break;
                        }
                        case InstKind::Cast: {
                            if ((inst.opcode == 11 || inst.opcode == 12 || inst.opcode == 0xFFFFu) &&
                                !inst.operands.empty() && inst.value_id != 0u) {
                                const uint32_t g = resolve_sccp_global(resolve_sccp_global, inst.operands[0], 0);
                                if (g != UINT32_MAX && sccp_global_ptr.emplace(inst.value_id, g).second) changed = true;
                            }
                            const uint32_t dbs = sccp_int_bits(inst.type_id);
                            if (dbs == 0u || inst.operands.empty()) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                                break;
                            }
                            const SccpVal sv = get_sccp_val(inst.operands[0]);
                            if (sv.kind == SccpKind::Top) break;
                            if (sv.kind == SccpKind::Bottom) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, dbs});
                                break;
                            }
                            SccpVal out{SccpKind::Bottom, 0, dbs};
                            const uint64_t dm = mask_for_bits(dbs);
                            if (inst.opcode == 0 || inst.opcode == 1 || inst.opcode == 0xFFFFu ||
                                (inst.opcode == 11 && sv.bit_size == dbs)) {
                                out = SccpVal{SccpKind::Const, sv.val & dm, dbs};
                            } else if (inst.opcode == 2) {
                                out = SccpVal{SccpKind::Const, static_cast<uint64_t>(sccp_sext(sv.val, sv.bit_size)) & dm, dbs};
                            }
                            changed |= update_sccp_val(inst.value_id, out);
                            break;
                        }
                        case InstKind::BinOp: {
                            const uint32_t bs = sccp_int_bits(inst.type_id);
                            if (bs == 0u || inst.operands.size() < 2u) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                                break;
                            }
                            const uint64_t mask = mask_for_bits(bs);
                            const SccpVal a = get_sccp_val(inst.operands[0]);
                            const SccpVal b = get_sccp_val(inst.operands[1]);
                            // Short-circuit identities (e.g. `hasColorProgram && runtimeCond` -> false)
                            if (inst.opcode == 10 &&
                                ((a.kind == SccpKind::Const && (a.val & mask) == 0u) ||
                                 (b.kind == SccpKind::Const && (b.val & mask) == 0u))) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Const, 0u, bs});
                                break;
                            }
                            if (inst.opcode == 11 &&
                                ((a.kind == SccpKind::Const && (a.val & mask) == mask) ||
                                 (b.kind == SccpKind::Const && (b.val & mask) == mask))) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Const, mask, bs});
                                break;
                            }
                            if (inst.opcode == 2 &&
                                ((a.kind == SccpKind::Const && (a.val & mask) == 0u) ||
                                 (b.kind == SccpKind::Const && (b.val & mask) == 0u))) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Const, 0u, bs});
                                break;
                            }
                            if (a.kind == SccpKind::Bottom || b.kind == SccpKind::Bottom) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, bs});
                                break;
                            }
                            if (a.kind == SccpKind::Top || b.kind == SccpKind::Top) break;
                            const uint64_t ua = a.val & mask, ub = b.val & mask;
                            bool ok = true;
                            uint64_t rv = 0u;
                            switch (inst.opcode) {
                                case 0: rv = (ua + ub) & mask; break;
                                case 1: rv = (ua - ub) & mask; break;
                                case 2: rv = (ua * ub) & mask; break;
                                case 3: if (ub == 0u) ok = false; else rv = (ua / ub) & mask; break;
                                case 4: {
                                    const int64_t sa = sccp_sext(ua, bs), sb = sccp_sext(ub, bs);
                                    if (sb == 0 || (sb == -1 && sa == std::numeric_limits<int64_t>::min())) ok = false;
                                    else rv = static_cast<uint64_t>(sa / sb) & mask;
                                    break;
                                }
                                case 5: if (ub == 0u) ok = false; else rv = (ua % ub) & mask; break;
                                case 6: {
                                    const int64_t sa = sccp_sext(ua, bs), sb = sccp_sext(ub, bs);
                                    if (sb == 0 || (sb == -1 && sa == std::numeric_limits<int64_t>::min())) ok = false;
                                    else rv = static_cast<uint64_t>(sa % sb) & mask;
                                    break;
                                }
                                case 7: if (ub >= bs) ok = false; else rv = (ua << ub) & mask; break;
                                case 8: if (ub >= bs) ok = false; else rv = (ua >> ub) & mask; break;
                                case 9: if (ub >= bs) ok = false; else rv = static_cast<uint64_t>(sccp_sext(ua, bs) >> ub) & mask; break;
                                case 10: rv = (ua & ub) & mask; break;
                                case 11: rv = (ua | ub) & mask; break;
                                case 12: rv = (ua ^ ub) & mask; break;
                                default: ok = false; break;
                            }
                            changed |= update_sccp_val(
                                inst.value_id, ok ? SccpVal{SccpKind::Const, rv, bs} : SccpVal{SccpKind::Bottom, 0, bs});
                            break;
                        }
                        case InstKind::Cmp: {
                            if (inst.opcode < 32 || inst.opcode > 41 || inst.operands.size() < 2u ||
                                sccp_int_bits(inst.type_id) != 1u) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 1});
                                break;
                            }
                            const SccpVal a = get_sccp_val(inst.operands[0]);
                            const SccpVal b = get_sccp_val(inst.operands[1]);
                            if (a.kind == SccpKind::Bottom || b.kind == SccpKind::Bottom) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 1});
                                break;
                            }
                            if (a.kind == SccpKind::Top || b.kind == SccpKind::Top) break;
                            const uint32_t bs = a.bit_size;
                            if (bs == 0u || bs != b.bit_size) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 1});
                                break;
                            }
                            const uint64_t m = mask_for_bits(bs);
                            const uint64_t ua = a.val & m, ub = b.val & m;
                            const int64_t sa = sccp_sext(ua, bs), sb = sccp_sext(ub, bs);
                            bool r = false;
                            switch (inst.opcode) {
                                case 32: r = (ua == ub); break;
                                case 33: r = (ua != ub); break;
                                case 34: r = (ua > ub); break;
                                case 35: r = (ua >= ub); break;
                                case 36: r = (ua < ub); break;
                                case 37: r = (ua <= ub); break;
                                case 38: r = (sa > sb); break;
                                case 39: r = (sa >= sb); break;
                                case 40: r = (sa < sb); break;
                                case 41: r = (sa <= sb); break;
                                default: break;
                            }
                            changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Const, r ? 1u : 0u, 1});
                            break;
                        }
                        case InstKind::Select: {
                            const uint32_t bs = sccp_int_bits(inst.type_id);
                            if (bs == 0u || inst.operands.size() < 3u) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                                break;
                            }
                            const SccpVal cv = get_sccp_val(inst.operands[0]);
                            if (cv.kind == SccpKind::Top) break;
                            if (cv.kind == SccpKind::Const) {
                                SccpVal picked = get_sccp_val((cv.val & 1u) ? inst.operands[1] : inst.operands[2]);
                                if (picked.kind == SccpKind::Const) {
                                    picked.bit_size = bs;
                                    picked.val &= mask_for_bits(bs);
                                }
                                changed |= update_sccp_val(inst.value_id, picked);
                            } else {
                                const SccpVal tv = get_sccp_val(inst.operands[1]);
                                const SccpVal fv = get_sccp_val(inst.operands[2]);
                                changed |= update_sccp_val(inst.value_id, sccp_meet(tv, fv));
                            }
                            break;
                        }
                        case InstKind::Call: {
                            const AirFunction *cf = cur_mod_->lookup_function(inst.callee_val_id);
                            if (cf && cf->name == "air.is_function_constant_defined") {
                                if (!inst.operands.empty()) {
                                    const uint32_t g = resolve_sccp_global(resolve_sccp_global, inst.operands[0], 0);
                                    if (g != UINT32_MAX) {
                                        auto fcit = cur_mod_->global_to_fc_index.find(g);
                                        const bool defined = (fcit != cur_mod_->global_to_fc_index.end()) &&
                                                             (cur_func_constants_->find(fcit->second) !=
                                                              cur_func_constants_->end());
                                        changed |= update_sccp_val(
                                            inst.value_id, SccpVal{SccpKind::Const, defined ? 1u : 0u, 1});
                                        break;
                                    }
                                }
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 1});
                                break;
                            }
                            if (cf && starts_with(cf->name, "air.normalize_function_constant_predicate")) {
                                const uint32_t dbs = sccp_int_bits(inst.type_id);
                                if (dbs > 0u && !inst.operands.empty()) {
                                    const SccpVal sv = get_sccp_val(inst.operands[0]);
                                    if (sv.kind == SccpKind::Top) break;
                                    if (sv.kind == SccpKind::Const) {
                                        changed |= update_sccp_val(
                                            inst.value_id, SccpVal{SccpKind::Const, (sv.val != 0u) ? 1u : 0u, dbs});
                                        break;
                                    }
                                }
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, dbs ? dbs : 1u});
                                break;
                            }
                            if (inst.value_id != 0u) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                            }
                            break;
                        }
                        case InstKind::Br: {
                            if (!inst.br_is_cond) {
                                changed |= mark_sccp_edge(bi, inst.br_true_bb);
                            } else {
                                const SccpVal cv = get_sccp_val(inst.br_cond_val);
                                if (cv.kind == SccpKind::Const) {
                                    changed |= mark_sccp_edge(bi, (cv.val & 1u) ? inst.br_true_bb : inst.br_false_bb);
                                } else if (cv.kind == SccpKind::Bottom) {
                                    changed |= mark_sccp_edge(bi, inst.br_true_bb);
                                    changed |= mark_sccp_edge(bi, inst.br_false_bb);
                                }
                            }
                            break;
                        }
                        case InstKind::Switch: {
                            if (inst.operands.empty()) {
                                changed |= mark_sccp_edge(bi, inst.br_false_bb);
                                break;
                            }
                            const SccpVal sv = get_sccp_val(inst.operands[0]);
                            if (sv.kind == SccpKind::Const) {
                                const uint64_t sm = mask_for_bits(sv.bit_size);
                                uint32_t target = inst.br_false_bb;
                                for (const auto &sc : inst.sw_cases) {
                                    if ((sc.val & sm) == (sv.val & sm)) {
                                        target = sc.bb_idx;
                                        break;
                                    }
                                }
                                changed |= mark_sccp_edge(bi, target);
                            } else if (sv.kind == SccpKind::Bottom) {
                                changed |= mark_sccp_edge(bi, inst.br_false_bb);
                                for (const auto &sc : inst.sw_cases) changed |= mark_sccp_edge(bi, sc.bb_idx);
                            }
                            break;
                        }
                        default:
                            if (inst.value_id != 0u) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                            }
                            break;
                    }
                }
            }
            if (!changed) {
                // Soundness guard: if any executable terminator still references a Top value
                // (e.g., self-referential unseeded PHI), promote it to Bottom and continue.
                bool promoted = false;
                for (uint32_t bi = 0; bi < nbb; ++bi) {
                    if (!sccp_bb_exec[bi] || fn.blocks[bi].insts.empty()) continue;
                    const auto &term = fn.blocks[bi].insts.back();
                    if (term.kind == InstKind::Br && term.br_is_cond &&
                        get_sccp_val(term.br_cond_val).kind == SccpKind::Top) {
                        promoted |= update_sccp_val(term.br_cond_val, SccpVal{SccpKind::Bottom, 0, 1});
                    } else if (term.kind == InstKind::Switch && !term.operands.empty() &&
                               get_sccp_val(term.operands[0]).kind == SccpKind::Top) {
                        promoted |= update_sccp_val(term.operands[0], SccpVal{SccpKind::Bottom, 0, 32});
                    }
                }
                if (!promoted) {
                    sccp_converged = true;
                    break;
                }
            }
        }

        // Check reachability from BB0 & run Kahn's topological sort to detect acyclic DAGs!
        // Acyclic DAGs (including 754-block QuartzCore uber-shaders!) emit as a flat, depth-1
        // sequence of `if (pc == bi)` with NO nir_loop, so nir_lower_vars_to_ssa + nir_opt_dead_cf
        // collapses dead FC branches in milliseconds!
        std::vector<std::vector<uint32_t>> cfg_succs(nbb);
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            if (fn.blocks[bi].insts.empty()) continue;
            if (sccp_converged && !sccp_bb_exec[bi]) continue;
            const auto &term = fn.blocks[bi].insts.back();
            auto add_s = [&](uint32_t s) {
                if (s >= nbb) return;
                if (sccp_converged && !sccp_exec_edges.count({bi, s})) return;
                if (std::find(cfg_succs[bi].begin(), cfg_succs[bi].end(), s) == cfg_succs[bi].end()) {
                    cfg_succs[bi].push_back(s);
                }
            };
            if (term.kind == InstKind::Br) {
                add_s(term.br_true_bb);
                if (term.br_is_cond) add_s(term.br_false_bb);
            } else if (term.kind == InstKind::Switch) {
                add_s(term.br_false_bb);
                for (const auto &sc : term.sw_cases) add_s(sc.bb_idx);
            }
        }
        std::vector<uint8_t> reach(nbb, 0);
        std::vector<uint32_t> bfs;
        if (nbb > 0) { reach[0] = 1; bfs.push_back(0); }
        for (size_t qi = 0; qi < bfs.size(); ++qi) {
            for (uint32_t s : cfg_succs[bfs[qi]]) {
                if (!reach[s]) { reach[s] = 1; bfs.push_back(s); }
            }
        }
        std::vector<uint32_t> indeg(nbb, 0);
        for (uint32_t u : bfs) {
            for (uint32_t v : cfg_succs[u]) ++indeg[v];
        }
        std::vector<uint32_t> topo;
        topo.reserve(bfs.size());
        std::vector<uint32_t> q;
        for (uint32_t u : bfs) {
            if (indeg[u] == 0) q.push_back(u);
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            uint32_t u = q[qi];
            topo.push_back(u);
            for (uint32_t v : cfg_succs[u]) {
                if (--indeg[v] == 0) q.push_back(v);
            }
        }
        const bool is_dag = (topo.size() == bfs.size());
        cur_fn_is_dag_ = is_dag;
        cur_fn_live_bbs_ = static_cast<uint32_t>(bfs.size());
        std::vector<uint8_t> live_bb(nbb, 0);
        std::vector<uint8_t> bb_is_dynamic(nbb, 0);
        if (nbb > 0) {
            live_bb[0] = 1;
            bb_is_dynamic[0] = (dynamic_cf_depth_ > 0) ? 1u : 0u;
        }

        // Unified block prefix emitter (loads PHIs/spills, lowers all non-terminator instructions,
        // spills cross-BB defs, and returns the block's terminator instruction if present).
        auto emit_block_prefix = [&](uint32_t bi,
                                     bool dag_mode,
                                     bool irr_loop_mode,
                                     std::unordered_map<uint32_t, AirVal> &bb_vals,
                                     const AirInst *&out_term) -> bool {
            bb_vals = vals;
            out_term = nullptr;
            if (dag_mode) {
                // At top-level DAG (outside all loops), all predecessors of `bi` have already been emitted,
                // so any constant PHI defined in `bi` is permanently invariant across all dominated loops!
                for (const auto &inst : fn.blocks[bi].insts) {
                    if (inst.kind != InstKind::Phi) break;
                    auto pit = phi_const_state.find(inst.value_id);
                    if (pit != phi_const_state.end() && pit->second.has_val && !pit->second.dynamic) {
                        finalized_const_phis[inst.value_id] = ConstScalar{pit->second.val, pit->second.bit_size};
                    }
                }
            }
            for (uint32_t vid : bb_needed_phis[bi]) {
                if (dag_mode) {
                    auto pit = phi_const_state.find(vid);
                    if (pit != phi_const_state.end() && pit->second.has_val && !pit->second.dynamic) {
                        AirVal av;
                        av.type_id = phi_slots[vid].type_id;
                        av.ssa = (pit->second.bit_size == 1)
                                     ? nir_imm_bool(&b_, (pit->second.val & 1u) != 0)
                                     : nir_imm_intN_t(&b_, pit->second.val, pit->second.bit_size);
                        bb_vals[vid] = std::move(av);
                        continue;
                    }
                } else if (!irr_loop_mode) {
                    auto fit = finalized_const_phis.find(vid);
                    if (fit != finalized_const_phis.end()) {
                        AirVal av;
                        av.type_id = phi_slots[vid].type_id;
                        av.ssa = (fit->second.bit_size == 1)
                                     ? nir_imm_bool(&b_, (fit->second.val & 1u) != 0)
                                     : nir_imm_intN_t(&b_, fit->second.val, fit->second.bit_size);
                        bb_vals[vid] = std::move(av);
                        continue;
                    }
                }
                AirVal av;
                if (load_from_slot(vid, phi_slots[vid], av)) bb_vals[vid] = std::move(av);
            }
            for (uint32_t vid : bb_needed_spills[bi]) {
                if (!irr_loop_mode) {
                    auto xit = xbb_const_scalar.find(vid);
                    if (xit != xbb_const_scalar.end()) {
                        AirVal av;
                        av.type_id = cross_bb_spills[vid].type_id;
                        av.ssa = (xit->second.bit_size == 1)
                                     ? nir_imm_bool(&b_, (xit->second.val & 1u) != 0)
                                     : nir_imm_intN_t(&b_, xit->second.val, xit->second.bit_size);
                        bb_vals[vid] = std::move(av);
                        continue;
                    }
                }
                AirVal av;
                if (load_from_slot(vid, cross_bb_spills[vid], av)) bb_vals[vid] = std::move(av);
            }
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.kind == InstKind::Phi) continue;
                if (bi == 0 && hoisted_allocas.count(inst.value_id)) continue;
                if (inst.kind == InstKind::Ret || inst.kind == InstKind::Unreachable ||
                    inst.kind == InstKind::Br || inst.kind == InstKind::Switch) {
                    out_term = &inst;
                    break;
                }
                if (!lower_non_term_inst(fn, inst, bb_vals)) return false;
                if (inst.value_id != 0) {
                    if (auto sit = cross_bb_spills.find(inst.value_id); sit != cross_bb_spills.end()) {
                        const AirVal &dv = bb_vals[inst.value_id];
                        if (!store_to_slot(inst.value_id, sit->second, dv)) return false;
                        if (!irr_loop_mode && !sit->second.is_ptr_offset && !sit->second.is_agg && sit->second.var &&
                            dv.ssa && dv.ssa->num_components == 1) {
                            uint64_t cv = 0;
                            if (eval_const_u64(dv.ssa, cv)) {
                                xbb_const_scalar[inst.value_id] = ConstScalar{cv, dv.ssa->bit_size};
                            } else {
                                xbb_const_scalar.erase(inst.value_id);
                            }
                        } else {
                            xbb_const_scalar.erase(inst.value_id);
                        }
                    }
                }
            }
            return true;
        };

        auto emit_block_term_pcvar = [&](uint32_t bi,
                                         const AirInst *term,
                                         std::unordered_map<uint32_t, AirVal> &bb_vals,
                                         bool dag_mode,
                                         uint32_t loop_hdr,
                                         const std::unordered_set<uint32_t> *loop_members,
                                         bool irr_loop_mode) -> bool {
            auto emit_exit = [&]() {
                nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(nbb)), 1);
                if (loop_hdr != UINT32_MAX || irr_loop_mode) {
                    nir_jump(&b_, nir_jump_break);
                }
            };
            auto emit_edge_transition = [&](uint32_t target, bool track_const) -> bool {
                if (!emit_edge_copies(bi, target, bb_vals, track_const)) return false;
                nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(target)), 1);
                if ((loop_hdr != UINT32_MAX || irr_loop_mode) && loop_members && !loop_members->count(target)) {
                    nir_jump(&b_, nir_jump_break);
                } else if (loop_hdr != UINT32_MAX && target == loop_hdr) {
                    nir_jump(&b_, nir_jump_continue);
                }
                return true;
            };
            if (!term) {
                emit_exit();
                return true;
            }
            if (term->kind == InstKind::Ret) {
                if (!term->operands.empty()) {
                    AirVal rv = get_val(fn, bb_vals, term->operands[0]);
                    if (has_ret_slot) {
                        if (!store_to_slot(kRetSlotVid, ret_slot, rv)) return false;
                    } else {
                        out_ret = std::move(rv);
                    }
                }
                emit_exit();
                return true;
            }
            if (term->kind == InstKind::Unreachable) {
                emit_exit();
                return true;
            }
            if (term->kind == InstKind::Br) {
                if (!term->br_is_cond) {
                    if (term->br_true_bb < nbb) {
                        live_bb[term->br_true_bb] = 1;
                        if (bb_is_dynamic[bi]) bb_is_dynamic[term->br_true_bb] = 1;
                    }
                    return emit_edge_transition(term->br_true_bb, dag_mode);
                }
                AirVal cond = get_val(fn, bb_vals, term->br_cond_val);
                nir_def *c1 = cond.ssa ? cond.ssa : nir_imm_false(&b_);
                bool const_cond = false;
                bool have_const_cond = eval_const_bool(c1, const_cond);
                if (!have_const_cond && sccp_converged) {
                    const SccpVal scv = get_sccp_val(term->br_cond_val);
                    if (scv.kind == SccpKind::Const) {
                        const_cond = (scv.val & 1u) != 0;
                        have_const_cond = true;
                    }
                }
                if (have_const_cond) {
                    const uint32_t target = const_cond ? term->br_true_bb : term->br_false_bb;
                    if (target < nbb) {
                        live_bb[target] = 1;
                        if (bb_is_dynamic[bi]) bb_is_dynamic[target] = 1;
                    }
                    return emit_edge_transition(target, dag_mode);
                }
                if (term->br_true_bb < nbb) {
                    live_bb[term->br_true_bb] = 1;
                    bb_is_dynamic[term->br_true_bb] = 1;
                }
                if (term->br_false_bb < nbb) {
                    live_bb[term->br_false_bb] = 1;
                    bb_is_dynamic[term->br_false_bb] = 1;
                }
                nir_if *bif = nir_push_if(&b_, c1);
                bool ok = emit_edge_transition(term->br_true_bb, dag_mode);
                nir_push_else(&b_, bif);
                if (ok) ok = emit_edge_transition(term->br_false_bb, dag_mode);
                nir_pop_if(&b_, bif);
                return ok;
            }
            if (term->kind == InstKind::Switch) {
                AirVal sv = get_val(fn, bb_vals, term->operands[0]);
                nir_def *sval = sv.ssa ? sv.ssa : nir_imm_int(&b_, 0);
                uint64_t const_sv = 0;
                bool have_const_sv = eval_const_u64(sval, const_sv);
                if (!have_const_sv && sccp_converged && !term->operands.empty()) {
                    const SccpVal ssv = get_sccp_val(term->operands[0]);
                    if (ssv.kind == SccpKind::Const) {
                        const_sv = ssv.val;
                        have_const_sv = true;
                    }
                }
                if (have_const_sv) {
                    uint32_t target = term->br_false_bb;
                    const uint64_t sm = mask_for_bits(sval->bit_size);
                    for (const auto &sc : term->sw_cases) {
                        if ((sc.val & sm) == (const_sv & sm)) {
                            target = sc.bb_idx;
                            break;
                        }
                    }
                    if (target < nbb) {
                        live_bb[target] = 1;
                        if (bb_is_dynamic[bi]) bb_is_dynamic[target] = 1;
                    }
                    return emit_edge_transition(target, dag_mode);
                }
                std::vector<nir_if *> sw_ifs;
                bool ok = true;
                for (const auto &sc : term->sw_cases) {
                    if (sc.bb_idx < nbb) {
                        live_bb[sc.bb_idx] = 1;
                        bb_is_dynamic[sc.bb_idx] = 1;
                    }
                    nir_if *sif = nir_push_if(&b_, nir_ieq_imm(&b_, sval, static_cast<int64_t>(sc.val)));
                    sw_ifs.push_back(sif);
                    if (ok) ok = emit_edge_transition(sc.bb_idx, dag_mode);
                    nir_push_else(&b_, sif);
                }
                if (term->br_false_bb < nbb) {
                    live_bb[term->br_false_bb] = 1;
                    bb_is_dynamic[term->br_false_bb] = 1;
                }
                if (ok) ok = emit_edge_transition(term->br_false_bb, dag_mode);
                for (auto it = sw_ifs.rbegin(); it != sw_ifs.rend(); ++it) {
                    nir_pop_if(&b_, *it);
                }
                return ok;
            }
            emit_exit();
            return true;
        };

        // Unified block emitter (pc_var mode):
        auto emit_block = [&](uint32_t bi,
                              bool dag_mode,
                              uint32_t loop_hdr,
                              const std::unordered_set<uint32_t> *loop_members,
                              bool irr_loop_mode) -> bool {
            std::unordered_map<uint32_t, AirVal> bb_vals;
            const AirInst *term = nullptr;
            if (!emit_block_prefix(bi, dag_mode, irr_loop_mode, bb_vals, term)) return false;
            return emit_block_term_pcvar(bi, term, bb_vals, dag_mode, loop_hdr, loop_members, irr_loop_mode);
        };

        // Post-dominator-driven structured DAG emitter:
        // Replaces flat `if (pc_var == K)` state-machine dispatch with true nested
        // `nir_push_if / nir_push_else` control flow and direct single-successor fallthrough,
        // eliminating hundreds of `cmps.s.eq` + `sel.b32` state checks and collapsing live ranges
        // so complex CS/FS shaders achieve full register efficiency & subgroup occupancy.
        struct DagSuperNode {
            uint32_t entry = 0;
            bool is_loop = false;
        };
        static const bool s_disable_structured_cfg = []() {
            const char *e = std::getenv("GM_AIR_DISABLE_STRUCTURED_CFG");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        auto emit_structured_dag =
            [&](const std::vector<DagSuperNode> &snodes,
                const std::unordered_map<uint32_t, uint32_t> &bb_to_sn,
                const std::vector<std::vector<uint32_t>> &sn_succs,
                const std::vector<uint32_t> &sn_topo,
                const std::unordered_set<uint32_t> *region_set,
                uint32_t loop_hdr,
                uint32_t region_entry,
                const std::function<bool(uint32_t)> &emit_child_loop,
                const std::function<const std::unordered_set<uint32_t> &(uint32_t)> *get_loop_members) -> bool {
            const uint32_t nsn = static_cast<uint32_t>(snodes.size());
            const uint32_t EXIT = nsn;
            const bool top_level_dag = (loop_hdr == UINT32_MAX);
            auto entry_it = bb_to_sn.find(region_entry);
            if (nsn == 0u || entry_it == bb_to_sn.end()) return true;

            std::vector<std::vector<uint32_t>> sn_preds(nsn);
            for (uint32_t u = 0u; u < nsn; ++u) {
                for (uint32_t v : sn_succs[u]) {
                    sn_preds[v].push_back(u);
                }
            }

            std::vector<uint8_t> sn_has_ext_exit(nsn, 0);
            std::vector<uint8_t> sn_has_bypass(nsn, 0);
            auto inspect_bb = [&](uint32_t u, uint32_t bi, const std::unordered_set<uint32_t> *child_set) {
                bool saw_term = false;
                for (const auto &inst : fn.blocks[bi].insts) {
                    if (inst.kind == InstKind::Ret || inst.kind == InstKind::Unreachable) {
                        saw_term = true;
                        sn_has_ext_exit[u] = 1;
                        if (top_level_dag || child_set != nullptr) sn_has_bypass[u] = 1;
                        break;
                    }
                    if (inst.kind == InstKind::Br || inst.kind == InstKind::Switch) {
                        saw_term = true;
                        break;
                    }
                }
                if (!saw_term) {
                    sn_has_ext_exit[u] = 1;
                    if (top_level_dag || child_set != nullptr) sn_has_bypass[u] = 1;
                }
                for (uint32_t t : cfg_succs[bi]) {
                    if (child_set && child_set->count(t)) continue;
                    if (loop_hdr != UINT32_MAX && t == loop_hdr) {
                        sn_has_ext_exit[u] = 1;
                        if (child_set != nullptr) sn_has_bypass[u] = 1;
                    } else if (region_set && !region_set->count(t)) {
                        sn_has_ext_exit[u] = 1;
                        if (child_set != nullptr) sn_has_bypass[u] = 1;
                    } else if (!bb_to_sn.count(t)) {
                        sn_has_ext_exit[u] = 1;
                        if (top_level_dag || child_set != nullptr) sn_has_bypass[u] = 1;
                    }
                }
            };
            for (uint32_t u = 0u; u < nsn; ++u) {
                if (snodes[u].is_loop && get_loop_members) {
                    const auto &cset = (*get_loop_members)(snodes[u].entry);
                    for (uint32_t bi : cset) inspect_bb(u, bi, &cset);
                } else {
                    inspect_bb(u, snodes[u].entry, nullptr);
                }
            }

            // Immediate post-dominator tree over DAG supernodes + virtual EXIT node.
            std::vector<uint32_t> ipdom(nsn + 1u, EXIT);
            std::vector<uint32_t> pdom_depth(nsn + 1u, 0u);
            auto pdom_lca = [&](uint32_t a, uint32_t b) -> uint32_t {
                while (a != b) {
                    if (pdom_depth[a] > pdom_depth[b]) a = ipdom[a];
                    else if (pdom_depth[b] > pdom_depth[a]) b = ipdom[b];
                    else { a = ipdom[a]; b = ipdom[b]; }
                }
                return a;
            };
            for (size_t ri = sn_topo.size(); ri > 0u; --ri) {
                const uint32_t u = sn_topo[ri - 1u];
                uint32_t d = UINT32_MAX;
                for (uint32_t v : sn_succs[u]) {
                    d = (d == UINT32_MAX) ? v : pdom_lca(d, v);
                }
                if (sn_has_bypass[u] || d == UINT32_MAX) {
                    d = (d == UINT32_MAX) ? EXIT : pdom_lca(d, EXIT);
                }
                ipdom[u] = d;
                pdom_depth[u] = pdom_depth[d] + 1u;
            }

            auto collect_sub = [&](uint32_t start, uint32_t stop) -> std::unordered_set<uint32_t> {
                std::unordered_set<uint32_t> sub;
                if (start == stop || start >= nsn) return sub;
                std::vector<uint32_t> q;
                q.push_back(start);
                sub.insert(start);
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    const uint32_t cur = q[qi];
                    for (uint32_t v : sn_succs[cur]) {
                        if (v == stop || v >= nsn) continue;
                        if (sub.insert(v).second) q.push_back(v);
                    }
                }
                return sub;
            };

            static const bool s_disable_struct_tail = []() {
                const char *e = std::getenv("GM_AIR_DISABLE_STRUCT_TAIL");
                return e && e[0] != '\0' && e[0] != '0';
            }();

            auto is_dup_leaf = [&](uint32_t x, uint32_t stop) -> bool {
                if (x >= nsn || snodes[x].is_loop) return false;
                if (sn_has_bypass[x]) return false;
                if (!sn_succs[x].empty()) {
                    if (s_disable_struct_tail || stop == EXIT ||
                        sn_succs[x].size() != 1u || sn_succs[x][0] != stop) {
                        return false;
                    }
                }
                const auto &insts = fn.blocks[snodes[x].entry].insts;
                if (s_disable_struct_tail) {
                    return insts.size() <= 8u;
                }
                if (insts.size() > 24u) return false;
                size_t non_phi = 0u;
                for (const auto &ins : insts) {
                    if (ins.kind != InstKind::Phi) ++non_phi;
                }
                return non_phi <= 12u;
            };

            auto is_clean_single_entry = [&](uint32_t start, uint32_t stop, uint32_t parent_u,
                                             const std::unordered_set<uint32_t> &sub) -> bool {
                if (sub.empty()) return true;
                if (!is_dup_leaf(start, stop)) {
                    if (sn_preds[start].size() != 1u || sn_preds[start][0] != parent_u) return false;
                }
                for (uint32_t x : sub) {
                    if (stop != EXIT && sn_has_bypass[x]) return false;
                    if (x == start || is_dup_leaf(x, stop)) continue;
                    for (uint32_t p : sn_preds[x]) {
                        if (!sub.count(p)) return false;
                    }
                }
                return true;
            };

            auto is_clean_bounded_region = [&](uint32_t start, uint32_t m_stop) -> bool {
                if (m_stop == EXIT || m_stop >= nsn || start == m_stop) return false;
                if (sn_has_bypass[start] || (s_disable_struct_tail && sn_has_ext_exit[start])) return false;
                const auto reg = collect_sub(start, m_stop);
                for (uint32_t x : reg) {
                    if (sn_has_bypass[x] || (s_disable_struct_tail && sn_has_ext_exit[x])) return false;
                    if (x == start) continue;
                    for (uint32_t p : sn_preds[x]) {
                        if (!reg.count(p)) return false;
                    }
                }
                return true;
            };

            auto map_bb_to_sn = [&](uint32_t t_bb) -> uint32_t {
                if (loop_hdr != UINT32_MAX && t_bb == loop_hdr) return EXIT;
                if (region_set && !region_set->count(t_bb)) return EXIT;
                auto it = bb_to_sn.find(t_bb);
                return (it != bb_to_sn.end()) ? it->second : EXIT;
            };

            std::function<bool(uint32_t, uint32_t, bool)> emit_range;

            auto emit_pcvar_fallback_tail = [&](uint32_t u_start, uint32_t stop_sn) -> bool {
                const auto sub = collect_sub(u_start, stop_sn);
                std::vector<uint32_t> sub_topo;
                sub_topo.reserve(sub.size());
                for (uint32_t sni : sn_topo) {
                    if (sni == u_start || !sub.count(sni)) continue;
                    sub_topo.push_back(sni);
                }
                std::unordered_set<uint32_t> emitted;
                emitted.reserve(sub_topo.size());
                for (size_t idx = 0; idx < sub_topo.size(); ++idx) {
                    const uint32_t sni = sub_topo[idx];
                    if (emitted.count(sni)) continue;
                    const DagSuperNode &sn = snodes[sni];
                    if (!live_bb[sn.entry]) continue;

                    // Single-entry structured resumption: if all remaining un-emitted nodes in
                    // sub_topo after `sni` can ONLY be entered through `sni` (no bypass edge
                    // from any already-emitted or external node), resume full structured
                    // `emit_range` inside a single `if (pc == sn.entry)` guard!
                    if (idx + 1u < sub_topo.size()) {
                        std::unordered_set<uint32_t> rem_set;
                        rem_set.reserve(sub_topo.size() - idx - 1u);
                        for (size_t j = idx + 1u; j < sub_topo.size(); ++j) {
                            if (!emitted.count(sub_topo[j])) rem_set.insert(sub_topo[j]);
                        }
                        bool can_resume = !rem_set.empty();
                        for (uint32_t rx : rem_set) {
                            for (uint32_t p : sn_preds[rx]) {
                                if (p != sni && !rem_set.count(p)) {
                                    can_resume = false;
                                    break;
                                }
                            }
                            if (!can_resume) break;
                        }
                        if (can_resume) {
                            const bool dyn = top_level_dag && (bb_is_dynamic[sn.entry] != 0);
                            if (dyn) ++dynamic_cf_depth_;
                            nir_if *nif = nir_push_if(
                                &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(sn.entry)));
                            bool ok = emit_range(sni, stop_sn, false);
                            nir_pop_if(&b_, nif);
                            if (dyn) --dynamic_cf_depth_;
                            return ok;
                        }

                        // Sub-hammock structured resumption: when a shared merge/tail node `h_stop`
                        // (e.g. loop latch or early-out target reachable from `u_start`) blocked
                        // full-suffix resumption, still emit the closed single-entry hammock
                        // `[sni .. h_stop)` with full structured `emit_range` and store `pc_var = h_stop`
                        // strictly on edges transitioning to `h_stop`!
                        if (!s_disable_struct_tail) {
                            auto try_hammock_stop = [&](uint32_t h_stop,
                                                        std::unordered_set<uint32_t> &out_h) -> bool {
                                if (h_stop == EXIT || h_stop >= nsn || h_stop == sni) return false;
                                if (h_stop != stop_sn && !sub.count(h_stop)) return false;
                                auto h = collect_sub(sni, h_stop);
                                if (h.size() < 2u) return false;
                                for (uint32_t x : h) {
                                    if (emitted.count(x) || !sub.count(x)) return false;
                                    if (sn_has_bypass[x]) return false;
                                    if (x != sni) {
                                        for (uint32_t p : sn_preds[x]) {
                                            if (!h.count(p)) return false;
                                        }
                                    }
                                    for (uint32_t v : sn_succs[x]) {
                                        if (v != h_stop && !h.count(v)) return false;
                                    }
                                }
                                out_h = std::move(h);
                                return true;
                            };

                            std::vector<uint32_t> cand_stops;
                            // 1) Earliest reachable node in sub_topo with an external predecessor.
                            const auto reach_all = collect_sub(sni, stop_sn);
                            for (size_t j = idx + 1u; j < sub_topo.size(); ++j) {
                                const uint32_t cj = sub_topo[j];
                                if (emitted.count(cj) || !reach_all.count(cj)) continue;
                                bool has_ext_pred = false;
                                for (uint32_t p : sn_preds[cj]) {
                                    if (!reach_all.count(p)) {
                                        has_ext_pred = true;
                                        break;
                                    }
                                }
                                if (has_ext_pred) {
                                    cand_stops.push_back(cj);
                                    break;
                                }
                            }
                            // 2) Walk ipdom chain from sni inside sub.
                            for (uint32_t cur = ipdom[sni];
                                 cur != EXIT && cur != stop_sn && cur < nsn;
                                 cur = ipdom[cur]) {
                                if (sub.count(cur)) cand_stops.push_back(cur);
                            }

                            uint32_t chosen_stop = UINT32_MAX;
                            std::unordered_set<uint32_t> chosen_h;
                            for (uint32_t cs : cand_stops) {
                                std::unordered_set<uint32_t> h;
                                if (try_hammock_stop(cs, h) && h.size() > chosen_h.size()) {
                                    chosen_stop = cs;
                                    chosen_h = std::move(h);
                                }
                            }
                            if (chosen_stop != UINT32_MAX) {
                                const bool dyn = top_level_dag && (bb_is_dynamic[sn.entry] != 0);
                                if (dyn) ++dynamic_cf_depth_;
                                nir_if *nif = nir_push_if(
                                    &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(sn.entry)));
                                bool ok = emit_range(sni, chosen_stop, /*store_pc_on_stop=*/true);
                                nir_pop_if(&b_, nif);
                                if (dyn) --dynamic_cf_depth_;
                                if (!ok) return false;
                                for (uint32_t x : chosen_h) emitted.insert(x);
                                continue;
                            }
                        }
                    }

                    const bool dyn = top_level_dag && (bb_is_dynamic[sn.entry] != 0);
                    if (dyn) ++dynamic_cf_depth_;
                    nir_if *nif = nir_push_if(
                        &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(sn.entry)));
                    bool ok = true;
                    if (!sn.is_loop) {
                        ok = emit_block(sn.entry, top_level_dag, loop_hdr, region_set, false);
                    } else {
                        ok = emit_child_loop(sn.entry);
                    }
                    nir_pop_if(&b_, nif);
                    if (dyn) --dynamic_cf_depth_;
                    if (!ok) return false;
                    emitted.insert(sni);
                }
                return true;
            };

            emit_range =
                [&](uint32_t u, uint32_t stop, bool store_pc_on_stop) -> bool {
                auto mark_stop_pc = [&]() {
                    if (store_pc_on_stop && stop != EXIT && stop < nsn) {
                        nir_store_var(&b_, pc_var,
                                      nir_imm_int(&b_, static_cast<int>(snodes[stop].entry)), 1);
                    }
                };
                while (u != stop && u != EXIT) {
                    const DagSuperNode &sn = snodes[u];
                    live_bb[sn.entry] = 1;
                    if (sn.is_loop) {
                        if (!emit_child_loop(sn.entry)) return false;
                        if (!sn_has_ext_exit[u] && sn_succs[u].size() == 1u) {
                            const uint32_t ex = sn_succs[u][0];
                            if (ex == stop) {
                                mark_stop_pc();
                                return true;
                            }
                            if ((sn_preds[ex].size() == 1u && sn_preds[ex][0] == u) ||
                                is_dup_leaf(ex, stop)) {
                                u = ex;
                                continue;
                            }
                        }
                        if (sn_succs[u].empty()) return true;
                        const uint32_t lm = ipdom[u];
                        if (lm != EXIT && lm != stop && pdom_depth[lm] >= pdom_depth[stop] &&
                            is_clean_bounded_region(u, lm)) {
                            if (!emit_pcvar_fallback_tail(u, lm)) return false;
                            u = lm;
                            continue;
                        }
                        return emit_pcvar_fallback_tail(u, stop);
                    }

                    const uint32_t bi = sn.entry;
                    std::unordered_map<uint32_t, AirVal> bb_vals;
                    const AirInst *term = nullptr;
                    if (!emit_block_prefix(bi, top_level_dag, false, bb_vals, term)) return false;

                    auto emit_exit_local = [&]() {
                        nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(nbb)), 1);
                        if (loop_hdr != UINT32_MAX) {
                            nir_jump(&b_, nir_jump_break);
                        }
                    };

                    if (!term || term->kind == InstKind::Ret || term->kind == InstKind::Unreachable) {
                        if (term && term->kind == InstKind::Ret && !term->operands.empty()) {
                            AirVal rv = get_val(fn, bb_vals, term->operands[0]);
                            if (has_ret_slot) {
                                if (!store_to_slot(kRetSlotVid, ret_slot, rv)) return false;
                            } else {
                                out_ret = std::move(rv);
                            }
                        }
                        emit_exit_local();
                        return true;
                    }

                    // Resolve unconditional or compile-time constant-folded single target.
                    uint32_t single_target = UINT32_MAX;
                    nir_def *dyn_br_cond = nullptr;
                    nir_def *dyn_sw_val = nullptr;
                    if (term->kind == InstKind::Br) {
                        if (!term->br_is_cond) {
                            single_target = term->br_true_bb;
                        } else {
                            AirVal cond = get_val(fn, bb_vals, term->br_cond_val);
                            nir_def *c1 = cond.ssa ? cond.ssa : nir_imm_false(&b_);
                            bool const_cond = false;
                            bool have_const = eval_const_bool(c1, const_cond);
                            if (!have_const && sccp_converged) {
                                const SccpVal scv = get_sccp_val(term->br_cond_val);
                                if (scv.kind == SccpKind::Const) {
                                    const_cond = (scv.val & 1u) != 0;
                                    have_const = true;
                                }
                            }
                            if (have_const) {
                                single_target = const_cond ? term->br_true_bb : term->br_false_bb;
                            } else {
                                dyn_br_cond = c1;
                            }
                        }
                    } else if (term->kind == InstKind::Switch) {
                        AirVal sv = get_val(fn, bb_vals, term->operands[0]);
                        nir_def *sval = sv.ssa ? sv.ssa : nir_imm_int(&b_, 0);
                        uint64_t const_sv = 0;
                        bool have_const_sv = eval_const_u64(sval, const_sv);
                        if (!have_const_sv && sccp_converged && !term->operands.empty()) {
                            const SccpVal ssv = get_sccp_val(term->operands[0]);
                            if (ssv.kind == SccpKind::Const) {
                                const_sv = ssv.val;
                                have_const_sv = true;
                            }
                        }
                        if (have_const_sv) {
                            single_target = term->br_false_bb;
                            const uint64_t sm = mask_for_bits(sval->bit_size);
                            for (const auto &sc : term->sw_cases) {
                                if ((sc.val & sm) == (const_sv & sm)) {
                                    single_target = sc.bb_idx;
                                    break;
                                }
                            }
                        } else {
                            dyn_sw_val = sval;
                        }
                    }

                    if (single_target != UINT32_MAX) {
                        if (single_target < nbb) {
                            live_bb[single_target] = 1;
                            if (bb_is_dynamic[bi]) bb_is_dynamic[single_target] = 1;
                        }
                        if (!emit_edge_copies(bi, single_target, bb_vals, top_level_dag)) return false;
                        if (loop_hdr != UINT32_MAX && region_set && !region_set->count(single_target)) {
                            nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(single_target)), 1);
                            nir_jump(&b_, nir_jump_break);
                            return true;
                        }
                        if (loop_hdr != UINT32_MAX && single_target == loop_hdr) {
                            nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(loop_hdr)), 1);
                            nir_jump(&b_, nir_jump_continue);
                            return true;
                        }
                        const uint32_t st = map_bb_to_sn(single_target);
                        if (st == stop) {
                            mark_stop_pc();
                            return true;
                        }
                        if (st == EXIT) return true;
                        if ((sn_preds[st].size() == 1u && sn_preds[st][0] == u) ||
                            is_dup_leaf(st, stop)) {
                            u = st;
                            continue;
                        }
                        nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(single_target)), 1);
                        const uint32_t sm = ipdom[u];
                        if (sm != EXIT && sm != stop && pdom_depth[sm] >= pdom_depth[stop] &&
                            is_clean_bounded_region(u, sm)) {
                            if (!emit_pcvar_fallback_tail(u, sm)) return false;
                            u = sm;
                            continue;
                        }
                        return emit_pcvar_fallback_tail(u, stop);
                    }

                    if (dyn_br_cond != nullptr) {
                        const uint32_t t_bb = term->br_true_bb;
                        const uint32_t f_bb = term->br_false_bb;
                        const uint32_t st = map_bb_to_sn(t_bb);
                        const uint32_t sf = map_bb_to_sn(f_bb);

                        // Structured loop early-continue / early-break guard: emit the jumping arm
                        // directly as `if (jump_cond) { edge_copies; continue/break; }` and continue
                        // linearly along the staying arm without nesting or falling back to pc_var.
                        const bool t_is_jump = (loop_hdr != UINT32_MAX && region_set != nullptr) &&
                                               (t_bb == loop_hdr || !region_set->count(t_bb));
                        const bool f_is_jump = (loop_hdr != UINT32_MAX && region_set != nullptr) &&
                                               (f_bb == loop_hdr || !region_set->count(f_bb));
                        if (t_is_jump || f_is_jump) {
                            if (t_bb < nbb) { live_bb[t_bb] = 1; bb_is_dynamic[t_bb] = 1; }
                            if (f_bb < nbb) { live_bb[f_bb] = 1; bb_is_dynamic[f_bb] = 1; }
                            if (t_is_jump && f_is_jump) {
                                ++dynamic_cf_depth_;
                                nir_if *jif = nir_push_if(&b_, dyn_br_cond);
                                bool ok = emit_edge_copies(bi, t_bb, bb_vals, top_level_dag);
                                if (ok) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(t_bb)), 1);
                                    nir_jump(&b_, (t_bb == loop_hdr) ? nir_jump_continue : nir_jump_break);
                                }
                                nir_push_else(&b_, jif);
                                if (ok) ok = emit_edge_copies(bi, f_bb, bb_vals, top_level_dag);
                                if (ok) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(f_bb)), 1);
                                    nir_jump(&b_, (f_bb == loop_hdr) ? nir_jump_continue : nir_jump_break);
                                }
                                nir_pop_if(&b_, jif);
                                --dynamic_cf_depth_;
                                return ok;
                            }
                            const uint32_t j_bb = t_is_jump ? t_bb : f_bb;
                            const uint32_t stay_bb = t_is_jump ? f_bb : t_bb;
                            const uint32_t stay_sn = t_is_jump ? sf : st;
                            nir_def *j_cond = t_is_jump ? dyn_br_cond : nir_inot(&b_, dyn_br_cond);
                            ++dynamic_cf_depth_;
                            nir_if *jif = nir_push_if(&b_, j_cond);
                            bool ok = emit_edge_copies(bi, j_bb, bb_vals, top_level_dag);
                            if (ok) {
                                nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(j_bb)), 1);
                                nir_jump(&b_, (j_bb == loop_hdr) ? nir_jump_continue : nir_jump_break);
                            }
                            nir_pop_if(&b_, jif);
                            --dynamic_cf_depth_;
                            if (!ok) return false;
                            if (!emit_edge_copies(bi, stay_bb, bb_vals, top_level_dag)) return false;
                            if (stay_sn == stop) {
                                mark_stop_pc();
                                return true;
                            }
                            if (stay_sn == EXIT) return true;
                            if ((sn_preds[stay_sn].size() == 1u && sn_preds[stay_sn][0] == u) ||
                                is_dup_leaf(stay_sn, stop)) {
                                u = stay_sn;
                                continue;
                            }
                            nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(stay_bb)), 1);
                            const uint32_t sm = ipdom[u];
                            if (sm != EXIT && sm != stop && pdom_depth[sm] >= pdom_depth[stop] &&
                                is_clean_bounded_region(u, sm)) {
                                if (!emit_pcvar_fallback_tail(u, sm)) return false;
                                u = sm;
                                continue;
                            }
                            return emit_pcvar_fallback_tail(u, stop);
                        }

                        uint32_t m = ipdom[u];
                        if (!s_disable_struct_tail && m == EXIT && stop != EXIT && !top_level_dag) {
                            m = stop;
                        }
                        const bool depth_ok = (pdom_depth[m] >= pdom_depth[stop]);
                        bool can_struct = depth_ok;
                        std::unordered_set<uint32_t> St, Sf;
                        if (can_struct) {
                            St = collect_sub(st, m);
                            Sf = collect_sub(sf, m);
                            for (uint32_t x : St) {
                                if (!is_dup_leaf(x, m) && Sf.count(x)) { can_struct = false; break; }
                            }
                        }
                        if (can_struct) {
                            can_struct = is_clean_single_entry(st, m, u, St) &&
                                         is_clean_single_entry(sf, m, u, Sf);
                        }
                        if (can_struct) {
                            if (t_bb < nbb) { live_bb[t_bb] = 1; bb_is_dynamic[t_bb] = 1; }
                            if (f_bb < nbb) { live_bb[f_bb] = 1; bb_is_dynamic[f_bb] = 1; }
                            const bool arm_store_stop = store_pc_on_stop && (m == stop);
                            auto emit_branch_arm = [&](uint32_t arm_bb, uint32_t arm_sn) -> bool {
                                if (!emit_edge_copies(bi, arm_bb, bb_vals, top_level_dag)) return false;
                                if (loop_hdr != UINT32_MAX && region_set && !region_set->count(arm_bb)) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(arm_bb)), 1);
                                    nir_jump(&b_, nir_jump_break);
                                    return true;
                                }
                                if (loop_hdr != UINT32_MAX && arm_bb == loop_hdr) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(loop_hdr)), 1);
                                    nir_jump(&b_, nir_jump_continue);
                                    return true;
                                }
                                if (arm_sn == m) {
                                    if (arm_store_stop) mark_stop_pc();
                                    return true;
                                }
                                if (arm_sn != EXIT) {
                                    return emit_range(arm_sn, m, arm_store_stop);
                                }
                                return true;
                            };
                            ++dynamic_cf_depth_;
                            nir_if *bif = nir_push_if(&b_, dyn_br_cond);
                            bool ok = emit_branch_arm(t_bb, st);
                            nir_push_else(&b_, bif);
                            if (ok) ok = emit_branch_arm(f_bb, sf);
                            nir_pop_if(&b_, bif);
                            --dynamic_cf_depth_;
                            if (!ok) return false;
                            u = m;
                            continue;
                        }

                        // Structured triangle-with-early-exit (e.g. raymarch contact-shadow raymarch
                        // `if (hit) { if (++hits >= max) break; } next_step;`). When an inner early break/ret
                        // forces ipdom[u] == EXIT, one arm (body_sn) still merges cleanly into the sibling arm
                        // (merge_sn) for all non-exiting paths. Emit `if (c) { body } else { edge_copies }` and
                        // continue linearly at merge_sn with zero pc_var dispatch and real hardware `br` break!
                        if (!s_disable_struct_tail && loop_hdr != UINT32_MAX &&
                            st != EXIT && sf != EXIT && st != sf) {
                            auto try_tri_merge = [&](uint32_t body_sn, uint32_t merge_sn,
                                                     std::unordered_set<uint32_t> &Bsub) -> bool {
                                Bsub = collect_sub(body_sn, merge_sn);
                                if (Bsub.empty()) return false;
                                if (!is_clean_single_entry(body_sn, merge_sn, u, Bsub)) return false;
                                // Require non-loop body nodes so every EXIT inside Bsub emits a real
                                // nir_jump_break / nir_jump_continue out of the enclosing loop (never
                                // falling through past the if into merge_sn).
                                for (uint32_t x : Bsub) {
                                    if (snodes[x].is_loop) return false;
                                    for (uint32_t sc : sn_succs[x]) {
                                        if (sc != merge_sn && sc != EXIT && !Bsub.count(sc)) return false;
                                    }
                                }
                                // To continue linearly into merge_sn (when merge_sn != stop), merge_sn must
                                // have no external predecessors outside {u} U Bsub (or be a dup leaf).
                                if (merge_sn != stop && !is_dup_leaf(merge_sn, stop)) {
                                    for (uint32_t pr : sn_preds[merge_sn]) {
                                        if (pr != u && !Bsub.count(pr)) return false;
                                    }
                                }
                                return true;
                            };
                            std::unordered_set<uint32_t> tri_sub;
                            const bool tri_true_body = try_tri_merge(st, sf, tri_sub);
                            const bool tri_false_body = !tri_true_body && try_tri_merge(sf, st, tri_sub);
                            if (tri_true_body || tri_false_body) {
                                if (t_bb < nbb) { live_bb[t_bb] = 1; bb_is_dynamic[t_bb] = 1; }
                                if (f_bb < nbb) { live_bb[f_bb] = 1; bb_is_dynamic[f_bb] = 1; }
                                const uint32_t merge_sn = tri_true_body ? sf : st;
                                const bool merge_is_stop = (merge_sn == stop);
                                const bool arm_store_stop = store_pc_on_stop && merge_is_stop;
                                ++dynamic_cf_depth_;
                                nir_if *tif = nir_push_if(&b_, dyn_br_cond);
                                bool ok = emit_edge_copies(bi, t_bb, bb_vals, top_level_dag);
                                if (ok) {
                                    if (tri_true_body) {
                                        ok = emit_range(st, sf, arm_store_stop);
                                    } else if (arm_store_stop) {
                                        mark_stop_pc();
                                    }
                                }
                                nir_push_else(&b_, tif);
                                if (ok) ok = emit_edge_copies(bi, f_bb, bb_vals, top_level_dag);
                                if (ok) {
                                    if (tri_false_body) {
                                        ok = emit_range(sf, st, arm_store_stop);
                                    } else if (arm_store_stop) {
                                        mark_stop_pc();
                                    }
                                }
                                nir_pop_if(&b_, tif);
                                --dynamic_cf_depth_;
                                if (!ok) return false;
                                if (merge_is_stop) return true;
                                u = merge_sn;
                                continue;
                            }
                        }
                    }

                    // Structured InstKind::Switch lowering via post-dominator ipdom[u].
                    // Replaces pc_var state-machine dispatch (24+ insns/switch in shader light loops)
                    // with mutually-exclusive nested if/else-if/else directly in NIR so backend shares
                    // registers across switch arms and eliminates redundant state-variable compares.
                    static const bool s_no_struct_switch = []() {
                        const char *e = std::getenv("GM_AIR_NO_STRUCT_SWITCH");
                        return e && e[0] != '\0' && e[0] != '0';
                    }();
                    if (dyn_sw_val != nullptr && !s_no_struct_switch) {
                        uint32_t m = ipdom[u];
                        if (!s_disable_struct_tail && m == EXIT && stop != EXIT && !top_level_dag) {
                            m = stop;
                        }
                        const bool depth_ok = (pdom_depth[m] >= pdom_depth[stop]);
                        const uint32_t def_bb = term->br_false_bb;
                        struct SwitchArm {
                            uint32_t bb = UINT32_MAX;
                            uint32_t sn = UINT32_MAX;
                            std::vector<uint64_t> vals;
                        };
                        std::vector<SwitchArm> arms;
                        for (const auto &sc : term->sw_cases) {
                            if (sc.bb_idx == def_bb) continue;
                            bool found = false;
                            for (auto &a : arms) {
                                if (a.bb == sc.bb_idx) {
                                    a.vals.push_back(sc.val);
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                SwitchArm na;
                                na.bb = sc.bb_idx;
                                na.sn = map_bb_to_sn(sc.bb_idx);
                                na.vals.push_back(sc.val);
                                arms.push_back(std::move(na));
                            }
                        }
                        const uint32_t def_sn = map_bb_to_sn(def_bb);
                        bool can_struct = depth_ok && (arms.size() <= 16u);
                        std::vector<std::unordered_set<uint32_t>> arm_subs;
                        std::unordered_set<uint32_t> def_sub;
                        if (can_struct) {
                            arm_subs.reserve(arms.size());
                            std::unordered_set<uint32_t> seen_nodes;
                            for (const auto &a : arms) {
                                auto sub = collect_sub(a.sn, m);
                                if (!is_clean_single_entry(a.sn, m, u, sub)) {
                                    can_struct = false;
                                    break;
                                }
                                for (uint32_t x : sub) {
                                    if (!is_dup_leaf(x, m) && !seen_nodes.insert(x).second) {
                                        can_struct = false;
                                        break;
                                    }
                                }
                                if (!can_struct) break;
                                arm_subs.push_back(std::move(sub));
                            }
                            if (can_struct) {
                                def_sub = collect_sub(def_sn, m);
                                if (!is_clean_single_entry(def_sn, m, u, def_sub)) {
                                    can_struct = false;
                                } else {
                                    for (uint32_t x : def_sub) {
                                        if (!is_dup_leaf(x, m) && !seen_nodes.insert(x).second) {
                                            can_struct = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if (can_struct) {
                            const bool arm_store_stop = store_pc_on_stop && (m == stop);
                            auto emit_sw_arm = [&](uint32_t arm_bb, uint32_t arm_sn) -> bool {
                                if (arm_bb < nbb) {
                                    live_bb[arm_bb] = 1;
                                    bb_is_dynamic[arm_bb] = 1;
                                }
                                if (!emit_edge_copies(bi, arm_bb, bb_vals, top_level_dag)) return false;
                                if (loop_hdr != UINT32_MAX && region_set && !region_set->count(arm_bb)) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(arm_bb)), 1);
                                    nir_jump(&b_, nir_jump_break);
                                    return true;
                                }
                                if (loop_hdr != UINT32_MAX && arm_bb == loop_hdr) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(loop_hdr)), 1);
                                    nir_jump(&b_, nir_jump_continue);
                                    return true;
                                }
                                if (arm_sn == m) {
                                    if (arm_store_stop) mark_stop_pc();
                                    return true;
                                }
                                if (arm_sn != EXIT) {
                                    return emit_range(arm_sn, m, arm_store_stop);
                                }
                                return true;
                            };
                            if (arms.empty()) {
                                if (!emit_sw_arm(def_bb, def_sn)) return false;
                                u = m;
                                continue;
                            }
                            ++dynamic_cf_depth_;
                            std::vector<nir_if *> sw_ifs;
                            sw_ifs.reserve(arms.size());
                            bool ok = true;
                            for (const auto &a : arms) {
                                nir_def *cond = nir_ieq_imm(&b_, dyn_sw_val, static_cast<int64_t>(a.vals[0]));
                                for (size_t vi = 1u; vi < a.vals.size(); ++vi) {
                                    cond = nir_ior(&b_, cond,
                                                   nir_ieq_imm(&b_, dyn_sw_val, static_cast<int64_t>(a.vals[vi])));
                                }
                                nir_if *sif = nir_push_if(&b_, cond);
                                sw_ifs.push_back(sif);
                                if (ok) ok = emit_sw_arm(a.bb, a.sn);
                                nir_push_else(&b_, sif);
                            }
                            if (ok) ok = emit_sw_arm(def_bb, def_sn);
                            for (auto it = sw_ifs.rbegin(); it != sw_ifs.rend(); ++it) {
                                nir_pop_if(&b_, *it);
                            }
                            --dynamic_cf_depth_;
                            if (!ok) return false;
                            u = m;
                            continue;
                        }
                    }

                    // Local fallback to pc_var dispatch ONLY for unstructured multi-entry diamonds / switches.
                    // Bound the fallback to `ipdom[u]` whenever the sub-region is single-entry so structured
                    // emission immediately resumes at the merge point `bm` for the rest of the shader.
                    if (!emit_block_term_pcvar(bi, term, bb_vals, top_level_dag, loop_hdr, region_set, false)) {
                        return false;
                    }
                    const uint32_t bm = ipdom[u];
                    if (bm != EXIT && bm != stop && pdom_depth[bm] >= pdom_depth[stop] &&
                        is_clean_bounded_region(u, bm)) {
                        if (!emit_pcvar_fallback_tail(u, bm)) return false;
                        u = bm;
                        continue;
                    }
                    return emit_pcvar_fallback_tail(u, stop);
                }
                return true;
            };

            return emit_range(entry_it->second, EXIT, false);
        };

        if (is_dag) {
            if (!s_disable_structured_cfg) {
                std::vector<DagSuperNode> snodes;
                std::unordered_map<uint32_t, uint32_t> bb_to_sn;
                snodes.reserve(topo.size());
                for (uint32_t bi : topo) {
                    const uint32_t sni = static_cast<uint32_t>(snodes.size());
                    snodes.push_back(DagSuperNode{bi, false});
                    bb_to_sn[bi] = sni;
                }
                std::vector<std::vector<uint32_t>> sn_succs(snodes.size());
                std::vector<uint32_t> sn_topo(snodes.size());
                for (uint32_t i = 0u; i < static_cast<uint32_t>(snodes.size()); ++i) {
                    sn_topo[i] = i;
                    const uint32_t u = snodes[i].entry;
                    for (uint32_t v : cfg_succs[u]) {
                        auto it = bb_to_sn.find(v);
                        if (it != bb_to_sn.end() &&
                            std::find(sn_succs[i].begin(), sn_succs[i].end(), it->second) == sn_succs[i].end()) {
                            sn_succs[i].push_back(it->second);
                        }
                    }
                }
                auto no_child = [&](uint32_t) -> bool { return false; };
                if (!emit_structured_dag(snodes, bb_to_sn, sn_succs, sn_topo,
                                         nullptr, UINT32_MAX, 0u, no_child, nullptr)) {
                    return false;
                }
            } else {
                for (uint32_t bi : topo) {
                    if (!live_bb[bi]) continue;
                    const bool dyn = bb_is_dynamic[bi] != 0;
                    if (dyn) ++dynamic_cf_depth_;
                    bool ok = true;
                    if (bi == 0) {
                        ok = emit_block(0, true, UINT32_MAX, nullptr, false);
                    } else {
                        nir_if *nif = nir_push_if(&b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(bi)));
                        ok = emit_block(bi, true, UINT32_MAX, nullptr, false);
                        nir_pop_if(&b_, nif);
                    }
                    if (dyn) --dynamic_cf_depth_;
                    if (!ok) return false;
                }
            }
        } else {
            // Cyclic CFG: compute dominators + natural loops over reachable blocks so reducible
            // loops emit as nested structured nir_loops with guaranteed lane reconvergence at every
            // loop exit before any post-loop barrier / implicit-LOD sam / derivative!
            const size_t M = bfs.size();
            std::vector<int32_t> bb_to_idx(nbb, -1);
            for (size_t i = 0; i < M; ++i) bb_to_idx[bfs[i]] = static_cast<int32_t>(i);
            std::vector<std::vector<uint32_t>> reach_preds(nbb);
            for (uint32_t u : bfs) {
                for (uint32_t v : cfg_succs[u]) {
                    if (reach[v]) reach_preds[v].push_back(u);
                }
            }
            const size_t nwords = (M + 63u) / 64u;
            std::vector<std::vector<uint64_t>> dom(M, std::vector<uint64_t>(nwords, ~uint64_t(0)));
            const uint64_t last_mask = (M % 64u == 0u) ? ~uint64_t(0) : ((uint64_t(1) << (M % 64u)) - 1u);
            for (size_t i = 0; i < M; ++i) dom[i][nwords - 1] &= last_mask;
            std::fill(dom[0].begin(), dom[0].end(), 0u);
            dom[0][0] = 1u;

            bool dom_changed = true;
            while (dom_changed) {
                dom_changed = false;
                for (size_t i = 1; i < M; ++i) {
                    const uint32_t v = bfs[i];
                    if (reach_preds[v].empty()) continue;
                    std::vector<uint64_t> nd(nwords, ~uint64_t(0));
                    nd[nwords - 1] &= last_mask;
                    for (uint32_t p : reach_preds[v]) {
                        const size_t pi = static_cast<size_t>(bb_to_idx[p]);
                        for (size_t w = 0; w < nwords; ++w) nd[w] &= dom[pi][w];
                    }
                    nd[i >> 6] |= (uint64_t(1) << (i & 63u));
                    if (nd != dom[i]) {
                        dom[i] = std::move(nd);
                        dom_changed = true;
                    }
                }
            }
            auto dominates = [&](uint32_t h, uint32_t u) -> bool {
                const int32_t hi = bb_to_idx[h];
                const int32_t ui = bb_to_idx[u];
                if (hi < 0 || ui < 0) return false;
                return ((dom[static_cast<size_t>(ui)][static_cast<size_t>(hi) >> 6] >> (static_cast<size_t>(hi) & 63u)) & 1u) != 0;
            };

            // Collect natural loops: for each backedge u -> h (h dominates u), reverse-BFS from u to h.
            std::map<uint32_t, std::unordered_set<uint32_t>> nat_loops;
            for (uint32_t u : bfs) {
                for (uint32_t h : cfg_succs[u]) {
                    if (!reach[h] || !dominates(h, u)) continue;
                    auto &body = nat_loops[h];
                    body.insert(h);
                    if (body.insert(u).second) {
                        std::vector<uint32_t> stack = {u};
                        while (!stack.empty()) {
                            uint32_t cur = stack.back();
                            stack.pop_back();
                            if (cur == h) continue;
                            for (uint32_t p : reach_preds[cur]) {
                                if (body.insert(p).second) stack.push_back(p);
                            }
                        }
                    }
                }
            }

            // CFG reconvergence: Transitive convergent-op detector (barriers, simd/quad subgroup ops, derivatives)
            // spanning direct calls, internal helpers, linked functions, and visible function tables.
            auto is_convergent_intrinsic_name = [](const std::string &name) -> bool {
                return name == "air.wg.barrier" ||
                       name == "air.simdgroup.barrier" ||
                       starts_with(name, "air.simd_") ||
                       starts_with(name, "air.simdgroup_") ||
                       starts_with(name, "air.quad_") ||
                       starts_with(name, "air.dfdx") ||
                       starts_with(name, "air.fast_dfdx") ||
                       starts_with(name, "air.dfdy") ||
                       starts_with(name, "air.fast_dfdy") ||
                       starts_with(name, "air.fwidth");
            };
            std::unordered_map<const AirFunction *, uint8_t> fn_conv_memo; // 1=visiting, 2=no, 3=yes
            std::unordered_set<const GmAirStitchGraphDef *> sg_conv_vis;
            std::function<bool(const AirModule *, const AirFunction *)> fn_has_convergent_op;
            std::function<bool(const GmAirStitchGraphDef *)> sg_has_convergent_op =
                [&](const GmAirStitchGraphDef *sg) -> bool {
                if (!sg || !sg_conv_vis.insert(sg).second) return false;
                for (const auto &nd : sg->nodes) {
                    const AirModule *cm = nullptr;
                    const AirFunction *cf = nullptr;
                    const std::unordered_map<uint32_t, GmAirFuncConstBinding> *cfcs = nullptr;
                    const GmAirStitchGraphDef *csub = nullptr;
                    if (resolve_stitch_callee(*sg, nd.callee_name, cm, cf, cfcs, csub)) {
                        if (csub && sg_has_convergent_op(csub)) return true;
                        if (cm && cf && fn_has_convergent_op(cm, cf)) return true;
                    }
                }
                return false;
            };
            auto inst_has_convergent_op = [&](const AirModule *m, const AirInst &inst) -> bool {
                if (inst.kind != InstKind::Call) return false;
                const AirFunction *callee = m->lookup_function(inst.callee_val_id);
                if (callee) {
                    if (is_convergent_intrinsic_name(callee->name)) return true;
                    if (!callee->is_declaration) {
                        return fn_has_convergent_op(m, callee);
                    }
                    const std::string stripped = strip_vis_suffix(callee->name);
                    auto lit = opts_.linked_functions.find(callee->name);
                    if (lit == opts_.linked_functions.end() && stripped != callee->name) {
                        lit = opts_.linked_functions.find(stripped);
                    }
                    if (lit != opts_.linked_functions.end()) {
                        if (lit->second.module) {
                            const AirFunction *lfn = lit->second.module->find_function_by_name(lit->second.entry_name);
                            return fn_has_convergent_op(lit->second.module.get(), lfn);
                        }
                        if (!lit->second.stitched_symbol.empty()) {
                            auto sgit = opts_.stitched_functions.find(lit->second.stitched_symbol);
                            if (sgit != opts_.stitched_functions.end()) return sg_has_convergent_op(&sgit->second);
                        }
                    }
                    if (auto sgit = opts_.stitched_functions.find(stripped); sgit != opts_.stitched_functions.end()) {
                        return sg_has_convergent_op(&sgit->second);
                    }
                    if (stripped != callee->name) {
                        const AirFunction *same = m->find_function_by_name(stripped);
                        if (same && !same->is_declaration) return fn_has_convergent_op(m, same);
                    }
                    return false;
                }
                // Indirect VFT call: conservatively scan bound visible function table targets
                for (const auto &[loc, tbl] : opts_.visible_function_tables) {
                    (void)loc;
                    for (const auto &ef : tbl) {
                        if (ef.module) {
                            const AirFunction *tf = ef.module->find_function_by_name(ef.entry_name);
                            if (fn_has_convergent_op(ef.module.get(), tf)) return true;
                        } else if (!ef.stitched_symbol.empty()) {
                            auto sgit = opts_.stitched_functions.find(ef.stitched_symbol);
                            if (sgit != opts_.stitched_functions.end() && sg_has_convergent_op(&sgit->second)) return true;
                        }
                    }
                }
                return false;
            };
            fn_has_convergent_op = [&](const AirModule *m, const AirFunction *f) -> bool {
                if (!m || !f) return false;
                auto it = fn_conv_memo.find(f);
                if (it != fn_conv_memo.end()) return it->second == 3u;
                fn_conv_memo[f] = 1u;
                bool found = false;
                for (const auto &blk : f->blocks) {
                    for (const auto &inst : blk.insts) {
                        if (inst_has_convergent_op(m, inst)) {
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
                fn_conv_memo[f] = found ? 3u : 2u;
                return found;
            };
            auto block_has_convergent_op = [&](uint32_t bi) -> bool {
                for (const auto &inst : fn.blocks[bi].insts) {
                    if (inst_has_convergent_op(cur_mod_, inst)) return true;
                }
                return false;
            };

            auto is_subset = [](const std::unordered_set<uint32_t> &a,
                                const std::unordered_set<uint32_t> &b) -> bool {
                if (a.size() > b.size()) return false;
                for (uint32_t x : a) if (!b.count(x)) return false;
                return true;
            };
            auto is_disjoint = [](const std::unordered_set<uint32_t> &a,
                                  const std::unordered_set<uint32_t> &b) -> bool {
                for (uint32_t x : a) if (b.count(x)) return false;
                return true;
            };

            std::function<bool(const std::unordered_set<uint32_t> &, uint32_t, uint32_t)> emit_region =
                [&](const std::unordered_set<uint32_t> &region_set,
                    uint32_t loop_hdr,
                    uint32_t region_entry) -> bool {
                // 1. Identify child natural loops strictly inside region_set and check laminar nesting.
                bool irreducible = false;
                std::vector<uint32_t> child_hdrs;
                for (const auto &[ch, cbody] : nat_loops) {
                    if (ch == loop_hdr) continue;
                    if (!region_set.count(ch)) continue;
                    if (!is_subset(cbody, region_set)) {
                        irreducible = true;
                        break;
                    }
                    child_hdrs.push_back(ch);
                }
                if (!irreducible) {
                    for (size_t i = 0; i < child_hdrs.size() && !irreducible; ++i) {
                        for (size_t j = i + 1; j < child_hdrs.size(); ++j) {
                            const auto &a = nat_loops[child_hdrs[i]];
                            const auto &b = nat_loops[child_hdrs[j]];
                            if (!is_disjoint(a, b) && !is_subset(a, b) && !is_subset(b, a)) {
                                irreducible = true;
                                break;
                            }
                        }
                    }
                }

                // Keep only maximal child loops within region_set.
                std::vector<uint32_t> max_child_hdrs;
                if (!irreducible) {
                    for (uint32_t ch : child_hdrs) {
                        bool strictly_nested = false;
                        for (uint32_t oh : child_hdrs) {
                            if (oh == ch) continue;
                            const auto &a = nat_loops[ch];
                            const auto &b = nat_loops[oh];
                            if (a.size() < b.size() && is_subset(a, b)) {
                                strictly_nested = true;
                                break;
                            }
                        }
                        if (!strictly_nested) max_child_hdrs.push_back(ch);
                    }
                }

                struct SuperNode {
                    uint32_t entry = 0;
                    bool is_loop = false;
                };
                std::vector<SuperNode> snodes;
                std::unordered_map<uint32_t, uint32_t> bb_to_sn;

                if (!irreducible) {
                    for (uint32_t ch : max_child_hdrs) {
                        const uint32_t sni = static_cast<uint32_t>(snodes.size());
                        snodes.push_back(SuperNode{ch, true});
                        for (uint32_t x : nat_loops[ch]) bb_to_sn[x] = sni;
                    }
                    std::vector<uint32_t> standalone;
                    for (uint32_t bi : region_set) {
                        if (!bb_to_sn.count(bi)) standalone.push_back(bi);
                    }
                    std::sort(standalone.begin(), standalone.end());
                    for (uint32_t bi : standalone) {
                        const uint32_t sni = static_cast<uint32_t>(snodes.size());
                        snodes.push_back(SuperNode{bi, false});
                        bb_to_sn[bi] = sni;
                    }

                    const size_t nsn = snodes.size();
                    std::vector<std::vector<uint32_t>> sn_succs(nsn);
                    std::vector<uint32_t> sn_indeg(nsn, 0);
                    for (uint32_t u : region_set) {
                        const uint32_t su = bb_to_sn[u];
                        for (uint32_t v : cfg_succs[u]) {
                            if (!region_set.count(v)) continue;
                            if (loop_hdr != UINT32_MAX && v == loop_hdr) continue; // backedge of enclosing loop
                            const uint32_t sv = bb_to_sn[v];
                            if (su == sv) continue;
                            if (snodes[sv].is_loop && v != snodes[sv].entry) {
                                irreducible = true;
                                break;
                            }
                            if (std::find(sn_succs[su].begin(), sn_succs[su].end(), sv) == sn_succs[su].end()) {
                                sn_succs[su].push_back(sv);
                                ++sn_indeg[sv];
                            }
                        }
                        if (irreducible) break;
                    }

                    std::vector<uint32_t> sn_topo;
                    if (!irreducible) {
                        sn_topo.reserve(nsn);
                        std::vector<uint32_t> sn_q;
                        auto entry_sn_it = bb_to_sn.find(region_entry);
                        if (entry_sn_it != bb_to_sn.end() && sn_indeg[entry_sn_it->second] == 0) {
                            sn_q.push_back(entry_sn_it->second);
                        }
                        for (uint32_t i = 0; i < nsn; ++i) {
                            if (sn_indeg[i] == 0 &&
                                (entry_sn_it == bb_to_sn.end() || i != entry_sn_it->second)) {
                                sn_q.push_back(i);
                            }
                        }
                        for (size_t qi = 0; qi < sn_q.size(); ++qi) {
                            const uint32_t u = sn_q[qi];
                            sn_topo.push_back(u);
                            for (uint32_t v : sn_succs[u]) {
                                if (--sn_indeg[v] == 0) sn_q.push_back(v);
                            }
                        }
                        if (sn_topo.size() != nsn) irreducible = true;
                    }

                    if (!irreducible) {
                        if (!s_disable_structured_cfg) {
                            std::vector<DagSuperNode> dnodes;
                            dnodes.reserve(snodes.size());
                            for (const auto &sn : snodes) {
                                dnodes.push_back(DagSuperNode{sn.entry, sn.is_loop});
                            }
                            auto emit_child = [&](uint32_t ch) -> bool {
                                nir_loop *cloop = nir_push_loop(&b_);
                                nir_loop_add_continue_construct(cloop);
                                const bool ok = emit_region(nat_loops[ch], ch, ch);
                                if (ok && !nir_block_ends_in_jump(nir_cursor_current_block(b_.cursor))) {
                                    nir_if *ex_if = nir_push_if(
                                        &b_, nir_ine_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(ch)));
                                    nir_jump(&b_, nir_jump_break);
                                    nir_pop_if(&b_, ex_if);
                                }
                                nir_pop_loop(&b_, cloop);
                                return ok;
                            };
                            std::function<const std::unordered_set<uint32_t> &(uint32_t)> get_lm =
                                [&](uint32_t ch) -> const std::unordered_set<uint32_t> & {
                                return nat_loops[ch];
                            };
                            return emit_structured_dag(
                                dnodes, bb_to_sn, sn_succs, sn_topo,
                                (loop_hdr != UINT32_MAX) ? &region_set : nullptr,
                                loop_hdr, region_entry, emit_child, &get_lm);
                        }
                        // Fallback flat pc_var emission (`GM_AIR_DISABLE_STRUCTURED_CFG=1`).
                        const bool top_level_dag = (loop_hdr == UINT32_MAX);
                        live_bb[region_entry] = 1;
                        for (size_t idx = 0; idx < sn_topo.size(); ++idx) {
                            const SuperNode &sn = snodes[sn_topo[idx]];
                            if (!live_bb[sn.entry]) continue;
                            const bool uncond_first = (idx == 0 && sn.entry == region_entry);
                            if (!sn.is_loop) {
                                if (uncond_first) {
                                    if (!emit_block(sn.entry, top_level_dag, loop_hdr,
                                                    (loop_hdr != UINT32_MAX) ? &region_set : nullptr, false)) {
                                        return false;
                                    }
                                } else {
                                    nir_if *nif = nir_push_if(
                                        &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(sn.entry)));
                                    const bool ok = emit_block(sn.entry, top_level_dag, loop_hdr,
                                                               (loop_hdr != UINT32_MAX) ? &region_set : nullptr, false);
                                    nir_pop_if(&b_, nif);
                                    if (!ok) return false;
                                }
                            } else {
                                const uint32_t ch = sn.entry;
                                nir_if *guard_if = nullptr;
                                if (!uncond_first) {
                                    guard_if = nir_push_if(
                                        &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(ch)));
                                }
                                nir_loop *cloop = nir_push_loop(&b_);
                                nir_loop_add_continue_construct(cloop);
                                const bool ok = emit_region(nat_loops[ch], ch, ch);
                                if (ok && !nir_block_ends_in_jump(nir_cursor_current_block(b_.cursor))) {
                                    nir_if *ex_if = nir_push_if(
                                        &b_, nir_ine_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(ch)));
                                    nir_jump(&b_, nir_jump_break);
                                    nir_pop_if(&b_, ex_if);
                                }
                                nir_pop_loop(&b_, cloop);
                                if (guard_if) nir_pop_if(&b_, guard_if);
                                if (!ok) return false;
                            }
                        }
                        return true;
                    }
                }

                // CFG reconvergence: Irreducible region Tarjan SCC topological decomposition.
                // Singleton acyclic SCCs (including post-SCC tails!) emit OUTSIDE any pc_var loop so
                // lanes reconverge before post-SCC barriers/subgroups/derivatives; single-entry cyclic
                // SCCs recurse as nested structured loops; only multi-entry irreducible SCCs run in a
                // localized pc_var nir_loop (and reject convergent ops honestly under strict fail-closed policy).
                std::vector<uint32_t> reg_bbs(region_set.begin(), region_set.end());
                std::sort(reg_bbs.begin(), reg_bbs.end());
                const size_t rn = reg_bbs.size();
                std::unordered_map<uint32_t, uint32_t> reg_idx;
                reg_idx.reserve(rn);
                for (size_t i = 0; i < rn; ++i) reg_idx[reg_bbs[i]] = static_cast<uint32_t>(i);

                std::vector<std::vector<uint32_t>> reg_succs(rn);
                for (size_t i = 0; i < rn; ++i) {
                    const uint32_t u = reg_bbs[i];
                    for (uint32_t v : cfg_succs[u]) {
                        if (loop_hdr != UINT32_MAX && v == loop_hdr) continue;
                        auto vit = reg_idx.find(v);
                        if (vit != reg_idx.end()) reg_succs[i].push_back(vit->second);
                    }
                }

                std::vector<int32_t> disc(rn, -1), low(rn, 0);
                std::vector<uint8_t> on_stack(rn, 0);
                std::vector<uint32_t> tstack;
                std::vector<std::vector<uint32_t>> sccs;
                std::vector<uint32_t> node_to_scc(rn, 0);
                int32_t timer = 0;
                std::function<void(uint32_t)> tarjan = [&](uint32_t u) {
                    disc[u] = low[u] = timer++;
                    tstack.push_back(u);
                    on_stack[u] = 1;
                    for (uint32_t v : reg_succs[u]) {
                        if (disc[v] < 0) {
                            tarjan(v);
                            low[u] = std::min(low[u], low[v]);
                        } else if (on_stack[v]) {
                            low[u] = std::min(low[u], disc[v]);
                        }
                    }
                    if (low[u] == disc[u]) {
                        const uint32_t sid = static_cast<uint32_t>(sccs.size());
                        std::vector<uint32_t> comp;
                        while (true) {
                            const uint32_t w = tstack.back();
                            tstack.pop_back();
                            on_stack[w] = 0;
                            node_to_scc[w] = sid;
                            comp.push_back(reg_bbs[w]);
                            if (w == u) break;
                        }
                        std::sort(comp.begin(), comp.end());
                        sccs.push_back(std::move(comp));
                    }
                };
                if (auto eit = reg_idx.find(region_entry); eit != reg_idx.end()) {
                    tarjan(eit->second);
                }
                for (uint32_t i = 0; i < rn; ++i) {
                    if (disc[i] < 0) tarjan(i);
                }

                const size_t nscc = sccs.size();
                std::vector<std::vector<uint32_t>> scc_succs(nscc);
                std::vector<uint32_t> scc_indeg(nscc, 0);
                for (size_t i = 0; i < rn; ++i) {
                    const uint32_t su = node_to_scc[i];
                    for (uint32_t vi : reg_succs[i]) {
                        const uint32_t sv = node_to_scc[vi];
                        if (su == sv) continue;
                        if (std::find(scc_succs[su].begin(), scc_succs[su].end(), sv) == scc_succs[su].end()) {
                            scc_succs[su].push_back(sv);
                            ++scc_indeg[sv];
                        }
                    }
                }
                std::vector<uint32_t> scc_topo;
                scc_topo.reserve(nscc);
                std::vector<uint32_t> scc_q;
                uint32_t entry_scc = UINT32_MAX;
                if (auto eit = reg_idx.find(region_entry); eit != reg_idx.end()) {
                    entry_scc = node_to_scc[eit->second];
                    if (scc_indeg[entry_scc] == 0) scc_q.push_back(entry_scc);
                }
                for (uint32_t i = 0; i < nscc; ++i) {
                    if (scc_indeg[i] == 0 && i != entry_scc) scc_q.push_back(i);
                }
                for (size_t qi = 0; qi < scc_q.size(); ++qi) {
                    const uint32_t su = scc_q[qi];
                    scc_topo.push_back(su);
                    for (uint32_t sv : scc_succs[su]) {
                        if (--scc_indeg[sv] == 0) scc_q.push_back(sv);
                    }
                }

                for (size_t idx = 0; idx < scc_topo.size(); ++idx) {
                    const auto &scc_bbs = sccs[scc_topo[idx]];
                    bool is_cyclic = (scc_bbs.size() > 1u);
                    if (!is_cyclic && scc_bbs.size() == 1u) {
                        const uint32_t ui = reg_idx[scc_bbs[0]];
                        for (uint32_t vi : reg_succs[ui]) {
                            if (vi == ui) { is_cyclic = true; break; }
                        }
                    }

                    if (!is_cyclic) {
                        const uint32_t u = scc_bbs[0];
                        const bool uncond_first = (idx == 0 && u == region_entry);
                        if (uncond_first) {
                            if (!emit_block(u, false, loop_hdr,
                                            (loop_hdr != UINT32_MAX) ? &region_set : nullptr, false)) {
                                return false;
                            }
                        } else {
                            nir_if *nif = nir_push_if(
                                &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(u)));
                            const bool ok = emit_block(u, false, loop_hdr,
                                                       (loop_hdr != UINT32_MAX) ? &region_set : nullptr, false);
                            nir_pop_if(&b_, nif);
                            if (!ok) return false;
                        }
                        continue;
                    }

                    std::unordered_set<uint32_t> scc_set(scc_bbs.begin(), scc_bbs.end());
                    std::vector<uint32_t> entries;
                    for (uint32_t v : scc_bbs) {
                        bool is_entry_node = (v == region_entry);
                        if (!is_entry_node && !(loop_hdr != UINT32_MAX && v == loop_hdr)) {
                            for (uint32_t p : reach_preds[v]) {
                                if (region_set.count(p) && !scc_set.count(p)) {
                                    is_entry_node = true;
                                    break;
                                }
                            }
                        }
                        if (is_entry_node) entries.push_back(v);
                    }

                    // Single-entry cyclic SCC: peel as nested structured nir_loop & recurse!
                    if (entries.size() == 1u &&
                        (scc_set.size() < region_set.size() || (loop_hdr == UINT32_MAX && entries[0] == region_entry))) {
                        const uint32_t eh = entries[0];
                        const bool uncond_first = (idx == 0 && eh == region_entry);
                        nir_if *guard_if = nullptr;
                        if (!uncond_first) {
                            guard_if = nir_push_if(
                                &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(eh)));
                        }
                        nir_loop *cloop = nir_push_loop(&b_);
                        nir_loop_add_continue_construct(cloop);
                        const bool ok = emit_region(scc_set, eh, eh);
                        if (ok && !nir_block_ends_in_jump(nir_cursor_current_block(b_.cursor))) {
                            nir_if *ex_if = nir_push_if(
                                &b_, nir_ine_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(eh)));
                            nir_jump(&b_, nir_jump_break);
                            nir_pop_if(&b_, ex_if);
                        }
                        nir_pop_loop(&b_, cloop);
                        if (guard_if) nir_pop_if(&b_, guard_if);
                        if (!ok) return false;
                        continue;
                    }

                    // Multi-entry irreducible SCC: reject convergent ops (barriers/subgroups/derivatives).
                    for (uint32_t bi : scc_bbs) {
                        if (block_has_convergent_op(bi)) {
                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                        "irreducible CFG SCC containing convergent op (barrier/subgroup/derivative) cannot guarantee reconvergent execution");
                        }
                    }

                    nir_if *guard_if = nullptr;
                    if (!entries.empty() && !(idx == 0 && entries.size() == 1u && entries[0] == region_entry)) {
                        nir_def *epc = nir_load_var(&b_, pc_var);
                        nir_def *in_ent = nir_ieq_imm(&b_, epc, static_cast<int>(entries[0]));
                        for (size_t ei = 1; ei < entries.size(); ++ei) {
                            in_ent = nir_ior(&b_, in_ent, nir_ieq_imm(&b_, epc, static_cast<int>(entries[ei])));
                        }
                        guard_if = nir_push_if(&b_, in_ent);
                    }

                    nir_loop *iloop = nir_push_loop(&b_);
                    nir_def *cur_pc = nir_load_var(&b_, pc_var);
                    std::function<bool(size_t, size_t)> emit_irr = [&](size_t lo, size_t hi) -> bool {
                        if (lo >= hi) {
                            nir_jump(&b_, nir_jump_break);
                            return true;
                        }
                        if (lo + 1 == hi) {
                            const uint32_t bbi = scc_bbs[lo];
                            nir_if *eif = nir_push_if(&b_, nir_ieq_imm(&b_, cur_pc, static_cast<int>(bbi)));
                            const bool ok = emit_block(bbi, false, UINT32_MAX, &scc_set, true);
                            nir_push_else(&b_, eif);
                            nir_jump(&b_, nir_jump_break);
                            nir_pop_if(&b_, eif);
                            return ok;
                        }
                        const size_t mid = lo + (hi - lo) / 2u;
                        nir_if *nif = nir_push_if(&b_, nir_ult_imm(&b_, cur_pc, static_cast<int>(scc_bbs[mid])));
                        bool ok = emit_irr(lo, mid);
                        nir_push_else(&b_, nif);
                        if (ok) ok = emit_irr(mid, hi);
                        nir_pop_if(&b_, nif);
                        return ok;
                    };
                    const bool irr_ok = emit_irr(0u, scc_bbs.size());
                    nir_pop_loop(&b_, iloop);
                    if (guard_if) nir_pop_if(&b_, guard_if);
                    if (!irr_ok) return false;
                }
                return true;
            };

            std::unordered_set<uint32_t> all_reach(bfs.begin(), bfs.end());
            ++dynamic_cf_depth_;
            const bool cfg_ok = emit_region(all_reach, UINT32_MAX, 0u);
            --dynamic_cf_depth_;
            if (!cfg_ok) return false;
        }

        // Reconstruct return value AFTER structured CFG so stage outputs (VS/FS store_output) always emit
        // at top-level function exit (never inside a loop!).
        if (has_ret_slot) {
            AirVal rv;
            if (!load_from_slot(kRetSlotVid, ret_slot, rv)) {
                rv = make_zero_val(ret_tid);
            }
            if (is_entry) {
                if (!emit_stage_outputs(rv)) return false;
            } else {
                out_ret = std::move(rv);
            }
        }
        return true;
    }

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
