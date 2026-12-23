// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

AirToNirLowerer::SccpVal AirToNirLowerer::eval_sccp_val(
        const AirFunction &fn,
        const std::unordered_map<uint32_t, uint32_t> &def_bb,
        const SccpState &st,
        uint32_t vid) const {
    if (auto it = st.vals.find(vid); it != st.vals.end()) return it->second;
    if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
        uint32_t bs = 0u;
        if (c->type_id < cur_mod_->types.size()) {
            const AirType &t = cur_mod_->types[c->type_id];
            if (t.kind == TypeKind::Integer && t.bit_width > 0u && t.bit_width <= 64u) {
                bs = t.bit_width;
            }
        }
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
}

AirToNirLowerer::SccpState AirToNirLowerer::run_cfg_sccp(
        const AirFunction &fn,
        const std::unordered_map<uint32_t, AirVal> &vals,
        const std::unordered_map<uint32_t, uint32_t> &def_bb) const {
        const uint32_t nbb = static_cast<uint32_t>(fn.blocks.size());
        // Sound Sparse Conditional Constant Propagation (SCCP) FC-pruning pre-pass:
        // Evaluates scalar constants (incoming constant args, AirConstant, FuncConstGlobal,
        // immutable static-init const_global_shadow_ predicates, air.is_function_constant_defined,
        // air.normalize_function_constant_predicate, and scalar BinOp/Cmp/Cast/Select/Phi) strictly
        // over executable CFG edges BEFORE constructing cfg_succs. This prunes dead FC-guarded
        // branches (including dead external/visible function calls & dead loops) even in cyclic CFGs!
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

        SccpState st;
        std::unordered_map<uint32_t, SccpVal> &sccp_vals = st.vals;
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
            return eval_sccp_val(fn, def_bb, st, vid);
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

        std::vector<uint8_t> &sccp_bb_exec = st.bb_exec;
        sccp_bb_exec.assign(nbb, 0);
        std::set<std::pair<uint32_t, uint32_t>> &sccp_exec_edges = st.exec_edges;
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
        bool &sccp_converged = st.converged;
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
        return st;
}

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
