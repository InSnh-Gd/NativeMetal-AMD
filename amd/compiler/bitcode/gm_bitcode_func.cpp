// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_bitcode_internal.h"

namespace gm::air {
namespace detail {

bool BitcodeParser::parse_function_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        // Find next non-declaration function in module order.
        AirFunction *fn = nullptr;
        while (next_fn_body_idx_ < mod_.functions.size()) {
            if (!mod_.functions[next_fn_body_idx_].is_declaration) {
                fn = &mod_.functions[next_fn_body_idx_++];
                break;
            }
            next_fn_body_idx_++;
        }
        if (!fn) {
            err = "FUNCTION_BLOCK without matching defined function";
            return false;
        }

        fn->local_value_base = static_cast<uint32_t>(mod_.values.size());
        fn->local_values.clear();
        fn->local_constants.clear();
        fn->inst_locs.clear();
        fn->arg_value_ids.clear();
        fn->arg_type_ids.clear();

        // Populate formal arguments at start of function's local value table.
        if (fn->func_type_id < mod_.types.size()) {
            const AirType &ft = mod_.types[fn->func_type_id];
            for (uint32_t i = 0; i < ft.fields.size(); ++i) {
                const uint32_t vid = fn->local_value_base + static_cast<uint32_t>(fn->local_values.size());
                fn->arg_value_ids.push_back(vid);
                fn->arg_type_ids.push_back(ft.fields[i]);
                fn->local_values.push_back({ValueKind::Argument, ft.fields[i], i});
            }
        }

        uint32_t cur_bb = 0;

        auto cur_next_vid = [&]() -> uint32_t {
            return fn->local_value_base + static_cast<uint32_t>(fn->local_values.size());
        };

        auto pop_val_and_type = [&](const std::vector<uint64_t> &vals, size_t &idx,
                                    uint32_t cur_vid, uint32_t &out_vid, uint32_t &out_tid) -> bool {
            if (idx >= vals.size()) return false;
            const uint64_t raw = vals[idx++];
            bool is_fwd = false;
            out_vid = resolve_rel_val(cur_vid, raw, is_fwd);
            if (is_fwd) {
                if (idx >= vals.size()) return false;
                out_tid = static_cast<uint32_t>(vals[idx++]);
            } else {
                out_tid = get_value_type(*fn, out_vid);
            }
            return true;
        };

        auto emit_inst = [&](AirInst inst, bool has_value, bool is_terminator) -> bool {
            if (cur_bb >= fn->blocks.size()) {
                err = "instruction outside declared basic blocks in " + fn->name;
                return false;
            }
            const uint32_t inst_idx = static_cast<uint32_t>(fn->blocks[cur_bb].insts.size());
            if (has_value) {
                inst.value_id = cur_next_vid();
                const uint32_t loc_idx = static_cast<uint32_t>(fn->inst_locs.size());
                fn->inst_locs.push_back({cur_bb, inst_idx});
                fn->local_values.push_back({ValueKind::Instruction, inst.type_id, loc_idx});
            }
            fn->blocks[cur_bb].insts.push_back(std::move(inst));
            if (is_terminator) {
                ++cur_bb;
            }
            return true;
        };

        return walk_block(
            BLK_FUNCTION, abbrev_w, end_pos,
            [&](uint32_t sid, unsigned saw, size_t sub_end, std::string &e) {
                if (sid == BLK_CONSTANTS) {
                    return parse_constants_block(saw, sub_end, fn, e);
                }
                if (sid == BLK_METADATA) {
                    // Function-local metadata blocks share the module metadata ID sequence!
                    return parse_metadata_block(saw, sub_end, e);
                }
                // Skip VALUE_SYMTAB, METADATA_ATTACHMENT, USELIST inside functions.
                return true;
            },
            [&](const Record &rec, std::string &e) {
                const uint32_t cur_vid = cur_next_vid();
                switch (rec.code) {
                    case FN_DECLAREBLOCKS: {
                        if (rec.vals.empty() || rec.vals[0] > 65536) {
                            e = "invalid FN_DECLAREBLOCKS count";
                            return false;
                        }
                        const size_t n = static_cast<size_t>(rec.vals[0]);
                        fn->blocks.resize(n);
                        for (size_t i = 0; i < n; ++i) fn->blocks[i].index = static_cast<uint32_t>(i);
                        return true;
                    }
                    case FN_INST_BINOP: {
                        size_t idx = 0;
                        uint32_t lhs = 0, lhs_tid = 0, rhs = 0, rhs_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, lhs, lhs_tid)) {
                            e = "INST_BINOP missing lhs"; return false;
                        }
                        if (idx >= rec.vals.size()) { e = "INST_BINOP missing rhs"; return false; }
                        bool fwd = false;
                        rhs = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        (void)rhs_tid;
                        if (idx >= rec.vals.size()) { e = "INST_BINOP missing opcode"; return false; }
                        AirInst inst;
                        inst.kind = InstKind::BinOp;
                        inst.type_id = lhs_tid;
                        inst.opcode = static_cast<uint32_t>(rec.vals[idx++]);
                        if (idx < rec.vals.size()) inst.flags = static_cast<uint32_t>(rec.vals[idx++]);
                        inst.operands = {lhs, rhs};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_UNOP: {
                        size_t idx = 0;
                        uint32_t op = 0, op_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, op, op_tid) || idx >= rec.vals.size()) {
                            e = "INST_UNOP malformed"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::UnOp;
                        inst.type_id = op_tid;
                        inst.opcode = static_cast<uint32_t>(rec.vals[idx++]);
                        if (idx < rec.vals.size()) inst.flags = static_cast<uint32_t>(rec.vals[idx++]);
                        inst.operands = {op};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_CAST: {
                        size_t idx = 0;
                        uint32_t src = 0, src_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, src, src_tid) || idx + 1 >= rec.vals.size()) {
                            e = "INST_CAST malformed"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::Cast;
                        inst.type_id = static_cast<uint32_t>(rec.vals[idx++]);
                        inst.opcode = static_cast<uint32_t>(rec.vals[idx++]);
                        inst.operands = {src};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_CMP:
                    case FN_INST_CMP2: {
                        size_t idx = 0;
                        uint32_t lhs = 0, lhs_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, lhs, lhs_tid) || idx + 1 >= rec.vals.size()) {
                            e = "INST_CMP malformed"; return false;
                        }
                        bool fwd = false;
                        const uint32_t rhs = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        const uint32_t pred = static_cast<uint32_t>(rec.vals[idx++]);
                        AirInst inst;
                        inst.kind = InstKind::Cmp;
                        inst.opcode = pred;
                        if (idx < rec.vals.size()) inst.flags = static_cast<uint32_t>(rec.vals[idx++]);
                        // Result type is i1 (or <N x i1> if vector operand).
                        uint32_t i1_tid = 0;
                        for (uint32_t t = 0; t < mod_.types.size(); ++t) {
                            if (mod_.types[t].kind == TypeKind::Integer && mod_.types[t].bit_width == 1) {
                                i1_tid = t; break;
                            }
                        }
                        if (i1_tid == 0 && (mod_.types.empty() || mod_.types[0].kind != TypeKind::Integer || mod_.types[0].bit_width != 1)) {
                            i1_tid = static_cast<uint32_t>(mod_.types.size());
                            mod_.types.push_back(make_type(TypeKind::Integer, 1));
                        }
                        if (lhs_tid < mod_.types.size() && mod_.types[lhs_tid].kind == TypeKind::Vector) {
                            const uint64_t cnt = mod_.types[lhs_tid].count;
                            uint32_t vec_i1 = 0;
                            bool found = false;
                            for (uint32_t t = 0; t < mod_.types.size(); ++t) {
                                if (mod_.types[t].kind == TypeKind::Vector &&
                                    mod_.types[t].count == cnt &&
                                    mod_.types[t].elem_type == i1_tid) {
                                    vec_i1 = t; found = true; break;
                                }
                            }
                            if (!found) {
                                vec_i1 = static_cast<uint32_t>(mod_.types.size());
                                AirType vt; vt.kind = TypeKind::Vector; vt.count = cnt; vt.elem_type = i1_tid;
                                mod_.types.push_back(std::move(vt));
                            }
                            inst.type_id = vec_i1;
                        } else {
                            inst.type_id = i1_tid;
                        }
                        inst.operands = {lhs, rhs};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_SELECT:
                    case FN_INST_VSELECT: {
                        size_t idx = 0;
                        uint32_t tv = 0, t_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, tv, t_tid) || idx >= rec.vals.size()) {
                            e = "INST_SELECT missing false val"; return false;
                        }
                        bool fwd = false;
                        const uint32_t fv = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        uint32_t cv = 0, c_tid = 0;
                        if (rec.code == FN_INST_VSELECT) {
                            if (!pop_val_and_type(rec.vals, idx, cur_vid, cv, c_tid)) {
                                e = "INST_VSELECT missing cond"; return false;
                            }
                        } else {
                            if (idx >= rec.vals.size()) { e = "INST_SELECT missing cond"; return false; }
                            cv = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        }
                        AirInst inst;
                        inst.kind = InstKind::Select;
                        inst.type_id = t_tid;
                        if (idx < rec.vals.size()) inst.flags = static_cast<uint32_t>(rec.vals[idx++]);
                        inst.operands = {cv, tv, fv};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_EXTRACTELT: {
                        size_t idx = 0;
                        uint32_t vec = 0, vec_tid = 0, elt = 0, elt_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, vec, vec_tid) ||
                            !pop_val_and_type(rec.vals, idx, cur_vid, elt, elt_tid)) {
                            e = "INST_EXTRACTELT malformed"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::ExtractElement;
                        inst.type_id = (vec_tid < mod_.types.size()) ? mod_.types[vec_tid].elem_type : 0;
                        inst.operands = {vec, elt};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_INSERTELT: {
                        size_t idx = 0;
                        uint32_t vec = 0, vec_tid = 0, elt_idx = 0, elt_idx_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, vec, vec_tid) || idx >= rec.vals.size()) {
                            e = "INST_INSERTELT malformed"; return false;
                        }
                        bool fwd = false;
                        const uint32_t val = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, elt_idx, elt_idx_tid)) {
                            e = "INST_INSERTELT missing index"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::InsertElement;
                        inst.type_id = vec_tid;
                        inst.operands = {vec, val, elt_idx};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_SHUFFLEVEC: {
                        size_t idx = 0;
                        uint32_t v1 = 0, v1_tid = 0, mask = 0, mask_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, v1, v1_tid) || idx >= rec.vals.size()) {
                            e = "INST_SHUFFLEVEC malformed"; return false;
                        }
                        bool fwd = false;
                        const uint32_t v2 = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, mask, mask_tid)) {
                            e = "INST_SHUFFLEVEC missing mask"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::ShuffleVector;
                        // Result vector has element type of v1 and count of mask.
                        const uint32_t elem_tid = (v1_tid < mod_.types.size()) ? mod_.types[v1_tid].elem_type : 0;
                        const uint64_t res_cnt = (mask_tid < mod_.types.size()) ? mod_.types[mask_tid].count : 0;
                        uint32_t res_tid = v1_tid;
                        if (res_cnt > 0) {
                            bool found = false;
                            for (uint32_t t = 0; t < mod_.types.size(); ++t) {
                                if (mod_.types[t].kind == TypeKind::Vector &&
                                    mod_.types[t].elem_type == elem_tid &&
                                    mod_.types[t].count == res_cnt) {
                                    res_tid = t; found = true; break;
                                }
                            }
                            if (!found) {
                                res_tid = static_cast<uint32_t>(mod_.types.size());
                                AirType vt; vt.kind = TypeKind::Vector; vt.elem_type = elem_tid; vt.count = res_cnt;
                                mod_.types.push_back(std::move(vt));
                            }
                        }
                        inst.type_id = res_tid;
                        inst.operands = {v1, v2, mask};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_EXTRACTVAL: {
                        size_t idx = 0;
                        uint32_t agg = 0, agg_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, agg, agg_tid) || idx >= rec.vals.size()) {
                            e = "INST_EXTRACTVAL malformed"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::ExtractValue;
                        inst.operands = {agg};
                        uint32_t t = agg_tid;
                        while (idx < rec.vals.size()) {
                            const uint32_t fi = static_cast<uint32_t>(rec.vals[idx++]);
                            inst.indices.push_back(fi);
                            if (t < mod_.types.size()) {
                                if (mod_.types[t].kind == TypeKind::Struct && fi < mod_.types[t].fields.size())
                                    t = mod_.types[t].fields[fi];
                                else if (mod_.types[t].kind == TypeKind::Array)
                                    t = mod_.types[t].elem_type;
                            }
                        }
                        inst.type_id = t;
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_INSERTVAL: {
                        size_t idx = 0;
                        uint32_t agg = 0, agg_tid = 0, val = 0, val_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, agg, agg_tid) ||
                            !pop_val_and_type(rec.vals, idx, cur_vid, val, val_tid) || idx >= rec.vals.size()) {
                            e = "INST_INSERTVAL malformed"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::InsertValue;
                        inst.type_id = agg_tid;
                        inst.operands = {agg, val};
                        while (idx < rec.vals.size()) {
                            inst.indices.push_back(static_cast<uint32_t>(rec.vals[idx++]));
                        }
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_ALLOCA: {
                        if (rec.vals.size() < 4) { e = "INST_ALLOCA malformed"; return false; }
                        const uint32_t op0_tid = static_cast<uint32_t>(rec.vals[0]);
                        const uint32_t size_val = static_cast<uint32_t>(rec.vals[2]);
                        const uint64_t align_flags = rec.vals[3];
                        const bool explicit_type = (align_flags & (1u << 6)) != 0;
                        uint32_t alloc_tid = op0_tid;
                        uint32_t ptr_tid = op0_tid;
                        if (explicit_type) {
                            alloc_tid = op0_tid;
                            ptr_tid = ensure_pointer_type(alloc_tid, 0);
                        } else if (op0_tid < mod_.types.size() && mod_.types[op0_tid].kind == TypeKind::Pointer) {
                            alloc_tid = mod_.types[op0_tid].elem_type;
                            ptr_tid = op0_tid;
                        }
                        const uint32_t align_enc = static_cast<uint32_t>((align_flags & 0x1Fu) | ((align_flags >> 3) & 0xFFE0u));
                        AirInst inst;
                        inst.kind = InstKind::Alloca;
                        inst.type_id = ptr_tid;
                        inst.aux_type_id = alloc_tid;
                        inst.alignment = align_enc ? (1u << (align_enc - 1u)) : 0;
                        inst.operands = {size_val};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_LOAD: {
                        size_t idx = 0;
                        uint32_t ptr = 0, ptr_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, ptr, ptr_tid)) {
                            e = "INST_LOAD malformed"; return false;
                        }
                        uint32_t res_tid = 0;
                        // Modern LLVM bitcode (AIR 2.x) includes explicit result type when 3+ operands remain.
                        if (idx + 2 < rec.vals.size()) {
                            res_tid = static_cast<uint32_t>(rec.vals[idx++]);
                        } else if (ptr_tid < mod_.types.size() && mod_.types[ptr_tid].kind == TypeKind::Pointer) {
                            res_tid = mod_.types[ptr_tid].elem_type;
                        }
                        const uint32_t align_enc = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;
                        const bool is_vol = idx < rec.vals.size() ? (rec.vals[idx++] != 0) : false;
                        AirInst inst;
                        inst.kind = InstKind::Load;
                        inst.type_id = res_tid;
                        inst.alignment = align_enc ? (1u << (align_enc - 1u)) : 0;
                        inst.is_volatile = is_vol;
                        inst.operands = {ptr};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_STORE: {
                        size_t idx = 0;
                        uint32_t ptr = 0, ptr_tid = 0, val = 0, val_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, ptr, ptr_tid) ||
                            !pop_val_and_type(rec.vals, idx, cur_vid, val, val_tid)) {
                            e = "INST_STORE malformed"; return false;
                        }
                        const uint32_t align_enc = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;
                        const bool is_vol = idx < rec.vals.size() ? (rec.vals[idx++] != 0) : false;
                        AirInst inst;
                        inst.kind = InstKind::Store;
                        inst.type_id = 0;
                        inst.alignment = align_enc ? (1u << (align_enc - 1u)) : 0;
                        inst.is_volatile = is_vol;
                        inst.operands = {ptr, val};
                        return emit_inst(std::move(inst), false, false);
                    }
                    case FN_INST_GEP:
                    case FN_INST_GEP_OLD:
                    case FN_INST_INBOUNDS_GEP_OLD: {
                        size_t idx = 0;
                        bool inbounds = (rec.code == FN_INST_INBOUNDS_GEP_OLD);
                        uint32_t src_elem_tid = 0;
                        if (rec.code == FN_INST_GEP) {
                            if (rec.vals.size() < 3) { e = "INST_GEP malformed"; return false; }
                            inbounds = (rec.vals[idx++] & 1u) != 0;
                            src_elem_tid = static_cast<uint32_t>(rec.vals[idx++]);
                        }
                        uint32_t base_ptr = 0, base_ptr_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, base_ptr, base_ptr_tid)) {
                            e = "INST_GEP missing base pointer"; return false;
                        }
                        if (src_elem_tid == 0 && base_ptr_tid < mod_.types.size() &&
                            mod_.types[base_ptr_tid].kind == TypeKind::Pointer) {
                            src_elem_tid = mod_.types[base_ptr_tid].elem_type;
                        }
                        AirInst inst;
                        inst.kind = InstKind::Gep;
                        inst.inbounds = inbounds;
                        inst.aux_type_id = src_elem_tid;
                        inst.operands.push_back(base_ptr);
                        uint32_t cur_elem_tid = src_elem_tid;
                        bool first_idx = true;
                        while (idx < rec.vals.size()) {
                            uint32_t iv = 0, iv_tid = 0;
                            if (!pop_val_and_type(rec.vals, idx, cur_vid, iv, iv_tid)) {
                                e = "INST_GEP malformed index"; return false;
                            }
                            inst.operands.push_back(iv);
                            if (first_idx) {
                                first_idx = false;
                            } else if (cur_elem_tid < mod_.types.size()) {
                                const AirType &et = mod_.types[cur_elem_tid];
                                if (et.kind == TypeKind::Array || et.kind == TypeKind::Vector) {
                                    cur_elem_tid = et.elem_type;
                                } else if (et.kind == TypeKind::Struct) {
                                    const AirConstant *c = mod_.lookup_constant(fn, iv);
                                    uint32_t fi = (c && c->kind == ValueKind::ConstInt)
                                                      ? static_cast<uint32_t>(c->int_val)
                                                      : 0;
                                    if (fi < et.fields.size()) cur_elem_tid = et.fields[fi];
                                }
                            }
                        }
                        const uint32_t as = (base_ptr_tid < mod_.types.size() &&
                                             mod_.types[base_ptr_tid].kind == TypeKind::Pointer)
                                                ? mod_.types[base_ptr_tid].addr_space
                                                : 0;
                        inst.type_id = ensure_pointer_type(cur_elem_tid, as);
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_CALL: {
                        if (rec.vals.size() < 3) { e = "INST_CALL malformed"; return false; }
                        size_t idx = 0;
                        (void)rec.vals[idx++]; // param_attr_id
                        const uint64_t ccinfo = rec.vals[idx++];
                        uint32_t fmf = 0;
                        if (ccinfo & (1ull << 17)) {
                            if (idx >= rec.vals.size()) { e = "INST_CALL missing FMF"; return false; }
                            fmf = static_cast<uint32_t>(rec.vals[idx++]);
                        }
                        uint32_t explicit_ftid = 0;
                        if (ccinfo & (1ull << 15)) {
                            if (idx >= rec.vals.size()) { e = "INST_CALL missing explicit fn type"; return false; }
                            explicit_ftid = static_cast<uint32_t>(rec.vals[idx++]);
                        }
                        uint32_t callee = 0, callee_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, callee, callee_tid)) {
                            e = "INST_CALL missing callee"; return false;
                        }
                        uint32_t ftid = explicit_ftid;
                        if (ftid == 0 && callee_tid < mod_.types.size()) {
                            if (mod_.types[callee_tid].kind == TypeKind::Pointer && !mod_.types[callee_tid].is_opaque_ptr)
                                ftid = mod_.types[callee_tid].elem_type;
                            else if (mod_.types[callee_tid].kind == TypeKind::Function)
                                ftid = callee_tid;
                        }
                        if (ftid == 0) {
                            if (const AirConstant *cc = mod_.lookup_constant(fn, callee);
                                cc && cc->kind == ValueKind::ConstInlineAsm && cc->has_explicit_fnty &&
                                cc->opcode < mod_.types.size() &&
                                mod_.types[cc->opcode].kind == TypeKind::Function) {
                                ftid = cc->opcode;
                            }
                        }
                        const AirType *ft = (ftid < mod_.types.size() && mod_.types[ftid].kind == TypeKind::Function)
                                                ? &mod_.types[ftid]
                                                : nullptr;
                        AirInst inst;
                        inst.kind = InstKind::Call;
                        inst.flags = fmf;
                        inst.aux_type_id = ftid;
                        inst.callee_val_id = callee;
                        inst.type_id = ft ? ft->elem_type : 0;

                        size_t param_i = 0;
                        while (idx < rec.vals.size()) {
                            const bool is_vararg_extra = ft && param_i >= ft->fields.size();
                            if (is_vararg_extra) {
                                uint32_t av = 0, at = 0;
                                if (!pop_val_and_type(rec.vals, idx, cur_vid, av, at)) break;
                                inst.operands.push_back(av);
                            } else {
                                bool fwd = false;
                                const uint32_t av = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                                inst.operands.push_back(av);
                            }
                            ++param_i;
                        }
                        const bool is_void = !ft || (ft->elem_type < mod_.types.size() &&
                                                     mod_.types[ft->elem_type].kind == TypeKind::Void);
                        return emit_inst(std::move(inst), !is_void, false);
                    }
                    case FN_INST_PHI: {
                        if (rec.vals.empty()) { e = "INST_PHI empty"; return false; }
                        AirInst inst;
                        inst.kind = InstKind::Phi;
                        inst.type_id = static_cast<uint32_t>(rec.vals[0]);
                        for (size_t i = 1; i + 1 < rec.vals.size(); i += 2) {
                            const int64_t rel = decode_svbr(rec.vals[i]);
                            const uint32_t val_id = static_cast<uint32_t>(static_cast<int64_t>(cur_vid) - rel);
                            const uint32_t bb_idx = static_cast<uint32_t>(rec.vals[i + 1]);
                            inst.phi.push_back({val_id, bb_idx});
                        }
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_RET: {
                        AirInst inst;
                        inst.kind = InstKind::Ret;
                        if (!rec.vals.empty()) {
                            size_t idx = 0;
                            uint32_t rv = 0, rt = 0;
                            if (!pop_val_and_type(rec.vals, idx, cur_vid, rv, rt)) {
                                e = "INST_RET malformed"; return false;
                            }
                            inst.operands = {rv};
                        }
                        return emit_inst(std::move(inst), false, true);
                    }
                    case FN_INST_BR: {
                        if (rec.vals.empty()) { e = "INST_BR empty"; return false; }
                        AirInst inst;
                        inst.kind = InstKind::Br;
                        if (rec.vals.size() == 1) {
                            inst.br_is_cond = false;
                            inst.br_true_bb = static_cast<uint32_t>(rec.vals[0]);
                        } else if (rec.vals.size() >= 3) {
                            inst.br_is_cond = true;
                            inst.br_true_bb = static_cast<uint32_t>(rec.vals[0]);
                            inst.br_false_bb = static_cast<uint32_t>(rec.vals[1]);
                            bool fwd = false;
                            inst.br_cond_val = resolve_rel_val(cur_vid, rec.vals[2], fwd);
                        } else {
                            e = "INST_BR invalid operand count"; return false;
                        }
                        return emit_inst(std::move(inst), false, true);
                    }
                    case FN_INST_SWITCH: {
                        if (rec.vals.size() < 3) { e = "INST_SWITCH malformed"; return false; }
                        AirInst inst;
                        inst.kind = InstKind::Switch;
                        // Standard LLVM SWITCH: [type_id, cond_rel, default_bb, (case_val_id, case_bb)...]
                        // or new format if (type_id >> 16) == 1.
                        const uint64_t f0 = rec.vals[0];
                        if ((f0 >> 16) == 1) {
                            // Old packed range format (rare in AIR 2.x)
                            e = "unsupported legacy packed INST_SWITCH format";
                            return false;
                        }
                        bool fwd = false;
                        inst.operands = {resolve_rel_val(cur_vid, rec.vals[1], fwd)};
                        inst.br_false_bb = static_cast<uint32_t>(rec.vals[2]);
                        for (size_t i = 3; i + 1 < rec.vals.size(); i += 2) {
                            const uint32_t c_vid = static_cast<uint32_t>(rec.vals[i]);
                            const uint32_t c_bb = static_cast<uint32_t>(rec.vals[i + 1]);
                            const AirConstant *c = mod_.lookup_constant(fn, c_vid);
                            const uint64_t cv = (c && c->kind == ValueKind::ConstInt) ? c->int_val : 0;
                            inst.sw_cases.push_back({cv, c_bb});
                        }
                        return emit_inst(std::move(inst), false, true);
                    }
                    case FN_INST_UNREACHABLE: {
                        AirInst inst;
                        inst.kind = InstKind::Unreachable;
                        return emit_inst(std::move(inst), false, true);
                    }
                    case FN_INST_FREEZE: {
                        size_t idx = 0;
                        uint32_t v = 0, tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, v, tid)) {
                            e = "INST_FREEZE malformed"; return false;
                        }
                        // Represent freeze as identity Cast (opcode = 0xFFFF) so value IDs match 1:1.
                        AirInst inst;
                        inst.kind = InstKind::Cast;
                        inst.type_id = tid;
                        inst.opcode = 0xFFFFu; // Freeze / identity
                        inst.operands = {v};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_FENCE: {
                        AirInst inst;
                        inst.kind = InstKind::Fence;
                        // LLVM bitcode FUNC_CODE_INST_FENCE: [ordering, synchscope]
                        // ordering: 0=NotAtomic, 1=Unordered, 2=Monotonic(Relaxed), 3=Acquire,
                        //           4=Release, 5=AcqRel, 6=SeqCst
                        // synchscope: 0=singlethread, 1=cross-thread (system/device)
                        inst.opcode = rec.vals.size() > 0 ? static_cast<uint32_t>(rec.vals[0]) : 6u;
                        inst.flags  = rec.vals.size() > 1 ? static_cast<uint32_t>(rec.vals[1]) : 1u;
                        return emit_inst(std::move(inst), false, false);
                    }
                    case FN_INST_ATOMICRMW_OLD:
                    case FN_INST_ATOMICRMW: {
                        size_t idx = 0;
                        uint32_t ptr = 0, ptr_tid = 0, val = 0, val_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, ptr, ptr_tid)) {
                            e = "INST_ATOMICRMW missing ptr"; return false;
                        }
                        if (rec.code == FN_INST_ATOMICRMW) {
                            if (!pop_val_and_type(rec.vals, idx, cur_vid, val, val_tid)) {
                                e = "INST_ATOMICRMW missing val"; return false;
                            }
                        } else {
                            if (idx >= rec.vals.size()) { e = "INST_ATOMICRMW_OLD missing val"; return false; }
                            bool fwd = false;
                            val = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                            val_tid = get_value_type(*fn, val);
                        }
                        AirInst inst;
                        inst.kind = InstKind::AtomicRmw;
                        inst.type_id = val_tid;
                        inst.opcode = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;
                        inst.operands = {ptr, val};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_CMPXCHG_OLD:
                    case FN_INST_CMPXCHG: {
                        size_t idx = 0;
                        uint32_t ptr = 0, ptr_tid = 0, cmp = 0, cmp_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, ptr, ptr_tid) ||
                            !pop_val_and_type(rec.vals, idx, cur_vid, cmp, cmp_tid) || idx >= rec.vals.size()) {
                            e = "INST_CMPXCHG malformed"; return false;
                        }
                        bool fwd = false;
                        const uint32_t nw = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        // Result is { val_type, i1 }
                        uint32_t i1_tid = 0;
                        for (uint32_t t = 0; t < mod_.types.size(); ++t) {
                            if (mod_.types[t].kind == TypeKind::Integer && mod_.types[t].bit_width == 1) {
                                i1_tid = t; break;
                            }
                        }
                        AirType st;
                        st.kind = TypeKind::Struct;
                        st.fields = {cmp_tid, i1_tid};
                        const uint32_t res_tid = static_cast<uint32_t>(mod_.types.size());
                        mod_.types.push_back(std::move(st));
                        AirInst inst;
                        inst.kind = InstKind::CmpXchg;
                        inst.type_id = res_tid;
                        inst.operands = {ptr, cmp, nw};
                        return emit_inst(std::move(inst), true, false);
                    }
                    default:
                        // Debug / annotation records inside FUNCTION_BLOCK (e.g. DEBUG_LOC=32, DEBUG_LOC_AGAIN=33)
                        if (rec.code == 32 || rec.code == 33 || rec.code == 45 || rec.code == 55) {
                            return true;
                        }
                        e = "unsupported LLVM FUNCTION_BLOCK record code " + std::to_string(rec.code) +
                            " in function " + fn->name;
                        return false;
                }
            },
            err);
    }

} // namespace detail

// AirModule helper implementations
const AirInst *AirFunction::get_inst(uint32_t val_id) const {
    if (val_id < local_value_base) return nullptr;
    const uint32_t lidx = val_id - local_value_base;
    if (lidx >= local_values.size()) return nullptr;
    const auto &ref = local_values[lidx];
    if (ref.kind != ValueKind::Instruction || ref.index >= inst_locs.size()) return nullptr;
    const auto [bb, ii] = inst_locs[ref.index];
    return &blocks[bb].insts[ii];
}

const AirValueRef *AirModule::lookup_value(const AirFunction *fn, uint32_t val_id) const {
    if (val_id < values.size()) return &values[val_id];
    if (fn && val_id >= fn->local_value_base) {
        const uint32_t lidx = val_id - fn->local_value_base;
        if (lidx < fn->local_values.size()) return &fn->local_values[lidx];
    }
    return nullptr;
}

const AirConstant *AirModule::lookup_constant(const AirFunction *fn, uint32_t val_id) const {
    const AirValueRef *ref = lookup_value(fn, val_id);
    if (!ref) return nullptr;
    if (ref->kind < ValueKind::ConstNull || ref->kind > ValueKind::ConstInlineAsm) return nullptr;
    if (val_id < values.size()) {
        return ref->index < constants.size() ? &constants[ref->index] : nullptr;
    }
    if (fn) {
        return ref->index < fn->local_constants.size() ? &fn->local_constants[ref->index] : nullptr;
    }
    return nullptr;
}

const AirGlobalVar *AirModule::lookup_global(uint32_t val_id) const {
    if (val_id >= values.size()) return nullptr;
    const auto &ref = values[val_id];
    if (ref.kind != ValueKind::GlobalVar || ref.index >= globals.size()) return nullptr;
    return &globals[ref.index];
}

const AirFunction *AirModule::lookup_function(uint32_t val_id) const {
    if (val_id >= values.size()) return nullptr;
    const auto &ref = values[val_id];
    if (ref.kind != ValueKind::Function || ref.index >= functions.size()) return nullptr;
    return &functions[ref.index];
}

const AirFunction *AirModule::find_function_by_name(const std::string &name) const {
    for (const auto &fn : functions) {
        if (fn.name == name) return &fn;
    }
    return nullptr;
}

static uint32_t align_up(uint32_t v, uint32_t a) {
    return a <= 1 ? v : (v + a - 1u) & ~(a - 1u);
}

static uint32_t compute_type_size_memo(const std::vector<AirType> &types, uint32_t id,
                                       std::vector<uint32_t> *size_cache,
                                       std::vector<uint32_t> *align_cache,
                                       uint32_t depth);

static uint32_t compute_type_align_memo(const std::vector<AirType> &types, uint32_t id,
                                        std::vector<uint32_t> *size_cache,
                                        std::vector<uint32_t> *align_cache,
                                        uint32_t depth) {
    if (id >= types.size() || depth > 256u) return 4u;
    if (align_cache && (*align_cache)[id] != 0u) return (*align_cache)[id];
    if (align_cache) (*align_cache)[id] = 4u;
    const AirType &t = types[id];
    uint32_t res = 4u;
    switch (t.kind) {
        case TypeKind::Void:
        case TypeKind::Label:
        case TypeKind::Metadata:
        case TypeKind::Opaque:
            res = 1u;
            break;
        case TypeKind::Half:
        case TypeKind::BFloat16:
            res = 2u;
            break;
        case TypeKind::Float:
            res = 4u;
            break;
        case TypeKind::Double:
            res = 8u;
            break;
        case TypeKind::Pointer:
        case TypeKind::Function:
            res = 8u;
            break;
        case TypeKind::Integer:
            if (t.bit_width <= 8) res = 1u;
            else if (t.bit_width <= 16) res = 2u;
            else if (t.bit_width <= 32) res = 4u;
            else res = 8u;
            break;
        case TypeKind::Array:
            res = compute_type_align_memo(types, t.elem_type, size_cache, align_cache, depth + 1u);
            break;
        case TypeKind::Vector: {
            // simdgroup_matrix_8x8 storage (<64 x f16/bf16/f32>) holds 2 elements per lane.
            const bool is_sgm = (t.count == 64u && t.elem_type < types.size() &&
                                 (types[t.elem_type].kind == TypeKind::Half ||
                                  types[t.elem_type].kind == TypeKind::BFloat16 ||
                                  types[t.elem_type].kind == TypeKind::Float));
            const uint32_t eff_cnt = is_sgm ? 2u : static_cast<uint32_t>(t.count);
            // Metal/AIR datalayout: v16:16, v24:32, v32:32, v48:64, v64:64, v96:128, v128:128
            const uint32_t raw = compute_type_size_memo(types, t.elem_type, size_cache, align_cache, depth + 1u) *
                                 eff_cnt;
            if (raw <= 2) res = 2u;
            else if (raw <= 4) res = 4u;
            else if (raw <= 8) res = 8u;
            else if (raw <= 16) res = 16u;
            else res = 32u;
            break;
        }
        case TypeKind::Struct: {
            if (t.is_packed) {
                res = 1u;
            } else {
                uint32_t a = 1u;
                for (uint32_t fid : t.fields) {
                    a = std::max(a, compute_type_align_memo(types, fid, size_cache, align_cache, depth + 1u));
                }
                res = a;
            }
            break;
        }
    }
    if (align_cache) (*align_cache)[id] = res;
    return res;
}

static uint32_t compute_type_size_memo(const std::vector<AirType> &types, uint32_t id,
                                       std::vector<uint32_t> *size_cache,
                                       std::vector<uint32_t> *align_cache,
                                       uint32_t depth) {
    if (id >= types.size() || depth > 256u) return 0u;
    if (size_cache && (*size_cache)[id] != UINT32_MAX) return (*size_cache)[id];
    if (size_cache) (*size_cache)[id] = 0u;
    const AirType &t = types[id];
    uint32_t res = 0u;
    switch (t.kind) {
        case TypeKind::Void:
        case TypeKind::Label:
        case TypeKind::Metadata:
        case TypeKind::Opaque:
        case TypeKind::Function:
            res = 0u;
            break;
        case TypeKind::Half:
        case TypeKind::BFloat16:
            res = 2u;
            break;
        case TypeKind::Float:
            res = 4u;
            break;
        case TypeKind::Double:
            res = 8u;
            break;
        case TypeKind::Pointer:
            res = 8u;
            break;
        case TypeKind::Integer:
            res = (t.bit_width + 7u) / 8u;
            break;
        case TypeKind::Array: {
            const uint32_t esz = compute_type_size_memo(types, t.elem_type, size_cache, align_cache, depth + 1u);
            const uint32_t eal = compute_type_align_memo(types, t.elem_type, size_cache, align_cache, depth + 1u);
            const uint32_t stride = align_up(esz, eal);
            res = stride * static_cast<uint32_t>(t.count);
            break;
        }
        case TypeKind::Vector: {
            const bool is_sgm = (t.count == 64u && t.elem_type < types.size() &&
                                 (types[t.elem_type].kind == TypeKind::Half ||
                                  types[t.elem_type].kind == TypeKind::BFloat16 ||
                                  types[t.elem_type].kind == TypeKind::Float));
            const uint32_t eff_cnt = is_sgm ? 2u : static_cast<uint32_t>(t.count);
            const uint32_t raw = compute_type_size_memo(types, t.elem_type, size_cache, align_cache, depth + 1u) *
                                 eff_cnt;
            res = align_up(raw, compute_type_align_memo(types, id, size_cache, align_cache, depth + 1u));
            break;
        }
        case TypeKind::Struct: {
            uint32_t off = 0u;
            uint32_t max_a = 1u;
            for (uint32_t fid : t.fields) {
                const uint32_t fa = t.is_packed ? 1u : compute_type_align_memo(types, fid, size_cache, align_cache, depth + 1u);
                max_a = std::max(max_a, fa);
                off = align_up(off, fa);
                off += compute_type_size_memo(types, fid, size_cache, align_cache, depth + 1u);
            }
            res = t.is_packed ? off : align_up(off, max_a);
            break;
        }
    }
    if (size_cache) (*size_cache)[id] = res;
    return res;
}

void AirModule::precompute_type_layouts() {
    const size_t n = types.size();
    type_size_cache_.assign(n, UINT32_MAX);
    type_align_cache_.assign(n, 0u);
    for (size_t i = 0; i < n; ++i) {
        (void)compute_type_align_memo(types, static_cast<uint32_t>(i), &type_size_cache_, &type_align_cache_, 0u);
        (void)compute_type_size_memo(types, static_cast<uint32_t>(i), &type_size_cache_, &type_align_cache_, 0u);
    }
}

uint32_t AirModule::type_align_bytes(uint32_t id) const {
    if (id >= types.size()) return 4u;
    if (type_align_cache_.size() == types.size() && type_align_cache_[id] != 0u) {
        return type_align_cache_[id];
    }
    return compute_type_align_memo(types, id, nullptr, nullptr, 0u);
}

uint32_t AirModule::type_size_bytes(uint32_t id) const {
    if (id >= types.size()) return 0u;
    if (type_size_cache_.size() == types.size() && type_size_cache_[id] != UINT32_MAX) {
        return type_size_cache_[id];
    }
    return compute_type_size_memo(types, id, nullptr, nullptr, 0u);
}

uint32_t AirModule::struct_field_offset(uint32_t struct_tid, uint32_t field_idx) const {
    if (struct_tid >= types.size() || types[struct_tid].kind != TypeKind::Struct) return 0;
    const AirType &t = types[struct_tid];
    uint32_t off = 0;
    for (uint32_t i = 0; i < field_idx && i < t.fields.size(); ++i) {
        const uint32_t fa = t.is_packed ? 1 : type_align_bytes(t.fields[i]);
        off = align_up(off, fa);
        off += type_size_bytes(t.fields[i]);
    }
    if (field_idx < t.fields.size()) {
        const uint32_t fa = t.is_packed ? 1 : type_align_bytes(t.fields[field_idx]);
        off = align_up(off, fa);
    }
    return off;
}

bool parse_air_bitcode(const uint8_t *data, size_t size, AirModule &out, std::string &err) {
    out = AirModule{};
    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    if (!unwrap_bitcode(data, size, bc_ptr, bc_size, err)) {
        return false;
    }
    detail::BitcodeParser parser(bc_ptr, bc_size, out);
    if (!parser.run(err)) return false;
    out.precompute_type_layouts();
    return true;
}

} // namespace gm::air
