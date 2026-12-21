// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_bitcode_internal.h"

namespace gm::air {
namespace detail {

bool BitcodeParser::parse_type_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        std::string pending_struct_name;
        const bool ok = walk_block(
            BLK_TYPE_NEW, abbrev_w, end_pos,
            [&](uint32_t, unsigned, size_t, std::string &) { return true; },
            [&](const Record &rec, std::string &e) {
                switch (rec.code) {
                    case TYPE_NUMENTRY:
                        if (!rec.vals.empty()) {
                            const size_t hint = static_cast<size_t>(std::min<uint64_t>(rec.vals[0], 65536u));
                            mod_.types.reserve(hint + 16u);
                        }
                        return true;
                    case TYPE_VOID:
                        mod_.types.push_back(make_type(TypeKind::Void));
                        return true;
                    case TYPE_HALF:
                        mod_.types.push_back(make_type(TypeKind::Half, 16));
                        return true;
                    case TYPE_BFLOAT:
                        // Parse distinctly so mixed-precision libraries with unused BF16 siblings
                        // still load; air_to_nir fails closed if the selected entrypoint uses BF16.
                        mod_.types.push_back(make_type(TypeKind::BFloat16, 16));
                        return true;
                    case TYPE_FLOAT:
                        mod_.types.push_back(make_type(TypeKind::Float, 32));
                        return true;
                    case TYPE_DOUBLE:
                        mod_.types.push_back(make_type(TypeKind::Double, 64));
                        return true;
                    case TYPE_LABEL:
                        mod_.types.push_back(make_type(TypeKind::Label));
                        return true;
                    case TYPE_METADATA:
                    case TYPE_TOKEN:
                        mod_.types.push_back(make_type(TypeKind::Metadata));
                        return true;
                    case TYPE_OPAQUE: {
                        AirType t;
                        t.kind = TypeKind::Opaque;
                        t.name = pending_struct_name;
                        pending_struct_name.clear();
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_INTEGER: {
                        if (rec.vals.empty()) { e = "TYPE_INTEGER missing width"; return false; }
                        AirType t;
                        t.kind = TypeKind::Integer;
                        t.bit_width = static_cast<uint32_t>(rec.vals[0]);
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_POINTER: {
                        if (rec.vals.empty()) { e = "TYPE_POINTER missing pointee"; return false; }
                        AirType t;
                        t.kind = TypeKind::Pointer;
                        t.elem_type = static_cast<uint32_t>(rec.vals[0]);
                        t.addr_space = rec.vals.size() >= 2 ? static_cast<uint32_t>(rec.vals[1]) : 0;
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_OPAQUE_POINTER: {
                        AirType t;
                        t.kind = TypeKind::Pointer;
                        t.elem_type = 0;
                        t.addr_space = rec.vals.empty() ? 0 : static_cast<uint32_t>(rec.vals[0]);
                        t.is_opaque_ptr = true;
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_ARRAY: {
                        if (rec.vals.size() < 2) { e = "TYPE_ARRAY malformed"; return false; }
                        AirType t;
                        t.kind = TypeKind::Array;
                        t.count = rec.vals[0];
                        t.elem_type = static_cast<uint32_t>(rec.vals[1]);
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_VECTOR: {
                        if (rec.vals.size() < 2) { e = "TYPE_VECTOR malformed"; return false; }
                        AirType t;
                        t.kind = TypeKind::Vector;
                        t.count = rec.vals[0];
                        t.elem_type = static_cast<uint32_t>(rec.vals[1]);
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_STRUCT_NAME:
                        pending_struct_name = vals_to_string(rec.vals);
                        return true;
                    case TYPE_STRUCT_ANON:
                    case TYPE_STRUCT_NAMED: {
                        if (rec.vals.empty()) { e = "TYPE_STRUCT missing packed flag"; return false; }
                        AirType t;
                        t.kind = TypeKind::Struct;
                        t.is_packed = (rec.vals[0] != 0);
                        if (rec.code == TYPE_STRUCT_NAMED) {
                            t.name = pending_struct_name;
                            pending_struct_name.clear();
                        }
                        for (size_t i = 1; i < rec.vals.size(); ++i) {
                            t.fields.push_back(static_cast<uint32_t>(rec.vals[i]));
                        }
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_FUNCTION:
                    case TYPE_FUNCTION_OLD: {
                        if (rec.vals.size() < 2) { e = "TYPE_FUNCTION malformed"; return false; }
                        AirType t;
                        t.kind = TypeKind::Function;
                        t.is_vararg = (rec.vals[0] != 0);
                        const size_t ret_idx = (rec.code == TYPE_FUNCTION_OLD) ? 2 : 1;
                        if (ret_idx >= rec.vals.size()) { e = "TYPE_FUNCTION missing ret"; return false; }
                        t.elem_type = static_cast<uint32_t>(rec.vals[ret_idx]);
                        for (size_t i = ret_idx + 1; i < rec.vals.size(); ++i) {
                            t.fields.push_back(static_cast<uint32_t>(rec.vals[i]));
                        }
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    default:
                        e = "unsupported LLVM TYPE_BLOCK record code " + std::to_string(rec.code);
                        return false;
                }
            },
            err);
        if (ok) declared_type_count_ = mod_.types.size();
        return ok;
    }

bool BitcodeParser::parse_constants_block(unsigned abbrev_w, size_t end_pos, AirFunction *fn, std::string &err) {
        uint32_t cur_tid = 0;
        auto push_const = [&](AirConstant c) {
            c.type_id = cur_tid;
            if (fn) {
                const uint32_t cidx = static_cast<uint32_t>(fn->local_constants.size());
                fn->local_constants.push_back(std::move(c));
                fn->local_values.push_back({fn->local_constants.back().kind, cur_tid, cidx});
            } else {
                const uint32_t cidx = static_cast<uint32_t>(mod_.constants.size());
                mod_.constants.push_back(std::move(c));
                mod_.values.push_back({mod_.constants.back().kind, cur_tid, cidx});
            }
        };

        return walk_block(
            BLK_CONSTANTS, abbrev_w, end_pos,
            [&](uint32_t, unsigned, size_t, std::string &) { return true; },
            [&](const Record &rec, std::string &e) {
                switch (rec.code) {
                    case CST_SETTYPE:
                        if (rec.vals.empty() || rec.vals[0] >= declared_type_count_) {
                            e = "CST_SETTYPE invalid type ID";
                            return false;
                        }
                        cur_tid = static_cast<uint32_t>(rec.vals[0]);
                        return true;
                    case CST_NULL: {
                        AirConstant c;
                        c.kind = ValueKind::ConstNull;
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_UNDEF: {
                        AirConstant c;
                        c.kind = ValueKind::ConstUndef;
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_POISON: {
                        AirConstant c;
                        c.kind = ValueKind::ConstPoison;
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_INTEGER: {
                        if (rec.vals.empty()) { e = "CST_INTEGER empty"; return false; }
                        AirConstant c;
                        c.kind = ValueKind::ConstInt;
                        c.int_val = static_cast<uint64_t>(decode_svbr(rec.vals[0]));
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_WIDE_INTEGER: {
                        AirConstant c;
                        c.kind = ValueKind::ConstInt;
                        c.int_val = rec.vals.empty() ? 0 : static_cast<uint64_t>(decode_svbr(rec.vals[0]));
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_FLOAT: {
                        if (rec.vals.empty()) { e = "CST_FLOAT empty"; return false; }
                        AirConstant c;
                        c.kind = ValueKind::ConstFloat;
                        c.int_val = rec.vals[0];
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_AGGREGATE: {
                        AirConstant c;
                        c.kind = ValueKind::ConstAggregate;
                        for (uint64_t v : rec.vals) c.elems.push_back(static_cast<uint32_t>(v));
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_STRING:
                    case CST_CSTRING:
                    case CST_DATA: {
                        AirConstant c;
                        c.kind = ValueKind::ConstDataSeq;
                        c.data = rec.vals;
                        if (rec.code == CST_CSTRING) c.data.push_back(0);
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_CE_CAST: {
                        if (rec.vals.size() < 3) { e = "CST_CE_CAST malformed"; return false; }
                        AirConstant c;
                        c.kind = ValueKind::ConstExprCast;
                        c.opcode = static_cast<uint32_t>(rec.vals[0]);
                        // rec.vals[1] = src_type_id, rec.vals[2] = src_val_id
                        c.elems.push_back(static_cast<uint32_t>(rec.vals[2]));
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_CE_BINOP: {
                        if (rec.vals.size() < 3) { e = "CST_CE_BINOP malformed"; return false; }
                        AirConstant c;
                        c.kind = ValueKind::ConstExprBinOp;
                        c.opcode = static_cast<uint32_t>(rec.vals[0]);
                        c.elems.push_back(static_cast<uint32_t>(rec.vals[1]));
                        c.elems.push_back(static_cast<uint32_t>(rec.vals[2]));
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_CE_GEP_OLD:
                    case CST_CE_INBOUNDS_GEP:
                    case CST_CE_GEP: {
                        AirConstant c;
                        c.kind = ValueKind::ConstExprGep;
                        c.gep_inbounds = (rec.code == CST_CE_INBOUNDS_GEP);
                        size_t idx = 0;
                        if (rec.code == CST_CE_GEP && !rec.vals.empty()) {
                            c.gep_inbounds = (rec.vals[0] & 1u) != 0;
                            idx = 1;
                        }
                        // Odd number of remaining operands => first operand is explicit source elem type.
                        if (((rec.vals.size() - idx) & 1u) == 1u && idx < rec.vals.size()) {
                            c.gep_src_type = static_cast<uint32_t>(rec.vals[idx++]);
                        }
                        // Remaining pairs: (op_type_id, op_val_id)
                        while (idx + 1 < rec.vals.size()) {
                            c.elems.push_back(static_cast<uint32_t>(rec.vals[idx + 1]));
                            idx += 2;
                        }
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_INLINEASM_OLD:
                    case CST_INLINEASM_OLD2:
                    case CST_INLINEASM_OLD3:
                    case CST_INLINEASM: {
                        // CST_INLINEASM_OLD/OLD2/OLD3: [flags, asm_len, asm_chars..., constr_len, constr_chars...]
                        // CST_INLINEASM (30):          [fnty, flags, asm_len, asm_chars..., constr_len, constr_chars...]
                        const bool has_fnty = (rec.code == CST_INLINEASM);
                        const size_t min_vals = has_fnty ? 4u : 3u;
                        if (rec.vals.size() < min_vals) {
                            e = "CST_INLINEASM malformed";
                            return false;
                        }
                        size_t idx = 0;
                        uint32_t explicit_fnty = UINT32_MAX;
                        if (has_fnty) {
                            const uint64_t fnty = rec.vals[idx++];
                            if (fnty >= declared_type_count_) {
                                e = "CST_INLINEASM invalid function type ID";
                                return false;
                            }
                            explicit_fnty = static_cast<uint32_t>(fnty);
                        }
                        const uint64_t flags = rec.vals[idx++];
                        const uint64_t asm_len = rec.vals[idx++];
                        if (asm_len > rec.vals.size() - idx) {
                            e = "CST_INLINEASM asm string out of bounds";
                            return false;
                        }
                        AirConstant c;
                        c.kind = ValueKind::ConstInlineAsm;
                        c.int_val = flags;
                        c.opcode = explicit_fnty;
                        c.has_explicit_fnty = has_fnty;
                        c.inline_asm.reserve(static_cast<size_t>(asm_len));
                        for (uint64_t i = 0; i < asm_len; ++i) {
                            c.inline_asm.push_back(static_cast<char>(rec.vals[idx++] & 0xFFu));
                        }
                        if (idx >= rec.vals.size()) {
                            e = "CST_INLINEASM missing constraint string length";
                            return false;
                        }
                        const uint64_t constr_len = rec.vals[idx++];
                        if (constr_len > rec.vals.size() - idx) {
                            e = "CST_INLINEASM constraint string out of bounds";
                            return false;
                        }
                        c.inline_asm_constraints.reserve(static_cast<size_t>(constr_len));
                        for (uint64_t i = 0; i < constr_len; ++i) {
                            c.inline_asm_constraints.push_back(static_cast<char>(rec.vals[idx++] & 0xFFu));
                        }
                        push_const(std::move(c));
                        return true;
                    }
                    default: {
                        // Preserve value table numbering even for rare const exprs; lowering will flag if used.
                        AirConstant c;
                        c.kind = ValueKind::Invalid;
                        c.opcode = rec.code;
                        push_const(std::move(c));
                        return true;
                    }
                }
            },
            err);
    }

bool BitcodeParser::parse_metadata_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        std::string pending_md_name;
        return walk_block(
            BLK_METADATA, abbrev_w, end_pos,
            [&](uint32_t, unsigned, size_t, std::string &) { return true; },
            [&](const Record &rec, std::string &e) {
                switch (rec.code) {
                    case MD_STRINGS: {
                        if (rec.vals.size() < 2 || !rec.blob_ptr) {
                            e = "MD_STRINGS missing count/offset/blob";
                            return false;
                        }
                        const uint64_t num_strings = rec.vals[0];
                        const uint64_t str_data_off = rec.vals[1];
                        if (str_data_off > rec.blob_len) {
                            e = "MD_STRINGS offset exceeds blob length";
                            return false;
                        }
                        BitReader lbr(rec.blob_ptr, static_cast<size_t>(str_data_off));
                        size_t cur_off = static_cast<size_t>(str_data_off);
                        for (uint64_t i = 0; i < num_strings; ++i) {
                            uint64_t slen = 0;
                            if (!lbr.read_vbr(6, slen)) {
                                e = "MD_STRINGS truncated length VBR6";
                                return false;
                            }
                            if (slen > rec.blob_len - cur_off) {
                                e = "MD_STRINGS string length exceeds blob";
                                return false;
                            }
                            AirMetadata md;
                            md.kind = MdKind::String;
                            md.str.assign(reinterpret_cast<const char *>(rec.blob_ptr + cur_off),
                                          static_cast<size_t>(slen));
                            mod_.metadata.push_back(std::move(md));
                            cur_off += static_cast<size_t>(slen);
                        }
                        return true;
                    }
                    case MD_STRING_OLD: {
                        AirMetadata md;
                        md.kind = MdKind::String;
                        md.str = vals_to_string(rec.vals);
                        mod_.metadata.push_back(std::move(md));
                        return true;
                    }
                    case MD_VALUE: {
                        if (rec.vals.size() < 2) { e = "MD_VALUE malformed"; return false; }
                        AirMetadata md;
                        md.kind = MdKind::Value;
                        md.val_type_id = static_cast<uint32_t>(rec.vals[0]);
                        md.val_id = static_cast<uint32_t>(rec.vals[1]);
                        mod_.metadata.push_back(std::move(md));
                        return true;
                    }
                    case MD_NODE:
                    case MD_DISTINCT_NODE: {
                        AirMetadata md;
                        md.kind = MdKind::Node;
                        md.is_distinct = (rec.code == MD_DISTINCT_NODE);
                        for (uint64_t v : rec.vals) md.operands.push_back(static_cast<uint32_t>(v));
                        mod_.metadata.push_back(std::move(md));
                        return true;
                    }
                    case MD_OLD_NODE:
                    case MD_OLD_FN_NODE: {
                        // LLVM 3.x (Metal 1.x/2.0 e.g. libSDL3.dylib) metadata nodes store
                        // pairs of (type_id, value_id): Metadata type -> 0-based MD slot (+1),
                        // Void type -> null (0), other IR types -> inline ValueAsMetadata.
                        if ((rec.vals.size() & 1u) != 0u) {
                            e = "MD_OLD_NODE odd operand count";
                            return false;
                        }
                        AirMetadata md;
                        md.kind = MdKind::Node;
                        const uint32_t node_idx = static_cast<uint32_t>(mod_.metadata.size());
                        md.operands.reserve(rec.vals.size() / 2u);
                        for (size_t i = 0; i + 1 < rec.vals.size(); i += 2) {
                            const uint64_t raw_tid = rec.vals[i];
                            const uint64_t raw_vid = rec.vals[i + 1];
                            if (raw_tid >= declared_type_count_) {
                                e = "MD_OLD_NODE invalid type ID";
                                return false;
                            }
                            const uint32_t tid = static_cast<uint32_t>(raw_tid);
                            const uint32_t vid = static_cast<uint32_t>(raw_vid);
                            const TypeKind tk = mod_.types[tid].kind;
                            if (tk == TypeKind::Void) {
                                md.operands.push_back(0u);
                            } else if (tk == TypeKind::Metadata) {
                                md.operands.push_back(vid + 1u);
                            } else {
                                const uint32_t slot = static_cast<uint32_t>(md.operands.size());
                                md.operands.push_back(0u);
                                pending_old_md_values_.push_back({node_idx, slot, tid, vid});
                            }
                        }
                        mod_.metadata.push_back(std::move(md));
                        return true;
                    }
                    case MD_NAME:
                        pending_md_name = vals_to_string(rec.vals);
                        return true;
                    case MD_NAMED_NODE: {
                        std::vector<uint32_t> nodes;
                        for (uint64_t v : rec.vals) {
                            // Named metadata operands are 0-based indices into metadata list (excluding slot 0).
                            nodes.push_back(static_cast<uint32_t>(v) + 1u);
                        }
                        mod_.named_metadata[pending_md_name] = std::move(nodes);
                        pending_md_name.clear();
                        return true;
                    }
                    case MD_KIND:
                    case MD_ATTACHMENT:
                    case MD_GLOBAL_DECL_ATTACHMENT:
                    case MD_INDEX_OFFSET:
                    case MD_INDEX:
                        return true;
                    default:
                        // Other debug-info metadata records (DILocation, etc.) still occupy a metadata slot!
                        mod_.metadata.push_back(AirMetadata{});
                        return true;
                }
            },
            err);
    }

bool BitcodeParser::parse_value_symtab_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        return walk_block(
            BLK_VALUE_SYMTAB, abbrev_w, end_pos,
            [&](uint32_t, unsigned, size_t, std::string &) { return true; },
            [&](const Record &rec, std::string &) {
                uint32_t vid = 0;
                size_t name_start = 0;
                if (rec.code == VST_ENTRY) {
                    if (rec.vals.size() < 2) return true;
                    vid = static_cast<uint32_t>(rec.vals[0]);
                    name_start = 1;
                } else if (rec.code == VST_FNENTRY) {
                    // LLVM bitcode v1 FNENTRY: [valueid, func_bitcode_offset, namechar x N]
                    if (rec.vals.size() < 3) return true;
                    vid = static_cast<uint32_t>(rec.vals[0]);
                    name_start = 2;
                } else {
                    return true;
                }
                if (vid >= mod_.values.size()) return true;
                std::string name;
                name.reserve(rec.vals.size() - name_start);
                for (size_t i = name_start; i < rec.vals.size(); ++i) {
                    name.push_back(static_cast<char>(rec.vals[i] & 0xFFu));
                }
                const AirValueRef &ref = mod_.values[vid];
                if (ref.kind == ValueKind::Function && ref.index < mod_.functions.size()) {
                    if (mod_.functions[ref.index].name.empty()) {
                        mod_.functions[ref.index].name = std::move(name);
                    }
                } else if (ref.kind == ValueKind::GlobalVar && ref.index < mod_.globals.size()) {
                    if (mod_.globals[ref.index].name.empty()) {
                        mod_.globals[ref.index].name = std::move(name);
                    }
                }
                return true;
            },
            err);
    }

bool BitcodeParser::parse_module_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        return walk_block(
            BLK_MODULE, abbrev_w, end_pos,
            [&](uint32_t sid, unsigned saw, size_t sub_end, std::string &e) {
                switch (sid) {
                    case BLK_BLOCKINFO:
                        return parse_blockinfo_block(saw, sub_end, e);
                    case BLK_TYPE_NEW:
                        return parse_type_block(saw, sub_end, e);
                    case BLK_CONSTANTS:
                        return parse_constants_block(saw, sub_end, nullptr, e);
                    case BLK_VALUE_SYMTAB:
                        return parse_value_symtab_block(saw, sub_end, e);
                    case BLK_METADATA:
                        return parse_metadata_block(saw, sub_end, e);
                    case BLK_FUNCTION:
                        return parse_function_block(saw, sub_end, e);
                    default:
                        // PARAMATTR, PARAMATTR_GROUP, METADATA_ATTACHMENT, USELIST
                        return true;
                }
            },
            [&](const Record &rec, std::string &e) {
                switch (rec.code) {
                    case MOD_VERSION:
                        if (!rec.vals.empty()) mod_version_ = static_cast<uint32_t>(rec.vals[0]);
                        return true;
                    case MOD_TRIPLE:
                        mod_.target_triple = vals_to_string(rec.vals);
                        return true;
                    case MOD_DATALAYOUT:
                        mod_.data_layout = vals_to_string(rec.vals);
                        return true;
                    case MOD_SOURCE_FILENAME:
                        mod_.source_filename = vals_to_string(rec.vals);
                        return true;
                    case MOD_SECTIONNAME:
                        mod_.sections.push_back(vals_to_string(rec.vals));
                        return true;
                    case MOD_GLOBALVAR: {
                        size_t idx = 0;
                        std::string name;
                        if (mod_version_ >= 2) {
                            if (rec.vals.size() < 4) { e = "GLOBALVAR v2 malformed"; return false; }
                            name = strtab_slice(rec.vals[0], rec.vals[1]);
                            idx = 2;
                        } else if (rec.vals.size() < 2) {
                            e = "GLOBALVAR v1 malformed"; return false;
                        }
                        const uint64_t raw_tid64 = rec.vals[idx++];
                        if (raw_tid64 >= declared_type_count_) {
                            e = "GLOBALVAR invalid type ID";
                            return false;
                        }
                        const uint32_t raw_tid = static_cast<uint32_t>(raw_tid64);
                        const uint64_t flags = rec.vals[idx++];
                        const bool is_const = (flags & 1u) != 0;
                        const bool explicit_type = (flags & 2u) != 0;
                        const uint32_t addr_space = static_cast<uint32_t>(flags >> 2);
                        const uint32_t init_id = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;
                        (void)(idx < rec.vals.size() ? rec.vals[idx++] : 0); // linkage
                        const uint32_t align_enc = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;
                        const uint32_t sec_idx = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;

                        uint32_t val_tid = raw_tid;
                        uint32_t ptr_tid = raw_tid;
                        if (explicit_type) {
                            val_tid = raw_tid;
                            ptr_tid = ensure_pointer_type(val_tid, addr_space);
                        } else if (mod_.types[raw_tid].kind == TypeKind::Pointer) {
                            val_tid = mod_.types[raw_tid].elem_type;
                            ptr_tid = raw_tid;
                        }

                        AirGlobalVar gv;
                        gv.name = std::move(name);
                        gv.value_id = static_cast<uint32_t>(mod_.values.size());
                        gv.ptr_type_id = ptr_tid;
                        gv.value_type_id = val_tid;
                        gv.addr_space = addr_space;
                        gv.is_const = is_const;
                        gv.init_val_id = init_id;
                        gv.alignment = align_enc ? (1u << (align_enc - 1u)) : 0;
                        if (sec_idx > 0 && sec_idx <= mod_.sections.size()) {
                            gv.section = mod_.sections[sec_idx - 1];
                        }
                        const uint32_t gidx = static_cast<uint32_t>(mod_.globals.size());
                        mod_.globals.push_back(std::move(gv));
                        mod_.values.push_back({ValueKind::GlobalVar, ptr_tid, gidx});
                        return true;
                    }
                    case MOD_FUNCTION: {
                        size_t idx = 0;
                        std::string name;
                        if (mod_version_ >= 2) {
                            if (rec.vals.size() < 5) { e = "FUNCTION v2 malformed"; return false; }
                            name = strtab_slice(rec.vals[0], rec.vals[1]);
                            idx = 2;
                        } else if (rec.vals.size() < 3) {
                            e = "FUNCTION v1 malformed"; return false;
                        }
                        const uint64_t raw_tid64 = rec.vals[idx++];
                        if (raw_tid64 >= declared_type_count_) {
                            e = "FUNCTION invalid type ID";
                            return false;
                        }
                        const uint32_t raw_tid = static_cast<uint32_t>(raw_tid64);
                        (void)(idx < rec.vals.size() ? rec.vals[idx++] : 0); // cc
                        const bool is_proto = (idx < rec.vals.size()) && (rec.vals[idx++] != 0);
                        (void)(idx < rec.vals.size() ? rec.vals[idx++] : 0); // linkage
                        (void)(idx < rec.vals.size() ? rec.vals[idx++] : 0); // paramattr
                        (void)(idx < rec.vals.size() ? rec.vals[idx++] : 0); // align
                        const uint32_t sec_idx = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;

                        uint32_t fn_tid = raw_tid;
                        uint32_t ptr_tid = raw_tid;
                        if (mod_.types[raw_tid].kind == TypeKind::Pointer) {
                            fn_tid = mod_.types[raw_tid].elem_type;
                            ptr_tid = raw_tid;
                        } else {
                            ptr_tid = ensure_pointer_type(fn_tid, 0);
                        }

                        AirFunction fn;
                        fn.name = std::move(name);
                        fn.value_id = static_cast<uint32_t>(mod_.values.size());
                        fn.func_type_id = fn_tid;
                        fn.ptr_type_id = ptr_tid;
                        fn.is_declaration = is_proto;
                        if (sec_idx > 0 && sec_idx <= mod_.sections.size()) {
                            fn.section = mod_.sections[sec_idx - 1];
                        }
                        const uint32_t fidx = static_cast<uint32_t>(mod_.functions.size());
                        mod_.functions.push_back(std::move(fn));
                        mod_.values.push_back({ValueKind::Function, ptr_tid, fidx});
                        return true;
                    }
                    default:
                        return true;
                }
            },
            err);
    }

} // namespace detail
} // namespace gm::air
