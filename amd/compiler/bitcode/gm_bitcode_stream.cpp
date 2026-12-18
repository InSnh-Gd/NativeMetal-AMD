// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_bitcode_internal.h"

namespace gm::air {
namespace detail {

bool BitcodeParser::run(std::string &err) {
        uint64_t magic = 0;
        if (!br_.read(32, magic) || magic != 0xdec04342u) {
            err = "invalid LLVM bitstream magic";
            return false;
        }

        // Pass 1: locate STRTAB_BLOCK(23) at top-level so module global/function names resolve immediately.
        const size_t start_pos = br_.bitpos();
        while (br_.nbits() - br_.bitpos() >= 32) {
            uint64_t aid = 0;
            if (!br_.read(2, aid)) break;
            if (aid != 1) break; // ENTER_SUBBLOCK
            uint64_t sid = 0, saw = 0, slen = 0;
            if (!br_.read_vbr(8, sid) || !br_.read_vbr(4, saw) || !br_.align32() || !br_.read(32, slen)) {
                err = "truncated top-level subblock header";
                return false;
            }
            const size_t end_pos = br_.bitpos() + static_cast<size_t>(slen) * 32u;
            if (end_pos > br_.nbits()) {
                err = "top-level subblock exceeds bitstream size";
                return false;
            }
            if (sid == BLK_STRTAB) {
                if (!parse_strtab_block(static_cast<unsigned>(saw), end_pos, err)) return false;
            }
            br_.seek_bits(end_pos);
        }

        // Pass 2: parse top-level blocks in order (IDENTIFICATION, MODULE, etc.).
        br_.seek_bits(start_pos);
        // Reserve metadata slot 0 as null.
        mod_.metadata.clear();
        mod_.metadata.push_back(AirMetadata{});

        while (br_.nbits() - br_.bitpos() >= 32) {
            uint64_t aid = 0;
            if (!br_.read(2, aid)) break;
            if (aid != 1) break;
            uint64_t sid = 0, saw = 0, slen = 0;
            if (!br_.read_vbr(8, sid) || !br_.read_vbr(4, saw) || !br_.align32() || !br_.read(32, slen)) {
                err = "truncated subblock header";
                return false;
            }
            const size_t end_pos = br_.bitpos() + static_cast<size_t>(slen) * 32u;
            if (end_pos > br_.nbits()) {
                err = "subblock exceeds bitstream size";
                return false;
            }
            if (sid == BLK_MODULE) {
                if (!parse_module_block(static_cast<unsigned>(saw), end_pos, err)) return false;
            } else {
                br_.seek_bits(end_pos);
            }
        }

        // Materialize deferred ValueAsMetadata operands from LLVM 3.x MD_OLD_NODE records
        // after all metadata blocks have finished so 0-based MD indices stay exact.
        for (const auto &pv : pending_old_md_values_) {
            if (pv.node_md_idx < mod_.metadata.size() &&
                pv.op_slot < mod_.metadata[pv.node_md_idx].operands.size()) {
                AirMetadata val_md;
                val_md.kind = MdKind::Value;
                val_md.val_type_id = pv.val_type_id;
                val_md.val_id = pv.val_id;
                const uint32_t synthetic_id = static_cast<uint32_t>(mod_.metadata.size());
                mod_.metadata.push_back(std::move(val_md));
                mod_.metadata[pv.node_md_idx].operands[pv.op_slot] = synthetic_id;
            }
        }
        pending_old_md_values_.clear();

        return true;
    }

bool BitcodeParser::parse_abbrev_def(AbbrevDef &def, std::string &err) {
        uint64_t num_ops = 0;
        if (!br_.read_vbr(5, num_ops) || num_ops > 1024) {
            err = "invalid abbrev op count";
            return false;
        }
        def.ops.reserve(static_cast<size_t>(num_ops));
        for (uint64_t i = 0; i < num_ops; ++i) {
            uint64_t is_lit = 0;
            if (!br_.read(1, is_lit)) { err = "truncated abbrev op"; return false; }
            if (is_lit) {
                uint64_t v = 0;
                if (!br_.read_vbr(8, v)) { err = "truncated abbrev literal"; return false; }
                def.ops.push_back({AbbrevOp::Literal, v});
            } else {
                uint64_t enc = 0;
                if (!br_.read(3, enc)) { err = "truncated abbrev encoding"; return false; }
                if (enc == 1 || enc == 2) {
                    uint64_t data = 0;
                    if (!br_.read_vbr(5, data)) { err = "truncated abbrev width"; return false; }
                    def.ops.push_back({enc == 1 ? AbbrevOp::Fixed : AbbrevOp::Vbr, data});
                } else if (enc == 3) {
                    def.ops.push_back({AbbrevOp::Array, 0});
                } else if (enc == 4) {
                    def.ops.push_back({AbbrevOp::Char6, 0});
                } else if (enc == 5) {
                    def.ops.push_back({AbbrevOp::Blob, 0});
                } else {
                    err = "unknown abbrev operand encoding";
                    return false;
                }
            }
        }
        return true;
    }

bool BitcodeParser::read_abbrev_scalar(const AbbrevOp &op, uint64_t &out) {
        switch (op.kind) {
            case AbbrevOp::Literal: out = op.val; return true;
            case AbbrevOp::Fixed:   return br_.read(static_cast<unsigned>(op.val), out);
            case AbbrevOp::Vbr:     return br_.read_vbr(static_cast<unsigned>(op.val), out);
            case AbbrevOp::Char6:   return br_.read_char6(out);
            default:                return false;
        }
    }

bool BitcodeParser::read_abbrev_record(const AbbrevDef &def, Record &rec, std::string &err) {
        rec.vals.clear();
        rec.blob_ptr = nullptr;
        rec.blob_len = 0;
        bool got_code = false;
        for (size_t i = 0; i < def.ops.size();) {
            const AbbrevOp &op = def.ops[i];
            if (op.kind == AbbrevOp::Array) {
                if (i + 1 >= def.ops.size()) { err = "malformed Array abbrev"; return false; }
                uint64_t n = 0;
                if (!br_.read_vbr(6, n)) { err = "truncated Array len"; return false; }
                const AbbrevOp &el = def.ops[i + 1];
                if (el.kind == AbbrevOp::Array || el.kind == AbbrevOp::Blob) {
                    err = "nested Array/Blob abbrev";
                    return false;
                }
                const size_t rem_bits = (br_.bitpos() < br_.nbits()) ? (br_.nbits() - br_.bitpos()) : 0u;
                if (el.kind != AbbrevOp::Literal && n > rem_bits) {
                    err = "Array abbrev length exceeds remaining bitstream";
                    return false;
                }
                if (n > (1u << 20)) {
                    err = "Array abbrev length exceeds safety limit";
                    return false;
                }
                rec.vals.reserve(rec.vals.size() + static_cast<size_t>(n));
                for (uint64_t k = 0; k < n; ++k) {
                    uint64_t v = 0;
                    if (!read_abbrev_scalar(el, v)) { err = "truncated Array elem"; return false; }
                    if (!got_code) { rec.code = static_cast<uint32_t>(v); got_code = true; }
                    else rec.vals.push_back(v);
                }
                i += 2;
            } else if (op.kind == AbbrevOp::Blob) {
                uint64_t n = 0;
                if (!br_.read_vbr(6, n)) { err = "truncated Blob len"; return false; }
                if (!br_.read_blob(static_cast<size_t>(n), rec.blob_ptr)) {
                    err = "truncated Blob payload";
                    return false;
                }
                rec.blob_len = static_cast<size_t>(n);
                i += 1;
            } else {
                uint64_t v = 0;
                if (!read_abbrev_scalar(op, v)) { err = "truncated abbrev scalar"; return false; }
                if (!got_code) { rec.code = static_cast<uint32_t>(v); got_code = true; }
                else rec.vals.push_back(v);
                i += 1;
            }
        }
        return got_code;
    }

bool BitcodeParser::read_unabbrev_record(Record &rec, std::string &err) {
        uint64_t code = 0, nops = 0;
        if (!br_.read_vbr(6, code) || !br_.read_vbr(6, nops)) {
            err = "truncated unabbrev record";
            return false;
        }
        const size_t rem_bits = (br_.bitpos() < br_.nbits()) ? (br_.nbits() - br_.bitpos()) : 0u;
        if (nops > (1u << 20) || nops * 6u > rem_bits) {
            err = "unabbrev record operand count exceeds bitstream bounds";
            return false;
        }
        rec.code = static_cast<uint32_t>(code);
        rec.vals.resize(static_cast<size_t>(nops));
        rec.blob_ptr = nullptr;
        rec.blob_len = 0;
        for (uint64_t i = 0; i < nops; ++i) {
            if (!br_.read_vbr(6, rec.vals[static_cast<size_t>(i)])) {
                err = "truncated unabbrev operand";
                return false;
            }
        }
        return true;
    }

bool BitcodeParser::parse_blockinfo_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        uint32_t cur_bid = 0;
        Record rec;
        while (br_.bitpos() < end_pos) {
            uint64_t aid = 0;
            if (!br_.read(abbrev_w, aid)) { err = "truncated BLOCKINFO"; return false; }
            if (aid == 0) {
                if (!br_.align32()) return false;
                return true;
            } else if (aid == 2) {
                AbbrevDef def;
                if (!parse_abbrev_def(def, err)) return false;
                blockinfo_abbrevs_[cur_bid].push_back(std::move(def));
            } else if (aid == 3) {
                if (!read_unabbrev_record(rec, err)) return false;
                if (rec.code == 1 && !rec.vals.empty()) {
                    cur_bid = static_cast<uint32_t>(rec.vals[0]);
                }
            } else {
                err = "unexpected abbrev in BLOCKINFO";
                return false;
            }
        }
        return true;
    }

bool BitcodeParser::parse_strtab_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        return walk_block(
            BLK_STRTAB, abbrev_w, end_pos,
            [&](uint32_t, unsigned, size_t, std::string &) { return true; },
            [&](const Record &rec, std::string &) {
                if (rec.code == 1 && rec.blob_ptr) {
                    mod_.strtab.assign(reinterpret_cast<const char *>(rec.blob_ptr), rec.blob_len);
                }
                return true;
            },
            err);
    }

} // namespace detail
} // namespace gm::air
