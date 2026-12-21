// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#pragma once

// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "../gm_bitcode_reader.h"
#include "gm_air_metadata.h"
#include "gm_mtlb_parser.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace gm::air {

namespace detail {

// Standard LLVM Bitstream / Bitcode block & record IDs.
enum BlockId : uint32_t {
    BLK_BLOCKINFO = 0,
    BLK_MODULE = 8,
    BLK_PARAMATTR = 9,
    BLK_PARAMATTR_GROUP = 10,
    BLK_CONSTANTS = 11,
    BLK_FUNCTION = 12,
    BLK_IDENTIFICATION = 13,
    BLK_VALUE_SYMTAB = 14,
    BLK_METADATA = 15,
    BLK_METADATA_ATTACHMENT = 16,
    BLK_TYPE_NEW = 17,
    BLK_USELIST = 18,
    BLK_STRTAB = 23,
    BLK_SYMTAB = 25,
};

enum TypeCode : uint32_t {
    TYPE_NUMENTRY = 1,
    TYPE_VOID = 2,
    TYPE_FLOAT = 3,
    TYPE_DOUBLE = 4,
    TYPE_LABEL = 5,
    TYPE_OPAQUE = 6,
    TYPE_INTEGER = 7,
    TYPE_POINTER = 8,
    TYPE_FUNCTION_OLD = 9,
    TYPE_HALF = 10,
    TYPE_ARRAY = 11,
    TYPE_VECTOR = 12,
    TYPE_METADATA = 16,
    TYPE_STRUCT_ANON = 18,
    TYPE_STRUCT_NAME = 19,
    TYPE_STRUCT_NAMED = 20,
    TYPE_FUNCTION = 21,
    TYPE_TOKEN = 22,
    TYPE_BFLOAT = 23,
    TYPE_OPAQUE_POINTER = 25,
};

enum ModuleCode : uint32_t {
    MOD_VERSION = 1,
    MOD_TRIPLE = 2,
    MOD_DATALAYOUT = 3,
    MOD_SECTIONNAME = 5,
    MOD_GLOBALVAR = 7,
    MOD_FUNCTION = 8,
    MOD_ALIAS_OLD = 9,
    MOD_SOURCE_FILENAME = 16,
};

enum ConstantsCode : uint32_t {
    CST_SETTYPE = 1,
    CST_NULL = 2,
    CST_UNDEF = 3,
    CST_INTEGER = 4,
    CST_WIDE_INTEGER = 5,
    CST_FLOAT = 6,
    CST_AGGREGATE = 7,
    CST_STRING = 8,
    CST_CSTRING = 9,
    CST_CE_BINOP = 10,
    CST_CE_CAST = 11,
    CST_CE_GEP_OLD = 12,
    CST_CE_SELECT = 13,
    CST_CE_EXTRACTELT = 14,
    CST_CE_INSERTELT = 15,
    CST_CE_SHUFFLEVEC = 16,
    CST_CE_CMP = 17,
    CST_INLINEASM_OLD = 18,
    CST_CE_INBOUNDS_GEP = 20,
    CST_DATA = 22,
    CST_INLINEASM_OLD2 = 23,
    CST_CE_GEP_WITH_INRANGE_INDEX_OLD = 24,
    CST_CE_UNOP = 25,
    CST_POISON = 26,
    CST_CE_GEP = 27,
    CST_INLINEASM_OLD3 = 28,
    CST_INLINEASM = 30,
};

enum FunctionCode : uint32_t {
    FN_DECLAREBLOCKS = 1,
    FN_INST_BINOP = 2,
    FN_INST_CAST = 3,
    FN_INST_GEP_OLD = 4,
    FN_INST_SELECT = 5,
    FN_INST_EXTRACTELT = 6,
    FN_INST_INSERTELT = 7,
    FN_INST_SHUFFLEVEC = 8,
    FN_INST_CMP = 9,
    FN_INST_RET = 10,
    FN_INST_BR = 11,
    FN_INST_SWITCH = 12,
    FN_INST_UNREACHABLE = 15,
    FN_INST_PHI = 16,
    FN_INST_ALLOCA = 19,
    FN_INST_LOAD = 20,
    FN_INST_EXTRACTVAL = 26,
    FN_INST_INSERTVAL = 27,
    FN_INST_CMP2 = 28,
    FN_INST_VSELECT = 29,
    FN_INST_INBOUNDS_GEP_OLD = 30,
    FN_INST_CALL = 34,
    FN_INST_FENCE = 36,
    FN_INST_CMPXCHG_OLD = 37,
    FN_INST_ATOMICRMW_OLD = 38,
    FN_INST_LOADATOMIC = 41,
    FN_INST_STOREATOMIC = 42,
    FN_INST_GEP = 43,
    FN_INST_STORE = 44,
    FN_INST_CMPXCHG = 46,
    FN_INST_UNOP = 56,
    FN_INST_FREEZE = 58,
    FN_INST_ATOMICRMW = 59,
};

enum MetadataCode : uint32_t {
    MD_STRING_OLD = 1,
    MD_VALUE = 2,
    MD_NODE = 3,
    MD_NAME = 4,
    MD_DISTINCT_NODE = 5,
    MD_KIND = 6,
    MD_OLD_NODE = 8,
    MD_OLD_FN_NODE = 9,
    MD_NAMED_NODE = 10,
    MD_ATTACHMENT = 11,
    MD_STRINGS = 35,
    MD_GLOBAL_DECL_ATTACHMENT = 36,
    MD_INDEX_OFFSET = 38,
    MD_INDEX = 39,
};

enum ValueSymtabCode : uint32_t {
    VST_ENTRY = 1,
    VST_BBENTRY = 2,
    VST_FNENTRY = 3,
    VST_COMBINED_ENTRY = 5,
};

inline int64_t decode_svbr(uint64_t v) {
    if (v & 1u) {
        const uint64_t mag = v >> 1;
        if (mag == 0) return std::numeric_limits<int64_t>::min();
        return -static_cast<int64_t>(mag);
    }
    return static_cast<int64_t>(v >> 1);
}

struct AbbrevOp {
    enum Kind : uint8_t { Literal, Fixed, Vbr, Array, Char6, Blob } kind = Literal;
    uint64_t val = 0;
};

struct AbbrevDef {
    std::vector<AbbrevOp> ops;
};

struct Record {
    uint32_t code = 0;
    std::vector<uint64_t> vals;
    const uint8_t *blob_ptr = nullptr;
    size_t blob_len = 0;
};

class BitReader {
public:
    BitReader(const uint8_t *data, size_t size)
        : data_(data), size_(size), bitpos_(0), nbits_(size * 8) {}

    size_t bitpos() const { return bitpos_; }
    size_t nbits() const { return nbits_; }
    void seek_bits(size_t pos) { bitpos_ = pos; }

    bool read(unsigned n, uint64_t &out) {
        if (n > 64 || nbits_ - bitpos_ < n) return false;
        if (n == 0) { out = 0; return true; }
        uint64_t val = 0;
        unsigned shift = 0;
        while (n > 0) {
            const size_t byte_idx = bitpos_ >> 3;
            const unsigned bit_off = static_cast<unsigned>(bitpos_ & 7);
            const unsigned avail = 8 - bit_off;
            const unsigned take = std::min(n, avail);
            const uint64_t chunk = (static_cast<uint64_t>(data_[byte_idx]) >> bit_off) &
                                   ((uint64_t(1) << take) - 1u);
            val |= (chunk << shift);
            bitpos_ += take;
            shift += take;
            n -= take;
        }
        out = val;
        return true;
    }

    bool read_vbr(unsigned width, uint64_t &out) {
        if (width < 2 || width > 32) return false;
        uint64_t res = 0;
        unsigned shift = 0;
        const uint64_t mask = (uint64_t(1) << (width - 1)) - 1u;
        const uint64_t cont = uint64_t(1) << (width - 1);
        for (int iter = 0; iter < 16; ++iter) {
            uint64_t piece = 0;
            if (!read(width, piece)) return false;
            if (shift < 64) {
                res |= (piece & mask) << shift;
            }
            if ((piece & cont) == 0) {
                out = res;
                return true;
            }
            shift += (width - 1);
        }
        return false;
    }

    bool align32() {
        const size_t rem = bitpos_ & 31u;
        if (rem) {
            if (nbits_ - bitpos_ < 32u - rem) return false;
            bitpos_ += (32u - rem);
        }
        return true;
    }

    bool read_char6(uint64_t &out) {
        uint64_t v = 0;
        if (!read(6, v)) return false;
        if (v < 26) out = static_cast<uint64_t>('a' + v);
        else if (v < 52) out = static_cast<uint64_t>('A' + (v - 26));
        else if (v < 62) out = static_cast<uint64_t>('0' + (v - 52));
        else out = (v == 62) ? static_cast<uint64_t>('.') : static_cast<uint64_t>('_');
        return true;
    }

    bool read_blob(size_t len, const uint8_t *&ptr) {
        if (!align32()) return false;
        const size_t byte_off = bitpos_ >> 3;
        if (len > size_ - byte_off) return false;
        ptr = data_ + byte_off;
        bitpos_ += len * 8;
        return align32();
    }

private:
    const uint8_t *data_;
    size_t size_;
    size_t bitpos_;
    size_t nbits_;
};

class BitcodeParser {
public:
    BitcodeParser(const uint8_t *data, size_t size, AirModule &mod)
        : br_(data, size), mod_(mod) {}

    bool run(std::string &err);

private:
    struct PendingOldMdValue {
        uint32_t node_md_idx;
        uint32_t op_slot;
        uint32_t val_type_id;
        uint32_t val_id;
    };
    BitReader br_;
    AirModule &mod_;
    std::unordered_map<uint32_t, std::vector<AbbrevDef>> blockinfo_abbrevs_;
    std::vector<PendingOldMdValue> pending_old_md_values_;
    uint32_t mod_version_ = 0;
    size_t declared_type_count_ = 0;
    size_t next_fn_body_idx_ = 0;

    bool parse_abbrev_def(AbbrevDef &def, std::string &err);

    bool read_abbrev_scalar(const AbbrevOp &op, uint64_t &out);

    bool read_abbrev_record(const AbbrevDef &def, Record &rec, std::string &err);

    bool read_unabbrev_record(Record &rec, std::string &err);

    template <typename SubblockFn, typename RecordFn>
    bool walk_block(uint32_t bid, unsigned abbrev_w, size_t end_pos,
                    SubblockFn &&on_subblock, RecordFn &&on_record, std::string &err) {
        std::vector<AbbrevDef> local_abbrevs;
        auto it = blockinfo_abbrevs_.find(bid);
        if (it != blockinfo_abbrevs_.end()) local_abbrevs = it->second;

        Record rec;
        while (br_.bitpos() < end_pos) {
            uint64_t aid = 0;
            if (!br_.read(abbrev_w, aid)) { err = "truncated abbrev ID"; return false; }
            if (aid == 0) {
                if (!br_.align32()) { err = "END_BLOCK align failed"; return false; }
                return true;
            } else if (aid == 1) {
                uint64_t sid = 0, saw = 0, slen = 0;
                if (!br_.read_vbr(8, sid) || !br_.read_vbr(4, saw) || !br_.align32() || !br_.read(32, slen)) {
                    err = "truncated nested subblock header";
                    return false;
                }
                const size_t sub_end = br_.bitpos() + static_cast<size_t>(slen) * 32u;
                if (sub_end > end_pos) {
                    err = "nested subblock overflows parent block";
                    return false;
                }
                if (!on_subblock(static_cast<uint32_t>(sid), static_cast<unsigned>(saw), sub_end, err)) {
                    return false;
                }
                br_.seek_bits(sub_end);
            } else if (aid == 2) {
                AbbrevDef def;
                if (!parse_abbrev_def(def, err)) return false;
                if (bid == BLK_BLOCKINFO) {
                    // Caller handles BLOCKINFO separately
                    local_abbrevs.push_back(std::move(def));
                } else {
                    local_abbrevs.push_back(std::move(def));
                }
            } else if (aid == 3) {
                if (!read_unabbrev_record(rec, err)) return false;
                if (!on_record(rec, err)) return false;
            } else {
                const size_t idx = static_cast<size_t>(aid - 4);
                if (idx >= local_abbrevs.size()) {
                    err = "out-of-range abbrev ID";
                    return false;
                }
                if (!read_abbrev_record(local_abbrevs[idx], rec, err)) return false;
                if (!on_record(rec, err)) return false;
            }
        }
        return true;
    }

    bool parse_blockinfo_block(unsigned abbrev_w, size_t end_pos, std::string &err);

    bool parse_strtab_block(unsigned abbrev_w, size_t end_pos, std::string &err);

    static std::string vals_to_string(const std::vector<uint64_t> &vals) {
        std::string s;
        s.reserve(vals.size());
        for (uint64_t v : vals) s.push_back(static_cast<char>(v & 0xFFu));
        return s;
    }

    std::string strtab_slice(uint64_t off, uint64_t len) const {
        if (off > mod_.strtab.size() || len > mod_.strtab.size() - off) return {};
        return mod_.strtab.substr(static_cast<size_t>(off), static_cast<size_t>(len));
    }

    uint32_t ensure_pointer_type(uint32_t pointee_tid, uint32_t addr_space) {
        for (uint32_t i = 0; i < mod_.types.size(); ++i) {
            if (mod_.types[i].kind == TypeKind::Pointer &&
                !mod_.types[i].is_opaque_ptr &&
                mod_.types[i].elem_type == pointee_tid &&
                mod_.types[i].addr_space == addr_space) {
                return i;
            }
        }
        AirType pt;
        pt.kind = TypeKind::Pointer;
        pt.elem_type = pointee_tid;
        pt.addr_space = addr_space;
        const uint32_t id = static_cast<uint32_t>(mod_.types.size());
        mod_.types.push_back(std::move(pt));
        return id;
    }

    static AirType make_type(TypeKind kind, uint32_t bit_width = 0) {
        AirType t;
        t.kind = kind;
        t.bit_width = bit_width;
        return t;
    }

    bool parse_type_block(unsigned abbrev_w, size_t end_pos, std::string &err);

    bool parse_constants_block(unsigned abbrev_w, size_t end_pos, AirFunction *fn, std::string &err);

    bool parse_metadata_block(unsigned abbrev_w, size_t end_pos, std::string &err);

    uint32_t resolve_rel_val(uint32_t cur_vid, uint64_t raw_op, bool &is_fwd) {
        const uint32_t vid = static_cast<uint32_t>(cur_vid - static_cast<uint32_t>(raw_op));
        is_fwd = (raw_op == 0 || vid >= cur_vid);
        return vid;
    }

    uint32_t get_value_type(const AirFunction &fn, uint32_t val_id) const {
        const AirValueRef *ref = mod_.lookup_value(&fn, val_id);
        return ref ? ref->type_id : 0;
    }

    bool parse_function_block(unsigned abbrev_w, size_t end_pos, std::string &err);

    bool parse_value_symtab_block(unsigned abbrev_w, size_t end_pos, std::string &err);

    bool parse_module_block(unsigned abbrev_w, size_t end_pos, std::string &err);
};

} // namespace detail
} // namespace gm::air
