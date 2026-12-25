// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet contributors
// Unit tests for zero-LLVM C++20 AIR frontend (MTLB container, LLVM bitcode reader, AIR metadata).

#include "gm_air_metadata.h"
#include "gm_air_module.h"
#include "gm_air_to_nir.h"
#include "gm_bitcode_reader.h"
#include "gm_mtlb_parser.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace gm::air;

namespace {

// Minimal LLVM Bitstream writer for constructing valid & malformed test modules.
class BitWriter {
public:
    std::vector<uint8_t> bytes;
    uint32_t bit_pos = 0;

    void write_bits(uint64_t val, unsigned width) {
        for (unsigned i = 0; i < width; ++i) {
            const size_t byte_idx = bit_pos >> 3;
            const unsigned bit_off = bit_pos & 7u;
            if (byte_idx >= bytes.size()) bytes.push_back(0u);
            if ((val >> i) & 1ULL) {
                bytes[byte_idx] |= static_cast<uint8_t>(1u << bit_off);
            }
            ++bit_pos;
        }
    }

    void write_vbr(uint64_t val, unsigned width) {
        const uint64_t mask = (1ULL << (width - 1u)) - 1ULL;
        const uint64_t cont = 1ULL << (width - 1u);
        while (true) {
            uint64_t piece = val & mask;
            val >>= (width - 1u);
            if (val != 0) {
                write_bits(piece | cont, width);
            } else {
                write_bits(piece, width);
                break;
            }
        }
    }

    void align32() {
        while ((bit_pos & 31u) != 0u) {
            write_bits(0u, 1u);
        }
    }

    void write_magic() {
        write_bits('B', 8);
        write_bits('C', 8);
        write_bits(0xC0u, 8);
        write_bits(0xDEu, 8);
    }

    struct BlockScope {
        size_t size_word_byte_off = 0;
        unsigned outer_abbrev_w = 2;
        unsigned inner_abbrev_w = 3;
    };

    BlockScope enter_subblock(uint32_t block_id, unsigned outer_w, unsigned inner_w) {
        write_bits(1u, outer_w); // ENTER_SUBBLOCK
        write_vbr(block_id, 8);
        write_vbr(inner_w, 4);
        align32();
        BlockScope s;
        s.size_word_byte_off = bytes.size();
        s.outer_abbrev_w = outer_w;
        s.inner_abbrev_w = inner_w;
        write_bits(0u, 32); // placeholder block length in 32-bit words
        return s;
    }

    void exit_subblock(const BlockScope &s) {
        write_bits(0u, s.inner_abbrev_w); // END_BLOCK
        align32();
        const size_t body_bytes = bytes.size() - (s.size_word_byte_off + 4u);
        const uint32_t words = static_cast<uint32_t>(body_bytes / 4u);
        bytes[s.size_word_byte_off + 0] = static_cast<uint8_t>(words & 0xFFu);
        bytes[s.size_word_byte_off + 1] = static_cast<uint8_t>((words >> 8) & 0xFFu);
        bytes[s.size_word_byte_off + 2] = static_cast<uint8_t>((words >> 16) & 0xFFu);
        bytes[s.size_word_byte_off + 3] = static_cast<uint8_t>((words >> 24) & 0xFFu);
    }

    void emit_unabbrev(unsigned abbrev_w, uint32_t code, const std::vector<uint64_t> &vals) {
        write_bits(3u, abbrev_w); // UNABBREV_RECORD
        write_vbr(code, 6);
        write_vbr(vals.size(), 6);
        for (uint64_t v : vals) write_vbr(v, 6);
    }

    void emit_str_record(unsigned abbrev_w, uint32_t code, const std::string &s) {
        std::vector<uint64_t> vals;
        vals.reserve(s.size());
        for (unsigned char c : s) vals.push_back(c);
        emit_unabbrev(abbrev_w, code, vals);
    }

    // Defines an abbrev ID=4 in current block with: [Literal(code), Blob]
    void define_blob_abbrev(unsigned abbrev_w, uint32_t code) {
        write_bits(2u, abbrev_w); // DEFINE_ABBREV
        write_vbr(2u, 5);         // 2 ops
        write_bits(1u, 1);        // op0: literal
        write_vbr(code, 8);
        write_bits(0u, 1);        // op1: encoding
        write_bits(5u, 3);        // Blob = 5
    }

    void emit_blob_abbrev_record(unsigned abbrev_w, uint32_t abbrev_id, const std::string &blob) {
        write_bits(abbrev_id, abbrev_w);
        write_vbr(blob.size(), 6);
        align32();
        for (unsigned char c : blob) write_bits(c, 8);
        align32();
    }
};

// Wrap raw bitcode in a 20-byte Apple/LLVM 0x0b17c0de bitcode wrapper.
std::vector<uint8_t> wrap_bc(const std::vector<uint8_t> &raw_bc) {
    std::vector<uint8_t> w(20u + raw_bc.size(), 0u);
    auto put32 = [&](size_t off, uint32_t v) {
        w[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        w[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        w[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        w[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    put32(0, 0x0b17c0deu);
    put32(4, 0u);
    put32(8, 20u);
    put32(12, static_cast<uint32_t>(raw_bc.size()));
    put32(16, 0u);
    std::memcpy(w.data() + 20u, raw_bc.data(), raw_bc.size());
    return w;
}

void put_le16(std::vector<uint8_t> &b, size_t off, uint16_t v) {
    b[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    b[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void put_le32(std::vector<uint8_t> &b, size_t off, uint32_t v) {
    b[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    b[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    b[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    b[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void put_be32(std::vector<uint8_t> &b, size_t off, uint32_t v) {
    b[off + 0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    b[off + 1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    b[off + 2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    b[off + 3] = static_cast<uint8_t>(v & 0xFFu);
}

void put_le64(std::vector<uint8_t> &b, size_t off, uint64_t v) {
    put_le32(b, off, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    put_le32(b, off + 4u, static_cast<uint32_t>(v >> 32));
}

void append_tag(std::vector<uint8_t> &rec, const char tag[4], const std::vector<uint8_t> &payload) {
    for (int i = 0; i < 4; ++i) rec.push_back(static_cast<uint8_t>(tag[i]));
    rec.push_back(static_cast<uint8_t>(payload.size() & 0xFFu));
    rec.push_back(static_cast<uint8_t>((payload.size() >> 8) & 0xFFu));
    rec.insert(rec.end(), payload.begin(), payload.end());
}

struct SynthMtlbFnSpec {
    std::string name;
    uint8_t type = 2; // kernel
    std::vector<uint8_t> wrapped_bc;
    bool include_mdsz = true;
    bool corrupt_hash = false;
};

std::vector<uint8_t> build_synthetic_mtlb(uint16_t ver_maj, uint16_t ver_min,
                                          const std::vector<SynthMtlbFnSpec> &specs,
                                          const std::vector<uint8_t> &reflection = {}) {
    std::vector<uint8_t> fn_list;
    std::vector<uint8_t> bc_sec;
    for (const auto &sp : specs) {
        const uint64_t mod_off = bc_sec.size();
        const uint64_t mod_sz = sp.wrapped_bc.size();
        bc_sec.insert(bc_sec.end(), sp.wrapped_bc.begin(), sp.wrapped_bc.end());

        std::vector<uint8_t> rec(4u, 0u); // placeholder rec_size
        std::vector<uint8_t> name_bytes(sp.name.begin(), sp.name.end());
        name_bytes.push_back(0u);
        append_tag(rec, "NAME", name_bytes);
        append_tag(rec, "TYPE", {sp.type});

        uint8_t digest[32];
        sha256_bytes(sp.wrapped_bc.data(), sp.wrapped_bc.size(), digest);
        if (sp.corrupt_hash) digest[0] ^= 0xFFu;
        append_tag(rec, "HASH", std::vector<uint8_t>(digest, digest + 32));

        std::vector<uint8_t> offt(24u, 0u);
        put_le64(offt, 16u, mod_off);
        append_tag(rec, "OFFT", offt);

        if (sp.include_mdsz) {
            std::vector<uint8_t> mdsz(8u, 0u);
            put_le64(mdsz, 0u, mod_sz);
            append_tag(rec, "MDSZ", mdsz);
        }

        std::vector<uint8_t> vers(8u, 0u);
        put_le16(vers, 0u, ver_maj);
        put_le16(vers, 2u, ver_min);
        put_le16(vers, 4u, 3u);
        put_le16(vers, 6u, 2u);
        append_tag(rec, "VERS", vers);
        if (!reflection.empty()) append_tag(rec, "RFLT", std::vector<uint8_t>(8u, 0u));

        rec.push_back('E'); rec.push_back('N'); rec.push_back('D'); rec.push_back('T');
        put_le32(rec, 0u, static_cast<uint32_t>(rec.size()));
        fn_list.insert(fn_list.end(), rec.begin(), rec.end());
    }

    const size_t fn_sec_off = 88u;
    const size_t fn_sec_len = fn_list.size();
    const size_t ext_off = fn_sec_off + 4u + fn_sec_len;
    const size_t bc_sec_off = ext_off + (reflection.empty() ? 0u : 6u + 16u + 4u);
    const size_t bc_sec_len = bc_sec.size();
    const size_t refl_off = bc_sec_off + bc_sec_len;
    const size_t total_size = refl_off + reflection.size();

    std::vector<uint8_t> buf(total_size, 0u);
    buf[0] = 'M'; buf[1] = 'T'; buf[2] = 'L'; buf[3] = 'B';
    put_le16(buf, 4u, 1u); // platform = macOS
    put_le16(buf, 6u, ver_maj);
    put_le16(buf, 8u, ver_min);
    buf[10] = 0u;
    buf[11] = 1u;
    put_le16(buf, 12u, 15u);
    put_le16(buf, 14u, 0u);
    put_le64(buf, 16u, total_size);
    // sec[0] = fn_list
    put_le64(buf, 24u, fn_sec_off);
    put_le64(buf, 32u, fn_sec_len);
    // sec[3] = bitcode
    put_le64(buf, 24u + 3u * 16u, bc_sec_off);
    put_le64(buf, 32u + 3u * 16u, bc_sec_len);

    put_le32(buf, fn_sec_off, static_cast<uint32_t>(specs.size()));
    if (!fn_list.empty()) {
        std::memcpy(buf.data() + fn_sec_off + 4u, fn_list.data(), fn_list.size());
    }
    if (!bc_sec.empty()) {
        std::memcpy(buf.data() + bc_sec_off, bc_sec.data(), bc_sec.size());
    }
    if (!reflection.empty()) {
        std::vector<uint8_t> ext, range(16u, 0u);
        put_le64(range, 0u, refl_off);
        put_le64(range, 8u, reflection.size());
        append_tag(ext, "RLST", range);
        ext.insert(ext.end(), {'E', 'N', 'D', 'T'});
        std::memcpy(buf.data() + ext_off, ext.data(), ext.size());
        std::memcpy(buf.data() + refl_off, reflection.data(), reflection.size());
    }
    return buf;
}

// Builds a valid synthetic Apple AIR LLVM bitcode module exercising:
// - STRTAB (blob abbrev), MODULE, TYPE_NEW (void, half, bfloat, float, i32, i1, ptr, vec4, struct, fn)
// - CONSTANTS, GLOBALVAR (FC init + runtime global), air.static_init constructor
// - Compute kernel (optional simdgroup intrinsic call or threads_per_simdgroup arg)
// - Optional Mesh entry point
// - !air.version, !air.compile_options, !air.function_constants, !air.kernel
std::vector<uint8_t> build_synthetic_air_bitcode(bool add_simd_call,
                                                 bool add_simd_arg,
                                                 bool add_simdgroup_matrix_call,
                                                 bool add_mesh_entry,
                                                 uint64_t kernel_type_override = 12u,
                                                 uint64_t constant_type = 4u) {
    BitWriter bw;
    bw.write_magic();

    // Build string table with all symbol names
    std::string strtab;
    auto add_str = [&](const std::string &s) -> std::pair<uint64_t, uint64_t> {
        uint64_t off = strtab.size();
        strtab += s;
        return {off, s.size()};
    };
    const auto s_fc_init = add_str(".MTL_FC_INIT_0");
    const auto s_kmode = add_str("_ZL5kMode");
    const auto s_ctor = add_str("_GLOBAL__sub_I_test");
    const auto s_kernel = add_str("vec_add_kernel");
    const auto s_simd_fn = add_str(add_simdgroup_matrix_call ? "air.simdgroup_matrix_multiply_accumulate"
                                                             : "air.simd_sum.f32");
    const auto s_mesh_fn = add_str("mesh_entry");

    // MODULE_BLOCK (id=8, abbrev_w=3)
    auto mod_blk = bw.enter_subblock(8u, 2u, 3u);
    bw.emit_unabbrev(3u, 1u, {2u}); // MOD_VERSION = 2
    bw.emit_str_record(3u, 2u, "air64_v28-apple-macosx26.0.0"); // MOD_TRIPLE
    bw.emit_str_record(3u, 5u, "air.static_init");              // MOD_SECTIONNAME (1-based idx=1)

    // TYPE_BLOCK_ID_NEW (id=17, abbrev_w=4)
    // Type IDs:
    //   0: void
    //   1: half
    //   2: bfloat
    //   3: float
    //   4: i32
    //   5: i1
    //   6: ptr addrspace(1) to float
    //   7: ptr addrspace(2) to i32 (FC global)
    //   8: ptr addrspace(0) to i32 (runtime global)
    //   9: <4 x float>
    //  10: struct { float, half }
    //  11: fn void() (ctor / mesh)
    //  12: fn void(ptr as(1) float, i32) (kernel)
    //  13: fn float(float) (simd intrinsic)
    {
        auto ty_blk = bw.enter_subblock(17u, 3u, 4u);
        bw.emit_unabbrev(4u, 1u, {14u});          // TYPE_NUMENTRY
        bw.emit_unabbrev(4u, 2u, {});             // 0: void
        bw.emit_unabbrev(4u, 10u, {});            // 1: half
        bw.emit_unabbrev(4u, 23u, {});            // 2: bfloat
        bw.emit_unabbrev(4u, 3u, {});             // 3: float
        bw.emit_unabbrev(4u, 7u, {32u});          // 4: i32
        bw.emit_unabbrev(4u, 7u, {1u});           // 5: i1
        bw.emit_unabbrev(4u, 8u, {3u, 1u});       // 6: float addrspace(1)*
        bw.emit_unabbrev(4u, 8u, {4u, 2u});       // 7: i32 addrspace(2)*
        bw.emit_unabbrev(4u, 8u, {4u, 0u});       // 8: i32 addrspace(0)*
        bw.emit_unabbrev(4u, 12u, {4u, 3u});      // 9: <4 x float>
        bw.emit_str_record(4u, 19u, "PairF32F16");// TYPE_STRUCT_NAME
        bw.emit_unabbrev(4u, 20u, {0u, 3u, 1u});  // 10: struct PairF32F16 { float, half }
        bw.emit_unabbrev(4u, 21u, {0u, 0u});      // 11: void()
        bw.emit_unabbrev(4u, 21u, {0u, 0u, 6u, 4u}); // 12: void(float addrspace(1)*, i32)
        bw.emit_unabbrev(4u, 21u, {0u, 3u, 3u});  // 13: float(float)
        bw.exit_subblock(ty_blk);
    }

    // Module-level values (MOD_VERSION=2 puts strtab_off, strtab_len first):
    // val 0: global @.MTL_FC_INIT_0 (type=4 i32, ptr_type=7, as=2)
    // val 1: global @_ZL5kMode (type=4 i32, ptr_type=8, as=0)
    // val 2: fn @_GLOBAL__sub_I_test (fn_ty=11, def, section=1)
    // val 3: fn @vec_add_kernel (fn_ty=12, def)
    // val 4: fn @air.simd_sum.f32 / @air.simdgroup_matrix_* (fn_ty=13, decl)
    // val 5: fn @mesh_entry (fn_ty=11, def) [if add_mesh_entry]
    // MOD_GLOBALVAR (code=7): [strtab_off, strtab_len, value_ty, explicit_ty_flags(is_const | explicit=2 | as<<2), init_id, linkage, align, section]
    bw.emit_unabbrev(3u, 7u, {s_fc_init.first, s_fc_init.second, 4u, 1u | 2u | (2u << 2), 0u, 0u, 3u, 0u});
    bw.emit_unabbrev(3u, 7u, {s_kmode.first, s_kmode.second, 4u, 0u | 2u | (0u << 2), 0u, 0u, 3u, 0u});
    // MOD_FUNCTION (code=8): [strtab_off, strtab_len, fn_ty, cc, isproto, linkage, paramattr, align, section]
    bw.emit_unabbrev(3u, 8u, {s_ctor.first, s_ctor.second, 11u, 0u, 0u, 0u, 0u, 0u, 1u});
    bw.emit_unabbrev(3u, 8u, {s_kernel.first, s_kernel.second, kernel_type_override, 0u, 0u, 0u, 0u, 0u, 0u});
    bw.emit_unabbrev(3u, 8u, {s_simd_fn.first, s_simd_fn.second, 13u, 0u, 1u, 0u, 0u, 0u, 0u});
    if (add_mesh_entry) {
        bw.emit_unabbrev(3u, 8u, {s_mesh_fn.first, s_mesh_fn.second, 11u, 0u, 0u, 0u, 0u, 0u, 0u});
    }

    const uint32_t const_base_val = add_mesh_entry ? 6u : 5u;
    // CONSTANTS_BLOCK (id=11, abbrev_w=4)
    // const_base+0: i32 0
    // const_base+1: i32 1
    // const_base+2: i32 2
    // const_base+3: i32 8
    // const_base+4: i1 0 (false)
    // const_base+5: float 1.0f (0x3f800000)
    {
        auto c_blk = bw.enter_subblock(11u, 3u, 4u);
        bw.emit_unabbrev(4u, 1u, {constant_type});
        bw.emit_unabbrev(4u, 4u, {0u});           // +0: i32 0 (signed vbr: 0 -> 0)
        bw.emit_unabbrev(4u, 4u, {2u});           // +1: i32 1 (signed vbr: 1 -> 2)
        bw.emit_unabbrev(4u, 4u, {4u});           // +2: i32 2 (signed vbr: 2 -> 4)
        bw.emit_unabbrev(4u, 4u, {16u});          // +3: i32 8 (signed vbr: 8 -> 16)
        bw.emit_unabbrev(4u, 1u, {5u});           // CST_SETTYPE i1
        bw.emit_unabbrev(4u, 2u, {});             // +4: i1 false (null)
        bw.emit_unabbrev(4u, 1u, {3u});           // CST_SETTYPE float
        bw.emit_unabbrev(4u, 6u, {0x3f800000u});  // +5: float 1.0f
        bw.exit_subblock(c_blk);
    }

    const uint32_t mod_val_count = const_base_val + 6u;

    // Function body 1: @_GLOBAL__sub_I_test (air.static_init: load @.MTL_FC_INIT_0 -> store @_ZL5kMode)
    {
        auto fn_blk = bw.enter_subblock(12u, 3u, 4u);
        bw.emit_unabbrev(4u, 1u, {1u}); // FN_DECLAREBLOCKS 1
        // Next val id = mod_val_count
        // FN_INST_LOAD (code=20): [rel_ptr, explicit_ty, align_enc, vol]
        // rel_ptr = next_val - 0 = mod_val_count
        bw.emit_unabbrev(4u, 20u, {mod_val_count, 4u, 3u, 0u});
        // Now next_val = mod_val_count + 1; loaded val is mod_val_count (rel=1), dst ptr @_ZL5kMode is val 1 (rel = next_val - 1 = mod_val_count)
        // FN_INST_STORE (code=44): [rel_ptr, rel_val, align_enc, vol]
        bw.emit_unabbrev(4u, 44u, {mod_val_count, 1u, 3u, 0u});
        bw.emit_unabbrev(4u, 10u, {}); // FN_INST_RET void
        bw.exit_subblock(fn_blk);
    }

    // Function body 2: @vec_add_kernel (arg0=ptr as(1) float, arg1=i32)
    {
        auto fn_blk = bw.enter_subblock(12u, 3u, 4u);
        bw.emit_unabbrev(4u, 1u, {1u}); // FN_DECLAREBLOCKS 1
        // args are mod_val_count (arg0) and mod_val_count+1 (arg1), next_val = mod_val_count+2
        uint32_t next_v = mod_val_count + 2u;
        if (add_simd_call || add_simdgroup_matrix_call) {
            // FN_INST_CALL (code=34): [paramattr=0, cc_flags=(1<<15 explicit fnty), fnty=13, rel_callee, rel_arg0]
            const uint32_t rel_callee = next_v - 4u; // val 4 is simd fn
            const uint32_t rel_f1 = next_v - (const_base_val + 5u); // float 1.0f
            bw.emit_unabbrev(4u, 34u, {0u, (1u << 15), 13u, rel_callee, rel_f1});
            ++next_v;
        }
        // Store float 1.0f into arg0
        const uint32_t rel_arg0 = next_v - mod_val_count;
        const uint32_t rel_val = (add_simd_call || add_simdgroup_matrix_call)
                                     ? 1u
                                     : (next_v - (const_base_val + 5u));
        bw.emit_unabbrev(4u, 44u, {rel_arg0, rel_val, 3u, 0u});
        bw.emit_unabbrev(4u, 10u, {}); // FN_INST_RET void
        bw.exit_subblock(fn_blk);
    }

    if (add_mesh_entry) {
        auto fn_blk = bw.enter_subblock(12u, 3u, 4u);
        bw.emit_unabbrev(4u, 1u, {1u});
        bw.emit_unabbrev(4u, 10u, {});
        bw.exit_subblock(fn_blk);
    }

    // METADATA_BLOCK (id=15, abbrev_w=4)
    // Remember: LLVM metadata IDs in nodes are 1-based! Each METADATA_STRING/VALUE/NODE appends 1 entry.
    {
        auto md_blk = bw.enter_subblock(15u, 3u, 4u);
        uint32_t next_md = 1u;
        auto md_str = [&](const std::string &s) -> uint32_t {
            bw.emit_str_record(4u, 1u, s); // METADATA_STRING_OLD
            return next_md++;
        };
        auto md_val = [&](uint32_t tid, uint32_t vid) -> uint32_t {
            bw.emit_unabbrev(4u, 2u, {tid, vid}); // METADATA_VALUE
            return next_md++;
        };
        auto md_node = [&](const std::vector<uint32_t> &ops) -> uint32_t {
            std::vector<uint64_t> v(ops.begin(), ops.end());
            bw.emit_unabbrev(4u, 3u, v); // METADATA_NODE
            return next_md++;
        };
        auto md_named = [&](const std::string &name, const std::vector<uint32_t> &ids) {
            bw.emit_str_record(4u, 4u, name); // METADATA_NAME
            std::vector<uint64_t> v;
            for (uint32_t id : ids) v.push_back(id - 1u); // METADATA_NAMED_NODE uses 0-based!
            bw.emit_unabbrev(4u, 10u, v);
        };

        const uint32_t m_i0 = md_val(4u, const_base_val + 0u);
        const uint32_t m_i1 = md_val(4u, const_base_val + 1u);
        const uint32_t m_i2 = md_val(4u, const_base_val + 2u);
        const uint32_t m_i8 = md_val(4u, const_base_val + 3u);
        const uint32_t m_false = md_val(5u, const_base_val + 4u);

        // !air.version = !{!{2, 8, 0}}
        const uint32_t m_ver = md_node({m_i2, m_i8, m_i0});
        md_named("air.version", {m_ver});

        // !air.compile_options
        const uint32_t m_fm = md_node({md_str("air.compile.fast_math_enable")});
        const uint32_t m_dn = md_node({md_str("air.compile.denorms_disable")});
        md_named("air.compile_options", {m_fm, m_dn});

        // !air.function_constants: !{ptr @.MTL_FC_INIT_0, !"uint", !"kMode", i32 0, i1 false}
        const uint32_t m_fc = md_node({md_val(7u, 0u), md_str("uint"), md_str("kMode"), m_i0, m_false});
        md_named("air.function_constants", {m_fc});

        // !air.kernel entry for @vec_add_kernel
        const uint32_t m_arg0 = md_node({
            m_i0, md_str("air.buffer"), md_str("air.location_index"), m_i0, m_i1,
            md_str("air.read_write"), md_str("air.address_space"), m_i1,
            md_str("air.arg_type_name"), md_str("float"), md_str("air.arg_name"), md_str("out_buf")
        });
        const uint32_t m_arg1 = md_node({
            m_i1, md_str(add_simd_arg ? "air.threads_per_simdgroup" : "air.thread_position_in_grid"),
            md_str("air.arg_type_name"), md_str("uint"), md_str("air.arg_name"), md_str("tid")
        });
        const uint32_t m_outs = md_node({});
        const uint32_t m_ins = md_node({m_arg0, m_arg1});
        const uint32_t m_reqd = md_node({md_str("air.reqd_workgroup_size"), m_i8, m_i8, m_i1});
        const uint32_t m_kentry = md_node({md_val(12u, 3u), m_outs, m_ins, m_reqd});
        md_named("air.kernel", {m_kentry});

        if (add_mesh_entry) {
            const uint32_t m_mentry = md_node({md_val(11u, 5u), m_outs, m_outs});
            md_named("air.mesh", {m_mentry});
        }

        bw.exit_subblock(md_blk);
    }

    bw.exit_subblock(mod_blk);

    // STRTAB_BLOCK (id=23, abbrev_w=3) using Blob abbrev ID=4!
    {
        auto st_blk = bw.enter_subblock(23u, 2u, 3u);
        bw.define_blob_abbrev(3u, 1u); // STRTAB_BLOB = 1
        bw.emit_blob_abbrev_record(3u, 4u, strtab);
        bw.exit_subblock(st_blk);
    }

    bw.align32();
    return bw.bytes;
}

void test_mtlb_valid_and_fat32() {
    auto bc = build_synthetic_air_bitcode(false, false, false, false);
    auto wrapped = wrap_bc(bc);

    // 1. Direct valid MTLB with SHA-256 verification
    auto mtlb = build_synthetic_mtlb(2, 8, {{"vec_add_kernel", 2, wrapped, true, false}});
    MtlbArchive arch;
    std::string err;
    assert(parse_mtlb(mtlb.data(), mtlb.size(), true, arch, err));
    assert(arch.version_major == 2 && arch.version_minor == 8);
    assert(arch.functions.size() == 1);
    const auto *fn = arch.find_function("vec_add_kernel");
    assert(fn != nullptr && fn->has_bitcode && fn->type == 2);
    assert(fn->bitcode_size == bc.size());
    assert(std::memcmp(fn->bitcode_ptr, bc.data(), bc.size()) == 0);

    // 2. SHA-256 mismatch must fail closed
    auto bad_hash = build_synthetic_mtlb(2, 8, {{"vec_add_kernel", 2, wrapped, true, true}});
    assert(!parse_mtlb(bad_hash.data(), bad_hash.size(), true, arch, err));
    assert(!err.empty());

    // 3. Legacy MTLB without MDSZ tag
    auto legacy = build_synthetic_mtlb(2, 2, {
        {"fn_a", 2, wrapped, false, false},
        {"fn_b", 2, wrapped, false, false},
    });
    assert(parse_mtlb(legacy.data(), legacy.size(), true, arch, err));
    assert(arch.functions.size() == 2);
    assert(arch.functions[0].has_bitcode && arch.functions[1].has_bitcode);

    // 4. FAT32 universal container selects highest-version AIR MTLB slice (ignoring non-MTLB slice)
    auto slice_old = build_synthetic_mtlb(2, 4, {{"old_fn", 2, wrapped, true, false}});
    auto slice_new = build_synthetic_mtlb(2, 8, {{"new_fn", 2, wrapped, true, false}});
    std::vector<uint8_t> dummy_macho(128u, 0xCEu);
    const size_t hdr_sz = 8u + 3u * 20u;
    const size_t off0 = hdr_sz;
    const size_t off1 = off0 + dummy_macho.size();
    const size_t off2 = off1 + slice_old.size();
    std::vector<uint8_t> fat(off2 + slice_new.size(), 0u);
    put_be32(fat, 0u, 0xcafebabeu);
    put_be32(fat, 4u, 3u);
    put_be32(fat, 8u + 0u * 20u + 8u, static_cast<uint32_t>(off0));
    put_be32(fat, 8u + 0u * 20u + 12u, static_cast<uint32_t>(dummy_macho.size()));
    put_be32(fat, 8u + 1u * 20u + 8u, static_cast<uint32_t>(off1));
    put_be32(fat, 8u + 1u * 20u + 12u, static_cast<uint32_t>(slice_old.size()));
    put_be32(fat, 8u + 2u * 20u + 8u, static_cast<uint32_t>(off2));
    put_be32(fat, 8u + 2u * 20u + 12u, static_cast<uint32_t>(slice_new.size()));
    std::memcpy(fat.data() + off0, dummy_macho.data(), dummy_macho.size());
    std::memcpy(fat.data() + off1, slice_old.data(), slice_old.size());
    std::memcpy(fat.data() + off2, slice_new.data(), slice_new.size());

    assert(parse_mtlb(fat.data(), fat.size(), true, arch, err));
    assert(arch.version_major == 2 && arch.version_minor == 8);
    assert(arch.find_function("new_fn") != nullptr);
    assert(arch.find_function("old_fn") == nullptr);
    // 5. Reflection record: size, "RBUF", payload size, 4 bytes of padding, AIRR flatbuffer
    assert(arch.functions[0].reflection_ptr == nullptr);
    std::vector<uint8_t> record(12u + 4u + 24u, 0u);
    put_le32(record, 0u, static_cast<uint32_t>(record.size()));
    std::memcpy(record.data() + 4u, "RBUF", 4u);
    put_le32(record, 8u, 28u);
    std::memcpy(record.data() + 20u, "AIRR", 4u);
    const std::vector<SynthMtlbFnSpec> spec = {{"vec_add_kernel", 2, wrapped, true, false}};
    auto with_refl = build_synthetic_mtlb(2, 8, spec, record);
    assert(parse_mtlb(with_refl.data(), with_refl.size(), true, arch, err));
    fn = arch.find_function("vec_add_kernel");
    assert(fn && fn->has_bitcode && fn->reflection_size == 24u);
    assert(fn->reflection_ptr == with_refl.data() + with_refl.size() - 24u);

    // A payload larger than its record is dropped without failing the library.
    put_le32(record, 8u, 29u);
    with_refl = build_synthetic_mtlb(2, 8, spec, record);
    assert(parse_mtlb(with_refl.data(), with_refl.size(), true, arch, err));
    assert(arch.functions[0].has_bitcode && arch.functions[0].reflection_ptr == nullptr);
    std::printf("[PASS] test_mtlb_valid_and_fat32\n");
}

void test_mtlb_malformed_fail_closed() {
    MtlbArchive arch;
    std::string err;
    assert(!parse_mtlb(nullptr, 0, true, arch, err));

    const uint8_t tiny[4] = {'M', 'T', 'L', 'B'};
    assert(!parse_mtlb(tiny, sizeof(tiny), true, arch, err));

    // Crafted huge fn_count in tiny section
    std::vector<uint8_t> crafted(128u, 0u);
    crafted[0] = 'M'; crafted[1] = 'T'; crafted[2] = 'L'; crafted[3] = 'B';
    put_le64(crafted, 16u, crafted.size());
    put_le64(crafted, 24u, 88u);
    put_le64(crafted, 32u, 16u);
    put_le32(crafted, 88u, 0x00010000u); // fn_count = 65536 in 16-byte section
    assert(!parse_mtlb(crafted.data(), crafted.size(), true, arch, err));

    // Truncation sweep of a valid MTLB
    auto bc = build_synthetic_air_bitcode(false, false, false, false);
    auto valid = build_synthetic_mtlb(2, 8, {{"vec_add_kernel", 2, wrap_bc(bc), true, false}});
    for (size_t cut = 0; cut < valid.size(); cut += 7u) {
        MtlbArchive tmp;
        std::string terr;
        (void)parse_mtlb(valid.data(), cut, true, tmp, terr);
    }
    std::printf("[PASS] test_mtlb_malformed_fail_closed\n");
}

void test_bitcode_and_metadata_extraction() {
    // 1. Non-simdgroup compute kernel
    {
        auto bc = build_synthetic_air_bitcode(false, false, false, true);
        auto wrapped = wrap_bc(bc);
        AirModule mod;
        std::string err;
        assert(parse_air_bitcode(wrapped.data(), wrapped.size(), mod, err));
        assert(mod.target_triple == "air64_v28-apple-macosx26.0.0");
        assert(mod.types.size() >= 14u);
        assert(mod.types[1].kind == TypeKind::Half);
        assert(mod.types[2].kind == TypeKind::BFloat16);
        assert(mod.types[10].kind == TypeKind::Struct);
        assert(mod.type_size_bytes(10) == 8u); // {float (4), half (2) -> aligned to 4 -> 8B}
        assert(mod.struct_field_offset(10, 1) == 4u);

        assert(parse_air_metadata(mod, err));
        assert(mod.air_version[0] == 2u && mod.air_version[1] == 8u);
        assert(mod.fast_math_enabled && mod.denorms_disabled);
        assert(mod.func_constants.size() == 1u);
        assert(mod.func_constants[0].user_name == "kMode" && mod.func_constants[0].index == 0u);
        // Verify air.static_init constructor traced @_ZL5kMode (val 1) -> FC index 0!
        assert(mod.global_to_fc_index.count(0u) && mod.global_to_fc_index[0u] == 0u);
        assert(mod.global_to_fc_index.count(1u) && mod.global_to_fc_index[1u] == 0u);

        assert(mod.entries.size() == 2u);
        const auto &ep = mod.entries[0];
        assert(ep.stage == AirStage::Compute);
        assert(ep.func_name == "vec_add_kernel");
        assert(ep.reqd_workgroup_size[0] == 8u && ep.reqd_workgroup_size[1] == 8u && ep.reqd_workgroup_size[2] == 1u);
        assert(ep.inputs.size() == 2u);
        assert(ep.inputs[0].kind == AirArgKind::Buffer && ep.inputs[0].address_space == 1u);
        assert(ep.inputs[1].kind == AirArgKind::ThreadPosInGrid);
        assert(!ep.uses_simdgroup && !ep.requires_simdgroup_32);

        // Verify !air.mesh entry recognized
        assert(mod.entries[1].stage == AirStage::Mesh);
        assert(mod.entries[1].func_name == "mesh_entry");
    }

    // 2. Compute kernel with air.simd_sum call -> requires_simdgroup_32 == true
    {
        auto bc = build_synthetic_air_bitcode(true, false, false, false);
        AirModule mod;
        std::string err;
        assert(parse_air_bitcode(bc.data(), bc.size(), mod, err));
        assert(parse_air_metadata(mod, err));
        assert(mod.entries.size() == 1u);
        assert(mod.entries[0].uses_simdgroup);
        assert(mod.entries[0].requires_simdgroup_32);
    }

    // 3. Compute kernel with air.threads_per_simdgroup arg -> requires_simdgroup_32 == true
    {
        auto bc = build_synthetic_air_bitcode(false, true, false, false);
        AirModule mod;
        std::string err;
        assert(parse_air_bitcode(bc.data(), bc.size(), mod, err));
        assert(parse_air_metadata(mod, err));
        assert(mod.entries.size() == 1u);
        assert(mod.entries[0].inputs[1].kind == AirArgKind::ThreadsPerSimdgroup);
        assert(mod.entries[0].requires_simdgroup_32);
    }

    // 4. Compute kernel with air.simdgroup_matrix_multiply_accumulate -> requires_simdgroup_32 == true
    {
        auto bc = build_synthetic_air_bitcode(false, false, true, false);
        AirModule mod;
        std::string err;
        assert(parse_air_bitcode(bc.data(), bc.size(), mod, err));
        assert(parse_air_metadata(mod, err));
        assert(mod.entries.size() == 1u);
        assert(mod.entries[0].requires_simdgroup_32);
    }

    std::printf("[PASS] test_bitcode_and_metadata_extraction\n");
}

void test_bitcode_corrupt_fail_closed() {
    AirModule mod;
    std::string err;
    assert(!parse_air_bitcode(nullptr, 0, mod, err));
    const uint8_t garbage[16] = {0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    assert(!parse_air_bitcode(garbage, sizeof(garbage), mod, err));

    // Truncation sweep of valid bitcode
    auto bc = build_synthetic_air_bitcode(true, false, false, false);
    for (size_t cut = 0; cut < bc.size(); cut += 3u) {
        AirModule tmp;
        std::string terr;
        if (parse_air_bitcode(bc.data(), cut, tmp, terr)) {
            (void)parse_air_metadata(tmp, terr);
        }
    }

    // Single-bit flip corruption sweep
    for (size_t pos = 0; pos < bc.size(); pos += 5u) {
        auto mutated = bc;
        mutated[pos] ^= 0x55u;
        AirModule tmp;
        std::string terr;
        if (parse_air_bitcode(mutated.data(), mutated.size(), tmp, terr)) {
            (void)parse_air_metadata(tmp, terr);
        }
    }
    std::printf("[PASS] test_bitcode_corrupt_fail_closed\n");
}

void test_bitcode_type_index_bounds() {
    // Valid control: 14 declared input types, with derived pointer types interned
    // above index 13 during module/function parsing.
    auto valid = build_synthetic_air_bitcode(false, false, false, false);
    AirModule control;
    std::string err;
    assert(parse_air_bitcode(valid.data(), valid.size(), control, err));
    assert(control.types.size() > 14u);

    const auto reject = [](const std::vector<uint8_t> &input, const char *reason) {
        AirModule module;
        std::string error;
        assert(!parse_air_bitcode(input.data(), input.size(), module, error));
        assert(error.find(reason) != std::string::npos);
    };
    for (uint64_t index : {14ull, 999ull, (1ull << 32) + 4ull}) {
        reject(build_synthetic_air_bitcode(false, false, false, false, 12u, index),
               "CST_SETTYPE invalid type ID");
    }
    for (uint64_t index : {14ull, 999ull, (1ull << 32) + 12ull}) {
        reject(build_synthetic_air_bitcode(false, false, false, false, index),
               "FUNCTION invalid type ID");
    }

    // Truncated input must fail closed rather than accepting a partial type table.
    AirModule bad;
    err.clear();
    assert(!parse_air_bitcode(valid.data(), valid.size() / 2u, bad, err));
    assert(!err.empty());

    std::printf("[PASS] test_bitcode_type_index_bounds\n");
}

void test_upstream_metadata_sgm_and_sha256_two_part() {
    // 1. air.constant by-val constant buffer metadata + air.amplification_count metadata
    {
        AirModule mod;
        AirType t_void; t_void.kind = TypeKind::Void;
        AirType t_i32;  t_i32.kind = TypeKind::Integer; t_i32.bit_width = 32;
        AirType t_ptr;  t_ptr.kind = TypeKind::Pointer; t_ptr.addr_space = 2; t_ptr.elem_type = 1;
        mod.types = {t_void, t_i32, t_ptr};
        mod.values.emplace_back(); // reserve 0
        auto push_const_u32 = [&](uint32_t v) -> uint32_t {
            AirConstant c; c.kind = ValueKind::ConstInt; c.type_id = 1u; c.int_val = v;
            uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
            mod.constants.push_back(c);
            uint32_t vid = static_cast<uint32_t>(mod.values.size());
            mod.values.push_back({ValueKind::ConstInt, 1u, cidx});
            return vid;
        };
        AirFunction fn;
        fn.name = "vs_const_amp";
        fn.is_declaration = false;
        fn.arg_type_ids = {2u, 2u, 1u};
        fn.value_id = static_cast<uint32_t>(mod.values.size());
        mod.functions.push_back(fn);
        mod.values.push_back({ValueKind::Function, 0u, 0u});

        mod.metadata.emplace_back(); // reserve 0
        auto add_str = [&](const char *s) -> uint32_t {
            AirMetadata m; m.kind = MdKind::String; m.str = s;
            mod.metadata.push_back(m);
            return static_cast<uint32_t>(mod.metadata.size() - 1u);
        };
        auto add_val = [&](uint32_t vid) -> uint32_t {
            AirMetadata m; m.kind = MdKind::Value; m.val_id = vid;
            mod.metadata.push_back(m);
            return static_cast<uint32_t>(mod.metadata.size() - 1u);
        };
        auto add_node = [&](std::initializer_list<uint32_t> ops) -> uint32_t {
            AirMetadata m; m.kind = MdKind::Node; m.operands.assign(ops.begin(), ops.end());
            mod.metadata.push_back(m);
            return static_cast<uint32_t>(mod.metadata.size() - 1u);
        };

        const uint32_t v0 = push_const_u32(0u);
        const uint32_t v1 = push_const_u32(1u);
        const uint32_t v2 = push_const_u32(2u);
        const uint32_t v16 = push_const_u32(16u);
        // arg 0: regular air.buffer address_space=2 -> is_by_val_constant=false, buffer_size=0
        const uint32_t m_a0 = add_node({add_val(v0), add_str("air.buffer"),
                                        add_str("air.location_index"), add_val(v0), add_val(v1),
                                        add_str("air.address_space"), add_val(v2),
                                        add_str("air.arg_type_size"), add_val(v16)});
        // arg 1: air.constant -> Buffer, address_space=2, access=1, is_by_val_constant=true, buffer_size=16
        const uint32_t m_a1 = add_node({add_val(v1), add_str("air.constant"),
                                        add_str("air.location_index"), add_val(v1), add_val(v1),
                                        add_str("air.arg_type_size"), add_val(v16)});
        // arg 2: air.amplification_count -> AirArgKind::AmplificationCount
        const uint32_t m_a2 = add_node({add_val(v2), add_str("air.amplification_count")});
        const uint32_t m_root = add_node({add_val(fn.value_id), add_node({}), add_node({m_a0, m_a1, m_a2})});
        mod.named_metadata["air.vertex"] = {m_root};

        std::string err;
        assert(parse_air_metadata(mod, err));
        assert(mod.entries.size() == 1u);
        const auto &ins = mod.entries[0].inputs;
        assert(ins.size() == 3u);
        assert(ins[0].kind == AirArgKind::Buffer && !ins[0].is_by_val_constant && ins[0].buffer_size == 0u);
        assert(ins[1].kind == AirArgKind::Buffer && ins[1].address_space == 2u &&
               ins[1].access == 1u && ins[1].is_by_val_constant && ins[1].buffer_size == 16u);
        assert(ins[2].kind == AirArgKind::AmplificationCount);
    }

    // 2. <64 x f16/bf16/f32> keeps LLVM AIR datalayout stride (128B/256B) for matrix_arrays_ GEP addressing
    {
        AirModule mod;
        AirType t_f16;  t_f16.kind = TypeKind::Half;
        AirType t_bf16; t_bf16.kind = TypeKind::BFloat16;
        AirType t_f32;  t_f32.kind = TypeKind::Float;
        AirType t_v64_f16;  t_v64_f16.kind = TypeKind::Vector; t_v64_f16.elem_type = 0; t_v64_f16.count = 64;
        AirType t_v64_bf16; t_v64_bf16.kind = TypeKind::Vector; t_v64_bf16.elem_type = 1; t_v64_bf16.count = 64;
        AirType t_v64_f32;  t_v64_f32.kind = TypeKind::Vector; t_v64_f32.elem_type = 2; t_v64_f32.count = 64;
        AirType t_v4_f32;   t_v4_f32.kind = TypeKind::Vector; t_v4_f32.elem_type = 2; t_v4_f32.count = 4;
        mod.types = {t_f16, t_bf16, t_f32, t_v64_f16, t_v64_bf16, t_v64_f32, t_v4_f32};
        assert(mod.type_size_bytes(3) == 128u && mod.type_align_bytes(3) == 32u);
        assert(mod.type_size_bytes(4) == 128u && mod.type_align_bytes(4) == 32u);
        assert(mod.type_size_bytes(5) == 256u && mod.type_align_bytes(5) == 32u);
        assert(mod.type_size_bytes(6) == 16u && mod.type_align_bytes(6) == 16u);
    }

    // 3. sha256_bytes_two_part equivalence across block boundaries + null guards
    {
        uint8_t msg[200];
        for (size_t i = 0; i < sizeof(msg); ++i) msg[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        uint8_t ref[32]{};
        sha256_bytes(msg, sizeof(msg), ref);
        for (size_t split : {size_t(0), size_t(1), size_t(55), size_t(56), size_t(63),
                             size_t(64), size_t(65), size_t(127), size_t(128), sizeof(msg)}) {
            uint8_t got[32]{};
            assert(sha256_bytes_two_part(msg, split, msg + split, sizeof(msg) - split, got));
            assert(std::memcmp(ref, got, 32) == 0);
        }
        uint8_t dummy[32]{};
        assert(!sha256_bytes_two_part(nullptr, 4, msg, 4, dummy));
        assert(!sha256_bytes_two_part(msg, 4, nullptr, 4, dummy));
        assert(!sha256_bytes_two_part(msg, 4, msg, 4, nullptr));
    }

    std::printf("[PASS] test_upstream_metadata_sgm_and_sha256_two_part\n");
}

void test_standalone_lowering_fail_closed() {
#ifndef GM_AIR_HAS_MESA
    auto bc = build_synthetic_air_bitcode(false, false, false, false);
    AirModule mod;
    std::string err;
    assert(parse_air_bitcode(bc.data(), bc.size(), mod, err));
    assert(parse_air_metadata(mod, err));
    GmAirCompilerOptions copts{};
    GmAirLoweringOptions lopts{};
    auto res = lower_air_to_nir(copts, mod, mod.entries[0], lopts);
    assert(res.status == GM_AIR_ERR_BACKEND_UNAVAILABLE);
    assert(res.error_detail.find("UNSUPPORTED(") != std::string::npos);
    std::printf("[PASS] test_standalone_lowering_fail_closed\n");
#endif
}

} // namespace

int main() {
    test_mtlb_valid_and_fat32();
    test_mtlb_malformed_fail_closed();
    test_bitcode_and_metadata_extraction();
    test_bitcode_corrupt_fail_closed();
    test_bitcode_type_index_bounds();
    test_upstream_metadata_sgm_and_sha256_two_part();
    test_standalone_lowering_fail_closed();
    std::printf("ALL AIR PARSER / BITCODE / METADATA TESTS PASSED!\n");
    return 0;
}
