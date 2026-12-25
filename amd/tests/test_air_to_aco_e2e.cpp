// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Full End-to-End AIR (.metallib / LLVM bitcode) -> NIR -> Debug nir_validate_shader
// -> Hoisted ac_nir_choose_subgroup_size / ac_nir_lower_cooperative_matrix
// -> ACO GFX1200/GFX1201 ISA verification test (zero libLLVM, zero SPIR-V / libvtn).

#include "gm_mesa_aco_bridge.h"

#include "gm_air_metadata.h"
#include "gm_air_to_nir.h"
#include "air_to_nir/gm_air_to_nir_internal.h"
#include "gm_bitcode_reader.h"
#include "gm_mtlb_parser.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int test_bfloat_rte_conversion() {
    struct Case { uint32_t bits; uint16_t want; };
    static constexpr Case cases[] = {
        {0xBF0DC000u, 0xBF0Eu}, // -0.5537109375 rounds away from zero to even
        {0x3EE48000u, 0x3EE4u}, // exact midpoint rounds to even lower mantissa
        {0x3EE68000u, 0x3EE6u}, // exact midpoint rounds to even lower mantissa
        {0x7FC00000u, 0x7FC0u}, // quiet NaN stays a quiet NaN
        {0x7F800001u, 0x7FC0u}, // signaling NaN is quieted
        {0xFF800001u, 0xFFC0u}, // negative signaling NaN is quieted
        {0x7FFFFFFFu, 0x7FFFu}, // max-payload +NaN must not carry out of exponent
        {0xFFFFFFFFu, 0xFFFFu}, // max-payload -NaN must not wrap around zero
    };
    for (const Case &c : cases) {
        const uint16_t got = gm::air::detail::air_f32_bits_to_bfloat_rte(c.bits);
        if (got != c.want) {
            std::fprintf(stderr, "FAIL: bfloat RTE 0x%08x got=0x%04x want=0x%04x\n",
                         c.bits, got, c.want);
            return 1;
        }
    }
    glsl_type_singleton_init_or_ref();
    nir_shader_compiler_options opts = {};
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "bf16_rte");
    nir_def *tie = gm::air::detail::air_to_nir_f32_to_bfloat_rte(&b, nir_imm_float(&b, 0.4462890625f));
    const bool tie_ok = tie && nir_src_is_const(nir_src_for_ssa(tie)) &&
                        nir_src_as_uint(nir_src_for_ssa(tie)) == 0x3EE4u;
    static constexpr Case nir_nan_cases[] = {
        {0x7F800001u, 0x7FC0u},
        {0x7FFFFFFFu, 0x7FFFu},
        {0xFFFFFFFFu, 0xFFFFu},
    };
    bool nir_nan_ok = true;
    for (const Case &c : nir_nan_cases) {
        nir_def *d = gm::air::detail::air_to_nir_f32_to_bfloat_rte(&b, nir_imm_int(&b, static_cast<int>(c.bits)));
        const bool ok = d && nir_src_is_const(nir_src_for_ssa(d)) &&
                        nir_src_as_uint(nir_src_for_ssa(d)) == c.want;
        if (!ok) {
            std::fprintf(stderr, "FAIL: NIR bfloat NaN 0x%08x did not yield 0x%04x\n",
                         c.bits, c.want);
            nir_nan_ok = false;
        }
    }
    // Verify dynamic (non-constant) NaN arm shifts raw bits before the rounding add.
    nir_def *dyn_src = nir_load_subgroup_invocation(&b);
    nir_def *dyn = gm::air::detail::air_to_nir_f32_to_bfloat_rte(&b, dyn_src);
    bool dyn_ok = false;
    if (dyn && nir_def_is_alu(dyn)) {
        const nir_alu_instr *sel = nir_def_as_alu(dyn);
        if (sel->op == nir_op_bcsel && sel->src[1].src.ssa && nir_def_is_alu(sel->src[1].src.ssa)) {
            const nir_alu_instr *or_i = nir_def_as_alu(sel->src[1].src.ssa);
            const bool or_has_qnan =
                or_i->op == nir_op_ior && or_i->src[1].src.ssa &&
                nir_src_is_const(or_i->src[1].src) &&
                nir_src_as_uint(or_i->src[1].src) == 0x0040u;
            if (or_has_qnan && or_i->src[0].src.ssa && nir_def_is_alu(or_i->src[0].src.ssa)) {
                const nir_alu_instr *cv = nir_def_as_alu(or_i->src[0].src.ssa);
                if (cv->op == nir_op_u2u16 && cv->src[0].src.ssa && nir_def_is_alu(cv->src[0].src.ssa)) {
                    const nir_alu_instr *sh = nir_def_as_alu(cv->src[0].src.ssa);
                    nir_def *sh_in = sh->src[0].src.ssa;
                    while (sh_in && nir_def_is_alu(sh_in) && nir_def_as_alu(sh_in)->op == nir_op_mov)
                        sh_in = nir_def_as_alu(sh_in)->src[0].src.ssa;
                    dyn_ok = (sh->op == nir_op_ushr && sh_in == dyn_src &&
                              nir_src_is_const(sh->src[1].src) &&
                              nir_src_as_uint(sh->src[1].src) == 16u);
                }
            }
        }
    }
    ralloc_free(b.shader);
    glsl_type_singleton_decref();
    if (!tie_ok) {
        std::fprintf(stderr, "FAIL: NIR bfloat exact tie did not round to 0x3ee4\n");
        return 1;
    }
    if (!nir_nan_ok) return 1;
    if (!dyn_ok) {
        std::fprintf(stderr, "FAIL: dynamic NIR bfloat NaN arm does not shift raw bits before rounding\n");
        return 1;
    }
    std::puts("BF16_RTE_ROUNDING_PASS");
    return 0;
}

// Minimal SHA-256 for constructing valid MTLB archives with real HASH tags.
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf[64] = {};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t b[64]) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(b[i * 4]) << 24) | (uint32_t(b[i * 4 + 1]) << 16) |
                   (uint32_t(b[i * 4 + 2]) << 8) | uint32_t(b[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = bb; bb = a; a = t1 + t2;
        }
        h[0] += a; h[1] += bb; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t *p, size_t n) {
        total_bits += uint64_t(n) * 8u;
        while (n > 0) {
            size_t take = std::min(n, size_t(64) - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            n -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i)
            buf[56 + i] = uint8_t((total_bits >> (56 - i * 8)) & 0xFFu);
        compress(buf);
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = uint8_t((h[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = uint8_t((h[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = uint8_t((h[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = uint8_t(h[i] & 0xFFu);
        }
    }
};

static inline void put_le16(std::vector<uint8_t> &v, size_t off, uint16_t x) {
    v[off] = uint8_t(x & 0xFFu);
    v[off + 1] = uint8_t((x >> 8) & 0xFFu);
}
static inline void put_le32(std::vector<uint8_t> &v, size_t off, uint32_t x) {
    for (int i = 0; i < 4; ++i) v[off + i] = uint8_t((x >> (i * 8)) & 0xFFu);
}
static inline void put_le64(std::vector<uint8_t> &v, size_t off, uint64_t x) {
    for (int i = 0; i < 8; ++i) v[off + i] = uint8_t((x >> (i * 8)) & 0xFFu);
}
static inline void append_tag(std::vector<uint8_t> &v, const char tag[4], const void *data, uint16_t len) {
    v.insert(v.end(), tag, tag + 4);
    v.push_back(uint8_t(len & 0xFFu));
    v.push_back(uint8_t((len >> 8) & 0xFFu));
    const auto *p = static_cast<const uint8_t *>(data);
    v.insert(v.end(), p, p + len);
}

static std::vector<uint8_t> wrap_bc_darwin(const std::vector<uint8_t> &bc) {
    if (bc.size() >= 20u &&
        bc[0] == 0xDEu && bc[1] == 0xC0u && bc[2] == 0x17u && bc[3] == 0x0Bu) {
        return bc; // Already Darwin-wrapped by llvm-as for apple-macosx triple
    }
    std::vector<uint8_t> w(20u + bc.size(), 0u);
    put_le32(w, 0u, 0x0B17C0DEu);
    put_le32(w, 4u, 0u);
    put_le32(w, 8u, 20u);
    put_le32(w, 12u, static_cast<uint32_t>(bc.size()));
    put_le32(w, 16u, 0u);
    std::memcpy(w.data() + 20u, bc.data(), bc.size());
    return w;
}

static std::vector<uint8_t> build_mtlb_archive(const std::vector<std::string> &kernel_names,
                                               const std::vector<uint8_t> &raw_bc) {
    const auto wrapped = wrap_bc_darwin(raw_bc);
    uint8_t digest[32] = {};
    {
        Sha256 s;
        s.update(wrapped.data(), wrapped.size());
        s.finish(digest);
    }

    std::vector<uint8_t> fn_sec;
    std::vector<uint8_t> bc_sec;
    uint64_t bc_off = 0u;
    bc_sec.insert(bc_sec.end(), wrapped.begin(), wrapped.end());

    for (const auto &name : kernel_names) {
        std::vector<uint8_t> rec;
        rec.resize(4u, 0u); // size placeholder
        std::string n0 = name;
        n0.push_back('\0');
        append_tag(rec, "NAME", n0.data(), static_cast<uint16_t>(n0.size()));
        uint8_t ftype = 2u; // compute kernel
        append_tag(rec, "TYPE", &ftype, 1u);
        append_tag(rec, "HASH", digest, 32u);
        uint64_t mdsz = static_cast<uint64_t>(wrapped.size());
        append_tag(rec, "MDSZ", &mdsz, 8u);
        uint64_t offs[3] = {0u, 0u, bc_off};
        append_tag(rec, "OFFT", offs, 24u);
        rec.insert(rec.end(), {'E', 'N', 'D', 'T'});
        put_le32(rec, 0u, static_cast<uint32_t>(rec.size()));
        fn_sec.insert(fn_sec.end(), rec.begin(), rec.end());
    }
    fn_sec.insert(fn_sec.end(), {'E', 'N', 'D', 'T'});

    const uint64_t hdr_sz = 88u;
    const uint64_t fn_off = hdr_sz;
    const uint64_t fn_len = fn_sec.size();
    const uint64_t bc_sec_off = fn_off + 4u + fn_len;
    const uint64_t total_sz = bc_sec_off + bc_sec.size();

    std::vector<uint8_t> out(static_cast<size_t>(total_sz), 0u);
    std::memcpy(out.data(), "MTLB", 4u);
    put_le16(out, 4u, 1u); // platform = macOS
    put_le16(out, 6u, 2u); // major = 2
    put_le16(out, 8u, 8u); // minor = 8
    out[10] = 0u;
    out[11] = 1u;
    put_le16(out, 12u, 15u);
    put_le16(out, 14u, 0u);
    put_le64(out, 16u, total_sz);
    put_le64(out, 24u, fn_off);
    put_le64(out, 32u, fn_len);
    put_le64(out, 72u, bc_sec_off);
    put_le64(out, 80u, bc_sec.size());
    put_le32(out, static_cast<size_t>(fn_off), static_cast<uint32_t>(kernel_names.size()));
    std::memcpy(out.data() + fn_off + 4u, fn_sec.data(), fn_sec.size());
    std::memcpy(out.data() + bc_sec_off, bc_sec.data(), bc_sec.size());
    return out;
}

static bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg(0, std::ios::end);
    const auto sz = ifs.tellg();
    if (sz <= 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

struct StageTableComputeArgs {
    struct ac_shader_args ac = {};
    struct ac_arg stage_table_va = {};
};

static StageTableComputeArgs make_stage_table_args(const struct radeon_info &rad_info) {
    StageTableComputeArgs out;
    /* s[0:1]: 64-bit GPU VA of Garnet Stage Binding Table */
    ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.stage_table_va);
    /* s[2:4]: num_work_groups (for grid size queries if present) */
    ac_add_arg(&out.ac, AC_ARG_SGPR, 3, AC_ARG_VALUE, &out.ac.num_work_groups);
    /* System SGPRs: workgroup IDs (x, y, z) */
    ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.workgroup_ids[0]);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.workgroup_ids[1]);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.workgroup_ids[2]);
    /* VGPR: GFX12 packed local invocation IDs in v0 */
    if (rad_info.compiler_info.local_invocation_ids_packed) {
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_ids_packed);
    } else {
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_x);
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_y);
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_z);
    }
    return out;
}

static unsigned count_cf_loops_in_list(const struct exec_list *list) {
    unsigned loops = 0;
    foreach_list_typed (nir_cf_node, node, node, list) {
        if (node->type == nir_cf_node_loop) {
            ++loops;
            nir_loop *loop = nir_cf_node_as_loop(node);
            loops += count_cf_loops_in_list(&loop->body);
        } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            loops += count_cf_loops_in_list(&nif->then_list);
            loops += count_cf_loops_in_list(&nif->else_list);
        }
    }
    return loops;
}

static unsigned count_nir_loops(const nir_shader *nir) {
    unsigned loops = 0;
    nir_foreach_function_impl (impl, nir) {
        loops += count_cf_loops_in_list(&impl->body);
    }
    return loops;
}

static bool has_cfg_pc_var(const nir_shader *nir) {
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_function_temp_variable (var, impl) {
            if (var->name && std::strstr(var->name, "cfg_pc") != nullptr)
                return true;
        }
    }
    return false;
}

// Verify K$ coherence invariant: no device SSBO load has ACCESS_CAN_REORDER!
static bool verify_kcache_coherence_pre_lowering(const nir_shader *nir,
                                                 unsigned &out_ssbo_loads,
                                                 unsigned &out_ubo_loads) {
    out_ssbo_loads = 0;
    out_ubo_loads = 0;
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic == nir_intrinsic_load_ssbo) {
                    ++out_ssbo_loads;
                    if (nir_intrinsic_access(intr) & ACCESS_CAN_REORDER)
                        return false;
                } else if (intr->intrinsic == nir_intrinsic_load_ubo) {
                    ++out_ubo_loads;
                }
            }
        }
    }
    return true;
}

static int run_air_e2e_for_family(const std::vector<uint8_t> &mtlb_bytes,
                                  enum radeon_family family,
                                  const char *family_name) {
    struct radeon_info rad_info = {};
    nir_shader_compiler_options nir_opts = {};
    if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
        std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(%s)\n", family_name);
        return 1;
    }

    gm::air::MtlbArchive arch;
    std::string err;
    if (!gm::air::parse_mtlb(mtlb_bytes.data(), mtlb_bytes.size(), true, arch, err)) {
        std::fprintf(stderr, "FAIL: parse_mtlb(%s): %s\n", family_name, err.c_str());
        return 1;
    }

    gm::air::GmAirCompilerOptions comp_opts;
    comp_opts.nir_options = &nir_opts;
    comp_opts.max_shared_memory_bytes = 65536u;
    comp_opts.default_wave_size = 64u;
    comp_opts.simdgroup_wave_size = 32u;

    struct KernelCase {
        const char *name;
        unsigned expected_wave;
        bool expect_simd32;
        bool expect_loop;
        bool expect_ubo;
        const char *expected_isa_substr;
    };
    const KernelCase cases[] = {
        {"vec_add_kernel", 64u, false, false, false, "v_add_f32"},
        {"loop_accum_kernel", 64u, false, true, true, "s_cbranch"},
        {"simd_ballot_kernel", 32u, true, false, false, "s_endpgm"},
        {"simd_fill_default_width_kernel", 32u, true, false, false, "bpermute"},
        {"simd_fill_u32_kernel", 32u, true, false, false, "bpermute"},
        {"simd_fill_v4f16_kernel", 32u, true, false, false, "bpermute"},
        {"bf16_convert_kernel", 64u, false, false, false, "s_endpgm"},
        {"wide_vec64_phi_spill_kernel", 64u, false, false, false, "s_endpgm"},
        {"agx3_yield_kernel", 64u, false, false, false, "s_endpgm"},
        {"texture_feedback", 64u, false, false, false, "tfe"},
    };

    for (const auto &kc : cases) {
        const auto *fn = arch.find_function(kc.name);
        if (!fn || !fn->has_bitcode) {
            std::fprintf(stderr, "FAIL: %s missing kernel %s in MTLB\n", family_name, kc.name);
            return 1;
        }

        gm::air::AirModule mod;
        if (!gm::air::parse_air_bitcode(fn->bitcode_ptr, fn->bitcode_size, mod, err)) {
            std::fprintf(stderr, "FAIL: parse_air_bitcode(%s/%s): %s\n",
                         family_name, kc.name, err.c_str());
            return 1;
        }

        if (!gm::air::parse_air_metadata(mod, err)) {
            std::fprintf(stderr, "FAIL: parse_air_metadata(%s/%s): %s\n",
                         family_name, kc.name, err.c_str());
            return 1;
        }

        const gm::air::AirEntryPointMeta *entry = nullptr;
        for (const auto &e : mod.entries) {
            if (e.func_name == kc.name) {
                entry = &e;
                break;
            }
        }
        if (!entry) {
            std::fprintf(stderr, "FAIL: %s missing AirEntryPointMeta for %s\n",
                         family_name, kc.name);
            return 1;
        }

        gm::air::GmAirLoweringOptions lopts;
        lopts.bindless = true;
        lopts.allow_fp16 = true;
        gm::air::GmAirNirOutput lowered = gm::air::lower_air_to_nir(comp_opts, mod, *entry, lopts);
        if (lowered.status != gm::air::GM_AIR_OK || !lowered.nir) {
            std::fprintf(stderr, "FAIL: lower_air_to_nir(%s/%s): status=%d err=%s\n",
                         family_name, kc.name, static_cast<int>(lowered.status),
                         lowered.error_detail.c_str());
            return 1;
        }

        nir_shader *nir = lowered.nir;

        if (lowered.meta.requires_simdgroup_32 != kc.expect_simd32) {
            std::fprintf(stderr, "FAIL: %s/%s requires_simdgroup_32=%d expected=%d\n",
                         family_name, kc.name,
                         lowered.meta.requires_simdgroup_32 ? 1 : 0,
                         kc.expect_simd32 ? 1 : 0);
            ralloc_free(nir);
            return 1;
        }

        if (std::strcmp(kc.name, "simd_fill_default_width_kernel") == 0 ||
            std::strcmp(kc.name, "simd_fill_u32_kernel") == 0 ||
            std::strcmp(kc.name, "simd_fill_v4f16_kernel") == 0) {
            unsigned shuffles = 0;
            nir_foreach_function_impl (impl, nir) {
                nir_foreach_block (block, impl) {
                    nir_foreach_instr (instr, block) {
                        if (instr->type != nir_instr_type_intrinsic) continue;
                        const auto *intrin = nir_instr_as_intrinsic(instr);
                        if (intrin->intrinsic == nir_intrinsic_shuffle) ++shuffles;
                    }
                }
            }
            const unsigned expected =
                std::strcmp(kc.name, "simd_fill_default_width_kernel") == 0 ? 2u
                : (std::strcmp(kc.name, "simd_fill_u32_kernel") == 0 ? 6u : 8u);
            if (shuffles != expected) {
                std::fprintf(stderr, "FAIL: %s/%s expected %u lowered simd fill shuffles, got %u\n",
                             family_name, kc.name, expected, shuffles);
                ralloc_free(nir);
                return 1;
            }
        }

        if (std::strcmp(kc.name, "bf16_convert_kernel") == 0) {
            unsigned bf2f = 0, f2bf = 0, nan_selects = 0, rounds = 0;
            nir_foreach_function_impl (impl, nir) {
                nir_foreach_block (block, impl) {
                    nir_foreach_instr (instr, block) {
                        if (instr->type != nir_instr_type_alu) continue;
                        const auto *alu = nir_instr_as_alu(instr);
                        if (alu->op == nir_op_bf2f) ++bf2f;
                        else if (alu->op == nir_op_f2bf) ++f2bf;
                        else if (alu->op == nir_op_bcsel) ++nan_selects;
                        else if (alu->op == nir_op_iadd) ++rounds;
                    }
                }
            }
            if (bf2f != 4u || f2bf != 0u || nan_selects < 5u || rounds < 5u) {
                std::fprintf(stderr,
                             "FAIL: %s/bf16_convert_kernel expected 4 bf2f and 5 RNE bit-round paths, got bf2f=%u f2bf=%u nan_select=%u add=%u\n",
                             family_name, bf2f, f2bf, nan_selects, rounds);
                ralloc_free(nir);
                return 1;
            }
        }

        if (std::strcmp(kc.name, "texture_feedback") == 0) {
            unsigned reads = 0, samples = 0, plain_half = 0;
            nir_foreach_function_impl (impl, nir) {
                nir_foreach_block (block, impl) {
                    nir_foreach_instr (instr, block) {
                        if (instr->type != nir_instr_type_tex) continue;
                        const auto *tex = nir_instr_as_tex(instr);
                        if (tex->is_sparse && tex->def.num_components == 5 && tex->def.bit_size == 32) {
                            if (tex->op == nir_texop_txf) ++reads;
                            if (tex->op == nir_texop_txl) ++samples;
                        } else if (!tex->is_sparse && tex->def.bit_size == 16)
                            ++plain_half;
                    }
                }
            }
            if (reads != 1 || samples != 2 || plain_half != 1) {
                std::fprintf(stderr, "FAIL: %s texture feedback reads=%u lod branches=%u dense half=%u\n",
                             family_name, reads, samples, plain_half);
                ralloc_free(nir);
                return 1;
            }
        }

        /* An ICB kernel reads texture and sampler descriptors from its full stage table. */
        if (std::strcmp(kc.name, "texture_feedback") == 0) {
            nir_shader *clone = nir_shader_clone(nullptr, nir);
            gm_mesa_cleanup_air_nir(clone);
            gm_aco_compute_compile_options icb;
            icb.family = rad_info.family;
            icb.dynamic_workgroup_size = true;
            icb.enable_inline_buffer_sgprs = true;
            const GmAcoComputeResult res = gm_mesa_compile_compute_nir_gfx12(clone, &rad_info, icb);
            ralloc_free(clone);
            if (!res.ok || !res.uses_stage_table) {
                std::fprintf(stderr, "FAIL: %s ICB texture kernel: %s\n", family_name,
                             res.error.c_str());
                ralloc_free(nir);
                return 1;
            }
        }

        // Verify K$ coherence invariant before Stage Binding Table lowering.
        unsigned ssbo_loads = 0, ubo_loads = 0;
        if (!verify_kcache_coherence_pre_lowering(nir, ssbo_loads, ubo_loads)) {
            std::fprintf(stderr, "FAIL: %s/%s device load_ssbo illegally tagged ACCESS_CAN_REORDER!\n",
                         family_name, kc.name);
            ralloc_free(nir);
            return 1;
        }
        if (kc.expect_ubo && ubo_loads == 0) {
            std::fprintf(stderr, "FAIL: %s/%s expected constant addrspace(2) load_ubo, got 0\n",
                         family_name, kc.name);
            ralloc_free(nir);
            return 1;
        }

        // Mandatory post-AIR cleanup: vars_to_ssa + copy_prop + const_fold + dead_cf + dce
        gm_mesa_cleanup_air_nir(nir);

        // Real Debug nir_validate_shader right after AIR -> NIR + cleanup!
        nir_validate_shader(nir, "test_air_to_aco_e2e: post-air-cleanup");

        // Verify structured loop lowering: genuine nir_loop + zero cfg_pc vars!
        if (kc.expect_loop) {
            const unsigned nloops = count_nir_loops(nir);
            if (nloops == 0) {
                std::fprintf(stderr, "FAIL: %s/%s expected native nir_loop, found 0\n",
                             family_name, kc.name);
                ralloc_free(nir);
                return 1;
            }
            if (has_cfg_pc_var(nir)) {
                std::fprintf(stderr, "FAIL: %s/%s still contains synthetic cfg_pc var after cleanup!\n",
                             family_name, kc.name);
                ralloc_free(nir);
                return 1;
            }
        }

        // Lower Stage Binding Table descriptors -> GFX12 global/scalar loads via s[0:1]
        StageTableComputeArgs args = make_stage_table_args(rad_info);
        if (!gm_mesa_lower_stage_table_descriptors(nir, &args.ac, args.stage_table_va)) {
            std::fprintf(stderr, "FAIL: %s/%s stage table descriptor lowering made no progress\n",
                         family_name, kc.name);
            ralloc_free(nir);
            return 1;
        }

        nir_validate_shader(nir, "test_air_to_aco_e2e: post-stage-table");

        gm_aco_compute_compile_options copts;
        copts.family = family;
        copts.requires_simdgroup_32 = lowered.meta.requires_simdgroup_32;
        copts.record_asm = true;

        gm_aco_compiled_shader compiled =
            gm_mesa_compile_compute_nir(nir, &rad_info, &args.ac, copts);
        ralloc_free(nir);

        if (!compiled.ok) {
            std::fprintf(stderr, "FAIL: %s/%s ACO compile failed: %s\n",
                         family_name, kc.name, compiled.error.c_str());
            return 1;
        }
        if (compiled.wave_size != kc.expected_wave) {
            std::fprintf(stderr, "FAIL: %s/%s wave_size=%u expected=%u\n",
                         family_name, kc.name, compiled.wave_size, kc.expected_wave);
            return 1;
        }
        if (compiled.config.num_vgprs == 0 || compiled.config.num_sgprs == 0 ||
            compiled.config.scratch_bytes_per_wave != 0) {
            std::fprintf(stderr, "FAIL: %s/%s bad ac_shader_config vgpr=%u sgpr=%u scratch=%u\n",
                         family_name, kc.name, compiled.config.num_vgprs,
                         compiled.config.num_sgprs, compiled.config.scratch_bytes_per_wave);
            return 1;
        }
        if (compiled.disasm.find("s_endpgm") == std::string::npos ||
            compiled.disasm.find(kc.expected_isa_substr) == std::string::npos) {
            std::fprintf(stderr, "FAIL: %s/%s disasm missing '%s':\n%s\n",
                         family_name, kc.name, kc.expected_isa_substr, compiled.disasm.c_str());
            return 1;
        }
        if ((std::strcmp(kc.name, "simd_fill_default_width_kernel") == 0 ||
             std::strcmp(kc.name, "simd_fill_u32_kernel") == 0 ||
             std::strcmp(kc.name, "simd_fill_v4f16_kernel") == 0) &&
            compiled.disasm.find("v_mul_hi_u32") != std::string::npos) {
            std::fprintf(stderr,
                         "FAIL: %s/%s retained software integer division for subgroup width:\n%s\n",
                         family_name, kc.name, compiled.disasm.c_str());
            return 1;
        }

        std::printf("PASS [E2E AIR->NIR->ACO %s %s]: wave=%u vgpr=%u sgpr=%u lds=%u scratch=%u "
                    "ssbo_loads=%u ubo_loads=%u code_dw=%zu\n",
                    family_name, kc.name, compiled.wave_size,
                    compiled.config.num_vgprs, compiled.config.num_sgprs,
                    compiled.config.lds_size, compiled.config.scratch_bytes_per_wave,
                    ssbo_loads, ubo_loads, compiled.code.size());
    }
    return 0;
}

static int run_section1_intrinsics_for_family(const std::vector<uint8_t> &mtlb_bytes,
                                              enum radeon_family family,
                                              const char *family_name) {
    struct radeon_info rad_info = {};
    nir_shader_compiler_options nir_opts = {};
    if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
        std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(%s)\n", family_name);
        return 1;
    }

    gm::air::MtlbArchive arch;
    std::string err;
    if (!gm::air::parse_mtlb(mtlb_bytes.data(), mtlb_bytes.size(), true, arch, err)) {
        std::fprintf(stderr, "FAIL: parse_mtlb(%s): %s\n", family_name, err.c_str());
        return 1;
    }

    const auto *fn = arch.find_function("section1_intrinsics_kernel");
    if (!fn || !fn->has_bitcode) {
        std::fprintf(stderr, "FAIL: %s missing kernel section1_intrinsics_kernel in MTLB\n",
                     family_name);
        return 1;
    }

    gm::air::AirModule mod;
    if (!gm::air::parse_air_bitcode(fn->bitcode_ptr, fn->bitcode_size, mod, err)) {
        std::fprintf(stderr, "FAIL: parse_air_bitcode(%s/section1_intrinsics_kernel): %s\n",
                     family_name, err.c_str());
        return 1;
    }
    if (!gm::air::parse_air_metadata(mod, err)) {
        std::fprintf(stderr, "FAIL: parse_air_metadata(%s/section1_intrinsics_kernel): %s\n",
                     family_name, err.c_str());
        return 1;
    }

    const gm::air::AirEntryPointMeta *entry = nullptr;
    for (const auto &e : mod.entries) {
        if (e.func_name == "section1_intrinsics_kernel") {
            entry = &e;
            break;
        }
    }
    if (!entry) {
        std::fprintf(stderr, "FAIL: %s missing AirEntryPointMeta for section1_intrinsics_kernel\n",
                     family_name);
        return 1;
    }

    gm::air::GmAirCompilerOptions comp_opts;
    comp_opts.nir_options = &nir_opts;
    comp_opts.max_shared_memory_bytes = 65536u;
    comp_opts.default_wave_size = 64u;
    comp_opts.simdgroup_wave_size = 32u;

    gm::air::GmAirLoweringOptions lopts;
    lopts.bindless = true;
    lopts.allow_fp16 = true;
    gm::air::GmAirNirOutput lowered = gm::air::lower_air_to_nir(comp_opts, mod, *entry, lopts);
    if (lowered.status != gm::air::GM_AIR_OK || !lowered.nir) {
        std::fprintf(stderr, "FAIL: lower_air_to_nir(%s/section1_intrinsics_kernel): status=%d err=%s\n",
                     family_name, static_cast<int>(lowered.status),
                     lowered.error_detail.c_str());
        return 1;
    }

    nir_shader *nir = lowered.nir;
    gm_mesa_cleanup_air_nir(nir);
    nir_validate_shader(nir, "test_air_to_aco_e2e: section1 post-air-cleanup");

    StageTableComputeArgs args = make_stage_table_args(rad_info);
    if (!gm_mesa_lower_stage_table_descriptors(nir, &args.ac, args.stage_table_va)) {
        std::fprintf(stderr, "FAIL: %s/section1_intrinsics_kernel stage table descriptor lowering made no progress\n",
                     family_name);
        ralloc_free(nir);
        return 1;
    }
    nir_validate_shader(nir, "test_air_to_aco_e2e: section1 post-stage-table");

    gm_aco_compute_compile_options copts;
    copts.family = family;
    copts.requires_simdgroup_32 = lowered.meta.requires_simdgroup_32;
    copts.record_asm = true;

    gm_aco_compiled_shader compiled =
        gm_mesa_compile_compute_nir(nir, &rad_info, &args.ac, copts);
    ralloc_free(nir);

    if (!compiled.ok) {
        std::fprintf(stderr, "FAIL: %s/section1_intrinsics_kernel ACO compile failed: %s\n",
                     family_name, compiled.error.c_str());
        return 1;
    }
    if (compiled.code.empty()) {
        std::fprintf(stderr, "FAIL: %s/section1_intrinsics_kernel emitted empty ACO code\n",
                     family_name);
        return 1;
    }

    const std::string &dasm = compiled.disasm;
    const bool has_endpgm = dasm.find("s_endpgm") != std::string::npos;
    const bool has_mul_hi = dasm.find("mul_hi") != std::string::npos;
    const bool has_cmpswap = dasm.find("cmpswap") != std::string::npos;
    const bool has_log = dasm.find("log") != std::string::npos;
    const bool has_sqrt = dasm.find("sqrt") != std::string::npos;
    const bool has_permlane = dasm.find("permlane") != std::string::npos;
    const bool has_bpermute = dasm.find("bpermute") != std::string::npos;
    const bool has_shuffle = dasm.find("shuffle") != std::string::npos;
    const bool has_quad_swizzle = has_permlane || has_bpermute || has_shuffle;

    std::printf("PASS [SECTION1 AIR->NIR->ACO %s]: wave=%u vgpr=%u sgpr=%u lds=%u scratch=%u "
                "code_dw=%zu endpgm=%d mul_hi=%d cmpswap=%d log=%d sqrt=%d permlane=%d "
                "bpermute=%d shuffle=%d quad_swizzle=%d\n",
                family_name, compiled.wave_size, compiled.config.num_vgprs,
                compiled.config.num_sgprs, compiled.config.lds_size,
                compiled.config.scratch_bytes_per_wave, compiled.code.size(),
                has_endpgm ? 1 : 0, has_mul_hi ? 1 : 0, has_cmpswap ? 1 : 0,
                has_log ? 1 : 0, has_sqrt ? 1 : 0, has_permlane ? 1 : 0,
                has_bpermute ? 1 : 0, has_shuffle ? 1 : 0, has_quad_swizzle ? 1 : 0);

    if (!has_endpgm || !has_mul_hi || !has_cmpswap || !has_quad_swizzle) {
        std::fprintf(stderr,
                     "FAIL: %s/section1_intrinsics_kernel disasm missing required mnemonic(s): "
                     "endpgm=%d mul_hi=%d cmpswap=%d quad_swizzle=%d\n%s\n",
                     family_name, has_endpgm ? 1 : 0, has_mul_hi ? 1 : 0,
                     has_cmpswap ? 1 : 0, has_quad_swizzle ? 1 : 0, dasm.c_str());
        return 1;
    }
    return 0;
}

// Test 2: Cooperative Matrix / GFX12 WMMA Offline Codegen Proof (FP16 & BF16 16x16x16)
struct WmmaComputeArgs {
    struct ac_shader_args ac = {};
    struct ac_arg a_va = {};
    struct ac_arg b_va = {};
    struct ac_arg c_va = {};
    struct ac_arg d_va = {};
};

static WmmaComputeArgs make_wmma_args(const struct radeon_info &rad_info) {
    WmmaComputeArgs out;
    ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.a_va);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.b_va);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.c_va);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.d_va);
    if (rad_info.compiler_info.local_invocation_ids_packed) {
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_ids_packed);
    } else {
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_x);
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_y);
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_z);
    }
    return out;
}

static nir_shader *build_wmma_16x16x16_nir(const nir_shader_compiler_options *nir_opts,
                                           const WmmaComputeArgs &args,
                                           enum glsl_base_type ab_elem_type,
                                           const char *shader_name) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts, "%s", shader_name);
    b.shader->info.workgroup_size[0] = 32;
    b.shader->info.workgroup_size[1] = 1;
    b.shader->info.workgroup_size[2] = 1;
    b.shader->info.cs.has_cooperative_matrix = true;

    struct glsl_cmat_description desc_a = {};
    desc_a.element_type = ab_elem_type;
    desc_a.scope = SCOPE_SUBGROUP;
    desc_a.rows = 16;
    desc_a.cols = 16;
    desc_a.use = GLSL_CMAT_USE_A;

    struct glsl_cmat_description desc_b = {};
    desc_b.element_type = ab_elem_type;
    desc_b.scope = SCOPE_SUBGROUP;
    desc_b.rows = 16;
    desc_b.cols = 16;
    desc_b.use = GLSL_CMAT_USE_B;

    struct glsl_cmat_description desc_cd = {};
    desc_cd.element_type = GLSL_TYPE_FLOAT;
    desc_cd.scope = SCOPE_SUBGROUP;
    desc_cd.rows = 16;
    desc_cd.cols = 16;
    desc_cd.use = GLSL_CMAT_USE_ACCUMULATOR;

    nir_variable *var_a = nir_local_variable_create(b.impl, glsl_cmat_type(&desc_a), "mat_a");
    nir_variable *var_b = nir_local_variable_create(b.impl, glsl_cmat_type(&desc_b), "mat_b");
    nir_variable *var_c = nir_local_variable_create(b.impl, glsl_cmat_type(&desc_cd), "mat_c");
    nir_variable *var_d = nir_local_variable_create(b.impl, glsl_cmat_type(&desc_cd), "mat_d");

    nir_deref_instr *deref_a = nir_build_deref_var(&b, var_a);
    nir_deref_instr *deref_b = nir_build_deref_var(&b, var_b);
    nir_deref_instr *deref_c = nir_build_deref_var(&b, var_c);
    nir_deref_instr *deref_d = nir_build_deref_var(&b, var_d);

    nir_def *va_a = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &args.ac, args.a_va));
    nir_def *va_b = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &args.ac, args.b_va));
    nir_def *va_c = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &args.ac, args.c_va));
    nir_def *va_d = nir_pack_64_2x32(&b, ac_nir_load_arg(&b, &args.ac, args.d_va));

    const struct glsl_type *ab_scalar_t = glsl_scalar_type(ab_elem_type);
    const struct glsl_type *f32_scalar_t = glsl_float_type();

    nir_deref_instr *ptr_a = nir_build_deref_cast(&b, va_a, nir_var_mem_global, ab_scalar_t, 2);
    nir_deref_instr *ptr_b = nir_build_deref_cast(&b, va_b, nir_var_mem_global, ab_scalar_t, 2);
    nir_deref_instr *ptr_c = nir_build_deref_cast(&b, va_c, nir_var_mem_global, f32_scalar_t, 4);
    nir_deref_instr *ptr_d = nir_build_deref_cast(&b, va_d, nir_var_mem_global, f32_scalar_t, 4);

    nir_def *stride = nir_imm_int(&b, 16);
    nir_cmat_load(&b, &deref_a->def, &ptr_a->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
    nir_cmat_load(&b, &deref_b->def, &ptr_b->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
    nir_cmat_load(&b, &deref_c->def, &ptr_c->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

    nir_cmat_muladd(&b, &deref_d->def, &deref_a->def, &deref_b->def, &deref_c->def,
                    .saturate = false, .cmat_signed_mask = static_cast<nir_cmat_signed>(0));

    nir_cmat_store(&b, &ptr_d->def, &deref_d->def, stride,
                   .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

    return b.shader;
}

static int run_wmma_proof_for_family(enum radeon_family family, const char *family_name) {
    struct radeon_info rad_info = {};
    nir_shader_compiler_options nir_opts = {};
    if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
        std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(%s)\n", family_name);
        return 1;
    }

    WmmaComputeArgs args = make_wmma_args(rad_info);

    struct WmmaCase {
        const char *label;
        enum glsl_base_type elem_type;
        const char *expected_mnemonic;
    };
    const WmmaCase cases[] = {
        {"wmma_f16_16x16x16", GLSL_TYPE_FLOAT16, "v_wmma_f32_16x16x16_f16"},
        {"wmma_bf16_16x16x16", GLSL_TYPE_BFLOAT16, "v_wmma_f32_16x16x16_bf16"},
    };

    for (const auto &wc : cases) {
        nir_shader *nir = build_wmma_16x16x16_nir(&nir_opts, args, wc.elem_type, wc.label);
        gm_aco_compute_compile_options copts;
        copts.family = family;
        copts.requires_simdgroup_32 = true;
        copts.record_asm = true;

        gm_aco_compiled_shader compiled =
            gm_mesa_compile_compute_nir(nir, &rad_info, &args.ac, copts);
        ralloc_free(nir);

        if (!compiled.ok) {
            std::fprintf(stderr, "FAIL: %s/%s compile failed: %s\n",
                         family_name, wc.label, compiled.error.c_str());
            return 1;
        }
        if (compiled.wave_size != 32u) {
            std::fprintf(stderr, "FAIL: %s/%s expected wave_size=32, got %u\n",
                         family_name, wc.label, compiled.wave_size);
            return 1;
        }
        if (compiled.config.scratch_bytes_per_wave != 0) {
            std::fprintf(stderr, "FAIL: %s/%s unexpected scratch=%u\n",
                         family_name, wc.label, compiled.config.scratch_bytes_per_wave);
            return 1;
        }
        if (compiled.disasm.find(wc.expected_mnemonic) == std::string::npos) {
            std::fprintf(stderr, "FAIL: %s/%s disasm missing '%s':\n%s\n",
                         family_name, wc.label, wc.expected_mnemonic, compiled.disasm.c_str());
            return 1;
        }

        std::printf("PASS [WMMA %s %s]: mnemonic=%s wave=%u vgpr=%u sgpr=%u scratch=%u code_dw=%zu\n",
                    family_name, wc.label, wc.expected_mnemonic,
                    compiled.wave_size, compiled.config.num_vgprs,
                    compiled.config.num_sgprs, compiled.config.scratch_bytes_per_wave,
                    compiled.code.size());
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    if (test_bfloat_rte_conversion() != 0) return 1;
    std::string bc_path = "fixtures/air_e2e_kernels.bc";
    std::string section1_bc_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bc") == 0 && i + 1 < argc) {
            bc_path = argv[++i];
        } else if (std::strcmp(argv[i], "--section1-bc") == 0 && i + 1 < argc) {
            section1_bc_path = argv[++i];
        }
    }

    if (!section1_bc_path.empty()) {
        std::vector<uint8_t> raw_section1_bc;
        if (!read_file_bytes(section1_bc_path, raw_section1_bc)) {
            std::fprintf(stderr, "FAIL: unable to read AIR section1 intrinsics bitcode fixture: %s\n",
                         section1_bc_path.c_str());
            return 1;
        }

        const std::vector<uint8_t> section1_mtlb_bytes = build_mtlb_archive(
            {"section1_intrinsics_kernel"}, raw_section1_bc);

        glsl_type_singleton_init_or_ref();
        int rc = 0;
        if (run_section1_intrinsics_for_family(section1_mtlb_bytes, CHIP_GFX1200, "gfx1200") != 0)
            rc = 1;
        if (run_section1_intrinsics_for_family(section1_mtlb_bytes, CHIP_GFX1201, "gfx1201") != 0)
            rc = 1;
        glsl_type_singleton_decref();

        if (rc == 0)
            std::printf("ALL SECTION-1 INTRINSICS AIR->NIR->ACO GFX1200/GFX1201 TESTS PASSED!\n");
        return rc;
    }

    std::vector<uint8_t> raw_bc;
    if (!read_file_bytes(bc_path, raw_bc)) {
        std::fprintf(stderr, "FAIL: unable to read AIR bitcode fixture: %s\n", bc_path.c_str());
        return 1;
    }

    const std::vector<uint8_t> mtlb_bytes = build_mtlb_archive(
        {"vec_add_kernel", "loop_accum_kernel", "simd_ballot_kernel", "texture_feedback",
         "simd_fill_default_width_kernel", "simd_fill_u32_kernel", "simd_fill_v4f16_kernel",
         "bf16_convert_kernel", "wide_vec64_phi_spill_kernel", "agx3_yield_kernel"}, raw_bc);

    glsl_type_singleton_init_or_ref();

    const gm_mesa_abi_snapshot abi = gm_mesa_get_abi_snapshot();
    std::printf("E2E ABI: build=%s commit=%s hash=0x%016llx debug_val=%d\n",
                GARNET_MESA_BUILD_TYPE, GARNET_MESA_COMMIT,
                static_cast<unsigned long long>(abi.abi_hash),
                abi.debug_validation_enabled ? 1 : 0);

    if (run_air_e2e_for_family(mtlb_bytes, CHIP_GFX1200, "gfx1200") != 0)
        return 1;
    if (run_air_e2e_for_family(mtlb_bytes, CHIP_GFX1201, "gfx1201") != 0)
        return 1;
    if (run_wmma_proof_for_family(CHIP_GFX1200, "gfx1200") != 0)
        return 1;
    if (run_wmma_proof_for_family(CHIP_GFX1201, "gfx1201") != 0)
        return 1;

    glsl_type_singleton_decref();
    std::printf("ALL END-TO-END AIR->NIR->ACO GFX1200/GFX1201 & WMMA TESTS PASSED!\n");
    return 0;
}
