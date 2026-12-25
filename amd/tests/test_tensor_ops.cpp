// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// Tensor kernels, run on the host against plain loops: every address the lowered shader forms has
// to land in the registered tensors, and every result has to match.
#include "gm_air_metadata.h"
#include "gm_air_to_nir.h"
#include "gm_bitcode_reader.h"
#include "gm_mesa_aco_bridge.h"
#include "nir_group_eval.h"

#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>

namespace {

using gm_test::HostMemory;
using gm_test::NirGroupEval;

enum class El { F32, F16, BF16, I8, U8, I32, I4, U4, E4M3, E5M2 };

unsigned el_bits(El e) {
    switch (e) {
    case El::F32: case El::I32: return 32;
    case El::F16: case El::BF16: return 16;
    case El::I8: case El::U8: case El::E4M3: case El::E5M2: return 8;
    default: return 4;
    }
}

double decode(El e, uint32_t w);

uint32_t encode(El e, double v) {
    if (e == El::F16) return _mesa_float_to_half(float(v));
    if (e == El::F32 || e == El::BF16) {
        const float f = float(v);
        uint32_t w;
        std::memcpy(&w, &f, 4);
        if (e == El::F32) return w;
        const uint32_t up = (w & 0xffffu) > 0x8000u || ((w & 0xffffu) == 0x8000u && (w & 0x10000u));
        return (w >> 16) + up;
    }
    if (e == El::E5M2) return _mesa_float_to_half(float(v)) >> 8;
    if (e == El::E4M3) {
        for (uint32_t w = 0; w < 256; ++w)
            if (decode(e, w) == v) return w;
        return 0;
    }
    return uint32_t(int32_t(v));
}

double decode(El e, uint32_t w) {
    switch (e) {
    case El::F16: return _mesa_half_to_float(uint16_t(w));
    case El::BF16: w <<= 16; [[fallthrough]];
    case El::F32: {
        float f;
        std::memcpy(&f, &w, 4);
        return f;
    }
    case El::I8: return int8_t(w);
    case El::U8: return uint8_t(w);
    case El::I32: return int32_t(w);
    case El::I4: return int32_t(w << 28) >> 28;
    case El::U4: return w & 15u;
    case El::E5M2: return _mesa_half_to_float(uint16_t(w << 8));
    case El::E4M3: {
        const int exponent = (w >> 3) & 15, fraction = w & 7;
        const double magnitude = exponent ? std::ldexp(8 + fraction, exponent - 10) : std::ldexp(fraction, -9);
        return w & 128u ? -magnitude : magnitude;
    }
    }
    return 0;
}

// A device tensor with its GPU descriptor. Extents and strides are innermost first; strides count
// elements. The data block ends exactly behind the last element.
struct Tensor {
    HostMemory &mem;
    El el;
    std::vector<uint32_t> extent, stride;
    uint64_t desc, data;

    static uint64_t next_va() {
        static uint64_t va = 0x100000000ull;
        return va += 0x1000000ull;
    }

    Tensor(HostMemory &m, El e, std::vector<uint32_t> ext, std::vector<uint32_t> str = {}, uint32_t skew = 0)
        : mem(m), el(e), extent(std::move(ext)), stride(std::move(str)), desc(next_va()), data(next_va() + skew) {
        const uint32_t rank = uint32_t(extent.size());
        if (stride.empty())
            for (uint32_t d = 0, s = 1; d < rank; s *= extent[d++]) stride.push_back(s);
        size_t last = 0;
        for (uint32_t d = 0; d < rank; ++d) last += size_t(extent[d] - 1) * stride[d];
        const std::vector<uint8_t> bytes((last * el_bits(el)) / 8 + std::max(1u, el_bits(el) / 8), 0x5a);
        mem.add(data, bytes.data(), bytes.size());
        uint8_t raw[272] = {};
        const uint32_t element_bytes = el_bits(el) / 8;
        std::memcpy(raw, &data, 8);
        for (uint32_t d = 0; d < rank; ++d) {
            const uint32_t axis = rank - 1 - d;
            const uint64_t x = extent[d];
            const uint64_t s = el_bits(el) == 4 ? (d ? stride[d] / 2 : 0) : uint64_t(stride[d]) * element_bytes;
            std::memcpy(raw + 8 + axis * 8, &x, 8);
            std::memcpy(raw + 136 + axis * 8, &s, 8);
        }
        std::memcpy(raw + 264, &rank, 4);
        std::memcpy(raw + 268, &element_bytes, 4);
        mem.add(desc, raw, sizeof(raw));
    }

    uint8_t *cell(std::initializer_list<uint32_t> at) {
        size_t index = 0, d = 0;
        for (uint32_t i : at) index += size_t(i) * stride[d++];
        nibble_ = index & 1;
        return mem.at(data + index * el_bits(el) / 8, std::max(1u, el_bits(el) / 8));
    }
    void set(std::initializer_list<uint32_t> at, double v) {
        uint8_t *p = cell(at);
        const uint32_t w = encode(el, v);
        if (el_bits(el) == 4) *p = nibble_ ? (*p & 15u) | (w & 15u) << 4 : (*p & 0xf0u) | (w & 15u);
        else std::memcpy(p, &w, el_bits(el) / 8);
    }
    double get(std::initializer_list<uint32_t> at) {
        const uint8_t *p = cell(at);
        uint32_t w = 0;
        std::memcpy(&w, p, std::max(1u, el_bits(el) / 8));
        return decode(el, el_bits(el) == 4 ? (nibble_ ? w >> 4 : w & 15u) : w);
    }
    // Small integers keep every product and sum exact in FP32; a divisor makes them depend on the order.
    void fill(uint32_t seed, double divisor = 1) {
        const bool is_unsigned = el == El::U8 || el == El::U4;
        const int span = el_bits(el) == 4 ? 7 : 9;
        for (uint32_t y = 0; y < extent[1]; ++y)
            for (uint32_t x = 0; x < extent[0]; ++x)
                set({x, y}, (int((x * 7 + y * 13 + x * y + seed) % span) - (is_unsigned ? 0 : span / 2)) / divisor);
    }

private:
    bool nibble_ = false;
};

struct Suite {
    int &pass, &fail;
    gm::air::AirModule mod;
    struct radeon_info info = {};
    nir_shader_compiler_options nir_options = {};

    bool check(bool ok, const std::string &what) {
        ++(ok ? pass : fail);
        if (!ok) std::fprintf(stderr, "FAIL: tensor ops: %s\n", what.c_str());
        return ok;
    }
    bool open(const char *path) {
        std::ifstream f(path, std::ios::binary);
        const std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(f), {});
        std::string err;
        return check(gm_mesa_init_gfx12_target(CHIP_GFX1200, &info, &nir_options) &&
                         gm::air::parse_air_bitcode(bytes.data(), bytes.size(), mod, err) &&
                         gm::air::parse_air_metadata(mod, err),
                     std::string(path) + ": " + err);
    }

    // Lowers `name`, runs `groups` threadgroups on the host, then checks that the backend compiles it.
    // `payload` is the object data that a mesh function reads.
    bool run(const char *name, uint32_t threads, uint32_t gx, uint32_t gy, HostMemory &mem,
             const std::vector<uint64_t> &slots, const std::function<void(const NirGroupEval &)> &inspect = {},
             const std::vector<uint8_t> *payload = nullptr) {
        for (const auto &entry : mod.entries) {
            if (entry.func_name != name) continue;
            gm::air::GmAirCompilerOptions copts;
            copts.nir_options = &nir_options;
            gm::air::GmAirLoweringOptions lopts;
            lopts.bindless = lopts.tier2_argbuf = true;
            if (entry.stage == gm::air::AirStage::Compute) {
                lopts.local_size_override[0] = threads;
                lopts.local_size_override[1] = lopts.local_size_override[2] = 1;
            }
            auto lowered = gm::air::lower_air_to_nir(copts, mod, entry, lopts);
            if (!check(lowered.nir != nullptr, std::string(name) + ": " + lowered.error_detail)) return false;
            std::vector<uint8_t> table(256, 0);
            std::memcpy(table.data(), slots.data(), std::min<size_t>(slots.size(), 31) * 8);
            NirGroupEval eval(lowered.nir, mem, table, slots);
            if (payload) eval.payload = *payload;
            for (uint32_t y = 0; y < gy; ++y)
                for (uint32_t x = 0; x < gx; ++x)
                    if (!eval.run(x, y))
                        return check(false, std::string(name) + " group " + std::to_string(x) + "," +
                                                std::to_string(y) + ": " + eval.error);
            if (inspect) inspect(eval);
            if (entry.stage != gm::air::AirStage::Compute) return true;
            gm_aco_compute_compile_options aco;
            aco.family = info.family;
            const auto shader = gm_mesa_compile_compute_nir_gfx12(lowered.nir, &info, aco);
            return check(shader.ok, std::string(name) + ": " + shader.error) &&
                   check(!lowered.meta.requires_simdgroup_32 || shader.wave_size == 32,
                         std::string(name) + " must compile as Wave32") &&
                   check(!shader.config.scratch_bytes_per_wave, std::string(name) + " uses scratch memory");
        }
        return check(false, std::string(name) + " is missing");
    }

    void reject(const char *name, const char *why) {
        for (const auto &entry : mod.entries) {
            if (entry.func_name != name) continue;
            gm::air::GmAirCompilerOptions copts;
            copts.nir_options = &nir_options;
            gm::air::GmAirLoweringOptions lopts;
            lopts.bindless = lopts.tier2_argbuf = true;
            const auto lowered = gm::air::lower_air_to_nir(copts, mod, entry, lopts);
            check(!lowered.nir && lowered.error_detail.find(why) != std::string::npos,
                  std::string(name) + " has to be rejected: " + lowered.error_detail);
            return;
        }
        check(false, std::string(name) + " is missing");
    }
};

struct Product {
    const char *name;
    El a, b, c;
    uint32_t m, n, k; // tile; k = 0 follows the operands
    bool ta, tb, accumulate, wmma;
    uint32_t threads;
};

constexpr Product kProducts[] = {
    {"mm_h4", El::F16, El::F16, El::F32, 64, 32, 0, false, false, false, true, 128},
    {"mm_tl", El::F16, El::F16, El::F16, 32, 32, 0, true, false, true, true, 32},
    {"mm_tltr", El::BF16, El::BF16, El::BF16, 48, 32, 32, true, true, false, true, 64},
    {"mm_small", El::F16, El::F16, El::F32, 8, 16, 16, false, false, false, true, 32},
    {"mm_i8", El::I8, El::I8, El::I32, 32, 16, 0, false, false, true, true, 32},
    {"mm_u8", El::U8, El::U8, El::I32, 16, 32, 0, false, true, false, true, 64},
    {"mm_i8i4", El::I8, El::I4, El::I32, 32, 32, 0, false, false, false, true, 32},
    {"mm_hu4", El::F16, El::U4, El::F32, 16, 32, 0, false, true, false, true, 32},
    {"mm_bi8", El::BF16, El::I8, El::BF16, 32, 32, 0, false, false, true, true, 64},
    {"mm_f32", El::F32, El::F32, El::F32, 32, 32, 0, false, true, true, false, 64},
    {"mm_hb", El::F16, El::BF16, El::F32, 16, 16, 0, false, false, false, false, 32},
    {"mm_wide", El::F16, El::F16, El::F32, 96, 80, 0, false, false, false, true, 32},
    {"mm_st", El::F16, El::F16, El::F16, 4, 8, 16, false, true, true, false, 1},
};

// Tensor sizes of one product test: result rows x columns, shared axis, padding behind each row.
struct Shape { uint32_t m, n, k, pad, skew; };

void test_product(Suite &s, const Product &p, const Shape &shape) {
    HostMemory mem;
    auto make = [&](El e, uint32_t rows, uint32_t cols) {
        uint32_t stride = cols + shape.pad;
        if (el_bits(e) == 4) stride = (stride + 1) & ~1u;
        return Tensor(mem, e, {cols, rows}, {1, stride}, el_bits(e) == 4 ? 0 : shape.skew * el_bits(e) / 8);
    };
    Tensor a = p.ta ? make(p.a, shape.k, shape.m) : make(p.a, shape.m, shape.k);
    Tensor b = p.tb ? make(p.b, shape.n, shape.k) : make(p.b, shape.k, shape.n);
    Tensor c = make(p.c, shape.m, shape.n);
    // FP32 products add up along the shared axis with one rounding for each step.
    const bool ordered = p.a == El::F32 && p.b == El::F32 && p.c == El::F32;
    a.fill(3, ordered ? 7 : 1);
    b.fill(5, ordered ? 7 : 1);
    c.fill(1, ordered ? 7 : 1);
    const uint32_t gx = (shape.n + p.n - 1) / p.n, gy = (shape.m + p.m - 1) / p.m;
    std::vector<double> want(size_t(shape.m) * shape.n);
    const uint32_t k_end = p.k ? std::min(p.k, shape.k) : shape.k;
    for (uint32_t y = 0; y < shape.m; ++y)
        for (uint32_t x = 0; x < shape.n; ++x) {
            double sum = p.accumulate ? c.get({x, y}) : 0;
            for (uint32_t k = 0; k < k_end; ++k) {
                const double l = p.ta ? a.get({y, k}) : a.get({k, y}), r = p.tb ? b.get({k, x}) : b.get({x, k});
                sum = ordered ? std::fmaf(float(l), float(r), float(sum)) : sum + l * r;
            }
            want[size_t(y) * shape.n + x] = decode(p.c, encode(p.c, sum));
        }
    const std::vector<uint8_t> before = mem.blocks[c.data];
    const std::string label = std::string(p.name) + " " + std::to_string(shape.m) + "x" + std::to_string(shape.n) +
                              "x" + std::to_string(shape.k) + " pad " + std::to_string(shape.pad);
    const bool aligned = !shape.skew && !((shape.k + shape.pad) % 8) && !((shape.n + shape.pad) % 8);
    if (!s.run(p.name, p.threads, gx, gy, mem, {a.desc, b.desc, c.desc}, [&](const NirGroupEval &e) {
            s.check((e.matrix_muls != 0) == p.wmma, label + ": matrix instructions");
            if (p.wmma && !p.ta && !p.tb && p.a == p.b && aligned && shape.k >= 32 && shape.n >= 16)
                s.check(e.matrix_loads != 0, label + ": aligned blocks use block loads");
        }))
        return;
    size_t wrong = 0;
    for (uint32_t y = 0; y < shape.m; ++y)
        for (uint32_t x = 0; x < shape.n; ++x) {
            const double got = c.get({x, y}), expect = want[size_t(y) * shape.n + x];
            if (got != expect && !wrong++)
                std::fprintf(stderr, "%s: [%u,%u] is %g, expected %g\n", label.c_str(), x, y, got, expect);
        }
    s.check(!wrong, label + ": " + std::to_string(wrong) + " wrong elements");
    // The padding between rows belongs to somebody else.
    const std::vector<uint8_t> &after = mem.blocks[c.data];
    const size_t row = size_t(shape.n + shape.pad) * el_bits(p.c) / 8, used = size_t(shape.n) * el_bits(p.c) / 8;
    bool intact = true;
    for (size_t i = 0; i < after.size(); ++i) intact &= i % row < used || after[i] == before[i];
    s.check(intact, label + ": padding was written");
}

void test_cooperative(Suite &s) {
    for (uint32_t skew : {0u, 1u}) {
        HostMemory mem;
        const uint32_t m = 45, n = 30, k = 37;
        Tensor a(mem, El::F16, {k, m}, {1, k + 3}, skew * 2), b(mem, El::F16, {n, k}, {1, n + 2}, skew * 2);
        Tensor c(mem, El::F32, {n, m}), cols(mem, El::F32, {n}), rows(mem, El::F32, {m});
        a.fill(2);
        b.fill(4);
        if (!s.run("coop_cols", 32, 1, 1, mem, {a.desc, b.desc, c.desc, cols.desc, rows.desc})) return;
        std::vector<double> sums(n, 1.0);
        bool products = true, reduced = true;
        for (uint32_t y = 0; y < m; ++y) {
            double least = INFINITY;
            for (uint32_t x = 0; x < n; ++x) {
                double v = 0;
                for (uint32_t i = 0; i < k; ++i) v += a.get({i, y}) * b.get({x, i});
                products &= c.get({x, y}) == v;
                sums[x] += v;
                least = std::min(least, v);
            }
            // The tile has 48x32 elements. Those outside the operands multiply zeros and take part.
            reduced &= rows.get({y}) == std::min(least, 0.0) + y;
        }
        for (uint32_t x = 0; x < n; ++x) reduced &= cols.get({x}) == sums[x] + x;
        s.check(products, "cooperative destination");
        s.check(reduced, "cooperative reductions");
    }
    {
        HostMemory mem;
        Tensor a(mem, El::F16, {32, 32}), b(mem, El::F16, {32, 32}), c(mem, El::F32, {32, 32});
        a.fill(2);
        b.fill(4);
        if (!s.run("coop_inputs", 32, 1, 1, mem, {a.desc, b.desc, c.desc})) return;
        bool ok = true;
        for (uint32_t y = 0; y < 32; ++y)
            for (uint32_t x = 0; x < 32; ++x) {
                double v = 0; // the right operand is transposed; coordinates are those of its tensor
                for (uint32_t k = 0; k < 32; ++k)
                    v += (a.get({k, y}) + (k == y)) * (b.get({k, x}) + (k == 2 * x));
                ok &= c.get({x, y}) == v;
            }
        s.check(ok, "cooperative inputs");
    }
    {
        HostMemory mem;
        Tensor a(mem, El::F16, {20, 32}), b(mem, El::F16, {32, 20}), w(mem, El::F16, {16, 32}), c(mem, El::F32, {16, 32});
        a.fill(2);
        b.fill(4);
        w.fill(1);
        if (!s.run("coop_chain", 32, 1, 1, mem, {a.desc, b.desc, w.desc, c.desc})) return;
        bool ok = true;
        for (uint32_t y = 0; y < 32; ++y)
            for (uint32_t x = 0; x < 16; ++x) {
                double v = 0;
                for (uint32_t j = 0; j < 32; ++j)
                    for (uint32_t k = 0; k < 20; ++k) v += a.get({k, y}) * b.get({j, k}) * w.get({x, j});
                ok &= c.get({x, y}) == v;
            }
        s.check(ok, "a product reused as the left operand");
    }
}

void test_views(Suite &s) {
    HostMemory mem;
    Tensor a(mem, El::F32, {5, 4, 3}, {1, 8, 40}), b(mem, El::F16, {4, 6}, {1, 5}), n(mem, El::F32, {3, 2}, {1, 4});
    for (uint32_t z = 0; z < 3; ++z)
        for (uint32_t y = 0; y < 4; ++y)
            for (uint32_t x = 0; x < 5; ++x) a.set({x, y, z}, x + 10 * y + 100 * z);
    b.fill(0);
    for (uint32_t y = 0; y < 2; ++y)
        for (uint32_t x = 0; x < 3; ++x) n.set({x, y}, x + 10 * y + 500);
    const uint64_t q = Tensor::next_va(), f = Tensor::next_va();
    const std::vector<uint8_t> zeros(256, 0);
    mem.add(q, zeros.data(), 56);
    mem.add(f, zeros.data(), 36);
    double b00 = b.get({0, 0}), b05 = b.get({0, 5});
    if (s.run("views", 32, 1, 1, mem, {a.desc, b.desc, q, f, n.desc})) {
        const int32_t ints[14] = {5, 4, 3, 1, 8, 40, 4, 2, 2, 2, 40, 0, 3, 4};
        const float floats[9] = {121, 121, 133, 0, 0, 512, 11, 12, 13};
        const bool same = !std::memcmp(mem.at(q, 56), ints, 56);
        s.check(same, "tensor queries");
        if (!same)
            for (int i = 0; i < 14; ++i) std::fprintf(stderr, "q[%d]=%d want %d\n", i, reinterpret_cast<int32_t *>(mem.at(q, 56))[i], ints[i]);
        const auto *got = reinterpret_cast<const float *>(mem.at(f, 36));
        for (int i = 0; i < 9; ++i) s.check(got[i] == floats[i], "tensor read " + std::to_string(i) + ": " + std::to_string(got[i]));
        s.check(b.get({1, 1}) == 7 && b.get({2, 1}) == 8 && b.get({3, 0}) == 1 && b.get({3, 2}) == 9 &&
                    b.get({0, 0}) == b00 && b.get({0, 5}) == b05,
                "tensor writes stay inside");
    }

    HostMemory four;
    Tensor packed(four, El::I4, {10, 6}, {1, 16});
    const uint64_t sizes = Tensor::next_va();
    four.add(sizes, zeros.data(), 16);
    if (s.run("packed_query", 32, 1, 1, four, {packed.desc, sizes})) {
        const int32_t expected[4] = {10, 6, 1, 16};
        s.check(!std::memcmp(four.at(sizes, 16), expected, 16), "packed tensor queries");
    }

    HostMemory inl;
    Tensor t(inl, El::F16, {32, 3});
    t.fill(0);
    const uint64_t p = Tensor::next_va(), o = Tensor::next_va();
    float data[26], out[49] = {};
    for (int i = 0; i < 26; ++i) data[i] = float(i);
    inl.add(p, data, sizeof(data));
    inl.add(o, out, sizeof(out));
    if (s.run("inline_strided", 64, 1, 1, inl, {p, o, t.desc})) {
        std::memcpy(out, inl.at(o, sizeof(out)), sizeof(out));
        std::memcpy(data, inl.at(p, sizeof(data)), sizeof(data));
        bool ok = true;
        for (int i = 0; i < 12; ++i) ok &= out[i] == float(2 * (i % 3) + 7 * (i / 3) + 200 + 7000);
        s.check(ok, "strided inline tensor");
        s.check(out[12] == 2 && out[13] == 2 && out[14] == 0 && out[15] == 0 && data[25] == 42 && data[0] == 0,
                "inline tensor bounds");
        ok = true;
        for (int i = 0; i < 32; ++i) ok &= out[16 + i] == float(i / 8 + 8 * (i % 8));
        s.check(ok, "threadgroup inline tensor");
        s.check(out[48] == 32003 && t.get({31, 1}) == 31 && t.get({5, 1}) == 5, "bound tensor beside inline tensors");
    }

    HostMemory args;
    Tensor x(args, El::F32, {16, 16}, {1, 17}), y(args, El::F16, {16, 16}, {1, 18}), w(args, El::F16, {16, 16});
    x.fill(1);
    y.fill(2);
    w.fill(3);
    std::vector<float> scale(32, 2.0f);
    const uint64_t sp = Tensor::next_va(), table = Tensor::next_va();
    args.add(sp, scale.data(), 128);
    const uint64_t fields[3] = {x.desc, sp, y.desc};
    args.add(table, fields, sizeof(fields));
    std::vector<double> transposed;
    for (uint32_t j = 0; j < 16; ++j)
        for (uint32_t i = 0; i < 16; ++i) transposed.push_back(x.get({j, i}) + 18);
    if (s.run("argbuf", 32, 1, 1, args, {table})) {
        bool ok = true;
        for (uint32_t i = 0; i < 16; ++i) ok &= y.get({i, 0}) == transposed[i];
        s.check(ok, "tensors in an argument buffer");
    }
    y.fill(2);
    if (s.run("argbuf_mm", 32, 1, 1, args, {table, w.desc})) {
        bool ok = true;
        for (uint32_t r = 0; r < 16; ++r)
            for (uint32_t c = 0; c < 16; ++c) {
                double v = 0;
                for (uint32_t k = 0; k < 16; ++k) v += y.get({k, r}) * w.get({c, k});
                ok &= x.get({c, r}) == v;
            }
        s.check(ok, "matmul on argument buffer tensors");
    }
    // A null handle reads zeros and drops writes.
    const uint64_t null_fields[3] = {0, sp, y.desc};
    args.add(table, null_fields, sizeof(null_fields));
    args.add(sp, scale.data(), 128);
    y.fill(2);
    if (s.run("argbuf", 32, 1, 1, args, {table})) s.check(y.get({3, 0}) == 2, "null tensor in an argument buffer");
}

// One kernel with every form at once: argument buffer operands, slices whose last tile is partial, an
// inline threadgroup result, a packed operand and a cooperative result over two simdgroups.
void test_combined(Suite &s) {
    constexpr uint32_t M = 40, N = 45, K = 37;
    HostMemory mem;
    Tensor a(mem, El::F16, {K, M}, {1, K + 3}), b(mem, El::F16, {N, K}, {1, N + 3}), q(mem, El::I4, {N + 1, K}, {1, 256});
    Tensor c(mem, El::F32, {N, M}, {1, N + 3}), d(mem, El::F32, {N, M}, {1, N + 3});
    a.fill(1);
    b.fill(2);
    q.fill(3);
    const float scale = 2, none[4] = {};
    const uint64_t scale_va = Tensor::next_va(), table = Tensor::next_va(), sum = Tensor::next_va();
    const uint64_t fields[3] = {a.desc, scale_va, c.desc};
    mem.add(scale_va, &scale, sizeof(scale));
    mem.add(table, fields, sizeof(fields));
    mem.add(sum, none, sizeof(none));
    if (!s.run("products", 64, 2, 2, mem, {table, b.desc, q.desc, d.desc, sum})) return;
    bool first = true, second = true;
    for (uint32_t y = 0; y < M; ++y)
        for (uint32_t x = 0; x < N; ++x) {
            double v = 0, w = 0;
            for (uint32_t k = 0; k < K; ++k) {
                v += a.get({k, y}) * b.get({x, k});
                w += a.get({k, y}) * q.get({x, k});
            }
            first &= c.get({x, y}) == 2 * v + M;
            second &= d.get({x, y}) == std::max(w, 0.0) + x % 32 + 2 * (y % 32);
        }
    s.check(first, "combined kernel: inline result");
    s.check(second, "combined kernel: packed cooperative result");
    float sizes[3];
    std::memcpy(sizes, mem.at(sum, sizeof(sizes)), sizeof(sizes));
    s.check(sizes[0] == N + 1 && sizes[1] == 256 && sizes[2] == M, "combined kernel: queries");
}

// Five layers of 64x64 weights over threadgroup scratch: several products per kernel, one source
// slice and element access on the same bound tensors.
void test_fused_mlp(Suite &s) {
    constexpr uint32_t W = 64, L = 5, B = 64;
    HostMemory mem;
    Tensor x(mem, El::BF16, {W, B}), y(mem, El::F32, {W, B});
    x.fill(1);
    std::vector<std::unique_ptr<Tensor>> w;
    std::vector<float> bias(W * L);
    for (uint32_t l = 0; l < L; ++l) {
        w.push_back(std::make_unique<Tensor>(mem, El::BF16, std::vector<uint32_t>{W, W}));
        for (uint32_t r = 0; r < W; ++r)
            for (uint32_t c = 0; c < W; ++c)
                w[l]->set({c, r}, r == (c + 7 * l) % W ? 1.0 : r == (c + 13 * l + 1) % W ? -0.5 : 0.0);
        for (uint32_t c = 0; c < W; ++c) bias[l * W + c] = c % 4 ? -0.25f : 0.25f;
    }
    const uint64_t bias_va = Tensor::next_va(), mask_va = Tensor::next_va();
    mem.add(bias_va, bias.data(), bias.size() * 4);
    std::vector<uint8_t> mask(size_t(L) * B * W, 7);
    mem.add(mask_va, mask.data(), mask.size());

    std::vector<double> h(B * W), next(B * W);
    for (uint32_t r = 0; r < B; ++r)
        for (uint32_t c = 0; c < W; ++c) h[r * W + c] = x.get({c, r});
    for (uint32_t l = 0; l < L; ++l) {
        for (uint32_t r = 0; r < B; ++r)
            for (uint32_t c = 0; c < W; ++c) {
                double v = 0;
                for (uint32_t k = 0; k < W; ++k) v += h[r * W + k] * w[l]->get({c, k});
                v = double(float(v) + bias[l * W + c]);
                mask[(size_t(l) * B + r) * W + c] = v > 0;
                next[r * W + c] = v > 0 ? (l + 1 < L ? decode(El::BF16, encode(El::BF16, v)) : v) : 0;
            }
        std::swap(h, next);
    }
    std::vector<uint64_t> slots = {x.desc};
    for (auto &t : w) slots.push_back(t->desc);
    slots.insert(slots.end(), {bias_va, y.desc, mask_va});
    if (s.run("fused_mlp_forward", 128, 1, B / 32, mem, slots)) {
        bool ok = true;
        for (uint32_t r = 0; r < B; ++r)
            for (uint32_t c = 0; c < W; ++c) ok &= y.get({c, r}) == h[r * W + c];
        s.check(ok, "fused forward pass");
        s.check(!std::memcmp(mem.at(mask_va, mask.size()), mask.data(), mask.size()), "fused forward mask");
    }

    for (uint32_t r = 0; r < B; ++r)
        for (uint32_t c = 0; c < W; ++c) h[r * W + c] = x.get({c, r});
    for (int l = L - 1; l >= 0; --l) {
        for (uint32_t r = 0; r < B; ++r)
            for (uint32_t k = 0; k < W; ++k) {
                double v = 0;
                for (uint32_t c = 0; c < W; ++c)
                    if (mask[(size_t(l) * B + r) * W + c]) v += h[r * W + c] * w[l]->get({c, k});
                next[r * W + k] = l ? decode(El::BF16, encode(El::BF16, v)) : v;
            }
        std::swap(h, next);
    }
    slots = {x.desc};
    for (auto &t : w) slots.push_back(t->desc);
    slots.insert(slots.end(), {mask_va, y.desc});
    if (s.run("fused_mlp_backward", 128, 1, B / 32, mem, slots)) {
        bool ok = true;
        for (uint32_t r = 0; r < B; ++r)
            for (uint32_t c = 0; c < W; ++c) ok &= y.get({c, r}) == h[r * W + c];
        s.check(ok, "fused backward pass");
    }
}

// Cooperative operands of every kind of product, and runs that carry extents and scale factors.
void test_operand_forms(Suite &s) {
    struct Form {
        const char *name;
        El a, b, c;
        uint32_t m, n, k, threads;
        bool tb, accumulate, matrix;
    };
    for (const Form &f : {
             Form{"cin_f32", El::F32, El::F32, El::F32, 40, 24, 32, 32, false, false, false},
             {"cin_f32x4", El::F32, El::F32, El::F32, 64, 64, 48, 128, true, false, false},
             {"cin_h4", El::F16, El::F16, El::F32, 64, 48, 32, 128, false, false, true},
             {"cin_left", El::F16, El::F32, El::F32, 32, 32, 32, 64, false, false, false},
             {"cin_right", El::BF16, El::F16, El::F16, 32, 40, 32, 32, false, true, false},
             {"cin_i8", El::I8, El::U8, El::I32, 32, 32, 32, 64, false, false, true},
             {"v2_h", El::F16, El::F16, El::F32, 32, 32, 0, 32, false, false, true},
             {"v2_e4m3", El::E4M3, El::E4M3, El::F32, 32, 32, 32, 32, false, false, true},
             {"v2_e5m2", El::E5M2, El::E5M2, El::F32, 32, 32, 32, 64, false, false, true},
         }) {
        for (uint32_t cut : {0u, 5u}) { // tensors that fill the tile, and smaller ones
            HostMemory mem;
            const uint32_t m = f.m - cut, n = f.n - cut, k = (f.k ? f.k : 32) - cut;
            Tensor a(mem, f.a, {k, m}, {1, k + cut + 1}), c(mem, f.c, {n, m}, {1, n + cut});
            Tensor b = f.tb ? Tensor(mem, f.b, {k, n}, {1, k + cut}) : Tensor(mem, f.b, {n, k}, {1, n + cut});
            const bool ordered = f.a == El::F32 && f.b == El::F32 && f.c == El::F32;
            a.fill(2, ordered ? 7 : 1);
            b.fill(6, ordered ? 7 : 1);
            c.fill(3);
            std::vector<double> want;
            for (uint32_t y = 0; y < m; ++y)
                for (uint32_t x = 0; x < n; ++x) {
                    double v = f.accumulate ? c.get({x, y}) : 0;
                    for (uint32_t i = 0; i < k; ++i) {
                        const double l = a.get({i, y}), r = f.tb ? b.get({i, x}) : b.get({x, i});
                        v = ordered ? std::fmaf(float(l), float(r), float(v)) : v + l * r;
                    }
                    want.push_back(v);
                }
            const std::string label = std::string(f.name) + (cut ? " with smaller tensors" : "");
            if (!s.run(f.name, f.threads, 1, 1, mem, {a.desc, b.desc, c.desc}, [&](const NirGroupEval &e) {
                    s.check((e.matrix_muls != 0) == f.matrix, label + ": matrix instructions");
                }))
                continue;
            size_t wrong = 0;
            for (uint32_t y = 0; y < m; ++y)
                for (uint32_t x = 0; x < n; ++x)
                    if (c.get({x, y}) != want[size_t(y) * n + x] && !wrong++)
                        std::fprintf(stderr, "%s: [%u,%u] is %g, expected %g\n", label.c_str(), x, y, c.get({x, y}),
                                     want[size_t(y) * n + x]);
            s.check(!wrong, label + ": " + std::to_string(wrong) + " wrong elements");
        }
    }
    // Every finite 8-bit float value, times one.
    for (El e : {El::E4M3, El::E5M2}) {
        HostMemory mem;
        Tensor a(mem, e, {32, 32}), b(mem, e, {32, 32}), c(mem, El::F32, {32, 32});
        for (uint32_t y = 0; y < 32; ++y)
            for (uint32_t x = 0; x < 32; ++x) {
                const uint32_t code = y * 8 + x;
                const bool finite = e == El::E4M3 || (code & 0x7cu) != 0x7cu;
                *a.cell({x, y}) = uint8_t(x < 8 && finite ? code : 0);
                b.set({x, y}, x == y);
            }
        const bool e4 = e == El::E4M3;
        if (!s.run(e4 ? "v2_e4m3" : "v2_e5m2", e4 ? 32 : 64, 1, 1, mem, {a.desc, b.desc, c.desc})) continue;
        bool ok = true;
        for (uint32_t y = 0; y < 32; ++y)
            for (uint32_t x = 0; x < 32; ++x) ok &= c.get({x, y}) == a.get({x, y});
        s.check(ok, e4 ? "all e4m3 values" : "all e5m2 values");
    }
}

void test_later_forms(Suite &s) {
    HostMemory mem;
    Tensor f(mem, El::F32, {4, 3}, {1, 6}), i(mem, El::I4, {6, 3}, {1, 16}), u(mem, El::U4, {6, 3}, {1, 16});
    f.fill(1);
    i.fill(1);
    u.fill(2);
    const uint64_t data = Tensor::next_va(), o = Tensor::next_va();
    uint32_t words[14], result[9] = {};
    for (uint32_t w = 0; w < 14; ++w) words[w] = 100 + w;
    mem.add(data, words, sizeof(words));
    mem.add(o, result, sizeof(result));
    const double f21 = f.get({2, 1}), i21 = i.get({2, 1}), u31 = u.get({3, 1});
    if (!s.run("later", 1, 1, 1, mem, {f.desc, i.desc, u.desc, data, o})) return;
    std::memcpy(result, mem.at(o, sizeof(result)), sizeof(result));
    s.check(result[0] == 4 && result[1] == 107 && result[2] == 3 && result[3] == 4 && result[4] == 6, "queries of the later version");
    s.check(decode(El::F32, result[5]) == f21 && int32_t(result[6]) == int32_t(i21) && result[7] == uint32_t(u31) && !result[8],
            "direct reads");
    s.check(f.get({3, 1}) == 6 && i.get({3, 1}) == -3 && i.get({2, 1}) == i21, "direct writes");
}

void test_convolution(Suite &s) {
    struct Case {
        const char *name;
        El a, w, c;
        uint32_t dst[4], src[4], kernel[2];
        int stride[2], dilation[2], offset[2];
        uint32_t threads;
        bool accumulate, edited, inexact = false;
    };
    for (const Case &v : {
             Case{"cv_f32", El::F32, El::F32, El::F32, {3, 5, 4, 2}, {2, 9, 7, 2}, {3, 2}, {2, 1}, {1, 2}, {-1, -1}, 32, false, false},
             {"cv_dyn", El::F16, El::F16, El::F16, {5, 6, 5, 2}, {3, 6, 5, 2}, {3, 3}, {1, 1}, {1, 1}, {-1, -1}, 48, false, false},
             {"cv_i8", El::I8, El::U8, El::I32, {4, 4, 4, 1}, {3, 6, 6, 1}, {3, 3}, {1, 1}, {1, 1}, {0, 0}, 1, true, false},
             {"cv_coop", El::BF16, El::BF16, El::F32, {4, 5, 5, 1}, {3, 5, 5, 1}, {3, 3}, {1, 1}, {1, 1}, {-1, -1}, 32, true, true},
             {"cv_dyn", El::F16, El::F16, El::F16, {19, 18, 3, 1}, {17, 18, 3, 1}, {3, 3}, {1, 1}, {1, 1}, {-1, -1}, 64, false, false},
             {"cv_f32", El::F32, El::F32, El::F32, {3, 5, 4, 2}, {2, 9, 7, 2}, {3, 2}, {2, 1}, {1, 2}, {-1, -1}, 32, false, false, true},
             {"cv_tile_f32", El::F32, El::F32, El::F32, {20, 37, 2, 2}, {6, 75, 3, 2}, {3, 2}, {2, 1}, {1, 2}, {-3, -1}, 64, false, false, true},
             {"cv_tile_f16", El::F16, El::F16, El::F32, {16, 24, 3, 1}, {32, 24, 3, 1}, {3, 3}, {1, 1}, {1, 1}, {-1, -1}, 64, true, false},
             {"cv_tile_i8", El::I8, El::U8, El::I32, {20, 16, 2, 1}, {5, 18, 3, 1}, {3, 2}, {1, 1}, {1, 1}, {-1, 0}, 32, true, false},
             {"cv_tile_mix", El::F16, El::BF16, El::F16, {36, 40, 1, 1}, {18, 40, 2, 1}, {2, 2}, {1, 1}, {1, 1}, {0, 0}, 32, false, false},
             {"cv_tile_coop", El::F16, El::F16, El::F32, {32, 32, 3, 1}, {16, 32, 3, 1}, {3, 3}, {1, 1}, {1, 1}, {-1, -1}, 64, true, true},
         }) {
        HostMemory mem;
        auto make = [&](El e, std::vector<uint32_t> ext, uint32_t seed) {
            Tensor t(mem, e, ext);
            for (uint32_t d = 0; d < ext[3]; ++d)
                for (uint32_t c = 0; c < ext[2]; ++c)
                    for (uint32_t b = 0; b < ext[1]; ++b)
                        for (uint32_t a = 0; a < ext[0]; ++a)
                            t.set({a, b, c, d}, (int((a * 5 + b * 3 + c * 7 + d + a * b + seed) % 9) - (e == El::U8 ? 0 : 4)) /
                                                    (v.inexact ? 7.0 : 1.0));
            return t;
        };
        Tensor a = make(v.a, {v.src[0], v.src[1], v.src[2], v.src[3]}, 1);
        Tensor w = make(v.w, {v.dst[0], v.src[0], v.kernel[0], v.kernel[1]}, 2);
        Tensor c = make(v.c, {v.dst[0], v.dst[1], v.dst[2], v.dst[3]}, 3);
        // Inexact sums also pin the order of the additions, and a tap outside the input must not turn an
        // infinite weight into NaN.
        if (v.inexact) w.set({1, 0, 0, 0}, INFINITY);
        std::vector<double> want;
        for (uint32_t n = 0; n < v.dst[3]; ++n)
            for (uint32_t y = 0; y < v.dst[2]; ++y)
                for (uint32_t x = 0; x < v.dst[1]; ++x)
                    for (uint32_t o = 0; o < v.dst[0]; ++o) {
                        double sum = v.accumulate ? c.get({o, x, y, n}) : 0;
                        for (uint32_t ky = 0; ky < v.kernel[1]; ++ky)
                            for (uint32_t kx = 0; kx < v.kernel[0]; ++kx) {
                                const int sx = int(x) * v.stride[0] + v.offset[0] + int(kx) * v.dilation[0];
                                const int sy = int(y) * v.stride[1] + v.offset[1] + int(ky) * v.dilation[1];
                                if (sx < 0 || sy < 0 || sx >= int(v.src[1]) || sy >= int(v.src[2])) continue;
                                for (uint32_t i = 0; i < v.src[0]; ++i) {
                                    const double p = a.get({i, uint32_t(sx), uint32_t(sy), n}), q = w.get({o, i, kx, ky});
                                    sum = v.inexact ? std::fmaf(float(p), float(q), float(sum)) : sum + p * q;
                                }
                            }
                        want.push_back(sum + (v.edited ? o + 100 * x : 0));
                    }
        if (!s.run(v.name, v.threads, 1, 1, mem, {a.desc, w.desc, c.desc})) continue;
        size_t at = 0, wrong = 0;
        for (uint32_t n = 0; n < v.dst[3]; ++n)
            for (uint32_t y = 0; y < v.dst[2]; ++y)
                for (uint32_t x = 0; x < v.dst[1]; ++x)
                    for (uint32_t o = 0; o < v.dst[0]; ++o, ++at)
                        if (c.get({o, x, y, n}) != want[at] && !(std::isnan(want[at]) && std::isnan(c.get({o, x, y, n}))) &&
                            !wrong++)
                            std::fprintf(stderr, "%s: [%u,%u,%u,%u] is %g, expected %g\n", v.name, o, x, y, n,
                                         c.get({o, x, y, n}), want[at]);
        s.check(!wrong, std::string(v.name) + ": " + std::to_string(wrong) + " wrong elements");
    }
}

// Packed tensors are read and written by the byte, two elements at a time.
void test_packed_access(Suite &s) {
    HostMemory mem;
    Tensor q(mem, El::I4, {16, 3}, {1, 24}), u(mem, El::U4, {16, 3}, {1, 16});
    q.fill(1);
    u.fill(2);
    const uint64_t o = Tensor::next_va();
    const std::vector<uint8_t> zeros(3 * 16 * 24, 0);
    mem.add(o, zeros.data(), zeros.size());
    auto byte = [](Tensor &t, uint32_t x, uint32_t y) -> uint32_t { return x < t.extent[0] && y < t.extent[1] ? *t.cell({x, y}) : 0; };
    if (s.run("i4acc", 32, 1, 1, mem, {q.desc, u.desc, o})) {
        bool ok = true;
        for (uint32_t i = 0; i < 16; ++i) {
            uint32_t got[6];
            std::memcpy(got, mem.at(o + i * 24, 24), 24);
            uint32_t four = 0;
            for (uint32_t e = 0; e < 4; ++e) four |= byte(q, i * 2 + 2 * e, 0) << (8 * e);
            ok &= got[0] == byte(q, i * 2, 0) && got[1] == byte(q, i * 2 + 2, 1) && got[2] == four &&
                  got[3] == byte(u, i * 2, 0) && got[4] == 16 && got[5] == 14;
        }
        s.check(ok, "packed reads");
    }
    if (s.run("i4wr", 32, 1, 1, mem, {q.desc, u.desc})) {
        bool ok = true;
        for (uint32_t x = 0; x < 16; x += 4)
            ok &= byte(q, x, 0) == ((x * 3) & 255) && byte(q, x + 2, 0) == x && byte(u, x, 0) == x && byte(u, x + 2, 0) == 0;
        s.check(ok, "packed writes");
    }
    HostMemory inl;
    std::vector<uint8_t> data(512);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i * 7);
    const uint64_t d = Tensor::next_va();
    inl.add(d, data.data(), data.size());
    Tensor b(inl, El::F32, {4, 4}), r(inl, El::F32, {32, 1});
    if (s.run("i4inl", 32, 1, 1, inl, {d, b.desc, r.desc})) {
        bool ok = true;
        for (uint32_t i = 0; i < 32; ++i) ok &= r.get({i, 0}) == double(data[32 + i]) + 0xcd + 64;
        s.check(ok, "packed inline tensors");
    }
}

// Bound tensors, tensors of an argument buffer and single-thread products in graphics stages.
void test_graphics(Suite &ops, Suite &s) {
    HostMemory mem;
    Tensor a(mem, El::F16, {16, 8}, {1, 18}), w(mem, El::F32, {8, 4}), b(mem, El::F16, {16, 16});
    a.fill(1);
    b.fill(2);
    const float k = 0.25f;
    const uint64_t kva = Tensor::next_va(), table = Tensor::next_va(), fields[2] = {a.desc, w.desc};
    mem.add(kva, &k, sizeof(k));
    mem.add(table, fields, sizeof(fields));
    auto pixels = [&](const char *what, const NirGroupEval &e, bool half, const std::function<void(uint32_t, uint32_t, double *)> &want) {
        bool ok = true;
        for (uint32_t y = 0; y < 4; ++y)
            for (uint32_t x = 0; x < 8; ++x) {
                const auto got = e.output(FRAG_RESULT_DATA0, y * 8 + x);
                double expect[4];
                want(x, y, expect);
                for (int c = 0; c < 4; ++c)
                    ok &= decode(half ? El::F16 : El::F32, half ? got[c].u16 : got[c].u32) == expect[c];
            }
        s.check(ok, what);
    };
    if (s.run("frag", 32, 1, 1, mem, {a.desc, w.desc, kva}, [&](const NirGroupEval &e) {
            pixels("tensor reads in a fragment", e, false, [&](uint32_t x, uint32_t y, double *v) {
                v[0] = a.get({x, y}), v[1] = 15, v[2] = 18, v[3] = k;
            });
        })) {
        bool ok = true;
        for (uint32_t y = 0; y < 4; ++y)
            for (uint32_t x = 0; x < 8; ++x) ok &= w.get({x, y}) == a.get({x + 1, y});
        s.check(ok, "tensor writes in a fragment");
    }
    if (s.run("frag_ab", 32, 1, 1, mem, {table}, [&](const NirGroupEval &e) {
            pixels("argument buffer tensors in a fragment", e, false, [&](uint32_t x, uint32_t y, double *v) {
                v[0] = v[1] = v[2] = v[3] = x < 8 ? a.get({y, x}) : 0;
            });
        })) {
        bool ok = true;
        for (uint32_t y = 0; y < 4; ++y)
            for (uint32_t x = 0; x < 8; ++x) ok &= w.get({x, y}) == a.get({x, y});
        s.check(ok, "argument buffer tensor writes in a fragment");
    }
    HostMemory verts;
    Tensor p(verts, El::F16, {2, 32});
    p.fill(4);
    s.run("vert", 32, 1, 1, verts, {p.desc}, [&](const NirGroupEval &e) {
        bool ok = true;
        for (uint32_t i = 0; i < 32; ++i) {
            const auto pos = e.output(VARYING_SLOT_POS, i), v = e.output(VARYING_SLOT_VAR0, i);
            ok &= pos[0].f32 == p.get({0, i}) && pos[1].f32 == p.get({1, i}) && pos[3].f32 == 1 && v[0].f32 == 2;
        }
        s.check(ok, "tensor reads in a vertex function");
    });
    ops.run("frag_mm", 32, 1, 1, mem, {a.desc, b.desc}, [&](const NirGroupEval &e) {
        pixels("single-thread product in a fragment", e, true, [&](uint32_t, uint32_t, double *v) {
            for (uint32_t row = 0; row < 4; ++row) {
                v[row] = 0;
                for (uint32_t i = 0; i < 16; ++i) v[row] += a.get({i, row}) * b.get({0, i});
            }
        });
    });
}

} // namespace

// An object function and the mesh function that reads its payload, 32 threads each.
void test_mesh_stages(Suite &s) {
    HostMemory mem;
    Tensor a(mem, El::F16, {16, 32}, {1, 18}), b(mem, El::F16, {8, 16}), w(mem, El::F32, {32, 1});
    a.fill(1);
    b.fill(2);
    auto product = [&](Tensor &c, const char *what) {
        bool ok = true;
        for (uint32_t row = 0; row < 4; ++row)
            for (uint32_t col = 0; col < 8; ++col) {
                double want = 0;
                for (uint32_t i = 0; i < 16; ++i) want += a.get({i, row}) * b.get({col, i});
                ok &= c.get({col, row}) == want;
            }
        s.check(ok, what);
    };
    Tensor object_c(mem, El::F16, {8, 4}), mesh_c(mem, El::F16, {8, 4});
    std::vector<uint8_t> payload;
    if (!s.run("obj_tensor", 32, 1, 1, mem, {a.desc, b.desc, object_c.desc}, [&](const NirGroupEval &e) {
            payload = e.payload;
            bool ok = e.mesh_groups[0] == 1 && e.mesh_groups[1] == 1 && e.mesh_groups[2] == 1;
            for (uint32_t i = 0; i < 32; ++i) {
                float v;
                std::memcpy(&v, payload.data() + i * 4, 4);
                ok &= v == a.get({0, i});
            }
            s.check(ok, "tensor reads in an object function");
        }))
        return;
    product(object_c, "single-thread product in an object function");
    if (!s.run("mesh_tensor", 32, 1, 1, mem, {a.desc, b.desc, mesh_c.desc, w.desc}, [&](const NirGroupEval &e) {
            bool ok = e.mesh_counts[0] == 32 && e.mesh_counts[1] == 1;
            for (uint32_t i = 0; i < 32; ++i) {
                const auto pos = e.output(VARYING_SLOT_POS, i);
                ok &= pos[0].f32 == a.get({1, i}) && pos[1].f32 == a.get({0, i}) && pos[3].f32 == 1;
            }
            s.check(ok, "tensor reads in a mesh function");
        }, &payload))
        return;
    product(mesh_c, "single-thread product in a mesh function");
    bool ok = true;
    for (uint32_t i = 0; i < 32; ++i) ok &= w.get({i, 0}) == a.get({0, i}) + a.get({1, i});
    s.check(ok, "tensor writes in a mesh function");
}

// 8x8 simdgroup matrices against a plain CPU product.
using Mat = std::array<double, 64>;

Mat mat_mul(const Mat &a, const Mat &b, const Mat &c = {}) {
    Mat d = c;
    for (int r = 0; r < 8; ++r)
        for (int k = 0; k < 8; ++k)
            for (int x = 0; x < 8; ++x) d[r * 8 + x] += a[r * 8 + k] * b[k * 8 + x];
    return d;
}

void test_simd_matrix(Suite &s, uint32_t threads) {
    constexpr uint64_t kA = 0x100000, kB = 0x200000, kC = 0x300000, kD = 0x400000, kN = 0x500000;
    uint32_t count = 7;      // loop count of the array kernels
    const Mat *input = nullptr; // expected new content of a
    const auto value = [](uint32_t which, uint32_t i) { return double(int((i * 5 + i / 8 * 3 + which * 11) % 7) - 3); };
    const auto read = [&](uint32_t which, uint32_t first, uint32_t stride = 8, bool transpose = false) {
        Mat m;
        for (uint32_t r = 0; r < 8; ++r)
            for (uint32_t c = 0; c < 8; ++c) m[r * 8 + c] = value(which, first + (transpose ? c * stride + r : r * stride + c));
        return m;
    };
    const auto check = [&](const char *name, El ea, El eb, El ec, El ed, const std::vector<Mat> &want,
                           const std::function<bool(const NirGroupEval &)> &extra = {}) {
        HostMemory mem;
        const auto fill = [&](uint64_t va, uint32_t which, El e, uint32_t count) {
            std::vector<uint8_t> bytes(count * el_bits(e) / 8);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t w = encode(e, value(which, i));
                std::memcpy(&bytes[i * el_bits(e) / 8], &w, el_bits(e) / 8);
            }
            mem.add(va, bytes.data(), bytes.size());
        };
        fill(kA, 0, ea, 256);
        fill(kB, 1, eb, 256);
        fill(kC, 2, ec, 64);
        fill(kD, 3, ed, 192);
        mem.add(kN, &count, 4);
        const std::string what = std::string(name) + " with " + std::to_string(threads) + " threads";
        bool fits = true;
        if (!s.run(name, threads, 1, 1, mem, {kA, kB, kC, kD, kN},
                   [&](const NirGroupEval &e) { fits = !extra || extra(e); }))
            return;
        s.check(fits, what + ": wrong kind of product");
        std::string wrong;
        const auto compare = [&](uint64_t va, El e, const Mat &m, const std::string &where) {
            for (size_t i = 0; i < 64 && wrong.empty(); ++i) {
                uint32_t w = 0;
                std::memcpy(&w, mem.at(va + i * el_bits(e) / 8, el_bits(e) / 8), el_bits(e) / 8);
                if (decode(e, w) != m[i])
                    wrong = ": " + where + " element " + std::to_string(i) + " is " + std::to_string(decode(e, w)) +
                            ", not " + std::to_string(m[i]);
            }
        };
        for (size_t i = 0; i < want.size(); ++i)
            compare(kD + i * 8 * el_bits(ed), ed, want[i], "result " + std::to_string(i));
        if (input) compare(kA, ea, *input, "input");
        s.check(wrong.empty(), what + wrong);
    };
    const bool staged = threads <= 256;
    const auto muls = [&](size_t count) {
        return [=](const NirGroupEval &e) { return e.matrix_muls == (staged ? count : 0); };
    };
    const Mat a = read(0, 0), b = read(1, 0), c = read(2, 0), d = read(3, 0);
    check("mul_f32", El::F32, El::F32, El::F32, El::F32, {mat_mul(a, b)}, muls(0));
    check("mul_f16", El::F16, El::F16, El::F16, El::F16, {mat_mul(a, b)}, muls(1));
    check("mul_bf16", El::BF16, El::BF16, El::BF16, El::BF16, {mat_mul(a, b)}, muls(1));
    check("mac_f32", El::F32, El::F32, El::F32, El::F32, {mat_mul(a, b, c)}, muls(0));
    check("mac_mixed", El::F16, El::F32, El::F32, El::F32, {mat_mul(a, b, c)}, muls(0));
    const Mat ab = mat_mul(a, b);
    check("chain_f32", El::F32, El::F32, El::F32, El::F32, {mat_mul(ab, b)}, muls(0));
    check("chain_f16", El::F16, El::F16, El::F16, El::F16, {mat_mul(ab, b)}, muls(2));
    input = &d; // stored after a itself was overwritten
    check("swap_f32", El::F32, El::F32, El::F32, El::F32, {a});
    input = nullptr;
    Mat m[4], sum{};
    for (uint32_t i = 0; i < 4; ++i) m[i] = read(0, 64 * i);
    for (uint32_t i = 0; i < count; ++i) sum = mat_mul(m[i & 3], b, sum);
    check("array_f16", El::F16, El::F16, El::F16, El::F32, {sum}, muls(count));
    count = 3; // each round multiplies the values; more would round in FP32
    sum = {};
    for (uint32_t i = 0; i < count; ++i) {
        m[i * 3 & 3] = mat_mul(m[i & 3], b);
        sum = mat_mul(m[(i + 1) & 3], b, sum);
    }
    check("array_f32", El::F32, El::F32, El::F32, El::F32, {sum}, muls(0));
    Mat diagonal{}, half;
    for (uint32_t i = 0; i < 8; ++i) diagonal[i * 9] = 2;
    half.fill(0.5);
    const Mat t = read(0, 16 * 1 + 3, 16, true), u = read(1, 16 * 3 + 2, 16);
    Mat uf = mat_mul(u, half), uft;
    for (uint32_t i = 0; i < 64; ++i) uft[i % 8 * 8 + i / 8] = uf[i];
    check("forms_f32", El::F32, El::F32, El::F32, El::F32, {mat_mul(t, diagonal), uft, mat_mul(diagonal, u)});
    if (threads != 32) return;
    Mat negated = a, owned;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t row = (lane >> 1 & 3) | (lane >> 2 & 4), col = ((lane >> 2 & 2) | (lane & 1)) * 2;
        negated[row * 8 + col + 1] = -negated[row * 8 + col + 1];
        for (uint32_t e = 0; e < 2; ++e) owned[lane * 2 + e] = a[row * 8 + col + e];
    }
    check("elements_f32", El::F32, El::F32, El::F32, El::F32, {negated, owned});
    Mat scaled{}, paired{};
    for (uint32_t i = 0; i < 64; ++i) scaled[i] = a[i] * double(count);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t row = (lane >> 1 & 3) | (lane >> 2 & 4), col = ((lane >> 2 & 2) | (lane & 1)) * 2;
        paired[row * 8 + col] = b[0];
        paired[row * 8 + col + 1] = b[1];
    }
    check("shuffle_f32", El::F32, El::F32, El::F32, El::F32, {scaled, paired});
}

void test_tensor_ops(int &pass, int &fail) {
    Suite ops{pass, fail}, mlp{pass, fail}, forms{pass, fail}, access{pass, fail}, mesh{pass, fail};
    if (mesh.open("fixtures/air_tensor_mesh.bc")) test_mesh_stages(mesh);
    if (ops.open("fixtures/air_tensor_ops.bc")) {
        // Exact tiles, ragged edges with a short shared axis, and rows that rule out block loads.
        for (const Product &p : kProducts)
            for (const Shape &shape : {Shape{64, 32, 32, 0, 0}, Shape{70, 45, 37, 3, 0}, Shape{17, 9, 50, 5, 1}, Shape{3, 2, 1, 0, 0}})
                test_product(ops, p, shape);
        test_cooperative(ops);
        test_views(ops);
        test_combined(ops);
    }
    if (forms.open("fixtures/air_tensor_forms.bc")) {
        test_operand_forms(forms);
        test_later_forms(forms);
        test_convolution(forms);
    }
    if (access.open("fixtures/air_tensor_access.bc")) {
        test_packed_access(access);
        test_graphics(ops, access);
    }
    if (mlp.open("fixtures/air_tensor_fused_mlp.bc")) test_fused_mlp(mlp);
    Suite matrices{pass, fail};
    if (matrices.open("fixtures/air_simd_matrix.bc"))
        for (uint32_t threads : {32u, 128u, 512u}) test_simd_matrix(matrices, threads);
}
