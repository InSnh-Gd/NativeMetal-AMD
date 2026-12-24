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

enum class El { F32, F16, BF16, I8, U8, I32, I4, U4 };

unsigned el_bits(El e) {
    switch (e) {
    case El::F32: case El::I32: return 32;
    case El::F16: case El::BF16: return 16;
    case El::I8: case El::U8: return 8;
    default: return 4;
    }
}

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
    // Small integers keep every product and sum exact in FP32.
    void fill(uint32_t seed) {
        const bool is_unsigned = el == El::U8 || el == El::U4;
        const int span = el_bits(el) == 4 ? 7 : 9;
        for (uint32_t y = 0; y < extent[1]; ++y)
            for (uint32_t x = 0; x < extent[0]; ++x)
                set({x, y}, int((x * 7 + y * 13 + x * y + seed) % span) - (is_unsigned ? 0 : span / 2));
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
    bool run(const char *name, uint32_t threads, uint32_t gx, uint32_t gy, HostMemory &mem,
             const std::vector<uint64_t> &slots, const std::function<void(const NirGroupEval &)> &inspect = {}) {
        for (const auto &entry : mod.entries) {
            if (entry.func_name != name) continue;
            gm::air::GmAirCompilerOptions copts;
            copts.nir_options = &nir_options;
            gm::air::GmAirLoweringOptions lopts;
            lopts.bindless = lopts.tier2_argbuf = true;
            lopts.local_size_override[0] = threads;
            lopts.local_size_override[1] = lopts.local_size_override[2] = 1;
            auto lowered = gm::air::lower_air_to_nir(copts, mod, entry, lopts);
            if (!check(lowered.nir != nullptr, std::string(name) + ": " + lowered.error_detail)) return false;
            std::vector<uint8_t> table(256, 0);
            std::memcpy(table.data(), slots.data(), std::min<size_t>(slots.size(), 31) * 8);
            NirGroupEval eval(lowered.nir, mem, table, slots);
            for (uint32_t y = 0; y < gy; ++y)
                for (uint32_t x = 0; x < gx; ++x)
                    if (!eval.run(x, y))
                        return check(false, std::string(name) + " group " + std::to_string(x) + "," +
                                                std::to_string(y) + ": " + eval.error);
            if (inspect) inspect(eval);
            gm_aco_compute_compile_options aco;
            aco.family = info.family;
            const auto shader = gm_mesa_compile_compute_nir_gfx12(lowered.nir, &info, aco);
            return check(shader.ok, std::string(name) + ": " + shader.error);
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
    a.fill(3);
    b.fill(5);
    c.fill(1);
    const uint32_t gx = (shape.n + p.n - 1) / p.n, gy = (shape.m + p.m - 1) / p.m;
    std::vector<double> want(size_t(shape.m) * shape.n);
    const uint32_t k_end = p.k ? std::min(p.k, shape.k) : shape.k;
    for (uint32_t y = 0; y < shape.m; ++y)
        for (uint32_t x = 0; x < shape.n; ++x) {
            double sum = p.accumulate ? c.get({x, y}) : 0;
            for (uint32_t k = 0; k < k_end; ++k)
                sum += (p.ta ? a.get({y, k}) : a.get({k, y})) * (p.tb ? b.get({k, x}) : b.get({x, k}));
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
    s.reject("packed_get", "packed element");
    s.reject("frag_mm", "only readable in compute functions");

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

} // namespace

void test_tensor_ops(int &pass, int &fail) {
    Suite ops{pass, fail}, mlp{pass, fail};
    if (ops.open("fixtures/air_tensor_ops.bc")) {
        // Exact tiles, ragged edges with a short shared axis, and rows that rule out block loads.
        for (const Product &p : kProducts)
            for (const Shape &shape : {Shape{64, 32, 32, 0, 0}, Shape{70, 45, 37, 3, 0}, Shape{17, 9, 50, 5, 1}, Shape{3, 2, 1, 0, 0}})
                test_product(ops, p, shape);
        test_cooperative(ops);
        test_views(ops);
        test_combined(ops);
    }
    if (mlp.open("fixtures/air_tensor_fused_mlp.bc")) test_fused_mlp(mlp);
}
