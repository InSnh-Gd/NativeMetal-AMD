// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// mpp::tensor_ops::convolution2d over tensor views: NHWC activation, HWIO weights, one group.
//
// Metal coordinates, innermost first: activation (c, w, h, n), weights (o, c, kw, kh), result
// (o, w, h, n). At one tap of the kernel, a run of pixels by the outputs is a matrix product along the
// input channels: whole simdgroups compute it in tiles with the matmul2d code. Small or odd scopes and
// narrow results go element by element. A cooperative result is laid out in the same way (ConvTile).
#include "gm_air_to_nir_tensor_ops.h"

#ifdef GM_AIR_HAS_MESA

namespace gm::air::detail {

namespace {
constexpr char kRunPrefix[] = "__tensorops_impl_convolution2d_op_";
constexpr char kTensorPrefix[] = "__tensorops_impl_conv2d_cooperative_destination_";
} // namespace

bool ConvDesc::parse(const std::vector<uint32_t> &w) {
    for (unsigned i = 0; i < 4; ++i) {
        dest[i] = static_cast<int32_t>(w[i]);
        source[i] = static_cast<int32_t>(w[4 + i]);
    }
    for (unsigned i = 0; i < 2; ++i) {
        kernel[i] = static_cast<int32_t>(w[8 + i]);
        stride[i] = static_cast<int32_t>(w[12 + i]);
        dilation[i] = static_cast<int32_t>(w[14 + i]);
        if (stride[i] < 1 || dilation[i] < 1) return false;
    }
    accumulate = w[18] == 1;
    return w[10] == 0 && w[11] == 0 && w[16] == 1 && w[18] <= 1;
}

uint32_t ConvDesc::elements() const {
    uint64_t n = 1;
    for (int32_t d : dest) {
        if (d < 1) return 0;
        n *= static_cast<uint32_t>(d);
        if (n > (1u << 22)) return 0;
    }
    return static_cast<uint32_t>(n);
}

static uint32_t div_up(uint32_t a, uint32_t n) { return a / n + (a % n != 0); }

static uint32_t tile_count(const ConvDesc &d, uint32_t rows, uint32_t cols) {
    return div_up(d.dest[1], rows) * div_up(d.dest[0], cols) * d.dest[2] * d.dest[3];
}

// Tiles that leave no simdgroup without work, unless even the smallest ones are too few.
static void fit_tile(const ConvDesc &d, uint32_t simdgroups, uint32_t max_rows, uint32_t &rows, uint32_t &cols) {
    rows = d.dest[1] > 16 ? max_rows : 16;
    cols = std::min(div_up(d.dest[0], 16), 4u) * 16;
    while (tile_count(d, rows, cols) < simdgroups && (rows > 16 || cols > 16)) {
        if (cols > 16) cols = cols > 32 ? 32 : 16;
        else rows = 16;
    }
}

ConvTile ConvTile::make(const ConvDesc &d, uint32_t threads) {
    ConvTile t, flat;
    t.threads = flat.threads = threads;
    if (!threads || threads % 32 || !d.elements()) return flat;
    fit_tile(d, threads / 32, 16, t.rows, t.cols);
    // Threads must not hold many more slots than elements.
    for (; t.capacity(d) * 4 > flat.capacity(d) * 5; t.rows = t.cols = 16)
        if (t.rows == 16 && t.cols == 16) return flat;
    return t;
}

uint32_t ConvTile::capacity(const ConvDesc &d) const {
    const uint32_t total = d.elements();
    if (!total || !threads) return 0;
    return rows ? div_up(tile_count(d, rows, cols), threads / 32) * slots() : div_up(total, threads);
}

// data_size(desc, destination type, activation type, weights type, threads)
bool TensorOpsLowering::fold_convolution_size(AirToNirLowerer &l, const AirFunction &fn, const AirInst &call,
                                              const std::string &callee, int depth, uint64_t &result) {
    std::vector<uint32_t> words;
    uint64_t type = 0, threads = 0;
    ConvDesc desc;
    if (callee != std::string(kTensorPrefix) + "data_size" || call.operands.size() < 5 ||
        !constant_object(l, fn, call.operands[0], 76, 80, words) || !desc.parse(words) ||
        !fold_alloca_count(l, fn, call.operands[1], type, depth + 1) ||
        !fold_alloca_count(l, fn, call.operands[4], threads, depth + 1) || !threads)
        return false;
    const unsigned bits = tensor_elem_bits(elem_from_datatype(type));
    const uint32_t scope = static_cast<uint32_t>(std::min<uint64_t>(threads, UINT32_MAX));
    result = (uint64_t(ConvTile::make(desc, scope).capacity(desc)) * bits / 8 + 3) & ~3ull;
    return result != 0;
}

// The scope is usually the whole threadgroup, whose size may only be known at run time (`threads` 0).
bool TensorOpsLowering::convolution_threads(size_t index, uint32_t &threads) {
    uint64_t v = 0;
    threads = 0;
    if (index >= args.size() || !args[index].ssa) return unsupported("execution scope");
    if (!fold_alloca_count(l, *l.cur_fn_, inst.operands[index], v)) return true;
    if (!v || v > 1024) return unsupported("execution scope");
    threads = static_cast<uint32_t>(v);
    return true;
}

nir_def *TensorOpsLowering::scope_thread(uint32_t threads) {
    if (threads == 1) return nir_imm_int(&b, 0);
    return nir_umod_imm(&b, nir_load_local_invocation_index(&b), threads);
}

static void split_index(nir_builder &b, nir_def *flat, nir_def *const *dims, nir_def **coords) {
    for (unsigned d = 0; d < 3; ++d) {
        coords[d] = nir_umod(&b, flat, dims[d]);
        flat = nir_udiv(&b, flat, dims[d]);
    }
    coords[3] = flat;
}

// Coordinates of a thread's slot-th element. Returns whether the result has that element.
nir_def *TensorOpsLowering::convolution_position(const ConvTile &tile, nir_def *const *dims, nir_def *slot, nir_def **at) {
    if (!tile.rows) {
        nir_def *flat = nir_iadd(&b, nir_imul_imm(&b, slot, tile.threads), scope_thread(tile.threads));
        split_index(b, flat, dims, at);
        return nir_ult(&b, at[3], dims[3]);
    }
    const uint32_t groups = tile.threads / 32, block_cols = tile.cols / 16;
    nir_def *lane = nir_load_subgroup_invocation(&b), *group = nir_umod_imm(&b, nir_load_subgroup_id(&b), groups);
    nir_def *index = nir_iadd(&b, nir_imul_imm(&b, nir_udiv_imm(&b, slot, tile.slots()), groups), group);
    nir_def *local = nir_umod_imm(&b, slot, tile.slots()), *block = nir_ushr_imm(&b, local, 3);
    nir_def *tiles[3] = {nir_udiv_imm(&b, nir_iadd_imm(&b, dims[0], tile.cols - 1), tile.cols),
                         nir_udiv_imm(&b, nir_iadd_imm(&b, dims[1], tile.rows - 1), tile.rows), dims[2]};
    split_index(b, index, tiles, at);
    nir_def *row = nir_iadd(&b, nir_ishl_imm(&b, nir_udiv_imm(&b, block, block_cols), 4),
                            nir_iadd(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4), 3), nir_iand_imm(&b, local, 7)));
    nir_def *col = nir_iadd(&b, nir_ishl_imm(&b, nir_umod_imm(&b, block, block_cols), 4), nir_iand_imm(&b, lane, 15));
    at[0] = nir_iadd(&b, nir_imul_imm(&b, at[0], tile.cols), col);
    at[1] = nir_iadd(&b, nir_imul_imm(&b, at[1], tile.rows), row);
    return nir_iand(&b, nir_ult(&b, at[3], dims[3]), nir_iand(&b, nir_ult(&b, at[0], dims[0]), nir_ult(&b, at[1], dims[1])));
}

// Slot `slot` of the `run`-th group of `each` slots in a cooperative tensor. Storage of the usual size is
// only addressed by constants, so that it stays in registers.
constexpr uint32_t kRegisterSlots = 128;

nir_def *TensorOpsLowering::load_slot(const Operand &o, nir_def *run, uint32_t slot, uint32_t each, uint32_t capacity) {
    const unsigned bits = tensor_elem_bits(o.elem);
    auto at = [&](nir_def *index) {
        return load_private(o.raw_var, nir_iadd(&b, o.raw_off, nir_imul_imm(&b, index, bits / 8)), bits);
    };
    if (capacity > kRegisterSlots) return at(nir_iadd_imm(&b, nir_imul_imm(&b, run, each), slot));
    nir_def *value = at(nir_imm_int(&b, slot));
    for (uint32_t i = 1; i < capacity / each; ++i)
        value = nir_bcsel(&b, nir_ieq_imm(&b, run, i), at(nir_imm_int(&b, i * each + slot)), value);
    return value;
}

void TensorOpsLowering::store_slot(const Operand &o, nir_def *run, uint32_t slot, uint32_t each, uint32_t capacity,
                                   nir_def *value) {
    const unsigned bytes = tensor_elem_bits(o.elem) / 8;
    if (capacity > kRegisterSlots) {
        nir_def *index = nir_iadd_imm(&b, nir_imul_imm(&b, run, each), slot);
        store_private(o.raw_var, nir_iadd(&b, o.raw_off, nir_imul_imm(&b, index, bytes)), value);
        return;
    }
    for (uint32_t i = 0; i < capacity / each; ++i) {
        nir_def *at = nir_iadd_imm(&b, o.raw_off, (i * each + slot) * bytes), *old = load_private(o.raw_var, at, bytes * 8);
        store_private(o.raw_var, at, capacity == each ? value : nir_bcsel(&b, nir_ieq_imm(&b, run, i), value, old));
    }
}

void TensorOpsLowering::emit_loop(nir_def *first, nir_def *end, nir_def *step, const std::function<void(nir_def *)> &body) {
    nir_variable *var = l.create_temp_var(glsl_uint_type(), "conv_i");
    nir_store_var(&b, var, first, 1);
    nir_loop *loop = nir_push_loop(&b);
    nir_def *i = nir_load_var(&b, var);
    nir_break_if(&b, nir_uge(&b, i, end));
    body(i);
    nir_store_var(&b, var, nir_iadd(&b, i, step), 1);
    nir_pop_loop(&b, loop);
}

static nir_def *offset_view(nir_builder &b, const TensorView &v, nir_def *bytes) {
    return nir_iadd(&b, v.base, v.space == TensorSpace::Device ? bytes : nir_u2u32(&b, bytes));
}

// run_<activation>_<weights>_<destination>(desc, {object, kind}..., threads, offsets)
// run_cooperative_<activation>_<weights>_<type>(desc, {object, kind} x 2, storage, threads, offsets)
bool TensorOpsLowering::lower_convolution_run(std::string signature, bool cooperative, const ConvDesc &d) {
    Operand o[3];
    nir_def *offset[2];
    uint32_t threads = 1;
    if (args.size() != (cooperative ? 8u : 9u) || !convolution_threads(args.size() - 2, threads) ||
        !read_indices(args.size() - 1, 2, 4, true, offset))
        return l.status_ == GM_AIR_OK && unsupported("form");
    for (nir_def *&o : offset) o = nir_u2u32(&b, o);
    size_t arg = 1;
    for (unsigned i = 0; i < 3; ++i) {
        auto token = [&]() {
            const size_t end = signature.find('_');
            std::string t = signature.substr(0, end);
            signature = end == signature.npos ? std::string() : signature.substr(end + 1);
            return t;
        };
        o[i].raw = i == 2 && cooperative;
        TensorSpace space = TensorSpace::Device;
        uint64_t kind = 0;
        if (!o[i].raw && !space_from_token(token(), space)) return unsupported("form");
        o[i].elem = elem_from_token(token());
        if (o[i].elem == TensorElem::None || tensor_elem_bits(o[i].elem) < 8) return unsupported("operand type");
        if (o[i].raw) {
            if (!args[arg].is_ptr || !private_object(args[arg].ptr, o[i].raw_var, o[i].raw_off))
                return l.status_ == GM_AIR_OK && unsupported("cooperative tensor");
        } else if (!constant(arg + 1, kind) ||
                   !operand_view(arg, static_cast<uint32_t>(kind), space, o[i].elem, 4, o[i].view)) {
            return l.status_ == GM_AIR_OK && unsupported("tensor operand");
        }
        arg += 2;
    }
    const auto &[act, weights, dest] = o;
    auto small_int = [](TensorElem e) { return e == TensorElem::I8 || e == TensorElem::U8; };
    const bool integer = small_int(act.elem) && small_int(weights.elem), int_result = dest.elem == TensorElem::I32;
    if (!signature.empty() || (!integer && (small_int(act.elem) || small_int(weights.elem) || int_result)))
        return unsupported("operand types");
    const uint32_t total = d.elements();
    if (cooperative && (!total || !threads)) return unsupported("cooperative result of dynamic size");

    nir_def *valid = nir_imm_true(&b);
    for (const Operand &x : o) {
        if (x.raw) continue;
        valid = nir_iand(&b, valid, x.view.valid);
        for (unsigned dim = 0; dim < 4; ++dim) valid = nir_iand(&b, valid, nir_ine_imm(&b, x.view.extent[dim], 0));
    }
    // A dynamic size is what the tensor holds behind its origin.
    auto size = [&](int32_t fixed, const Operand &x, unsigned dim) {
        if (fixed >= 0) return nir_imm_int(&b, fixed);
        nir_def *extent = extent32(x.view, dim), *origin = x.view.origin[dim];
        return origin ? nir_bcsel(&b, nir_ult(&b, origin, extent), nir_isub(&b, extent, origin), nir_imm_int(&b, 0)) : extent;
    };
    nir_def *out_dims[4], *in_dims[4], *kernel[2];
    for (unsigned i = 0; i < 4; ++i) {
        out_dims[i] = size(d.dest[i], dest, i);
        in_dims[i] = size(d.source[i], act, i);
    }
    for (unsigned i = 0; i < 2; ++i) kernel[i] = size(d.kernel[i], weights, 2 + i);

    // Elements of an input behind its origin, along one axis and within the sizes of the operation.
    auto held = [&](const Operand &x, unsigned dim, nir_def *limit) {
        nir_def *extent = extent32(x.view, dim), *origin = x.view.origin[dim];
        if (origin)
            extent = nir_bcsel(&b, nir_ult(&b, origin, extent), nir_isub(&b, extent, origin), nir_imm_int(&b, 0));
        return limit ? nir_umin(&b, extent, limit) : extent;
    };
    // The two innermost axes of an input, from an element of the outer ones on.
    auto plane = [&](const Operand &x, nir_def *outer2, nir_def *outer3) {
        Operand p = x;
        nir_def *offset = nir_imm_int64(&b, 0), *outer[4] = {nullptr, nullptr, outer2, outer3};
        for (unsigned dim = 0; dim < 4; ++dim) {
            nir_def *index = outer[dim];
            if (x.view.origin[dim]) index = index ? nir_iadd(&b, index, x.view.origin[dim]) : x.view.origin[dim];
            if (index) offset = nir_iadd(&b, offset, nir_imul(&b, nir_u2u64(&b, index), x.view.stride[dim]));
            p.view.origin[dim] = nullptr;
        }
        p.view.rank = 2;
        p.view.base = offset_view(b, x.view, offset);
        return p;
    };
    const TensorElem sum_elem = integer ? TensorElem::I32 : TensorElem::F32;
    // Integer products are summed exactly before they meet a float result.
    const bool separate = integer && !int_result;
    enum glsl_base_type matrix_elem[2];
    unsigned sign = 0;
    const bool wmma = matrix_types(act.elem, weights.elem, integer, matrix_elem, sign) && l.entry_.stage == AirStage::Compute;
    nir_def *zero = nir_imm_int(&b, 0), *one = nir_imm_int(&b, 1);
    nir_def *in_w = held(act, 1, in_dims[1]), *in_h = held(act, 2, in_dims[2]), *in_n = held(act, 3, nullptr);
    nir_def *tap_w = held(weights, 2, kernel[0]), *tap_h = held(weights, 3, kernel[1]);
    nir_def *k_end = nir_umin(&b, nir_umin(&b, held(act, 0, nullptr), held(weights, 1, nullptr)), in_dims[0]);

    // Adds all taps to `sum`, for pixels x .. x + rows - 1 of line y and outputs o .. o + cols - 1.
    // One thread adds a single element, a simdgroup a tile.
    auto add_taps = [&](nir_def *const *at, const MatmulTile *tile, const Operand &sum) {
        emit_loop(zero, tap_h, one, [&](nir_def *ky) {
            nir_def *y = nir_iadd(&b, nir_iadd(&b, nir_imul_imm(&b, at[2], d.stride[1]), offset[1]), nir_imul_imm(&b, ky, d.dilation[1]));
            nir_if *line = nir_push_if(&b, nir_iand(&b, nir_ult(&b, y, in_h), nir_ult(&b, at[3], in_n)));
            emit_loop(zero, tap_w, one, [&](nir_def *kx) {
                nir_def *shift = nir_iadd(&b, offset[0], nir_imul_imm(&b, kx, d.dilation[0]));
                Operand left = plane(act, y, at[3]), right = plane(weights, kx, ky);
                right.view.origin[0] = at[0];
                if (!tile) {
                    nir_def *x = nir_iadd(&b, nir_imul_imm(&b, at[1], d.stride[0]), shift);
                    nir_if *tap = nir_push_if(&b, nir_ult(&b, x, in_w));
                    left.view.origin[1] = x;
                    Line a = line_at(left, true, zero), c = line_at(right, false, zero);
                    nir_variable *acc = sum.raw_var;
                    accumulate_lines(left, right, &a, 1, 0, &c, 1, 0, 0, integer, &acc, wide_end(left, right, k_end), k_end);
                    nir_pop_if(&b, tap);
                    return;
                }
                // Pixel x + i reads line first + i of every stride-th line from `phase` on.
                nir_def *phase = nir_imm_int(&b, 0), *first = shift;
                if (d.stride[0] > 1) {
                    phase = nir_imod(&b, shift, nir_imm_int(&b, d.stride[0]));
                    first = nir_idiv(&b, nir_isub(&b, shift, phase), nir_imm_int(&b, d.stride[0]));
                }
                first = nir_iadd(&b, first, at[1]);
                nir_def *lines = nir_bcsel(&b, nir_ult(&b, phase, in_w), nir_isub(&b, in_w, phase), zero);
                lines = nir_udiv_imm(&b, nir_iadd_imm(&b, lines, d.stride[0] - 1), d.stride[0]);
                left.view.base = offset_view(b, left.view, nir_imul(&b, nir_u2u64(&b, phase), left.view.stride[1]));
                left.view.stride[1] = nir_imul_imm(&b, left.view.stride[1], d.stride[0]);
                left.view.extent[1] = nir_u2u64(&b, lines);
                left.view.origin[1] = first;
                // Pixels whose tap falls outside the input keep their sum: zero times infinity is not zero.
                nir_def *before[64], *in[16];
                for (uint32_t s = 0; s < tile->capacity() && !integer; ++s) {
                    before[s] = load_private(sum.raw_var, nir_imm_int(&b, s * 4), 32);
                    if (s % 8 || (s / 8) % tile->block_cols) continue;
                    for (unsigned e = 0; e < 8; ++e) {
                        nir_def *row, *col;
                        slot_position(*tile, nir_imm_int(&b, s + e), row, col);
                        in[s / 8 / tile->block_cols * 8 + e] = nir_ult(&b, nir_iadd(&b, first, row), lines);
                    }
                }
                MatmulDesc product;
                product.m = tile->rows;
                product.n = tile->cols;
                product.accumulate = true;
                if (wmma) emit_wmma(product, left, right, sum, *tile, k_end, matrix_elem, sign);
                else emit_shared(product, left, right, sum, *tile, k_end);
                for (uint32_t s = 0; s < tile->capacity() && !integer; ++s) {
                    nir_def *offset = nir_imm_int(&b, s * 4), *after = load_private(sum.raw_var, offset, 32);
                    store_private(sum.raw_var, offset,
                                  nir_bcsel(&b, in[s / 8 / tile->block_cols * 8 + s % 8], after, before[s]));
                }
            });
            nir_pop_if(&b, line);
        });
    };
    auto start_of = [&](nir_def *stored) { return int_result ? stored : to_f32(stored, dest.elem); };
    auto finish = [&](nir_def *value, nir_def *start) {
        if (separate) {
            value = nir_i2f32(&b, value);
            if (start) value = nir_fadd(&b, start, value);
        }
        return from_wide(value, dest.elem);
    };

    nir_if *run = nir_push_if(&b, valid);
    nir_def *scope = threads ? nir_imm_int(&b, threads) : nir_umax(&b, l.as_u32(args[args.size() - 2].ssa), one);
    auto by_element = [&]() {
        const uint32_t capacity = cooperative ? ConvTile{threads}.capacity(d) : 0;
        nir_def *count = nir_imul(&b, nir_imul(&b, out_dims[0], out_dims[1]), nir_imul(&b, out_dims[2], out_dims[3]));
        nir_def *thread = threads ? scope_thread(threads) : nir_umod(&b, nir_load_local_invocation_index(&b), scope);
        Operand sum;
        sum.elem = sum_elem;
        sum.raw_var = l.create_temp_var(glsl_uint_type(), "conv_sum");
        emit_loop(thread, count, scope, [&](nir_def *flat) {
            nir_def *at[4], *start = nullptr;
            split_index(b, flat, out_dims, at);
            nir_def *slot = cooperative ? nir_udiv_imm(&b, flat, threads) : nullptr;
            if (d.accumulate) start = start_of(cooperative ? load_slot(dest, slot, 0, 1, capacity) : load_raw(dest.view, at, nullptr));
            nir_store_var(&b, sum.raw_var, start && !separate ? start : zero, 1);
            add_taps(at, nullptr, sum);
            nir_def *value = finish(nir_load_var(&b, sum.raw_var), start);
            if (cooperative) store_slot(dest, slot, 0, 1, capacity, value);
            else store_raw(dest.view, at, nullptr, value);
        });
    };
    auto by_tile = [&](const ConvTile &shape) {
        l.meta_.uses_subgroups = l.meta_.requires_simdgroup_32 = true;
        MatmulTile tile;
        tile.rows = shape.rows;
        tile.cols = shape.cols;
        tile.simdgroups = 1;
        tile.block_rows = shape.rows / 16;
        tile.block_cols = shape.cols / 16;
        const uint32_t slots = shape.slots(), capacity = cooperative ? shape.capacity(d) : 0;
        nir_def *groups = nir_ushr_imm(&b, scope, 5);
        nir_def *tiles[4] = {nir_udiv_imm(&b, nir_iadd_imm(&b, out_dims[0], shape.cols - 1), shape.cols),
                             nir_udiv_imm(&b, nir_iadd_imm(&b, out_dims[1], shape.rows - 1), shape.rows), out_dims[2], out_dims[3]};
        nir_def *count = nir_imul(&b, nir_imul(&b, tiles[0], tiles[1]), nir_imul(&b, tiles[2], tiles[3]));
        Operand sum;
        sum.elem = sum_elem;
        sum.raw = true;
        sum.raw_var = l.create_temp_var(glsl_array_type(glsl_uint_type(), slots, 0), "conv_sum");
        sum.raw_off = zero;
        emit_loop(nir_umod(&b, nir_load_subgroup_id(&b), groups), count, groups, [&](nir_def *index) {
            nir_def *from[4], *starts[64] = {}, *at[64][4], *in[64];
            split_index(b, index, tiles, from);
            from[0] = nir_imul_imm(&b, from[0], shape.cols);
            from[1] = nir_imul_imm(&b, from[1], shape.rows);
            nir_def *turn = cooperative ? nir_udiv(&b, index, groups) : nullptr;
            for (uint32_t s = 0; s < slots; ++s) {
                nir_def *row, *col;
                slot_position(tile, nir_imm_int(&b, s), row, col);
                at[s][0] = nir_iadd(&b, from[0], col);
                at[s][1] = nir_iadd(&b, from[1], row);
                at[s][2] = from[2];
                at[s][3] = from[3];
                in[s] = nir_iand(&b, nir_ult(&b, at[s][0], out_dims[0]), nir_ult(&b, at[s][1], out_dims[1]));
                if (d.accumulate)
                    starts[s] = start_of(cooperative ? load_slot(dest, turn, s, slots, capacity)
                                                     : load_raw(dest.view, at[s], in[s]));
                store_private(sum.raw_var, nir_imm_int(&b, s * 4), starts[s] && !separate ? starts[s] : zero);
            }
            add_taps(from, &tile, sum);
            for (uint32_t s = 0; s < slots; ++s) {
                nir_def *value = finish(load_private(sum.raw_var, nir_imm_int(&b, s * 4), 32), starts[s]);
                if (cooperative) store_slot(dest, turn, s, slots, capacity, value);
                else store_raw(dest.view, at[s], in[s], value);
            }
        });
    };
    ConvTile shape;
    if (cooperative) {
        shape = ConvTile::make(d, threads);
    } else if ((threads % 32 == 0) && (d.dest[0] < 0 || d.dest[0] >= 4)) {
        shape.rows = shape.cols = 16;
        // Products without a matrix instruction keep whole lines of the input in registers.
        if (threads && total) fit_tile(d, threads / 32, wmma ? 32 : 16, shape.rows, shape.cols);
    }
    if (!shape.rows) {
        by_element();
    } else if (threads) {
        by_tile(shape);
    } else {
        nir_if *whole = nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, scope, 31), 0));
        by_tile(shape);
        nir_push_else(&b, whole);
        by_element();
        nir_pop_if(&b, whole);
    }
    nir_pop_if(&b, run);
    return true;
}

// cooperative_destination_tensor_{load,store}_<space>_<type>(desc, storage, object, kind, [rank,] types[3], threads)
bool TensorOpsLowering::lower_convolution_transfer(const std::string &op, bool is_load, const ConvDesc &d) {
    const size_t cut = op.find('_');
    TensorSpace space;
    uint64_t kind = 0, rank = 4;
    uint32_t threads = 1;
    Operand o;
    nir_variable *var;
    nir_def *off;
    if (cut == op.npos || !space_from_token(op.substr(0, cut), space) || args.size() != (is_load ? 9u : 8u) ||
        !constant(3, kind) || (is_load && !constant(4, rank)) || !convolution_threads(args.size() - 1, threads) ||
        !args[1].is_ptr || !private_object(args[1].ptr, var, off))
        return l.status_ == GM_AIR_OK && unsupported("form");
    o.elem = elem_from_token(op.substr(cut + 1));
    if (rank != 4 || tensor_elem_bits(o.elem) < 8) return unsupported("operand type or rank");
    if (!operand_view(2, static_cast<uint32_t>(kind), space, o.elem, 4, o.view)) return false;
    const uint32_t total = d.elements();
    if (!total || !threads) return unsupported("cooperative result of dynamic size");
    nir_def *valid = o.view.valid, *dims[4];
    for (unsigned dim = 0; dim < 4; ++dim) {
        valid = nir_iand(&b, valid, nir_ine_imm(&b, o.view.extent[dim], 0));
        dims[dim] = nir_imm_int(&b, d.dest[dim]);
    }
    const unsigned bits = tensor_elem_bits(o.elem);
    nir_if *run = nir_push_if(&b, valid);
    const ConvTile tile = ConvTile::make(d, threads);
    const uint32_t capacity = tile.capacity(d);
    auto copy = [&](nir_def *slot) {
        nir_def *at[4], *in = convolution_position(tile, dims, slot, at);
        nir_def *stored = nir_iadd(&b, off, nir_imul_imm(&b, slot, bits / 8));
        if (is_load) store_private(var, stored, load_raw(o.view, at, in));
        else store_raw(o.view, at, in, load_private(var, stored, bits));
    };
    if (capacity <= 128) {
        for (uint32_t slot = 0; slot < capacity; ++slot) copy(nir_imm_int(&b, slot));
    } else {
        emit_loop(nir_imm_int(&b, 0), nir_imm_int(&b, capacity), nir_imm_int(&b, 1), copy);
    }
    nir_pop_if(&b, run);
    return true;
}

bool TensorOpsLowering::lower_convolution(bool &handled) {
    const bool helper = starts_with(name, kTensorPrefix);
    if (!helper && !starts_with(name, kRunPrefix)) return true;
    handled = true;
    // The copies pass (to, from, desc, ...); constructors pass (storage, desc, ...).
    std::string op = name.substr(std::strlen(helper ? kTensorPrefix : kRunPrefix));
    if (helper && op == "tensor_destory") return true;
    if (helper && op == "tensor_elements") {
        // (storage, slot, type, threads); the reserved index 0xffff names the storage itself.
        nir_variable *var;
        nir_def *off;
        uint64_t code = 0;
        if (args.size() != 4 || !args[0].is_ptr || !args[1].ssa || !constant(2, code) ||
            tensor_elem_bits(elem_from_datatype(code)) < 8 || !private_object(args[0].ptr, var, off))
            return l.status_ == GM_AIR_OK && unsupported("form");
        nir_def *slot = nir_iand_imm(&b, l.as_u32(args[1].ssa), 0xffff);
        slot = nir_bcsel(&b, nir_ieq_imm(&b, slot, 0xffff), nir_imm_int(&b, 0), slot);
        out = args[0];
        out.type_id = inst.type_id;
        out.ptr.byte_offset = nir_iadd(&b, off, nir_imul_imm(&b, slot, tensor_elem_bits(elem_from_datatype(code)) / 8));
        return true;
    }
    const size_t desc_at = !helper ? 0 : op == "tensor_init" ? 1 : op == "tensor_copy" || op == "tensor_move" ? 2 : 0;
    std::vector<uint32_t> words;
    ConvDesc d;
    if (desc_at >= inst.operands.size() || !constant_object(l, *l.cur_fn_, inst.operands[desc_at], 76, 80, words))
        return unsupported("operation descriptor is not a constant");
    if (!d.parse(words)) return unsupported("layout, groups, strides or mode");
    uint32_t threads = 1;
    if (!helper) {
        if (starts_with(op, "run_") && args.size() > 2) {
            const bool cooperative = starts_with(op, "run_cooperative_");
            return lower_convolution_run(op.substr(cooperative ? 16 : 4), cooperative, d);
        }
        constexpr char prefix[] = "cooperative_destination_tensor_";
        if (!starts_with(op, prefix) || args.empty()) return unsupported("operation");
        op = op.substr(std::strlen(prefix));
        const bool is_load = starts_with(op, "load_");
        if (!is_load && !starts_with(op, "store_")) return unsupported("operation");
        return lower_convolution_transfer(op.substr(is_load ? 5 : 6), is_load, d);
    }
    if (args.empty() || !convolution_threads(args.size() - 1, threads)) return l.status_ == GM_AIR_OK && unsupported("form");
    const ConvTile tile = ConvTile::make(d, threads);
    const uint32_t capacity = tile.capacity(d);
    if (!capacity || capacity >= 0xffffu) return unsupported("cooperative result of dynamic size");
    auto datatype = [&](size_t at, TensorElem &e) {
        uint64_t code = 0;
        return constant(at, code) && tensor_elem_bits(e = elem_from_datatype(code)) >= 8;
    };
    auto set_int = [&](uint64_t value) {
        const uint32_t bits = inst.type_id < l.cur_mod_->types.size() ? l.cur_mod_->types[inst.type_id].bit_width : 0;
        if (!bits) return unsupported("result type");
        out.ssa = nir_imm_intN_t(&b, value, bits);
        return true;
    };
    auto position = [&](size_t index, nir_def **at) {
        nir_def *dims[4];
        for (unsigned i = 0; i < 4; ++i) dims[i] = nir_imm_int(&b, d.dest[i]);
        return convolution_position(tile, dims, nir_iand_imm(&b, l.as_u32(args[index].ssa), 0xffff), at);
    };
    TensorElem elem;
    if (op == "data_size" && args.size() == 5 && datatype(1, elem))
        return set_int((capacity * tensor_elem_bits(elem) / 8 + 3) & ~3u);
    if (op == "tensor_num_elements" && args.size() == 6) return set_int(capacity);
    if (op == "tensor_init" && args.size() == 6) return true;
    if (op == "tensor_is_valid_element" && args.size() == 8 && args[2].ssa) {
        nir_def *at[4], *in = position(2, at);
        out.ssa = nir_iand(&b, in, nir_ult_imm(&b, nir_iand_imm(&b, l.as_u32(args[2].ssa), 0xffff), capacity));
        return true;
    }
    nir_variable *var, *other;
    nir_def *off, *other_off;
    if ((op == "tensor_copy" || op == "tensor_move") && args.size() == 7 && datatype(3, elem) && args[0].is_ptr &&
        args[1].is_ptr) {
        if (!private_object(args[0].ptr, var, off) || !private_object(args[1].ptr, other, other_off)) return false;
        const unsigned bits = tensor_elem_bits(elem);
        nir_variable *slot_var = l.create_temp_var(glsl_uint_type(), "conv_i");
        nir_store_var(&b, slot_var, nir_imm_int(&b, 0), 1);
        nir_loop *loop = nir_push_loop(&b);
        nir_def *slot = nir_load_var(&b, slot_var), *at = nir_imul_imm(&b, slot, bits / 8);
        nir_break_if(&b, nir_uge_imm(&b, slot, capacity));
        store_private(var, nir_iadd(&b, off, at), load_private(other, nir_iadd(&b, other_off, at), bits));
        nir_store_var(&b, slot_var, nir_iadd_imm(&b, slot, 1), 1);
        nir_pop_loop(&b, loop);
        return true;
    }
    if (op == "tensor_get_element_index" && args.size() == 5 && args[1].is_ptr && args[2].is_ptr && datatype(3, elem)) {
        if (!private_object(args[1].ptr, var, off) || !private_object(args[2].ptr, other, other_off)) return false;
        if (var != other) return unsupported("element of another cooperative tensor");
        out.ssa = nir_u2u16(&b, nir_ushr_imm(&b, nir_isub(&b, other_off, off), __builtin_ctz(tensor_elem_bits(elem) / 8)));
        return true;
    }
    // (desc, storage, slot, element type, coordinates, coordinate type, types[3], threads)
    if (op == "tensor_get_coordinate" && args.size() == 10 && args[2].ssa && args[4].is_ptr && datatype(5, elem) &&
        (elem == TensorElem::I32 || elem == TensorElem::U32) && int_type(32) != UINT32_MAX) {
        nir_def *at[4];
        position(2, at);
        for (unsigned i = 0; i < 4; ++i) {
            PointerRef p = args[4].ptr;
            p.byte_offset = nir_iadd_imm(&b, p.byte_offset ? p.byte_offset : nir_imm_int(&b, 0), i * 4);
            AirVal v;
            v.type_id = int_type(32);
            v.ssa = at[i];
            if (!l.lower_store(p, v, 4)) return false;
        }
        return true;
    }
    return unsupported("operation");
}

} // namespace gm::air::detail
#endif
