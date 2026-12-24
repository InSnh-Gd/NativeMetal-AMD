// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// matmul2d products without a matrix instruction (FP32, mixed float types, wide integers), shared by
// the threads of a simdgroup, and cooperative operands that have to move between threads.
#include "gm_air_to_nir_tensor_ops.h"

#ifdef GM_AIR_HAS_MESA

namespace gm::air::detail {

static bool line_access(const TensorOpsLowering::Operand &o) {
    return !o.raw && tensor_elem_bits(o.elem) >= 8 && o.view.space != TensorSpace::Thread;
}

// Elements k_block * 16 .. + 15 of the lines through one cooperative block of a single simdgroup.
// Right operand: a thread already holds half of its column, and the thread 16 lanes away the rest.
// Left operand: lane i of each 16-lane row receives the row that slot i of that half multiplies, so
// that a later read of slot i is a broadcast within the row, which the hardware folds into the product.
void TensorOpsLowering::raw_lines(const Operand &o, bool left, uint32_t cross_block, uint32_t k_block, bool integer,
                                  nir_def **values) {
    const unsigned bytes = tensor_elem_bits(o.elem) / 8;
    const uint32_t block = left ? cross_block * o.raw_tile.block_cols + k_block : k_block * o.raw_tile.block_cols + cross_block;
    nir_def *lane = nir_load_subgroup_invocation(&b), *upper = nir_ushr_imm(&b, lane, 4);
    for (unsigned e = 0; e < 8; ++e) {
        nir_def *held = load_private(o.raw_var, nir_iadd_imm(&b, o.raw_off, (block * 8 + e) * bytes), bytes * 8);
        held = integer ? to_i32(held, o.elem) : to_f32(held, o.elem);
        if (left) {
            nir_def *row = nir_iadd(&b, nir_ishl_imm(&b, upper, 3), nir_iand_imm(&b, lane, 7));
            for (unsigned half = 0; half < 2; ++half)
                values[half * 8 + e] = _nir_build_shuffle(&b, held, nir_iadd_imm(&b, row, half * 16));
        } else {
            nir_def *other = nir_masked_swizzle_amd(&b, held, .swizzle_mask = 0x1f | (16 << 10), .fetch_inactive = 1);
            values[e] = nir_bcsel(&b, nir_ieq_imm(&b, upper, 0), held, other);
            values[8 + e] = nir_bcsel(&b, nir_ieq_imm(&b, upper, 0), other, held);
        }
    }
}

// The part of the shared axis that both operands hold and that can be read four elements at a time.
nir_def *TensorOpsLowering::wide_end(const Operand &left, const Operand &right, nir_def *k_end) {
    nir_def *k_wide = k_end, *aligned = nir_imm_true(&b);
    const Operand *inputs[2] = {&left, &right};
    for (unsigned i = 0; i < 2; ++i) {
        const Operand &o = *inputs[i];
        if (o.raw) continue;
        const unsigned dim = (i == 0) == o.swap ? 1 : 0;
        const TensorView &v = o.view;
        nir_def *extent = extent32(v, dim), *origin = v.origin[dim];
        if (origin)
            extent = nir_bcsel(&b, nir_ult(&b, origin, extent), nir_isub(&b, extent, origin), nir_imm_int(&b, 0));
        k_wide = nir_umin(&b, k_wide, extent);
        if (dim || !line_access(o)) continue;
        const unsigned bytes = tensor_elem_bits(o.elem) / 8;
        aligned = nir_iand(&b, aligned, nir_ieq_imm(&b, v.stride[0], bytes));
        if (bytes == 4) continue;
        nir_def *first = nir_u2u32(&b, v.base);
        if (origin) first = nir_iadd(&b, first, nir_imul_imm(&b, origin, bytes));
        aligned = nir_iand(&b, aligned, nir_ieq_imm(&b, nir_iand_imm(&b, nir_ior(&b, first, nir_u2u32(&b, v.stride[1])), 3), 0));
    }
    return nir_bcsel(&b, aligned, nir_iand_imm(&b, k_wide, ~3u), nir_imm_int(&b, 0));
}

static nir_def *offset_type(nir_builder &b, const TensorView &v, nir_def *x) {
    return v.space == TensorSpace::Device ? nir_u2u64(&b, x) : nir_u2u32(&b, x);
}

TensorOpsLowering::Line TensorOpsLowering::line_at(const Operand &o, bool left, nir_def *cross) {
    Line out;
    out.cross = cross;
    if (!line_access(o)) return out;
    const TensorView &v = o.view;
    const unsigned dim = left == o.swap ? 1 : 0, other = 1 - dim;
    nir_def *at = v.origin[other] ? nir_iadd(&b, v.origin[other], cross) : cross;
    out.in = nir_ult(&b, at, extent32(v, other));
    nir_def *offset = nir_bcsel(&b, out.in, nir_imul(&b, nir_u2u64(&b, at), v.stride[other]), nir_imm_int64(&b, 0));
    if (v.origin[dim]) offset = nir_iadd(&b, offset, nir_imul(&b, nir_u2u64(&b, v.origin[dim]), v.stride[dim]));
    out.base = nir_iadd(&b, v.base, offset_type(b, v, offset));
    out.step = offset_type(b, v, v.stride[dim]);
    out.dense = dim == 0;
    return out;
}

// Elements k .. k + count - 1 of a line, widened.
void TensorOpsLowering::fetch_line(const Operand &o, bool left, const Line &from, nir_def *k, unsigned count,
                                   bool integer, nir_def **values) {
    const unsigned bits = tensor_elem_bits(o.elem);
    auto wide = [&](nir_def *raw) { return integer ? to_i32(raw, o.elem) : to_f32(raw, o.elem); };
    if (count == 1 || !from.base) {
        for (unsigned i = 0; i < count; ++i) {
            nir_def *at = nir_iadd_imm(&b, k, i);
            values[i] = wide(operand_element(o, left ? from.cross : at, left ? at : from.cross, nullptr));
        }
        return;
    }
    auto load = [&](nir_def *at, unsigned comps, unsigned align) {
        nir_def *address = nir_iadd(&b, from.base, nir_imul(&b, offset_type(b, o.view, at), from.step));
        return o.view.space == TensorSpace::Device ? nir_load_global(&b, comps, bits, address, .align_mul = align)
                                                   : nir_load_shared(&b, comps, bits, address, .align_mul = align);
    };
    nir_def *all = from.dense ? load(k, count, 4) : nullptr;
    for (unsigned i = 0; i < count; ++i) {
        nir_def *raw = all ? nir_channel(&b, all, i) : load(nir_iadd_imm(&b, k, i), 1, bits / 8);
        values[i] = wide(nir_bcsel(&b, from.in, raw, nir_imm_zero(&b, 1, bits)));
    }
}

// Elements k .. k + count - 1 out of the sixteen of a block.
static void pick(nir_builder &b, nir_def *const *all, nir_def *k, unsigned count, nir_def **values) {
    const nir_scalar at = nir_get_scalar(k, 0);
    nir_def *level[16];
    std::copy(all, all + 16, level);
    for (unsigned bit = 8; bit >= count; bit /= 2) {
        nir_def *upper = nir_scalar_is_const(at) ? nir_imm_bool(&b, nir_scalar_as_uint(at) & bit) : nir_test_mask(&b, k, bit);
        for (unsigned i = 0; i < bit; ++i) level[i] = nir_bcsel(&b, upper, level[i + bit], level[i]);
    }
    std::copy(level, level + count, values);
}

// Adds the products of `rows` left and `cols` right lines to `acc`, walking the shared axis once and four
// elements at a time. The order of the additions is that of the plain loop. For cooperative operands,
// whose shared axis has the constant length `length`, the lines are those of blocks base_row, base_col ...
void TensorOpsLowering::accumulate_lines(const Operand &left, const Operand &right, const Line *a, uint32_t rows,
                                         uint32_t base_row, const Line *c, uint32_t cols, uint32_t base_col,
                                         uint32_t length, bool integer, nir_variable *const *acc, nir_def *k_wide,
                                         nir_def *k_end) {
    auto accumulate = [&](nir_def *k, unsigned count, nir_def *(*raw_a)[16], nir_def *(*raw_c)[16]) {
        nir_def *x[kLineRows][4], *y[kLineCols][4];
        for (uint32_t i = 0; i < rows; ++i) {
            if (!left.raw) {
                fetch_line(left, true, a[i], k, count, integer, x[i]);
                continue;
            }
            pick(b, raw_a[i / 8], k, count, x[i]);
            for (unsigned e = 0; e < count; ++e)
                x[i][e] = nir_masked_swizzle_amd(&b, x[i][e], .swizzle_mask = 0x10 | ((i % 8) << 10), .fetch_inactive = 1);
        }
        for (uint32_t j = 0; j < cols; ++j) {
            if (right.raw) pick(b, raw_c[j], k, count, y[j]);
            else fetch_line(right, false, c[j], k, count, integer, y[j]);
        }
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t j = 0; j < cols; ++j) {
                nir_def *sum = nir_load_var(&b, acc[i * cols + j]);
                for (unsigned e = 0; e < count; ++e)
                    sum = integer ? nir_iadd(&b, sum, nir_imul(&b, x[i][e], y[j][e])) : nir_ffma(&b, x[i][e], y[j][e], sum);
                nir_store_var(&b, acc[i * cols + j], sum, 1);
            }
        }
    };
    nir_variable *k_var = l.create_temp_var(glsl_uint_type(), "mm_k");
    nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);
    // Cooperative storage is addressed by constants only, one block of the axis at a time, so that it can
    // live in registers.
    const bool any_raw = left.raw || right.raw, all_raw = left.raw && right.raw;
    const bool unroll = all_raw && uint64_t(length) * rows * cols <= 4096;
    const uint32_t k_blocks = any_raw ? (length + 15) / 16 : 1;
    for (uint32_t k_block = 0; k_block < k_blocks; ++k_block) {
        nir_def *raw_a[kLineRows / 8][16], *raw_c[kLineCols][16];
        for (uint32_t i = 0; i < rows && left.raw; i += 8)
            raw_lines(left, true, base_row + i / 8, k_block, integer, raw_a[i / 8]);
        for (uint32_t j = 0; j < cols && right.raw; ++j)
            raw_lines(right, false, base_col + j, k_block, integer, raw_c[j]);
        const uint32_t first = k_block * 16, last = std::min(length, first + 16);
        for (uint32_t k = first; k < last && unroll; k += 4)
            accumulate(nir_imm_int(&b, k), std::min(4u, last - k), raw_a, raw_c);
        for (unsigned count : {4u, 1u}) {
            if (unroll || (count == 1 && all_raw && last % 4 == 0)) continue;
            nir_def *end = count == 4 ? k_wide : k_end;
            if (any_raw) end = nir_umin(&b, end, nir_imm_int(&b, last));
            nir_loop *loop = nir_push_loop(&b);
            nir_def *k = nir_load_var(&b, k_var);
            nir_break_if(&b, nir_uge(&b, k, end));
            accumulate(k, count, raw_a, raw_c);
            nir_store_var(&b, k_var, nir_iadd_imm(&b, k, count), 1);
            nir_pop_loop(&b, loop);
        }
    }
}

// Every thread keeps its eight rows of a result block (one column) in registers.
void TensorOpsLowering::emit_shared(const MatmulDesc &d, const Operand &left, const Operand &right,
                                    const Operand &dest, const MatmulTile &tile, nir_def *k_end) {
    const bool integer = dest.elem == TensorElem::I32;
    const unsigned dest_bytes = tensor_elem_bits(dest.elem) / 8;
    nir_def *k_wide = wide_end(left, right, k_end);
    // A cooperative operand beside a tensor needs registers for both its storage and the tensor's lines.
    const uint32_t row_step = left.raw != right.raw ? 1 : kLineRows / 8;
    for (uint32_t base_row = 0; base_row < tile.block_rows; base_row += row_step) {
        for (uint32_t base_col = 0; base_col < tile.block_cols; base_col += kLineCols) {
            const uint32_t rows = std::min(row_step, tile.block_rows - base_row) * 8;
            const uint32_t cols = std::min(kLineCols, tile.block_cols - base_col);
            nir_variable *acc[kLineRows * kLineCols];
            nir_def *row_at[kLineRows], *col_at[kLineCols], *coords[2];
            Line a[kLineRows], c[kLineCols];
            auto slot_of = [&](uint32_t i, uint32_t j) { return ((base_row + i / 8) * tile.block_cols + base_col + j) * 8 + i % 8; };
            for (uint32_t i = 0; i < rows; ++i) {
                nir_def *col;
                slot_position(tile, nir_imm_int(&b, slot_of(i, 0)), row_at[i], col);
                a[i] = line_at(left, true, row_at[i]);
            }
            for (uint32_t j = 0; j < cols; ++j) {
                nir_def *row;
                slot_position(tile, nir_imm_int(&b, slot_of(0, j)), row, col_at[j]);
                c[j] = line_at(right, false, col_at[j]);
            }
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t j = 0; j < cols; ++j) {
                    nir_def *start = nir_imm_int(&b, 0);
                    if (d.accumulate) {
                        operand_coords(dest, row_at[i], col_at[j], coords);
                        start = dest.raw ? load_private(dest.raw_var, nir_iadd_imm(&b, dest.raw_off, slot_of(i, j) * dest_bytes),
                                                        dest_bytes * 8)
                                         : load_raw(dest.view, coords, nullptr);
                        start = integer ? start : to_f32(start, dest.elem);
                    }
                    acc[i * cols + j] = l.create_temp_var(glsl_uint_type(), "mm_acc");
                    nir_store_var(&b, acc[i * cols + j], start, 1);
                }
            }
            accumulate_lines(left, right, a, rows, base_row, c, cols, base_col, d.k, integer, acc, k_wide, k_end);
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t j = 0; j < cols; ++j) {
                    nir_def *value = from_wide(nir_load_var(&b, acc[i * cols + j]), dest.elem);
                    if (dest.raw) {
                        store_private(dest.raw_var, nir_iadd_imm(&b, dest.raw_off, slot_of(i, j) * dest_bytes), value);
                        continue;
                    }
                    operand_coords(dest, row_at[i], col_at[j], coords);
                    store_raw(dest.view, coords, nir_iand(&b, nir_ult_imm(&b, row_at[i], d.m), nir_ult_imm(&b, col_at[j], d.n)), value);
                }
            }
        }
    }
}

// A cooperative operand of several simdgroups: its owners publish it in threadgroup memory, and the
// product reads it like a threadgroup tensor. The scope is the whole threadgroup, as the barrier needs.
bool TensorOpsLowering::share_operand(Operand &o, uint32_t threads) {
    const auto &info = b.shader->info;
    const uint32_t group = uint32_t(info.workgroup_size[0]) * info.workgroup_size[1] * info.workgroup_size[2];
    if (l.entry_.stage != AirStage::Compute || (!info.workgroup_size_variable && group != threads))
        return unsupported("cooperative operands over a part of the threadgroup");
    const MatmulTile tile = o.raw_tile;
    const unsigned bytes = tensor_elem_bits(o.elem) / 8;
    const uint32_t base = (info.shared_size + 15u) & ~15u, size = tile.rows * tile.cols * bytes;
    if (size > 65536u || base > 65536u - size) return unsupported("cooperative operand exceeds threadgroup memory");
    b.shader->info.shared_size = base + size;
    l.meta_.uses_shared_mem = true;
    for (uint32_t slot = 0; slot < tile.capacity(); ++slot) {
        nir_def *row, *col;
        slot_position(tile, nir_imm_int(&b, slot), row, col);
        nir_if *in = nir_push_if(&b, nir_iand(&b, nir_ult_imm(&b, row, tile.rows), nir_ult_imm(&b, col, tile.cols)));
        nir_def *at = nir_imul_imm(&b, nir_iadd(&b, nir_imul_imm(&b, row, tile.cols), col), bytes);
        nir_store_shared(&b, load_private(o.raw_var, nir_iadd_imm(&b, o.raw_off, slot * bytes), bytes * 8),
                         nir_iadd_imm(&b, at, base), .write_mask = 1, .align_mul = bytes);
        nir_pop_if(&b, in);
    }
    o.raw = o.swap = false;
    o.view = TensorView{};
    o.view.space = TensorSpace::Threadgroup;
    o.view.elem = o.elem;
    o.view.rank = 2;
    o.view.elem_bytes = nir_imm_int64(&b, bytes);
    o.view.odd = nir_imm_int64(&b, 0);
    o.view.base = nir_imm_int(&b, base);
    o.view.valid = nir_imm_true(&b);
    o.view.extent[0] = nir_imm_int64(&b, tile.cols);
    o.view.extent[1] = nir_imm_int64(&b, tile.rows);
    o.view.stride[0] = nir_imm_int64(&b, bytes);
    o.view.stride[1] = nir_imm_int64(&b, uint64_t(tile.cols) * bytes);
    return true;
}

void TensorOpsLowering::share_barrier() {
    struct _nir_barrier_indices indices{};
    indices.execution_scope = indices.memory_scope = SCOPE_WORKGROUP;
    indices.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
    indices.memory_modes = nir_var_mem_shared;
    _nir_build_barrier(&b, indices);
}

} // namespace gm::air::detail
#endif
