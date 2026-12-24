// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// matmul2d products without a matrix instruction (FP32, mixed float types, wide integers), shared by
// the threads of a simdgroup, and cooperative operands that have to move between threads.
#include "gm_air_to_nir_tensor_ops.h"

#ifdef GM_AIR_HAS_MESA

namespace gm::air::detail {

// One line of an operand along the shared axis: the elements a thread needs for one of its rows
// (left operand) or columns (right operand).
struct TensorOpsLowering::Line {
    nir_def *base = nullptr; // address of k = 0
    nir_def *step = nullptr; // bytes between two k
    nir_def *in = nullptr;   // false: the line is outside the tensor and reads zeros
    nir_def *cross = nullptr; // its row or column
    uint32_t block = 0;       // cross / 16, for an operand of one simdgroup
    bool dense = false;      // k is the innermost axis
};

static bool line_access(const TensorOpsLowering::Operand &o) {
    return !o.raw && tensor_elem_bits(o.elem) >= 8 && o.view.space != TensorSpace::Thread;
}

nir_def *TensorOpsLowering::raw_element(const Operand &o, bool left, const Line &line, nir_def *k, nir_def *&held) {
    // Both the block and the position inside a thread's group of eight are the same for all threads:
    // they follow from k and from the slot of the result. `held` is this thread's element of the block.
    nir_def *k_block = nir_ushr_imm(&b, k, 4);
    nir_def *block = left ? nir_iadd_imm(&b, k_block, line.block * o.raw_tile.block_cols)
                          : nir_iadd_imm(&b, nir_imul_imm(&b, k_block, o.raw_tile.block_cols), line.block);
    nir_def *slot = nir_iadd(&b, nir_ishl_imm(&b, block, 3), nir_iand_imm(&b, k, 7));
    nir_def *owner = nir_iadd(&b, nir_ishl_imm(&b, nir_iand_imm(&b, nir_ushr_imm(&b, k, 3), 1), 4),
                              nir_iand_imm(&b, line.cross, 15));
    const unsigned bits = tensor_elem_bits(o.elem);
    if (!held) held = load_private(o.raw_var, nir_iadd(&b, o.raw_off, nir_imul_imm(&b, slot, bits / 8)), bits);
    return _nir_build_shuffle(&b, held, owner);
}

// Every thread keeps its eight rows of a result block (one column) in registers and walks the shared
// axis once, four elements at a time. The order of the additions is that of the plain loop.
void TensorOpsLowering::emit_shared(const MatmulDesc &d, const Operand &left, const Operand &right,
                                    const Operand &dest, const MatmulTile &tile, nir_def *k_end) {
    const bool integer = dest.elem == TensorElem::I32;
    const unsigned dest_bytes = tensor_elem_bits(dest.elem) / 8;
    auto offset_type = [&](const TensorView &v, nir_def *x) {
        return v.space == TensorSpace::Device ? nir_u2u64(&b, x) : nir_u2u32(&b, x);
    };
    auto wide = [&](nir_def *raw, TensorElem e) { return integer ? to_i32(raw, e) : to_f32(raw, e); };

    // The part of the shared axis that both operands hold and that can be read four elements at a time.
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
    k_wide = nir_bcsel(&b, aligned, nir_iand_imm(&b, k_wide, ~3u), nir_imm_int(&b, 0));

    auto line = [&](const Operand &o, bool is_left, nir_def *cross, uint32_t block) {
        Line out;
        out.cross = cross;
        out.block = block;
        if (!line_access(o)) return out;
        const TensorView &v = o.view;
        const unsigned dim = is_left == o.swap ? 1 : 0, other = 1 - dim;
        nir_def *at = v.origin[other] ? nir_iadd(&b, v.origin[other], cross) : cross;
        out.in = nir_ult(&b, at, extent32(v, other));
        nir_def *offset = nir_bcsel(&b, out.in, nir_imul(&b, nir_u2u64(&b, at), v.stride[other]), nir_imm_int64(&b, 0));
        if (v.origin[dim]) offset = nir_iadd(&b, offset, nir_imul(&b, nir_u2u64(&b, v.origin[dim]), v.stride[dim]));
        out.base = nir_iadd(&b, v.base, offset_type(v, offset));
        out.step = offset_type(v, v.stride[dim]);
        out.dense = dim == 0;
        return out;
    };
    // Elements k .. k + count - 1 of a line.
    auto fetch = [&](const Operand &o, bool is_left, const Line &from, nir_def *k, unsigned count, nir_def **held,
                     nir_def **values) {
        const unsigned bits = tensor_elem_bits(o.elem);
        if (count == 1 || !from.base) {
            for (unsigned i = 0; i < count; ++i) {
                nir_def *at = nir_iadd_imm(&b, k, i), *row = is_left ? from.cross : at, *col = is_left ? at : from.cross;
                values[i] = wide(o.raw ? raw_element(o, is_left, from, at, held[i]) : operand_element(o, row, col, nullptr), o.elem);
            }
            return;
        }
        auto load = [&](nir_def *at, unsigned comps, unsigned align) {
            nir_def *address = nir_iadd(&b, from.base, nir_imul(&b, offset_type(o.view, at), from.step));
            return o.view.space == TensorSpace::Device ? nir_load_global(&b, comps, bits, address, .align_mul = align)
                                                       : nir_load_shared(&b, comps, bits, address, .align_mul = align);
        };
        nir_def *all = from.dense ? load(k, count, 4) : nullptr;
        for (unsigned i = 0; i < count; ++i) {
            nir_def *raw = all ? nir_channel(&b, all, i) : load(nir_iadd_imm(&b, k, i), 1, bits / 8);
            values[i] = wide(nir_bcsel(&b, from.in, raw, nir_imm_zero(&b, 1, bits)), o.elem);
        }
    };

    constexpr uint32_t kRows = 2, kCols = 4;
    for (uint32_t base_row = 0; base_row < tile.block_rows; base_row += kRows) {
        for (uint32_t base_col = 0; base_col < tile.block_cols; base_col += kCols) {
            const uint32_t rows = std::min(kRows, tile.block_rows - base_row) * 8;
            const uint32_t cols = std::min(kCols, tile.block_cols - base_col);
            nir_variable *acc[kRows * 8][kCols];
            nir_def *row_at[kRows * 8], *col_at[kCols], *coords[2];
            Line a[kRows * 8], c[kCols];
            auto slot_of = [&](uint32_t i, uint32_t j) { return ((base_row + i / 8) * tile.block_cols + base_col + j) * 8 + i % 8; };
            for (uint32_t i = 0; i < rows; ++i) {
                nir_def *col;
                slot_position(tile, nir_imm_int(&b, slot_of(i, 0)), row_at[i], col);
                a[i] = line(left, true, row_at[i], base_row + i / 8);
            }
            for (uint32_t j = 0; j < cols; ++j) {
                nir_def *row;
                slot_position(tile, nir_imm_int(&b, slot_of(0, j)), row, col_at[j]);
                c[j] = line(right, false, col_at[j], base_col + j);
            }
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t j = 0; j < cols; ++j) {
                    nir_def *start = nir_imm_int(&b, 0);
                    if (d.accumulate) {
                        operand_coords(dest, row_at[i], col_at[j], coords);
                        start = dest.raw ? load_private(dest.raw_var, nir_iadd_imm(&b, dest.raw_off, slot_of(i, j) * dest_bytes),
                                                        dest_bytes * 8)
                                         : load_raw(dest.view, coords, nullptr);
                        start = wide(start, dest.elem);
                    }
                    acc[i][j] = l.create_temp_var(glsl_uint_type(), "mm_acc");
                    nir_store_var(&b, acc[i][j], start, 1);
                }
            }
            nir_variable *k_var = l.create_temp_var(glsl_uint_type(), "mm_k");
            nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);
            for (unsigned count : {4u, 1u}) {
                nir_loop *loop = nir_push_loop(&b);
                nir_def *k = nir_load_var(&b, k_var);
                nir_break_if(&b, nir_uge(&b, k, count == 4 ? k_wide : k_end));
                nir_def *x[kRows * 8][4], *y[kCols][4];
                nir_def *held_rows[kRows][4] = {}, *held_cols[kCols][4] = {};
                for (uint32_t i = 0; i < rows; ++i) fetch(left, true, a[i], k, count, held_rows[i / 8], x[i]);
                for (uint32_t j = 0; j < cols; ++j) fetch(right, false, c[j], k, count, held_cols[j], y[j]);
                for (uint32_t i = 0; i < rows; ++i) {
                    for (uint32_t j = 0; j < cols; ++j) {
                        nir_def *sum = nir_load_var(&b, acc[i][j]);
                        for (unsigned e = 0; e < count; ++e)
                            sum = integer ? nir_iadd(&b, sum, nir_imul(&b, x[i][e], y[j][e])) : nir_ffma(&b, x[i][e], y[j][e], sum);
                        nir_store_var(&b, acc[i][j], sum, 1);
                    }
                }
                nir_store_var(&b, k_var, nir_iadd_imm(&b, k, count), 1);
                nir_pop_loop(&b, loop);
            }
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t j = 0; j < cols; ++j) {
                    nir_def *value = from_wide(nir_load_var(&b, acc[i][j]), dest.elem);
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
