// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// mpp::tensor_ops::matmul2d over tensor views.
//
// Operand pairs that the Wave32 16x16x16 matrix instructions accept, directly or after an exact
// widening of 4/8-bit integers, run on them. Every other pair, and every op scoped to one thread,
// runs as a scalar loop. Accumulation is always FP32 or INT32; narrower results are rounded once.
#include "gm_air_to_nir_tensor_ops.h"

#ifdef GM_AIR_HAS_MESA

namespace gm::air::detail {

TensorElem elem_from_token(const std::string &t) {
    static constexpr std::pair<const char *, TensorElem> names[] = {
        {"f32", TensorElem::F32}, {"f16", TensorElem::F16}, {"b16", TensorElem::BF16}, {"bf", TensorElem::BF16}, {"i8", TensorElem::I8},
        {"ui8", TensorElem::U8},  {"i32", TensorElem::I32}, {"i4", TensorElem::I4},    {"ui4", TensorElem::U4},
        {"fp8e4m3", TensorElem::FP8E4M3}, {"fp8e5m2", TensorElem::FP8E5M2},
    };
    for (const auto &[text, elem] : names)
        if (t == text) return elem;
    return TensorElem::None;
}

// __tensor_ops_datatype of the framework headers.
TensorElem elem_from_datatype(uint64_t code) {
    switch (static_cast<uint32_t>(code)) {
    case 0x10000020u: return TensorElem::F32;
    case 0x10000010u: return TensorElem::F16;
    case 0x90000010u: return TensorElem::BF16;
    case 0x10000008u: return TensorElem::FP8E4M3;
    case 0x90000008u: return TensorElem::FP8E5M2;
    case 0x20000004u: return TensorElem::I4;
    case 0x20000008u: return TensorElem::I8;
    case 0x20000020u: return TensorElem::I32;
    case 4u: return TensorElem::U4;
    case 8u: return TensorElem::U8;
    case 32u: return TensorElem::U32;
    default: return TensorElem::None;
    }
}

bool space_from_token(const std::string &t, TensorSpace &space) {
    if (t == "dv") space = TensorSpace::Device;
    else if (t == "tg") space = TensorSpace::Threadgroup;
    else if (t == "th") space = TensorSpace::Thread;
    else return false;
    return true;
}

namespace {

constexpr char kPrefix[] = "__tensorops_impl_matmul2d_op_";

enum OperandIndex : unsigned { kLeft, kRight, kDestination };

bool is_int(TensorElem e) {
    return e == TensorElem::I8 || e == TensorElem::U8 || e == TensorElem::I4 || e == TensorElem::U4 ||
           e == TensorElem::I32 || e == TensorElem::U32 || e == TensorElem::I16 || e == TensorElem::U16;
}

uint32_t div_up(uint32_t a, uint32_t n) { return (a + n - 1u) / n; }

// Tiles of the framework are at most a few hundred elements wide; the bound keeps slot math in 32 bits.
constexpr uint32_t kMaxTile = 4096;

bool make_desc(const uint32_t (&w)[7], MatmulDesc &d) {
    d.m = w[0];
    d.n = w[1];
    d.k = (w[2] == 0u || w[2] >= 0x7fffffffu) ? 0u : w[2];
    d.transpose_left = w[3] != 0;
    d.transpose_right = w[4] != 0;
    d.accumulate = w[6] != 0;
    return d.m && d.n && d.m <= kMaxTile && d.n <= kMaxTile && d.k <= 65536u && w[6] <= 1u;
}

MatmulTile tile_of(const MatmulDesc &d, unsigned operand, uint32_t threads) {
    if (operand == kLeft) return MatmulTile::make(d.m, d.k, threads, true);
    if (operand == kRight) return MatmulTile::make(d.k, d.n, threads, false);
    return MatmulTile::make(d.m, d.n, threads, false);
}

uint32_t storage_bytes(uint32_t count, TensorElem e) { return (count * tensor_elem_bits(e) / 8u + 3u) & ~3u; }

// Elements each thread holds of a reduced product. Row results have one value per row, repeated by the
// 16 threads that share the row; column results have one value per column, repeated by the two owners.
uint32_t reduction_capacity(const MatmulTile &tile, uint64_t dim) {
    return dim == 0 ? tile.block_rows * 8u : tile.block_cols;
}

} // namespace

MatmulTile MatmulTile::make(uint32_t rows, uint32_t cols, uint32_t threads, bool left_layout) {
    MatmulTile t;
    t.rows = rows;
    t.cols = cols;
    t.simdgroups = threads / 32u;
    t.left_layout = left_layout;
    if (!t.simdgroups) return t;
    const uint32_t br = div_up(rows, 16), bc = div_up(cols, 16);
    uint32_t best = UINT32_MAX;
    for (uint32_t r = 1; r <= t.simdgroups; ++r) {
        if (t.simdgroups % r) continue;
        const uint32_t c = t.simdgroups / r, share = div_up(br, r) * div_up(bc, c);
        if (share >= best) continue;
        best = share;
        t.split_rows = r;
        t.split_cols = c;
    }
    t.block_rows = div_up(br, t.split_rows);
    t.block_cols = div_up(bc, t.split_cols);
    return t;
}

bool fold_cooperative_size(const std::string &callee, const std::function<bool(size_t, uint64_t &)> &operand,
                           uint64_t &result) {
    const std::string prefix = kPrefix;
    size_t first, types = 7;
    uint64_t which = kDestination, dim = 2;
    if (callee == prefix + "cooperative_tensor_data_size") {
        if (!operand(0, which) || which > kDestination) return false;
        first = 1;
    } else if (callee == prefix + "cooperative_destination_data_size") {
        first = 0;
    } else if (callee == prefix + "cooperative_reduction_destination_data_size") {
        first = 0;
        types = 8;
        if (!operand(7, dim) || dim > 1) return false;
    } else {
        return false;
    }
    uint32_t w[7];
    for (size_t i = 0; i < 7; ++i) {
        uint64_t v = 0;
        if (!operand(first + i, v)) return false;
        w[i] = static_cast<uint32_t>(v);
    }
    uint64_t type = 0, threads = 0;
    MatmulDesc d;
    if (!make_desc(w, d) || !operand(first + types + which, type) || !operand(first + types + 3, threads) ||
        (which != kDestination && !d.k))
        return false;
    const MatmulTile tile = tile_of(d, which, static_cast<uint32_t>(threads));
    result = storage_bytes(dim < 2 ? reduction_capacity(tile, dim) : tile.capacity(), elem_from_datatype(type));
    return result != 0;
}

/* ---- operands ---- */

// The words of a constant that `value_id` points at, directly or through one whole local copy.
bool TensorOpsLowering::constant_object(AirToNirLowerer &l, const AirFunction &fn, uint32_t value_id,
                                        uint32_t min_bytes, uint32_t max_bytes, std::vector<uint32_t> &words) {
    const auto &mod = *l.cur_mod_;
    auto strip = [&](uint32_t id) {
        for (int depth = 0; depth < 8; ++depth) {
            const AirInst *i = fn.get_inst(id);
            if (i && i->kind == InstKind::Cast && i->opcode == 11u) id = i->operands[0];
            else if (const AirConstant *c = mod.lookup_constant(&fn, id);
                     c && c->kind == ValueKind::ConstExprCast && c->opcode == 11u && c->elems.size() == 1)
                id = c->elems[0];
            else break;
        }
        return id;
    };
    const uint32_t root = strip(value_id);
    uint32_t source = root;
    if (const AirInst *i = fn.get_inst(root)) {
        if (i->kind != InstKind::Alloca) return false;
        source = UINT32_MAX;
        for (const auto &bb : fn.blocks) {
            for (const auto &u : bb.insts) {
                if (u.kind == InstKind::Store && !u.operands.empty()) {
                    uint32_t base = strip(u.operands[0]);
                    while (const AirInst *g = fn.get_inst(base)) {
                        if (g->kind != InstKind::Gep) break;
                        base = strip(g->operands[0]);
                    }
                    if (base == root) return false;
                }
                if (u.kind != InstKind::Call || u.operands.size() < 3) continue;
                const AirFunction *callee = mod.lookup_function(u.callee_val_id);
                if (!callee || !starts_with(callee->name, "llvm.memcpy") || strip(u.operands[0]) != root) continue;
                const uint32_t from = strip(u.operands[1]);
                if (source != UINT32_MAX && source != from) return false;
                source = from;
            }
        }
    }
    const AirGlobalVar *g = source == UINT32_MAX ? nullptr : mod.lookup_global(source);
    const AirConstant *init = g && g->is_const && g->init_val_id ? mod.lookup_constant(nullptr, g->init_val_id - 1u)
                                                                 : nullptr;
    const uint32_t bytes = init ? mod.type_size_bytes(g->value_type_id) : 0;
    if (!init || bytes < min_bytes || bytes > max_bytes) return false;
    words.assign((bytes + 3u) / 4u, 0);
    l.flatten_const_to_words(*init, words, 0);
    return true;
}

bool TensorOpsLowering::trace_descriptor(uint32_t value_id, MatmulDesc &desc) {
    std::vector<uint32_t> w;
    if (!constant_object(l, *l.cur_fn_, value_id, 20, 20, w))
        return unsupported("operation descriptor is not a constant");
    const uint32_t fields[7] = {w[0], w[1], w[2], w[3] & 255u, (w[3] >> 8) & 255u, (w[3] >> 16) & 255u, w[4]};
    return make_desc(fields, desc) || unsupported("tile size or mode");
}

bool TensorOpsLowering::inline_descriptor(size_t first, MatmulDesc &desc) {
    uint32_t w[7];
    for (size_t i = 0; i < 7; ++i) {
        uint64_t v = 0;
        if (!constant(first + i, v)) return unsupported("operation descriptor is not a constant");
        w[i] = static_cast<uint32_t>(v);
    }
    return make_desc(w, desc) || unsupported("tile size or mode");
}

bool TensorOpsLowering::thread_count(size_t index, uint32_t &threads) {
    uint64_t v = 0;
    if (index >= inst.operands.size() || !fold_alloca_count(l, *l.cur_fn_, inst.operands[index], v) ||
        (v != 1 && (v % 32 || !v || v > 1024)))
        return unsupported("execution scope");
    threads = static_cast<uint32_t>(v);
    return true;
}

// Index width of the offsets stored in front of a sliced handle, read from the object's type.
uint32_t TensorOpsLowering::offset_index_bytes(uint32_t value_id) const {
    const auto &types = l.cur_mod_->types;
    const AirInst *i = l.cur_fn_->get_inst(value_id);
    while (i && i->kind == InstKind::Cast && i->opcode == 11u) i = l.cur_fn_->get_inst(i->operands[0]);
    if (!i || i->kind != InstKind::Alloca) return 0;
    uint32_t t = i->aux_type_id;
    for (int depth = 0; depth < 8 && t < types.size(); ++depth) {
        const AirType &type = types[t];
        if (type.kind == TypeKind::Struct && !type.fields.empty()) t = type.fields[0];
        else if (type.kind == TypeKind::Array) t = type.elem_type;
        else return type.kind == TypeKind::Integer ? type.bit_width / 8u : 0u;
    }
    return 0;
}

bool TensorOpsLowering::operand_view(size_t index, uint32_t kind, TensorSpace space, TensorElem elem,
                                     uint32_t rank, TensorView &view) {
    if (!args[index].is_ptr) return unsupported("tensor operand");
    const PointerRef &object = args[index].ptr;
    if (kind == 2u) { // tensor_inline
        return private_view(object, rank, elem, space, 4, view);
    }
    if (kind > 1u || space != TensorSpace::Device) return unsupported("tensor operand");
    uint32_t pointer_type = UINT32_MAX;
    const auto &types = l.cur_mod_->types;
    for (uint32_t t = 0; t < types.size() && pointer_type == UINT32_MAX; ++t)
        if (types[t].kind == TypeKind::Pointer && types[t].addr_space == 1u) pointer_type = t;
    if (pointer_type == UINT32_MAX) return unsupported("tensor operand");
    uint32_t index_bytes = 0, pointer_off = 0;
    if (kind == 1u) { // tensor_offset: {index offsets[rank], handle}
        index_bytes = offset_index_bytes(inst.operands[index]);
        if (index_bytes != 2u && index_bytes != 4u && index_bytes != 8u) return unsupported("slice offsets");
        pointer_off = (rank * index_bytes + 7u) & ~7u;
    }
    PointerRef field = object;
    nir_def *base = object.byte_offset ? object.byte_offset : nir_imm_int(&b, 0);
    field.byte_offset = nir_iadd_imm(&b, base, pointer_off);
    AirVal handle;
    if (!l.lower_load(field, pointer_type, 8, handle)) return false;
    if (!handle.is_ptr) return unsupported("tensor handle has no traceable descriptor");
    if (!global_view(handle.ptr, rank, elem, view)) return false;
    if (!index_bytes) return true;
    nir_variable *var;
    nir_def *off;
    if (!private_object(object, var, off)) return false;
    for (uint32_t d = 0; d < rank; ++d) {
        nir_def *v = load_private(var, nir_iadd_imm(&b, off, d * index_bytes), index_bytes * 8u);
        view.origin[d] = nir_i2i32(&b, v);
    }
    return true;
}

/* ---- element access ---- */

nir_def *TensorOpsLowering::extent32(const TensorView &view, unsigned dim) {
    return nir_u2u32(&b, nir_umin(&b, view.extent[dim], nir_imm_int64(&b, INT32_MAX)));
}

void TensorOpsLowering::operand_coords(const Operand &o, nir_def *row, nir_def *col, nir_def **coords) {
    coords[0] = o.swap ? row : col;
    coords[1] = o.swap ? col : row;
}

nir_def *TensorOpsLowering::inside(const TensorView &view, nir_def *const *coords) {
    nir_def *in = nir_imm_true(&b);
    for (uint32_t d = 0; d < view.rank; ++d) {
        nir_def *at = view.origin[d] ? nir_iadd(&b, view.origin[d], coords[d]) : coords[d];
        in = nir_iand(&b, in, nir_ult(&b, at, extent32(view, d)));
    }
    return in;
}

static nir_def *element_offset(nir_builder &b, const TensorView &view, nir_def *const *coords,
                               nir_def **nibble) {
    nir_def *offset = nir_imm_int64(&b, 0);
    const bool packed = tensor_elem_bits(view.elem) == 4;
    for (uint32_t d = 0; d < view.rank; ++d) {
        nir_def *at = view.origin[d] ? nir_iadd(&b, view.origin[d], coords[d]) : coords[d];
        if (packed && d == 0) {
            at = nir_iadd(&b, at, nir_u2u32(&b, view.odd));
            *nibble = nir_iand_imm(&b, at, 1);
            offset = nir_iadd(&b, offset, nir_u2u64(&b, nir_ushr_imm(&b, at, 1)));
        } else {
            offset = nir_iadd(&b, offset, nir_imul(&b, nir_u2u64(&b, at), view.stride[d]));
        }
    }
    return offset;
}

// Reads zero outside the tensor. The caller has established that element (0, 0) exists.
nir_def *TensorOpsLowering::load_raw(const TensorView &view, nir_def *const *coords, nir_def *guard) {
    const unsigned bits = std::max(8u, tensor_elem_bits(view.elem));
    nir_def *in = inside(view, coords), *nibble = nullptr;
    if (guard) in = nir_iand(&b, in, guard);
    nir_def *offset = nir_bcsel(&b, in, element_offset(b, view, coords, &nibble), nir_imm_int64(&b, 0));
    nir_def *value;
    if (view.space == TensorSpace::Device)
        value = nir_load_global(&b, 1, bits, nir_iadd(&b, view.base, offset), .align_mul = bits / 8);
    else if (view.space == TensorSpace::Threadgroup)
        value = nir_load_shared(&b, 1, bits, nir_iadd(&b, view.base, nir_u2u32(&b, offset)), .align_mul = bits / 8);
    else
        value = load_private(view.thread_var, nir_iadd(&b, view.base, nir_u2u32(&b, offset)), bits);
    if (nibble) {
        // The even element of a packed pair is the low half of its byte.
        nir_def *shift = nir_ishl_imm(&b, nibble, 2);
        value = nir_iand_imm(&b, nir_ushr(&b, nir_u2u32(&b, value), shift), 15);
        if (view.elem == TensorElem::I4) value = nir_ishr_imm(&b, nir_ishl_imm(&b, value, 28), 28);
        value = nir_u2u8(&b, value);
    }
    return nir_bcsel(&b, in, value, nir_imm_zero(&b, 1, bits));
}

void TensorOpsLowering::store_raw(const TensorView &view, nir_def *const *coords, nir_def *guard, nir_def *value) {
    const unsigned bytes = value->bit_size / 8;
    nir_def *in = inside(view, coords), *nibble = nullptr;
    if (guard) in = nir_iand(&b, in, guard);
    nir_if *write = nir_push_if(&b, in);
    nir_def *offset = element_offset(b, view, coords, &nibble);
    if (view.space == TensorSpace::Device)
        nir_store_global(&b, value, nir_iadd(&b, view.base, offset), .write_mask = 1, .align_mul = bytes);
    else if (view.space == TensorSpace::Threadgroup)
        nir_store_shared(&b, value, nir_iadd(&b, view.base, nir_u2u32(&b, offset)), .write_mask = 1, .align_mul = bytes);
    else
        store_private(view.thread_var, nir_iadd(&b, view.base, nir_u2u32(&b, offset)), value);
    nir_pop_if(&b, write);
}

nir_def *TensorOpsLowering::to_f32(nir_def *raw, TensorElem e) {
    switch (e) {
    case TensorElem::F16: return nir_f2f32(&b, raw);
    case TensorElem::BF16: return nir_bf2f(&b, raw);
    case TensorElem::I8: case TensorElem::I4: return nir_i2f32(&b, raw);
    case TensorElem::U8: case TensorElem::U4: return nir_u2f32(&b, raw);
    case TensorElem::FP8E5M2: return nir_f2f32(&b, nir_ishl_imm(&b, nir_u2u16(&b, raw), 8)); // the high half of FP16
    case TensorElem::FP8E4M3: {
        // No infinities or NaNs: 0x7f is 480.
        nir_def *w = nir_u2u32(&b, raw), *low = nir_iand_imm(&b, w, 7);
        nir_def *normal = nir_iadd_imm(&b, nir_ishl_imm(&b, nir_iand_imm(&b, w, 127), 20), 120u << 23);
        nir_def *magnitude = nir_bcsel(&b, nir_ieq_imm(&b, nir_iand_imm(&b, w, 0x78), 0),
                                       nir_fmul_imm(&b, nir_u2f32(&b, low), 1.0 / 512.0), normal);
        return nir_ior(&b, magnitude, nir_ishl_imm(&b, nir_iand_imm(&b, w, 128), 24));
    }
    default: return raw;
    }
}

nir_def *TensorOpsLowering::to_i32(nir_def *raw, TensorElem e) {
    if (raw->bit_size == 32) return raw;
    return e == TensorElem::I8 || e == TensorElem::I4 ? nir_i2i32(&b, raw) : nir_u2u32(&b, raw);
}

nir_def *TensorOpsLowering::from_wide(nir_def *value, TensorElem e) {
    if (e == TensorElem::F16) return nir_f2f16(&b, value);
    if (e == TensorElem::BF16) return air_to_nir_f32_to_bfloat_rte(&b, value);
    return value;
}

nir_def *TensorOpsLowering::to_matrix_element(nir_def *raw, TensorElem e, enum glsl_base_type type) {
    if (type == GLSL_TYPE_FLOAT16 && e != TensorElem::F16) return nir_f2f16(&b, to_f32(raw, e));
    if (type == GLSL_TYPE_BFLOAT16 && e != TensorElem::BF16) return air_to_nir_f32_to_bfloat_rte(&b, to_f32(raw, e));
    return raw;
}

// Logical position of a thread's slot-th element inside the tile.
void TensorOpsLowering::slot_position(const MatmulTile &t, nir_def *slot, nir_def *&row, nir_def *&col) {
    if (!t.simdgroups) {
        row = nir_udiv_imm(&b, slot, t.cols);
        col = nir_umod_imm(&b, slot, t.cols);
        return;
    }
    nir_def *lane = nir_load_subgroup_invocation(&b);
    nir_def *narrow = nir_iand_imm(&b, lane, 15);
    nir_def *wide = nir_iadd(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4), 3), nir_iand_imm(&b, slot, 7));
    nir_def *block = nir_ushr_imm(&b, slot, 3);
    nir_def *r = nir_udiv_imm(&b, block, t.block_cols), *c = nir_umod_imm(&b, block, t.block_cols);
    if (t.simdgroups > 1) {
        nir_def *group = nir_umod_imm(&b, nir_load_subgroup_id(&b), t.simdgroups);
        r = nir_iadd(&b, r, nir_imul_imm(&b, nir_udiv_imm(&b, group, t.split_cols), t.block_rows));
        c = nir_iadd(&b, c, nir_imul_imm(&b, nir_umod_imm(&b, group, t.split_cols), t.block_cols));
    }
    row = nir_iadd(&b, nir_ishl_imm(&b, r, 4), t.left_layout ? narrow : wide);
    col = nir_iadd(&b, nir_ishl_imm(&b, c, 4), t.left_layout ? wide : narrow);
}

/* ---- matmul ---- */

nir_def *TensorOpsLowering::operand_element(const Operand &o, nir_def *row, nir_def *col, nir_def *guard) {
    nir_def *coords[2];
    if (!o.raw) {
        operand_coords(o, row, col, coords);
        return load_raw(o.view, coords, guard);
    }
    // Only reached for storage that one thread owns completely.
    nir_def *slot = nir_iadd(&b, nir_imul_imm(&b, row, o.raw_tile.cols), col);
    const unsigned bits = tensor_elem_bits(o.elem);
    return load_private(o.raw_var, nir_iadd(&b, o.raw_off, nir_imul_imm(&b, slot, bits / 8)), bits);
}

void TensorOpsLowering::emit_scalar(const MatmulDesc &d, const Operand &left, const Operand &right,
                                    const Operand &dest, const MatmulTile &tile, nir_def *k_end) {
    const bool integer = dest.elem == TensorElem::I32;
    const unsigned dest_bytes = tensor_elem_bits(dest.elem) / 8;
    nir_variable *slot_var = l.create_temp_var(glsl_uint_type(), "mm_slot");
    nir_variable *k_var = l.create_temp_var(glsl_uint_type(), "mm_k");
    nir_variable *acc_var = l.create_temp_var(glsl_uint_type(), "mm_acc");
    nir_store_var(&b, slot_var, nir_imm_int(&b, 0), 1);
    nir_loop *slots = nir_push_loop(&b);
    nir_def *slot = nir_load_var(&b, slot_var);
    nir_break_if(&b, nir_uge_imm(&b, slot, tile.capacity()));
    nir_def *row, *col, *coords[2];
    slot_position(tile, slot, row, col);
    nir_def *in = nir_iand(&b, nir_ult_imm(&b, row, d.m), nir_ult_imm(&b, col, d.n));
    operand_coords(dest, row, col, coords);
    nir_def *raw_off = dest.raw ? nir_iadd(&b, dest.raw_off, nir_imul_imm(&b, slot, dest_bytes)) : nullptr;
    nir_def *active = dest.raw ? in : nir_iand(&b, in, inside(dest.view, coords));
    nir_if *work = nir_push_if(&b, active);
    {
        nir_def *start = nir_imm_int(&b, 0);
        if (d.accumulate) {
            start = dest.raw ? load_private(dest.raw_var, raw_off, dest_bytes * 8) : load_raw(dest.view, coords, nullptr);
            if (!integer) start = to_f32(start, dest.elem);
        }
        nir_store_var(&b, acc_var, start, 1);
        nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);
        nir_loop *inner = nir_push_loop(&b);
        nir_def *k = nir_load_var(&b, k_var);
        nir_break_if(&b, nir_uge(&b, k, k_end));
        nir_def *x = operand_element(left, row, k, nullptr), *y = operand_element(right, k, col, nullptr);
        nir_def *acc = nir_load_var(&b, acc_var);
        acc = integer ? nir_iadd(&b, acc, nir_imul(&b, to_i32(x, left.elem), to_i32(y, right.elem)))
                      : nir_ffma(&b, to_f32(x, left.elem), to_f32(y, right.elem), acc);
        nir_store_var(&b, acc_var, acc, 1);
        nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
        nir_pop_loop(&b, inner);
        nir_def *result = from_wide(nir_load_var(&b, acc_var), dest.elem);
        if (dest.raw) store_private(dest.raw_var, raw_off, result);
        else store_raw(dest.view, coords, nullptr, result);
    }
    nir_pop_if(&b, work);
    nir_store_var(&b, slot_var, nir_iadd_imm(&b, slot, 1), 1);
    nir_pop_loop(&b, slots);
}

// Loads the 16x16 operand block at (row, col). `k_end` ends the shared axis of the product.
void TensorOpsLowering::load_block(const Operand &o, bool left, nir_def *row, nir_def *col, nir_def *k_end,
                                   uint32_t raw_block, enum glsl_base_type elem, nir_variable *var) {
    nir_deref_instr *matrix = nir_build_deref_var(&b, var);
    const unsigned bits = tensor_elem_bits(o.elem);
    const unsigned bytes = bits / 8;
    nir_def *lane = nir_load_subgroup_invocation(&b);
    nir_def *narrow = nir_iand_imm(&b, lane, 15);
    nir_def *wide = nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4), 3);
    auto each = [&]() {
        nir_cmat_construct(&b, &matrix->def, nir_imm_zero(&b, 1, glsl_base_type_get_bit_size(elem)));
        for (unsigned i = 0; i < 8; ++i) {
            nir_def *other = nir_iadd_imm(&b, wide, i), *value;
            if (o.raw) {
                value = load_private(o.raw_var, nir_iadd_imm(&b, o.raw_off, (raw_block * 8 + i) * bytes), bits);
            } else {
                nir_def *r = nir_iadd(&b, row, left ? narrow : other), *c = nir_iadd(&b, col, left ? other : narrow);
                nir_def *coords[2];
                operand_coords(o, r, c, coords);
                value = load_raw(o.view, coords, nir_ult(&b, left ? c : r, k_end));
            }
            nir_cmat_insert(&b, &matrix->def, to_matrix_element(value, o.elem, elem), &matrix->def, nir_imm_int(&b, i));
        }
    };
    const bool native = bits == static_cast<unsigned>(glsl_base_type_get_bit_size(elem)) &&
                        (elem != GLSL_TYPE_FLOAT16 || o.elem == TensorElem::F16) &&
                        (elem != GLSL_TYPE_BFLOAT16 || o.elem == TensorElem::BF16);
    if (o.raw || !native || o.view.space != TensorSpace::Device) {
        each();
        return;
    }
    // Whole blocks of a dense row are read by the hardware's block loads.
    const TensorView &v = o.view;
    nir_def *coords[2];
    operand_coords(o, row, col, coords);
    nir_def *full = nir_uge(&b, k_end, nir_iadd_imm(&b, left ? col : row, 16));
    for (unsigned dim = 0; dim < 2; ++dim) {
        nir_def *at = v.origin[dim] ? nir_iadd(&b, v.origin[dim], coords[dim]) : coords[dim];
        nir_def *extent = extent32(v, dim);
        full = nir_iand(&b, full, nir_iand(&b, nir_ult(&b, at, extent), nir_uge_imm(&b, nir_isub(&b, extent, at), 16)));
    }
    nir_def *nibble = nullptr;
    nir_def *address = nir_iadd(&b, v.base, element_offset(b, v, coords, &nibble));
    nir_def *unaligned = nir_iand_imm(&b, nir_ior(&b, address, v.stride[1]), 7);
    full = nir_iand(&b, full, nir_ieq_imm(&b, unaligned, 0));
    full = nir_iand(&b, full, nir_ieq_imm(&b, v.stride[0], bytes));
    full = nir_iand(&b, full, nir_ult(&b, v.stride[1], nir_imm_int64(&b, INT32_MAX)));
    nir_if *direct = nir_push_if(&b, full);
    nir_deref_instr *memory = nir_build_deref_cast(&b, address, nir_var_mem_global, glsl_scalar_type(elem), bytes);
    nir_def *pitch = nir_ushr_imm(&b, nir_u2u32(&b, v.stride[1]), __builtin_ctz(bytes));
    nir_cmat_load(&b, &matrix->def, &memory->def, pitch,
                  .matrix_layout = o.swap ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR : GLSL_MATRIX_LAYOUT_ROW_MAJOR);
    nir_push_else(&b, direct);
    each();
    nir_pop_if(&b, direct);
}

void TensorOpsLowering::emit_wmma(const MatmulDesc &d, const Operand &left, const Operand &right,
                                  const Operand &dest, const MatmulTile &tile, nir_def *k_end,
                                  const enum glsl_base_type *elem, unsigned sign) {
    l.b_.shader->info.cs.has_cooperative_matrix = true;
    const bool integer = dest.elem == TensorElem::I32;
    const unsigned dest_bytes = tensor_elem_bits(dest.elem) / 8;
    const enum glsl_base_type wide = integer ? GLSL_TYPE_INT : GLSL_TYPE_FLOAT;
    auto matrix = [&](enum glsl_base_type type, enum glsl_cmat_use use, const char *label) {
        struct glsl_cmat_description desc{};
        desc.rows = 16;
        desc.cols = 16;
        desc.element_type = static_cast<uint16_t>(type);
        desc.scope = SCOPE_SUBGROUP;
        desc.use = use;
        return nir_local_variable_create(b.impl, glsl_cmat_type(&desc), label);
    };
    auto deref = [&](nir_variable *v) { return &nir_build_deref_var(&b, v)->def; };
    nir_def *zero = nir_imm_int(&b, 0);
    nir_def *first_row = zero, *first_col = zero;
    if (tile.simdgroups > 1) {
        nir_def *group = nir_umod_imm(&b, nir_load_subgroup_id(&b), tile.simdgroups);
        first_row = nir_imul_imm(&b, nir_udiv_imm(&b, group, tile.split_cols), tile.block_rows * 16);
        first_col = nir_imul_imm(&b, nir_umod_imm(&b, group, tile.split_cols), tile.block_cols * 16);
    }
    const uint32_t k_blocks = div_up(d.k, 16);
    // At most 4x4 accumulators are live at once.
    for (uint32_t base_row = 0; base_row < tile.block_rows; base_row += 4) {
        for (uint32_t base_col = 0; base_col < tile.block_cols; base_col += 4) {
            const uint32_t rows = std::min(4u, tile.block_rows - base_row);
            const uint32_t cols = std::min(4u, tile.block_cols - base_col);
            nir_variable *a[4], *c[4], *acc[4][4];
            for (uint32_t i = 0; i < rows; ++i) a[i] = matrix(elem[0], GLSL_CMAT_USE_A, "mm_left");
            for (uint32_t j = 0; j < cols; ++j) c[j] = matrix(elem[1], GLSL_CMAT_USE_B, "mm_right");
            auto place = [&](uint32_t i, uint32_t j, unsigned e, nir_def *&row, nir_def *&col) {
                const uint32_t slot = ((base_row + i) * tile.block_cols + base_col + j) * 8 + e;
                slot_position(tile, nir_imm_int(&b, slot), row, col);
                return slot;
            };
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t j = 0; j < cols; ++j) {
                    acc[i][j] = matrix(wide, GLSL_CMAT_USE_ACCUMULATOR, "mm_acc");
                    nir_cmat_construct(&b, deref(acc[i][j]), zero);
                    if (!d.accumulate) continue;
                    for (unsigned e = 0; e < 8; ++e) {
                        nir_def *row, *col, *coords[2], *value;
                        const uint32_t slot = place(i, j, e, row, col);
                        operand_coords(dest, row, col, coords);
                        value = dest.raw ? load_private(dest.raw_var, nir_iadd_imm(&b, dest.raw_off, slot * dest_bytes),
                                                        dest_bytes * 8)
                                         : load_raw(dest.view, coords, nullptr);
                        if (!integer) value = to_f32(value, dest.elem);
                        nir_def *m = deref(acc[i][j]);
                        nir_cmat_insert(&b, m, value, m, nir_imm_int(&b, e));
                    }
                }
            }
            // Cooperative operands belong to one simdgroup, so their blocks are the tile's blocks.
            auto accumulate = [&](nir_def *k, uint32_t k_block) {
                for (uint32_t i = 0; i < rows; ++i)
                    load_block(left, true, nir_iadd_imm(&b, first_row, (base_row + i) * 16), k, k_end,
                               (base_row + i) * k_blocks + k_block, elem[0], a[i]);
                for (uint32_t j = 0; j < cols; ++j)
                    load_block(right, false, k, nir_iadd_imm(&b, first_col, (base_col + j) * 16), k_end,
                               k_block * div_up(d.n, 16) + base_col + j, elem[1], c[j]);
                for (uint32_t i = 0; i < rows; ++i) {
                    for (uint32_t j = 0; j < cols; ++j) {
                        nir_def *m = deref(acc[i][j]);
                        nir_cmat_muladd(&b, m, deref(a[i]), deref(c[j]), m, .saturate = false,
                                        .cmat_signed_mask = static_cast<nir_cmat_signed>(sign));
                    }
                }
            };
            if (left.raw || right.raw) {
                // Constant positions keep the cooperative storage in registers.
                for (uint32_t k_block = 0; k_block < k_blocks; ++k_block) accumulate(nir_imm_int(&b, k_block * 16), k_block);
            } else {
                nir_variable *k_var = l.create_temp_var(glsl_uint_type(), "mm_k");
                nir_store_var(&b, k_var, zero, 1);
                nir_loop *loop = nir_push_loop(&b);
                nir_def *k = nir_load_var(&b, k_var);
                nir_break_if(&b, nir_uge(&b, k, k_end));
                accumulate(k, 0);
                nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 16), 1);
                nir_pop_loop(&b, loop);
            }
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t j = 0; j < cols; ++j) {
                    for (unsigned e = 0; e < 8; ++e) {
                        nir_def *row, *col, *coords[2];
                        const uint32_t slot = place(i, j, e, row, col);
                        nir_def *value = nir_cmat_extract(&b, 32, deref(acc[i][j]), nir_imm_int(&b, e));
                        value = from_wide(value, dest.elem);
                        if (dest.raw) {
                            store_private(dest.raw_var, nir_iadd_imm(&b, dest.raw_off, slot * dest_bytes), value);
                            continue;
                        }
                        operand_coords(dest, row, col, coords);
                        store_raw(dest.view, coords, nir_iand(&b, nir_ult_imm(&b, row, d.m), nir_ult_imm(&b, col, d.n)), value);
                    }
                }
            }
        }
    }
}

// The matrix element types that both operands widen to exactly, if there are any.
bool TensorOpsLowering::matrix_types(TensorElem left, TensorElem right, bool integer, enum glsl_base_type *elem,
                                     unsigned &sign) const {
    elem[0] = elem[1] = GLSL_TYPE_ERROR;
    auto widens = [&](TensorElem to) {
        auto ok = [&](TensorElem e) { return e == to || (is_int(e) && tensor_elem_bits(e) <= 8) ||
                                                   (to == TensorElem::F16 && tensor_elem_bits(e) == 8); };
        return ok(left) && ok(right);
    };
    if (integer) {
        auto small = [](TensorElem e) { return tensor_elem_bits(e) <= 8; };
        const bool left_signed = left == TensorElem::I8 || left == TensorElem::I4;
        const bool right_signed = right == TensorElem::I8 || right == TensorElem::I4;
        if (small(left) && small(right)) {
            elem[0] = left_signed ? GLSL_TYPE_INT8 : GLSL_TYPE_UINT8;
            elem[1] = right_signed ? GLSL_TYPE_INT8 : GLSL_TYPE_UINT8;
            sign = NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED | (left_signed ? NIR_CMAT_A_SIGNED : 0) |
                   (right_signed ? NIR_CMAT_B_SIGNED : 0);
        }
    } else if (left == TensorElem::FP8E5M2 && right == TensorElem::FP8E5M2) {
        elem[0] = elem[1] = GLSL_TYPE_FLOAT_E5M2;
    } else if (widens(TensorElem::F16)) {
        // Also FP8E4M3: the matrix instruction's own format reads 0x7f as NaN, Metal as 480.
        elem[0] = elem[1] = GLSL_TYPE_FLOAT16;
    } else if (widens(TensorElem::BF16)) {
        elem[0] = elem[1] = GLSL_TYPE_BFLOAT16;
    }
    return elem[0] != GLSL_TYPE_ERROR;
}

// run[_single_thread|_cooperative]_<left>_<right>_<destination>[_v2](desc, {object[, kind]}..., [threads])
// The later form also passes the static extents of every tensor and the scale factors of the inputs.
bool TensorOpsLowering::lower_run(std::string signature, bool single_thread, bool cooperative, bool scales) {
    Operand operands[3];
    MatmulDesc desc;
    if (args.empty() || !trace_descriptor(inst.operands[0], desc)) return l.status_ == GM_AIR_OK && unsupported("form");
    uint32_t threads = 1;
    if (!single_thread && !thread_count(args.size() - 1, threads)) return false;
    size_t arg = 1;
    bool any_raw_input = false;
    for (unsigned i = 0; i < 3; ++i) {
        auto token = [&]() {
            const size_t end = signature.find('_');
            std::string t = signature.substr(0, end);
            signature = end == signature.npos ? std::string() : signature.substr(end + 1);
            return t;
        };
        Operand &o = operands[i];
        TensorSpace space = TensorSpace::Device;
        std::string text = token();
        o.raw = !space_from_token(text, space);
        if (!o.raw) text = token();
        o.elem = elem_from_token(text);
        if (o.elem == TensorElem::None || (o.raw && !cooperative)) return unsupported("operand type");
        const size_t length = o.raw ? 1 : !scales ? 2 : i == kDestination ? 4 : 7;
        if (arg + length > args.size()) return unsupported("form");
        if (o.raw) {
            if (i != kDestination && !desc.k) return unsupported("cooperative operand with a dynamic inner dimension");
            if (!args[arg].is_ptr || !private_object(args[arg].ptr, o.raw_var, o.raw_off)) return unsupported("cooperative tensor");
            o.raw_tile = tile_of(desc, i, threads);
            any_raw_input |= i != kDestination;
            ++arg;
        } else {
            uint64_t kind = 0;
            if (!constant(arg + 1, kind)) return unsupported("tensor operand");
            if (!operand_view(arg, static_cast<uint32_t>(kind), space, o.elem, 2, o.view)) return false;
            uint64_t none[3] = {};
            for (unsigned s = 0; s < 3 && length == 7; ++s)
                if (!constant(arg + 2 + s, none[s]) || none[s]) return unsupported("scale factors");
            // Static extents repeat what the tensor itself says.
            arg += length;
        }
        o.swap = (i == kLeft && desc.transpose_left) || (i == kRight && desc.transpose_right);
    }
    if (!signature.empty() || args.size() != arg + (single_thread ? 0 : 1)) return unsupported("form");
    const auto &[left, right, dest] = operands;
    const bool integer = dest.elem == TensorElem::I32;
    if (integer != (is_int(left.elem) && is_int(right.elem)) || (!integer && is_int(dest.elem)))
        return unsupported("operand types");

    enum glsl_base_type elem[2];
    unsigned sign = 0;
    const bool matrix = matrix_types(left.elem, right.elem, integer, elem, sign);
    const MatmulTile tile = tile_of(desc, kDestination, threads);
    const bool wmma = tile.simdgroups && matrix && l.entry_.stage == AirStage::Compute;
    nir_if *whole = nullptr;
    if (any_raw_input && tile.simdgroups > 1) {
        // Multi-simdgroup sharing divides threads by 32; keep the wave size locked to 32.
        l.meta_.uses_subgroups = true;
        l.meta_.requires_simdgroup_32 = true;
        b.shader->info.min_subgroup_size = 32;
        b.shader->info.max_subgroup_size = 32;
        b.shader->info.api_subgroup_size = 32;
        // A barrier that some of its threads never reach would hang.
        whole = nir_push_if(&b, nir_ieq_imm(&b, nir_load_num_subgroups(&b), tile.simdgroups));
        for (unsigned i : {kLeft, kRight})
            if (operands[i].raw && !share_operand(operands[i], threads)) return false;
        share_barrier();
    }

    nir_def *valid = nir_imm_true(&b);
    for (const Operand &o : operands) {
        if (o.raw) continue;
        valid = nir_iand(&b, valid, o.view.valid);
        for (unsigned dim = 0; dim < 2; ++dim) valid = nir_iand(&b, valid, nir_ine_imm(&b, o.view.extent[dim], 0));
    }
    nir_def *k_end = nir_imm_int(&b, desc.k);
    if (!desc.k) {
        // The shared axis ends with the shorter operand; missing elements would only add zeros.
        auto length = [&](const Operand &o, unsigned dim) {
            nir_def *extent = extent32(o.view, dim), *origin = o.view.origin[dim];
            if (!origin) return extent;
            return nir_bcsel(&b, nir_ult(&b, origin, extent), nir_isub(&b, extent, origin), nir_imm_int(&b, 0));
        };
        k_end = nir_umin(&b, length(left, left.swap ? 1 : 0), length(right, right.swap ? 0 : 1));
    }
    nir_if *run = nir_push_if(&b, valid);
    if (wmma) emit_wmma(desc, left, right, dest, tile, k_end, elem, sign);
    else if (tile.simdgroups) emit_shared(desc, left, right, dest, tile, k_end);
    else emit_scalar(desc, left, right, dest, tile, k_end);
    nir_pop_if(&b, run);
    if (whole) {
        share_barrier(); // the next product may reuse the memory
        nir_pop_if(&b, whole);
    }
    return true;
}

/* ---- cooperative tensors ---- */

// A cooperative tensor holds this thread's tile elements, in slot order. `op` is the name behind
// "cooperative_"; the variants without an operand index always describe the destination.
bool TensorOpsLowering::lower_cooperative(const std::string &op_name) {
    std::string op = op_name;
    uint64_t which = kDestination;
    size_t arg = 0;
    if (starts_with(op, "reduction_destination_")) return lower_reduction_tensor(op.substr(std::strlen("reduction_destination_")));
    if (starts_with(op, "destination_reduce_")) return lower_reduce(op.substr(std::strlen("destination_reduce_")));
    if (op == "destination_is_iterator_compatible") {
        // Element order depends only on the tile and one-simdgroup scope, both checked by the caller.
        uint64_t from = 0, to = 0;
        if (args.size() != 22 || !constant(18, from) || !constant(21, to)) return unsupported("form");
        out.ssa = nir_imm_bool(&b, from == to);
        return true;
    }
    if (starts_with(op, "destination_tensor_") || op == "destination_data_size") {
        op = op.substr(std::strlen("destination_"));
        if (starts_with(op, "tensor_")) op = op.substr(std::strlen("tensor_"));
    } else if (starts_with(op, "tensor_")) {
        op = op.substr(std::strlen("tensor_"));
        if (!constant(arg++, which) || which > kDestination) return unsupported("operand index");
    } else {
        return unsupported("cooperative tensor operation");
    }
    if (op == "copy" || op == "is_compatible_as_input") return lower_cooperative_copy();
    const bool indexed = arg != 0;
    MatmulDesc desc;
    if (!inline_descriptor(arg, desc)) return false;
    arg += 7;
    if (which != kDestination && !desc.k) return unsupported("cooperative operand with a dynamic inner dimension");

    auto datatype = [&](size_t at, TensorElem &e) {
        uint64_t code = 0;
        if (!constant(at, code) || (e = elem_from_datatype(code)) == TensorElem::None || tensor_elem_bits(e) < 8)
            return unsupported("element type");
        return true;
    };
    auto set_int = [&](uint64_t value) {
        const uint32_t bits = inst.type_id < l.cur_mod_->types.size() ? l.cur_mod_->types[inst.type_id].bit_width : 0;
        if (!bits) return unsupported("result type");
        out.ssa = nir_imm_intN_t(&b, value, bits);
        return true;
    };
    TensorElem elem;
    uint32_t threads = 1;
    if (op == "data_size") {
        if (args.size() != arg + 4 || !datatype(arg + which, elem) || !thread_count(arg + 3, threads))
            return l.status_ == GM_AIR_OK && unsupported("form");
        return set_int(storage_bytes(tile_of(desc, which, threads).capacity(), elem));
    }
    if (op == "num_elements") {
        if (args.size() != arg + 4 || !thread_count(arg + 3, threads)) return l.status_ == GM_AIR_OK && unsupported("form");
        return set_int(tile_of(desc, which, threads).capacity());
    }
    if (op == "init") return true;

    nir_variable *var;
    nir_def *off;
    if (arg >= args.size() || !args[arg].is_ptr || !private_object(args[arg].ptr, var, off))
        return l.status_ == GM_AIR_OK && unsupported("cooperative tensor");
    if (op == "get_element_pointer") {
        if (args.size() != arg + 5 || !args[arg + 1].ssa || !datatype(arg + 2 + which, elem))
            return l.status_ == GM_AIR_OK && unsupported("form");
        // The reserved index 0xffff names the storage itself.
        nir_def *slot = nir_iand_imm(&b, l.as_u32(args[arg + 1].ssa), 0xffff);
        slot = nir_bcsel(&b, nir_ieq_imm(&b, slot, 0xffff), nir_imm_int(&b, 0), slot);
        out = args[arg];
        out.type_id = inst.type_id;
        out.ptr.byte_offset = nir_iadd(&b, off, nir_imul_imm(&b, slot, tensor_elem_bits(elem) / 8));
        return true;
    }
    if (op == "get_element_index") {
        nir_variable *element_var;
        nir_def *element;
        if (args.size() != arg + 5 || !args[arg + 1].is_ptr || !datatype(arg + 2 + which, elem) ||
            !private_object(args[arg + 1].ptr, element_var, element))
            return l.status_ == GM_AIR_OK && unsupported("form");
        if (element_var != var) return unsupported("element of another cooperative tensor");
        nir_def *index = nir_ushr_imm(&b, nir_isub(&b, element, off), __builtin_ctz(tensor_elem_bits(elem) / 8));
        out.ssa = nir_u2u16(&b, index);
        return true;
    }
    if (op == "is_valid_element") {
        if (args.size() != arg + 6 || !args[arg + 1].ssa || !thread_count(arg + 5, threads))
            return l.status_ == GM_AIR_OK && unsupported("form");
        const MatmulTile tile = tile_of(desc, which, threads);
        nir_def *slot = nir_iand_imm(&b, l.as_u32(args[arg + 1].ssa), 0xffff), *row, *col;
        slot_position(tile, slot, row, col);
        nir_def *in = nir_iand(&b, nir_ult_imm(&b, row, tile.rows), nir_ult_imm(&b, col, tile.cols));
        out.ssa = nir_iand(&b, in, nir_ult_imm(&b, slot, tile.capacity()));
        return true;
    }
    const bool swap = (which == kLeft && desc.transpose_left) || (which == kRight && desc.transpose_right);
    if (op == "get_coordinate") {
        TensorElem coordinate;
        const uint32_t type = int_type(32);
        if (args.size() != arg + 8 || !args[arg + 1].ssa || !args[arg + 2].is_ptr || !datatype(arg + 3, coordinate) ||
            !thread_count(arg + 4, threads))
            return l.status_ == GM_AIR_OK && unsupported("form");
        if ((coordinate != TensorElem::I32 && coordinate != TensorElem::U32) || type == UINT32_MAX)
            return unsupported("coordinate type");
        nir_def *row, *col;
        slot_position(tile_of(desc, which, threads), nir_iand_imm(&b, l.as_u32(args[arg + 1].ssa), 0xffff), row, col);
        for (unsigned d = 0; d < 2; ++d) {
            PointerRef p = args[arg + 2].ptr;
            p.byte_offset = nir_iadd_imm(&b, p.byte_offset ? p.byte_offset : nir_imm_int(&b, 0), d * 4);
            AirVal v;
            v.type_id = type;
            v.ssa = (d == 0) == swap ? row : col;
            if (!l.lower_store(p, v, 4)) return false;
        }
        return true;
    }
    const bool is_load = starts_with(op, "load_"), is_store = starts_with(op, "store_");
    if (!is_load && !is_store) return unsupported("cooperative tensor operation");
    // load:  (..., storage, object, kind, rank, types..., threads); store has no rank.
    op = op.substr(is_load ? 5 : 6);
    const size_t cut = op.find('_');
    TensorSpace space;
    uint64_t kind = 0, rank = 2;
    const size_t expected = arg + 3 + (is_load ? 1 : 0) + (indexed ? 3 : 2) + 1;
    if (cut == op.npos || !space_from_token(op.substr(0, cut), space) || args.size() != expected ||
        !constant(arg + 2, kind) || (is_load && !constant(arg + 3, rank)) || !thread_count(args.size() - 1, threads))
        return l.status_ == GM_AIR_OK && unsupported("form");
    elem = elem_from_token(op.substr(cut + 1));
    if (elem == TensorElem::None || rank != 2) return unsupported("operand type or rank");
    Operand o;
    o.elem = elem;
    o.swap = swap;
    if (!operand_view(arg + 1, static_cast<uint32_t>(kind), space, elem, 2, o.view)) return false;
    const MatmulTile tile = tile_of(desc, which, threads);
    const unsigned bits = tensor_elem_bits(elem);
    nir_def *valid = o.view.valid;
    for (unsigned dim = 0; dim < 2; ++dim) valid = nir_iand(&b, valid, nir_ine_imm(&b, o.view.extent[dim], 0));
    nir_if *run = nir_push_if(&b, valid);
    auto copy = [&](nir_def *slot) {
        nir_def *row, *col, *coords[2];
        slot_position(tile, slot, row, col);
        operand_coords(o, row, col, coords);
        nir_def *in = nir_iand(&b, nir_ult_imm(&b, row, tile.rows), nir_ult_imm(&b, col, tile.cols));
        nir_def *at = nir_iadd(&b, off, nir_imul_imm(&b, slot, bits / 8));
        if (is_load) store_private(var, at, load_raw(o.view, coords, in));
        else store_raw(o.view, coords, in, load_private(var, at, bits));
    };
    if (tile.capacity() <= 128) {
        for (uint32_t slot = 0; slot < tile.capacity(); ++slot) copy(nir_imm_int(&b, slot));
    } else {
        nir_variable *slot_var = l.create_temp_var(glsl_uint_type(), "coop_slot");
        nir_store_var(&b, slot_var, nir_imm_int(&b, 0), 1);
        nir_loop *loop = nir_push_loop(&b);
        nir_def *slot = nir_load_var(&b, slot_var);
        nir_break_if(&b, nir_uge_imm(&b, slot, tile.capacity()));
        copy(slot);
        nir_store_var(&b, slot_var, nir_iadd_imm(&b, slot, 1), 1);
        nir_pop_loop(&b, loop);
    }
    nir_pop_if(&b, run);
    return true;
}

// Reuses a product as an operand of the next one:
//   (operand, destination desc, source desc, [destination,] source, destination types[3], source types[3], threads)
bool TensorOpsLowering::lower_cooperative_copy() {
    const bool query = !contains(name, "_copy");
    uint64_t which = 0;
    MatmulDesc to, from;
    uint32_t threads = 0;
    if (args.size() != (query ? 23u : 24u) || !constant(0, which) || which > kRight || !inline_descriptor(1, to) ||
        !inline_descriptor(8, from) || !thread_count(args.size() - 1, threads))
        return l.status_ == GM_AIR_OK && unsupported("form");
    const MatmulTile source = tile_of(from, kDestination, threads), dest = tile_of(to, which, threads);
    uint64_t to_type = 0, from_type = 0;
    const size_t types = query ? 16 : 17;
    if (!constant(types + which, to_type) || !constant(types + 5, from_type)) return unsupported("element type");
    const TensorElem elem = elem_from_datatype(from_type);
    const bool compatible = threads >= 32 && to.k && source.rows == dest.rows && source.cols == dest.cols &&
                            to_type == from_type && tensor_elem_bits(elem) >= 8 && !to.transpose_left && !to.transpose_right;
    if (query) {
        out.ssa = nir_imm_bool(&b, compatible);
        return true;
    }
    if (!compatible) return unsupported("incompatible cooperative tensors");
    nir_variable *dst, *src;
    nir_def *dst_off, *src_off;
    if (!args[15].is_ptr || !args[16].is_ptr || !private_object(args[15].ptr, dst, dst_off) ||
        !private_object(args[16].ptr, src, src_off))
        return l.status_ == GM_AIR_OK && unsupported("cooperative tensor");
    const unsigned bits = tensor_elem_bits(elem);
    auto at = [&](nir_def *off, uint32_t slot) { return nir_iadd_imm(&b, off, slot * bits / 8); };
    nir_def *lane = nir_load_subgroup_invocation(&b);
    // values[i] becomes values[i ^ (lane & 7)].
    auto exchange = [&](nir_def **values) {
        for (unsigned bit = 1; bit < 8; bit *= 2) {
            nir_def *set = nir_test_mask(&b, lane, bit), *in[8];
            std::copy(values, values + 8, in);
            for (unsigned i = 0; i < 8; ++i) values[i] = nir_bcsel(&b, set, in[i ^ bit], in[i]);
        }
    };
    for (uint32_t block = 0; block < dest.capacity() / 8; ++block) {
        nir_def *values[8];
        for (unsigned e = 0; e < 8; ++e) values[e] = load_private(src, at(src_off, block * 8 + e), bits);
        if (which == kLeft) {
            // Element (row = lane & 15, col = 8 * (lane >> 4) + e) is slot row & 7 of the thread
            // 16 * (row >> 3) + col. In step i every thread sends the slot its peer needs.
            nir_def *peer = nir_iadd(&b, nir_ishl_imm(&b, nir_iand_imm(&b, lane, 8), 1),
                                     nir_iadd(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4), 3), nir_iand_imm(&b, lane, 7)));
            exchange(values);
            for (unsigned i = 0; i < 8; ++i)
                values[i] = _nir_build_shuffle(&b, values[i], nir_ixor(&b, peer, nir_imm_int(&b, i)));
            exchange(values);
        }
        for (unsigned e = 0; e < 8; ++e) store_private(dst, at(dst_off, block * 8 + e), values[e]);
    }
    return true;
}

// Reduced products: one row of row results or one column of column results per tile.
bool TensorOpsLowering::lower_reduction_tensor(const std::string &op_name) {
    const std::string op = starts_with(op_name, "tensor_") ? op_name.substr(std::strlen("tensor_")) : op_name;
    auto bad = [&]() { return l.status_ == GM_AIR_OK && unsupported("form"); };
    auto datatype = [&](size_t at, TensorElem &e) {
        uint64_t code = 0;
        return constant(at, code) && (e = elem_from_datatype(code)) != TensorElem::None && tensor_elem_bits(e) >= 16;
    };
    auto set_int = [&](uint64_t value) {
        const uint32_t bits = inst.type_id < l.cur_mod_->types.size() ? l.cur_mod_->types[inst.type_id].bit_width : 0;
        if (!bits) return bad();
        out.ssa = nir_imm_intN_t(&b, value, bits);
        return true;
    };
    MatmulDesc desc;
    uint32_t threads = 32;
    uint64_t dim = 0;
    TensorElem elem;
    if (op == "map_index") {
        // (source, desc, reduced, desc, dim, threads, slot, types[2])
        if (args.size() != 21 || !inline_descriptor(1, desc) || !constant(16, dim) || dim > 1 ||
            !thread_count(17, threads) || threads != 32 || !args[18].ssa)
            return bad();
        const MatmulTile tile = tile_of(desc, kDestination, threads);
        nir_def *slot = nir_iand_imm(&b, l.as_u32(args[18].ssa), 0xffff), *block = nir_ushr_imm(&b, slot, 3);
        nir_def *mapped = dim == 0 ? nir_iadd(&b, nir_ishl_imm(&b, nir_udiv_imm(&b, block, tile.block_cols), 3),
                                              nir_iand_imm(&b, slot, 7))
                                   : nir_umod_imm(&b, block, tile.block_cols);
        out.ssa = nir_u2u16(&b, mapped);
        return true;
    }
    if (op == "init") return true;
    if (args.size() < 12 || !inline_descriptor(0, desc)) return bad();
    const MatmulTile tile = tile_of(desc, kDestination, threads);
    if (op == "data_size") {
        if (args.size() != 12 || !constant(7, dim) || dim > 1 || !datatype(10, elem) || !thread_count(11, threads) ||
            threads != 32)
            return bad();
        return set_int(storage_bytes(reduction_capacity(tile, dim), elem));
    }
    // Position of a slot along the surviving axis.
    auto position = [&](nir_def *slot) {
        nir_def *lane = nir_load_subgroup_invocation(&b);
        if (dim == 1) return nir_iadd(&b, nir_ishl_imm(&b, slot, 4), nir_iand_imm(&b, lane, 15));
        nir_def *half = nir_iadd(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4), 3), nir_iand_imm(&b, slot, 7));
        return nir_iadd(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, slot, 3), 4), half);
    };
    const size_t dim_at = op == "get_coordinate" ? 7 : 8, storage_at = op == "get_coordinate" ? 8 : 7;
    nir_variable *var;
    nir_def *off;
    if (!args[storage_at].is_ptr || !private_object(args[storage_at].ptr, var, off)) return bad();
    if (op == "get_element_pointer") {
        if (args.size() != 12 || !args[8].ssa || !datatype(11, elem)) return bad();
        nir_def *slot = nir_iand_imm(&b, l.as_u32(args[8].ssa), 0xffff);
        slot = nir_bcsel(&b, nir_ieq_imm(&b, slot, 0xffff), nir_imm_int(&b, 0), slot);
        out = args[7];
        out.type_id = inst.type_id;
        out.ptr.byte_offset = nir_iadd(&b, off, nir_imul_imm(&b, slot, tensor_elem_bits(elem) / 8));
        return true;
    }
    if (op == "get_element_index") {
        nir_variable *element_var;
        nir_def *element;
        if (args.size() != 12 || !args[8].is_ptr || !datatype(11, elem) ||
            !private_object(args[8].ptr, element_var, element))
            return bad();
        if (element_var != var) return unsupported("element of another cooperative tensor");
        out.ssa = nir_u2u16(&b, nir_ushr_imm(&b, nir_isub(&b, element, off), __builtin_ctz(tensor_elem_bits(elem) / 8)));
        return true;
    }
    if (op == "num_elements") {
        if (args.size() != 12 || !constant(8, dim) || dim > 1 || !thread_count(11, threads) || threads != 32) return bad();
        return set_int(reduction_capacity(tile, dim));
    }
    if (op == "is_valid_element") {
        if (args.size() != 14 || !constant(dim_at, dim) || dim > 1 || !args[9].ssa || !thread_count(13, threads) ||
            threads != 32)
            return bad();
        nir_def *slot = nir_iand_imm(&b, l.as_u32(args[9].ssa), 0xffff);
        out.ssa = nir_iand(&b, nir_ult_imm(&b, slot, reduction_capacity(tile, dim)),
                           nir_ult_imm(&b, position(slot), dim == 0 ? desc.m : desc.n));
        return true;
    }
    if (op == "get_coordinate") {
        TensorElem coordinate;
        AirVal v;
        v.type_id = int_type(32);
        if (args.size() != 16 || !constant(dim_at, dim) || dim > 1 || !args[9].ssa || !args[10].is_ptr ||
            !datatype(11, coordinate) || !thread_count(12, threads) || threads != 32)
            return bad();
        if ((coordinate != TensorElem::I32 && coordinate != TensorElem::U32) || v.type_id == UINT32_MAX)
            return unsupported("coordinate type");
        v.ssa = position(nir_iand_imm(&b, l.as_u32(args[9].ssa), 0xffff));
        return l.lower_store(args[10].ptr, v, 4);
    }
    // load/store_<space>_<type>(desc, storage, tensor, kind, dim, threads, types[2])
    const bool is_load = starts_with(op, "load_");
    if (!is_load && !starts_with(op, "store_")) return unsupported("cooperative tensor operation");
    const std::string signature = op.substr(is_load ? 5 : 6);
    const size_t cut = signature.find('_');
    TensorSpace space;
    uint64_t kind = 0;
    if (cut == signature.npos || !space_from_token(signature.substr(0, cut), space) || args.size() != 14 ||
        !constant(9, kind) || !constant(10, dim) || dim > 1 || !thread_count(11, threads) || threads != 32 ||
        (elem = elem_from_token(signature.substr(cut + 1))) == TensorElem::None || tensor_elem_bits(elem) < 16)
        return bad();
    TensorView view;
    if (!operand_view(8, static_cast<uint32_t>(kind), space, elem, 1, view)) return false;
    const unsigned bits = tensor_elem_bits(elem);
    nir_if *run = nir_push_if(&b, nir_iand(&b, view.valid, nir_ine_imm(&b, view.extent[0], 0)));
    nir_def *lane = nir_load_subgroup_invocation(&b);
    // Only the first holder of a repeated value writes it.
    nir_def *owner = dim == 0 ? nir_ieq_imm(&b, nir_iand_imm(&b, lane, 15), 0) : nir_ult_imm(&b, lane, 16);
    for (uint32_t slot = 0; slot < reduction_capacity(tile, dim); ++slot) {
        nir_def *at = position(nir_imm_int(&b, slot)), *storage = nir_iadd_imm(&b, off, slot * bits / 8);
        nir_def *in = nir_ult_imm(&b, at, dim == 0 ? desc.m : desc.n);
        if (is_load) store_private(var, storage, load_raw(view, &at, in));
        else store_raw(view, &at, nir_iand(&b, in, owner), load_private(var, storage, bits));
    }
    nir_pop_if(&b, run);
    return true;
}

// reduce_{rows,columns}_<type>(desc, product, reduced, identity, operation, types[2])
bool TensorOpsLowering::lower_reduce(const std::string &op) {
    const uint32_t dim = starts_with(op, "rows_") ? 0 : 1;
    const TensorElem elem = elem_from_token(op.substr(op.find('_') + 1));
    MatmulDesc desc;
    uint64_t kind = 0;
    nir_variable *src, *dst;
    nir_def *src_off, *dst_off;
    if ((dim == 1 && !starts_with(op, "columns_")) || args.size() != 13 || !inline_descriptor(0, desc) ||
        !args[7].is_ptr || !args[8].is_ptr || !args[9].ssa || !constant(10, kind) || kind > 2 ||
        !private_object(args[7].ptr, src, src_off) || !private_object(args[8].ptr, dst, dst_off))
        return l.status_ == GM_AIR_OK && unsupported("form");
    const bool integer = elem == TensorElem::I32;
    if (!integer && elem != TensorElem::F32 && elem != TensorElem::F16 && elem != TensorElem::BF16)
        return unsupported("element type");
    static constexpr nir_op float_ops[] = {nir_op_fadd, nir_op_fmax, nir_op_fmin};
    static constexpr nir_op int_ops[] = {nir_op_iadd, nir_op_imax, nir_op_imin};
    const nir_op combine = (integer ? int_ops : float_ops)[kind];
    const MatmulTile tile = tile_of(desc, kDestination, 32);
    const unsigned bytes = tensor_elem_bits(elem) / 8;
    // The value that leaves a combination unchanged, for elements outside the tile.
    static constexpr uint32_t float_neutral[] = {0x80000000u, 0xff800000u, 0x7f800000u};
    static constexpr uint32_t int_neutral[] = {0u, 0x80000000u, 0x7fffffffu};
    nir_def *neutral = nir_imm_int(&b, static_cast<int>((integer ? int_neutral : float_neutral)[kind]));
    nir_def *identity = args[9].ssa;
    if (!integer) identity = to_f32(identity, elem);
    auto element = [&](uint32_t slot) {
        nir_def *row, *col;
        slot_position(tile, nir_imm_int(&b, slot), row, col);
        nir_def *value = load_private(src, nir_iadd_imm(&b, src_off, slot * bytes), bytes * 8);
        if (!integer) value = to_f32(value, elem);
        nir_def *in = nir_iand(&b, nir_ult_imm(&b, row, desc.m), nir_ult_imm(&b, col, desc.n));
        return nir_bcsel(&b, in, value, neutral);
    };
    const uint32_t count = reduction_capacity(tile, dim);
    for (uint32_t slot = 0; slot < count; ++slot) {
        nir_def *acc = neutral;
        if (dim == 0) {
            for (uint32_t c = 0; c < tile.block_cols; ++c)
                acc = nir_build_alu2(&b, combine, acc, element(((slot >> 3) * tile.block_cols + c) * 8 + (slot & 7)));
            struct _nir_reduce_indices indices{};
            indices.reduction_op = static_cast<unsigned>(combine);
            indices.cluster_size = 16;
            acc = _nir_build_reduce(&b, acc, indices);
        } else {
            for (uint32_t r = 0; r < tile.block_rows; ++r)
                for (uint32_t e = 0; e < 8; ++e)
                    acc = nir_build_alu2(&b, combine, acc, element((r * tile.block_cols + slot) * 8 + e));
            nir_def *peer = nir_ixor(&b, nir_load_subgroup_invocation(&b), nir_imm_int(&b, 16));
            nir_def *lower = nir_ult_imm(&b, nir_load_subgroup_invocation(&b), 16);
            nir_def *other = _nir_build_shuffle(&b, acc, peer);
            // Same operand order on both threads, so that both hold the same rounding.
            acc = nir_build_alu2(&b, combine, nir_bcsel(&b, lower, acc, other), nir_bcsel(&b, lower, other, acc));
        }
        acc = nir_build_alu2(&b, combine, identity, acc);
        store_private(dst, nir_iadd_imm(&b, dst_off, slot * bytes), from_wide(acc, elem));
    }
    return true;
}

bool TensorOpsLowering::lower_matmul(bool &handled) {
    if (!starts_with(name, "__tensorops_impl_")) return true;
    handled = true;
    if (!starts_with(name, kPrefix)) return unsupported("operation");
    std::string op = name.substr(std::strlen(kPrefix));
    const bool single_thread = starts_with(op, "run_single_thread_");
    if (!single_thread) {
        l.meta_.uses_subgroups = true;
        l.meta_.requires_simdgroup_32 = true;
        b.shader->info.min_subgroup_size = 32;
        b.shader->info.max_subgroup_size = 32;
        b.shader->info.api_subgroup_size = 32;
    }
    const bool scales = starts_with(op, "run_") && op.size() > 3 && op.compare(op.size() - 3, 3, "_v2") == 0;
    if (scales) op.resize(op.size() - 3);
    if (single_thread) return lower_run(op.substr(std::strlen("run_single_thread_")), true, false, scales);
    if (starts_with(op, "run_cooperative_"))
        return lower_run(op.substr(std::strlen("run_cooperative_")), false, true, scales);
    if (starts_with(op, "run_")) return lower_run(op.substr(std::strlen("run_")), false, false, scales);
    if (starts_with(op, "cooperative_")) return lower_cooperative(op.substr(std::strlen("cooperative_")));
    return unsupported("operation");
}

} // namespace gm::air::detail
#endif
