// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// 8x8 simdgroup matrices (simdgroup_float8x8, simdgroup_half8x8, simdgroup_bfloat8x8).
//
// In AIR a matrix is a <64 x T> of which each of the 32 threads owns elements 0 and 1: two neighbours of
// one row, at the position matrix_position() returns. This is the layout Apple's own kernels rely on when
// they fill matrices through thread_elements(). A value is held in one of two forms:
//   cmat_lane  this thread's two elements, as a vec2
//   cmat_var   a product of the hardware's 16x16x16 instruction, padded, so that a chain of products
//              accumulates without moving data between threads
//
// The hardware multiplies equal 16-bit or 8-bit inputs only. Every other product runs as FP32 or INT32
// arithmetic and moves its inputs between threads with lane permutes, without threadgroup memory.
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

namespace {

constexpr uint32_t kStagingBytes = 1024; // a 16x16 matrix of 32-bit elements, per simdgroup
constexpr uint32_t kStagingThreads = 256;

unsigned elem_bytes(enum glsl_base_type e) {
    switch (e) {
        case GLSL_TYPE_INT8:
        case GLSL_TYPE_UINT8: return 1;
        case GLSL_TYPE_FLOAT16:
        case GLSL_TYPE_BFLOAT16: return 2;
        default: return 4;
    }
}

bool is_byte(enum glsl_base_type e) { return e == GLSL_TYPE_INT8 || e == GLSL_TYPE_UINT8; }

void simdgroup_barrier(nir_builder &b) {
    nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP, .memory_scope = SCOPE_SUBGROUP,
                .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
}

void matrix_position(nir_builder &b, nir_def *&row, nir_def *&col) {
    nir_def *lane = nir_load_subgroup_invocation(&b), *quarter = nir_ushr_imm(&b, lane, 2);
    row = nir_ior(&b, nir_iand_imm(&b, nir_ushr_imm(&b, lane, 1), 3), nir_iand_imm(&b, quarter, 4));
    col = nir_ishl_imm(&b, nir_ior(&b, nir_iand_imm(&b, quarter, 2), nir_iand_imm(&b, lane, 1)), 1);
}

// Two elements as one or two 32-bit registers.
unsigned to_words(nir_builder &b, nir_def *pair, nir_def **words) {
    if (pair->bit_size == 32) {
        words[0] = nir_channel(&b, pair, 0);
        words[1] = nir_channel(&b, pair, 1);
        return 2;
    }
    words[0] = pair->bit_size == 16 ? nir_pack_32_2x16(&b, pair)
                                    : nir_u2u32(&b, nir_pack_bits(&b, pair, 16));
    return 1;
}

nir_def *from_words(nir_builder &b, nir_def *const *words, unsigned bits) {
    if (bits == 32) return nir_vec2(&b, words[0], words[1]);
    if (bits == 16) return nir_unpack_32_2x16(&b, words[0]);
    return nir_unpack_bits(&b, nir_u2u16(&b, words[0]), 8);
}

// Every thread reads thread (own & keep) | base of its half of the simdgroup.
nir_def *permute(nir_builder &b, nir_def *word, unsigned keep, unsigned base) {
    uint32_t select[2] = {0, 0};
    for (unsigned i = 0; i < 16; ++i) select[i / 8] |= ((i & keep) | base) << (i % 8 * 4);
    return nir_lane_permute_16_amd(&b, word, nir_imm_int(&b, static_cast<int>(select[0])),
                                   nir_imm_int(&b, static_cast<int>(select[1])));
}

nir_def *widen(nir_builder &b, nir_def *pair, enum glsl_base_type e, bool is_signed) {
    switch (e) {
        case GLSL_TYPE_FLOAT16: return nir_f2f32(&b, pair);
        case GLSL_TYPE_BFLOAT16: return nir_bf2f(&b, pair);
        case GLSL_TYPE_INT8:
        case GLSL_TYPE_UINT8: return is_signed ? nir_i2i32(&b, pair) : nir_u2u32(&b, pair);
        default: return pair;
    }
}

} // namespace

bool AirToNirLowerer::simd_matrix_elem(uint32_t type_id, enum glsl_base_type &elem) const {
    if (type_id >= cur_mod_->types.size() || cur_mod_->types[type_id].kind != TypeKind::Vector) return false;
    const AirType &e = cur_mod_->types[cur_mod_->types[type_id].elem_type];
    switch (e.kind) {
        case TypeKind::Float: elem = GLSL_TYPE_FLOAT; return true;
        case TypeKind::Half: elem = GLSL_TYPE_FLOAT16; return true;
        case TypeKind::BFloat16: elem = GLSL_TYPE_BFLOAT16; return true;
        case TypeKind::Integer:
            elem = e.bit_width == 8 ? GLSL_TYPE_INT8 : GLSL_TYPE_INT;
            return e.bit_width == 8 || e.bit_width == 32;
        default: return false;
    }
}

// Other code may use <64 x T> as an ordinary vector, so the module has to use matrices at all.
bool AirToNirLowerer::is_simd_matrix_type(uint32_t type_id) const {
    enum glsl_base_type elem;
    if (!simd_matrix_elem(type_id, elem) || cur_mod_->types[type_id].count != 64) return false;
    auto [it, added] = matrix_modules_.try_emplace(cur_mod_, false);
    if (added)
        for (const AirFunction &f : cur_mod_->functions)
            it->second |= starts_with(f.name, "air.simdgroup_matrix_8x8_");
    return it->second;
}

// Whether `callee` returns a matrix, and whether the hardware instruction computes it.
bool AirToNirLowerer::simd_matrix_call(const AirFunction &callee, enum glsl_base_type &elem, bool &hardware) const {
    if (!starts_with(callee.name, "air.simdgroup_matrix_8x8_") || callee.func_type_id >= cur_mod_->types.size())
        return false;
    const AirType &type = cur_mod_->types[callee.func_type_id];
    if (!simd_matrix_elem(type.elem_type, elem)) return false;
    hardware = false;
    enum glsl_base_type a, b, c = elem;
    if (!starts_with(callee.name, "air.simdgroup_matrix_8x8_multiply") || type.fields.size() < 2 ||
        !simd_matrix_elem(type.fields[0], a) || !simd_matrix_elem(type.fields[1], b) ||
        (type.fields.size() > 2 && !simd_matrix_elem(type.fields[2], c)))
        return true;
    // Staging memory is reserved for this many threads; larger or unknown sizes use the other path.
    const shader_info &info = b_.shader->info;
    const uint32_t threads = info.workgroup_size[0] * info.workgroup_size[1] * info.workgroup_size[2];
    hardware = a == b && c == elem && info.stage == MESA_SHADER_COMPUTE && !info.workgroup_size_variable &&
               threads && threads <= kStagingThreads &&
               ((a == GLSL_TYPE_FLOAT16 && (elem == GLSL_TYPE_FLOAT || elem == GLSL_TYPE_FLOAT16)) ||
                (a == GLSL_TYPE_BFLOAT16 && (elem == GLSL_TYPE_FLOAT || elem == GLSL_TYPE_BFLOAT16)) ||
                (a == GLSL_TYPE_INT8 && elem == GLSL_TYPE_INT));
    return true;
}

nir_variable *AirToNirLowerer::create_cmat_accumulator(enum glsl_base_type elem, enum glsl_cmat_use use,
                                                       const char *label) {
    struct glsl_cmat_description desc{};
    desc.element_type = elem;
    desc.scope = SCOPE_SUBGROUP;
    desc.rows = 16;
    desc.cols = 16;
    desc.use = use;
    return nir_local_variable_create(b_.impl, glsl_cmat_type(&desc), label);
}

// Staging memory of this simdgroup. Between uses, everything outside the 8x8 corner of a 16x16 matrix of
// 16-bit elements is zero.
nir_def *AirToNirLowerer::simd_matrix_staging() {
    if (cmat8_lds_base_ == UINT32_MAX) {
        const shader_info &info = b_.shader->info;
        const uint32_t threads = info.workgroup_size[0] * info.workgroup_size[1] * info.workgroup_size[2];
        cmat8_lds_base_ = (info.shared_size + 63u) & ~63u;
        b_.shader->info.shared_size = cmat8_lds_base_ + kStagingBytes * ((threads + 31u) / 32u);
        const nir_cursor saved = b_.cursor;
        b_.cursor = nir_before_impl(b_.impl);
        clear_simd_matrix_staging();
        b_.cursor = saved;
    }
    return nir_iadd_imm(&b_, nir_ishl_imm(&b_, nir_load_subgroup_id(&b_), 10), static_cast<int>(cmat8_lds_base_));
}

void AirToNirLowerer::clear_simd_matrix_staging() {
    nir_def *base = simd_matrix_staging(), *lane = nir_load_subgroup_invocation(&b_);
    for (unsigned k = 0; k < 2; ++k)
        nir_store_shared(&b_, nir_imm_zero(&b_, 4, 32),
                         nir_iadd(&b_, base, nir_ishl_imm(&b_, nir_iadd_imm(&b_, lane, k * 32), 4)), .align_mul = 16);
    simdgroup_barrier(b_);
}

nir_def *AirToNirLowerer::simd_matrix_lane(const AirVal &v) {
    if (v.cmat_lane) return v.cmat_lane;
    if (v.is_agg && v.agg.size() == 64 && v.agg[0].ssa && v.agg[1].ssa)
        return nir_vec2(&b_, v.agg[0].ssa, v.agg[1].ssa);
    if (v.ssa) { // only zero has the same elements in every layout
        for (unsigned c = 0; c < v.ssa->num_components; ++c)
            if (uint64_t bits = 0; !eval_const_u64(v.ssa, bits, c) || bits) return nullptr;
        return nir_imm_zero(&b_, 2, v.ssa->bit_size);
    }
    if (!v.cmat_var) return nullptr;
    const unsigned bytes = elem_bytes(v.cmat_elem);
    nir_def *base = simd_matrix_staging(), *row, *col;
    nir_deref_instr *memory =
        nir_build_deref_cast(&b_, base, nir_var_mem_shared, glsl_scalar_type(v.cmat_elem), bytes);
    nir_cmat_store(&b_, &memory->def, &nir_build_deref_var(&b_, v.cmat_var)->def, nir_imm_int(&b_, 16),
                   .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
    simdgroup_barrier(b_);
    matrix_position(b_, row, col);
    nir_def *offset = nir_imul_imm(&b_, nir_iadd(&b_, nir_ishl_imm(&b_, row, 4), col), bytes);
    nir_def *lane = nir_load_shared(&b_, 2, bytes * 8, nir_iadd(&b_, base, offset), .align_mul = 2 * bytes);
    simdgroup_barrier(b_);
    clear_simd_matrix_staging();
    return lane;
}

nir_variable *AirToNirLowerer::simd_matrix_cmat(const AirVal &v, enum glsl_base_type elem, enum glsl_cmat_use use) {
    if (v.cmat_var && use == GLSL_CMAT_USE_ACCUMULATOR) return v.cmat_var;
    nir_def *lane = simd_matrix_lane(v);
    const unsigned bytes = elem_bytes(elem);
    if (!lane || lane->bit_size != bytes * 8) return nullptr;
    nir_variable *var = create_cmat_accumulator(elem, use, "simd_matrix");
    nir_def *matrix = &nir_build_deref_var(&b_, var)->def;
    uint64_t first = 0, second = 0;
    const bool constant = eval_const_u64(lane, first, 0) && eval_const_u64(lane, second, 1);
    if (constant && first == second && (use == GLSL_CMAT_USE_ACCUMULATOR || !first)) {
        nir_cmat_construct(&b_, matrix, nir_imm_intN_t(&b_, first, bytes * 8));
        return var;
    }
    nir_def *base = simd_matrix_staging(), *row, *col;
    // Rows of bytes are shorter, so older 16-bit rows lie in their padding. An accumulator's is never read.
    if (bytes == 1) clear_simd_matrix_staging();
    matrix_position(b_, row, col);
    nir_def *offset = nir_imul_imm(&b_, nir_iadd(&b_, nir_ishl_imm(&b_, row, 4), col), bytes);
    nir_store_shared(&b_, lane, nir_iadd(&b_, base, offset), .align_mul = 2 * bytes);
    simdgroup_barrier(b_);
    nir_deref_instr *memory = nir_build_deref_cast(&b_, base, nir_var_mem_shared, glsl_scalar_type(elem), bytes);
    nir_cmat_load(&b_, matrix, &memory->def, nir_imm_int(&b_, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
    simdgroup_barrier(b_);
    if (bytes != 2) clear_simd_matrix_staging();
    return var;
}

// d[r][c] = c[r][c] + a[r][0] * b[0][c] + ... + a[r][7] * b[7][c], added in this order.
nir_def *AirToNirLowerer::simd_matrix_product(const AirVal &a, const AirVal &b, nir_def *sum) {
    nir_def *lanes[2] = {simd_matrix_lane(a), simd_matrix_lane(b)};
    if (!lanes[0] || !lanes[1]) return nullptr;
    nir_def *words[2][2];
    const unsigned count_a = to_words(b_, lanes[0], words[0]), count_b = to_words(b_, lanes[1], words[1]);
    // Rows 0..3 of b are in the lower half of the simdgroup, rows 4..7 in the upper half.
    nir_def *lower = nir_ult_imm(&b_, nir_load_subgroup_invocation(&b_), 16), *half[2][2];
    for (unsigned w = 0; w < count_b; ++w) {
        nir_def *own = words[1][w];
        nir_def *other = nir_masked_swizzle_amd(&b_, own, .swizzle_mask = 0x1f | (16 << 10), .fetch_inactive = 1);
        half[0][w] = nir_bcsel(&b_, lower, own, other);
        half[1][w] = nir_bcsel(&b_, lower, other, own);
    }
    const bool integer = is_byte(a.cmat_elem);
    for (unsigned k = 0; k < 8; k += 2) {
        nir_def *moved[2];
        for (unsigned w = 0; w < count_a; ++w)
            moved[w] = permute(b_, words[0][w], 6, (k & 4) << 1 | (k & 2) >> 1);
        nir_def *left = widen(b_, from_words(b_, moved, lanes[0]->bit_size), a.cmat_elem, a.cmat_is_signed);
        for (unsigned e = 0; e < 2; ++e) {
            for (unsigned w = 0; w < count_b; ++w)
                moved[w] = permute(b_, half[(k + e) / 4][w], 9, (k + e) % 4 << 1);
            nir_def *right = widen(b_, from_words(b_, moved, lanes[1]->bit_size), b.cmat_elem, b.cmat_is_signed);
            nir_def *factor = nir_replicate(&b_, nir_channel(&b_, left, e), 2);
            sum = integer ? nir_iadd(&b_, sum, nir_imul(&b_, factor, right)) : nir_ffma(&b_, factor, right, sum);
        }
    }
    return sum;
}

// Loads or stores this thread's two elements. Two operand lists exist:
//   (pointer, bounds, strides {column, row}, origin), all <2 x i64>, from Metal's compiler
//   (pointer, origin <2 x i32>, row stride, transpose)
nir_def *AirToNirLowerer::simd_matrix_memory(const std::vector<AirVal> &args, size_t pointer, nir_def *store,
                                             unsigned bits) {
    const PointerRef &p = args[pointer].ptr;
    nir_def *row, *col, *origin, *strides[2] = {nir_imm_int(&b_, 1), nir_imm_int(&b_, 8)};
    matrix_position(b_, row, col);
    const auto operand = [&](size_t i) { return pointer + i < args.size() ? args[pointer + i].ssa : nullptr; };
    const auto channel32 = [&](nir_def *v, unsigned c) { return as_u32(nir_channel(&b_, v, c)); };
    if (operand(3) && operand(3)->num_components >= 2 && operand(2) && operand(2)->num_components >= 2) {
        origin = operand(3);
        for (unsigned i = 0; i < 2; ++i) strides[i] = channel32(operand(2), i);
    } else {
        origin = operand(1);
        if (!origin || origin->num_components < 2) return nullptr;
        if (operand(2)) strides[1] = channel32(operand(2), 0);
        bool transpose = false;
        if (operand(3) && !eval_const_bool(operand(3), transpose)) return nullptr;
        if (transpose) {
            std::swap(strides[0], strides[1]);
            origin = nir_vec2(&b_, nir_channel(&b_, origin, 1), nir_channel(&b_, origin, 0));
        }
    }
    const unsigned bytes = bits / 8;
    nir_def *first = nir_iadd(&b_, nir_imul(&b_, nir_iadd(&b_, channel32(origin, 1), row), strides[1]),
                              nir_imul(&b_, nir_iadd(&b_, channel32(origin, 0), col), strides[0]));
    nir_def *offsets[2] = {nir_imul_imm(&b_, first, bytes),
                           nir_imul_imm(&b_, nir_iadd(&b_, first, strides[0]), bytes)};
    uint64_t column = 0;
    const unsigned parts = eval_const_u64(strides[0], column) && column == 1 ? 1 : 2;
    const bool shared = p.kind == PtrKind::ThreadgroupBuffer;
    nir_def *va = shared ? nullptr : materialize_buffer_va(p), *loaded[2];
    if (!shared && !va) return nullptr;
    nir_def *base = shared ? threadgroup_offset(p, p.byte_offset ? p.byte_offset : nir_imm_int(&b_, 0)) : nullptr;
    // Global memory takes a pair of 16-bit elements in one access even when it is not 4-byte aligned.
    const unsigned align = !shared && parts == 1 && bytes == 2 ? 4 : bytes, count = 3 - parts;
    for (unsigned i = 0; i < parts; ++i) {
        nir_def *value = store ? (parts == 1 ? store : nir_channel(&b_, store, i)) : nullptr;
        nir_def *at = shared ? nir_iadd(&b_, base, offsets[i]) : nir_iadd(&b_, va, nir_u2u64(&b_, offsets[i]));
        if (store && shared) nir_store_shared(&b_, value, at, .align_mul = align);
        else if (store) nir_store_global(&b_, value, at, .align_mul = align);
        else if (shared) loaded[i] = nir_load_shared(&b_, count, bits, at, .align_mul = align);
        else loaded[i] = nir_load_global(&b_, count, bits, at, .align_mul = align);
    }
    if (store) return store;
    return parts == 1 ? loaded[0] : nir_vec2(&b_, loaded[0], loaded[1]);
}

bool AirToNirLowerer::lower_simd_matrix(const std::string &name, const AirInst &inst, const std::vector<AirVal> &args,
                                        AirVal &out) {
    const std::string op = name.substr(sizeof("air.simdgroup_matrix_8x8_") - 1);
    const auto unsupported = [&] {
        return status_ == GM_AIR_OK && fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");
    };
    meta_.uses_subgroups = true;
    meta_.requires_simdgroup_32 = true;
    shader_info &info = b_.shader->info;
    info.min_subgroup_size = info.max_subgroup_size = 32;
    info.api_subgroup_size = 32;

    const AirFunction *callee = cur_mod_->lookup_function(inst.callee_val_id);
    enum glsl_base_type elem = GLSL_TYPE_FLOAT;
    bool hardware = false;
    if (starts_with(op, "store.")) {
        if (args.size() < 4 || !args[1].is_ptr) return unsupported();
        nir_def *lane = simd_matrix_lane(args[0]);
        return (lane && simd_matrix_memory(args, 1, lane, lane->bit_size)) || unsupported();
    }
    if (!callee || !simd_matrix_call(*callee, elem, hardware)) return unsupported();
    out.is_cmat = true;
    out.cmat_elem = elem;
    out.cmat_is_signed = op.find(".u8") == std::string::npos && op.find(".v64u8") == std::string::npos;

    if (starts_with(op, "load.")) {
        if (args.size() < 3 || !args[0].is_ptr) return unsupported();
        out.cmat_lane = simd_matrix_memory(args, 0, nullptr, elem_bytes(elem) * 8);
        return out.cmat_lane || unsupported();
    }
    if (starts_with(op, "init_")) {
        if (args.empty() || !args[0].ssa || args[0].ssa->bit_size != elem_bytes(elem) * 8) return unsupported();
        nir_def *value[2] = {args[0].ssa, args[0].ssa};
        uint64_t bits = 0;
        if (!starts_with(op, "init_filled.") && !(eval_const_u64(value[0], bits) && !bits)) {
            nir_def *row, *col, *zero = nir_imm_zero(&b_, 1, value[0]->bit_size);
            matrix_position(b_, row, col);
            for (unsigned i = 0; i < 2; ++i)
                value[i] = nir_bcsel(&b_, nir_ieq(&b_, row, nir_iadd_imm(&b_, col, i)), value[i], zero);
        }
        out.cmat_lane = nir_vec2(&b_, value[0], value[1]);
        return true;
    }
    if (!starts_with(op, "multiply.") && !starts_with(op, "multiply_accumulate.")) return unsupported();
    AirVal in[3];
    const bool accumulate = starts_with(op, "multiply_accumulate.");
    if (args.size() < (accumulate ? 3u : 2u)) return unsupported();
    for (unsigned i = 0; i < (accumulate ? 3u : 2u); ++i) {
        in[i] = args[i];
        const AirType &type = cur_mod_->types[callee->func_type_id];
        if (!in[i].is_cmat && !simd_matrix_elem(type.fields[i], in[i].cmat_elem)) return unsupported();
    }
    if (!accumulate) {
        in[2].cmat_elem = elem;
        in[2].cmat_lane = nir_imm_zero(&b_, 2, elem_bytes(elem) * 8);
    }
    if (!hardware) {
        nir_def *sum = simd_matrix_lane(in[2]);
        if (!sum) return unsupported();
        sum = simd_matrix_product(in[0], in[1], widen(b_, sum, in[2].cmat_elem, true));
        if (!sum) return unsupported();
        out.cmat_lane = elem == GLSL_TYPE_FLOAT16    ? nir_f2f16(&b_, sum)
                        : elem == GLSL_TYPE_BFLOAT16 ? air_to_nir_f32_to_bfloat_rte(&b_, sum)
                                                     : sum;
        return true;
    }
    meta_.uses_shared_mem = true;
    info.cs.has_cooperative_matrix = true;
    nir_variable *vars[3];
    const enum glsl_cmat_use uses[3] = {GLSL_CMAT_USE_A, GLSL_CMAT_USE_B, GLSL_CMAT_USE_ACCUMULATOR};
    for (unsigned i = 0; i < 3; ++i) {
        vars[i] = simd_matrix_cmat(in[i], in[i].cmat_elem, uses[i]);
        if (!vars[i]) return unsupported();
    }
    unsigned sign = 0;
    if (elem == GLSL_TYPE_INT) {
        sign = NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED;
        if (in[0].cmat_is_signed) sign |= NIR_CMAT_A_SIGNED;
        if (in[1].cmat_is_signed) sign |= NIR_CMAT_B_SIGNED;
    }
    out.cmat_var = create_cmat_accumulator(elem, GLSL_CMAT_USE_ACCUMULATOR, "simd_matrix_product");
    nir_cmat_muladd(&b_, &nir_build_deref_var(&b_, out.cmat_var)->def, &nir_build_deref_var(&b_, vars[0])->def,
                    &nir_build_deref_var(&b_, vars[1])->def, &nir_build_deref_var(&b_, vars[2])->def,
                    .saturate = false, .cmat_signed_mask = static_cast<nir_cmat_signed>(sign));
    return true;
}

// Arrays of matrices in thread memory keep the two owned elements of each matrix only.
bool AirToNirLowerer::simd_matrix_array(uint32_t type_id, uint64_t &count, uint32_t &matrix_type) const {
    if (is_simd_matrix_type(type_id)) {
        if (count && matrix_type != type_id) return false;
        matrix_type = type_id;
        ++count;
        return true;
    }
    if (type_id >= cur_mod_->types.size()) return false;
    const AirType &t = cur_mod_->types[type_id];
    if (t.kind == TypeKind::Struct) {
        for (uint32_t field : t.fields)
            if (!simd_matrix_array(field, count, matrix_type)) return false;
        return !t.fields.empty();
    }
    if (t.kind != TypeKind::Array || !t.count) return false;
    uint64_t each = 0;
    if (!simd_matrix_array(t.elem_type, each, matrix_type)) return false;
    count += each * t.count;
    return true;
}

// Offset inside the reduced array. `owned` stays null when the access certainly hits owned elements.
nir_def *AirToNirLowerer::simd_matrix_array_offset(uint32_t stride, nir_def *offset, nir_def *&owned) {
    const uint32_t kept = stride / 32;
    nir_def *index = nir_udiv_imm(&b_, offset, stride), *rest = nir_umod_imm(&b_, offset, stride);
    uint64_t constant = 0;
    if (!eval_const_u64(rest, constant) || constant >= kept) owned = nir_ult_imm(&b_, rest, kept);
    return nir_iadd(&b_, nir_imul_imm(&b_, index, kept), nir_umin(&b_, rest, nir_imm_int(&b_, kept - 1)));
}

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
