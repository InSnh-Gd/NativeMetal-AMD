// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// Metal tensor views: device descriptors, sliced handles and shader-allocated inline tensors.
//
// An inline tensor is a private object of the size Metal reserves for it:
//   +0  data address: 64-bit device address, or byte offset into threadgroup/thread memory
//   +8  header, one index wide: element code | odd << 4 | rank << 8 | present << 15
//       (odd: a packed 4-bit view starts with the high half of its first byte)
//   +8+W        extents[rank], one index each, innermost first
//   +8+W(1+rank) strides[rank], one index each, in elements
#include "gm_air_to_nir_tensor_ops.h"

#ifdef GM_AIR_HAS_MESA

namespace gm::air::detail {

namespace {

constexpr uint32_t kHeaderPresent = 1u << 15;
constexpr uint32_t kHeaderOdd = 1u << 4;

// Element code of the typed tensor intrinsics.
TensorElem elem_from_code(uint64_t code) {
    if (code == 20u) return TensorElem::I4;
    if (code == 21u) return TensorElem::U4;
    return code <= static_cast<uint32_t>(TensorElem::U32) ? static_cast<TensorElem>(code) : TensorElem::None;
}

std::vector<std::string> split_name(const std::string &name) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= name.size()) {
        const size_t dot = name.find('.', start);
        parts.push_back(name.substr(start, dot == name.npos ? name.npos : dot - start));
        if (dot == name.npos) break;
        start = dot + 1;
    }
    return parts;
}

bool parse_space(const std::string &text, TensorSpace &space) {
    if (text == "global" || text == "constant") space = TensorSpace::Device;
    else if (text == "local") space = TensorSpace::Threadgroup;
    else if (text == "private") space = TensorSpace::Thread;
    else return false;
    return true;
}

TensorElem slot_elem(const GmAirTensorSlotInfo &slot) {
    switch (slot.element_type) {
    case GM_AIR_FC_FLOAT: return TensorElem::F32;
    case GM_AIR_FC_HALF: return TensorElem::F16;
    case GM_AIR_FC_BFLOAT: return TensorElem::BF16;
    case GM_AIR_FC_INT8: return TensorElem::I8;
    case GM_AIR_FC_UINT8: return TensorElem::U8;
    case GM_AIR_FC_INT16: return TensorElem::I16;
    case GM_AIR_FC_UINT16: return TensorElem::U16;
    case GM_AIR_FC_INT32: return TensorElem::I32;
    case GM_AIR_FC_UINT32: return TensorElem::U32;
    case kGmAirTensorInt4: return TensorElem::I4;
    case kGmAirTensorUint4: return TensorElem::U4;
    default: return TensorElem::None;
    }
}

} // namespace

unsigned tensor_elem_bits(TensorElem e) {
    switch (e) {
    case TensorElem::F32: case TensorElem::I32: case TensorElem::U32: return 32;
    case TensorElem::F16: case TensorElem::BF16: case TensorElem::I16: case TensorElem::U16: return 16;
    case TensorElem::I8: case TensorElem::U8: case TensorElem::FP8E4M3: case TensorElem::FP8E5M2: return 8;
    case TensorElem::I4: case TensorElem::U4: return 4;
    case TensorElem::None: break;
    }
    return 0;
}

bool TensorOpsLowering::unsupported(const std::string &why) {
    return l.fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ": " + why + ")");
}

bool TensorOpsLowering::constant(size_t index, uint64_t &value) {
    if (index >= inst.operands.size() || index >= args.size()) return false;
    const AirConstant *c = l.cur_mod_->lookup_constant(l.cur_fn_, inst.operands[index]);
    if (c && (c->kind == ValueKind::ConstInt || c->kind == ValueKind::ConstNull)) {
        value = c->kind == ValueKind::ConstInt ? c->int_val : 0u;
        return true;
    }
    return args[index].ssa && eval_const_u64(args[index].ssa, value);
}

bool TensorOpsLowering::null_operand(size_t index) const {
    const AirConstant *c = l.cur_mod_->lookup_constant(l.cur_fn_, inst.operands[index]);
    return c && (c->kind == ValueKind::ConstNull || c->kind == ValueKind::ConstUndef ||
                 c->kind == ValueKind::ConstPoison);
}

uint32_t TensorOpsLowering::int_type(unsigned bits) const {
    for (uint32_t t = 0; t < l.cur_mod_->types.size(); ++t)
        if (l.cur_mod_->types[t].kind == TypeKind::Integer && l.cur_mod_->types[t].bit_width == bits)
            return t;
    return UINT32_MAX;
}

bool TensorOpsLowering::index_format(const std::string &text, unsigned &bytes, bool &is_signed) const {
    if (text == "i16") bytes = 2;
    else if (text == "i32") bytes = 4;
    else if (text == "i64") bytes = 8;
    else return false;
    (void)is_signed;
    return true;
}

bool TensorOpsLowering::read_indices(size_t index, uint32_t rank, unsigned bytes, bool is_signed,
                                     nir_def **values) {
    if (!rank) return true;
    const uint32_t type = int_type(bytes * 8u);
    if (type == UINT32_MAX || !args[index].is_ptr) return unsupported("index array");
    for (uint32_t d = 0; d < rank; ++d) {
        PointerRef p = args[index].ptr;
        nir_def *base = p.byte_offset ? p.byte_offset : nir_imm_int(&b, 0);
        p.byte_offset = nir_iadd_imm(&b, base, d * bytes);
        AirVal v;
        if (!l.lower_load(p, type, bytes, v)) return false;
        if (!v.ssa) return unsupported("index array");
        values[d] = v.ssa->bit_size == 64 ? v.ssa
                    : is_signed           ? nir_i2i64(&b, v.ssa)
                                          : nir_u2u64(&b, v.ssa);
    }
    return true;
}

/* ---- private memory ---- */

bool TensorOpsLowering::private_object(const PointerRef &p, nir_variable *&var, nir_def *&off) {
    if (p.kind != PtrKind::LocalAlloca || !p.local_var || p.local_is_typed_array ||
        p.local_is_scalar_or_vec || !glsl_type_is_array(p.local_var->type))
        return unsupported("shader-allocated tensor is not in thread memory");
    var = p.local_var;
    off = p.byte_offset ? p.byte_offset : nir_imm_int(&b, 0);
    return true;
}

nir_def *TensorOpsLowering::load_private(nir_variable *var, nir_def *byte_off, unsigned bits) {
    auto word = [&](nir_def *index) {
        return nir_load_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, var), index));
    };
    nir_def *index = nir_ushr_imm(&b, byte_off, 2);
    if (bits == 64) return nir_pack_64_2x32_split(&b, word(index), word(nir_iadd_imm(&b, index, 1)));
    nir_def *value = word(index);
    if (bits == 32) return value;
    nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, byte_off, bits == 16 ? 2 : 3), 3);
    return nir_u2uN(&b, nir_ushr(&b, value, shift), bits);
}

void TensorOpsLowering::store_private(nir_variable *var, nir_def *byte_off, nir_def *value) {
    auto word = [&](nir_def *index) {
        return nir_build_deref_array(&b, nir_build_deref_var(&b, var), index);
    };
    nir_def *index = nir_ushr_imm(&b, byte_off, 2);
    if (value->bit_size == 64) {
        nir_store_deref(&b, word(index), nir_unpack_64_2x32_split_x(&b, value), 1);
        nir_store_deref(&b, word(nir_iadd_imm(&b, index, 1)), nir_unpack_64_2x32_split_y(&b, value), 1);
        return;
    }
    if (value->bit_size < 32) {
        const unsigned bits = value->bit_size;
        nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, byte_off, bits == 16 ? 2 : 3), 3);
        nir_def *mask = nir_ishl(&b, nir_imm_int(&b, (1 << bits) - 1), shift);
        nir_def *old = nir_iand(&b, nir_load_deref(&b, word(index)), nir_inot(&b, mask));
        value = nir_ior(&b, old, nir_ishl(&b, nir_u2u32(&b, value), shift));
    }
    nir_store_deref(&b, word(index), value, 1);
}

/* ---- views ---- */

bool TensorOpsLowering::global_view(const PointerRef &p, uint32_t rank, TensorElem elem,
                                    TensorView &view) {
    if (rank > kGmAirTensorDescMaxRank) return unsupported("rank");
    const GmAirTensorSlotInfo *slot = nullptr;
    const bool bound = p.kind == PtrKind::DeviceBuffer && (slot = l.find_tensor_slot(p.metal_index));
    if (bound) {
        if (slot->kind != GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272)
            return unsupported("slot " + std::to_string(p.metal_index) +
                               " is bound as data VA, not a 272-byte GPU descriptor");
        const TensorElem declared = slot_elem(*slot);
        if (slot->rank_known && slot->rank != rank) return unsupported("rank mismatch");
        if (elem == TensorElem::None) elem = declared;
        else if (declared != TensorElem::None && declared != elem) return unsupported("element type mismatch");
    } else if (p.kind != PtrKind::GlobalAddr) {
        return unsupported(p.kind == PtrKind::LocalAlloca  ? "local tensor wrapper is not a 272-byte GPU descriptor"
                           : p.kind == PtrKind::DeviceBuffer ? "buffer is not a 272-byte GPU descriptor"
                                                             : "tensor handle has no traceable descriptor");
    }
    nir_def *desc = l.materialize_buffer_va(p);
    // Graphics stages bind the descriptor as an ordinary buffer without a visible address.
    const uint32_t word = desc ? UINT32_MAX : int_type(32);
    if (!desc && (!bound || word == UINT32_MAX)) return unsupported("tensor handle has no traceable descriptor");

    // A handle read from memory can be null; a bound slot cannot.
    std::vector<nir_def *> fields;
    nir_if *present = bound ? nullptr : nir_push_if(&b, nir_ine_imm(&b, desc, 0));
    bool readable = true;
    auto field = [&](uint32_t offset, unsigned bits) {
        if (!desc) {
            nir_def *words[2] = {};
            for (unsigned i = 0; i < bits / 32u; ++i) {
                PointerRef at = p;
                at.byte_offset = nir_iadd_imm(&b, p.byte_offset ? p.byte_offset : nir_imm_int(&b, 0), offset + i * 4u);
                AirVal v;
                readable = readable && l.lower_load(at, word, 4, v) && v.ssa;
                words[i] = readable ? v.ssa : nir_imm_int(&b, 0);
            }
            fields.push_back(bits == 64 ? nir_pack_64_2x32_split(&b, words[0], words[1]) : words[0]);
            return;
        }
        fields.push_back(nir_load_global(&b, 1, bits, nir_iadd_imm(&b, desc, offset),
                                         .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                         .align_mul = bits / 8));
    };
    field(kGmAirTensorDescAddressOffset, 64);
    field(kGmAirTensorDescRankOffset, 32);
    field(kGmAirTensorDescElementBytesOffset, 32);
    for (uint32_t d = 0; d < rank; ++d) {
        const uint32_t axis = gm_air_tensor_native_axis(rank, d);
        field(kGmAirTensorDescExtentsOffset + axis * 8u, 64);
        field(kGmAirTensorDescByteStridesOffset + axis * 8u, 64);
    }
    if (!readable) return l.status_ == GM_AIR_OK && unsupported("tensor descriptor");
    if (present) {
        nir_push_else(&b, present);
        std::vector<nir_def *> zeros;
        for (nir_def *f : fields) zeros.push_back(nir_imm_zero(&b, 1, f->bit_size));
        nir_pop_if(&b, present);
        for (size_t i = 0; i < fields.size(); ++i) fields[i] = nir_if_phi(&b, fields[i], zeros[i]);
    }

    view = TensorView{};
    view.space = TensorSpace::Device;
    view.elem = elem;
    view.rank = rank;
    view.base = fields[0];
    const unsigned bits = tensor_elem_bits(elem);
    view.elem_bytes = elem == TensorElem::None ? nir_u2u64(&b, fields[2]) : nir_imm_int64(&b, bits / 8);
    view.valid = nir_iand(&b, nir_ine_imm(&b, fields[0], 0), nir_ieq_imm(&b, fields[1], rank));
    if (elem != TensorElem::None) view.valid = nir_iand(&b, view.valid, nir_ieq_imm(&b, fields[2], bits / 8));
    view.odd = nir_imm_int64(&b, 0);
    for (uint32_t d = 0; d < rank; ++d) {
        view.extent[d] = fields[3 + 2 * d];
        view.stride[d] = fields[4 + 2 * d];
    }
    return true;
}

bool TensorOpsLowering::private_view(const PointerRef &p, uint32_t rank, TensorElem elem,
                                     TensorSpace space, unsigned index_bytes, TensorView &view) {
    nir_variable *var;
    nir_def *off;
    if (rank > kGmAirTensorDescMaxRank) return unsupported("rank");
    if (!private_object(p, var, off)) return false;
    view = TensorView{};
    view.space = space;
    view.elem = elem;
    view.rank = rank;
    auto item = [&](uint32_t index) {
        nir_def *v = load_private(var, nir_iadd_imm(&b, off, 8u + index * index_bytes), index_bytes * 8u);
        return index_bytes == 8 ? v : nir_i2i64(&b, v);
    };
    nir_def *address = load_private(var, off, 64);
    nir_def *header = nir_u2u32(&b, item(0));
    view.base = space == TensorSpace::Device ? address : nir_u2u32(&b, address);
    view.valid = nir_ine_imm(&b, nir_iand_imm(&b, header, kHeaderPresent), 0);
    if (elem == TensorElem::None) {
        // Bytes per element code 0..8, one nibble each.
        nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, header, 15), 2);
        view.elem_bytes = nir_iand_imm(&b, nir_ushr(&b, nir_imm_int64(&b, 0x442211224ll), shift), 15);
    } else {
        view.elem_bytes = nir_imm_int64(&b, tensor_elem_bits(elem) / 8);
    }
    nir_def *packed = nir_ieq_imm(&b, view.elem_bytes, 0);
    view.odd = nir_u2u64(&b, nir_iand_imm(&b, nir_ushr_imm(&b, header, 4), 1));
    for (uint32_t d = 0; d < rank; ++d) {
        nir_def *stride = item(1 + rank + d);
        view.extent[d] = item(1 + d);
        view.stride[d] = nir_bcsel(&b, packed, d ? nir_ishr_imm(&b, stride, 1) : nir_imm_int64(&b, 0),
                                   nir_imul(&b, stride, view.elem_bytes));
    }
    if (space == TensorSpace::Thread) {
        const auto it = l.tensor_thread_data_.find(var);
        if (it == l.tensor_thread_data_.end()) return unsupported("thread data of this tensor is not traceable");
        view.thread_var = it->second;
    }
    return true;
}

bool TensorOpsLowering::write_private(const PointerRef &p, uint32_t rank, nir_def *code,
                                      unsigned index_bytes, nir_def *address, nir_def *present,
                                      nir_def *const *extents, nir_def *const *strides) {
    nir_variable *var;
    nir_def *off;
    if (!private_object(p, var, off)) return false;
    const uint32_t size = (8u + index_bytes * (1u + 3u * rank) + 7u) & ~7u;
    if (glsl_get_length(var->type) * 4u < size) return unsupported("tensor object is smaller than its rank needs");
    auto item = [&](uint32_t index, nir_def *value) {
        store_private(var, nir_iadd_imm(&b, off, 8u + index * index_bytes),
                      nir_u2uN(&b, value, index_bytes * 8u));
    };
    store_private(var, off, address->bit_size == 64 ? address : nir_u2u64(&b, address));
    nir_def *header = code;
    header = nir_ior_imm(&b, header, uint64_t(rank) << 8);
    header = nir_ior(&b, header, nir_bcsel(&b, present, nir_imm_int64(&b, kHeaderPresent), nir_imm_int64(&b, 0)));
    item(0, header);
    for (uint32_t d = 0; d < rank; ++d) {
        item(1 + d, extents[d]);
        item(1 + rank + d, strides[d]);
    }
    return true;
}

nir_def *TensorOpsLowering::stride_elements(const TensorView &view, unsigned dim) {
    const unsigned bytes = tensor_elem_bits(view.elem) / 8;
    if (bytes) return nir_ishr_imm(&b, view.stride[dim], __builtin_ctz(bytes));
    // Unknown element sizes are 1, 2 or 4 bytes, or 0 for two packed elements per byte.
    nir_def *packed = dim ? nir_ishl_imm(&b, view.stride[dim], 1) : nir_imm_int64(&b, 1);
    nir_def *shift = nir_ushr_imm(&b, nir_u2u32(&b, view.elem_bytes), 1);
    return nir_bcsel(&b, nir_ieq_imm(&b, view.elem_bytes, 0), packed, nir_ishr(&b, view.stride[dim], shift));
}

// Byte offset of a coordinate. Two packed elements share a byte along the innermost axis.
nir_def *TensorOpsLowering::axis_offset(const TensorView &view, unsigned dim, nir_def *at) {
    nir_def *offset = nir_imul(&b, at, view.stride[dim]);
    if (dim) return offset;
    nir_def *packed = nir_ushr_imm(&b, nir_iadd(&b, at, view.odd), 1);
    return nir_bcsel(&b, nir_ieq_imm(&b, view.elem_bytes, 0), packed, offset);
}

// Packed tensors are accessed by the byte: the pointer names the pair of elements at `coords`.
PointerRef TensorOpsLowering::element_pointer(const TensorView &view, nir_def *const *coords,
                                              uint32_t pointee) {
    nir_def *offset = nir_imm_int64(&b, 0);
    nir_def *guard = view.valid;
    for (uint32_t d = 0; d < view.rank; ++d) {
        // Extents are non-negative, so one unsigned compare also rejects negative coordinates.
        guard = nir_iand(&b, guard, nir_ult(&b, coords[d], view.extent[d]));
        offset = nir_iadd(&b, offset, axis_offset(view, d, coords[d]));
    }
    PointerRef on{};
    on.pointee_tid = pointee;
    on.byte_offset_unsigned = true;
    PointerRef sel{};
    sel.byte_offset = nir_imm_int(&b, 0);
    switch (view.space) {
    case TensorSpace::Device:
        on.kind = PtrKind::GlobalAddr;
        on.address_space = 1u;
        on.global_va = nir_iadd(&b, view.base, offset);
        break;
    case TensorSpace::Threadgroup:
        on.kind = PtrKind::ThreadgroupBuffer;
        on.address_space = 3u;
        sel.byte_offset = nir_iadd(&b, view.base, nir_u2u32(&b, offset));
        break;
    case TensorSpace::Thread:
        on.kind = PtrKind::LocalAlloca;
        on.address_space = 0u;
        on.local_var = view.thread_var;
        sel.byte_offset = nir_iadd(&b, view.base, nir_u2u32(&b, offset));
        break;
    }
    on.byte_offset = sel.byte_offset;
    PointerRef off{};
    off.kind = PtrKind::PredicatedOff;
    off.byte_offset = sel.byte_offset;
    off.pointee_tid = pointee;
    off.address_space = on.address_space;
    sel.kind = PtrKind::Selected;
    sel.pointee_tid = pointee;
    sel.address_space = on.address_space;
    sel.sel_cond = guard;
    sel.sel_true = std::make_shared<PointerRef>(on);
    sel.sel_false = std::make_shared<PointerRef>(off);
    return sel;
}

/* ---- intrinsics on views ---- */

// air.init_strided_private_tensor.iN.<space>(object, rank, data, extents, strides, element code
//                                            [, scales, scale type, scale code])
bool TensorOpsLowering::lower_init() {
    const auto parts = split_name(name);
    unsigned index_bytes = 0;
    bool is_signed = true;
    TensorSpace space;
    uint64_t rank = 0, code = 0;
    if (parts.size() < 4 || !index_format(parts[2], index_bytes, is_signed) || !parse_space(parts[3], space) ||
        (args.size() != 6 && args.size() != 9) || !args[0].is_ptr || !constant(1, rank) || rank > kGmAirTensorDescMaxRank ||
        !constant(5, code))
        return unsupported("form");
    const TensorElem elem = elem_from_code(code);
    if (elem == TensorElem::None) return unsupported("element type");
    uint64_t scale_type = 0, scale_code = 0;
    if (args.size() == 9 && (!null_operand(6) || !constant(7, scale_type) || scale_type || !constant(8, scale_code) ||
                             (scale_code & 0xffu) != 0xffu))
        return unsupported("scale factors");
    nir_def *extents[kGmAirTensorDescMaxRank], *strides[kGmAirTensorDescMaxRank];
    if (!read_indices(3, rank, index_bytes, true, extents) || !read_indices(4, rank, index_bytes, true, strides))
        return false;
    for (uint32_t d = 0; d < rank; ++d) extents[d] = nir_imax(&b, extents[d], nir_imm_int64(&b, 0));

    nir_def *address = nir_imm_int64(&b, 0), *present = nir_imm_false(&b);
    if (!null_operand(2)) {
        if (!args[2].is_ptr) return unsupported("data pointer");
        const PointerRef &data = args[2].ptr;
        present = nir_imm_true(&b);
        if (space == TensorSpace::Device) {
            address = l.materialize_buffer_va(data);
            if (!address) return unsupported("device data pointer is not traceable");
            present = nir_ine_imm(&b, address, 0);
        } else if (space == TensorSpace::Threadgroup) {
            if (data.kind != PtrKind::ThreadgroupBuffer) return unsupported("threadgroup data pointer is not traceable");
            address = l.threadgroup_offset(data, data.byte_offset ? data.byte_offset : nir_imm_int(&b, 0));
        } else {
            nir_variable *object, *var;
            nir_def *object_off;
            if (!private_object(data, var, address) || !private_object(args[0].ptr, object, object_off)) return false;
            const auto [it, fresh] = l.tensor_thread_data_.emplace(object, var);
            if (!fresh && it->second != var) return unsupported("one tensor object views two thread arrays");
        }
    }
    return write_private(args[0].ptr, rank, nir_imm_int64(&b, static_cast<uint32_t>(elem)), index_bytes, address, present, extents, strides);
}

// air.slice_private_tensor_{global,private}_tensor.{s,u}.iN(object, source, rank, offsets?, extents?)
bool TensorOpsLowering::lower_slice() {
    const auto parts = split_name(name);
    unsigned index_bytes = 0;
    bool is_signed = parts.size() > 2 && parts[2] == "s";
    uint64_t rank = 0;
    if (parts.size() < 4 || !index_format(parts[3], index_bytes, is_signed) || args.size() != 5 ||
        !args[0].is_ptr || !args[1].is_ptr || !constant(2, rank) || rank > kGmAirTensorDescMaxRank)
        return unsupported("form");
    const bool from_global = starts_with(name, "air.slice_private_tensor_global_tensor");
    TensorView src;
    nir_def *code = nullptr;
    if (from_global) {
        if (!global_view(args[1].ptr, rank, TensorElem::None, src)) return false;
        if (src.elem != TensorElem::None) {
            code = nir_imm_int64(&b, static_cast<uint32_t>(src.elem));
        } else {
            // A handle from an argument buffer: later accesses only need the element size.
            code = nir_imm_int64(&b, static_cast<uint32_t>(TensorElem::I4));
            for (TensorElem e : {TensorElem::U8, TensorElem::F16, TensorElem::F32})
                code = nir_bcsel(&b, nir_ieq_imm(&b, src.elem_bytes, tensor_elem_bits(e) / 8),
                                 nir_imm_int64(&b, static_cast<uint32_t>(e)), code);
        }
    } else {
        nir_variable *from, *to;
        nir_def *from_off, *to_off;
        if (!private_object(args[1].ptr, from, from_off) || !private_object(args[0].ptr, to, to_off)) return false;
        code = nir_u2u64(&b, nir_iand_imm(&b, load_private(from, nir_iadd_imm(&b, from_off, 8), 16), 15));
        const auto it = l.tensor_thread_data_.find(from);
        // The object records the address width; thread data also needs its array.
        if (!private_view(args[1].ptr, rank, TensorElem::None, TensorSpace::Device, index_bytes, src)) return false;
        if (it != l.tensor_thread_data_.end()) {
            nir_variable *data = it->second;
            const auto [dst, fresh] = l.tensor_thread_data_.emplace(to, data);
            if (!fresh && dst->second != data) return unsupported("one tensor object views two thread arrays");
        }
    }
    nir_def *offsets[kGmAirTensorDescMaxRank] = {}, *wanted[kGmAirTensorDescMaxRank] = {};
    if (!null_operand(3) && !read_indices(3, rank, index_bytes, is_signed, offsets)) return false;
    if (!null_operand(4) && !read_indices(4, rank, index_bytes, is_signed, wanted)) return false;
    nir_def *address = src.base, *zero = nir_imm_int64(&b, 0), *odd = src.odd;
    nir_def *extents[kGmAirTensorDescMaxRank], *strides[kGmAirTensorDescMaxRank];
    for (uint32_t d = 0; d < rank; ++d) {
        // A slice never reaches past its source, even when it asks for a larger tile.
        nir_def *room = src.extent[d];
        if (offsets[d]) {
            address = nir_iadd(&b, address, axis_offset(src, d, offsets[d]));
            if (!d) odd = nir_iadd(&b, odd, offsets[d]);
            room = nir_bcsel(&b, nir_ult(&b, offsets[d], room), nir_isub(&b, room, offsets[d]), zero);
        }
        extents[d] = wanted[d] ? nir_imax(&b, nir_imin(&b, wanted[d], room), zero) : room;
        strides[d] = stride_elements(src, d);
    }
    odd = nir_iand(&b, nir_iand_imm(&b, odd, 1), nir_b2i64(&b, nir_ieq_imm(&b, src.elem_bytes, 0)));
    code = nir_ior(&b, code, nir_imul_imm(&b, odd, kHeaderOdd));
    return write_private(args[0].ptr, rank, code, index_bytes, address, src.valid, extents, strides);
}

// air.get_{extent,stride}_{global,private}_tensor.iN(tensor, rank, dim[, plane 0])
// air.get_tensor_{extent,stride}[.iN](tensor, dim)
bool TensorOpsLowering::lower_query(bool is_extent) {
    if (starts_with(name, "air.get_tensor_")) {
        if (args.size() != 2 || !args[0].is_ptr || !args[1].ssa) return unsupported("form");
        const GmAirTensorSlotInfo *slot = args[0].ptr.kind == PtrKind::DeviceBuffer ? l.find_tensor_slot(args[0].ptr.metal_index) : nullptr;
        if (!slot || !slot->rank_known) return unsupported("rank of the tensor is unknown");
        TensorView view;
        if (!global_view(args[0].ptr, slot->rank, TensorElem::None, view)) return false;
        const bool long_index = name.size() > 4 && name.compare(name.size() - 4, 4, ".i64") == 0;
        nir_def *result = nir_imm_int64(&b, 0), *wanted = l.as_u32(args[1].ssa);
        for (uint32_t d = 0; d < slot->rank; ++d)
            result = nir_bcsel(&b, nir_ieq_imm(&b, wanted, d), is_extent ? view.extent[d] : stride_elements(view, d), result);
        out.ssa = long_index ? result : nir_u2u32(&b, result);
        return true;
    }
    const auto parts = split_name(name);
    unsigned index_bytes = 0;
    bool is_signed = true;
    uint64_t rank = 0, dim = 0;
    if (parts.size() < 3 || !index_format(parts[2], index_bytes, is_signed) || (args.size() != 3 && args.size() != 4) ||
        !args[0].is_ptr || !constant(1, rank) || rank > kGmAirTensorDescMaxRank || !args[2].ssa)
        return unsupported("form");
    uint64_t plane = 0;
    if (args.size() == 4 && (!constant(3, plane) || plane)) return unsupported("scale factors");
    TensorView view;
    if (contains(name, "_global_tensor")
            ? !global_view(args[0].ptr, rank, TensorElem::None, view)
            : !private_view(args[0].ptr, rank, TensorElem::None, TensorSpace::Device, index_bytes, view))
        return false;
    auto value = [&](unsigned d) { return is_extent ? view.extent[d] : stride_elements(view, d); };
    nir_def *result = nir_imm_int64(&b, 0);
    if (constant(2, dim)) {
        if (dim < rank) result = value(dim);
    } else {
        nir_def *wanted = l.as_u32(args[2].ssa);
        for (uint32_t d = 0; d < rank; ++d)
            result = nir_bcsel(&b, nir_ieq_imm(&b, wanted, d), value(d), result);
    }
    out.ssa = nir_u2uN(&b, result, index_bytes * 8u);
    return true;
}

// air.get_data_pointer_typed_{global,private}_tensor.{s,u}.iN.<space>(tensor, rank, coords, element code)
bool TensorOpsLowering::lower_data_pointer() {
    const auto parts = split_name(name);
    unsigned index_bytes = 0;
    bool is_signed = parts.size() > 2 && parts[2] == "s";
    TensorSpace space;
    uint64_t rank = 0, code = 0;
    if (parts.size() < 5 || !index_format(parts[3], index_bytes, is_signed) || !parse_space(parts[4], space) ||
        args.size() != 4 || !args[0].is_ptr || !constant(3, code))
        return unsupported("form");
    if (!constant(1, rank) || rank > kGmAirTensorDescMaxRank) return unsupported("rank is not a constant up to 16");
    const TensorElem elem = elem_from_code(code);
    if (elem == TensorElem::None) return unsupported("element type");
    TensorView view;
    if (contains(name, "_global_tensor") ? !global_view(args[0].ptr, rank, elem, view)
                                         : !private_view(args[0].ptr, rank, elem, space, index_bytes, view))
        return false;
    nir_def *coords[kGmAirTensorDescMaxRank];
    if (!read_indices(2, rank, index_bytes, is_signed, coords)) return false;
    const auto &types = l.cur_mod_->types;
    const uint32_t pointee = inst.type_id < types.size() && types[inst.type_id].kind == TypeKind::Pointer
                                 ? types[inst.type_id].elem_type
                                 : 0u;
    out.is_ptr = true;
    out.type_id = inst.type_id;
    out.ptr = element_pointer(view, coords, pointee);
    return true;
}

// air.{load,store}[_aligned]_{global,private}_tensor.{s,u}.iN.<space>.<type>
//   (tensor, rank, coords, static extents, [value], [alignment]); vectors run along the innermost axis.
bool TensorOpsLowering::lower_vector_access(bool is_store) {
    const auto parts = split_name(name);
    unsigned index_bytes = 0;
    bool is_signed = parts.size() > 2 && parts[2] == "s";
    TensorSpace space;
    uint64_t rank = 0;
    const size_t least = is_store ? 5 : 4;
    if (parts.size() < 6 || !index_format(parts[3], index_bytes, is_signed) || !parse_space(parts[4], space) ||
        args.size() < least || !args[0].is_ptr || !constant(1, rank) || rank > kGmAirTensorDescMaxRank)
        return unsupported("form");
    const auto &types = l.cur_mod_->types;
    const uint32_t type = is_store ? args[4].type_id : inst.type_id;
    if (type >= types.size() || (is_store && !args[4].ssa)) return unsupported("value type");
    const bool vector = types[type].kind == TypeKind::Vector;
    const uint32_t scalar = vector ? types[type].elem_type : type;
    const uint32_t count = vector ? types[type].count : 1u;
    const unsigned bytes = l.cur_mod_->type_size_bytes(scalar);
    if (!count || count > 16 || (count > 1 && !rank)) return unsupported("value type");
    TensorView view;
    if (contains(name, "_global_tensor")
            ? !global_view(args[0].ptr, rank, TensorElem::None, view)
            : !private_view(args[0].ptr, rank, TensorElem::None, space, index_bytes, view))
        return false;
    // Vectors of a packed tensor are its bytes.
    nir_def *packed = bytes == 1 ? nir_ieq_imm(&b, view.elem_bytes, 0) : nir_imm_false(&b);
    view.valid = nir_iand(&b, view.valid, nir_ior(&b, packed, nir_ieq_imm(&b, view.elem_bytes, bytes)));
    nir_def *coords[kGmAirTensorDescMaxRank], *lanes[16];
    if (!read_indices(2, rank, index_bytes, is_signed, coords)) return false;
    nir_def *first = rank ? coords[0] : nullptr;
    for (uint32_t i = 0; i < count; ++i) {
        if (i) coords[0] = nir_iadd(&b, first, nir_bcsel(&b, packed, nir_imm_int64(&b, 2 * i), nir_imm_int64(&b, i)));
        const PointerRef p = element_pointer(view, coords, scalar);
        AirVal v;
        v.type_id = scalar;
        if (is_store) {
            v.ssa = nir_channel(&b, args[4].ssa, i);
            if (!l.lower_store(p, v, bytes)) return false;
        } else {
            if (!l.lower_load(p, scalar, bytes, v) || !v.ssa) return false;
            lanes[i] = v.ssa;
        }
    }
    if (!is_store) out.ssa = count == 1 ? lanes[0] : nir_vec(&b, lanes, count);
    return true;
}

// air.read_tensor.<type>(tensor, rank, coords), air.write_tensor.<type>(tensor, rank, coords, value):
// single elements of a bound tensor, also of a packed one.
bool TensorOpsLowering::lower_element_access(bool is_store) {
    const std::string type = name.substr(name.rfind('.') + 1);
    static constexpr std::pair<const char *, TensorElem> names[] = {
        {"f32", TensorElem::F32}, {"f16", TensorElem::F16}, {"bf16", TensorElem::BF16}, {"i32", TensorElem::I32},
        {"u32", TensorElem::U32}, {"i16", TensorElem::I16}, {"u16", TensorElem::U16},   {"i8", TensorElem::I8},
        {"u8", TensorElem::U8},   {"i4", TensorElem::I4},   {"u4", TensorElem::U4},
    };
    TensorElem elem = TensorElem::None;
    for (const auto &[text, e] : names)
        if (type == text) elem = e;
    uint64_t rank = 0;
    if (elem == TensorElem::None || args.size() != (is_store ? 4u : 3u) || !args[0].is_ptr || !constant(1, rank) ||
        !rank || rank > kGmAirTensorDescMaxRank || (is_store && !args[3].ssa))
        return unsupported("form");
    TensorView view;
    nir_def *coords[kGmAirTensorDescMaxRank];
    if (!global_view(args[0].ptr, rank, elem, view) || !read_indices(2, rank, 4, true, coords)) return false;
    nir_def *in = view.valid, *address = view.base;
    for (uint32_t d = 0; d < rank; ++d) {
        in = nir_iand(&b, in, nir_ult(&b, coords[d], view.extent[d]));
        address = nir_iadd(&b, address, axis_offset(view, d, coords[d]));
    }
    const unsigned bits = tensor_elem_bits(elem), width = std::max(8u, bits);
    nir_if *access = nir_push_if(&b, in);
    nir_def *value = nullptr;
    if (bits >= 8) {
        if (is_store) nir_store_global(&b, args[3].ssa, address, .write_mask = 1, .align_mul = bits / 8);
        else value = nir_load_global(&b, 1, bits, address, .align_mul = bits / 8);
    } else if (is_store) {
        // Threads may write the other half of the byte at the same time.
        nir_def *bit = nir_iadd(&b, nir_ishl_imm(&b, nir_iand_imm(&b, nir_u2u32(&b, address), 3), 3),
                                nir_ishl_imm(&b, nir_iand_imm(&b, nir_u2u32(&b, coords[0]), 1), 2));
        nir_def *word = nir_iand_imm(&b, address, ~3ull);
        nir_def *nibble = nir_iand_imm(&b, nir_u2u32(&b, args[3].ssa), 15);
        nir_global_atomic(&b, 32, word, nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, 15), bit)), .atomic_op = nir_atomic_op_iand);
        nir_global_atomic(&b, 32, word, nir_ishl(&b, nibble, bit), .atomic_op = nir_atomic_op_ior);
    } else {
        nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, nir_u2u32(&b, coords[0]), 1), 2);
        value = nir_iand_imm(&b, nir_ushr(&b, nir_u2u32(&b, nir_load_global(&b, 1, 8, address, .align_mul = 1)), shift), 15);
        if (elem == TensorElem::I4) value = nir_ishr_imm(&b, nir_ishl_imm(&b, value, 28), 28);
        value = nir_u2u8(&b, value);
    }
    nir_push_else(&b, access);
    nir_def *zero = is_store ? nullptr : nir_imm_zero(&b, 1, width);
    nir_pop_if(&b, access);
    if (!is_store) out.ssa = nir_if_phi(&b, value, zero);
    return true;
}

bool TensorOpsLowering::lower_view_intrinsic(bool &handled) {
    if (!starts_with(name, "air.") || !contains(name, "_tensor")) return true; // also get_tensor_extent, read_tensor
    handled = true;
    if (starts_with(name, "air.get_descriptor_size_tensor")) {
        uint64_t rank = 0, bytes = 0;
        if (!constant(0, rank) || !constant(1, bytes)) return unsupported("form");
        out.ssa = nir_imm_intN_t(&b, (8 + bytes * (1 + 3 * rank) + 7) & ~7ull, 16);
        return true;
    }
    if (starts_with(name, "air.init_strided_private_tensor.")) return lower_init();
    if (starts_with(name, "air.slice_private_tensor_")) return lower_slice();
    if (starts_with(name, "air.read_tensor.")) return lower_element_access(false);
    if (starts_with(name, "air.write_tensor.")) return lower_element_access(true);
    if (starts_with(name, "air.get_tensor_extent")) return lower_query(true);
    if (starts_with(name, "air.get_tensor_stride")) return lower_query(false);
    if (starts_with(name, "air.get_extent_")) return lower_query(true);
    if (starts_with(name, "air.get_stride_")) return lower_query(false);
    if (starts_with(name, "air.get_data_pointer_typed_")) return lower_data_pointer();
    if (starts_with(name, "air.load_")) return lower_vector_access(false);
    if (starts_with(name, "air.store_")) return lower_vector_access(true);
    if (starts_with(name, "air.is_null_global_tensor") && args.size() == 1 && args[0].is_ptr) {
        nir_def *desc = l.materialize_buffer_va(args[0].ptr);
        if (!desc) return unsupported("tensor handle has no traceable descriptor");
        out.ssa = nir_ieq_imm(&b, desc, 0);
        return true;
    }
    if (starts_with(name, "air.is_null_private_tensor") && args.size() == 1 && args[0].is_ptr) {
        // The header is 2, 4 or 8 bytes wide; its low half always holds the present bit.
        nir_variable *var;
        nir_def *off;
        if (!private_object(args[0].ptr, var, off)) return false;
        nir_def *header = load_private(var, nir_iadd_imm(&b, off, 8), 16);
        out.ssa = nir_ieq_imm(&b, nir_iand_imm(&b, header, kHeaderPresent), 0);
        return true;
    }
    return unsupported("intrinsic");
}

bool TensorOpsLowering::fold_alloca_count(AirToNirLowerer &l, const AirFunction &fn, uint32_t value_id,
                                          uint64_t &result, int depth) {
    const AirModule &mod = *l.cur_mod_;
    if (depth > 12) return false;
    if (const AirConstant *c = mod.lookup_constant(&fn, value_id)) {
        if (c->kind != ValueKind::ConstInt && c->kind != ValueKind::ConstNull) return false;
        result = c->kind == ValueKind::ConstInt ? c->int_val : 0u;
        return true;
    }
    const AirInst *i = fn.get_inst(value_id);
    if (!i) return false;
    auto operand = [&](size_t index, uint64_t &v) {
        return index < i->operands.size() && fold_alloca_count(l, fn, i->operands[index], v, depth + 1);
    };
    uint64_t x = 0, y = 0;
    if (i->kind == InstKind::Cast && i->opcode <= 1u) { // trunc, zext
        if (!operand(0, x) || i->type_id >= mod.types.size()) return false;
        const uint32_t bits = mod.types[i->type_id].bit_width;
        result = bits && bits < 64u ? x & ((1ull << bits) - 1u) : x;
        return true;
    }
    if (i->kind == InstKind::BinOp && (i->opcode == 0u || i->opcode == 2u || i->opcode == 7u)) { // add, mul, shl
        if (!operand(0, x) || !operand(1, y) || (i->opcode == 7u && y > 31u)) return false;
        result = i->opcode == 0u ? x + y : i->opcode == 2u ? x * y : x << y;
        return true;
    }
    if (i->kind != InstKind::Call) return false;
    const AirFunction *callee = mod.lookup_function(i->callee_val_id);
    if (!callee) return false;
    if (!callee->is_declaration) {
        // Size helpers are argument-free single-block functions.
        if (callee->blocks.size() != 1 || !callee->arg_value_ids.empty()) return false;
        for (const auto &r : callee->blocks.front().insts)
            if (r.kind == InstKind::Ret && r.operands.size() == 1)
                return fold_alloca_count(l, *callee, r.operands[0], result, depth + 1);
        return false;
    }
    if (starts_with(callee->name, "air.get_simdgroup_size")) {
        result = 32;
        return true;
    }
    if (starts_with(callee->name, "air.get_descriptor_size_tensor")) {
        if (!operand(0, x) || !operand(1, y) || x > kGmAirTensorDescMaxRank || y > 8) return false;
        result = (8 + y * (1 + 3 * x) + 7) & ~7ull;
        return true;
    }
    return fold_cooperative_size(callee->name, operand, result) ||
           fold_convolution_size(l, fn, *i, callee->name, depth, result);
}

bool TensorOpsLowering::lower(bool &handled) {
    if (!lower_view_intrinsic(handled) || handled) return !handled || l.status_ == GM_AIR_OK;
    if (!lower_convolution(handled) || handled) return !handled || l.status_ == GM_AIR_OK;
    return lower_matmul(handled);
}

bool AirToNirLowerer::lower_tensor_ops_call(const std::string &name, const AirInst &inst,
                                            const std::vector<AirVal> &args, AirVal &out, bool &handled) {
    return TensorOpsLowering{*this, b_, name, inst, args, out}.lower(handled);
}

} // namespace gm::air::detail
#endif
