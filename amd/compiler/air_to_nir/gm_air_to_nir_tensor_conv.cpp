// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// mpp::tensor_ops::convolution2d over tensor views: NHWC activation, HWIO weights, one group.
//
// Metal coordinates, innermost first: activation (c, w, h, n), weights (o, c, kw, kh), result
// (o, w, h, n). The threads of the scope take the result elements in turn, and a cooperative result
// keeps them in that order: slot e of thread t is element e * threads + t.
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
    result = ((desc.elements() + threads - 1) / threads * bits / 8 + 3) & ~3ull;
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

    auto loop = [&](nir_def *first, nir_def *end, nir_def *step, const std::function<void(nir_def *)> &body) {
        nir_variable *var = l.create_temp_var(glsl_uint_type(), "conv_i");
        nir_store_var(&b, var, first, 1);
        nir_loop *nl = nir_push_loop(&b);
        nir_def *i = nir_load_var(&b, var);
        nir_break_if(&b, nir_uge(&b, i, end));
        body(i);
        nir_store_var(&b, var, nir_iadd(&b, i, step), 1);
        nir_pop_loop(&b, nl);
    };
    nir_if *run = nir_push_if(&b, valid);
    nir_def *count = nir_imul(&b, nir_imul(&b, out_dims[0], out_dims[1]), nir_imul(&b, out_dims[2], out_dims[3]));
    nir_variable *sum = l.create_temp_var(glsl_uint_type(), "conv_sum");
    const unsigned bytes = tensor_elem_bits(dest.elem) / 8;
    nir_def *zero = nir_imm_int(&b, 0), *one = nir_imm_int(&b, 1);
    nir_def *step = threads ? nir_imm_int(&b, threads) : nir_umax(&b, l.as_u32(args[args.size() - 2].ssa), one);
    nir_def *thread = threads ? scope_thread(threads) : nir_umod(&b, nir_load_local_invocation_index(&b), step);
    loop(thread, count, step, [&](nir_def *flat) {
        nir_def *at[4], *start = nullptr;
        split_index(b, flat, out_dims, at);
        nir_def *slot = cooperative ? nir_iadd(&b, dest.raw_off, nir_imul_imm(&b, nir_udiv_imm(&b, flat, threads), bytes)) : nullptr;
        if (d.accumulate) {
            start = cooperative ? load_private(dest.raw_var, slot, bytes * 8) : load_raw(dest.view, at, nullptr);
            start = int_result ? start : to_f32(start, dest.elem);
        }
        // Integer products are summed exactly before they meet a float result.
        const bool separate = integer && !int_result;
        nir_store_var(&b, sum, start && !separate ? start : zero, 1);
        loop(zero, kernel[1], one, [&](nir_def *ky) {
            loop(zero, kernel[0], one, [&](nir_def *kx) {
                auto position = [&](unsigned axis, nir_def *k) {
                    return nir_iadd(&b, nir_iadd(&b, nir_imul_imm(&b, at[1 + axis], d.stride[axis]), offset[axis]),
                                    nir_imul_imm(&b, k, d.dilation[axis]));
                };
                nir_def *x = position(0, kx), *y = position(1, ky);
                nir_if *tap = nir_push_if(&b, nir_iand(&b, nir_ult(&b, x, in_dims[1]), nir_ult(&b, y, in_dims[2])));
                loop(zero, in_dims[0], one, [&](nir_def *c) {
                    nir_def *from[4] = {c, x, y, at[3]}, *with[4] = {at[0], c, kx, ky};
                    nir_def *p = load_raw(act.view, from, nullptr), *q = load_raw(weights.view, with, nullptr);
                    nir_def *acc = nir_load_var(&b, sum);
                    acc = integer ? nir_iadd(&b, acc, nir_imul(&b, to_i32(p, act.elem), to_i32(q, weights.elem)))
                                  : nir_ffma(&b, to_f32(p, act.elem), to_f32(q, weights.elem), acc);
                    nir_store_var(&b, sum, acc, 1);
                });
                nir_pop_if(&b, tap);
            });
        });
        nir_def *value = nir_load_var(&b, sum);
        if (separate) {
            value = nir_i2f32(&b, value);
            if (start) value = nir_fadd(&b, start, value);
        }
        value = from_wide(value, dest.elem);
        if (cooperative) store_private(dest.raw_var, slot, value);
        else store_raw(dest.view, at, nullptr, value);
    });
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
    nir_variable *flat_var = l.create_temp_var(glsl_uint_type(), "conv_i");
    nir_store_var(&b, flat_var, scope_thread(threads), 1);
    nir_loop *loop = nir_push_loop(&b);
    nir_def *flat = nir_load_var(&b, flat_var), *at[4];
    nir_break_if(&b, nir_uge_imm(&b, flat, total));
    split_index(b, flat, dims, at);
    nir_def *slot = nir_iadd(&b, off, nir_imul_imm(&b, nir_udiv_imm(&b, flat, threads), bits / 8));
    if (is_load) store_private(var, slot, load_raw(o.view, at, nullptr));
    else store_raw(o.view, at, nullptr, load_private(var, slot, bits));
    nir_store_var(&b, flat_var, nir_iadd_imm(&b, flat, threads), 1);
    nir_pop_loop(&b, loop);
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
    const uint32_t total = d.elements(), capacity = threads ? (total + threads - 1) / threads : 0;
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
    auto flat_index = [&](size_t at) {
        nir_def *slot = nir_iand_imm(&b, l.as_u32(args[at].ssa), 0xffff);
        return nir_iadd(&b, nir_imul_imm(&b, slot, threads), scope_thread(threads));
    };
    TensorElem elem;
    if (op == "data_size" && args.size() == 5 && datatype(1, elem))
        return set_int((capacity * tensor_elem_bits(elem) / 8 + 3) & ~3u);
    if (op == "tensor_num_elements" && args.size() == 6) return set_int(capacity);
    if (op == "tensor_init" && args.size() == 6) return true;
    if (op == "tensor_is_valid_element" && args.size() == 8 && args[2].ssa) {
        out.ssa = nir_ult_imm(&b, flat_index(2), total);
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
        nir_def *dims[4], *at[4];
        for (unsigned i = 0; i < 4; ++i) dims[i] = nir_imm_int(&b, d.dest[i]);
        split_index(b, flat_index(2), dims, at);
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
