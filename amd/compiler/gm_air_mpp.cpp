// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "gm_air_mpp.h"

namespace gm::air {
namespace {

constexpr uint32_t bitcast = 11, shl = 7; // LLVM bitcode cast and binary opcodes

struct Matcher {
    const AirModule &mod;
    const AirFunction &fn;

    bool integer(uint32_t id, uint64_t value) const {
        const auto *c = mod.lookup_constant(&fn, id);
        return c && c->type_id < mod.types.size() && mod.type(c->type_id).kind == TypeKind::Integer &&
               (c->kind == ValueKind::ConstInt || c->kind == ValueKind::ConstNull) && c->int_val == value;
    }

    uint32_t strip_cast(uint32_t id) const {
        const auto *i = fn.get_inst(id);
        if (i && i->kind == InstKind::Cast && i->opcode == bitcast && i->operands.size() == 1)
            return i->operands[0];
        const auto *c = mod.lookup_constant(&fn, id);
        if (c && c->kind == ValueKind::ConstExprCast && c->opcode == bitcast && c->elems.size() == 1)
            return c->elems[0];
        return id;
    }

    bool local(uint32_t id, uint32_t size) const {
        const auto *i = fn.get_inst(id);
        return i && i->kind == InstKind::Alloca && i->operands.size() == 1 && integer(i->operands[0], 1) &&
               i->aux_type_id < mod.types.size() && mod.type_size_bytes(i->aux_type_id) == size;
    }

    bool descriptor(const AirInst &copy, uint32_t dst, MppMatmul &plan) const {
        const auto &args = copy.operands;
        if (args.size() != 4 || strip_cast(args[0]) != dst || !local(dst, 20) ||
            !integer(args[2], 20) || !integer(args[3], 0))
            return false;
        const auto *g = mod.lookup_global(strip_cast(args[1]));
        if (!g || !g->is_const || !g->init_val_id || g->value_type_id >= mod.types.size() ||
            g->value_type_id != fn.get_inst(dst)->aux_type_id ||
            mod.type_size_bytes(g->value_type_id) != 20)
            return false;
        const auto &t = mod.type(g->value_type_id);
        const auto *init = mod.lookup_constant(nullptr, g->init_val_id - 1);
        if (t.kind != TypeKind::Struct || t.fields.size() != 7 || !init ||
            init->kind != ValueKind::ConstAggregate || init->elems.size() != 7)
            return false;
        for (unsigned j = 0; j < 7; ++j) {
            if (t.fields[j] >= mod.types.size()) return false;
            const auto &field = mod.type(t.fields[j]);
            if (field.kind != TypeKind::Integer || field.bit_width != (j >= 3 && j <= 5 ? 8u : 32u))
                return false;
            if (j >= 2 && !integer(init->elems[j], 0)) return false;
        }
        for (uint32_t tile : {16u, 32u, 64u, 128u}) {
            if (integer(init->elems[0], tile)) plan.tile_m = tile;
            if (integer(init->elems[1], tile)) plan.tile_n = tile;
        }
        return plan.tile_m && plan.tile_n;
    }

    bool offset(uint32_t id, unsigned axis, uint32_t tile) const {
        if (!tile) return integer(id, 0);
        const auto *mul = fn.get_inst(id);
        if (!mul || mul->kind != InstKind::BinOp || mul->opcode != shl || mul->operands.size() != 2 ||
            !integer(mul->operands[1], __builtin_ctz(tile)))
            return false;
        const auto *coord = fn.get_inst(mul->operands[0]);
        return coord && coord->kind == InstKind::ExtractElement && coord->operands.size() == 2 &&
               coord->operands[0] == fn.arg_value_ids[3] && integer(coord->operands[1], axis);
    }

    bool wrapper_type(uint32_t type) const {
        if (type >= mod.types.size()) return false;
        const auto &t = mod.type(type);
        if (t.kind != TypeKind::Struct || t.fields.size() != 2 || t.fields[1] >= mod.types.size())
            return false;
        const auto &ptr = mod.type(t.fields[1]);
        if (ptr.kind != TypeKind::Pointer || ptr.addr_space != 1 || mod.struct_field_offset(type, 1) != 8)
            return false;
        type = t.fields[0];
        for (int level = 0; level < 3; ++level) {
            if (type >= mod.types.size()) return false;
            const auto &nested = mod.type(type);
            if (nested.kind != TypeKind::Struct || nested.fields.size() != 1) return false;
            type = nested.fields[0];
        }
        if (type >= mod.types.size()) return false;
        const auto &arr = mod.type(type);
        return arr.kind == TypeKind::Array && arr.count == 2 && arr.elem_type < mod.types.size() &&
               mod.type(arr.elem_type).kind == TypeKind::Integer && mod.type(arr.elem_type).bit_width == 32;
    }

    bool wrappers(const AirInst &call, const MppMatmul &plan) const {
        uint32_t bases[3];
        for (unsigned i = 0; i < 3; ++i) {
            bases[i] = strip_cast(call.operands[1 + 2*i]);
            if (!local(bases[i], 16) || !wrapper_type(fn.get_inst(bases[i])->aux_type_id) ||
                !integer(call.operands[2 + 2*i], 1)) return false;
        }
        // A=(0,y), B=(x,0), C=(x,y). Each wrapper stores two i32 offsets and a device pointer.
        unsigned seen = 0;
        for (const auto &s : fn.blocks.front().insts) {
            if (&s == &call) break;
            if (s.kind != InstKind::Store) continue;
            if (s.operands.size() != 2) return false;
            const auto *gep = fn.get_inst(s.operands[0]);
            if (!gep || gep->kind != InstKind::Gep) return false;
            const auto &p = gep->operands;
            if (p.size() != 3 && p.size() != 7) return false;
            unsigned i = 0;
            while (i < 3 && bases[i] != p[0]) ++i;
            if (i == 3 || gep->aux_type_id != fn.get_inst(bases[i])->aux_type_id) return false;
            for (size_t k = 1; k + 1 < p.size(); ++k)
                if (!integer(p[k], 0)) return false;
            unsigned field = 2;
            if (p.size() == 3) {
                if (!integer(p.back(), 1) || s.operands[1] != fn.arg_value_ids[i]) return false;
            } else {
                field = integer(p.back(), 0) ? 0 : 1;
                if (!integer(p.back(), field) || !offset(s.operands[1], field,
                    field == 0 ? (i == 0 ? 0 : plan.tile_n) : (i == 1 ? 0 : plan.tile_m)))
                    return false;
            }
            const unsigned bit = 1u << (3*i + field);
            if (seen & bit) return false;
            seen |= bit;
        }
        return seen == 0x1ff;
    }
};

} // namespace

bool match_mpp_matmul(const AirModule &mod, const AirEntryPointMeta &entry, MppMatmul &out) {
    out = {};
    const auto *fn = mod.lookup_function(entry.func_val_id);
    if (!fn || entry.stage != AirStage::Compute || fn->blocks.size() != 1 ||
        fn->arg_value_ids.size() != 4 || fn->arg_type_ids.size() != 4 || entry.inputs.size() != 4 || !mod.func_constants.empty())
        return false;
    for (unsigned i = 0; i < 4; ++i) {
        if (fn->arg_type_ids[i] >= mod.types.size()) return false;
        const auto &t = mod.type(fn->arg_type_ids[i]);
        if (i < 3) {
            if (t.kind != TypeKind::Pointer || t.addr_space != 1) return false;
        } else if (t.kind != TypeKind::Vector || t.count != 2 || t.elem_type >= mod.types.size() ||
                   mod.type(t.elem_type).kind != TypeKind::Integer || mod.type(t.elem_type).bit_width != 32)
            return false;
    }
    const auto &insts = fn->blocks.front().insts;
    if (insts.empty() || insts.back().kind != InstKind::Ret || !insts.back().operands.empty()) return false;
    const AirInst *copy = nullptr, *call = nullptr, *width = nullptr;
    for (const auto &i : insts) {
        if (i.is_volatile) return false;
        if (i.kind == InstKind::Ret && &i == &insts.back()) continue;
        if (i.kind != InstKind::Call) {
            if (call) return false;
            switch (i.kind) {
            case InstKind::Alloca: case InstKind::Cast: case InstKind::BinOp:
            case InstKind::ExtractElement: case InstKind::Gep: case InstKind::Store: continue;
            default: return false;
            }
        }
        const auto *callee = mod.lookup_function(i.callee_val_id);
        if (!callee || !callee->is_declaration) return false;
        const auto &name = callee->name;
        if (name == "llvm.lifetime.start.p0i8" || name == "llvm.lifetime.end.p0i8" ||
            name == "llvm.lifetime.start.p0" || name == "llvm.lifetime.end.p0") continue;
        if (call) return false;
        if (name == "air.get_simdgroup_size.i32" && !width && i.operands.empty()) width = &i;
        else if ((name == "llvm.memcpy.p0i8.p0i8.i64" || name == "llvm.memcpy.p0.p0.i64") && !copy)
            copy = &i;
        else if (name.find("__tensorops_impl_matmul2d_op_run_") == 0) call = &i;
        else return false;
    }
    if (!copy || !width || !call || call->operands.size() != 8) return false;
    const Matcher match{mod, *fn};
    MppMatmul plan{};
    if (!match.descriptor(*copy, call->operands[0], plan) || !match.wrappers(*call, plan)) return false;
    const auto threads = call->operands[7];
    if (threads == width->value_id) plan.simdgroups = 1;
    else {
        const auto *mul = fn->get_inst(threads);
        if (!mul || mul->kind != InstKind::BinOp || mul->opcode != shl || mul->operands.size() != 2 ||
            mul->operands[0] != width->value_id) return false;
        if (match.integer(mul->operands[1], 2)) plan.simdgroups = 4;
        else if (match.integer(mul->operands[1], 3)) plan.simdgroups = 8;
        else return false;
    }

    struct Signature {
        const char *symbol;
        const char *input;
        const char *output;
        uint8_t tag;
    };
    constexpr Signature signatures[] = {
        {"__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32", "half", "float", 0},
        {"__tensorops_impl_matmul2d_op_run_dv_b16_dv_b16_dv_f32", "bfloat", "float", 1},
        {"__tensorops_impl_matmul2d_op_run_dv_i8_dv_i8_dv_i32", "char", "int", 2},
        {"__tensorops_impl_matmul2d_op_run_dv_ui8_dv_ui8_dv_i32", "uchar", "int", 3},
        {"__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f16", "half", "half", 0},
        {"__tensorops_impl_matmul2d_op_run_dv_b16_dv_b16_dv_b16", "bfloat", "bfloat", 1},
    };
    const auto &symbol = mod.lookup_function(call->callee_val_id)->name;
    for (const auto &sig : signatures) {
        if (symbol != sig.symbol) continue;
        for (unsigned i = 0; i < 3; ++i) {
            const auto &a = entry.inputs[i];
            const char *type = i < 2 ? sig.input : sig.output;
            if (a.kind != AirArgKind::Tensor || a.arg_index != i || !a.has_location_index ||
                a.location_index != i || a.address_space != 1 || a.array_length != 1 ||
                a.type_name != std::string("tensor<") + type + ", dextents<int, 2>>") return false;
        }
        const auto &group = entry.inputs[3];
        if (group.arg_index != 3 || group.kind != AirArgKind::ThreadgroupPosInGrid ||
            group.type_name != "uint2") return false;
        const uint32_t threads_per_group = 32 * plan.simdgroups;
        if ((entry.max_total_threads_per_threadgroup && entry.max_total_threads_per_threadgroup < threads_per_group) ||
            (entry.reqd_workgroup_size[0] && (entry.reqd_workgroup_size[0] != threads_per_group ||
             entry.reqd_workgroup_size[1] != 1 || entry.reqd_workgroup_size[2] != 1))) return false;
        plan.dtype_tag = sig.tag;
        plan.output_fp32 = std::string(sig.output) == "float";
        out = plan;
        return true;
    }
    return false;
}

} // namespace gm::air
