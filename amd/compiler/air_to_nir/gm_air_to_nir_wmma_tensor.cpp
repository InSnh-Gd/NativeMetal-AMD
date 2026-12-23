// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"

#include <charconv>
#include <string_view>

namespace gm::air {

namespace {

bool tensor_text_starts_with(const std::string &s, const char *prefix) {
    return s.rfind(prefix, 0) == 0;
}

bool tensor_text_contains(const std::string &s, const char *sub) {
    return s.find(sub) != std::string::npos;
}

bool parse_tensor_type_name(std::string_view name, GmAirTensorSlotInfo &slot) {
    constexpr std::string_view prefix = "tensor<";
    constexpr std::string_view dims = ", dextents<int, ";
    const size_t pos = name.find(dims);
    if (name.substr(0, prefix.size()) != prefix || pos == name.npos || pos <= prefix.size())
        return false;
    auto element = name.substr(prefix.size(), pos - prefix.size());
    if (element.substr(0, 7) == "device ") element.remove_prefix(7);
    name.remove_prefix(pos + dims.size());
    const auto end = name.data() + name.size();
    auto result = std::from_chars(name.data(), end, slot.rank);
    if (result.ec != std::errc{} || !slot.rank || slot.rank > kGmAirTensorDescMaxRank ||
        std::string_view(result.ptr, end - result.ptr) != ">>")
        return false;

    static constexpr struct {
        std::string_view name;
        GmAirFcBaseType type;
        uint32_t bytes;
    } scalars[] = {
        {"float", GM_AIR_FC_FLOAT, 4}, {"int", GM_AIR_FC_INT32, 4}, {"uint", GM_AIR_FC_UINT32, 4},
        {"half", GM_AIR_FC_HALF, 2}, {"bfloat", GM_AIR_FC_BFLOAT, 2},
        {"short", GM_AIR_FC_INT16, 2}, {"ushort", GM_AIR_FC_UINT16, 2},
        {"char", GM_AIR_FC_INT8, 1}, {"uchar", GM_AIR_FC_UINT8, 1},
        {"long", GM_AIR_FC_INT64, 8}, {"ulong", GM_AIR_FC_UINT64, 8},
    };
    for (const auto &scalar : scalars) {
        if (scalar.name == element) {
            slot.element_type = scalar.type;
            slot.element_bytes = scalar.bytes;
            return true;
        }
    }
    return element == "int4" || element == "uint4" ||
           element == "packed_int4" || element == "packed_uint4";
}

bool is_tensor_descriptor_intrinsic(const std::string &name) {
    return tensor_text_starts_with(name, "air.tensor.") ||
           tensor_text_starts_with(name, "air.tensor_ops.") ||
           tensor_text_starts_with(name, "mpp.tensor_ops.matmul2d") ||
           tensor_text_contains(name, "tensor_ops8matmul2d") ||
           tensor_text_starts_with(name, "air.get_data_pointer_typed_global_tensor");
}

bool is_matmul2d_intrinsic(const std::string &name) {
    return tensor_text_starts_with(name, "air.tensor_ops.") ||
           tensor_text_starts_with(name, "mpp.tensor_ops.matmul2d") ||
           tensor_text_contains(name, "tensor_ops8matmul2d");
}

bool is_local_stack_pointer(const AirFunction &fn, uint32_t val_id, int depth = 0) {
    if (depth > 16) return false;
    const AirInst *inst = fn.get_inst(val_id);
    if (!inst) return false;
    if (inst->kind == InstKind::Alloca) return true;
    if ((inst->kind == InstKind::Gep || inst->kind == InstKind::Cast) && !inst->operands.empty()) {
        return is_local_stack_pointer(fn, inst->operands[0], depth + 1);
    }
    return false;
}

} // namespace

bool classify_entry_tensor_slots(const AirModule &mod,
                                 const AirEntryPointMeta &entry,
                                 std::vector<GmAirTensorSlotInfo> &out,
                                 std::string *out_error) {
    out.clear();
    auto set_error = [&](const std::string &msg) {
        if (out_error) *out_error = msg;
        return false;
    };
    const AirFunction *fn = mod.lookup_function(entry.func_val_id);
    if (!fn || fn->is_declaration) {
        return set_error("entry function body missing: " + entry.func_name);
    }

    std::unordered_set<uint32_t> seen_tensor_slots;
    for (const auto &arg : entry.inputs) {
        if (arg.kind != AirArgKind::Tensor || arg.unused) continue;
        if (arg.location_index_global_val_id != UINT32_MAX ||
            arg.array_length_global_val_id != UINT32_MAX || arg.fc_pred_global_val_id != UINT32_MAX ||
            arg.array_length != 1u)
            return set_error("tensor binding requires one fixed slot");
        if (!arg.has_location_index) {
            return set_error("tensor argument '" + arg.arg_name + "' lacks air.location_index");
        }
        if (arg.location_index >= 31u)
            return set_error("tensor binding exceeds Metal buffer slots 0 through 30");
        for (const auto &buffer : entry.inputs) {
            if (buffer.kind != AirArgKind::Buffer || buffer.unused || buffer.address_space == 3u)
                continue;
            if (!buffer.has_location_index || buffer.location_index_global_val_id != UINT32_MAX ||
                buffer.array_length_global_val_id != UINT32_MAX || !buffer.array_length)
                return set_error("cannot resolve buffer range for tensor binding");
            if (buffer.location_index >= 31u || buffer.array_length > 31u - buffer.location_index)
                return set_error("buffer range exceeds Metal buffer slots 0 through 30");
            if (arg.location_index >= buffer.location_index &&
                arg.location_index - buffer.location_index < buffer.array_length)
                return set_error("tensor overlaps buffer at Metal slot " + std::to_string(arg.location_index));
        }
        if (!seen_tensor_slots.insert(arg.location_index).second) {
            return set_error("duplicate tensor binding at Metal slot " +
                             std::to_string(arg.location_index));
        }
        if (arg.address_space != 0u && arg.address_space != 1u) {
            return set_error("tensor argument '" + arg.arg_name +
                             "' must be in Metal device address space 1");
        }
        if (arg.arg_index >= fn->arg_value_ids.size()) {
            return set_error("tensor argument '" + arg.arg_name +
                             "' arg_index exceeds entry parameters");
        }
        GmAirTensorSlotInfo info{};
        info.metal_index = arg.location_index;
        info.arg_index = arg.arg_index;
        info.arg_value_id = fn->arg_value_ids[arg.arg_index];
        if (!arg.type_name.empty() && !parse_tensor_type_name(arg.type_name, info)) {
            return set_error("tensor argument '" + arg.arg_name +
                             "' has unsupported type metadata '" + arg.type_name + "'");
        }

        std::unordered_set<uint32_t> aliases;
        aliases.insert(info.arg_value_id);
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto &bb : fn->blocks) {
                for (const auto &inst : bb.insts) {
                    if (inst.kind != InstKind::Cast || inst.value_id == 0 ||
                        inst.operands.empty() || !aliases.count(inst.operands[0]))
                        continue;
                    if (inst.opcode != 11u && inst.opcode != 12u) continue;
                    if (aliases.insert(inst.value_id).second) changed = true;
                }
            }
        }

        bool descriptor_use = false;
        bool data_va_use = false;
        bool escape = false;
        auto is_alias = [&](uint32_t vid) { return aliases.count(vid) != 0; };
        for (const auto &bb : fn->blocks) {
            for (const auto &inst : bb.insts) {
                if (inst.kind == InstKind::Cast && aliases.count(inst.value_id) &&
                    (inst.opcode == 11u || inst.opcode == 12u)) {
                    continue;
                }
                if (inst.kind == InstKind::Call) {
                    const AirFunction *callee = mod.lookup_function(inst.callee_val_id);
                    const std::string callee_name = callee ? callee->name : std::string();
                    if (is_tensor_descriptor_intrinsic(callee_name)) {
                        const size_t desc_count = is_matmul2d_intrinsic(callee_name) ? 3u : 1u;
                        for (size_t i = 0; i < inst.operands.size(); ++i) {
                            if (!is_alias(inst.operands[i])) continue;
                            if (i < desc_count) descriptor_use = true;
                            else escape = true;
                        }
                    } else if (tensor_text_starts_with(callee_name, "llvm.lifetime.") ||
                               tensor_text_starts_with(callee_name, "llvm.dbg.") ||
                               tensor_text_starts_with(callee_name, "llvm.assume")) {
                        // Lifetime/debug/noalias metadata does not consume tensor contents.
                    } else {
                        for (uint32_t op : inst.operands) {
                            if (is_alias(op)) escape = true;
                        }
                    }
                    continue;
                }
                if (inst.kind == InstKind::Load) {
                    if (!inst.operands.empty() && is_alias(inst.operands[0])) escape = true;
                    for (size_t i = 1; i < inst.operands.size(); ++i) {
                        if (is_alias(inst.operands[i])) escape = true;
                    }
                    continue;
                }
                if (inst.kind == InstKind::Store) {
                    if (!inst.operands.empty() && is_alias(inst.operands[0])) escape = true;
                    if (inst.operands.size() > 1u && is_alias(inst.operands[1])) {
                        if (!inst.operands.empty() && is_local_stack_pointer(*fn, inst.operands[0]))
                            data_va_use = true;
                        else
                            escape = true;
                    }
                    for (size_t i = 2; i < inst.operands.size(); ++i) {
                        if (is_alias(inst.operands[i])) escape = true;
                    }
                    continue;
                }
                if (inst.kind == InstKind::Gep) {
                    if (!inst.operands.empty() && is_alias(inst.operands[0])) escape = true;
                    continue;
                }
                if (inst.kind == InstKind::Phi) {
                    for (const auto &incoming : inst.phi) {
                        if (is_alias(incoming.val_id)) escape = true;
                    }
                    continue;
                }
                for (uint32_t op : inst.operands) {
                    if (is_alias(op)) escape = true;
                }
            }
        }

        if (escape) {
            return set_error("tensor argument '" + arg.arg_name + "' (slot " +
                             std::to_string(info.metal_index) +
                             ") escapes or is used in an unsupported way");
        }
        if (descriptor_use && data_va_use) {
            return set_error("tensor argument '" + arg.arg_name + "' (slot " +
                             std::to_string(info.metal_index) +
                             ") is used as both data VA and 272-byte descriptor");
        }
        if (descriptor_use) {
            info.kind = GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272;
        } else if (data_va_use) {
            info.kind = GM_AIR_TENSOR_SLOT_DATA_VA;
        } else {
            info.kind = GM_AIR_TENSOR_SLOT_UNKNOWN;
        }
        out.push_back(info);
    }
    return true;
}

bool gm_air_tensor_element_byte_offset(uint32_t rank,
                                       const uint64_t *native_extents,
                                       const uint64_t *native_byte_strides,
                                       const int32_t *metal_coords,
                                       uint64_t &out_byte_offset) {
    out_byte_offset = 0u;
    if (rank == 0u || rank > 16u || !native_extents || !native_byte_strides || !metal_coords)
        return false;
    uint64_t offset = 0u;
    for (uint32_t d = 0; d < rank; ++d) {
        if (metal_coords[d] < 0) return false;
        const uint32_t axis = gm_air_tensor_native_axis(rank, d);
        const uint64_t coord = static_cast<uint64_t>(metal_coords[d]);
        if (coord >= native_extents[axis]) return false;
        const uint64_t stride = native_byte_strides[axis];
        if (stride != 0u && coord > ~uint64_t(0) / stride) return false;
        const uint64_t term = coord * stride;
        if (offset > ~uint64_t(0) - term) return false;
        offset += term;
    }
    out_byte_offset = offset;
    return true;
}

#ifdef GM_AIR_HAS_MESA
namespace detail {

bool AirToNirLowerer::lower_wmma_or_tensor_intrinsic(
    const std::string &name,
    const std::string &op,
    const AirInst &inst,
    const std::vector<AirVal> &args,
    AirVal &out,
    bool &handled) {
    handled = false;
    auto require_tensor_descriptor = [&](const PointerRef &p, const std::string &what) -> bool {
        if (p.kind == PtrKind::LocalAlloca) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "UNSUPPORTED(tensor: " + what +
                            " local tensor wrapper is not a 272-byte GPU descriptor)");
        }
        if (p.kind != PtrKind::DeviceBuffer) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "UNSUPPORTED(tensor: " + what + " requires a descriptor buffer slot)");
        }
        const GmAirTensorSlotInfo *slot = find_tensor_slot(p.metal_index);
        if (!slot || slot->kind != GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "UNSUPPORTED(tensor: " + what + " slot " +
                            std::to_string(p.metal_index) +
                            " is bound as data VA, not a 272-byte GPU descriptor)");
        }
        return true;
    };
        // Production bounds-safe AIR simdgroup_matrix_8x8_* -> GFX12 Wave32 16x16x16 WMMA lowering.
        // Uses subgroup-isolated 16x16 LDS quadrant-0 staging so 8x8 loads/stores NEVER access
        // out-of-bounds elements past rows/cols [0..7], supporting device & threadgroup pointers,
        // transpose, origin offsets, init_filled, init_diagonal, multiply, and multiply_accumulate
        // across FP16, BF16, FP32, INT8, and UINT8.
        if (starts_with(op, "air.simdgroup_matrix_8x8_")) {
            handled = true;
            meta_.uses_subgroups = true;
            meta_.requires_simdgroup_32 = true;
            meta_.uses_shared_mem = true;
            b_.shader->info.min_subgroup_size = 32;
            b_.shader->info.max_subgroup_size = 32;
            b_.shader->info.api_subgroup_size = 32;
            b_.shader->info.cs.has_cooperative_matrix = true;

            auto ensure_cmat8_lds_slot_off = [&]() -> nir_def * {
                if (cmat8_lds_base_ == UINT32_MAX) {
                    const uint32_t aligned = (b_.shader->info.shared_size + 63u) & ~63u;
                    cmat8_lds_base_ = aligned;
                    /* Reserve up to 8 Wave32 subgroups x 16x16 x 4B = 8 KiB (256 threads/WG). */
                    b_.shader->info.shared_size = aligned + 8192u;
                    emit_cmat8_zero_staging_slot(true);
                }
                nir_def *sg_id = nir_iand_imm(&b_, nir_load_subgroup_id(&b_), 7u);
                return nir_iadd_imm(&b_, nir_ishl_imm(&b_, sg_id, 10u), static_cast<int>(cmat8_lds_base_));
            };

            auto emit_subgroup_shared_barrier = [&]() {
                struct _nir_barrier_indices bi{};
                bi.execution_scope = SCOPE_SUBGROUP;
                bi.memory_scope = SCOPE_SUBGROUP;
                bi.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
                bi.memory_modes = nir_var_mem_shared;
                _nir_build_barrier(&b_, bi);
            };

            auto parse_cmat_elem = [](const std::string &sym, const char *prefix, bool &out_signed) -> enum glsl_base_type {
                out_signed = false;
                const size_t plen = std::strlen(prefix);
                if (sym.size() <= plen) return GLSL_TYPE_ERROR;
                const std::string rest = sym.substr(plen);
                if (starts_with(rest, "v64bf16") || starts_with(rest, "bf16")) return GLSL_TYPE_BFLOAT16;
                if (starts_with(rest, "v64f16") || starts_with(rest, "f16")) return GLSL_TYPE_FLOAT16;
                if (starts_with(rest, "v64f32") || starts_with(rest, "f32")) return GLSL_TYPE_FLOAT;
                if (starts_with(rest, "v64i8") || starts_with(rest, "v64s8") ||
                    starts_with(rest, "i8") || starts_with(rest, "s8")) { out_signed = true; return GLSL_TYPE_INT8; }
                if (starts_with(rest, "v64u8") || starts_with(rest, "u8")) return GLSL_TYPE_UINT8;
                if (starts_with(rest, "v64i32") || starts_with(rest, "v64s32") ||
                    starts_with(rest, "i32") || starts_with(rest, "s32")) { out_signed = true; return GLSL_TYPE_INT; }
                if (starts_with(rest, "v64u32") || starts_with(rest, "u32")) return GLSL_TYPE_UINT;
                return GLSL_TYPE_ERROR;
            };

            auto cmat_elem_bytes = [](enum glsl_base_type e) -> unsigned {
                switch (e) {
                    case GLSL_TYPE_INT8:
                    case GLSL_TYPE_UINT8: return 1u;
                    case GLSL_TYPE_FLOAT16:
                    case GLSL_TYPE_BFLOAT16: return 2u;
                    default: return 4u;
                }
            };

            auto make_cmat_var = [&](enum glsl_base_type elem, enum glsl_cmat_use use,
                                     const char *label) -> nir_variable * {
                struct glsl_cmat_description desc{};
                desc.element_type = elem;
                desc.scope = SCOPE_SUBGROUP;
                desc.rows = 16;
                desc.cols = 16;
                desc.use = use;
                return nir_local_variable_create(b_.impl, glsl_cmat_type(&desc), label);
            };

            auto emit_zero_staging_16x16 = [&](nir_def *lds_base, unsigned elem_bytes) {
                nir_def *lane = nir_load_subgroup_invocation(&b_);
                const unsigned row_bytes = 16u * elem_bytes;
                const unsigned total_u32 = (16u * row_bytes) / 4u;
                const unsigned iters = (total_u32 + 31u) / 32u;
                for (unsigned k = 0; k < iters; ++k) {
                    nir_def *widx = nir_iadd_imm(&b_, lane, static_cast<int>(k * 32u));
                    nir_def *boff = nir_iadd(&b_, lds_base, nir_ishl_imm(&b_, widx, 2u));
                    nir_store_shared(&b_, nir_imm_int(&b_, 0), boff, .write_mask = 1, .align_mul = 4);
                }
            };

            auto emit_quad0_load_to_cmat = [&](const AirVal &v, enum glsl_cmat_use use) -> nir_variable * {
                return materialize_cmat8_quad0_load(v, use);
            };

            if ((starts_with(op, "air.simdgroup_matrix_8x8_init_filled.") ||
                 starts_with(op, "air.simdgroup_matrix_8x8_init_diagonal.") ||
                 starts_with(op, "air.simdgroup_matrix_8x8_init_diag.")) &&
                args.size() >= 1 && args[0].ssa) {
                const bool is_diag = starts_with(op, "air.simdgroup_matrix_8x8_init_diagonal.") ||
                                     starts_with(op, "air.simdgroup_matrix_8x8_init_diag.");
                const char *pfx = starts_with(op, "air.simdgroup_matrix_8x8_init_diagonal.")
                                      ? "air.simdgroup_matrix_8x8_init_diagonal."
                                      : (starts_with(op, "air.simdgroup_matrix_8x8_init_diag.")
                                             ? "air.simdgroup_matrix_8x8_init_diag."
                                             : "air.simdgroup_matrix_8x8_init_filled.");
                bool is_signed = false;
                enum glsl_base_type elem = parse_cmat_elem(op, pfx, is_signed);
                if (elem == GLSL_TYPE_ERROR)
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");
                const unsigned eb = cmat_elem_bytes(elem);
                nir_def *fill = args[0].ssa;
                if (elem == GLSL_TYPE_FLOAT16 && fill->bit_size == 32) fill = nir_f2f16(&b_, fill);
                else if (elem == GLSL_TYPE_BFLOAT16 && fill->bit_size == 32) fill = air_to_nir_f32_to_bfloat_rte(&b_, fill);
                else if (elem == GLSL_TYPE_FLOAT && fill->bit_size == 16)
                    fill = is_bfloat_type(args[0].type_id) ? nir_bf2f(&b_, fill) : nir_f2f32(&b_, fill);
                else if ((elem == GLSL_TYPE_INT8 || elem == GLSL_TYPE_UINT8) && fill->bit_size != 8)
                    fill = nir_u2u8(&b_, fill);

                nir_variable *var = make_cmat_var(elem, GLSL_CMAT_USE_ACCUMULATOR, "air_cmat8_init");
                nir_deref_instr *deref = nir_build_deref_var(&b_, var);
                bool fill_is_zero = false;
                uint64_t cz = 0;
                if (!is_diag && eval_const_u64(fill, cz) && cz == 0ull)
                    fill_is_zero = true;

                if (fill_is_zero) {
                    nir_cmat_construct(&b_, &deref->def, fill);
                } else {
                    nir_def *lds_base = ensure_cmat8_lds_slot_off();
                    emit_zero_staging_16x16(lds_base, eb);
                    nir_def *lane = nir_load_subgroup_invocation(&b_);
                    nir_def *zero_v = nir_imm_zero(&b_, 1, eb * 8u);
                    for (unsigned iter = 0; iter < 2u; ++iter) {
                        nir_def *idx = nir_iadd_imm(&b_, lane, static_cast<int>(iter * 32u));
                        nir_def *row = nir_ushr_imm(&b_, idx, 3u);
                        nir_def *col = nir_iand_imm(&b_, idx, 7u);
                        nir_def *v = is_diag ? nir_bcsel(&b_, nir_ieq(&b_, row, col), fill, zero_v) : fill;
                        nir_def *dst_elem = nir_iadd(&b_, nir_ishl_imm(&b_, row, 4u), col);
                        nir_def *dst_off = nir_iadd(&b_, lds_base, nir_imul_imm(&b_, dst_elem, static_cast<int>(eb)));
                        nir_store_shared(&b_, v, dst_off, .write_mask = 1, .align_mul = eb);
                    }
                    emit_subgroup_shared_barrier();
                    nir_deref_instr *src_ptr = nir_build_deref_cast(
                        &b_, lds_base, nir_var_mem_shared, glsl_scalar_type(elem), eb);
                    nir_cmat_load(&b_, &deref->def, &src_ptr->def, nir_imm_int(&b_, 16),
                                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    emit_subgroup_shared_barrier();
                    if (eb != 2u) {
                        /* Restore zeroed padding invariant for subsequent eb==2 fast loads. */
                        emit_cmat8_zero_staging_slot(false);
                    }
                }
                out.is_cmat = true;
                out.cmat_var = var;
                out.cmat_elem = elem;
                out.cmat_use = GLSL_CMAT_USE_ACCUMULATOR;
                out.cmat_is_signed = is_signed;
                return true;
            }

            if (starts_with(op, "air.simdgroup_matrix_8x8_load.") && args.size() >= 3 && args[0].is_ptr) {
                bool is_signed = false;
                enum glsl_base_type elem = parse_cmat_elem(op, "air.simdgroup_matrix_8x8_load.", is_signed);
                if (elem == GLSL_TYPE_ERROR)
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");
                const bool apple_vec2_abi =
                    (args.size() >= 4 && args[3].ssa && args[3].ssa->num_components >= 2);
                nir_def *stride = nir_imm_int(&b_, 8);
                nir_def *col_stride = nullptr;
                bool transpose = false;
                nir_def *ox = nullptr, *oy = nullptr;
                if (apple_vec2_abi) {
                    /* Real Apple AIR: (ptr, bounds <2xi64>, strides <2xi64>={col,row}, origin <2xi64>). */
                    if (args[2].ssa) {
                        col_stride = as_u32(nir_channel(&b_, args[2].ssa, 0));
                        stride = (args[2].ssa->num_components >= 2)
                                     ? as_u32(nir_channel(&b_, args[2].ssa, 1))
                                     : as_u32(args[2].ssa);
                    }
                    ox = as_u32(nir_channel(&b_, args[3].ssa, 0));
                    oy = as_u32(nir_channel(&b_, args[3].ssa, 1));
                } else {
                    if (args[2].ssa) {
                        nir_def *s1 = (args[2].ssa->num_components >= 2)
                                          ? nir_channel(&b_, args[2].ssa, 1)
                                          : args[2].ssa;
                        stride = (s1->bit_size == 32) ? s1 : nir_u2u32(&b_, s1);
                    }
                    if (args.size() >= 4 && args[3].ssa) {
                        bool tb = false;
                        if (eval_const_bool(args[3].ssa, tb))
                            transpose = tb;
                    }
                    if (args.size() >= 2 && args[1].ssa) {
                        if (args[1].ssa->num_components >= 2) {
                            ox = as_u32(nir_channel(&b_, args[1].ssa, 0));
                            oy = as_u32(nir_channel(&b_, args[1].ssa, 1));
                        } else {
                            ox = as_u32(args[1].ssa);
                            oy = nir_imm_int(&b_, 0);
                        }
                    }
                }
                out.is_cmat = true;
                out.cmat_deferred_load = true;
                out.cmat_transpose = transpose;
                out.cmat_is_signed = is_signed;
                out.ptr = args[0].ptr;
                out.cmat_elem = elem;
                out.cmat_load_stride = stride;
                out.cmat_load_col_stride = col_stride;
                out.cmat_origin_x = ox;
                out.cmat_origin_y = oy;
                return true;
            }

            if ((starts_with(op, "air.simdgroup_matrix_8x8_multiply_accumulate.") ||
                 starts_with(op, "air.simdgroup_matrix_8x8_multiply.")) &&
                args.size() >= 2 && args[0].is_cmat && args[1].is_cmat) {
                const bool has_acc = starts_with(op, "air.simdgroup_matrix_8x8_multiply_accumulate.");
                bool acc_is_zero_const = false;
                if (has_acc && args.size() >= 3 && !args[2].is_cmat) {
                    auto is_zero_acc = [](auto &self, const AirVal &v) -> bool {
                        if (v.is_ptr) return false;
                        if (v.is_agg) {
                            for (const auto &ch : v.agg) {
                                if (!self(self, ch)) return false;
                            }
                            return true;
                        }
                        if (!v.ssa) return true;
                        for (unsigned c = 0; c < v.ssa->num_components; ++c) {
                            uint64_t cv = 0;
                            if (!eval_const_u64(v.ssa, cv, c) || cv != 0ull) return false;
                        }
                        return true;
                    };
                    acc_is_zero_const = is_zero_acc(is_zero_acc, args[2]);
                }
                if (has_acc && (args.size() < 3 || (!args[2].is_cmat && !acc_is_zero_const)))
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");
                nir_variable *va_mat = emit_quad0_load_to_cmat(args[0], GLSL_CMAT_USE_A);
                nir_variable *vb_mat = emit_quad0_load_to_cmat(args[1], GLSL_CMAT_USE_B);
                bool is_signed = false;
                const char *pfx = has_acc ? "air.simdgroup_matrix_8x8_multiply_accumulate."
                                          : "air.simdgroup_matrix_8x8_multiply.";
                enum glsl_base_type acc_elem = parse_cmat_elem(op, pfx, is_signed);
                if (acc_elem == GLSL_TYPE_ERROR)
                    acc_elem = (has_acc && args[2].is_cmat) ? args[2].cmat_elem : GLSL_TYPE_FLOAT;

                nir_variable *vc_mat = nullptr;
                if (has_acc && args[2].is_cmat) {
                    vc_mat = emit_quad0_load_to_cmat(args[2], GLSL_CMAT_USE_ACCUMULATOR);
                } else {
                    vc_mat = make_cmat_var(acc_elem, GLSL_CMAT_USE_ACCUMULATOR, "air_cmat8_zero_acc");
                    nir_deref_instr *dz = nir_build_deref_var(&b_, vc_mat);
                    nir_cmat_construct(&b_, &dz->def, nir_imm_zero(&b_, 1, cmat_elem_bytes(acc_elem) * 8u));
                }
                if (!va_mat || !vb_mat || !vc_mat)
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");

                nir_variable *vd_mat = make_cmat_var(acc_elem, GLSL_CMAT_USE_ACCUMULATOR, "air_cmat8_res");
                nir_deref_instr *da = nir_build_deref_var(&b_, va_mat);
                nir_deref_instr *db = nir_build_deref_var(&b_, vb_mat);
                nir_deref_instr *dc = nir_build_deref_var(&b_, vc_mat);
                nir_deref_instr *dd = nir_build_deref_var(&b_, vd_mat);
                unsigned signed_mask = 0u;
                if (args[0].cmat_is_signed || args[0].cmat_elem == GLSL_TYPE_INT8) signed_mask |= NIR_CMAT_A_SIGNED;
                if (args[1].cmat_is_signed || args[1].cmat_elem == GLSL_TYPE_INT8) signed_mask |= NIR_CMAT_B_SIGNED;
                if (is_signed || acc_elem == GLSL_TYPE_INT) signed_mask |= (NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED);
                nir_cmat_muladd(&b_, &dd->def, &da->def, &db->def, &dc->def,
                                .saturate = false,
                                .cmat_signed_mask = static_cast<nir_cmat_signed>(signed_mask));
                out.is_cmat = true;
                out.cmat_var = vd_mat;
                out.cmat_elem = acc_elem;
                out.cmat_use = GLSL_CMAT_USE_ACCUMULATOR;
                out.cmat_is_signed = is_signed;
                return true;
            }

            if (starts_with(op, "air.simdgroup_matrix_8x8_store.") && args.size() >= 4 &&
                args[0].is_cmat && args[1].is_ptr) {
                nir_variable *vd_mat = emit_quad0_load_to_cmat(args[0], GLSL_CMAT_USE_ACCUMULATOR);
                if (!vd_mat)
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");
                const bool is_tg = (args[1].ptr.kind == PtrKind::ThreadgroupBuffer);
                nir_def *base_va = is_tg ? nullptr : materialize_buffer_va(args[1].ptr);
                nir_def *tg_base = is_tg ? (args[1].ptr.byte_offset ? as_u32(args[1].ptr.byte_offset) : nir_imm_int(&b_, 0)) : nullptr;
                if (!is_tg && !base_va)
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");

                const bool apple_vec2_abi =
                    (args.size() >= 5 && args[4].ssa && args[4].ssa->num_components >= 2);
                nir_def *stride = nir_imm_int(&b_, 8);
                nir_def *col_stride = nullptr;
                bool transpose = false;
                nir_def *ox = nir_imm_int(&b_, 0), *oy = nir_imm_int(&b_, 0);
                if (apple_vec2_abi) {
                    /* Real Apple AIR: (cmat, ptr, bounds <2xi64>, strides <2xi64>={col,row}, origin <2xi64>). */
                    if (args[3].ssa) {
                        col_stride = as_u32(nir_channel(&b_, args[3].ssa, 0));
                        stride = (args[3].ssa->num_components >= 2)
                                     ? as_u32(nir_channel(&b_, args[3].ssa, 1))
                                     : as_u32(args[3].ssa);
                    }
                    ox = as_u32(nir_channel(&b_, args[4].ssa, 0));
                    oy = as_u32(nir_channel(&b_, args[4].ssa, 1));
                } else {
                    if (args[3].ssa) {
                        nir_def *s1 = (args[3].ssa->num_components >= 2)
                                          ? nir_channel(&b_, args[3].ssa, 1)
                                          : args[3].ssa;
                        stride = (s1->bit_size == 32) ? s1 : nir_u2u32(&b_, s1);
                    }
                    if (args.size() >= 5 && args[4].ssa) {
                        bool tb = false;
                        if (eval_const_bool(args[4].ssa, tb))
                            transpose = tb;
                    }
                    if (args[2].ssa) {
                        if (args[2].ssa->num_components >= 2) {
                            ox = as_u32(nir_channel(&b_, args[2].ssa, 0));
                            oy = as_u32(nir_channel(&b_, args[2].ssa, 1));
                        } else {
                            ox = as_u32(args[2].ssa);
                        }
                    }
                }
                uint64_t cs_const = 0;
                const bool mul_col_stride =
                    (col_stride != nullptr) && !(eval_const_u64(col_stride, cs_const) && cs_const == 1ull);

                const unsigned eb = cmat_elem_bytes(args[0].cmat_elem);
                const unsigned ebits = eb * 8u;
                nir_def *lds_base = ensure_cmat8_lds_slot_off();
                nir_deref_instr *dd = nir_build_deref_var(&b_, vd_mat);
                nir_deref_instr *dst_lds = nir_build_deref_cast(
                    &b_, lds_base, nir_var_mem_shared, glsl_scalar_type(args[0].cmat_elem), eb);
                nir_cmat_store(&b_, &dst_lds->def, &dd->def, nir_imm_int(&b_, 16),
                               .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                emit_subgroup_shared_barrier();

                nir_def *lane = nir_load_subgroup_invocation(&b_);
                for (unsigned iter = 0; iter < 2u; ++iter) {
                    nir_def *idx = nir_iadd_imm(&b_, lane, static_cast<int>(iter * 32u));
                    nir_def *row = nir_ushr_imm(&b_, idx, 3u);
                    nir_def *col = nir_iand_imm(&b_, idx, 7u);
                    nir_def *src_elem = nir_iadd(&b_, nir_ishl_imm(&b_, row, 4u), col);
                    nir_def *src_off = nir_iadd(&b_, lds_base, nir_imul_imm(&b_, src_elem, static_cast<int>(eb)));
                    nir_def *val = nir_load_shared(&b_, 1, ebits, src_off, .align_mul = eb);
                    nir_def *dst_r = transpose ? col : row;
                    nir_def *dst_c = transpose ? row : col;
                    nir_def *col_term = nir_iadd(&b_, ox, dst_c);
                    if (mul_col_stride) {
                        col_term = nir_imul(&b_, col_term, col_stride);
                    }
                    nir_def *elem_off = nir_iadd(&b_, nir_imul(&b_, nir_iadd(&b_, oy, dst_r), stride),
                                                 col_term);
                    nir_def *byte_off = nir_imul_imm(&b_, elem_off, static_cast<int>(eb));
                    if (is_tg) {
                        nir_store_shared(&b_, val, nir_iadd(&b_, tg_base, byte_off), .write_mask = 1, .align_mul = eb);
                    } else {
                        nir_def *addr = nir_iadd(&b_, base_va, nir_u2u64(&b_, byte_off));
                        nir_store_global(&b_, val, addr, .write_mask = 1, .align_mul = eb);
                    }
                }
                emit_subgroup_shared_barrier();
                /* Restore zeroed padding quadrants in case a subsequent simdgroup_load runs. */
                emit_cmat8_zero_staging_slot(false);
                return true;
            }

            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");
        }

        // Metal simdgroup_event & cooperative simdgroup_async_copy_2d:
        // Lowered synchronously via a real 32-lane cooperative 2D tile copy +
        // subgroup memory/execution barrier, preserving real null/non-null event state.
        if (op == "air.get_null_simdgroup_event") {
            handled = true;
            meta_.uses_subgroups = true;
            out.is_ptr = true;
            out.ptr.kind = PtrKind::PredicatedOff;
            out.ptr.is_null_tex = true;
            out.ptr.null_tex_cond = nir_imm_bool(&b_, true);
            return true;
        }
        if (op == "air.is_null_simdgroup_event") {
            handled = true;
            meta_.uses_subgroups = true;
            if (args.empty() || !args[0].is_ptr) {
                return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing event pointer");
            }
            out.ssa = eval_ptr_null_flag_rec(args[0].ptr);
            return true;
        }
        if (op == "air.wait_simdgroup_events") {
            handled = true;
            meta_.uses_subgroups = true;
            struct _nir_barrier_indices bi{};
            bi.execution_scope = SCOPE_SUBGROUP;
            bi.memory_scope = SCOPE_SUBGROUP;
            bi.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
            bi.memory_modes = static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_global);
            _nir_build_barrier(&b_, bi);
            return true;
        }
        if (starts_with(op, "air.simdgroup_async_copy_2d")) {
            handled = true;
            meta_.uses_subgroups = true;
            meta_.requires_simdgroup_32 = true;
            if (args.size() < 12 || !args[2].is_ptr || !args[6].is_ptr ||
                !args[0].ssa || !args[3].ssa || !args[5].ssa ||
                !args[7].ssa || !args[9].ssa || !args[10].ssa || !args[11].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(simdgroup_async_copy_2d: invalid operands in " + name + ")");
            }
            uint64_t eb64 = 0u;
            if (!eval_const_u64(args[0].ssa, eb64) ||
                !(eb64 == 1u || eb64 == 2u || eb64 == 4u || eb64 == 8u || eb64 == 16u)) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(simdgroup_async_copy_2d: unsupported elem_size in " + name + ")");
            }
            const unsigned eb = static_cast<unsigned>(eb64);
            const unsigned nc = (eb >= 8u) ? (eb / 4u) : 1u;
            const unsigned bs = (eb >= 4u) ? 32u : (eb * 8u);
            const unsigned wmask = (1u << nc) - 1u;

            const PointerRef &dst_ptr = args[2].ptr;
            const PointerRef &src_ptr = args[6].ptr;
            const bool dst_tg = (dst_ptr.kind == PtrKind::ThreadgroupBuffer);
            const bool src_tg = (src_ptr.kind == PtrKind::ThreadgroupBuffer);
            nir_def *dst_tg_base = dst_tg
                ? threadgroup_offset(dst_ptr, dst_ptr.byte_offset ? as_u32(dst_ptr.byte_offset) : nir_imm_int(&b_, 0))
                : nullptr;
            nir_def *src_tg_base = src_tg
                ? threadgroup_offset(src_ptr, src_ptr.byte_offset ? as_u32(src_ptr.byte_offset) : nir_imm_int(&b_, 0))
                : nullptr;
            nir_def *dst_va = dst_tg ? nullptr : materialize_buffer_va(dst_ptr);
            nir_def *src_va = src_tg ? nullptr : materialize_buffer_va(src_ptr);
            if ((!dst_tg && !dst_va) || (!src_tg && !src_va)) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(simdgroup_async_copy_2d: non-global/non-threadgroup pointer in " + name + ")");
            }
            if (dst_tg || src_tg) meta_.uses_shared_mem = true;

            nir_def *dst_stride = as_u32(args[3].ssa);
            nir_def *dst_cols = as_u32(args[5].ssa->num_components >= 1 ? nir_channel(&b_, args[5].ssa, 0) : args[5].ssa);
            nir_def *dst_rows = as_u32(args[5].ssa->num_components >= 2 ? nir_channel(&b_, args[5].ssa, 1) : nir_imm_int(&b_, 1));
            nir_def *src_stride = as_u32(args[7].ssa);
            nir_def *src_cols = as_u32(args[9].ssa->num_components >= 1 ? nir_channel(&b_, args[9].ssa, 0) : args[9].ssa);
            nir_def *src_rows = as_u32(args[9].ssa->num_components >= 2 ? nir_channel(&b_, args[9].ssa, 1) : nir_imm_int(&b_, 1));
            nir_def *ox = as_u32(args[10].ssa->num_components >= 1 ? nir_channel(&b_, args[10].ssa, 0) : args[10].ssa);
            nir_def *oy = as_u32(args[10].ssa->num_components >= 2 ? nir_channel(&b_, args[10].ssa, 1) : nir_imm_int(&b_, 0));
            nir_def *clamp_edge = nir_ine_imm(&b_, as_u32(args[11].ssa), 0);

            nir_def *total = nir_imul(&b_, dst_cols, dst_rows);
            nir_def *lane = nir_load_subgroup_invocation(&b_);
            nir_def *valid_dims = nir_iand(&b_, nir_ugt_imm(&b_, dst_cols, 0), nir_ugt_imm(&b_, total, 0));
            nir_if *if_dims = nir_push_if(&b_, valid_dims);
            {
                nir_variable *idx_var = create_temp_var(glsl_uint_type(), "sg_ac2d_idx");
                nir_store_var(&b_, idx_var, lane, 1);
                nir_push_loop(&b_);
                {
                    nir_def *idx = nir_load_var(&b_, idx_var);
                    nir_push_if(&b_, nir_uge(&b_, idx, total));
                    nir_jump(&b_, nir_jump_break);
                    nir_pop_if(&b_, nullptr);

                    nir_def *r = nir_udiv(&b_, idx, dst_cols);
                    nir_def *c = nir_umod(&b_, idx, dst_cols);
                    nir_def *src_nonempty = nir_iand(&b_, nir_ugt_imm(&b_, src_rows, 0),
                                                     nir_ugt_imm(&b_, src_cols, 0));
                    nir_def *in_src = nir_iand(&b_, nir_ult(&b_, r, src_rows), nir_ult(&b_, c, src_cols));
                    nir_def *do_load = nir_iand(&b_, src_nonempty, nir_ior(&b_, in_src, clamp_edge));

                    nir_def *rr = nir_bcsel(&b_, in_src, r,
                                            nir_umin(&b_, r, nir_iadd_imm(&b_, src_rows, -1)));
                    nir_def *cc = nir_bcsel(&b_, in_src, c,
                                            nir_umin(&b_, c, nir_iadd_imm(&b_, src_cols, -1)));
                    nir_def *src_elem = nir_iadd(&b_, nir_imul(&b_, nir_iadd(&b_, oy, rr), src_stride),
                                                 nir_iadd(&b_, ox, cc));
                    nir_def *src_off = nir_imul_imm(&b_, src_elem, static_cast<int>(eb));

                    nir_def *zero_v = nir_imm_zero(&b_, nc, bs);
                    nir_if *if_ld = nir_push_if(&b_, do_load);
                    nir_def *loaded = src_tg
                        ? nir_load_shared(&b_, nc, bs, nir_iadd(&b_, src_tg_base, src_off), .align_mul = eb)
                        : nir_load_global(&b_, nc, bs, nir_iadd(&b_, src_va, nir_u2u64(&b_, src_off)),
                                          .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                          .align_mul = eb);
                    nir_pop_if(&b_, if_ld);
                    nir_def *val = nir_if_phi(&b_, loaded, zero_v);

                    nir_def *dst_elem = nir_iadd(&b_, nir_imul(&b_, r, dst_stride), c);
                    nir_def *dst_off = nir_imul_imm(&b_, dst_elem, static_cast<int>(eb));
                    if (dst_tg) {
                        nir_store_shared(&b_, val, nir_iadd(&b_, dst_tg_base, dst_off),
                                         .write_mask = wmask, .align_mul = eb);
                    } else {
                        nir_store_global(&b_, val, nir_iadd(&b_, dst_va, nir_u2u64(&b_, dst_off)),
                                         .write_mask = wmask, .align_mul = eb);
                    }
                    nir_store_var(&b_, idx_var, nir_iadd_imm(&b_, idx, 32), 1);
                }
                nir_pop_loop(&b_, nullptr);
            }
            nir_pop_if(&b_, if_dims);

            struct _nir_barrier_indices bi{};
            bi.execution_scope = SCOPE_SUBGROUP;
            bi.memory_scope = SCOPE_SUBGROUP;
            bi.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
            bi.memory_modes = static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_global);
            _nir_build_barrier(&b_, bi);

            out.is_ptr = true;
            out.ptr.kind = PtrKind::PredicatedOff;
            out.ptr.is_null_tex = false;
            out.ptr.null_tex_cond = nir_imm_bool(&b_, false);
            return true;
        }

        // Native AIR strided tensor element address:
        // @air.get_data_pointer_typed_global_tensor.s.i32.global(tensor_desc, rank, coords, slice)
        // The descriptor stores native row-major axes (reversed vs Metal's innermost-first coords),
        // so Metal coord[d] uses extents/byte_strides[rank - 1 - d]. The returned global-AS pointer
        // carries a bounds/rank/type guard so subsequent loads return zero and stores are dropped OOB.
        // The final i8 slice flag is validated as 0/1; both forms address the element at the supplied
        // coordinates (multi-element slice views are not represented by this pointer intrinsic).
        if (name == "air.get_data_pointer_typed_global_tensor.s.i32.global") {
            handled = true;
            if (args.size() != 4 || !args[0].is_ptr || !args[2].is_ptr)
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
            if (!require_tensor_descriptor(args[0].ptr, name)) return false;

            auto const_operand = [&](size_t idx, uint64_t &out_val) -> bool {
                if (idx >= inst.operands.size()) return false;
                if (const AirConstant *c = cur_mod_->lookup_constant(cur_fn_, inst.operands[idx]);
                    c && c->kind == ValueKind::ConstInt) {
                    out_val = c->int_val;
                    return true;
                }
                if (idx < args.size() && args[idx].ssa) {
                    return eval_const_u64(args[idx].ssa, out_val);
                }
                return false;
            };
            uint64_t rank_u64 = 0u, slice_u64 = 0u;
            if (!const_operand(1u, rank_u64) || rank_u64 < 1u || rank_u64 > 16u)
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(tensor: " + name + " rank)");
            if (!const_operand(3u, slice_u64) || slice_u64 > 1u)
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(tensor: " + name + " slice mode)");
            const uint32_t rank = static_cast<uint32_t>(rank_u64);

            const auto *slot = find_tensor_slot(args[0].ptr.metal_index);
            if (!slot || slot->rank != rank)
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(tensor: " + name + " rank mismatch)");
            if (!slot->element_bytes)
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(tensor: " + name + " packed element)");
            const uint32_t expected_elem_bytes = slot->element_bytes;

            nir_def *desc_va = materialize_buffer_va(args[0].ptr);
            if (!desc_va)
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
            nir_def *base = nir_load_global(&b_, 1, 64, desc_va, .align_mul = 8);
            nir_def *desc_rank =
                nir_load_global(&b_, 1, 32,
                                nir_iadd_imm(&b_, desc_va, kGmAirTensorDescRankOffset),
                                .align_mul = 4);
            nir_def *desc_elem =
                nir_load_global(&b_, 1, 32,
                                nir_iadd_imm(&b_, desc_va, kGmAirTensorDescElementBytesOffset),
                                .align_mul = 4);
            nir_def *valid = nir_ieq_imm(&b_, desc_rank, static_cast<int>(rank));
            valid = nir_iand(&b_, valid, nir_ine_imm(&b_, desc_elem, 0));
            if (expected_elem_bytes > 0u) {
                valid = nir_iand(&b_, valid,
                                 nir_ieq_imm(&b_, desc_elem, static_cast<int>(expected_elem_bytes)));
            }
            valid = nir_iand(&b_, valid, nir_ine_imm(&b_, base, 0));

            uint32_t i32_tid = 0u;
            for (uint32_t t = 0; t < cur_mod_->types.size(); ++t) {
                if (cur_mod_->types[t].kind == TypeKind::Integer &&
                    cur_mod_->types[t].bit_width == 32u) {
                    i32_tid = t;
                    break;
                }
            }
            if (i32_tid == 0u)
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(tensor: " + name + " coord type)");

            nir_def *offset = nir_imm_int64(&b_, 0);
            nir_def *in_bounds = nir_imm_true(&b_);
            for (uint32_t d = 0; d < rank; ++d) {
                const uint32_t axis = gm_air_tensor_native_axis(rank, d);
                const uint32_t coord_off = d * 4u;
                PointerRef cp = args[2].ptr;
                cp.byte_offset = cp.byte_offset
                                     ? nir_iadd_imm(&b_, cp.byte_offset, static_cast<int>(coord_off))
                                     : nir_imm_int(&b_, static_cast<int>(coord_off));
                AirVal coord_val;
                if (!lower_load(cp, i32_tid, 4u, coord_val) || !coord_val.ssa) return false;
                nir_def *coord = nir_i2i64(&b_, as_u32(coord_val.ssa));
                nir_def *extent = nir_load_global(
                    &b_, 1, 64,
                    nir_iadd_imm(&b_, desc_va,
                                 static_cast<int>(kGmAirTensorDescExtentsOffset + axis * 8u)),
                    .align_mul = 8);
                nir_def *stride = nir_load_global(
                    &b_, 1, 64,
                    nir_iadd_imm(&b_, desc_va,
                                 static_cast<int>(kGmAirTensorDescByteStridesOffset + axis * 8u)),
                    .align_mul = 8);
                nir_def *nonneg = nir_ige(&b_, coord, nir_imm_int64(&b_, 0));
                nir_def *lt_extent = nir_ult(&b_, coord, extent);
                in_bounds = nir_iand(&b_, in_bounds, nir_iand(&b_, nonneg, lt_extent));
                offset = nir_iadd(&b_, offset, nir_imul(&b_, coord, stride));
            }
            nir_def *elem_addr = nir_iadd(&b_, base, offset);
            nir_def *guard = nir_iand(&b_, valid, in_bounds);

            PointerRef sel{};
            sel.kind = PtrKind::Selected;
            sel.pointee_tid = (inst.type_id < cur_mod_->types.size() &&
                               cur_mod_->types[inst.type_id].kind == TypeKind::Pointer)
                                  ? cur_mod_->types[inst.type_id].elem_type
                                  : 0u;
            sel.address_space = 1u;
            sel.sel_cond = guard;
            auto true_ptr = std::make_shared<PointerRef>();
            true_ptr->kind = PtrKind::GlobalAddr;
            true_ptr->global_va = elem_addr;
            true_ptr->byte_offset = nir_imm_int(&b_, 0);
            true_ptr->byte_offset_unsigned = true;
            true_ptr->pointee_tid = sel.pointee_tid;
            true_ptr->address_space = 1u;
            true_ptr->is_constant_space = false;
            auto false_ptr = std::make_shared<PointerRef>();
            false_ptr->kind = PtrKind::PredicatedOff;
            false_ptr->byte_offset = nir_imm_int(&b_, 0);
            false_ptr->pointee_tid = sel.pointee_tid;
            false_ptr->address_space = 1u;
            sel.sel_true = std::move(true_ptr);
            sel.sel_false = std::move(false_ptr);
            sel.byte_offset = nir_imm_int(&b_, 0);
            out.is_ptr = true;
            out.type_id = inst.type_id;
            out.ptr = std::move(sel);
            return true;
        }

        // Metal 4 air.tensor.* & mpp::tensor_ops::matmul2d lowering over 272-byte rdna4_tensor_gpu_descriptor.
        if (starts_with(op, "air.tensor.") || starts_with(op, "air.tensor_ops.matmul2d") ||
            starts_with(op, "mpp.tensor_ops.matmul2d") || contains(name, "tensor_ops8matmul2d")) {
            handled = true;
            auto load_tensor_desc_u64 = [&](const PointerRef &tptr, uint32_t byte_off) -> nir_def * {
                nir_def *dva = materialize_buffer_va(tptr);
                if (!dva) return nullptr;
                return nir_load_global(&b_, 1, 64, nir_iadd_imm(&b_, dva, byte_off), .align_mul = 8);
            };
            auto load_tensor_desc_u32 = [&](const PointerRef &tptr, uint32_t byte_off) -> nir_def * {
                nir_def *dva = materialize_buffer_va(tptr);
                if (!dva) return nullptr;
                return nir_load_global(&b_, 1, 32, nir_iadd_imm(&b_, dva, byte_off), .align_mul = 4);
            };

            if ((starts_with(op, "air.tensor.get_rank") || starts_with(op, "air.tensor.rank")) &&
                !args.empty() && args[0].is_ptr) {
                if (!require_tensor_descriptor(args[0].ptr, name)) return false;
                nir_def *rk = load_tensor_desc_u32(args[0].ptr, kGmAirTensorDescRankOffset);
                if (!rk) return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
                out.ssa = rk;
                return true;
            }
            if ((starts_with(op, "air.tensor.get_extent") || starts_with(op, "air.tensor.get_dimensions")) &&
                args.size() >= 2 && args[0].is_ptr && args[1].ssa) {
                if (!require_tensor_descriptor(args[0].ptr, name)) return false;
                nir_def *dva = materialize_buffer_va(args[0].ptr);
                if (!dva) return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
                nir_def *dim = nir_umin(&b_, as_u32(args[1].ssa), nir_imm_int(&b_, 15));
                nir_def *desc_rank =
                    nir_load_global(&b_, 1, 32,
                                    nir_iadd_imm(&b_, dva, kGmAirTensorDescRankOffset),
                                    .align_mul = 4);
                nir_def *in_range = nir_ult(&b_, dim, desc_rank);
                nir_def *axis = nir_umin(
                    &b_, nir_isub(&b_, nir_iadd_imm(&b_, desc_rank, -1), dim), nir_imm_int(&b_, 15));
                nir_def *off = nir_iadd_imm(&b_, nir_ishl_imm(&b_, axis, 3u),
                                            static_cast<int>(kGmAirTensorDescExtentsOffset));
                nir_def *ext64 = nir_load_global(&b_, 1, 64, nir_iadd(&b_, dva, nir_u2u64(&b_, off)), .align_mul = 8);
                ext64 = nir_bcsel(&b_, in_range, ext64, nir_imm_int64(&b_, 0));
                uint32_t nc = 1, bs = 64; bool fp = false;
                get_vec_info(inst.type_id, nc, bs, fp);
                out.ssa = (bs == 64u) ? ext64 : nir_u2u32(&b_, ext64);
                return true;
            }
            if ((starts_with(op, "air.tensor.read") || starts_with(op, "air.tensor.write")) &&
                args.size() >= 2 && args[0].is_ptr && args[1].ssa) {
                if (!require_tensor_descriptor(args[0].ptr, name)) return false;
                const bool is_write = starts_with(op, "air.tensor.write");
                if (is_write && (args.size() < 3 || !args[2].ssa))
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
                nir_def *dva = materialize_buffer_va(args[0].ptr);
                if (!dva) return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
                nir_def *base =
                    load_tensor_desc_u64(args[0].ptr, kGmAirTensorDescAddressOffset);
                nir_def *desc_rank =
                    load_tensor_desc_u32(args[0].ptr, kGmAirTensorDescRankOffset);
                nir_def *desc_elem =
                    load_tensor_desc_u32(args[0].ptr, kGmAirTensorDescElementBytesOffset);
                nir_def *coords = args[1].ssa;
                const unsigned rank_c = std::min<unsigned>(coords->num_components, 4u);
                uint32_t nc = 1, bs = 32; bool fp = false;
                get_vec_info(inst.type_id, nc, bs, fp);
                uint32_t elem_bits = bs;
                if (starts_with(op, "air.tensor.write") && args.size() >= 3 && args[2].ssa)
                    elem_bits = args[2].ssa->bit_size;
                const uint32_t elem_bytes = std::max(1u, elem_bits / 8u);
                nir_def *base_ok = nir_ine_imm(&b_, base, 0);
                nir_def *rank_ok = nir_ieq_imm(&b_, desc_rank, static_cast<int>(rank_c));
                nir_def *elem_ok = nir_ieq_imm(&b_, desc_elem, static_cast<int>(elem_bytes));
                nir_def *in_bounds = nir_iand(&b_, base_ok, nir_iand(&b_, rank_ok, elem_ok));
                nir_def *offset = nir_imm_int64(&b_, 0);
                for (unsigned d = 0; d < rank_c; ++d) {
                    const unsigned axis = rank_c - 1u - d;
                    nir_def *cd = nir_i2i64(&b_, as_u32(nir_channel(&b_, coords, d)));
                    nir_def *ext = load_tensor_desc_u64(
                        args[0].ptr, kGmAirTensorDescExtentsOffset + axis * 8u);
                    nir_def *str = load_tensor_desc_u64(
                        args[0].ptr, kGmAirTensorDescByteStridesOffset + axis * 8u);
                    nir_def *nonneg = nir_ige(&b_, cd, nir_imm_int64(&b_, 0));
                    in_bounds = nir_iand(&b_, in_bounds, nir_iand(&b_, nonneg, nir_ult(&b_, cd, ext)));
                    offset = nir_iadd(&b_, offset, nir_imul(&b_, cd, str));
                }
                nir_def *elem_addr = nir_iadd(&b_, base, offset);
                if (is_write) {
                    nir_def *v = args[2].ssa;
                    nir_if *ib_if = nir_push_if(&b_, in_bounds);
                    nir_store_global(&b_, v, elem_addr,
                                     .write_mask = (1u << v->num_components) - 1u,
                                     .align_mul = std::max(1u, v->bit_size / 8u));
                    nir_pop_if(&b_, ib_if);
                    return true;
                } else {
                    nir_if *ib_if = nir_push_if(&b_, in_bounds);
                    nir_def *loaded = nir_load_global(&b_, nc, bs, elem_addr, .align_mul = std::max(1u, bs / 8u));
                    nir_push_else(&b_, ib_if);
                    nir_def *zero = nir_imm_zero(&b_, nc, bs);
                    nir_pop_if(&b_, ib_if);
                    out.ssa = nir_if_phi(&b_, loaded, zero);
                    return true;
                }
            }
            if ((starts_with(op, "air.tensor_ops.matmul2d") || starts_with(op, "mpp.tensor_ops.matmul2d") ||
                 contains(name, "tensor_ops8matmul2d")) &&
                args.size() >= 3 && args[0].is_ptr && args[1].is_ptr && args[2].is_ptr) {
                if (!require_tensor_descriptor(args[0].ptr, name) ||
                    !require_tensor_descriptor(args[1].ptr, name) ||
                    !require_tensor_descriptor(args[2].ptr, name))
                    return false;
                /* Direct GFX12 Wave32 16x16x16 WMMA tile matmul2d over 3 rdna4_tensor_gpu_descriptors:
                 * args[0]=A, args[1]=B, args[2]=C with strict dtype, layout (.nn/.nt/.tn/.tt), and
                 * optional .accum parsing. Unknown/packed dtypes fail closed instead of falling back. */
                meta_.uses_subgroups = true;
                meta_.requires_simdgroup_32 = true;
                b_.shader->info.min_subgroup_size = 32;
                b_.shader->info.max_subgroup_size = 32;
                b_.shader->info.api_subgroup_size = 32;
                b_.shader->info.cs.has_cooperative_matrix = true;

                bool trans_a = false;
                bool trans_b = false;
                bool accum_c = false;
                std::string spec = op;
                for (const char *pfx : {"air.tensor_ops.matmul2d.", "mpp.tensor_ops.matmul2d."}) {
                    if (starts_with(spec, pfx)) {
                        spec.erase(0, std::strlen(pfx));
                        break;
                    }
                }
                if (spec.size() > 6 && spec.compare(spec.size() - 6, 6, ".accum") == 0) {
                    accum_c = true;
                    spec.resize(spec.size() - 6);
                }
                if (spec.size() > 3) {
                    const std::string tail = spec.substr(spec.size() - 3);
                    if (tail == ".nn") {
                        trans_a = false; trans_b = false; spec.resize(spec.size() - 3);
                    } else if (tail == ".nt") {
                        trans_a = false; trans_b = true; spec.resize(spec.size() - 3);
                    } else if (tail == ".tn") {
                        trans_a = true; trans_b = false; spec.resize(spec.size() - 3);
                    } else if (tail == ".tt") {
                        trans_a = true; trans_b = true; spec.resize(spec.size() - 3);
                    }
                }

                enum glsl_base_type a_elem = GLSL_TYPE_FLOAT16;
                enum glsl_base_type b_elem = GLSL_TYPE_FLOAT16;
                enum glsl_base_type cd_elem = GLSL_TYPE_FLOAT;
                unsigned signed_mask = 0u;
                bool dtype_ok = true;
                if (spec == "f16_f16_f32") {
                    a_elem = b_elem = GLSL_TYPE_FLOAT16;
                    cd_elem = GLSL_TYPE_FLOAT;
                } else if (spec == "f16_f16_f16") {
                    a_elem = b_elem = cd_elem = GLSL_TYPE_FLOAT16;
                } else if (spec == "bf16_bf16_f32") {
                    a_elem = b_elem = GLSL_TYPE_BFLOAT16;
                    cd_elem = GLSL_TYPE_FLOAT;
                } else if (spec == "bf16_bf16_bf16") {
                    a_elem = b_elem = cd_elem = GLSL_TYPE_BFLOAT16;
                } else if (spec == "fp8_e4m3_f32" || spec == "e4m3_e4m3_f32") {
                    a_elem = b_elem = GLSL_TYPE_FLOAT_E4M3FN;
                    cd_elem = GLSL_TYPE_FLOAT;
                } else if (spec == "fp8_e5m2_f32" || spec == "e5m2_e5m2_f32") {
                    a_elem = b_elem = GLSL_TYPE_FLOAT_E5M2;
                    cd_elem = GLSL_TYPE_FLOAT;
                } else if (spec == "i8_i8_i32") {
                    a_elem = b_elem = GLSL_TYPE_INT8;
                    cd_elem = GLSL_TYPE_INT;
                    signed_mask = NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED | NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED;
                } else if (spec == "u8_u8_i32") {
                    a_elem = b_elem = GLSL_TYPE_UINT8;
                    cd_elem = GLSL_TYPE_INT;
                    signed_mask = NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED;
                } else if (spec == "u8_u8_u32") {
                    a_elem = b_elem = GLSL_TYPE_UINT8;
                    cd_elem = GLSL_TYPE_UINT;
                } else if (spec == "i8_u8_i32") {
                    a_elem = GLSL_TYPE_INT8;
                    b_elem = GLSL_TYPE_UINT8;
                    cd_elem = GLSL_TYPE_INT;
                    signed_mask = NIR_CMAT_A_SIGNED | NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED;
                } else if (spec == "u8_i8_i32") {
                    a_elem = GLSL_TYPE_UINT8;
                    b_elem = GLSL_TYPE_INT8;
                    cd_elem = GLSL_TYPE_INT;
                    signed_mask = NIR_CMAT_B_SIGNED | NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED;
                } else {
                    dtype_ok = false;
                }
                if (!dtype_ok) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                "UNSUPPORTED(tensor_matmul2d: unsupported dtype/mode '" + name + "')");
                }

                const auto elem_bytes_of = [](enum glsl_base_type et) -> unsigned {
                    if (et == GLSL_TYPE_INT8 || et == GLSL_TYPE_UINT8 ||
                        et == GLSL_TYPE_FLOAT_E4M3FN || et == GLSL_TYPE_FLOAT_E5M2)
                        return 1u;
                    if (et == GLSL_TYPE_FLOAT16 || et == GLSL_TYPE_BFLOAT16)
                        return 2u;
                    return 4u;
                };
                const unsigned a_eb = elem_bytes_of(a_elem);
                const unsigned b_eb = elem_bytes_of(b_elem);
                const unsigned cd_eb = elem_bytes_of(cd_elem);
                const auto &shader = b_.shader->info;
                const auto &size = shader.workgroup_size;
                if (args.size() != 3 || shader.workgroup_size_variable ||
                    uint64_t(size[0]) * size[1] * size[2] != 32)
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "matrix descriptor requires one Wave32 group");

                struct Matrix {
                    nir_def *base, *rows, *cols, *pitch;
                };
                Matrix matrices[3]{};
                nir_def *valid = nir_imm_true(&b_);
                auto require = [&](nir_def *condition) { valid = nir_iand(&b_, valid, condition); };
                for (unsigned index = 0; index < 3; ++index) {
                    const auto &ptr = args[index].ptr;
                    const auto *slot = find_tensor_slot(ptr.metal_index);
                    const auto elem = (index == 0) ? a_elem : ((index == 1) ? b_elem : cd_elem);
                    const unsigned bytes = (index == 0) ? a_eb : ((index == 1) ? b_eb : cd_eb);
                    const unsigned type = elem == GLSL_TYPE_FLOAT16 ? GM_AIR_FC_HALF :
                                          elem == GLSL_TYPE_BFLOAT16 ? GM_AIR_FC_BFLOAT :
                                          elem == GLSL_TYPE_FLOAT ? GM_AIR_FC_FLOAT :
                                          elem == GLSL_TYPE_INT8 ? GM_AIR_FC_INT8 :
                                          elem == GLSL_TYPE_UINT8 ? GM_AIR_FC_UINT8 :
                                          elem == GLSL_TYPE_INT ? GM_AIR_FC_INT32 :
                                          elem == GLSL_TYPE_UINT ? GM_AIR_FC_UINT32 : 0;
                    if (!slot || (slot->rank && (slot->rank != 2 || slot->element_bytes != bytes ||
                                                 slot->element_type != type)))
                        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "incompatible matrix descriptor type or rank");
                    auto &matrix = matrices[index];
                    matrix.base = load_tensor_desc_u64(ptr, kGmAirTensorDescAddressOffset);
                    if (!matrix.base)
                        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "missing matrix descriptor address");
                    require(nir_ine_imm(&b_, matrix.base, 0));
                    require(nir_ieq_imm(&b_, nir_iand_imm(&b_, matrix.base, bytes - 1), 0));
                    require(nir_ieq_imm(&b_, load_tensor_desc_u32(ptr, kGmAirTensorDescRankOffset), 2));
                    require(nir_ieq_imm(&b_, load_tensor_desc_u32(ptr, kGmAirTensorDescElementBytesOffset), bytes));
                    auto dimension = [&](unsigned axis) {
                        nir_def *extent = load_tensor_desc_u64(ptr, kGmAirTensorDescExtentsOffset + axis * 8);
                        require(nir_ine_imm(&b_, extent, 0));
                        require(nir_uge(&b_, nir_imm_int64(&b_, INT32_MAX), extent));
                        return nir_u2u32(&b_, extent);
                    };
                    matrix.rows = dimension(0);
                    matrix.cols = dimension(1);
                    matrix.pitch = load_tensor_desc_u64(ptr, kGmAirTensorDescByteStridesOffset);
                    require(nir_ieq_imm(&b_, load_tensor_desc_u64(ptr, kGmAirTensorDescByteStridesOffset + 8), bytes));
                    require(nir_ieq_imm(&b_, nir_iand_imm(&b_, matrix.pitch, bytes - 1), 0));
                    require(nir_uge(&b_, nir_imm_int64(&b_, UINT32_MAX), matrix.pitch));
                    require(nir_uge(&b_, matrix.pitch, nir_imul_imm(&b_, nir_u2u64(&b_, matrix.cols), bytes)));
                }
                const auto &[left, right, output] = matrices;
                nir_def *left_m = trans_a ? left.cols : left.rows;
                nir_def *left_k = trans_a ? left.rows : left.cols;
                nir_def *right_k = trans_b ? right.cols : right.rows;
                nir_def *right_n = trans_b ? right.rows : right.cols;
                nir_def *k_ext = left_k;
                require(nir_ieq(&b_, left_k, right_k));
                require(nir_ieq(&b_, left_m, output.rows));
                require(nir_ieq(&b_, right_n, output.cols));
                nir_def *wg = nir_load_workgroup_id(&b_);
                require(nir_ieq_imm(&b_, nir_channel(&b_, wg, 2), 0));
                auto origin = [&](unsigned axis, nir_def *extent) {
                    nir_def *group = nir_channel(&b_, wg, axis);
                    require(nir_uge(&b_, nir_ushr_imm(&b_, nir_iadd_imm(&b_, extent, -1), 4), group));
                    return nir_ishl_imm(&b_, group, 4);
                };
                nir_def *tile_m = origin(1, output.rows);
                nir_def *tile_n = origin(0, output.cols);
                nir_if *active = nir_push_if(&b_, valid);
                meta_.uses_shared_mem = true;
                const unsigned scratch = (b_.shader->info.shared_size + 63u) & ~63u;
                if (scratch > 65536u - 1024u)
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "matrix tile exceeds shared memory");
                b_.shader->info.shared_size = scratch + 1024u;
                auto barrier = [&]() {
                    struct _nir_barrier_indices indices{};
                    indices.execution_scope = SCOPE_SUBGROUP;
                    indices.memory_scope = SCOPE_SUBGROUP;
                    indices.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
                    indices.memory_modes = nir_var_mem_shared;
                    _nir_build_barrier(&b_, indices);
                };
                auto transfer = [&](const Matrix &matrix, nir_def *log_row, nir_def *log_col,
                                    nir_deref_instr *fragment, enum glsl_base_type elem,
                                    unsigned bytes, bool store, bool transposed) {
                    const auto *scalar = glsl_scalar_type(elem);
                    nir_def *raw_row = transposed ? log_col : log_row;
                    nir_def *raw_col = transposed ? log_row : log_col;
                    nir_def *height = nir_isub(&b_, matrix.rows, raw_row);
                    nir_def *width = nir_isub(&b_, matrix.cols, raw_col);
                    auto address = [&](nir_def *vertical, nir_def *horizontal) {
                        nir_def *offset = nir_imul(&b_, nir_u2u64(&b_, vertical), matrix.pitch);
                        offset = nir_iadd(&b_, offset, nir_imul_imm(&b_, nir_u2u64(&b_, horizontal), bytes));
                        return nir_iadd(&b_, matrix.base, offset);
                    };
                    nir_def *full = nir_iand(&b_, nir_uge_imm(&b_, height, 16), nir_uge_imm(&b_, width, 16));
                    nir_if *direct = nir_push_if(&b_, full);
                    auto *global = nir_build_deref_cast(&b_, address(raw_row, raw_col), nir_var_mem_global, scalar, bytes);
                    nir_def *stride = nir_udiv_imm(&b_, nir_u2u32(&b_, matrix.pitch), bytes);
                    if (store)
                        nir_cmat_store(&b_, &global->def, &fragment->def, stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    else
                        nir_cmat_load(&b_, &fragment->def, &global->def, stride,
                                      .matrix_layout = transposed ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR
                                                                  : GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    nir_push_else(&b_, direct);
                    nir_def *base = nir_imm_int(&b_, scratch);
                    auto *shared = nir_build_deref_cast(&b_, base, nir_var_mem_shared, scalar, bytes);
                    nir_def *pitch = nir_imm_int(&b_, 16);
                    if (store) {
                        nir_cmat_store(&b_, &shared->def, &fragment->def, pitch, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                        barrier();
                    }
                    nir_def *lane = nir_load_subgroup_invocation(&b_);
                    nir_def *horizontal = nir_iand_imm(&b_, lane, 15);
                    for (unsigned pair = 0; pair < 8; ++pair) {
                        nir_def *vertical = nir_iadd_imm(&b_, nir_ushr_imm(&b_, lane, 4), 2 * pair);
                        nir_def *offset = nir_iadd_imm(&b_, nir_imul_imm(&b_, lane, bytes), scratch + pair * 32 * bytes);
                        nir_def *dy = transposed ? horizontal : vertical;
                        nir_def *dx = transposed ? vertical : horizontal;
                        nir_def *inside = nir_iand(&b_, nir_ult(&b_, dy, height), nir_ult(&b_, dx, width));
                        nir_if *element = nir_push_if(&b_, inside);
                        nir_def *addr = address(nir_iadd(&b_, raw_row, dy), nir_iadd(&b_, raw_col, dx));
                        if (store) {
                            nir_def *value = nir_load_shared(&b_, 1, bytes * 8, offset, .align_mul = bytes);
                            nir_store_global(&b_, value, addr, .write_mask = 1, .align_mul = bytes);
                            nir_pop_if(&b_, element);
                        } else {
                            nir_def *value = nir_load_global(&b_, 1, bytes * 8, addr, .align_mul = bytes);
                            nir_push_else(&b_, element);
                            nir_def *zero = nir_imm_zero(&b_, 1, bytes * 8);
                            nir_pop_if(&b_, element);
                            nir_store_shared(&b_, nir_if_phi(&b_, value, zero), offset, .write_mask = 1, .align_mul = bytes);
                        }
                    }
                    if (!store) {
                        barrier();
                        nir_cmat_load(&b_, &fragment->def, &shared->def, pitch, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    }
                    barrier();
                    nir_pop_if(&b_, direct);
                };

                struct glsl_cmat_description da_d{};
                da_d.rows = 16; da_d.cols = 16; da_d.element_type = static_cast<uint16_t>(a_elem);
                da_d.scope = SCOPE_SUBGROUP; da_d.use = GLSL_CMAT_USE_A;
                struct glsl_cmat_description db_d{};
                db_d.rows = 16; db_d.cols = 16; db_d.element_type = static_cast<uint16_t>(b_elem);
                db_d.scope = SCOPE_SUBGROUP; db_d.use = GLSL_CMAT_USE_B;
                struct glsl_cmat_description dc_d{};
                dc_d.rows = 16; dc_d.cols = 16; dc_d.element_type = static_cast<uint16_t>(cd_elem);
                dc_d.scope = SCOPE_SUBGROUP; dc_d.use = GLSL_CMAT_USE_ACCUMULATOR;
                nir_variable *va = nir_local_variable_create(b_.impl, glsl_cmat_type(&da_d), "t_mm_a");
                nir_variable *vb = nir_local_variable_create(b_.impl, glsl_cmat_type(&db_d), "t_mm_b");
                nir_variable *vc = nir_local_variable_create(b_.impl, glsl_cmat_type(&dc_d), "t_mm_acc");
                nir_deref_instr *dc_ref = nir_build_deref_var(&b_, vc);
                if (accum_c) {
                    transfer(output, tile_m, tile_n, dc_ref, cd_elem, cd_eb, false, false);
                } else {
                    nir_cmat_construct(&b_, &dc_ref->def, nir_imm_zero(&b_, 1, cd_eb * 8u));
                }

                nir_variable *k_var = create_temp_var(glsl_uint_type(), "t_mm_k");
                nir_store_var(&b_, k_var, nir_imm_int(&b_, 0), 1);
                nir_loop *loop = nir_push_loop(&b_);
                nir_def *k = nir_load_var(&b_, k_var);
                nir_if *done = nir_push_if(&b_, nir_uge(&b_, k, k_ext));
                nir_jump(&b_, nir_jump_break);
                nir_pop_if(&b_, done);

                nir_deref_instr *da_ref = nir_build_deref_var(&b_, va);
                nir_deref_instr *db_ref = nir_build_deref_var(&b_, vb);
                transfer(left, tile_m, k, da_ref, a_elem, a_eb, false, trans_a);
                transfer(right, k, tile_n, db_ref, b_elem, b_eb, false, trans_b);
                nir_cmat_muladd(&b_, &dc_ref->def, &da_ref->def, &db_ref->def, &dc_ref->def,
                                .saturate = false,
                                .cmat_signed_mask = static_cast<nir_cmat_signed>(signed_mask));
                nir_store_var(&b_, k_var, nir_iadd_imm(&b_, k, 16), 1);
                nir_pop_loop(&b_, loop);

                transfer(output, tile_m, tile_n, dc_ref, cd_elem, cd_eb, true, false);
                nir_pop_if(&b_, active);
                return true;
            }
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
        }

    return true;
}

void AirToNirLowerer::emit_cmat8_zero_staging_slot(bool at_entry) {
    nir_cursor saved = b_.cursor;
    if (at_entry) {
        b_.cursor = nir_before_impl(b_.impl);
    }
    nir_def *sg_id = nir_iand_imm(&b_, nir_load_subgroup_id(&b_), 7u);
    nir_def *lds_base = nir_iadd_imm(&b_, nir_ishl_imm(&b_, sg_id, 10u), static_cast<int>(cmat8_lds_base_));
    nir_def *lane = nir_load_subgroup_invocation(&b_);
    nir_def *zero4 = nir_imm_zero(&b_, 4, 32);
    /* 2 x 32 lanes x 16B (ds_store_b128) = exact 1024B subgroup staging slot zero-fill. */
    for (unsigned k = 0; k < 2u; ++k) {
        nir_def *idx = nir_iadd_imm(&b_, lane, static_cast<int>(k * 32u));
        nir_def *boff = nir_iadd(&b_, lds_base, nir_ishl_imm(&b_, idx, 4u));
        nir_store_shared(&b_, zero4, boff, .write_mask = 0xFu, .align_mul = 16);
    }
    struct _nir_barrier_indices bi{};
    bi.execution_scope = SCOPE_SUBGROUP;
    bi.memory_scope = SCOPE_SUBGROUP;
    bi.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
    bi.memory_modes = nir_var_mem_shared;
    _nir_build_barrier(&b_, bi);
    if (at_entry) {
        b_.cursor = saved;
    }
}

nir_variable *AirToNirLowerer::materialize_cmat8_quad0_load(const AirVal &v, enum glsl_cmat_use use) {
    if (v.cmat_var) {
        return (v.cmat_use == use) ? v.cmat_var : nullptr;
    }
    if (!v.cmat_deferred_load) {
        return nullptr;
    }

    unsigned eb = 4u;
    if (v.cmat_elem == GLSL_TYPE_INT8 || v.cmat_elem == GLSL_TYPE_UINT8) eb = 1u;
    else if (v.cmat_elem == GLSL_TYPE_FLOAT16 || v.cmat_elem == GLSL_TYPE_BFLOAT16) eb = 2u;
    const unsigned ebits = eb * 8u;

    if (cmat8_lds_base_ == UINT32_MAX) {
        const uint32_t aligned = (b_.shader->info.shared_size + 63u) & ~63u;
        cmat8_lds_base_ = aligned;
        b_.shader->info.shared_size = aligned + 8192u;
        emit_cmat8_zero_staging_slot(true);
    }
    nir_def *sg_id = nir_iand_imm(&b_, nir_load_subgroup_id(&b_), 7u);
    nir_def *lds_base = nir_iadd_imm(&b_, nir_ishl_imm(&b_, sg_id, 10u), static_cast<int>(cmat8_lds_base_));
    nir_def *lane = nir_load_subgroup_invocation(&b_);

    nir_def *stride = v.cmat_load_stride ? as_u32(v.cmat_load_stride) : nir_imm_int(&b_, 8);
    nir_def *ox = v.cmat_origin_x ? as_u32(v.cmat_origin_x) : nir_imm_int(&b_, 0);
    nir_def *oy = v.cmat_origin_y ? as_u32(v.cmat_origin_y) : nir_imm_int(&b_, 0);

    const bool is_tg = (v.ptr.kind == PtrKind::ThreadgroupBuffer);
    nir_def *base_va = is_tg ? nullptr : materialize_buffer_va(v.ptr);
    nir_def *tg_base = is_tg ? (v.ptr.byte_offset ? as_u32(v.ptr.byte_offset) : nir_imm_int(&b_, 0)) : nullptr;
    if (!is_tg && !base_va)
        return nullptr;

    nir_def *col_stride = v.cmat_load_col_stride ? as_u32(v.cmat_load_col_stride) : nullptr;
    uint64_t cs_const = 0;
    const bool mul_col_stride =
        (col_stride != nullptr) && !(eval_const_u64(col_stride, cs_const) && cs_const == 1ull);

    if (!v.cmat_transpose && !mul_col_stride && !is_tg && eb == 2u) {
        /* Vectorized row-major 16-bit fast path: 32 lanes x 1 u32 (2 consecutive halfs) =
         * exact 8x8 quadrant in 1 global_load_b32 + 1 4B-aligned ds_store_b32 per lane! */
        nir_def *row = nir_ushr_imm(&b_, lane, 2u);
        nir_def *col = nir_ishl_imm(&b_, nir_iand_imm(&b_, lane, 3u), 1u);
        nir_def *elem_off = nir_iadd(&b_, nir_imul(&b_, nir_iadd(&b_, oy, row), stride),
                                     nir_iadd(&b_, ox, col));
        nir_def *byte_off = nir_ishl_imm(&b_, elem_off, 1u);
        nir_def *addr = nir_iadd(&b_, base_va, nir_u2u64(&b_, byte_off));
        /* GFX12 global_load_b32 supports 2B-aligned VMEM addresses natively in HW;
         * align_mul=4 prevents ac_nir_lower_mem_access_bit_sizes from splitting to 2x u16. */
        nir_def *val32 = nir_load_global(&b_, 1, 32, addr, .align_mul = 4);
        nir_def *dst_elem = nir_iadd(&b_, nir_ishl_imm(&b_, row, 4u), col);
        nir_def *dst_off = nir_iadd(&b_, lds_base, nir_ishl_imm(&b_, dst_elem, 1u));
        nir_store_shared(&b_, val32, dst_off, .write_mask = 1, .align_mul = 4);
    } else {
        if (eb != 2u) {
            /* Maintain zero-padding invariant across mixed element sizes (e.g. f32 <-> f16):
             * f16 quad0 writes bytes that overlap f32 cols 8..11, so clear before writing. */
            emit_cmat8_zero_staging_slot(false);
        }
        for (unsigned iter = 0; iter < 2u; ++iter) {
            nir_def *idx = nir_iadd_imm(&b_, lane, static_cast<int>(iter * 32u));
            nir_def *row = nir_ushr_imm(&b_, idx, 3u);
            nir_def *col = nir_iand_imm(&b_, idx, 7u);
            nir_def *src_r = v.cmat_transpose ? col : row;
            nir_def *src_c = v.cmat_transpose ? row : col;
            nir_def *col_term = nir_iadd(&b_, ox, src_c);
            if (mul_col_stride) {
                col_term = nir_imul(&b_, col_term, col_stride);
            }
            nir_def *elem_off = nir_iadd(&b_, nir_imul(&b_, nir_iadd(&b_, oy, src_r), stride),
                                         col_term);
            nir_def *byte_off = nir_imul_imm(&b_, elem_off, static_cast<int>(eb));
            nir_def *val = nullptr;
            if (is_tg) {
                val = nir_load_shared(&b_, 1, ebits, nir_iadd(&b_, tg_base, byte_off), .align_mul = eb);
            } else {
                nir_def *addr = nir_iadd(&b_, base_va, nir_u2u64(&b_, byte_off));
                val = nir_load_global(&b_, 1, ebits, addr, .align_mul = eb);
            }
            nir_def *dst_elem = nir_iadd(&b_, nir_ishl_imm(&b_, row, 4u), col);
            nir_def *dst_off = nir_iadd(&b_, lds_base, nir_imul_imm(&b_, dst_elem, static_cast<int>(eb)));
            nir_store_shared(&b_, val, dst_off, .write_mask = 1, .align_mul = eb);
        }
    }

    auto emit_sg_barrier = [&]() {
        struct _nir_barrier_indices bi{};
        bi.execution_scope = SCOPE_SUBGROUP;
        bi.memory_scope = SCOPE_SUBGROUP;
        bi.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
        bi.memory_modes = nir_var_mem_shared;
        _nir_build_barrier(&b_, bi);
    };
    emit_sg_barrier();

    struct glsl_cmat_description desc{};
    desc.element_type = v.cmat_elem;
    desc.scope = SCOPE_SUBGROUP;
    desc.rows = 16;
    desc.cols = 16;
    desc.use = use;
    nir_variable *var = nir_local_variable_create(b_.impl, glsl_cmat_type(&desc), "air_cmat8_load");
    nir_deref_instr *dst_deref = nir_build_deref_var(&b_, var);
    nir_deref_instr *src_ptr = nir_build_deref_cast(
        &b_, lds_base, nir_var_mem_shared, glsl_scalar_type(v.cmat_elem), eb);
    nir_cmat_load(&b_, &dst_deref->def, &src_ptr->def, nir_imm_int(&b_, 16),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
    emit_sg_barrier();
    if (eb != 2u) {
        /* Clear bytes outside eb==2 quad0 so subsequent eb==2 loads stay zero-free. */
        emit_cmat8_zero_staging_slot(false);
    }
    return var;
}

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
