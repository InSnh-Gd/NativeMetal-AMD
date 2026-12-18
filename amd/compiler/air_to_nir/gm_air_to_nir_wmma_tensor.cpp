// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"

namespace gm::air {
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
                if (v.cmat_var && v.cmat_use == use)
                    return v.cmat_var;
                if (!v.cmat_deferred_load)
                    return v.cmat_var;

                const unsigned eb = cmat_elem_bytes(v.cmat_elem);
                const unsigned ebits = eb * 8u;
                nir_def *lds_base = ensure_cmat8_lds_slot_off();
                emit_zero_staging_16x16(lds_base, eb);

                nir_def *lane = nir_load_subgroup_invocation(&b_);
                nir_def *stride = v.cmat_load_stride ? as_u32(v.cmat_load_stride) : nir_imm_int(&b_, 8);
                nir_def *ox = v.cmat_origin_x ? as_u32(v.cmat_origin_x) : nir_imm_int(&b_, 0);
                nir_def *oy = v.cmat_origin_y ? as_u32(v.cmat_origin_y) : nir_imm_int(&b_, 0);

                const bool is_tg = (v.ptr.kind == PtrKind::ThreadgroupBuffer);
                nir_def *base_va = is_tg ? nullptr : materialize_buffer_va(v.ptr);
                nir_def *tg_base = is_tg ? (v.ptr.byte_offset ? as_u32(v.ptr.byte_offset) : nir_imm_int(&b_, 0)) : nullptr;
                if (!is_tg && !base_va)
                    return nullptr;

                /* 32 lanes x 2 elements = exact 64 elements of the 8x8 quadrant (zero OOB!). */
                for (unsigned iter = 0; iter < 2u; ++iter) {
                    nir_def *idx = nir_iadd_imm(&b_, lane, static_cast<int>(iter * 32u));
                    nir_def *row = nir_ushr_imm(&b_, idx, 3u);
                    nir_def *col = nir_iand_imm(&b_, idx, 7u);
                    nir_def *src_r = v.cmat_transpose ? col : row;
                    nir_def *src_c = v.cmat_transpose ? row : col;
                    nir_def *elem_off = nir_iadd(&b_, nir_imul(&b_, nir_iadd(&b_, oy, src_r), stride),
                                                 nir_iadd(&b_, ox, src_c));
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
                emit_subgroup_shared_barrier();

                nir_variable *var = make_cmat_var(v.cmat_elem, use, "air_cmat8_load");
                nir_deref_instr *dst_deref = nir_build_deref_var(&b_, var);
                nir_deref_instr *src_ptr = nir_build_deref_cast(
                    &b_, lds_base, nir_var_mem_shared, glsl_scalar_type(v.cmat_elem), eb);
                nir_cmat_load(&b_, &dst_deref->def, &src_ptr->def, nir_imm_int(&b_, 16),
                              .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                emit_subgroup_shared_barrier();
                return var;
            };

            if ((starts_with(op, "air.simdgroup_matrix_8x8_init_filled.") ||
                 starts_with(op, "air.simdgroup_matrix_8x8_init_diagonal.")) &&
                args.size() >= 1 && args[0].ssa) {
                const bool is_diag = starts_with(op, "air.simdgroup_matrix_8x8_init_diagonal.");
                const char *pfx = is_diag ? "air.simdgroup_matrix_8x8_init_diagonal."
                                          : "air.simdgroup_matrix_8x8_init_filled.";
                bool is_signed = false;
                enum glsl_base_type elem = parse_cmat_elem(op, pfx, is_signed);
                if (elem == GLSL_TYPE_ERROR)
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");
                const unsigned eb = cmat_elem_bytes(elem);
                nir_def *fill = args[0].ssa;
                if (elem == GLSL_TYPE_FLOAT16 && fill->bit_size == 32) fill = nir_f2f16(&b_, fill);
                else if (elem == GLSL_TYPE_BFLOAT16 && fill->bit_size == 32) fill = nir_f2bf(&b_, fill);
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
                nir_def *stride = nir_imm_int(&b_, 8);
                if (args[2].ssa) {
                    nir_def *s1 = (args[2].ssa->num_components >= 2)
                                      ? nir_channel(&b_, args[2].ssa, 1)
                                      : args[2].ssa;
                    stride = (s1->bit_size == 32) ? s1 : nir_u2u32(&b_, s1);
                }
                bool transpose = false;
                if (args.size() >= 4 && args[3].ssa) {
                    bool tb = false;
                    if (eval_const_bool(args[3].ssa, tb))
                        transpose = tb;
                }
                nir_def *ox = nullptr, *oy = nullptr;
                if (args.size() >= 2 && args[1].ssa) {
                    if (args[1].ssa->num_components >= 2) {
                        ox = as_u32(nir_channel(&b_, args[1].ssa, 0));
                        oy = as_u32(nir_channel(&b_, args[1].ssa, 1));
                    } else {
                        ox = as_u32(args[1].ssa);
                        oy = nir_imm_int(&b_, 0);
                    }
                }
                out.is_cmat = true;
                out.cmat_deferred_load = true;
                out.cmat_transpose = transpose;
                out.cmat_is_signed = is_signed;
                out.ptr = args[0].ptr;
                out.cmat_elem = elem;
                out.cmat_load_stride = stride;
                out.cmat_origin_x = ox;
                out.cmat_origin_y = oy;
                return true;
            }

            if ((starts_with(op, "air.simdgroup_matrix_8x8_multiply_accumulate.") ||
                 starts_with(op, "air.simdgroup_matrix_8x8_multiply.")) &&
                args.size() >= 2 && args[0].is_cmat && args[1].is_cmat) {
                const bool has_acc = starts_with(op, "air.simdgroup_matrix_8x8_multiply_accumulate.");
                if (has_acc && (args.size() < 3 || !args[2].is_cmat))
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");
                nir_variable *va_mat = emit_quad0_load_to_cmat(args[0], GLSL_CMAT_USE_A);
                nir_variable *vb_mat = emit_quad0_load_to_cmat(args[1], GLSL_CMAT_USE_B);
                bool is_signed = false;
                const char *pfx = has_acc ? "air.simdgroup_matrix_8x8_multiply_accumulate."
                                          : "air.simdgroup_matrix_8x8_multiply.";
                enum glsl_base_type acc_elem = parse_cmat_elem(op, pfx, is_signed);
                if (acc_elem == GLSL_TYPE_ERROR)
                    acc_elem = has_acc ? args[2].cmat_elem : GLSL_TYPE_FLOAT;

                nir_variable *vc_mat = nullptr;
                if (has_acc) {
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

                nir_def *stride = nir_imm_int(&b_, 8);
                if (args[3].ssa) {
                    nir_def *s1 = (args[3].ssa->num_components >= 2)
                                      ? nir_channel(&b_, args[3].ssa, 1)
                                      : args[3].ssa;
                    stride = (s1->bit_size == 32) ? s1 : nir_u2u32(&b_, s1);
                }
                bool transpose = false;
                if (args.size() >= 5 && args[4].ssa) {
                    bool tb = false;
                    if (eval_const_bool(args[4].ssa, tb))
                        transpose = tb;
                }
                nir_def *ox = nir_imm_int(&b_, 0), *oy = nir_imm_int(&b_, 0);
                if (args[2].ssa) {
                    if (args[2].ssa->num_components >= 2) {
                        ox = as_u32(nir_channel(&b_, args[2].ssa, 0));
                        oy = as_u32(nir_channel(&b_, args[2].ssa, 1));
                    } else {
                        ox = as_u32(args[2].ssa);
                    }
                }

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
                    nir_def *elem_off = nir_iadd(&b_, nir_imul(&b_, nir_iadd(&b_, oy, dst_r), stride),
                                                 nir_iadd(&b_, ox, dst_c));
                    nir_def *byte_off = nir_imul_imm(&b_, elem_off, static_cast<int>(eb));
                    if (is_tg) {
                        nir_store_shared(&b_, val, nir_iadd(&b_, tg_base, byte_off), .write_mask = 1, .align_mul = eb);
                    } else {
                        nir_def *addr = nir_iadd(&b_, base_va, nir_u2u64(&b_, byte_off));
                        nir_store_global(&b_, val, addr, .write_mask = 1, .align_mul = eb);
                    }
                }
                emit_subgroup_shared_barrier();
                return true;
            }

            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");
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
                nir_def *rk = load_tensor_desc_u32(args[0].ptr, 264u);
                if (!rk) return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
                out.ssa = rk;
                return true;
            }
            if ((starts_with(op, "air.tensor.get_extent") || starts_with(op, "air.tensor.get_dimensions")) &&
                args.size() >= 2 && args[0].is_ptr && args[1].ssa) {
                nir_def *dva = materialize_buffer_va(args[0].ptr);
                if (!dva) return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
                nir_def *dim = nir_umin(&b_, as_u32(args[1].ssa), nir_imm_int(&b_, 15));
                nir_def *off = nir_iadd_imm(&b_, nir_ishl_imm(&b_, dim, 3u), 8);
                nir_def *ext64 = nir_load_global(&b_, 1, 64, nir_iadd(&b_, dva, nir_u2u64(&b_, off)), .align_mul = 8);
                uint32_t nc = 1, bs = 64; bool fp = false;
                get_vec_info(inst.type_id, nc, bs, fp);
                out.ssa = (bs == 64u) ? ext64 : nir_u2u32(&b_, ext64);
                return true;
            }
            if ((starts_with(op, "air.tensor.read") || starts_with(op, "air.tensor.write")) &&
                args.size() >= 2 && args[0].is_ptr && args[1].ssa) {
                const bool is_write = starts_with(op, "air.tensor.write");
                if (is_write && (args.size() < 3 || !args[2].ssa))
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
                nir_def *dva = materialize_buffer_va(args[0].ptr);
                if (!dva) return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
                nir_def *base = load_tensor_desc_u64(args[0].ptr, 0u);
                nir_def *coords = args[1].ssa;
                const unsigned rank_c = std::min<unsigned>(coords->num_components, 4u);
                nir_def *offset = nir_imm_int64(&b_, 0);
                nir_def *in_bounds = nir_imm_true(&b_);
                for (unsigned d = 0; d < rank_c; ++d) {
                    nir_def *cd = nir_u2u64(&b_, as_u32(nir_channel(&b_, coords, d)));
                    nir_def *ext = load_tensor_desc_u64(args[0].ptr, 8u + d * 8u);
                    nir_def *str = load_tensor_desc_u64(args[0].ptr, 136u + d * 8u);
                    in_bounds = nir_iand(&b_, in_bounds, nir_ult(&b_, cd, ext));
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
                    uint32_t nc = 1, bs = 32; bool fp = false;
                    get_vec_info(inst.type_id, nc, bs, fp);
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
                /* Direct GFX12 Wave32 16x16x16 WMMA tile matmul2d over 3 rdna4_tensor_gpu_descriptors:
                 * args[0]=A[M,K], args[1]=B[K,N], args[2]=C[M,N] (row-major 16x16 tile per subgroup). */
                meta_.uses_subgroups = true;
                meta_.requires_simdgroup_32 = true;
                b_.shader->info.min_subgroup_size = 32;
                b_.shader->info.max_subgroup_size = 32;
                b_.shader->info.api_subgroup_size = 32;
                b_.shader->info.cs.has_cooperative_matrix = true;

                enum glsl_base_type ab_elem = GLSL_TYPE_FLOAT16;
                enum glsl_base_type cd_elem = GLSL_TYPE_FLOAT;
                unsigned signed_mask = 0u;
                if (contains(name, "bf16")) {
                    ab_elem = GLSL_TYPE_BFLOAT16;
                    cd_elem = contains(name, "bf16_bf16_bf16") ? GLSL_TYPE_BFLOAT16 : GLSL_TYPE_FLOAT;
                } else if (contains(name, "fp8") || contains(name, "e4m3") || contains(name, "e5m2")) {
                    ab_elem = contains(name, "e5m2") ? GLSL_TYPE_FLOAT_E5M2 : GLSL_TYPE_FLOAT_E4M3FN;
                    cd_elem = GLSL_TYPE_FLOAT;
                } else if (contains(name, "i8")) {
                    ab_elem = GLSL_TYPE_INT8;
                    cd_elem = GLSL_TYPE_INT;
                    signed_mask = NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED | NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED;
                } else if (contains(name, "u8")) {
                    ab_elem = GLSL_TYPE_UINT8;
                    cd_elem = GLSL_TYPE_UINT;
                }

                const unsigned ab_eb = (ab_elem == GLSL_TYPE_INT8 || ab_elem == GLSL_TYPE_UINT8 ||
                                        ab_elem == GLSL_TYPE_FLOAT_E4M3FN || ab_elem == GLSL_TYPE_FLOAT_E5M2)
                                           ? 1u
                                           : 2u;
                const unsigned cd_eb = (cd_elem == GLSL_TYPE_FLOAT16 || cd_elem == GLSL_TYPE_BFLOAT16) ? 2u : 4u;
                nir_def *a_va = load_tensor_desc_u64(args[0].ptr, 0u);
                nir_def *b_va = load_tensor_desc_u64(args[1].ptr, 0u);
                nir_def *c_va = load_tensor_desc_u64(args[2].ptr, 0u);
                nir_def *k_ext = nir_u2u32(&b_, load_tensor_desc_u64(args[0].ptr, 16u));
                nir_def *lda_el = nir_udiv_imm(&b_, nir_u2u32(&b_, load_tensor_desc_u64(args[0].ptr, 136u)), ab_eb);
                nir_def *ldb_el = nir_udiv_imm(&b_, nir_u2u32(&b_, load_tensor_desc_u64(args[1].ptr, 136u)), ab_eb);
                nir_def *ldc_el = nir_udiv_imm(&b_, nir_u2u32(&b_, load_tensor_desc_u64(args[2].ptr, 136u)), cd_eb);
                if (!a_va || !b_va || !c_va)
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor_matmul2d: " + name + ")");

                nir_def *wg = nir_load_workgroup_id(&b_);
                nir_def *tile_m = nir_ishl_imm(&b_, nir_channel(&b_, wg, 1), 4u);
                nir_def *tile_n = nir_ishl_imm(&b_, nir_channel(&b_, wg, 0), 4u);

                struct glsl_cmat_description da_d{};
                da_d.rows = 16; da_d.cols = 16; da_d.element_type = static_cast<uint16_t>(ab_elem);
                da_d.scope = SCOPE_SUBGROUP; da_d.use = GLSL_CMAT_USE_A;
                struct glsl_cmat_description db_d{};
                db_d.rows = 16; db_d.cols = 16; db_d.element_type = static_cast<uint16_t>(ab_elem);
                db_d.scope = SCOPE_SUBGROUP; db_d.use = GLSL_CMAT_USE_B;
                struct glsl_cmat_description dc_d{};
                dc_d.rows = 16; dc_d.cols = 16; dc_d.element_type = static_cast<uint16_t>(cd_elem);
                dc_d.scope = SCOPE_SUBGROUP; dc_d.use = GLSL_CMAT_USE_ACCUMULATOR;
                nir_variable *va = nir_local_variable_create(b_.impl, glsl_cmat_type(&da_d), "t_mm_a");
                nir_variable *vb = nir_local_variable_create(b_.impl, glsl_cmat_type(&db_d), "t_mm_b");
                nir_variable *vc = nir_local_variable_create(b_.impl, glsl_cmat_type(&dc_d), "t_mm_acc");
                nir_deref_instr *dc_ref = nir_build_deref_var(&b_, vc);
                nir_cmat_construct(&b_, &dc_ref->def, nir_imm_zero(&b_, 1, cd_eb * 8u));

                nir_variable *k_var = create_temp_var(glsl_uint_type(), "t_mm_k");
                nir_store_var(&b_, k_var, nir_imm_int(&b_, 0), 1);
                nir_loop *loop = nir_push_loop(&b_);
                nir_def *k = nir_load_var(&b_, k_var);
                nir_if *done = nir_push_if(&b_, nir_uge(&b_, k, k_ext));
                nir_jump(&b_, nir_jump_break);
                nir_pop_if(&b_, done);

                nir_def *a_off = nir_imul_imm(&b_, nir_iadd(&b_, nir_imul(&b_, tile_m, lda_el), k), static_cast<int>(ab_eb));
                nir_def *b_off = nir_imul_imm(&b_, nir_iadd(&b_, nir_imul(&b_, k, ldb_el), tile_n), static_cast<int>(ab_eb));
                nir_deref_instr *da_ref = nir_build_deref_var(&b_, va);
                nir_deref_instr *db_ref = nir_build_deref_var(&b_, vb);
                nir_deref_instr *ap = nir_build_deref_cast(&b_, nir_iadd(&b_, a_va, nir_u2u64(&b_, a_off)),
                                                           nir_var_mem_global, glsl_scalar_type(ab_elem), ab_eb);
                nir_deref_instr *bp = nir_build_deref_cast(&b_, nir_iadd(&b_, b_va, nir_u2u64(&b_, b_off)),
                                                           nir_var_mem_global, glsl_scalar_type(ab_elem), ab_eb);
                nir_cmat_load(&b_, &da_ref->def, &ap->def, lda_el, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                nir_cmat_load(&b_, &db_ref->def, &bp->def, ldb_el, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                nir_cmat_muladd(&b_, &dc_ref->def, &da_ref->def, &db_ref->def, &dc_ref->def,
                                .saturate = false,
                                .cmat_signed_mask = static_cast<nir_cmat_signed>(signed_mask));
                nir_store_var(&b_, k_var, nir_iadd_imm(&b_, k, 16), 1);
                nir_pop_loop(&b_, loop);

                nir_def *c_off = nir_imul_imm(&b_, nir_iadd(&b_, nir_imul(&b_, tile_m, ldc_el), tile_n), static_cast<int>(cd_eb));
                nir_deref_instr *cp = nir_build_deref_cast(&b_, nir_iadd(&b_, c_va, nir_u2u64(&b_, c_off)),
                                                           nir_var_mem_global, glsl_scalar_type(cd_elem), cd_eb);
                nir_cmat_store(&b_, &cp->def, &dc_ref->def, ldc_el, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                return true;
            }
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tensor: " + name + ")");
        }

    return true;
}

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
