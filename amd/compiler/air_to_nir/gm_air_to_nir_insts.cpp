// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"
#include "gm_air_to_nir_tensor_ops.h"
#include <utility>

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

bool AirToNirLowerer::emit_stage_outputs_list(const std::vector<AirOutputMeta> &outputs_list, const AirVal &ret_val) {
        if (entry_.stage == AirStage::Compute) return true;
        uint32_t next_vvar = 0;
        uint32_t next_fout = 0;
        std::unordered_set<uint32_t> explicit_vvars;
        bool has_vpos_out = false;
        if (entry_.stage == AirStage::Vertex) {
            for (const auto &om : outputs_list) {
                if (om.fc_pred_global_val_id != UINT32_MAX) {
                    uint32_t pv = 1;
                    if (eval_static_global_u32(om.fc_pred_global_val_id, pv) && pv == 0u) continue;
                }
                if (om.kind == AirOutputKind::Position) {
                    has_vpos_out = true;
                    continue;
                }
                if (om.kind != AirOutputKind::VertexOutput) continue;
                uint32_t locn = 0;
                if (parse_user_locn_tag(om.stage_io_tag, locn)) {
                    explicit_vvars.insert(locn);
                }
            }
        }
        // Reserve driver_location base=0 for VARYING_SLOT_POS (enum 0) so stage output lowering never leaves a zeroed
        // `so->outputs[0] = {slot=0 (VARYING_SLOT_POS), regid=0xFC}` hole!
        uint32_t next_vout = has_vpos_out ? 1u : 0u;
        std::vector<nir_def *> clip_dists;
        std::vector<nir_def *> psize_vals;
        uint32_t psize_tid = 0;

        auto emit_one = [&](const AirOutputMeta &raw_om, const AirVal &val) -> bool {
            AirOutputMeta om = raw_om;
            if (om.fc_pred_global_val_id != UINT32_MAX) {
                uint32_t pv = 1;
                if (eval_static_global_u32(om.fc_pred_global_val_id, pv) && pv == 0u) {
                    return true; // Output predicated off by Metal function constant
                }
            }
            if (om.rt_index_global_val_id != UINT32_MAX) {
                uint32_t rv = 0;
                if (!eval_static_global_u32(om.rt_index_global_val_id, rv)) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                "unable to evaluate dynamic [[color(expr)]] output index");
                }
                om.rt_index = rv;
            }
            if (om.rt_color_idx_global_val_id != UINT32_MAX) {
                uint32_t cv = 0;
                if (!eval_static_global_u32(om.rt_color_idx_global_val_id, cv)) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                "unable to evaluate dynamic [[index(expr)]] output index");
                }
                om.rt_color_idx = cv;
            }
            if (entry_.stage == AirStage::Vertex && om.kind == AirOutputKind::PointSize) {
                if (val.ssa) {
                    nir_def *ps = (val.ssa->bit_size == 16) ? nir_f2f32(&b_, val.ssa) : val.ssa;
                    if (ps->num_components > 1) ps = nir_channel(&b_, ps, 0);
                    psize_vals.push_back(ps);
                    psize_tid = val.type_id;
                }
                return true;
            }
            if (entry_.stage == AirStage::Vertex && om.kind == AirOutputKind::ClipDistance) {
                auto append_clip = [&](nir_def *cd) {
                    if (!cd) return;
                    if (cd->bit_size == 16) cd = nir_f2f32(&b_, cd);
                    for (unsigned ci = 0; ci < cd->num_components && clip_dists.size() < 8u; ++ci) {
                        clip_dists.push_back((cd->num_components > 1) ? nir_channel(&b_, cd, ci) : cd);
                    }
                };
                if (val.is_agg) {
                    for (const auto &el : val.agg) append_clip(el.ssa);
                } else {
                    append_clip(val.ssa);
                }
                return true;
            }
            if (!val.ssa) return true;
            nir_def *v = val.ssa;
            const uint32_t nc = v->num_components;
            const uint32_t wrmask = (1u << nc) - 1u;
            struct _nir_store_output_indices idx{};
            idx.range = 1;
            idx.write_mask = wrmask;
            idx.component = 0;
            idx.src_type = nir_alu_type_for(val.type_id);

            if (entry_.stage == AirStage::Vertex) {
                // On 32-bit I/O backends, 32-bit varying export widens sub-32-bit outputs;
                // interpolators are always 32-bit full registers (rN.c). Always widen <32-bit
                // VS outputs to 32-bit before store_output .
                if (compiler_opts_.widen_io_to_32 && v->bit_size < 32u) {
                    if (is_fp_type(val.type_id)) {
                        v = nir_f2f32(&b_, v);
                        idx.src_type = nir_type_float32;
                    } else if (v->bit_size == 1u) {
                        v = nir_b2i32(&b_, v);
                        idx.src_type = nir_type_uint32;
                    } else {
                        const bool is_signed_int =
                            starts_with(om.type_name, "char") || starts_with(om.type_name, "short");
                        v = is_signed_int ? nir_i2i32(&b_, v) : nir_u2u32(&b_, v);
                        idx.src_type = is_signed_int ? nir_type_int32 : nir_type_uint32;
                    }
                }
                if (om.kind == AirOutputKind::Position) {
                    idx.base = 0;
                    idx.io_semantics.location = VARYING_SLOT_POS;
                } else {
                    idx.base = static_cast<int>(next_vout++);
                    if (om.kind == AirOutputKind::PointSize) {
                        idx.io_semantics.location = VARYING_SLOT_PSIZ;
                    } else if (om.kind == AirOutputKind::Layer) {
                        idx.io_semantics.location = VARYING_SLOT_LAYER;
                    } else if (om.kind == AirOutputKind::ViewportIndex) {
                        idx.io_semantics.location = VARYING_SLOT_VIEWPORT;
                    } else {
                        uint32_t vloc = 0;
                        uint32_t parsed_locn = 0;
                        if (parse_user_locn_tag(om.stage_io_tag, parsed_locn)) {
                            if (parsed_locn >= 32u) {
                                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                            "vertex output varying location out of range: " + om.stage_io_tag);
                            }
                            vloc = parsed_locn;
                        } else {
                            while (explicit_vvars.count(next_vvar)) ++next_vvar;
                            if (next_vvar >= 32u) {
                                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                            "vertex shader exceeds 32 varying output slots");
                            }
                            vloc = next_vvar++;
                        }
                        idx.io_semantics.location = VARYING_SLOT_VAR0 + vloc;
                        if (starts_with(om.stage_io_tag, "user(") || starts_with(om.stage_io_tag, "generated(")) {
                            meta_.output_name_by_slot[idx.io_semantics.location] = om.stage_io_tag;
                        }
                    }
                }
                idx.io_semantics.num_slots = 1;
                meta_.output_compmask_by_slot[idx.io_semantics.location] = wrmask;
                _nir_build_store_output(&b_, v, nir_imm_int(&b_, 0), idx);
                b_.shader->num_outputs = std::max(b_.shader->num_outputs, static_cast<unsigned>(idx.base + 1));
                return true;
            }
            if (entry_.stage == AirStage::Fragment) {
                // Dense idx.base (0, 1, 2, ...) prevents zero-initialized slot holes whose slot==0
                // collides with FRAG_RESULT_DEPTH (0) inside fragment output slot lookup!
                if (om.kind == AirOutputKind::RenderTarget) {
                    if (!is_fp_type(val.type_id)) {
                        const bool is_signed_int =
                            starts_with(om.type_name, "char") ||
                            starts_with(om.type_name, "short") ||
                            starts_with(om.type_name, "int");
                        if (v->bit_size == 1u) {
                            v = nir_b2i32(&b_, v);
                            idx.src_type = nir_type_uint32;
                        } else if (v->bit_size == 8u) {
                            v = is_signed_int ? nir_i2i32(&b_, v) : nir_u2u32(&b_, v);
                            idx.src_type = is_signed_int ? nir_type_int32 : nir_type_uint32;
                        } else if (is_signed_int) {
                            idx.src_type = static_cast<nir_alu_type>(nir_type_int | v->bit_size);
                        }
                    }
                    idx.base = static_cast<int>(next_fout++);
                    if (om.rt_index == 0u && om.rt_color_idx == 1u) {
                        idx.io_semantics.location = FRAG_RESULT_DUAL_SRC_BLEND;
                        idx.io_semantics.dual_source_blend_index = 1;
                    } else {
                        idx.io_semantics.location = FRAG_RESULT_DATA0 + om.rt_index;
                        idx.io_semantics.dual_source_blend_index = om.rt_color_idx;
                    }
                } else if (om.kind == AirOutputKind::Depth) {
                    idx.base = static_cast<int>(next_fout++);
                    idx.io_semantics.location = FRAG_RESULT_DEPTH;
                    if (om.depth_qualifier == AirDepthQualifier::Greater) {
                        b_.shader->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_GREATER;
                    } else if (om.depth_qualifier == AirDepthQualifier::Less) {
                        b_.shader->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_LESS;
                    } else {
                        b_.shader->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
                    }
                } else if (om.kind == AirOutputKind::SampleMask) {
                    idx.base = static_cast<int>(next_fout++);
                    idx.io_semantics.location = FRAG_RESULT_SAMPLE_MASK;
                } else if (om.kind == AirOutputKind::Stencil) {
                    idx.base = static_cast<int>(next_fout++);
                    idx.io_semantics.location = FRAG_RESULT_STENCIL;
                } else {
                    return true;
                }
                idx.io_semantics.num_slots = 1;
                meta_.output_compmask_by_slot[idx.io_semantics.location] = wrmask;
                _nir_build_store_output(&b_, v, nir_imm_int(&b_, 0), idx);
                b_.shader->num_outputs = std::max(b_.shader->num_outputs, static_cast<unsigned>(idx.base + 1));
                return true;
            }
            return true;
        };

        if (ret_val.is_agg) {
            for (const auto &om : outputs_list) {
                if (om.struct_elem_index < ret_val.agg.size()) {
                    if (!emit_one(om, ret_val.agg[om.struct_elem_index])) return false;
                }
            }
        } else if (!outputs_list.empty()) {
            if (!emit_one(outputs_list[0], ret_val)) return false;
        }

        if (entry_.stage == AirStage::Vertex && !psize_vals.empty()) {
            // Coalesce multiple [[point_size]] struct fields (e.g., QuartzCore point_size_per +
            // point_size_lin) into a single VARYING_SLOT_PSIZ output!
            nir_def *ps = psize_vals[0];
            for (size_t pi = 1; pi < psize_vals.size(); ++pi) {
                nir_def *cand = psize_vals[pi];
                ps = nir_bcsel(&b_, nir_flt(&b_, nir_imm_float(&b_, 0.0f), ps), ps, cand);
            }
            struct _nir_store_output_indices idx{};
            idx.base = static_cast<int>(next_vout++);
            idx.range = 1;
            idx.write_mask = 0x1u;
            idx.component = 0;
            idx.src_type = psize_tid ? nir_alu_type_for(psize_tid) : nir_type_float32;
            idx.io_semantics.location = VARYING_SLOT_PSIZ;
            idx.io_semantics.num_slots = 1;
            meta_.output_compmask_by_slot[VARYING_SLOT_PSIZ] = 0x1u;
            _nir_build_store_output(&b_, ps, nir_imm_int(&b_, 0), idx);
            b_.shader->num_outputs = std::max(b_.shader->num_outputs, static_cast<unsigned>(idx.base + 1));
        }

        if (entry_.stage == AirStage::Vertex && !clip_dists.empty()) {
            const uint32_t total_clips = static_cast<uint32_t>(std::min<size_t>(clip_dists.size(), 8u));
            b_.shader->info.clip_distance_array_size = static_cast<uint8_t>(total_clips);
            for (uint32_t grp = 0; grp * 4u < total_clips; ++grp) {
                const uint32_t cnt = std::min<uint32_t>(4u, total_clips - grp * 4u);
                nir_def *vec = (cnt == 1u) ? clip_dists[grp * 4u] : nir_vec(&b_, &clip_dists[grp * 4u], cnt);
                const uint32_t wrmask = (1u << cnt) - 1u;
                struct _nir_store_output_indices idx{};
                idx.base = static_cast<int>(next_vout++);
                idx.range = 1;
                idx.write_mask = wrmask;
                idx.component = 0;
                idx.src_type = nir_type_float32;
                idx.io_semantics.location = (grp == 0u) ? VARYING_SLOT_CLIP_DIST0 : VARYING_SLOT_CLIP_DIST1;
                idx.io_semantics.num_slots = 1;
                meta_.output_compmask_by_slot[idx.io_semantics.location] = wrmask;
                _nir_build_store_output(&b_, vec, nir_imm_int(&b_, 0), idx);
                b_.shader->num_outputs = std::max(b_.shader->num_outputs, static_cast<unsigned>(idx.base + 1));
            }
        }
        return true;
    }

bool AirToNirLowerer::lower_non_term_inst(const AirFunction &fn, const AirInst &inst, std::unordered_map<uint32_t, AirVal> &vals) {
        // Metal Shading Language allows FP contraction (fmul+fadd -> fma/mad) by default even
        // when fast_math is disabled (#pragma STDC FP_CONTRACT ON), matching SPIR-V/Vulkan unless
        // NoContraction is explicitly requested. Keep nir_fp_no_reassoc | nir_fp_no_transform when
        // fast_math is off, without setting nir_fp_no_contract so backend fuses FMA.
        static constexpr nir_fp_math_control kNoFastMathAllowContract =
            static_cast<nir_fp_math_control>(nir_fp_no_reassoc | nir_fp_no_transform);
        b_.fp_math_ctrl = (inst.flags != 0 || cur_mod_->fast_math_enabled)
            ? nir_fp_fast_math
            : kNoFastMathAllowContract;
        AirVal res;
        res.type_id = inst.type_id;

        switch (inst.kind) {
            case InstKind::Phi:
                // Handled by CFG phi temp variables!
                return true;
            case InstKind::BinOp: {
                AirVal lv = get_val(fn, vals, inst.operands[0]);
                AirVal rv = get_val(fn, vals, inst.operands[1]);
                const bool matrix = is_simd_matrix_type(inst.type_id); // thread_elements() arithmetic
                if (matrix) {
                    lv.ssa = simd_matrix_lane(lv);
                    rv.ssa = simd_matrix_lane(rv);
                }
                if (!lv.ssa || !rv.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "BinOp missing SSA operand");
                nir_def *a = lv.ssa, *c = rv.ssa;
                const bool bf = is_bfloat_type(inst.type_id);
                const bool fp = is_fp_type(inst.type_id);
                if (fp) {
                    if (bf) {
                        a = nir_bf2f(&b_, a);
                        c = nir_bf2f(&b_, c);
                    }
                    nir_def *r = nullptr;
                    switch (inst.opcode) {
                        case 0: r = nir_fadd(&b_, a, c); break;
                        case 1: r = nir_fsub(&b_, a, c); break;
                        case 2: r = nir_fmul(&b_, a, c); break;
                        case 3: case 4: r = nir_fdiv(&b_, a, c); break;
                        case 5: case 6: r = nir_frem(&b_, a, c); break;
                        default: return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported FP BinOp " + std::to_string(inst.opcode));
                    }
                    res.ssa = bf ? air_to_nir_f32_to_bfloat_rte(&b_, r) : r;
                } else {
                    switch (inst.opcode) {
                        case 0:  res.ssa = nir_iadd(&b_, a, c); break;
                        case 1:  res.ssa = nir_isub(&b_, a, c); break;
                        case 2:  res.ssa = nir_imul(&b_, a, c); break;
                        case 3:  res.ssa = nir_udiv(&b_, a, c); break;
                        case 4:  res.ssa = nir_idiv(&b_, a, c); break;
                        case 5:  res.ssa = nir_umod(&b_, a, c); break;
                        case 6:  res.ssa = nir_irem(&b_, a, c); break;
                        case 7:  res.ssa = nir_ishl(&b_, a, as_u32(c)); break;
                        case 8:  res.ssa = nir_ushr(&b_, a, as_u32(c)); break;
                        case 9:  res.ssa = nir_ishr(&b_, a, as_u32(c)); break;
                        case 10: res.ssa = nir_iand(&b_, a, c); break;
                        case 11: res.ssa = nir_ior(&b_, a, c); break;
                        case 12: res.ssa = nir_ixor(&b_, a, c); break;
                        default: return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported Int BinOp " + std::to_string(inst.opcode));
                    }
                }
                if (matrix) {
                    res.is_cmat = simd_matrix_elem(inst.type_id, res.cmat_elem);
                    res.cmat_is_signed = lv.cmat_is_signed;
                    res.cmat_lane = std::exchange(res.ssa, nullptr);
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::UnOp: {
                AirVal av = get_val(fn, vals, inst.operands[0]);
                const bool matrix = is_simd_matrix_type(inst.type_id);
                if (matrix) av.ssa = simd_matrix_lane(av);
                if (!av.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "UnOp missing SSA operand");
                if (inst.opcode == 0) {
                    res.ssa = is_bfloat_type(inst.type_id)
                                  ? nir_ixor(&b_, av.ssa, nir_imm_intN_t(&b_, 0x8000u, 16))
                                  : nir_fneg(&b_, av.ssa);
                    if (matrix) {
                        res.is_cmat = simd_matrix_elem(inst.type_id, res.cmat_elem);
                        res.cmat_lane = std::exchange(res.ssa, nullptr);
                    }
                    vals[inst.value_id] = std::move(res);
                    return true;
                }
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported UnOp " + std::to_string(inst.opcode));
            }
            case InstKind::Cast: {
                AirVal sv = get_val(fn, vals, inst.operands[0]);
                if (!lower_cast_val(sv, inst.type_id, inst.opcode, res)) return false;
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Cmp: {
                AirVal lv = get_val(fn, vals, inst.operands[0]);
                AirVal rv = get_val(fn, vals, inst.operands[1]);
                if (lv.is_ptr && rv.is_ptr) {
                    // null pointer check: Check null_tex_cond FIRST before recursing into Selected leaves!
                    auto ptr_is_null = [&](auto &self, const PointerRef &p) -> nir_def * {
                        if (p.null_tex_cond) return p.null_tex_cond;
                        switch (p.kind) {
                            case PtrKind::Invalid:
                                return nir_imm_true(&b_);
                            case PtrKind::Texture:
                                return nir_imm_bool(&b_, p.is_null_tex);
                            case PtrKind::GlobalAddr:
                                return nir_ieq_imm(&b_, effective_global_va(p), 0);
                            case PtrKind::DeviceBuffer:
                            case PtrKind::ConstantBuffer:
                            case PtrKind::ArgumentBuffer: {
                                if (nir_def *va = materialize_buffer_va(p)) {
                                    return nir_ieq_imm(&b_, va, 0);
                                }
                                /* An unbound slot points at a zero page; only its length tells. */
                                if (opts_.bindless && p.metal_index < 31u) {
                                    nir_def *buf = make_bindless_handle(stage_desc_set(), p.desc_slot);
                                    return nir_ieq_imm(&b_, nir_get_ssbo_size(&b_, 32, buf), 0);
                                }
                                return nullptr;
                            }
                            case PtrKind::LocalAlloca:
                            case PtrKind::ConstGlobalData:
                            case PtrKind::FuncConstGlobal:
                            case PtrKind::FunctionRef:
                            case PtrKind::InlineSampler:
                            case PtrKind::ThreadgroupBuffer:
                                return nir_imm_false(&b_);
                            case PtrKind::Selected: {
                                if (!p.sel_cond || !p.sel_true || !p.sel_false) return nullptr;
                                nir_def *tn = self(self, *p.sel_true);
                                nir_def *fn_c = self(self, *p.sel_false);
                                if (!tn || !fn_c) return nullptr;
                                return nir_bcsel(&b_, p.sel_cond, tn, fn_c);
                            }
                            default:
                                return nullptr;
                        }
                    };
                    if (inst.opcode == 32 || inst.opcode == 33) {
                        const bool is_ne = (inst.opcode == 33);
                        auto cmp_ptrs_eq = [&](auto &self, const PointerRef &a, const PointerRef &b) -> nir_def * {
                            if (a.kind == PtrKind::Invalid && b.kind == PtrKind::Invalid) {
                                return nir_imm_true(&b_);
                            }
                            if (a.kind == PtrKind::Invalid) return ptr_is_null(ptr_is_null, b);
                            if (b.kind == PtrKind::Invalid) return ptr_is_null(ptr_is_null, a);
                            if (a.kind == PtrKind::Selected && a.sel_cond && a.sel_true && a.sel_false) {
                                PointerRef at = *a.sel_true, af = *a.sel_false;
                                if (!at.byte_offset) at.byte_offset = a.byte_offset;
                                if (!af.byte_offset) af.byte_offset = a.byte_offset;
                                nir_def *te = self(self, at, b);
                                nir_def *fe = self(self, af, b);
                                if (!te || !fe) return nullptr;
                                nir_def *sel = nir_bcsel(&b_, a.sel_cond, te, fe);
                                if (a.null_tex_cond) {
                                    nir_def *bn = ptr_is_null(ptr_is_null, b);
                                    if (!bn) return nullptr;
                                    sel = nir_bcsel(&b_, a.null_tex_cond, bn, sel);
                                }
                                return sel;
                            }
                            if (b.kind == PtrKind::Selected && b.sel_cond && b.sel_true && b.sel_false) {
                                PointerRef bt = *b.sel_true, bf = *b.sel_false;
                                if (!bt.byte_offset) bt.byte_offset = b.byte_offset;
                                if (!bf.byte_offset) bf.byte_offset = b.byte_offset;
                                nir_def *te = self(self, a, bt);
                                nir_def *fe = self(self, a, bf);
                                if (!te || !fe) return nullptr;
                                nir_def *sel = nir_bcsel(&b_, b.sel_cond, te, fe);
                                if (b.null_tex_cond) {
                                    nir_def *an = ptr_is_null(ptr_is_null, a);
                                    if (!an) return nullptr;
                                    sel = nir_bcsel(&b_, b.null_tex_cond, an, sel);
                                }
                                return sel;
                            }
                            nir_def *base_eq = nullptr;
                            if (a.kind == PtrKind::GlobalAddr && b.kind == PtrKind::GlobalAddr) {
                                base_eq = nir_ieq(&b_, effective_global_va(a), effective_global_va(b));
                            } else if (ptr_same_storage_base(a, b)) {
                                nir_def *lo = a.byte_offset ? a.byte_offset : nir_imm_int(&b_, 0);
                                nir_def *ro = b.byte_offset ? b.byte_offset : nir_imm_int(&b_, 0);
                                base_eq = nir_ieq(&b_, lo, ro);
                            } else if (can_materialize_buffer_va(a) && can_materialize_buffer_va(b)) {
                                nir_def *va_a = materialize_buffer_va(a);
                                nir_def *va_b = materialize_buffer_va(b);
                                if (va_a && va_b) {
                                    base_eq = nir_ieq(&b_, va_a, va_b);
                                }
                            } else if ((a.kind == PtrKind::LocalAlloca && b.kind == PtrKind::LocalAlloca &&
                                        a.local_var && b.local_var && a.local_var != b.local_var) ||
                                       (a.kind == PtrKind::ConstGlobalData && b.kind == PtrKind::ConstGlobalData &&
                                        a.metal_index != b.metal_index) ||
                                       (a.kind == PtrKind::LocalAlloca && b.kind != PtrKind::LocalAlloca) ||
                                       (b.kind == PtrKind::LocalAlloca && a.kind != PtrKind::LocalAlloca)) {
                                base_eq = nir_imm_false(&b_);
                            }
                            if (!base_eq) return nullptr;
                            if (a.null_tex_cond || b.null_tex_cond) {
                                nir_def *an = a.null_tex_cond ? a.null_tex_cond : nir_imm_false(&b_);
                                nir_def *bn = b.null_tex_cond ? b.null_tex_cond : nir_imm_false(&b_);
                                nir_def *both_null = nir_iand(&b_, an, bn);
                                nir_def *either_null = nir_ior(&b_, an, bn);
                                return nir_bcsel(&b_, either_null, both_null, base_eq);
                            }
                            return base_eq;
                        };
                        if (nir_def *eq = cmp_ptrs_eq(cmp_ptrs_eq, lv.ptr, rv.ptr)) {
                            res.ssa = is_ne ? nir_inot(&b_, eq) : eq;
                            vals[inst.value_id] = std::move(res);
                            return true;
                        }
                    }
                    if (inst.opcode >= 34 && inst.opcode <= 41 &&
                        (ptr_same_storage_base(lv.ptr, rv.ptr) ||
                         (can_materialize_buffer_va(lv.ptr) && can_materialize_buffer_va(rv.ptr)))) {
                        nir_def *lo = nullptr;
                        nir_def *ro = nullptr;
                        if (ptr_same_storage_base(lv.ptr, rv.ptr)) {
                            lo = lv.ptr.byte_offset ? lv.ptr.byte_offset : nir_imm_int(&b_, 0);
                            ro = rv.ptr.byte_offset ? rv.ptr.byte_offset : nir_imm_int(&b_, 0);
                        } else {
                            lo = materialize_buffer_va(lv.ptr);
                            ro = materialize_buffer_va(rv.ptr);
                        }
                        if (lo && ro) {
                            switch (inst.opcode) {
                                case 34: res.ssa = nir_ult(&b_, ro, lo); break;
                                case 35: res.ssa = nir_uge(&b_, lo, ro); break;
                                case 36: res.ssa = nir_ult(&b_, lo, ro); break;
                                case 37: res.ssa = nir_uge(&b_, ro, lo); break;
                                case 38: res.ssa = nir_ilt(&b_, ro, lo); break;
                                case 39: res.ssa = nir_ige(&b_, lo, ro); break;
                                case 40: res.ssa = nir_ilt(&b_, lo, ro); break;
                                case 41: res.ssa = nir_ige(&b_, ro, lo); break;
                                default: break;
                            }
                            vals[inst.value_id] = std::move(res);
                            return true;
                        }
                    }
                }
                if (!lv.ssa || !rv.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "Cmp missing SSA operand");
                nir_def *a = lv.ssa, *c = rv.ssa;
                if (inst.opcode <= 15u && (is_bfloat_type(lv.type_id) || is_bfloat_type(rv.type_id))) {
                    a = nir_bf2f(&b_, a);
                    c = nir_bf2f(&b_, c);
                }
                const uint32_t nc = a->num_components;
                switch (inst.opcode) {
                    case 0:  res.ssa = nir_imm_zero(&b_, nc, 1); break;
                    case 1:  res.ssa = nir_feq(&b_, a, c); break;
                    case 2:  res.ssa = nir_flt(&b_, c, a); break;
                    case 3:  res.ssa = nir_fge(&b_, a, c); break;
                    case 4:  res.ssa = nir_flt(&b_, a, c); break;
                    case 5:  res.ssa = nir_fge(&b_, c, a); break;
                    case 6:  res.ssa = nir_iand(&b_, nir_fneu(&b_, a, c), nir_iand(&b_, nir_feq(&b_, a, a), nir_feq(&b_, c, c))); break;
                    case 7:  res.ssa = nir_iand(&b_, nir_feq(&b_, a, a), nir_feq(&b_, c, c)); break;
                    case 8:  res.ssa = nir_ior(&b_, nir_fneu(&b_, a, a), nir_fneu(&b_, c, c)); break;
                    case 9:  res.ssa = nir_ior(&b_, nir_feq(&b_, a, c), nir_ior(&b_, nir_fneu(&b_, a, a), nir_fneu(&b_, c, c))); break;
                    case 10: res.ssa = nir_inot(&b_, nir_fge(&b_, c, a)); break;
                    case 11: res.ssa = nir_inot(&b_, nir_flt(&b_, a, c)); break;
                    case 12: res.ssa = nir_inot(&b_, nir_fge(&b_, a, c)); break;
                    case 13: res.ssa = nir_inot(&b_, nir_flt(&b_, c, a)); break;
                    case 14: res.ssa = nir_fneu(&b_, a, c); break;
                    case 15: res.ssa = nir_imm_true(&b_); break;
                    case 32: res.ssa = nir_ieq(&b_, a, c); break;
                    case 33: res.ssa = nir_ine(&b_, a, c); break;
                    case 34: res.ssa = nir_ult(&b_, c, a); break;
                    case 35: res.ssa = nir_uge(&b_, a, c); break;
                    case 36: res.ssa = nir_ult(&b_, a, c); break;
                    case 37: res.ssa = nir_uge(&b_, c, a); break;
                    case 38: res.ssa = nir_ilt(&b_, c, a); break;
                    case 39: res.ssa = nir_ige(&b_, a, c); break;
                    case 40: res.ssa = nir_ilt(&b_, a, c); break;
                    case 41: res.ssa = nir_ige(&b_, c, a); break;
                    default: return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported Cmp predicate " + std::to_string(inst.opcode));
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Select: {
                AirVal cv = get_val(fn, vals, inst.operands[0]);
                AirVal tv = get_val(fn, vals, inst.operands[1]);
                AirVal fv = get_val(fn, vals, inst.operands[2]);
                if (!cv.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "Select missing cond");
                auto select_air_val = [&](auto &self, nir_def *cond, const AirVal &tval,
                                          const AirVal &fval, AirVal &out_v) -> bool {
                    out_v = AirVal{};
                    out_v.type_id = tval.type_id ? tval.type_id : fval.type_id;
                    bool bval = false;
                    if (eval_const_bool(cond, bval)) {
                        out_v = bval ? tval : fval;
                        return true;
                    }
                    if (tval.is_ptr && fval.is_ptr) {
                        if (tval.ptr.kind == PtrKind::Texture && fval.ptr.kind == PtrKind::Texture &&
                            (tval.ptr.is_null_tex || fval.ptr.is_null_tex)) {
                            out_v = tval.ptr.is_null_tex ? fval : tval;
                            nir_def *tn = tval.ptr.null_tex_cond ? tval.ptr.null_tex_cond : nir_imm_bool(&b_, tval.ptr.is_null_tex);
                            nir_def *fn_c = fval.ptr.null_tex_cond ? fval.ptr.null_tex_cond : nir_imm_bool(&b_, fval.ptr.is_null_tex);
                            out_v.ptr.is_null_tex = tval.ptr.is_null_tex && fval.ptr.is_null_tex;
                            out_v.ptr.null_tex_cond = nir_bcsel(&b_, cond, tn, fn_c);
                            return true;
                        }
                        if (tval.ptr.kind == PtrKind::Invalid && fval.ptr.kind == PtrKind::Invalid) {
                            out_v = tval;
                            return true;
                        }
                        if (tval.ptr.kind == PtrKind::GlobalAddr && fval.ptr.kind == PtrKind::GlobalAddr) {
                            out_v = tval;
                            out_v.ptr.global_va = nir_bcsel(&b_, cond, effective_global_va(tval.ptr), effective_global_va(fval.ptr));
                            out_v.ptr.byte_offset = nir_imm_int(&b_, 0);
                            out_v.ptr.null_tex_cond = nullptr;
                            out_v.ptr.is_constant_space = (tval.ptr.is_constant_space && fval.ptr.is_constant_space);
                            return true;
                        }
                        if (tval.ptr.kind == PtrKind::GlobalAddr && fval.ptr.kind == PtrKind::Invalid) {
                            out_v = tval;
                            out_v.ptr.global_va = nir_bcsel(&b_, cond, effective_global_va(tval.ptr), nir_imm_int64(&b_, 0));
                            out_v.ptr.byte_offset = nir_imm_int(&b_, 0);
                            out_v.ptr.null_tex_cond = nullptr;
                            return true;
                        }
                        if (fval.ptr.kind == PtrKind::GlobalAddr && tval.ptr.kind == PtrKind::Invalid) {
                            out_v = fval;
                            out_v.ptr.global_va = nir_bcsel(&b_, cond, nir_imm_int64(&b_, 0), effective_global_va(fval.ptr));
                            out_v.ptr.byte_offset = nir_imm_int(&b_, 0);
                            out_v.ptr.null_tex_cond = nullptr;
                            return true;
                        }
                        // Preserve nullability for `c ? nullptr : &x` and `c ? &x : nullptr`!
                        if (tval.ptr.kind == PtrKind::Invalid && fval.ptr.kind != PtrKind::Invalid) {
                            out_v = fval;
                            nir_def *fn_c = fval.ptr.null_tex_cond ? fval.ptr.null_tex_cond : nir_imm_bool(&b_, fval.ptr.is_null_tex);
                            out_v.ptr.null_tex_cond = nir_bcsel(&b_, cond, nir_imm_true(&b_), fn_c);
                            return true;
                        }
                        if (fval.ptr.kind == PtrKind::Invalid && tval.ptr.kind != PtrKind::Invalid) {
                            out_v = tval;
                            nir_def *tn = tval.ptr.null_tex_cond ? tval.ptr.null_tex_cond : nir_imm_bool(&b_, tval.ptr.is_null_tex);
                            out_v.ptr.null_tex_cond = nir_bcsel(&b_, cond, tn, nir_imm_true(&b_));
                            return true;
                        }
                        // frontend invariant.3: Use combine_selected_ptrs() so distinct Selected trees/ArgBufs never collapse
                        // and GlobalAddr/byte_offset/null_tex_cond are all consistently combined.
                        out_v.is_ptr = true;
                        out_v.ptr = combine_selected_ptrs(cond, tval.ptr, fval.ptr, tval.ptr.pointee_tid);
                        return true;
                    }
                    if (tval.is_cmat || fval.is_cmat) {
                        nir_def *t = simd_matrix_lane(tval), *f = simd_matrix_lane(fval);
                        if (!t || !f || t->bit_size != f->bit_size)
                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "Select of a matrix and another value");
                        const AirVal &matrix = tval.is_cmat ? tval : fval;
                        out_v.is_cmat = true;
                        out_v.cmat_elem = matrix.cmat_elem;
                        out_v.cmat_is_signed = matrix.cmat_is_signed;
                        out_v.cmat_lane = nir_bcsel(&b_, cond, t, f);
                        return true;
                    }
                    if (tval.is_agg && fval.is_agg && tval.agg.size() == fval.agg.size()) {
                        out_v.is_agg = true;
                        out_v.agg.resize(tval.agg.size());
                        for (size_t fi = 0; fi < tval.agg.size(); ++fi) {
                            if (!self(self, cond, tval.agg[fi], fval.agg[fi], out_v.agg[fi])) return false;
                        }
                        return true;
                    }
                    if (!tval.ssa || !fval.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "Select missing SSA operands");
                    out_v.ssa = nir_bcsel(&b_, cond, tval.ssa, fval.ssa);
                    return true;
                };
                if (!select_air_val(select_air_val, cv.ssa, tv, fv, res)) return false;
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::ExtractElement: {
                AirVal vv = get_val(fn, vals, inst.operands[0]);
                AirVal iv = get_val(fn, vals, inst.operands[1]);
                if (!iv.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractElement missing operands");
                const AirConstant *ic = cur_mod_->lookup_constant(&fn, inst.operands[1]);
                if (vv.is_cmat) {
                    // Elements 2..63 belong to nobody.
                    nir_def *lane = simd_matrix_lane(vv);
                    if (!lane) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractElement of a matrix");
                    res.ssa = nir_vector_extract(&b_, lane, nir_umin(&b_, as_u32(iv.ssa), nir_imm_int(&b_, 1)));
                    vals[inst.value_id] = std::move(res);
                    return true;
                }
                if (vv.is_agg && !vv.agg.empty()) {
                    if (ic && ic->kind == ValueKind::ConstInt && ic->int_val >= 0 &&
                        static_cast<size_t>(ic->int_val) < vv.agg.size()) {
                        res = vv.agg[static_cast<size_t>(ic->int_val)];
                    } else if (ic && ic->kind == ValueKind::ConstNull) {
                        res = vv.agg[0];
                    } else {
                        nir_def *idx_u = as_u32(iv.ssa);
                        nir_def *acc = vv.agg.back().ssa;
                        if (!acc) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractElement missing wide-vector lane");
                        for (size_t k = vv.agg.size() - 1; k > 0; --k) {
                            const size_t lane = k - 1;
                            if (!vv.agg[lane].ssa) {
                                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractElement missing wide-vector lane");
                            }
                            acc = nir_bcsel(&b_, nir_ieq_imm(&b_, idx_u, static_cast<int>(lane)),
                                            vv.agg[lane].ssa, acc);
                        }
                        res.ssa = acc;
                    }
                    vals[inst.value_id] = std::move(res);
                    return true;
                }
                if (!vv.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractElement missing operands");
                if (ic && ic->kind == ValueKind::ConstInt && ic->int_val < vv.ssa->num_components) {
                    res.ssa = nir_channel(&b_, vv.ssa, static_cast<unsigned>(ic->int_val));
                } else if (ic && ic->kind == ValueKind::ConstNull) {
                    res.ssa = nir_channel(&b_, vv.ssa, 0);
                } else {
                    res.ssa = nir_vector_extract(&b_, vv.ssa, as_u32(iv.ssa));
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::InsertElement: {
                AirVal vv = get_val(fn, vals, inst.operands[0]);
                AirVal ev = get_val(fn, vals, inst.operands[1]);
                AirVal iv = get_val(fn, vals, inst.operands[2]);
                if (!ev.ssa || !iv.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "InsertElement missing operands");
                const AirConstant *ic = cur_mod_->lookup_constant(&fn, inst.operands[2]);
                if (is_simd_matrix_type(inst.type_id)) {
                    nir_def *lane = simd_matrix_lane(vv);
                    if (!lane || lane->bit_size != ev.ssa->bit_size)
                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "InsertElement into a matrix");
                    res.is_cmat = simd_matrix_elem(inst.type_id, res.cmat_elem);
                    res.cmat_is_signed = vv.cmat_is_signed;
                    if (ic && (ic->kind == ValueKind::ConstInt || ic->kind == ValueKind::ConstNull)) {
                        const uint64_t idx = (ic->kind == ValueKind::ConstInt) ? ic->int_val : 0u;
                        res.cmat_lane =
                            idx < 2u ? nir_vector_insert_imm(&b_, lane, ev.ssa, static_cast<unsigned>(idx)) : lane;
                    } else {
                        nir_def *idx_u = as_u32(iv.ssa);
                        res.cmat_lane = nir_bcsel(&b_, nir_ult_imm(&b_, idx_u, 2),
                                                  nir_vector_insert(&b_, lane, ev.ssa, idx_u), lane);
                    }
                    vals[inst.value_id] = std::move(res);
                    return true;
                }
                if (vv.is_agg && !vv.agg.empty()) {
                    res.is_agg = true;
                    res.agg = vv.agg;
                    if (ic && (ic->kind == ValueKind::ConstInt || ic->kind == ValueKind::ConstNull)) {
                        const uint32_t lane = (ic->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(ic->int_val) : 0u;
                        if (lane < res.agg.size()) res.agg[lane] = ev;
                    } else {
                        nir_def *idx_u = as_u32(iv.ssa);
                        for (size_t k = 0; k < res.agg.size(); ++k) {
                            if (!res.agg[k].ssa) {
                                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "InsertElement missing wide-vector lane");
                            }
                            res.agg[k].ssa = nir_bcsel(&b_, nir_ieq_imm(&b_, idx_u, static_cast<int>(k)),
                                                       ev.ssa, res.agg[k].ssa);
                        }
                    }
                    vals[inst.value_id] = std::move(res);
                    return true;
                }
                if (!vv.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "InsertElement missing operands");
                if (ic && (ic->kind == ValueKind::ConstInt || ic->kind == ValueKind::ConstNull)) {
                    const uint32_t lane = (ic->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(ic->int_val) : 0u;
                    res.ssa = nir_vector_insert_imm(&b_, vv.ssa, ev.ssa, lane);
                } else {
                    res.ssa = nir_vector_insert(&b_, vv.ssa, ev.ssa, as_u32(iv.ssa));
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::ShuffleVector: {
                AirVal v1 = get_val(fn, vals, inst.operands[0]);
                AirVal v2 = get_val(fn, vals, inst.operands[1]);
                nir_def *cmat1 = v1.is_cmat ? simd_matrix_lane(v1) : nullptr;
                nir_def *cmat2 = v2.is_cmat ? simd_matrix_lane(v2) : nullptr;
                if (!v1.ssa && !v1.is_agg && !cmat1) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ShuffleVector missing v1");
                const AirConstant *mc = cur_mod_->lookup_constant(&fn, inst.operands[2]);
                const uint32_t n1 = v1.is_cmat ? 64u
                                    : v1.is_agg ? static_cast<uint32_t>(v1.agg.size())
                                                : v1.ssa->num_components;
                const uint32_t n2 = v2.is_cmat ? 64u
                                    : v2.is_agg ? static_cast<uint32_t>(v2.agg.size())
                                                : (v2.ssa ? v2.ssa->num_components : 0u);
                const uint32_t bs = cmat1 ? cmat1->bit_size
                                    : (v1.is_agg && !v1.agg.empty() && v1.agg[0].ssa)
                                        ? v1.agg[0].ssa->bit_size
                                        : (v1.ssa ? v1.ssa->bit_size : 32u);
                uint32_t out_n = 1;
                uint32_t elem_tid = 0u;
                if (inst.type_id < cur_mod_->types.size() && cur_mod_->types[inst.type_id].kind == TypeKind::Vector) {
                    out_n = static_cast<uint32_t>(cur_mod_->types[inst.type_id].count);
                    elem_tid = cur_mod_->types[inst.type_id].elem_type;
                }
                if (out_n > 256u) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ShuffleVector output width exceeds 256");
                }
                bool invalid_cmat_lane = false;
                auto pick_lane = [&](uint32_t i) -> nir_def * {
                    int64_t idx = 0;
                    bool is_undef = false;
                    if (!mc || mc->kind == ValueKind::ConstNull) {
                        idx = 0;
                    } else if (mc->kind == ValueKind::ConstUndef || mc->kind == ValueKind::ConstPoison) {
                        is_undef = true;
                    } else if (mc->kind == ValueKind::ConstDataSeq && i < mc->data.size()) {
                        idx = static_cast<int32_t>(mc->data[i]);
                    } else if (mc->kind == ValueKind::ConstAggregate && i < mc->elems.size()) {
                        const AirConstant *ec = cur_mod_->lookup_constant(&fn, mc->elems[i]);
                        if (!ec || ec->kind == ValueKind::ConstNull) idx = 0;
                        else if (ec->kind == ValueKind::ConstInt) idx = static_cast<int32_t>(ec->int_val);
                        else is_undef = true;
                    }
                    if (is_undef || idx < 0) return nir_undef(&b_, 1, bs);
                    const uint32_t uidx = static_cast<uint32_t>(idx);
                    if (uidx < n1) {
                        if (v1.is_cmat) {
                            if (uidx >= 2u) { invalid_cmat_lane = true; return nullptr; }
                            return nir_channel(&b_, cmat1, uidx);
                        }
                        if (v1.is_agg) return v1.agg[uidx].ssa ? v1.agg[uidx].ssa : nir_undef(&b_, 1, bs);
                        return nir_channel(&b_, v1.ssa, uidx);
                    }
                    if (uidx - n1 < n2) {
                        const uint32_t j = uidx - n1;
                        if (v2.is_cmat) {
                            if (j >= 2u) { invalid_cmat_lane = true; return nullptr; }
                            return nir_channel(&b_, cmat2, j);
                        }
                        if (v2.is_agg) return v2.agg[j].ssa ? v2.agg[j].ssa : nir_undef(&b_, 1, bs);
                        if (v2.ssa) return nir_channel(&b_, v2.ssa, j);
                    }
                    return nir_undef(&b_, 1, bs);
                };
                if (is_simd_matrix_type(inst.type_id)) {
                    nir_def *lanes[2] = {pick_lane(0), pick_lane(1)};
                    if (invalid_cmat_lane || !lanes[0] || !lanes[1]) {
                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ShuffleVector reads unowned matrix element");
                    }
                    res.is_cmat = simd_matrix_elem(inst.type_id, res.cmat_elem);
                    res.cmat_is_signed = v1.is_cmat ? v1.cmat_is_signed : (v2.is_cmat ? v2.cmat_is_signed : true);
                    res.cmat_lane = nir_vec2(&b_, lanes[0], lanes[1]);
                } else if (out_n > 16u) {
                    res.is_agg = true;
                    res.agg.reserve(out_n);
                    for (uint32_t i = 0; i < out_n; ++i) {
                        AirVal lv;
                        lv.type_id = elem_tid;
                        lv.ssa = pick_lane(i);
                        if (invalid_cmat_lane || !lv.ssa) {
                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ShuffleVector reads unowned matrix element");
                        }
                        res.agg.push_back(std::move(lv));
                    }
                } else {
                    nir_def *lanes[16];
                    for (uint32_t i = 0; i < out_n; ++i) {
                        lanes[i] = pick_lane(i);
                        if (invalid_cmat_lane || !lanes[i]) {
                            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ShuffleVector reads unowned matrix element");
                        }
                    }
                    res.ssa = (out_n == 1) ? lanes[0] : nir_vec(&b_, lanes, out_n);
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::ExtractValue: {
                AirVal cur = get_val(fn, vals, inst.operands[0]);
                for (uint32_t idx : inst.indices) {
                    if (!cur.is_agg || idx >= cur.agg.size()) {
                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractValue index out of range");
                    }
                    AirVal next = std::move(cur.agg[idx]);
                    cur = std::move(next);
                }
                vals[inst.value_id] = std::move(cur);
                return true;
            }
            case InstKind::InsertValue: {
                AirVal agg = get_val(fn, vals, inst.operands[0]);
                AirVal ins = get_val(fn, vals, inst.operands[1]);
                if (!agg.is_agg) agg = make_zero_val(inst.type_id);
                AirVal *cur = &agg;
                for (size_t k = 0; k < inst.indices.size(); ++k) {
                    const uint32_t idx = inst.indices[k];
                    if (!cur->is_agg || idx >= cur->agg.size()) {
                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "InsertValue index out of range");
                    }
                    cur = &cur->agg[idx];
                }
                *cur = std::move(ins);
                vals[inst.value_id] = std::move(agg);
                return true;
            }
            case InstKind::Alloca: {
                const uint32_t atid = inst.aux_type_id;
                res.is_ptr = true;
                res.ptr.kind = PtrKind::LocalAlloca;
                res.ptr.pointee_tid = atid;
                res.ptr.byte_offset = nir_imm_int(&b_, 0);
                // Only use typed scalar/array NIR variable if ALL uses are direct same-type loads/stores
                // (never bitcasted, passed to helper calls, GEP'd to sub-fields, or merged via PHI/Select).
                bool pure_scalar_uses = true;
                bool pure_array_uses = true;
                std::unordered_set<uint32_t> elem_geps;
                const uint32_t arr_elem_tid = (atid < cur_mod_->types.size() && cur_mod_->types[atid].kind == TypeKind::Array)
                                                  ? cur_mod_->types[atid].elem_type
                                                  : 0;
                for (const auto &bb : fn.blocks) {
                    for (const auto &ui : bb.insts) {
                        bool uses_self = false;
                        for (uint32_t op : ui.operands) {
                            if (op == inst.value_id) { uses_self = true; break; }
                        }
                        for (const auto &pi : ui.phi) {
                            if (pi.val_id == inst.value_id) { pure_scalar_uses = false; pure_array_uses = false; }
                        }
                        if (!uses_self) continue;
                        if (ui.kind == InstKind::Load && ui.operands.size() >= 1 && ui.operands[0] == inst.value_id) {
                            if (ui.type_id != atid) pure_scalar_uses = false;
                            pure_array_uses = false;
                        } else if (ui.kind == InstKind::Store && ui.operands.size() >= 2 && ui.operands[0] == inst.value_id) {
                            if (ui.operands[1] == inst.value_id) { pure_scalar_uses = false; pure_array_uses = false; }
                            pure_array_uses = false;
                        } else if (ui.kind == InstKind::Gep && ui.operands.size() == 3 &&
                                   ui.operands[0] == inst.value_id && ui.aux_type_id == atid) {
                            pure_scalar_uses = false;
                            elem_geps.insert(ui.value_id);
                        } else {
                            pure_scalar_uses = false;
                            pure_array_uses = false;
                        }
                    }
                }
                if (pure_array_uses && !elem_geps.empty()) {
                    for (const auto &bb : fn.blocks) {
                        for (const auto &ui : bb.insts) {
                            for (const auto &pi : ui.phi) {
                                if (elem_geps.count(pi.val_id)) pure_array_uses = false;
                            }
                            bool uses_g = false;
                            for (uint32_t op : ui.operands) {
                                if (elem_geps.count(op)) { uses_g = true; break; }
                            }
                            if (!uses_g) continue;
                            if (ui.kind == InstKind::Load && ui.type_id == arr_elem_tid) continue;
                            if (ui.kind == InstKind::Store && ui.operands.size() >= 2 && elem_geps.count(ui.operands[0]) &&
                                !elem_geps.count(ui.operands[1])) continue;
                            pure_array_uses = false;
                        }
                    }
                }
                uint32_t alloc_count = 1u;
                if (!inst.operands.empty()) {
                    uint64_t count = 0;
                    if (!TensorOpsLowering::fold_alloca_count(*this, fn, inst.operands[0], count))
                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "stack allocation of variable size");
                    if (count > 65536u)
                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "stack allocation exceeds 65536 elements");
                    alloc_count = std::max(1u, static_cast<uint32_t>(count));
                }
                uint64_t matrices = 0;
                uint32_t matrix_type = 0;
                if (simd_matrix_array(atid, matrices, matrix_type) &&
                    matrices * cur_mod_->type_size_bytes(matrix_type) == cur_mod_->type_size_bytes(atid)) {
                    const uint32_t stride = cur_mod_->type_size_bytes(matrix_type);
                    const uint32_t words = static_cast<uint32_t>(matrices) * alloc_count * stride / 128;
                    res.ptr.local_var = create_temp_var(glsl_array_type(glsl_uint_type(), words, 0), "matrix_array");
                    res.ptr.local_elem_stride = 4;
                    matrix_arrays_[res.ptr.local_var] = stride;
                    vals[inst.value_id] = std::move(res);
                    return true;
                }
                if (alloc_count == 1u && atid < cur_mod_->types.size()) {
                    const AirType &at = cur_mod_->types[atid];
                    if (pure_array_uses && at.kind == TypeKind::Array && at.count > 0 && at.count <= 256) {
                        uint32_t nc = 1, bs = 32; bool fp = false;
                        if (get_vec_info(at.elem_type, nc, bs, fp)) {
                            const struct glsl_type *et = glsl_type_for(at.elem_type);
                            res.ptr.local_var = create_temp_var(glsl_array_type(et, static_cast<unsigned>(at.count), 0), "alloca_arr");
                            res.ptr.local_is_typed_array = true;
                            res.ptr.local_elem_tid = at.elem_type;
                            const uint32_t esz = cur_mod_->type_size_bytes(at.elem_type);
                            const uint32_t eal = cur_mod_->type_align_bytes(at.elem_type);
                            res.ptr.local_elem_stride = (eal > 1) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                            vals[inst.value_id] = std::move(res);
                            return true;
                        }
                    } else if (pure_scalar_uses) {
                        uint32_t nc = 1, bs = 32; bool fp = false;
                        if (get_vec_info(atid, nc, bs, fp)) {
                            res.ptr.local_var = create_temp_var(glsl_type_for(atid), "alloca_val");
                            res.ptr.local_is_scalar_or_vec = true;
                            res.ptr.local_elem_tid = atid;
                            vals[inst.value_id] = std::move(res);
                            return true;
                        }
                    }
                }
                const uint32_t esz = std::max(1u, cur_mod_->type_size_bytes(atid));
                const uint32_t eal = cur_mod_->type_align_bytes(atid);
                const uint32_t elem_stride = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                const uint32_t total_b = std::max(4u, elem_stride * alloc_count);
                const uint32_t nwords = (total_b + 3u) / 4u;
                res.ptr.local_var = create_temp_var(glsl_array_type(glsl_uint_type(), nwords, 0), "alloca_raw");
                res.ptr.local_elem_stride = 4;
                if (alloc_count <= 64u) {
                    std::vector<uint64_t> poffs;
                    for (uint32_t ai = 0; ai < alloc_count && poffs.size() < 64u; ++ai) {
                        collect_type_ptr_offsets(atid, static_cast<uint64_t>(ai) * elem_stride, poffs);
                    }
                    if (!poffs.empty()) {
                        local_alloca_ptr_offsets_[res.ptr.local_var] = std::move(poffs);
                    }
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Gep: {
                AirVal base = get_val(fn, vals, inst.operands[0]);
                if (!base.is_ptr) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "GEP on non-pointer");
                if (base.ptr.is_promoted_tp_argbuf && base.ptr.has_folded_dyn_off) {
                    if (auto fit = folded_argbuf_dyn_geps_.find(inst.value_id);
                        fit != folded_argbuf_dyn_geps_.end()) {
                        const uint32_t rem_vid = fit->second;
                        if (rem_vid == 0u) {
                            res = base;
                            res.type_id = inst.type_id;
                            res.ptr.has_folded_dyn_off = false;
                            if (inst.type_id < cur_mod_->types.size() &&
                                cur_mod_->types[inst.type_id].kind == TypeKind::Pointer) {
                                res.ptr.pointee_tid = cur_mod_->types[inst.type_id].elem_type;
                            }
                            vals[inst.value_id] = std::move(res);
                            return true;
                        }
                        PointerRef pr = base.ptr;
                        pr.has_folded_dyn_off = false;
                        std::vector<uint32_t> rem_idxs;
                        if (inst.operands.size() == 3u) {
                            rem_idxs = {inst.operands[1], rem_vid};
                        } else {
                            rem_idxs = {rem_vid};
                        }
                        if (!compute_gep(fn, vals, pr, inst.aux_type_id, rem_idxs, inst.type_id, res)) return false;
                        vals[inst.value_id] = std::move(res);
                        return true;
                    }
                }
                std::vector<uint32_t> idxs(inst.operands.begin() + 1, inst.operands.end());
                if (!compute_gep(fn, vals, base.ptr, inst.aux_type_id, idxs, inst.type_id, res)) return false;
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Load: {
                AirVal pv = get_val(fn, vals, inst.operands[0]);
                if (!pv.is_ptr) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "Load from non-pointer");
                if (!lower_load(pv.ptr, inst.type_id, inst.alignment, res, inst.value_id)) return false;
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Store: {
                AirVal pv = get_val(fn, vals, inst.operands[0]);
                AirVal vv = get_val(fn, vals, inst.operands[1]);
                if (!pv.is_ptr) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "Store to non-pointer");
                return lower_store(pv.ptr, vv, inst.alignment);
            }
            case InstKind::Fence: {
                if (!legacy_v34_mode()) {
                    // LLVM ordering <= 2 (NotAtomic/Unordered/Monotonic) or singlethread scope (0) -> no-op
                    if (inst.opcode <= 2u || inst.flags == 0u) return true;
                }
                struct _nir_barrier_indices idx{};
                idx.execution_scope = SCOPE_NONE;
                idx.memory_scope = SCOPE_DEVICE;
                if (!legacy_v34_mode() && inst.opcode == 3u) {
                    idx.memory_semantics = NIR_MEMORY_ACQUIRE;
                } else if (!legacy_v34_mode() && inst.opcode == 4u) {
                    idx.memory_semantics = NIR_MEMORY_RELEASE;
                } else {
                    idx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
                }
                idx.memory_modes = static_cast<nir_variable_mode>(
                    nir_var_mem_ssbo | nir_var_mem_global | nir_var_mem_shared);
                _nir_build_barrier(&b_, idx);
                return true;
            }
            case InstKind::AtomicRmw: {
                AirVal pv = get_val(fn, vals, inst.operands[0]);
                AirVal vv = get_val(fn, vals, inst.operands[1]);
                if (!pv.is_ptr || !vv.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "AtomicRmw invalid operands");
                if (inst.opcode == 4) {
                    // LLVM AtomicRmw opcode 4 is NAND (not supported natively by hardware NIR atomics) -> strict fail-closed policy reject!
                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported AtomicRmw NAND opcode (4)");
                }
                static constexpr nir_atomic_op kMap[15] = {
                    nir_atomic_op_xchg, nir_atomic_op_iadd, nir_atomic_op_iadd, nir_atomic_op_iand,
                    nir_atomic_op_iand, nir_atomic_op_ior,  nir_atomic_op_ixor, nir_atomic_op_imax,
                    nir_atomic_op_imin, nir_atomic_op_umax, nir_atomic_op_umin, nir_atomic_op_fadd,
                    nir_atomic_op_fadd, nir_atomic_op_fmax, nir_atomic_op_fmin,
                };
                if (inst.opcode >= 15) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported AtomicRmw op");
                nir_def *val = vv.ssa;
                if (inst.opcode == 2) val = nir_ineg(&b_, val);
                else if (inst.opcode == 12) val = nir_fneg(&b_, val);
                nir_def *old = nullptr;
                if (!lower_atomic_rmw(pv.ptr, kMap[inst.opcode], val, false, old)) return false;
                res.ssa = old;
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::CmpXchg: {
                AirVal pv = get_val(fn, vals, inst.operands[0]);
                AirVal cv = get_val(fn, vals, inst.operands[1]);
                AirVal nv = get_val(fn, vals, inst.operands[2]);
                if (!pv.is_ptr || !cv.ssa || !nv.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "CmpXchg invalid operands");
                nir_def *old = nullptr;
                if (!lower_atomic_cmpxchg(pv.ptr, cv.ssa, nv.ssa, false, old)) return false;
                res.is_agg = true;
                AirVal f0; f0.type_id = cv.type_id; f0.ssa = old;
                AirVal f1; f1.type_id = cur_mod_->types[inst.type_id].fields[1]; f1.ssa = nir_ieq(&b_, old, cv.ssa);
                res.agg = {f0, f1};
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Call: {
                if (const AirConstant *callee_c = cur_mod_->lookup_constant(&fn, inst.callee_val_id);
                    callee_c && callee_c->kind == ValueKind::ConstInlineAsm) {
                    // Chromium / ANGLE Metal injects empty side-effect inline asm (`__asm__("")`)
                    // inside GLSL->MSL loops to preserve forward progress. Lower an exact empty
                    // void/0-arg inline asm barrier as a no-op; reject any non-empty template,
                    // constraints, arguments, or return value honestly under strict fail-closed policy.
                    bool fn_ret_is_void = true;
                    if (inst.aux_type_id < cur_mod_->types.size() &&
                        cur_mod_->types[inst.aux_type_id].kind == TypeKind::Function) {
                        const uint32_t rtid = cur_mod_->types[inst.aux_type_id].elem_type;
                        fn_ret_is_void = (rtid < cur_mod_->types.size() &&
                                          cur_mod_->types[rtid].kind == TypeKind::Void);
                    }
                    if (callee_c->inline_asm.empty() && callee_c->inline_asm_constraints.empty() &&
                        inst.value_id == 0 && inst.operands.empty() && fn_ret_is_void) {
                        return true;
                    }
                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported inline asm call");
                }

                std::vector<AirVal> cargs;
                cargs.reserve(inst.operands.size());
                for (uint32_t op_id : inst.operands) cargs.push_back(get_val(fn, vals, op_id));

                const AirModule *callee_mod = cur_mod_;
                const AirFunction *callee = cur_mod_->lookup_function(inst.callee_val_id);
                if (!callee) {
                    AirVal fpv = get_val(fn, vals, inst.callee_val_id);
                    if (fpv.is_ptr && fpv.ptr.kind == PtrKind::FunctionRef && fpv.ptr.fn_ref) {
                        callee_mod = fpv.ptr.fn_ref_mod ? fpv.ptr.fn_ref_mod : cur_mod_;
                        callee = fpv.ptr.fn_ref;
                    }
                }
                if (callee) {
                    if (!callee->is_declaration) {
                        AirVal sub_ret;
                        if (!inline_call_target(*callee_mod, *callee, cargs, inst.type_id, sub_ret, nullptr)) return false;
                        if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                        return true;
                    }
                    if (starts_with(callee->name, "air.") || starts_with(callee->name, "llvm.") ||
                        starts_with(callee->name, "__tensorops_impl_") ||
                        callee->name.find(".MTL_CONTROL_POINT_FN") != std::string::npos) {
                        if (!lower_intrinsic_call(callee->name, inst, cargs, res)) return false;
                        if (inst.value_id != 0) vals[inst.value_id] = std::move(res);
                        return true;
                    }
                    // Direct external / MTLLinkedFunctions / MTLFunctionStitchingGraph call
                    auto find_defined_fn = [](const AirModule &m, const std::string &sym) -> const AirFunction * {
                        if (const AirFunction *exact = m.find_function_by_name(sym);
                            exact && !exact->is_declaration) {
                            return exact;
                        }
                        const std::string s = strip_vis_suffix(sym);
                        if (s != sym) {
                            if (const AirFunction *exact = m.find_function_by_name(s);
                                exact && !exact->is_declaration) {
                                return exact;
                            }
                        }
                        const std::string base = extract_itanium_base_name(s);
                        const std::string &want = base.empty() ? s : base;
                        for (const auto &cf : m.functions) {
                            if (cf.is_declaration) continue;
                            if (cf.name == want || extract_itanium_base_name(cf.name) == want) {
                                return &cf;
                            }
                        }
                        return nullptr;
                    };
                    auto try_resolve_and_inline = [&](const std::string &raw_key, bool allow_same_mod,
                                                      bool &resolved) -> bool {
                        resolved = false;
                        const std::string stripped_k = strip_vis_suffix(raw_key);
                        const std::string base_k = extract_itanium_base_name(stripped_k);
                        auto lit = opts_.linked_functions.find(raw_key);
                        if (lit == opts_.linked_functions.end() && stripped_k != raw_key) {
                            lit = opts_.linked_functions.find(stripped_k);
                        }
                        if (lit == opts_.linked_functions.end() && !base_k.empty()) {
                            lit = opts_.linked_functions.find(base_k);
                        }
                        if (lit != opts_.linked_functions.end()) {
                            if (lit->second.module) {
                                const AirModule *lmod = lit->second.module.get();
                                const AirFunction *lfn = find_defined_fn(*lmod, lit->second.entry_name);
                                if (lfn) {
                                    resolved = true;
                                    AirVal sub_ret;
                                    if (!inline_call_target(*lmod, *lfn, cargs, inst.type_id, sub_ret,
                                                            &lit->second.func_constants)) {
                                        return false;
                                    }
                                    if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                                    return true;
                                }
                            } else if (!lit->second.stitched_symbol.empty()) {
                                auto sgit = opts_.stitched_functions.find(lit->second.stitched_symbol);
                                if (sgit != opts_.stitched_functions.end()) {
                                    resolved = true;
                                    AirVal sub_ret;
                                    if (!inline_stitch_graph(sgit->second, cargs, cur_mod_, inst.type_id,
                                                             sub_ret, nullptr, nullptr)) {
                                        return false;
                                    }
                                    if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                                    return true;
                                }
                            }
                        }
                        auto sgit = opts_.stitched_functions.find(stripped_k);
                        if (sgit == opts_.stitched_functions.end() && !base_k.empty()) {
                            sgit = opts_.stitched_functions.find(base_k);
                        }
                        if (sgit != opts_.stitched_functions.end()) {
                            resolved = true;
                            AirVal sub_ret;
                            if (!inline_stitch_graph(sgit->second, cargs, cur_mod_, inst.type_id,
                                                     sub_ret, nullptr, nullptr)) {
                                return false;
                            }
                            if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                            return true;
                        }
                        if (allow_same_mod && callee_mod) {
                            if (const AirFunction *same = find_defined_fn(*callee_mod, stripped_k)) {
                                resolved = true;
                                AirVal sub_ret;
                                if (!inline_call_target(*callee_mod, *same, cargs, inst.type_id,
                                                        sub_ret, nullptr)) {
                                    return false;
                                }
                                if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                                return true;
                            }
                        }
                        return true;
                    };

                    const std::string lookup_name = callee->name;
                    const std::string stripped = strip_vis_suffix(lookup_name);
                    const std::string mangled_base = extract_itanium_base_name(stripped);
                    bool resolved = false;
                    if (!try_resolve_and_inline(lookup_name, stripped != lookup_name, resolved)) {
                        return false;
                    }
                    if (resolved) return true;

                    // Single-member MTLLinkedFunctions.groups resolution (fail-closed when ambiguous)
                    auto git = opts_.linked_function_groups.find(lookup_name);
                    if (git == opts_.linked_function_groups.end() && stripped != lookup_name) {
                        git = opts_.linked_function_groups.find(stripped);
                    }
                    if (git == opts_.linked_function_groups.end() && !mangled_base.empty()) {
                        git = opts_.linked_function_groups.find(mangled_base);
                    }
                    if (git != opts_.linked_function_groups.end()) {
                        if (git->second.size() == 1u) {
                            if (!try_resolve_and_inline(git->second[0], true, resolved)) {
                                return false;
                            }
                            if (resolved) return true;
                        } else if (git->second.size() > 1u) {
                            return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                        "ambiguous linked_function_groups['" + git->first +
                                            "'] for direct external call " + callee->name +
                                            " (members=" + std::to_string(git->second.size()) + ")");
                        }
                    }
                    // External non-intrinsic function declaration -> strict fail-closed policy missing linked function!
                    std::vector<std::string> linked_names;
                    linked_names.reserve(opts_.linked_functions.size());
                    for (const auto &[k, _] : opts_.linked_functions) {
                        linked_names.push_back(strip_vis_suffix(k));
                    }
                    std::sort(linked_names.begin(), linked_names.end());
                    linked_names.erase(std::unique(linked_names.begin(), linked_names.end()), linked_names.end());
                    std::string linked_list;
                    const size_t show_n = std::min<size_t>(linked_names.size(), 8u);
                    for (size_t li = 0; li < show_n; ++li) {
                        if (li) linked_list += ",";
                        linked_list += linked_names[li];
                    }
                    if (linked_names.size() > show_n) linked_list += ",...";
                    return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                "unresolved external/linked function: " + callee->name +
                                    " (linked_n=" + std::to_string(linked_names.size()) +
                                    ", linked=[" + linked_list + "]" +
                                    ", groups_n=" + std::to_string(opts_.linked_function_groups.size()) +
                                    ", stitched_n=" + std::to_string(opts_.stitched_functions.size()) +
                                    ", mtlb_n=" + std::to_string(opts_.mtlb_function_count) +
                                    ", fc_n=" + std::to_string(cur_func_constants_ ? cur_func_constants_->size() : 0u) +
                                    ", is_dag=" + std::to_string(cur_fn_is_dag_ ? 1u : 0u) +
                                    ", live_bbs=" + std::to_string(cur_fn_live_bbs_) + "/" +
                                    std::to_string(cur_fn_total_bbs_) + ")");
                }

                // Indirect function pointer call (MTLVisibleFunctionTable / MTLIntersectionFunctionTable dispatch)
                AirVal fpv = get_val(fn, vals, inst.callee_val_id);
                if (fpv.is_ptr && fpv.ptr.kind == PtrKind::PredicatedOff) {
                    if (inst.value_id != 0) vals[inst.value_id] = make_zero_val(inst.type_id);
                    return true;
                }
                if (fpv.is_ptr && fpv.ptr.kind == PtrKind::IntersectionFuncPtr) {
                    AirVal ift_ret;
                    if (!lower_rt_indirect_fn_call(fpv.ptr, inst, cargs, ift_ret)) {
                        return false;
                    }
                    if (inst.value_id != 0) vals[inst.value_id] = std::move(ift_ret);
                    return true;
                }
                if (!fpv.is_ptr || fpv.ptr.kind != PtrKind::VisibleFuncPtr) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "indirect/unknown function call");
                }
                {
                    auto vit = opts_.visible_function_tables.find(fpv.ptr.vft_location);
                    auto sc_it = opts_.vft_slot_counts.find(fpv.ptr.vft_location);
                    const uint32_t linked_count = (vit != opts_.visible_function_tables.end())
                                                      ? static_cast<uint32_t>(vit->second.size())
                                                      : 0u;
                    const uint32_t runtime_count = (sc_it != opts_.vft_slot_counts.end()) ? sc_it->second : linked_count;
                    const bool use_indirect_vft =
                        opts_.rt_force_indirect_vft ||
                        (runtime_count > opts_.rt_ift_inline_max) ||
                        (linked_count == 0u && sc_it != opts_.vft_slot_counts.end() && sc_it->second > 0u);
                    if (use_indirect_vft) {
                        PointerRef vft_fp = fpv.ptr;
                        vft_fp.rt_is_ift = false;
                        vft_fp.rt_table_slot_count = runtime_count;
                        AirVal vft_ret;
                        if (!lower_rt_indirect_fn_call(vft_fp, inst, cargs, vft_ret)) {
                            return false;
                        }
                        if (inst.value_id != 0) vals[inst.value_id] = std::move(vft_ret);
                        return true;
                    }
                }
                auto vit = opts_.visible_function_tables.find(fpv.ptr.vft_location);
                if (vit == opts_.visible_function_tables.end() || vit->second.empty()) {
                    return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                "unbound visible_function_table at location_index=" +
                                    std::to_string(fpv.ptr.vft_location));
                }
                const auto &table = vit->second;
                struct VftResolved {
                    const AirModule *mod = nullptr;
                    const AirFunction *fn = nullptr;
                    const std::unordered_map<uint32_t, GmAirFuncConstBinding> *fcs = nullptr;
                    const GmAirStitchGraphDef *stitch = nullptr;
                    bool is_empty = false;
                };
                std::vector<VftResolved> targets;
                targets.reserve(table.size());
                for (size_t ti = 0; ti < table.size(); ++ti) {
                    if (table[ti].is_empty_slot) {
                        targets.push_back(VftResolved{nullptr, nullptr, nullptr, nullptr, true});
                        continue;
                    }
                    if (!table[ti].stitched_symbol.empty()) {
                        auto sgit = opts_.stitched_functions.find(table[ti].stitched_symbol);
                        if (sgit == opts_.stitched_functions.end()) {
                            return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                        "visible_function_table[" + std::to_string(fpv.ptr.vft_location) + "][" +
                                            std::to_string(ti) + "] missing stitched graph: " + table[ti].stitched_symbol);
                        }
                        targets.push_back(VftResolved{nullptr, nullptr, nullptr, &sgit->second, false});
                        continue;
                    }
                    const AirModule *tm = table[ti].module.get();
                    const AirFunction *tf = tm ? tm->find_function_by_name(table[ti].entry_name) : nullptr;
                    if (!tm || !tf || tf->is_declaration) {
                        return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                    "visible_function_table[" + std::to_string(fpv.ptr.vft_location) + "][" +
                                        std::to_string(ti) + "] missing definition: " + table[ti].entry_name);
                    }
                    targets.push_back(VftResolved{tm, tf, &table[ti].func_constants, nullptr, false});
                }
                auto invoke_vft_target = [&](const VftResolved &t, AirVal &ret_out) -> bool {
                    if (t.is_empty) {
                        ret_out = make_zero_val(inst.type_id);
                        return true;
                    }
                    if (t.stitch) {
                        return inline_stitch_graph(*t.stitch, cargs, cur_mod_, inst.type_id, ret_out, nullptr, nullptr);
                    }
                    if (opts_.rt_vft_use_remap_table && t.mod && t.fn &&
                        cargs.size() < t.fn->arg_value_ids.size()) {
                        std::vector<AirVal> bound = cargs;
                        bound.resize(t.fn->arg_value_ids.size());
                        std::vector<bool> filled(t.fn->arg_value_ids.size(), false);
                        for (size_t ci = 0; ci < cargs.size(); ++ci) filled[ci] = true;
                        size_t filled_extra = 0u;
                        for (const auto &ep : t.mod->entries) {
                            if (ep.func_val_id != t.fn->value_id && ep.func_name != t.fn->name)
                                continue;
                            for (const auto &am : ep.inputs) {
                                if (am.arg_index < cargs.size() ||
                                    am.arg_index >= t.fn->arg_value_ids.size() ||
                                    filled[am.arg_index])
                                    continue;
                                if (am.kind == AirArgKind::Buffer &&
                                    am.location_index < kGmStageTableSlot) {
                                    AirVal bav{};
                                    bav.type_id = (am.arg_index < t.fn->arg_type_ids.size())
                                                      ? t.fn->arg_type_ids[am.arg_index]
                                                      : 0u;
                                    bav.is_ptr = true;
                                    bav.ptr.kind = PtrKind::GlobalAddr;
                                    bav.ptr.global_va = load_vft_table_private_buf_va(
                                        fpv.ptr.vft_location, am.location_index);
                                    bav.ptr.byte_offset = nir_imm_int(&b_, 0);
                                    bav.ptr.metal_index = am.location_index;
                                    bound[am.arg_index] = std::move(bav);
                                    filled[am.arg_index] = true;
                                    ++filled_extra;
                                }
                            }
                            break;
                        }
                        // Apple MTLCompiler emits `[[visible]]` table-private buffer params as
                        // `!"air.visible_input"` without `!"air.buffer"` / `!"air.location_index"`.
                        // Bind any remaining extra device/constant pointer params sequentially to
                        // GVFT v2 table-private buffer slots 0, 1, ...
                        uint32_t next_implicit_slot = 0u;
                        for (size_t ai = cargs.size(); ai < t.fn->arg_value_ids.size(); ++ai) {
                            if (filled[ai]) continue;
                            const uint32_t atid = (ai < t.fn->arg_type_ids.size())
                                                      ? t.fn->arg_type_ids[ai]
                                                      : 0u;
                            if (atid < t.mod->types.size() &&
                                t.mod->types[atid].kind == TypeKind::Pointer &&
                                (t.mod->types[atid].addr_space == 1u ||
                                 t.mod->types[atid].addr_space == 2u) &&
                                next_implicit_slot < kGmStageTableSlot) {
                                const uint32_t bslot = next_implicit_slot++;
                                AirVal bav{};
                                bav.type_id = atid;
                                bav.is_ptr = true;
                                bav.ptr.kind = PtrKind::GlobalAddr;
                                bav.ptr.address_space = t.mod->types[atid].addr_space;
                                bav.ptr.global_va = load_vft_table_private_buf_va(
                                    fpv.ptr.vft_location, bslot);
                                bav.ptr.byte_offset = nir_imm_int(&b_, 0);
                                bav.ptr.metal_index = bslot;
                                bound[ai] = std::move(bav);
                                filled[ai] = true;
                                ++filled_extra;
                            }
                        }
                        if (filled_extra == (t.fn->arg_value_ids.size() - cargs.size())) {
                            return inline_call_target(*t.mod, *t.fn, bound, inst.type_id, ret_out, t.fcs);
                        }
                    }
                    return inline_call_target(*t.mod, *t.fn, cargs, inst.type_id, ret_out, t.fcs);
                };
                nir_def *idx_def = fpv.ptr.vft_index ? fpv.ptr.vft_index : nir_imm_int(&b_, 0);
                const bool use_remap = opts_.rt_vft_use_remap_table;
                if (use_remap) {
                    if (fpv.ptr.vft_location >= kGmStageTableSlot) {
                        return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                                    "VFT location_index exceeds Stage Table direct buffer slots (0..30)");
                    }
                    idx_def = load_vft_remap_target_id(fpv.ptr.vft_location, as_u32(idx_def));
                }
                uint64_t const_idx = 0;
                if (!use_remap &&
                    (targets.size() == 1 || (eval_const_u64(idx_def, const_idx) && const_idx < targets.size()))) {
                    const size_t pick = (targets.size() == 1) ? 0u : static_cast<size_t>(const_idx);
                    AirVal sub_ret;
                    if (!invoke_vft_target(targets[pick], sub_ret)) {
                        return false;
                    }
                    if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                    return true;
                }
                // Dynamic runtime VFT dispatch via if (idx == k) chain + recursive result SpillSlot
                SpillSlot ret_slot;
                const bool has_ret = (inst.value_id != 0) && create_spill_slot(inst.type_id, "vft_ret", ret_slot);
                std::function<void(SpillSlot &, const AirVal &)> store_vft = [&](SpillSlot &ss, const AirVal &v) {
                    if (ss.is_agg && v.is_agg) {
                        for (size_t fi = 0; fi < ss.agg_children.size() && fi < v.agg.size(); ++fi) {
                            store_vft(ss.agg_children[fi], v.agg[fi]);
                        }
                    } else if (ss.is_ptr_offset && v.is_ptr) {
                        if (!ss.has_ptr_tmpl && v.ptr.kind != PtrKind::Invalid) {
                            ss.ptr_tmpl = v.ptr;
                            ss.ptr_tmpl.byte_offset = nullptr;
                            ss.ptr_tmpl.null_tex_cond = nullptr;
                            ss.has_ptr_tmpl = true;
                        }
                        nir_store_var(&b_, ss.var, v.ptr.byte_offset ? v.ptr.byte_offset : nir_imm_int(&b_, 0), 1);
                        if (ss.null_tex_var) {
                            nir_def *nf = v.ptr.null_tex_cond
                                              ? v.ptr.null_tex_cond
                                              : nir_imm_bool(&b_, v.ptr.is_null_tex || v.ptr.kind == PtrKind::Invalid);
                            if (v.ptr.null_tex_cond || v.ptr.is_null_tex || v.ptr.kind == PtrKind::Invalid) {
                                ss.has_null_state = true;
                            }
                            nir_store_var(&b_, ss.null_tex_var, nf, 1);
                        }
                    } else if (ss.var && v.ssa) {
                        nir_store_var(&b_, ss.var, v.ssa, (1u << v.ssa->num_components) - 1u);
                    }
                };
                std::function<AirVal(const SpillSlot &)> load_vft = [&](const SpillSlot &ss) -> AirVal {
                    AirVal out_v;
                    out_v.type_id = ss.type_id;
                    if (ss.is_agg) {
                        out_v.is_agg = true;
                        out_v.agg.reserve(ss.agg_children.size());
                        for (const auto &ch : ss.agg_children) out_v.agg.push_back(load_vft(ch));
                    } else if (ss.is_ptr_offset && ss.has_ptr_tmpl) {
                        out_v.is_ptr = true;
                        out_v.ptr = ss.ptr_tmpl;
                        out_v.ptr.byte_offset = nir_load_var(&b_, ss.var);
                        if (ss.null_tex_var && ss.has_null_state) {
                            out_v.ptr.null_tex_cond = nir_load_var(&b_, ss.null_tex_var);
                        }
                    } else if (ss.var) {
                        out_v.ssa = nir_load_var(&b_, ss.var);
                    }
                    return out_v;
                };
                if (has_ret && use_remap) {
                    store_vft(ret_slot, make_zero_val(inst.type_id));
                }
                std::vector<nir_if *> ifs;
                for (size_t k = 0; k < targets.size(); ++k) {
                    const bool is_last = !use_remap && (k + 1 == targets.size());
                    if (!is_last) {
                        nir_if *nif = nir_push_if(&b_, nir_ieq_imm(&b_, idx_def, static_cast<int64_t>(k)));
                        ifs.push_back(nif);
                    }
                    AirVal branch_ret;
                    if (!invoke_vft_target(targets[k], branch_ret)) {
                        return false;
                    }
                    if (has_ret) store_vft(ret_slot, branch_ret);
                    if (!is_last) {
                        nir_push_else(&b_, ifs.back());
                    }
                }
                for (auto it = ifs.rbegin(); it != ifs.rend(); ++it) {
                    nir_pop_if(&b_, *it);
                }
                if (has_ret) {
                    vals[inst.value_id] = load_vft(ret_slot);
                }
                return true;
            }
            default:
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM instruction kind");
        }
    }

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
