// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

uint16_t air_f32_bits_to_bfloat_rte(uint32_t bits) {
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    const uint32_t raw_upper = bits >> 16u;
    if (abs_bits > 0x7F800000u)
        return static_cast<uint16_t>(raw_upper | 0x0040u);
    const uint32_t upper = (bits + 0x7FFFu + (raw_upper & 1u)) >> 16u;
    return static_cast<uint16_t>(upper);
}

nir_def *air_to_nir_f32_to_bfloat_rte(nir_builder *b, nir_def *value) {
    if (!b || !value || value->bit_size != 32u) return nullptr;
    if (value->num_components == 1u && nir_src_is_const(nir_src_for_ssa(value))) {
        const float f = nir_src_as_float(nir_src_for_ssa(value));
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, sizeof(bits));
        return nir_imm_intN_t(b, air_f32_bits_to_bfloat_rte(bits), 16u);
    }
    nir_def *bits = nir_bitcast_vector(b, value, 32u);
    nir_def *raw_upper = nir_ushr_imm(b, bits, 16u);
    nir_def *lsb = nir_iand_imm(b, raw_upper, 1);
    nir_def *rounded = nir_iadd(b, nir_iadd_imm(b, bits, 0x7FFF), lsb);
    nir_def *upper = nir_u2u16(b, nir_ushr_imm(b, rounded, 16u));
    nir_def *nan_val = nir_ior_imm(b, nir_u2u16(b, raw_upper), 0x0040);
    nir_def *abs_bits = nir_iand_imm(b, bits, 0x7FFFFFFF);
    nir_def *is_nan = nir_ugt_imm(b, abs_bits, 0x7F800000);
    return nir_bcsel(b, is_nan, nan_val, upper);
}

bool AirToNirLowerer::ptr_base_matches_result_ptr_type(const PointerRef &base, uint32_t res_ptr_tid) const {
        if (!cur_mod_ || res_ptr_tid >= cur_mod_->types.size()) return true;
        const AirType &rt = cur_mod_->types[res_ptr_tid];
        if (rt.kind != TypeKind::Pointer || rt.is_opaque_ptr) return true;
        if (base.kind == PtrKind::Invalid || base.kind == PtrKind::PredicatedOff) return true;
        const uint32_t etid = rt.elem_type;
        if (etid >= cur_mod_->types.size()) return true;
        const AirType &et = cur_mod_->types[etid];
        if (et.kind == TypeKind::Opaque) {
            if (et.name.find("texture") != std::string::npos || et.name.find("depth") != std::string::npos) {
                return base.kind == PtrKind::Texture;
            }
            if (et.name.find("sampler") != std::string::npos) {
                return base.kind == PtrKind::Sampler || base.kind == PtrKind::InlineSampler;
            }
            if (et.name.find("visible_function_table") != std::string::npos) {
                return base.kind == PtrKind::VisibleFuncTable;
            }
            return true;
        }
        if (base.kind == PtrKind::Texture || base.kind == PtrKind::Sampler ||
            base.kind == PtrKind::InlineSampler || base.kind == PtrKind::VisibleFuncTable) {
            return base.is_resource_array_ptr;
        }
        if (base.kind == PtrKind::VisibleFuncPtr || base.kind == PtrKind::FunctionRef) {
            return et.kind == TypeKind::Function;
        }
        return true;
    }

bool AirToNirLowerer::can_scalar_load_from_ptr(const PointerRef &p, int depth) {
        if (depth > 16) return false;
        switch (p.kind) {
            case PtrKind::DeviceBuffer:
            case PtrKind::ConstantBuffer:
            case PtrKind::ThreadgroupBuffer:
            case PtrKind::ArgumentBuffer:
            case PtrKind::LocalAlloca:
            case PtrKind::ConstGlobalData:
            case PtrKind::FuncConstGlobal:
            case PtrKind::GlobalAddr:
            case PtrKind::PredicatedOff:
                return !p.is_resource_array_ptr;
            case PtrKind::Selected:
                return (p.sel_true && can_scalar_load_from_ptr(*p.sel_true, depth + 1)) ||
                       (p.sel_false && can_scalar_load_from_ptr(*p.sel_false, depth + 1));
            default:
                return false;
        }
    }

bool AirToNirLowerer::unwrap_resource_array_type(uint32_t tid, uint32_t &out_count, uint32_t &out_elem_tid, bool &out_wrapped_struct) const {
        out_count = 0;
        out_elem_tid = 0;
        out_wrapped_struct = false;
        if (!cur_mod_ || tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Array && t.count > 0 && t.count <= 64u &&
            t.elem_type < cur_mod_->types.size() && cur_mod_->types[t.elem_type].kind == TypeKind::Pointer) {
            out_count = static_cast<uint32_t>(t.count);
            out_elem_tid = t.elem_type;
            return true;
        }
        if (t.kind == TypeKind::Struct && t.fields.size() == 1u) {
            const uint32_t ftid = t.fields[0];
            if (ftid < cur_mod_->types.size()) {
                const AirType &ft = cur_mod_->types[ftid];
                if (ft.kind == TypeKind::Array && ft.count > 0 && ft.count <= 64u &&
                    ft.elem_type < cur_mod_->types.size() && cur_mod_->types[ft.elem_type].kind == TypeKind::Pointer) {
                    out_count = static_cast<uint32_t>(ft.count);
                    out_elem_tid = ft.elem_type;
                    out_wrapped_struct = true;
                    return true;
                }
            }
        }
        return false;
    }

PointerRef AirToNirLowerer::resolve_resource_array_ptr_load(const PointerRef &arr_ptr, nir_def *off, uint32_t pointee_tid) {
        const uint32_t count = std::min<uint32_t>(std::max(1u, arr_ptr.array_length), 64u);
        uint64_t bo = 0;
        if (eval_const_u64(off, bo)) {
            const uint32_t ei = static_cast<uint32_t>(bo / 8u);
            if (ei < count) {
                return make_resource_array_elem(arr_ptr, ei, pointee_tid);
            }
            PointerRef inv{};
            inv.kind = (arr_ptr.kind == PtrKind::Texture) ? PtrKind::Texture : PtrKind::Invalid;
            inv.is_null_tex = (arr_ptr.kind == PtrKind::Texture);
            if (arr_ptr.kind == PtrKind::Texture) inv.null_tex_cond = nir_imm_true(&b_);
            inv.pointee_tid = pointee_tid;
            inv.byte_offset = nir_imm_int(&b_, 0);
            return inv;
        }
        auto build_tree = [&](auto &self, uint32_t lo, uint32_t hi) -> PointerRef {
            if (lo + 1u >= hi) {
                return make_resource_array_elem(arr_ptr, lo, pointee_tid);
            }
            const uint32_t mid = lo + (hi - lo) / 2u;
            nir_def *cond = (lo + 1u == mid)
                                ? nir_ieq(&b_, off, nir_imm_intN_t(&b_, static_cast<uint64_t>(lo) * 8u, off->bit_size))
                                : nir_ult(&b_, off, nir_imm_intN_t(&b_, static_cast<uint64_t>(mid) * 8u, off->bit_size));
            return combine_selected_ptrs(cond, self(self, lo, mid), self(self, mid, hi), pointee_tid);
        };
        return build_tree(build_tree, 0u, count);
    }

void AirToNirLowerer::collect_type_ptr_offsets(uint32_t tid, uint64_t base_off, std::vector<uint64_t> &out, uint32_t depth) const {
        if (!cur_mod_ || tid >= cur_mod_->types.size() || depth > 12u || out.size() >= 256u) return;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Pointer) {
            out.push_back(base_off);
            return;
        }
        if (t.kind == TypeKind::Struct) {
            for (uint32_t fi = 0; fi < t.fields.size() && out.size() < 256u; ++fi) {
                collect_type_ptr_offsets(t.fields[fi], base_off + cur_mod_->struct_field_offset(tid, fi), out, depth + 1u);
            }
            return;
        }
        if (t.kind == TypeKind::Array && t.count > 0 && t.count <= 64u) {
            const uint32_t esz = cur_mod_->type_size_bytes(t.elem_type);
            const uint32_t eal = cur_mod_->type_align_bytes(t.elem_type);
            const uint32_t stride = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
            for (uint64_t ei = 0; ei < t.count && out.size() < 64u; ++ei) {
                collect_type_ptr_offsets(t.elem_type, base_off + ei * stride, out, depth + 1u);
            }
        }
    }

PointerRef AirToNirLowerer::combine_selected_ptrs(nir_def *cond, const PointerRef &t, const PointerRef &f, uint32_t ptid) {
        const bool t_inv = (t.kind == PtrKind::Invalid);
        const bool f_inv = (f.kind == PtrKind::Invalid);
        if (t_inv && f_inv) {
            PointerRef r{};
            r.kind = PtrKind::Invalid;
            r.is_null_or_dead_const = (t.is_null_or_dead_const && f.is_null_or_dead_const);
            r.pointee_tid = ptid;
            r.byte_offset = nir_imm_int(&b_, 0);
            if (t.null_tex_cond || f.null_tex_cond) {
                r.null_tex_cond = nir_imm_true(&b_);
            }
            return r;
        }
        if (t_inv || (t.kind == PtrKind::Texture && t.is_null_tex && !t.null_tex_cond &&
                      f.kind == PtrKind::Texture && !f.is_null_tex)) {
            PointerRef r = f;
            if (ptid) r.pointee_tid = ptid;
            nir_def *fn = f.null_tex_cond ? f.null_tex_cond : nir_imm_bool(&b_, f.is_null_tex);
            r.null_tex_cond = nir_bcsel(&b_, cond, nir_imm_true(&b_), fn);
            return r;
        }
        if (f_inv || (f.kind == PtrKind::Texture && f.is_null_tex && !f.null_tex_cond &&
                      t.kind == PtrKind::Texture && !t.is_null_tex)) {
            PointerRef r = t;
            if (ptid) r.pointee_tid = ptid;
            nir_def *tn = t.null_tex_cond ? t.null_tex_cond : nir_imm_bool(&b_, t.is_null_tex);
            r.null_tex_cond = nir_bcsel(&b_, cond, tn, nir_imm_true(&b_));
            return r;
        }
        if (ptr_same_storage_base(t, f)) {
            PointerRef r = t;
            if (ptid) r.pointee_tid = ptid;
            if (t.kind == PtrKind::GlobalAddr) {
                r.global_va = nir_bcsel(&b_, cond, effective_global_va(t), effective_global_va(f));
                r.byte_offset = nir_imm_int(&b_, 0);
            } else {
                nir_def *to = t.byte_offset ? t.byte_offset : nir_imm_int(&b_, 0);
                nir_def *fo = f.byte_offset ? f.byte_offset : nir_imm_int(&b_, 0);
                r.byte_offset = nir_bcsel(&b_, cond, to, fo);
                if (t.kind == PtrKind::VisibleFuncPtr && (t.vft_index || f.vft_index)) {
                    nir_def *ti = t.vft_index ? t.vft_index : nir_imm_int(&b_, 0);
                    nir_def *fi = f.vft_index ? f.vft_index : nir_imm_int(&b_, 0);
                    r.vft_index = nir_bcsel(&b_, cond, ti, fi);
                }
            }
            if (t.null_tex_cond || f.null_tex_cond || t.is_null_tex || f.is_null_tex) {
                nir_def *tn = t.null_tex_cond ? t.null_tex_cond : nir_imm_bool(&b_, t.is_null_tex);
                nir_def *fn = f.null_tex_cond ? f.null_tex_cond : nir_imm_bool(&b_, f.is_null_tex);
                r.null_tex_cond = nir_bcsel(&b_, cond, tn, fn);
            }
            return r;
        }
        PointerRef sel{};
        sel.kind = PtrKind::Selected;
        sel.pointee_tid = ptid ? ptid : t.pointee_tid;
        sel.sel_cond = cond;
        auto tp = std::make_shared<PointerRef>(t);
        auto fp = std::make_shared<PointerRef>(f);
        nir_def *to = tp->byte_offset ? tp->byte_offset : nir_imm_int(&b_, 0);
        nir_def *fo = fp->byte_offset ? fp->byte_offset : nir_imm_int(&b_, 0);
        tp->byte_offset = nullptr;
        fp->byte_offset = nullptr;
        if (tp->null_tex_cond || fp->null_tex_cond || tp->is_null_tex || fp->is_null_tex) {
            nir_def *tn = tp->null_tex_cond ? tp->null_tex_cond : nir_imm_bool(&b_, tp->is_null_tex);
            nir_def *fn = fp->null_tex_cond ? fp->null_tex_cond : nir_imm_bool(&b_, fp->is_null_tex);
            sel.null_tex_cond = nir_bcsel(&b_, cond, tn, fn);
            tp->null_tex_cond = nullptr;
            fp->null_tex_cond = nullptr;
        }
        sel.sel_true = std::move(tp);
        sel.sel_false = std::move(fp);
        sel.byte_offset = nir_bcsel(&b_, cond, to, fo);
        return sel;
    }

PointerRef AirToNirLowerer::load_local_ptr_slot(const LocalPtrSlot &lps, uint32_t ptid) {
        PointerRef p{};
        p.pointee_tid = ptid;
        if (lps.bases.empty()) {
            p.kind = PtrKind::Invalid;
            p.byte_offset = nir_imm_int(&b_, 0);
            if (lps.has_null_state) {
                p.is_null_or_dead_const = true;
                if (lps.null_var) {
                    p.null_tex_cond = nir_load_var(&b_, lps.null_var);
                }
            }
            return p;
        }
        nir_def *loaded_bo = lps.offset_var ? nir_load_var(&b_, lps.offset_var) : nir_imm_int(&b_, 0);
        if (lps.bases.size() == 1u) {
            p = lps.bases[0];
            p.byte_offset = loaded_bo;
            p.pointee_tid = ptid;
        } else {
            nir_def *bid = nir_load_var(&b_, lps.base_id_var);
            p = build_selected_ptr_tree_rec(lps.bases, 0u, lps.bases.size(), bid, loaded_bo, ptid);
        }
        if (lps.has_null_state && lps.null_var) {
            p.null_tex_cond = nir_load_var(&b_, lps.null_var);
        }
        return p;
    }

bool AirToNirLowerer::store_local_ptr_slot(LocalPtrSlot &lps, const PointerRef &p, nir_def *cond) {
        if (!lps.base_id_var) {
            lps.base_id_var = create_temp_var(glsl_uint_type(), "lptr_bid");
            lps.offset_var = create_temp_var(glsl_uint_type(), "lptr_off");
            lps.null_var = create_temp_var(glsl_bool_type(), "lptr_null");
        }
        if (!collect_ptr_active_bases(p, lps.bases)) {
            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "local pointer slot exceeded max distinct storage bases");
        }
        if (p.null_tex_cond || p.is_null_tex || p.kind == PtrKind::Invalid) {
            lps.has_null_state = true;
        }
        nir_def *bid = nir_imm_int(&b_, 0);
        if (!lps.bases.empty()) {
            if (!resolve_ptr_base_id_rec(p, lps.bases, bid)) return false;
        }
        nir_def *poff = p.byte_offset ? p.byte_offset : nir_imm_int(&b_, 0);
        nir_def *pnull = eval_ptr_null_flag_rec(p);
        if (cond) {
            nir_def *old_bid = nir_load_var(&b_, lps.base_id_var);
            nir_def *old_off = nir_load_var(&b_, lps.offset_var);
            nir_def *old_null = nir_load_var(&b_, lps.null_var);
            nir_store_var(&b_, lps.base_id_var, nir_bcsel(&b_, cond, bid, old_bid), 1);
            nir_store_var(&b_, lps.offset_var, nir_bcsel(&b_, cond, poff, old_off), 1);
            nir_store_var(&b_, lps.null_var, nir_bcsel(&b_, cond, pnull, old_null), 1);
        } else {
            nir_store_var(&b_, lps.base_id_var, bid, 1);
            nir_store_var(&b_, lps.offset_var, poff, 1);
            nir_store_var(&b_, lps.null_var, pnull, 1);
        }
        return true;
    }

bool AirToNirLowerer::resolve_ptr_base_id_rec(const PointerRef &p, const std::vector<PointerRef> &bases, nir_def *&out_id) {
        if (p.kind == PtrKind::Invalid || (p.kind == PtrKind::Texture && p.is_null_tex)) {
            out_id = nir_imm_int(&b_, 0);
            return true;
        }
        if (p.kind == PtrKind::Selected && p.sel_cond && p.sel_true && p.sel_false) {
            nir_def *tid_v = nullptr, *fid_v = nullptr;
            if (!resolve_ptr_base_id_rec(*p.sel_true, bases, tid_v) ||
                !resolve_ptr_base_id_rec(*p.sel_false, bases, fid_v)) {
                return false;
            }
            out_id = nir_bcsel(&b_, p.sel_cond, tid_v, fid_v);
            return true;
        }
        for (size_t k = 0; k < bases.size(); ++k) {
            if (ptr_same_storage_base(p, bases[k])) {
                out_id = nir_imm_int(&b_, static_cast<int>(k));
                return true;
            }
        }
        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "multi-base pointer PHI/spill received untracked storage base");
    }

PointerRef AirToNirLowerer::build_selected_ptr_tree_rec(const std::vector<PointerRef> &bases, size_t lo, size_t hi, nir_def *bid, nir_def *bo, uint32_t pointee_tid) {
        if (lo + 1 >= hi) {
            PointerRef leaf = bases[lo];
            leaf.byte_offset = bo;
            if (pointee_tid) leaf.pointee_tid = pointee_tid;
            return leaf;
        }
        const size_t mid = lo + (hi - lo) / 2u;
        PointerRef sel{};
        sel.kind = PtrKind::Selected;
        sel.pointee_tid = pointee_tid ? pointee_tid : bases[lo].pointee_tid;
        sel.byte_offset = bo;
        sel.sel_cond = (lo + 1 == mid) ? nir_ieq_imm(&b_, bid, static_cast<int>(lo))
                                       : nir_ult_imm(&b_, bid, static_cast<int>(mid));
        sel.sel_true = std::make_shared<PointerRef>(build_selected_ptr_tree_rec(bases, lo, mid, bid, nullptr, pointee_tid));
        sel.sel_false = std::make_shared<PointerRef>(build_selected_ptr_tree_rec(bases, mid, hi, bid, nullptr, pointee_tid));
        return sel;
    }

bool AirToNirLowerer::eval_static_global_u32(uint32_t gvid, uint32_t &out_val) const {
        if (!cur_mod_ || gvid == UINT32_MAX) return false;
        const AirGlobalVar *gv = cur_mod_->lookup_global(gvid);
        if (!gv) return false;
        uint32_t mask = 0xFFFFFFFFu;
        uint32_t nbytes = 4u;
        if (gv->value_type_id < cur_mod_->types.size()) {
            const AirType &vt = cur_mod_->types[gv->value_type_id];
            if (vt.kind == TypeKind::Integer) {
                if (vt.bit_width <= 1u) { mask = 0x1u; nbytes = 1u; }
                else if (vt.bit_width <= 8u) { mask = 0xFFu; nbytes = 1u; }
                else if (vt.bit_width <= 16u) { mask = 0xFFFFu; nbytes = 2u; }
                else { mask = 0xFFFFFFFFu; nbytes = 4u; }
            }
        }
        // 1. Direct function constant global (including runtime copy mapped in global_to_fc_index)
        if (auto fcit = cur_mod_->global_to_fc_index.find(gvid); fcit != cur_mod_->global_to_fc_index.end()) {
            auto it = cur_func_constants_->find(fcit->second);
            if (it == cur_func_constants_->end()) {
                out_val = 0u;
                return true;
            }
            const GmAirFuncConstBinding &fb = it->second;
            const size_t valid = (fb.size > 0 && fb.size <= sizeof(fb.data)) ? static_cast<size_t>(fb.size) : sizeof(fb.data);
            uint32_t raw = 0u;
            const size_t cp = std::min<size_t>(nbytes, valid);
            if (cp > 0) std::memcpy(&raw, fb.data, cp);
            if (mask == 0x1u) out_val = (raw & 0xFFu) ? 1u : 0u;
            else out_val = raw & mask;
            return true;
        }
        // 2. Derived static_init global tracked in const_global_shadow_
        const std::pair<const AirModule *, uint32_t> gkey{cur_mod_, gvid};
        if (auto pit = const_global_ptrs_.find(gkey); pit != const_global_ptrs_.end() && pit->second.local_var) {
            auto sit = const_global_shadow_.find(pit->second.local_var);
            if (sit != const_global_shadow_.end() && !sit->second.empty()) {
                const uint32_t raw = sit->second[0];
                out_val = (mask == 0x1u) ? ((raw & 0xFFu) ? 1u : 0u) : (raw & mask);
                return true;
            }
            return false;
        }
        // 3. Untouched global with static constant initializer
        if (gv->init_val_id > 0) {
            const AirConstant *ic = cur_mod_->lookup_constant(nullptr, gv->init_val_id - 1u);
            if (ic) {
                if (ic->kind == ValueKind::ConstNull) { out_val = 0u; return true; }
                if (ic->kind == ValueKind::ConstInt) {
                    const uint32_t raw = static_cast<uint32_t>(ic->int_val);
                    out_val = (mask == 0x1u) ? ((raw & 0xFFu) ? 1u : 0u) : (raw & mask);
                    return true;
                }
            }
        }
        return false;
    }

bool AirToNirLowerer::finalize_dynamic_threadgroup_layout() {
        if (dyn_tg_base_lcs_.empty()) return true;
        const uint64_t raw_shared = static_cast<uint64_t>(b_.shader->info.shared_size);
        const uint64_t static_shared = (raw_shared + 15ULL) & ~15ULL;
        const uint64_t dyn_count = static_cast<uint64_t>(dyn_tg_base_lcs_.size());
        const uint64_t max_lds = static_cast<uint64_t>(
            compiler_opts_.max_shared_memory_bytes ? compiler_opts_.max_shared_memory_bytes : 65536u);
        if (dyn_count >= 2ULL && opts_.bindless && entry_.stage == AirStage::Compute) {
            if (static_shared > max_lds || dyn_count > 32ULL) {
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                            "dynamic [[threadgroup(N)]] shared memory layout exceeds device LDS limit");
            }
            uses_buffer_va_table_ = true;
            meta_.uses_bindless = true;
            meta_.dynamic_threadgroup_table = true;
            for (size_t k = 0; k < dyn_tg_base_lcs_.size(); ++k) {
                nir_load_const_instr *lc = dyn_tg_base_lcs_[k];
                if (dyn_tg_locations_[k] >= 31u)
                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "[[threadgroup(N)]] index out of range");
                b_.cursor = nir_before_instr(&lc->instr);
                nir_def *tbl = make_bindless_handle(stage_desc_set(), 31u);
                nir_def *off = nir_imm_int(&b_, static_cast<int>(kGmStageTableDynTgOffBase + dyn_tg_locations_[k] * 4u));
                struct _nir_load_ubo_indices idx{};
                idx.align_mul = 4u;
                idx.align_offset = 0u;
                idx.range_base = 0u;
                idx.range = 384u;
                nir_def *dyn_base = nir_iadd_imm(&b_, _nir_build_load_ubo(&b_, 1, 32, tbl, off, idx),
                                                 static_cast<int>(static_shared));
                nir_def_rewrite_uses(&lc->def, dyn_base);
                nir_instr_remove(&lc->instr);
            }
            b_.shader->info.shared_size = static_cast<uint32_t>(static_shared);
            return true;
        }
        const uint64_t extra_bytes = (dyn_count - 1ULL) * 4096ULL;
        if (static_shared > max_lds || extra_bytes > max_lds || static_shared + extra_bytes > max_lds) {
            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                        "dynamic [[threadgroup(N)]] shared memory layout exceeds device LDS limit");
        }
        for (size_t k = 0; k < dyn_tg_base_lcs_.size(); ++k) {
            dyn_tg_base_lcs_[k]->value[0].u32 =
                static_cast<uint32_t>(static_shared + static_cast<uint64_t>(k) * 4096ULL);
        }
        // Do not add a fake 4096 B placeholder for the sole/last dynamic [[threadgroup(N)]]
        // parameter: runtime adds its setThreadgroupMemoryLength:atIndex: directly to
        // shared_size_bytes (avoiding 4096 + 32768 double-counting while still placing any
        // earlier dynamic slots at 4096 B stride and failing closed on >4096 multi-slot).
        b_.shader->info.shared_size = static_cast<uint32_t>(static_shared + extra_bytes);
        return true;
    }

bool AirToNirLowerer::type_uses_bfloat_rec(uint32_t tid, std::unordered_set<uint32_t> &vis, int depth) const {
        if (!cur_mod_ || tid >= cur_mod_->types.size()) return false;
        if (depth > 16) return true; // Fail closed on pathological type nesting
        if (!vis.insert(tid).second) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::BFloat16) return true;
        if (t.kind == TypeKind::Vector || t.kind == TypeKind::Array) {
            return type_uses_bfloat_rec(t.elem_type, vis, depth + 1);
        }
        if (t.kind == TypeKind::Struct) {
            for (uint32_t f : t.fields) {
                if (type_uses_bfloat_rec(f, vis, depth + 1)) return true;
            }
        }
        return false;
    }

uint32_t AirToNirLowerer::nir_bit_size_for_scalar(const AirType &t) const {
        switch (t.kind) {
            case TypeKind::Half:     return opts_.allow_fp16 ? 16u : 32u;
            case TypeKind::BFloat16: return 16u;
            case TypeKind::Float:    return 32u;
            case TypeKind::Double:   return 64u;
            case TypeKind::Integer:
                if (t.bit_width == 1) return 1u;
                if (t.bit_width <= 8) return 8u;
                if (t.bit_width <= 16) return 16u;
                if (t.bit_width <= 32) return 32u;
                return 64u;
            default: return 32u;
        }
    }

bool AirToNirLowerer::get_vec_info(uint32_t tid, uint32_t &ncomp, uint32_t &bit_size, bool &is_fp) const {
        if (tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Vector) {
            const bool valid_w = (t.count == 1 || t.count == 2 || t.count == 3 ||
                                  t.count == 4 || t.count == 8 || t.count == 16);
            if (t.elem_type >= cur_mod_->types.size() || !valid_w) return false;
            const AirType &et = cur_mod_->types[t.elem_type];
            if (et.kind != TypeKind::Half && et.kind != TypeKind::BFloat16 &&
                et.kind != TypeKind::Float && et.kind != TypeKind::Double &&
                et.kind != TypeKind::Integer) {
                return false;
            }
            ncomp = static_cast<uint32_t>(t.count);
            bit_size = nir_bit_size_for_scalar(et);
            is_fp = is_fp_type(t.elem_type);
            return true;
        }
        if (t.kind == TypeKind::Half || t.kind == TypeKind::BFloat16 ||
            t.kind == TypeKind::Float || t.kind == TypeKind::Double ||
            t.kind == TypeKind::Integer) {
            ncomp = 1;
            bit_size = nir_bit_size_for_scalar(t);
            is_fp = (t.kind != TypeKind::Integer);
            return true;
        }
        return false;
    }

const struct glsl_type * AirToNirLowerer::glsl_type_for(uint32_t tid) const {
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!get_vec_info(tid, nc, bs, fp)) return glsl_uint_type();
        enum glsl_base_type base = GLSL_TYPE_UINT;
        if (is_bfloat_type(tid)) {
            base = GLSL_TYPE_UINT16;
        } else if (fp) {
            base = (bs == 16) ? GLSL_TYPE_FLOAT16 : (bs == 64 ? GLSL_TYPE_DOUBLE : GLSL_TYPE_FLOAT);
        } else {
            if (bs == 1) base = GLSL_TYPE_BOOL;
            else if (bs == 8) base = GLSL_TYPE_UINT8;
            else if (bs == 16) base = GLSL_TYPE_UINT16;
            else if (bs == 64) base = GLSL_TYPE_UINT64;
            else base = GLSL_TYPE_UINT;
        }
        return glsl_vector_type(base, nc);
    }

bool AirToNirLowerer::is_nonneg_gep_index(nir_def *d, int depth) {
        if (!d || d->num_components != 1 || depth > 5) return false;
        uint64_t cv = 0;
        if (eval_const_u64(d, cv)) {
            return sext_bits(cv, d->bit_size) >= 0;
        }
        nir_instr *ins = nir_def_instr(d);
        if (!ins) return false;
        if (ins->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(ins);
            if (alu->op == nir_op_u2u64 || alu->op == nir_op_u2u32 ||
                alu->op == nir_op_b2i32 || alu->op == nir_op_b2i64) {
                return true;
            }
            if (alu->op == nir_op_ushr && nir_src_is_const(alu->src[1].src)) {
                const uint32_t sh = nir_src_as_uint(alu->src[1].src);
                return sh >= 1u && sh < d->bit_size;
            }
            if (alu->op == nir_op_iand) {
                const uint64_t sign_bit = (d->bit_size >= 64u) ? (uint64_t(1) << 63u)
                                                               : (uint64_t(1) << (d->bit_size - 1u));
                for (int s = 0; s < 2; ++s) {
                    if (nir_src_is_const(alu->src[s].src) &&
                        (nir_src_as_uint(alu->src[s].src) & sign_bit) == 0u) {
                        return true;
                    }
                }
            }
            if (alu->op == nir_op_ior) {
                return is_nonneg_gep_index(alu->src[0].src.ssa, depth + 1) &&
                       is_nonneg_gep_index(alu->src[1].src.ssa, depth + 1);
            }
            if (alu->op == nir_op_bcsel) {
                return is_nonneg_gep_index(alu->src[1].src.ssa, depth + 1) &&
                       is_nonneg_gep_index(alu->src[2].src.ssa, depth + 1);
            }
            if (alu->op == nir_op_umin) {
                return is_nonneg_gep_index(alu->src[0].src.ssa, depth + 1) ||
                       is_nonneg_gep_index(alu->src[1].src.ssa, depth + 1);
            }
            if (d->bit_size == 64u) {
                // 64-bit unsigned index arithmetic over u2u64 (cannot wrap signed 64-bit)
                if (alu->op == nir_op_iadd) {
                    return is_nonneg_gep_index(alu->src[0].src.ssa, depth + 1) &&
                           is_nonneg_gep_index(alu->src[1].src.ssa, depth + 1);
                }
                if (alu->op == nir_op_ishl && nir_src_is_const(alu->src[1].src)) {
                    const uint32_t sh = nir_src_as_uint(alu->src[1].src);
                    return sh <= 20u && is_nonneg_gep_index(alu->src[0].src.ssa, depth + 1);
                }
                if (alu->op == nir_op_imul) {
                    for (int s = 0; s < 2; ++s) {
                        if (nir_src_is_const(alu->src[s].src)) {
                            const uint64_t k = nir_src_as_uint(alu->src[s].src);
                            if (k <= 65536u && is_nonneg_gep_index(alu->src[1 - s].src.ssa, depth + 1)) {
                                return true;
                            }
                        }
                    }
                }
            }
        } else if (ins->type == nir_instr_type_intrinsic) {
            const nir_intrinsic_op op = nir_instr_as_intrinsic(ins)->intrinsic;
            switch (op) {
                case nir_intrinsic_load_local_invocation_id:
                case nir_intrinsic_load_local_invocation_index:
                case nir_intrinsic_load_workgroup_id:
                case nir_intrinsic_load_global_invocation_id:
                case nir_intrinsic_load_global_invocation_index:
                case nir_intrinsic_load_subgroup_invocation:
                case nir_intrinsic_load_subgroup_id:
                case nir_intrinsic_load_vertex_id:
                case nir_intrinsic_load_instance_id:
                    return true;
                default:
                    break;
            }
        }
        return false;
    }

nir_def * AirToNirLowerer::effective_global_va(const PointerRef &p) {
        nir_def *base = p.global_va ? p.global_va : nir_imm_int64(&b_, 0);
        if (base->bit_size != 64) base = nir_u2u64(&b_, base);
        if (p.byte_offset) {
            uint64_t bo_c = 0;
            if (!eval_const_u64(p.byte_offset, bo_c) || bo_c != 0) {
                const bool use_u2u64 = !legacy_v34_mode() && p.byte_offset_unsigned;
                nir_def *off64 = (p.byte_offset->bit_size == 64)
                                     ? p.byte_offset
                                     : (use_u2u64 ? nir_u2u64(&b_, p.byte_offset)
                                                  : nir_i2i64(&b_, p.byte_offset));
                base = nir_iadd(&b_, base, off64);
            }
        }
        return base;
    }

nir_def * AirToNirLowerer::materialize_buffer_va(const PointerRef &p) {
        if (p.kind == PtrKind::GlobalAddr) {
            return effective_global_va(p);
        }
        if (entry_.stage == AirStage::Compute &&
            (p.kind == PtrKind::DeviceBuffer || p.kind == PtrKind::ConstantBuffer ||
             p.kind == PtrKind::ArgumentBuffer) &&
            p.metal_index < 31u) {
            if (!opts_.bindless) return nullptr;
            uses_buffer_va_table_ = true;
            meta_.uses_bindless = true;
            nir_def *tbl = make_bindless_handle(stage_desc_set(), 31u);
            nir_def *off = nir_imm_int(&b_, static_cast<int>(p.metal_index * 8u));
            struct _nir_load_ubo_indices idx{};
            idx.align_mul = 8u;
            idx.align_offset = 0u;
            idx.range_base = 0u;
            idx.range = 256u;
            nir_def *pair = _nir_build_load_ubo(&b_, 2, 32, tbl, off, idx);
            nir_def *va = nir_pack_64_2x32(&b_, pair);
            if (p.byte_offset) {
                uint64_t bo_c = 0;
                if (!eval_const_u64(p.byte_offset, bo_c) || bo_c != 0) {
                    const bool use_u2u64 = !legacy_v34_mode() && p.byte_offset_unsigned;
                    nir_def *off64 = (p.byte_offset->bit_size == 64)
                                         ? p.byte_offset
                                         : (use_u2u64 ? nir_u2u64(&b_, p.byte_offset)
                                                      : nir_i2i64(&b_, p.byte_offset));
                    va = nir_iadd(&b_, va, off64);
                }
            }
            return va;
        }
        return nullptr;
    }

void AirToNirLowerer::parse_tex_dim_from_intrinsic(const std::string &name, uint32_t &dim, bool &is_array) {
        is_array = (name.find("_array") != std::string::npos);
        if (name.find("2d_ms") != std::string::npos) {
            dim = 6u; // MS
        } else if (name.find("cube") != std::string::npos) {
            dim = 4u; // Cube
        } else if (name.find("buffer") != std::string::npos) {
            dim = 5u; // Buf
            is_array = false;
        } else if (name.find("3d") != std::string::npos) {
            dim = 3u;
            is_array = false;
        } else if (name.find("1d") != std::string::npos) {
            dim = 1u;
        } else {
            dim = 2u;
        }
    }

void AirToNirLowerer::parse_tex_type_from_opaque_name(const std::string &name, uint32_t &dim, bool &is_array, bool &is_depth) {
        parse_tex_dim_from_intrinsic(name, dim, is_array);
        is_depth = (name.find("depth") != std::string::npos);
    }

nir_def * AirToNirLowerer::cast_sysval_to_type(nir_def *v, uint32_t dst_tid) {
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!get_vec_info(dst_tid, nc, bs, fp)) return v;
        nir_def *r = resize_vec(v, nc);
        if (!fp && r->bit_size != bs) {
            if (bs == 1) r = nir_i2b(&b_, r);
            else if (r->bit_size == 1) r = nir_b2iN(&b_, r, bs);
            else if (bs == 16) r = nir_u2u16(&b_, r);
            else if (bs == 8) r = nir_u2u8(&b_, r);
            else if (bs == 64) r = nir_u2u64(&b_, r);
            else r = nir_u2u32(&b_, r);
        } else if (fp && r->bit_size != bs) {
            if (bs == 16 && r->bit_size != 16) r = nir_f2f16(&b_, r);
            else if (bs == 32 && r->bit_size != 32) r = nir_f2f32(&b_, r);
        }
        return r;
    }

void AirToNirLowerer::record_binding(uint32_t kind, const AirArgMeta &arg, uint32_t desc_slot, uint32_t desc_set_override) {
        const uint32_t ds = (desc_set_override == UINT32_MAX) ? stage_desc_set() : desc_set_override;
        const uint64_t key =
            (static_cast<uint64_t>(kind) << 32) |
            (static_cast<uint64_t>(ds & 0xFFu) << 24) | desc_slot;
        if (!recorded_bindings_.insert(key).second) return;
        GmAirBinding b{};
        b.kind = kind;
        b.metal_index = arg.location_index;
        b.desc_set = ds;
        b.desc_slot = desc_slot;
        b.access = arg.access ? arg.access : static_cast<uint32_t>(GM_AIR_ACCESS_READ);
        b.address_space = arg.address_space;
        b.tex_dim = arg.tex_dim;
        b.tex_array = arg.tex_array ? 1u : 0u;
        b.tex_depth = arg.tex_depth ? 1u : 0u;
        b.type_size = arg.type_size;
        b.buffer_size = arg.buffer_size;
        if (arg.kind == AirArgKind::Tensor) {
            if (const GmAirTensorSlotInfo *slot = find_tensor_slot(arg.location_index)) {
                b.tensor_kind = slot->kind;
                b.tensor_rank = slot->rank;
                b.tensor_element_bytes = slot->element_bytes;
                b.tensor_element_type = slot->element_type;
                b.buffer_size = (slot->kind == GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272)
                                    ? kGmAirTensorDescBytes
                                    : 0u;
            }
        }
        std::snprintf(b.name, sizeof(b.name), "%s", arg.arg_name.c_str());
        meta_.bindings.push_back(b);
    }

bool AirToNirLowerer::bind_single_entry_arg(const AirArgMeta &arg, uint32_t tid, std::unordered_set<uint32_t> &explicit_frag_vars, uint32_t &next_frag_var, uint32_t &next_vert_attr, AirVal &av, bool allow_compact_slot) {
        auto alloc_frag_input_base = [&](uint32_t &out_base) -> bool {
            while (explicit_frag_vars.count(next_frag_var)) ++next_frag_var;
            if (next_frag_var >= 32u) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "fragment shader exceeds 32 varying input slots");
            }
            out_base = next_frag_var++;
            b_.shader->num_inputs = std::max(b_.shader->num_inputs, out_base + 1u);
            return true;
        };

        av = AirVal{};
        av.type_id = tid;

        if (arg.unused) {
            if (arg.kind == AirArgKind::Buffer || arg.kind == AirArgKind::Texture ||
                arg.kind == AirArgKind::Sampler || arg.kind == AirArgKind::ArgumentBuffer ||
                arg.kind == AirArgKind::VisibleFunctionTable) {
                uint32_t arr_cnt = 0, elem_tid = 0;
                bool wrapped = false;
                if (unwrap_resource_array_type(tid, arr_cnt, elem_tid, wrapped)) {
                    AirVal arr_v;
                    arr_v.type_id = wrapped ? cur_mod_->types[tid].fields[0] : tid;
                    arr_v.is_agg = true;
                    arr_v.agg.reserve(arr_cnt);
                    for (uint32_t ei = 0; ei < arr_cnt; ++ei) {
                        AirVal ev;
                        ev.type_id = elem_tid;
                        ev.is_ptr = true;
                        ev.ptr.kind = PtrKind::PredicatedOff;
                        ev.ptr.is_null_tex = true;
                        if (arg.kind == AirArgKind::Texture) ev.ptr.null_tex_cond = nir_imm_true(&b_);
                        ev.ptr.pointee_tid = cur_mod_->types[elem_tid].elem_type;
                        ev.ptr.byte_offset = nir_imm_int(&b_, 0);
                        arr_v.agg.push_back(std::move(ev));
                    }
                    if (wrapped) {
                        av.is_agg = true;
                        av.agg.push_back(std::move(arr_v));
                    } else {
                        av = std::move(arr_v);
                    }
                    return true;
                }
                av.is_ptr = true;
                av.ptr.kind = PtrKind::PredicatedOff;
                av.ptr.is_null_tex = true;
                if (arg.kind == AirArgKind::Texture) {
                    av.ptr.null_tex_cond = nir_imm_true(&b_);
                }
                av.ptr.pointee_tid = (tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer &&
                                      !cur_mod_->types[tid].is_opaque_ptr)
                                         ? cur_mod_->types[tid].elem_type
                                         : 0;
                av.ptr.byte_offset = nir_imm_int(&b_, 0);
            } else {
                av = make_zero_val(tid);
            }
            return true;
        }

        auto bind_resource_array_if_applicable = [&](bool &handled) -> bool {
            handled = false;
            if (arg.kind != AirArgKind::Texture && arg.kind != AirArgKind::Sampler && arg.kind != AirArgKind::Buffer) {
                return true;
            }
            // Case 1: By-value array<texture2d/sampler/buffer, N> ([N x ptr] or { [N x ptr] }).
            uint32_t arr_cnt = 0, elem_tid = 0;
            bool wrapped = false;
            if (unwrap_resource_array_type(tid, arr_cnt, elem_tid, wrapped)) {
                handled = true;
                AirVal arr_v;
                arr_v.type_id = wrapped ? cur_mod_->types[tid].fields[0] : tid;
                arr_v.is_agg = true;
                arr_v.agg.reserve(arr_cnt);
                for (uint32_t ei = 0; ei < arr_cnt; ++ei) {
                    AirArgMeta elem_arg = arg;
                    elem_arg.location_index = arg.location_index + ei;
                    elem_arg.array_length = 1u;
                    AirVal ev;
                    if (!bind_single_entry_arg(elem_arg, elem_tid, explicit_frag_vars, next_frag_var, next_vert_attr, ev)) {
                        return false;
                    }
                    arr_v.agg.push_back(std::move(ev));
                }
                if (wrapped) {
                    av.is_agg = true;
                    av.agg.push_back(std::move(arr_v));
                } else {
                    av = std::move(arr_v);
                }
                return true;
            }
            // Case 2: Pointer to texture/sampler array (e.g. [N x tex*]*, { [N x tex*] }*, or tex**).
            // (Buffer pointer-to-array is handled by local PtrKind::BufferArray below.)
            if ((arg.kind == AirArgKind::Texture || arg.kind == AirArgKind::Sampler) &&
                tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer) {
                const bool is_opaque = cur_mod_->types[tid].is_opaque_ptr;
                const uint32_t ptid = is_opaque ? 0u : cur_mod_->types[tid].elem_type;
                uint32_t p_arr_cnt = 0, p_elem_tid = 0;
                bool p_wrapped = false;
                const bool pt_is_res_arr = !is_opaque && ptid != tid &&
                                           unwrap_resource_array_type(ptid, p_arr_cnt, p_elem_tid, p_wrapped);
                const bool pt_is_ptr = !is_opaque && ptid != tid && ptid < cur_mod_->types.size() &&
                                       cur_mod_->types[ptid].kind == TypeKind::Pointer;
                if (arg.array_length > 1u || pt_is_res_arr || pt_is_ptr) {
                    handled = true;
                    const uint32_t count = std::min<uint32_t>(
                        std::max(1u, arg.array_length > 1u ? arg.array_length : (p_arr_cnt > 0u ? p_arr_cnt : 1u)),
                        64u);
                    AirArgMeta base_arg = arg;
                    base_arg.array_length = 1u;
                    const uint32_t leaf_tid = pt_is_res_arr ? p_elem_tid : (pt_is_ptr ? ptid : tid);
                    if (!bind_single_entry_arg(base_arg, leaf_tid, explicit_frag_vars, next_frag_var, next_vert_attr, av)) {
                        return false;
                    }
                    av.type_id = tid;
                    av.ptr.is_resource_array_ptr = true;
                    av.ptr.array_length = count;
                    av.ptr.pointee_tid = ptid;
                    av.ptr.byte_offset = nir_imm_int(&b_, 0);
                    for (uint32_t ei = 1u; ei < count; ++ei) {
                        AirArgMeta elem_arg = arg;
                        elem_arg.location_index = arg.location_index + ei;
                        elem_arg.array_length = 1u;
                        AirVal dummy_ev;
                        if (!bind_single_entry_arg(elem_arg, leaf_tid, explicit_frag_vars, next_frag_var, next_vert_attr, dummy_ev)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        };
        {
            bool arr_handled = false;
            if (!bind_resource_array_if_applicable(arr_handled)) return false;
            if (arr_handled) return true;
        }

        switch (arg.kind) {
            case AirArgKind::Imageblock: {
                const bool is_tile = (entry_.stage == AirStage::Tile);
                const bool is_compute = (entry_.stage == AirStage::Compute);
                const bool explicit_layout = (arg.type_name.find("layout_explicit") != std::string::npos);
                const bool implicit_layout = (arg.type_name.find("layout_implicit") != std::string::npos);
                const uint32_t eff_stride =
                    arg.type_size ? arg.type_size
                                  : (implicit_layout ? arg.type_align : 0u);
                if ((!is_compute && !is_tile) || !opts_.bindless || imageblock_stride_ ||
                    !eff_stride || eff_stride > 32768 || arg.address_space > 4 ||
                    (is_compute && !explicit_layout && !implicit_layout)) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported imageblock layout or stage");
                }
                imageblock_stride_ = eff_stride;
                meta_.imageblock_stride = eff_stride;
                uses_buffer_va_table_ = true;
                meta_.uses_bindless = true;
                meta_.uses_shared_mem = true;
                // air.imageblock_data / read / write / implicit load+store address this LDS imageblock.
                av.is_ptr = true;
                av.ptr.kind = PtrKind::ThreadgroupBuffer;
                av.ptr.address_space = 4;
                av.ptr.byte_offset = nir_imm_int(&b_, 0);
                break;
            }
            case AirArgKind::Buffer: {
                av.is_ptr = true;
                av.ptr.metal_index = arg.location_index;
                av.ptr.desc_slot = arg.location_index;
                av.ptr.buffer_size = arg.buffer_size;
                av.ptr.access = arg.access ? arg.access : static_cast<uint32_t>(GM_AIR_ACCESS_READ);
                av.ptr.address_space = arg.address_space;
                const bool is_opaque_buf_ptr = (tid < cur_mod_->types.size() && cur_mod_->types[tid].is_opaque_ptr);
                av.ptr.pointee_tid = (tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer &&
                                      !is_opaque_buf_ptr)
                                         ? cur_mod_->types[tid].elem_type
                                         : 0;
                av.ptr.byte_offset = nir_imm_int(&b_, 0);
                const bool is_ptr_to_ptr =
                    !is_opaque_buf_ptr &&
                    (av.ptr.pointee_tid < cur_mod_->types.size() &&
                     cur_mod_->types[av.ptr.pointee_tid].kind == TypeKind::Pointer);
                const bool is_buf_array =
                    (arg.address_space != 3) && is_ptr_to_ptr &&
                    (arg.type_name.rfind("array_ref<", 0) == 0 ||
                     arg.array_length > 1u ||
                     arg.array_length_global_val_id != UINT32_MAX);
                if (is_buf_array) {
                    if (arg.location_index >= 31u) {
                        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                                    "buffer array base slot collides with internal VA table slot 31");
                    }
                    uint32_t max_end = 31u;
                    for (const auto &other : entry_.inputs) {
                        if (other.kind != AirArgKind::Buffer || other.address_space == 3 ||
                            other.arg_index == arg.arg_index) {
                            continue;
                        }
                        if (other.fc_pred_global_val_id != UINT32_MAX) {
                            uint32_t pv = 1u;
                            if (eval_static_global_u32(other.fc_pred_global_val_id, pv) && pv == 0u) continue;
                        }
                        uint32_t o_loc = other.location_index;
                        if (other.location_index_global_val_id != UINT32_MAX) {
                            (void)eval_static_global_u32(other.location_index_global_val_id, o_loc);
                        }
                        if (o_loc > arg.location_index) {
                            max_end = std::min(max_end, o_loc);
                        }
                    }
                    const uint32_t max_len = (arg.location_index < max_end) ? (max_end - arg.location_index) : 1u;
                    uint32_t eff_len = arg.array_length;
                    if (eff_len == 0u) {
                        eff_len = std::min(max_len, 16u);
                    } else if (eff_len == 1u && arg.type_name.rfind("array_ref<", 0) == 0 &&
                               arg.array_length_global_val_id == UINT32_MAX) {
                        eff_len = std::min(max_len, 16u);
                    }
                    eff_len = std::max(1u, std::min(eff_len, max_len));
                    av.ptr.kind = PtrKind::BufferArray;
                    av.ptr.array_length = eff_len;
                    av.ptr.access = arg.access ? arg.access
                                               : static_cast<uint32_t>(GM_AIR_ACCESS_READ | GM_AIR_ACCESS_WRITE);
                    for (uint32_t k = 0; k < eff_len; ++k) {
                        AirArgMeta sub_arg = arg;
                        sub_arg.location_index = arg.location_index + k;
                        sub_arg.array_length = 1u;
                        if (!opts_.bindless) {
                            b_.shader->info.num_ssbos = std::max(
                                b_.shader->info.num_ssbos,
                                static_cast<uint8_t>(sub_arg.location_index + 1));
                        }
                        mark_compact_slot_used(sub_arg.location_index);
                        record_binding(GM_AIR_BIND_BUFFER_DEVICE, sub_arg, sub_arg.location_index);
                    }
                } else if (arg.address_space == 3) {
                    av.ptr.kind = PtrKind::ThreadgroupBuffer;
                    uint32_t tg_bytes = arg.buffer_size;
                    if (tg_bytes == 0u && arg.location_index < std::size(opts_.threadgroup_bytes))
                        tg_bytes = opts_.threadgroup_bytes[arg.location_index];
                    if (tg_bytes > 0u) {
                        av.ptr.shared_base = (b_.shader->info.shared_size + 15u) & ~15u;
                        b_.shader->info.shared_size = (av.ptr.shared_base + tg_bytes + 15u) & ~15u;
                    } else {
                        av.ptr.shared_base = 0u;
                        nir_load_const_instr *base_lc = nir_load_const_instr_create(b_.shader, 1, 32);
                        base_lc->value[0].u32 = 0u;
                        nir_builder_instr_insert(&b_, &base_lc->instr);
                        av.ptr.dyn_shared_base = &base_lc->def;
                        dyn_tg_base_lcs_.push_back(base_lc);
                        dyn_tg_locations_.push_back(arg.location_index);
                    }
                    meta_.uses_shared_mem = true;
                    record_binding(GM_AIR_BIND_BUFFER_THREADGROUP, arg, arg.location_index);
                } else if (((arg.address_space == 2 && !(arg.access & GM_AIR_ACCESS_WRITE) &&
                             arg.buffer_size > 0u && arg.buffer_size <= 65536u) ||
                            (arg.arg_name == "spvDynamicOffsets" && !(arg.access & GM_AIR_ACCESS_WRITE) &&
                             arg.buffer_size <= 65536u && can_use_direct_ubo()))) {
                    av.ptr.kind = PtrKind::ConstantBuffer;
                    av.ptr.argbuf_name = arg.arg_name;
                    const uint32_t direct_ubo_idx = alloc_direct_ubo_idx();
                    if (direct_ubo_idx < 0u) {
                        av.ptr.is_direct_ubo = true;
                        av.ptr.desc_slot = direct_ubo_idx;
                        record_binding(GM_AIR_BIND_BUFFER_CONSTANT, arg, direct_ubo_idx,
                                       0xFFu);
                    } else {
                        if (!opts_.bindless) {
                            b_.shader->info.num_ubos = std::max(b_.shader->info.num_ubos,
                                                                static_cast<uint8_t>(arg.location_index + 1));
                        }
                        mark_compact_slot_used(arg.location_index);
                        record_binding(GM_AIR_BIND_BUFFER_CONSTANT, arg, arg.location_index);
                    }
                } else {
                    av.ptr.kind = PtrKind::DeviceBuffer;
                    av.ptr.argbuf_name = arg.arg_name;
                    if (!opts_.bindless) {
                        b_.shader->info.num_ssbos = std::max(b_.shader->info.num_ssbos,
                                                             static_cast<uint8_t>(arg.location_index + 1));
                    }
                    mark_compact_slot_used(arg.location_index);
                    record_binding(GM_AIR_BIND_BUFFER_DEVICE, arg, arg.location_index);
                }
                break;
            }
            case AirArgKind::Texture: {
                av.is_ptr = true;
                av.ptr.kind = PtrKind::Texture;
                av.ptr.metal_index = arg.location_index;
                uint32_t tex_slot = 32u + arg.location_index;
                if (allow_compact_slot && compact_slots_enabled_ && arg.location_index < 128u) {
                    const uint32_t cs = alloc_compact_cat5_slot(1);
                    if (cs != UINT32_MAX) tex_slot = cs;
                }
                mark_compact_slot_used(tex_slot);
                av.ptr.desc_slot = tex_slot;
                av.ptr.tex_dim = arg.tex_dim;
                av.ptr.tex_array = arg.tex_array;
                av.ptr.tex_depth = arg.tex_depth;
                av.ptr.access = arg.access ? arg.access : static_cast<uint32_t>(GM_AIR_ACCESS_READ);
                record_binding(GM_AIR_BIND_TEXTURE, arg, av.ptr.desc_slot);
                break;
            }
            case AirArgKind::Sampler: {
                av.is_ptr = true;
                av.ptr.kind = PtrKind::Sampler;
                av.ptr.metal_index = arg.location_index;
                uint32_t smp_slot = 160u + arg.location_index;
                if (allow_compact_slot && compact_slots_enabled_ && arg.location_index < 16u) {
                    const uint32_t cs = alloc_compact_cat5_slot(2);
                    if (cs != UINT32_MAX) smp_slot = cs;
                }
                mark_compact_slot_used(smp_slot);
                if (arg.location_index < 16u) {
                    compact_direct_samp_slot_[arg.location_index] = smp_slot;
                }
                av.ptr.desc_slot = smp_slot;
                record_binding(GM_AIR_BIND_SAMPLER, arg, av.ptr.desc_slot);
                break;
            }
            case AirArgKind::ArgumentBuffer: {
                av.is_ptr = true;
                av.ptr.kind = PtrKind::ArgumentBuffer;
                av.ptr.metal_index = arg.location_index;
                av.ptr.desc_slot = arg.location_index;
                av.ptr.buffer_size = arg.buffer_size;
                av.ptr.access = arg.access ? arg.access : static_cast<uint32_t>(GM_AIR_ACCESS_READ);
                av.ptr.address_space = arg.address_space;
                av.ptr.pointee_tid = (tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer)
                                         ? cur_mod_->types[tid].elem_type
                                         : 0;
                av.ptr.argbuf_fields = std::make_shared<std::vector<AirArgBufField>>(arg.argbuf_fields);
                av.ptr.argbuf_name = arg.arg_name;
                av.ptr.byte_offset = nir_imm_int(&b_, 0);
                const uint32_t direct_ubo_idx =
                    (opts_.tier2_argbuf && arg.buffer_size <= 524272u) ? alloc_direct_ubo_idx() : UINT32_MAX;
                if (direct_ubo_idx < 0u) {
                    av.ptr.is_direct_ubo = true;
                    av.ptr.desc_slot = direct_ubo_idx;
                    record_binding(GM_AIR_BIND_ARGUMENT_BUFFER, arg, direct_ubo_idx,
                                   0xFFu);
                } else {
                    if (!opts_.bindless) {
                        b_.shader->info.num_ubos = std::max(b_.shader->info.num_ubos,
                                                            static_cast<uint8_t>(arg.location_index + 1));
                    }
                    mark_compact_slot_used(arg.location_index);
                    record_binding(GM_AIR_BIND_ARGUMENT_BUFFER, arg, arg.location_index);
                    /* A shader that fills an argument buffer stores 64-bit addresses and resource IDs
                     * like any other data, and must read back what it wrote. */
                    if (opts_.tier2_argbuf && arg.address_space == 1u && (av.ptr.access & GM_AIR_ACCESS_WRITE))
                        av.ptr.kind = PtrKind::DeviceBuffer;
                }
                break;
            }
            case AirArgKind::VisibleFunctionTable: {
                av.is_ptr = true;
                av.ptr.kind = PtrKind::VisibleFuncTable;
                av.ptr.metal_index = arg.location_index;
                av.ptr.vft_location = arg.location_index;
                av.ptr.desc_slot = arg.location_index;
                av.ptr.byte_offset = nir_imm_int(&b_, 0);
                mark_compact_slot_used(arg.location_index);
                record_binding(GM_AIR_BIND_VISIBLE_FN_TABLE, arg, arg.location_index);
                break;
            }
            case AirArgKind::VertexId:
                av.ssa = cast_sysval_to_type(nir_load_vertex_id(&b_), tid);
                break;
            case AirArgKind::InstanceId:
                av.ssa = cast_sysval_to_type(nir_load_instance_id(&b_), tid);
                break;
            case AirArgKind::BaseVertex:
                av.ssa = cast_sysval_to_type(nir_load_base_vertex(&b_), tid);
                break;
            case AirArgKind::BaseInstance:
                av.ssa = cast_sysval_to_type(nir_load_base_instance(&b_), tid);
                break;
            case AirArgKind::Position:
                av.ssa = cast_sysval_to_type(nir_load_frag_coord(&b_), tid);
                break;
            case AirArgKind::FrontFacing:
                av.ssa = cast_sysval_to_type(nir_load_front_face(&b_, 1), tid);
                break;
            case AirArgKind::SampleId:
                av.ssa = cast_sysval_to_type(
                    opts_.single_sample ? nir_imm_int(&b_, 0) : nir_load_sample_id(&b_), tid);
                break;
            case AirArgKind::SampleMask:
                av.ssa = cast_sysval_to_type(
                    opts_.single_sample ? nir_imm_int(&b_, 1) : nir_load_sample_mask_in(&b_), tid);
                break;
            case AirArgKind::PointCoord: {
                uint32_t pbase = 0;
                if (!alloc_frag_input_base(pbase)) return false;
                struct _nir_load_barycentric_pixel_indices bidx{};
                bidx.interp_mode = INTERP_MODE_SMOOTH;
                nir_def *bary = _nir_build_load_barycentric_pixel(&b_, 32, bidx);
                struct _nir_load_interpolated_input_indices idx{};
                idx.base = static_cast<int>(pbase);
                idx.component = 0;
                idx.dest_type = nir_type_float32;
                idx.io_semantics.location = VARYING_SLOT_PNTC;
                idx.io_semantics.num_slots = 1;
                nir_def *pc = _nir_build_load_interpolated_input(&b_, 2, 32, bary, nir_imm_int(&b_, 0), idx);
                av.ssa = cast_sysval_to_type(pc, tid);
                break;
            }
            case AirArgKind::LayerId: {
                uint32_t lbase = 0;
                if (!alloc_frag_input_base(lbase)) return false;
                meta_.input_interp_by_slot[VARYING_SLOT_LAYER] = 1u;
                struct _nir_load_input_indices idx{};
                idx.base = static_cast<int>(lbase);
                idx.range = 1;
                idx.dest_type = nir_type_uint32;
                idx.io_semantics.location = VARYING_SLOT_LAYER;
                idx.io_semantics.num_slots = 1;
                av.ssa = cast_sysval_to_type(_nir_build_load_input(&b_, 1, 32, nir_imm_int(&b_, 0), idx), tid);
                break;
            }
            case AirArgKind::ViewportIndex: {
                uint32_t vbase = 0;
                if (!alloc_frag_input_base(vbase)) return false;
                meta_.input_interp_by_slot[VARYING_SLOT_VIEWPORT] = 1u;
                struct _nir_load_input_indices idx{};
                idx.base = static_cast<int>(vbase);
                idx.range = 1;
                idx.dest_type = nir_type_uint32;
                idx.io_semantics.location = VARYING_SLOT_VIEWPORT;
                idx.io_semantics.num_slots = 1;
                av.ssa = cast_sysval_to_type(_nir_build_load_input(&b_, 1, 32, nir_imm_int(&b_, 0), idx), tid);
                break;
            }
            case AirArgKind::PrimitiveId: {
                if (entry_.stage == AirStage::Fragment) {
                    // Emit Fragment PrimitiveId as a flat varying input
                    // (VARYING_SLOT_PRIMITIVE_ID)
                    // so backend allocates a flat varying input
                    // for primitive ID.
                    uint32_t pbase = 0;
                    if (!alloc_frag_input_base(pbase)) return false;
                    meta_.input_interp_by_slot[VARYING_SLOT_PRIMITIVE_ID] = 1u;
                    struct _nir_load_input_indices idx{};
                    idx.base = static_cast<int>(pbase);
                    idx.range = 1;
                    idx.dest_type = nir_type_uint32;
                    idx.io_semantics.location = VARYING_SLOT_PRIMITIVE_ID;
                    idx.io_semantics.num_slots = 1;
                    av.ssa = cast_sysval_to_type(_nir_build_load_input(&b_, 1, 32, nir_imm_int(&b_, 0), idx), tid);
                } else {
                    av.ssa = cast_sysval_to_type(nir_load_primitive_id(&b_), tid);
                }
                break;
            }
            case AirArgKind::RenderTargetInput: {
                uint32_t nc = 4, bs = 32;
                bool fp = true;
                get_vec_info(tid, nc, bs, fp);
                uint32_t rt_idx = arg.location_index;
                if (entry_.stage != AirStage::Fragment ||
                    (arg.location_index_global_val_id != UINT32_MAX &&
                     !eval_static_global_u32(arg.location_index_global_val_id, rt_idx)) || rt_idx > 7u) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "[[color(n)]] input without a color target 0 to 7");
                }
                const uint32_t fb_slot = kGmFbFetchSlotBase + rt_idx;
                meta_.fb_fetch_mask |= (1u << rt_idx);
                record_binding(GM_AIR_BIND_FRAMEBUFFER_FETCH, arg, fb_slot);
                nir_def *fc = nir_load_frag_coord(&b_);
                nir_def *px = nir_f2i32(&b_, nir_channels(&b_, fc, 0x3));
                const bool is_ms_fb = !opts_.single_sample &&
                                      (arg.tex_dim == 6u || arg.sample_interp ||
                                       (entry_.stage == AirStage::Fragment && opts_.raster_sample_count > 1u));
                const bool is_signed_int = !fp && (starts_with(arg.type_name, "char") ||
                                                   starts_with(arg.type_name, "short") ||
                                                   starts_with(arg.type_name, "int"));
                // Lower [[color(i)]] framebuffer fetch through the Stage Binding Table handle.
                nir_tex_instr *tex = nir_tex_instr_create(b_.shader, opts_.bindless ? 3u : 2u);
                tex->op = is_ms_fb ? nir_texop_txf_ms : nir_texop_txf;
                tex->sampler_dim = is_ms_fb ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D;
                /* Always an array access: a layered pass reads the layer it draws to, and every
                 * other pass has layer 0. */
                tex->is_array = true;
                tex->coord_components = 3;
                tex->dest_type = fp ? static_cast<nir_alu_type>(nir_type_float | bs)
                                    : static_cast<nir_alu_type>((is_signed_int ? nir_type_int : nir_type_uint) | bs);
                unsigned si = 0;
                if (opts_.bindless) {
                    tex->src[si++] = nir_tex_src_for_ssa(
                        nir_tex_src_texture_handle, make_bindless_handle(stage_desc_set(), fb_slot));
                } else {
                    tex->texture_index = fb_slot;
                    tex->sampler_index = 0u;
                }
                tex->src[si++] = nir_tex_src_for_ssa(
                    nir_tex_src_coord, nir_vec3(&b_, nir_channel(&b_, px, 0), nir_channel(&b_, px, 1),
                                                nir_load_layer_id(&b_)));
                if (is_ms_fb) {
                    tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_ms_index, nir_load_sample_id(&b_));
                } else {
                    tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b_, 0));
                }
                nir_def_init(&tex->instr, &tex->def, 4, bs);
                nir_builder_instr_insert(&b_, &tex->instr);
                av.ssa = (nc < 4u) ? nir_channels(&b_, &tex->def, (1u << nc) - 1u) : &tex->def;
                break;
            }
            case AirArgKind::ThreadPosInGrid: {
                nir_def *gid = nir_load_global_invocation_id(&b_, 32);
                av.ssa = cast_sysval_to_type(gid, tid);
                break;
            }
            case AirArgKind::ThreadPosInThreadgroup:
                av.ssa = cast_sysval_to_type(nir_load_local_invocation_id(&b_), tid);
                break;
            case AirArgKind::ThreadgroupPosInGrid:
                av.ssa = cast_sysval_to_type(nir_load_workgroup_id(&b_), tid);
                break;
            case AirArgKind::ThreadsPerThreadgroup:
                av.ssa = cast_sysval_to_type(nir_load_workgroup_size(&b_), tid);
                break;
            case AirArgKind::ThreadgroupsPerGrid:
                av.ssa = cast_sysval_to_type(nir_load_num_workgroups(&b_), tid);
                break;
            case AirArgKind::ThreadIndexInThreadgroup:
                av.ssa = cast_sysval_to_type(nir_load_local_invocation_index(&b_), tid);
                break;
            case AirArgKind::ThreadIndexInSimdgroup:
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(nir_load_subgroup_invocation(&b_), tid);
                break;
            case AirArgKind::SimdgroupIndexInThreadgroup:
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(nir_load_subgroup_id(&b_), tid);
                break;
            case AirArgKind::ThreadsPerSimdgroup:
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(nir_load_subgroup_size(&b_), tid);
                break;
            case AirArgKind::SimdgroupsPerThreadgroup:
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(nir_load_num_subgroups(&b_), tid);
                break;
            case AirArgKind::ThreadIndexInQuadgroup:
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), 3), tid);
                break;
            case AirArgKind::QuadgroupIndexInThreadgroup:
                if (entry_.stage != AirStage::Compute) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_STAGE,
                                "air.quadgroup_index_in_threadgroup is only valid in compute shaders");
                }
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(nir_ushr_imm(&b_, nir_load_local_invocation_index(&b_), 2), tid);
                break;
            case AirArgKind::ThreadsPerQuadgroup:
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(nir_imm_int(&b_, 4), tid);
                break;
            case AirArgKind::QuadgroupsPerThreadgroup: {
                if (entry_.stage != AirStage::Compute) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_STAGE,
                                "air.quadgroups_per_threadgroup is only valid in compute shaders");
                }
                meta_.uses_subgroups = true;
                nir_def *wgs = nir_load_workgroup_size(&b_);
                nir_def *n = nir_imul(&b_, nir_imul(&b_, nir_channel(&b_, wgs, 0), nir_channel(&b_, wgs, 1)),
                                      nir_channel(&b_, wgs, 2));
                av.ssa = cast_sysval_to_type(nir_ushr_imm(&b_, nir_iadd_imm(&b_, n, 3), 2), tid);
                break;
            }
            case AirArgKind::StageInputOrigin:
            case AirArgKind::StageInputSize: {
                nir_def *words[3];
                for (uint32_t d = 0; d < 3u; ++d)
                    words[d] = stage_input_word((arg.kind == AirArgKind::StageInputOrigin
                                                     ? kGmStageTableStageInputOriginBase
                                                     : kGmStageTableStageInputSizeBase) + d * 4u);
                av.ssa = cast_sysval_to_type(nir_vec(&b_, words, 3), tid);
                break;
            }
            case AirArgKind::GridSize: {
                meta_.uses_grid_size = true;
                nir_def *grid_sz = nullptr;
                if (opts_.bindless && entry_.stage == AirStage::Compute) {
                    uses_buffer_va_table_ = true;
                    meta_.uses_stage_table = true;
                    nir_def *tbl = make_bindless_handle(stage_desc_set(), kGmStageTableSlot);
                    struct _nir_load_ubo_indices idx{};
                    idx.align_mul = 4u;
                    idx.align_offset = 0u;
                    idx.range_base = 0u;
                    idx.range = kGmStageTableTotalBytes;
                    nir_def *tbl_grid = _nir_build_load_ubo(
                        &b_, 3, 32, tbl, nir_imm_int(&b_, static_cast<int>(kGmStageTableGridSizeBase)), idx);
                    if (opts_.partial_threadgroups || opts_.dynamic_workgroup_size) {
                        grid_sz = tbl_grid;
                    } else {
                        nir_def *uniform_grid = nir_imul(&b_, nir_load_num_workgroups(&b_),
                                                         nir_load_workgroup_size(&b_));
                        grid_sz = nir_bcsel(&b_, nir_ine_imm(&b_, tbl_grid, 0), tbl_grid, uniform_grid);
                    }
                } else {
                    grid_sz = nir_imul(&b_, nir_load_num_workgroups(&b_), nir_load_workgroup_size(&b_));
                }
                av.ssa = cast_sysval_to_type(grid_sz, tid);
                break;
            }
            case AirArgKind::AccelerationStructure:
            case AirArgKind::IntersectionFunctionTable:
                if (!bind_rt_arg(arg, tid, av)) return false;
                break;
            case AirArgKind::IndirectCommandBuffer:
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(arg: indirect_command_buffer)");
            case AirArgKind::Tensor: {
                // Only direct tensor intrinsics read a descriptor. Local MPP wrappers use the data VA.
                const GmAirTensorSlotInfo *tensor_slot = find_tensor_slot(arg.location_index);
                const bool needs_descriptor =
                    tensor_slot && tensor_slot->kind == GM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272;
                av.is_ptr = true;
                av.ptr.kind = PtrKind::DeviceBuffer;
                av.ptr.metal_index = arg.location_index;
                av.ptr.desc_slot = arg.location_index;
                av.ptr.buffer_size = needs_descriptor ? kGmAirTensorDescBytes : 0u;
                av.ptr.access = arg.access ? arg.access : static_cast<uint32_t>(GM_AIR_ACCESS_READ | GM_AIR_ACCESS_WRITE);
                av.ptr.address_space = 1u;
                av.ptr.byte_offset = nir_imm_int(&b_, 0);
                av.ptr.argbuf_name = arg.arg_name;
                if (!opts_.bindless) {
                    b_.shader->info.num_ssbos = std::max(b_.shader->info.num_ssbos,
                                                         static_cast<uint8_t>(arg.location_index + 1));
                }
                mark_compact_slot_used(arg.location_index);
                record_binding(GM_AIR_BIND_BUFFER_DEVICE, arg, arg.location_index);
                break;
            }
            case AirArgKind::BarycentricCoord: {
                const unsigned imode = (arg.interp == AirInterpMode::NoPerspective)
                                           ? INTERP_MODE_NOPERSPECTIVE
                                           : INTERP_MODE_SMOOTH;
                nir_def *bc = nullptr;
                if (arg.sample_interp) {
                    struct _nir_load_barycentric_coord_sample_indices bi{};
                    bi.interp_mode = imode;
                    bc = _nir_build_load_barycentric_coord_sample(&b_, 32, bi);
                } else if (arg.centroid_interp) {
                    struct _nir_load_barycentric_coord_centroid_indices bi{};
                    bi.interp_mode = imode;
                    bc = _nir_build_load_barycentric_coord_centroid(&b_, 32, bi);
                } else {
                    struct _nir_load_barycentric_coord_pixel_indices bi{};
                    bi.interp_mode = imode;
                    bc = _nir_build_load_barycentric_coord_pixel(&b_, 32, bi);
                }
                av.ssa = cast_sysval_to_type(bc, tid);
                break;
            }
            case AirArgKind::AmplificationId: {
                uses_buffer_va_table_ = true;
                meta_.uses_stage_table = true;
                nir_def *tbl = make_bindless_handle(stage_desc_set(), kGmStageTableSlot);
                struct _nir_load_ubo_indices idx{};
                idx.align_mul = 4;
                idx.range = kGmStageTableAmplificationIdBase + 4u;
                nir_def *amp_id = _nir_build_load_ubo(
                    &b_, 1, 32, tbl,
                    nir_imm_int(&b_, static_cast<int>(kGmStageTableAmplificationIdBase)), idx);
                av.ssa = cast_sysval_to_type(amp_id, tid);
                break;
            }
            case AirArgKind::AmplificationCount: {
                if (entry_.stage == AirStage::Compute) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_STAGE,
                                "air.amplification_count is not valid in compute shaders");
                }
                uses_buffer_va_table_ = true;
                meta_.uses_stage_table = true;
                nir_def *tbl = make_bindless_handle(stage_desc_set(), kGmStageTableSlot);
                struct _nir_load_ubo_indices idx{};
                idx.align_mul = 4;
                idx.range = kGmStageTableAmplificationCountBase + 4u;
                nir_def *raw_cnt = _nir_build_load_ubo(
                    &b_, 1, 32, tbl,
                    nir_imm_int(&b_, static_cast<int>(kGmStageTableAmplificationCountBase)), idx);
                nir_def *amp_cnt = nir_umax(&b_, raw_cnt, nir_imm_int(&b_, 1));
                av.ssa = cast_sysval_to_type(amp_cnt, tid);
                break;
            }
            case AirArgKind::PatchId:
            case AirArgKind::PositionInPatch:
            case AirArgKind::PatchControlPoint:
            case AirArgKind::ObjectPayload:
            case AirArgKind::MeshGridProperties:
            case AirArgKind::Mesh:
            case AirArgKind::ThreadPosInTile:
            case AirArgKind::ThreadsPerTile:
            case AirArgKind::ThreadIndexInTile:
                if (!bind_mesh_tess_tile_arg(arg, tid, av)) return false;
                break;
            case AirArgKind::VertexInput: {
                uint32_t nc = 1, bs = 32;
                bool fp = false;
                get_vec_info(tid, nc, bs, fp);
                const uint32_t loc = arg.has_location_index ? arg.location_index : next_vert_attr;
                next_vert_attr = std::max(next_vert_attr, loc + 1);
                if (entry_.stage == AirStage::Compute) {
                    if (!bind_kernel_stage_input(loc, tid, av)) return false;
                    break;
                }
                // On 32-bit I/O backends, 32-bit vertex fetch widens sub-32-bit attributes;
                // unpacks vertex attributes into 32-bit full registers (rN.c). Always load 32-bit
                // in NIR and narrow to the target AIR type afterwards .
                const uint32_t load_bs = (compiler_opts_.widen_io_to_32 && bs < 32u) ? 32u : bs;
                const bool is_signed_int = !fp && (starts_with(arg.type_name, "char") ||
                                                   starts_with(arg.type_name, "short") ||
                                                   starts_with(arg.type_name, "int"));
                struct _nir_load_input_indices idx{};
                idx.base = static_cast<int>(loc);
                idx.range = 1;
                idx.component = 0;
                idx.dest_type = fp ? static_cast<nir_alu_type>(nir_type_float | load_bs)
                                   : static_cast<nir_alu_type>((is_signed_int ? nir_type_int : nir_type_uint) | load_bs);
                idx.io_semantics.location = VERT_ATTRIB_GENERIC0 + loc;
                idx.io_semantics.num_slots = 1;
                nir_def *raw = _nir_build_load_input(&b_, nc, load_bs, nir_imm_int(&b_, 0), idx);
                if (load_bs != bs) {
                    if (fp) {
                        av.ssa = nir_f2f16(&b_, raw);
                    } else if (bs == 1u) {
                        av.ssa = nir_ine_imm(&b_, raw, 0);
                    } else {
                        av.ssa = is_signed_int ? nir_i2iN(&b_, raw, bs) : nir_u2uN(&b_, raw, bs);
                    }
                } else {
                    av.ssa = raw;
                }
                b_.shader->num_inputs = std::max(b_.shader->num_inputs, loc + 1);
                if (!arg.arg_name.empty()) {
                    meta_.input_name_by_slot[VERT_ATTRIB_GENERIC0 + loc] = arg.arg_name;
                }
                break;
            }
            case AirArgKind::FragmentInput: {
                if (arg.interpolation_function) {
                    uint32_t loc = 0;
                    uint32_t parsed_locn = 0;
                    if (parse_user_locn_tag(arg.stage_io_tag, parsed_locn)) {
                        if (parsed_locn >= 32u) {
                            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                        "pull-model interpolant location out of range: " +
                                            arg.stage_io_tag);
                        }
                        loc = parsed_locn;
                    } else if (arg.has_location_index) {
                        if (arg.location_index >= 32u) {
                            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                        "pull-model interpolant location out of range: " +
                                            std::to_string(arg.location_index));
                        }
                        loc = arg.location_index;
                    } else {
                        if (!alloc_frag_input_base(loc)) return false;
                    }
                    uint32_t nc = 1, bs = 32;
                    bool fp = true;
                    if (!parse_air_vec_type_name(arg.type_name, nc, bs, fp) ||
                        !fp || (bs != 16u && bs != 32u) || nc < 1u || nc > 4u) {
                        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                    "pull-model interpolant requires float/half scalar or vector: " +
                                        arg.type_name);
                    }
                    if (arg.interp == AirInterpMode::Flat) {
                        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                    "UNSUPPORTED(pull_model: flat interpolant handle: " + arg.arg_name + ")");
                    }
                    const uint32_t vslot = VARYING_SLOT_VAR0 + loc;
                    meta_.input_interp_by_slot[vslot] =
                        (arg.interp == AirInterpMode::Flat)
                            ? 1u
                            : ((arg.interp == AirInterpMode::NoPerspective) ? 2u : 0u);
                    if (starts_with(arg.stage_io_tag, "user(") ||
                        starts_with(arg.stage_io_tag, "generated(")) {
                        meta_.input_name_by_slot[vslot] = arg.stage_io_tag;
                    }
                    FragInputHandleInfo h;
                    h.loc = loc;
                    h.vslot = vslot;
                    h.nc = nc;
                    h.bs = bs;
                    h.fp = fp;
                    h.interp = arg.interp;
                    h.stage_io_tag = arg.stage_io_tag;
                    frag_input_handles_[arg.arg_index] = h;
                    b_.shader->num_inputs = std::max(b_.shader->num_inputs, loc + 1u);
                    av.is_ptr = true;
                    av.ptr.kind = PtrKind::InterpolantHandle;
                    av.ptr.metal_index = arg.arg_index;
                    av.ptr.pointee_tid =
                        (tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer)
                            ? cur_mod_->types[tid].elem_type
                            : 0u;
                    av.ptr.byte_offset = nir_imm_int(&b_, 0);
                    return true;
                }
                uint32_t loc = 0;
                uint32_t parsed_locn = 0;
                if (parse_user_locn_tag(arg.stage_io_tag, parsed_locn)) {
                    if (parsed_locn >= 32u) {
                        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                    "fragment input varying location out of range: " + arg.stage_io_tag);
                    }
                    loc = parsed_locn;
                } else if (arg.has_location_index) {
                    if (arg.location_index >= 32u) {
                        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                    "fragment input varying location out of range: " +
                                        std::to_string(arg.location_index));
                    }
                    loc = arg.location_index;
                } else {
                    if (!alloc_frag_input_base(loc)) return false;
                }
                uint32_t nc = 1, bs = 32;
                bool fp = false;
                get_vec_info(tid, nc, bs, fp);
                const unsigned imode = (arg.interp == AirInterpMode::Flat)
                                           ? INTERP_MODE_FLAT
                                           : (arg.interp == AirInterpMode::NoPerspective
                                                  ? INTERP_MODE_NOPERSPECTIVE
                                                  : INTERP_MODE_SMOOTH);
                const uint32_t vslot = VARYING_SLOT_VAR0 + loc;
                meta_.input_interp_by_slot[vslot] =
                    (imode == INTERP_MODE_FLAT) ? 1u : ((imode == INTERP_MODE_NOPERSPECTIVE) ? 2u : 0u);
                if (starts_with(arg.stage_io_tag, "user(") || starts_with(arg.stage_io_tag, "generated(")) {
                    meta_.input_name_by_slot[vslot] = arg.stage_io_tag;
                }
                if (imode == INTERP_MODE_FLAT) {
                    // On 32-bit I/O backends, VPC always carries 32-bit values and flat.b cannot
                    // downconvert f32->f16 (32-bit flat varying lowering). Load flat <32-bit varyings
                    // as 32-bit and narrow in NIR .
                    const uint32_t load_bs = (compiler_opts_.widen_io_to_32 && bs < 32u) ? 32u : bs;
                    const bool is_signed_int = !fp && (starts_with(arg.type_name, "char") ||
                                                       starts_with(arg.type_name, "short") ||
                                                       starts_with(arg.type_name, "int"));
                    struct _nir_load_input_indices idx{};
                    idx.base = static_cast<int>(loc);
                    idx.range = 1;
                    idx.component = 0;
                    idx.dest_type = fp ? static_cast<nir_alu_type>(nir_type_float | load_bs)
                                       : static_cast<nir_alu_type>((is_signed_int ? nir_type_int : nir_type_uint) | load_bs);
                    idx.io_semantics.location = vslot;
                    idx.io_semantics.num_slots = 1;
                    nir_def *raw = _nir_build_load_input(&b_, nc, load_bs, nir_imm_int(&b_, 0), idx);
                    if (load_bs != bs) {
                        if (fp) {
                            av.ssa = nir_f2f16(&b_, raw);
                        } else if (bs == 1u) {
                            av.ssa = nir_ine_imm(&b_, raw, 0);
                        } else {
                            av.ssa = is_signed_int ? nir_i2iN(&b_, raw, bs) : nir_u2uN(&b_, raw, bs);
                        }
                    } else {
                        av.ssa = raw;
                    }
                } else {
                    nir_def *bary = nullptr;
                    if (arg.sample_interp) {
                        struct _nir_load_barycentric_sample_indices bi{};
                        bi.interp_mode = imode;
                        bary = _nir_build_load_barycentric_sample(&b_, 32, bi);
                    } else if (arg.centroid_interp) {
                        struct _nir_load_barycentric_centroid_indices bi{};
                        bi.interp_mode = imode;
                        bary = _nir_build_load_barycentric_centroid(&b_, 32, bi);
                    } else {
                        struct _nir_load_barycentric_pixel_indices bi{};
                        bi.interp_mode = imode;
                        bary = _nir_build_load_barycentric_pixel(&b_, 32, bi);
                    }
                    // Match VS/MS 32-bit varying widening: on widen_io_to_32 backends,
                    // producers export sub-32-bit varyings as 32-bit floats on the
                    // attribute ring, so FS must interpolate at 32-bit and narrow back.
                    const uint32_t load_bs = (compiler_opts_.widen_io_to_32 && bs < 32u) ? 32u : bs;
                    const bool is_signed_int = !fp && (starts_with(arg.type_name, "char") ||
                                                       starts_with(arg.type_name, "short") ||
                                                       starts_with(arg.type_name, "int"));
                    struct _nir_load_interpolated_input_indices idx{};
                    idx.base = static_cast<int>(loc);
                    idx.component = 0;
                    idx.dest_type = fp ? static_cast<nir_alu_type>(nir_type_float | load_bs)
                                       : static_cast<nir_alu_type>((is_signed_int ? nir_type_int : nir_type_uint) | load_bs);
                    idx.io_semantics.location = vslot;
                    idx.io_semantics.num_slots = 1;
                    nir_def *raw = _nir_build_load_interpolated_input(&b_, nc, load_bs, bary, nir_imm_int(&b_, 0), idx);
                    if (load_bs != bs) {
                        if (fp) {
                            av.ssa = nir_f2f16(&b_, raw);
                        } else if (bs == 1u) {
                            av.ssa = nir_ine_imm(&b_, raw, 0);
                        } else {
                            av.ssa = is_signed_int ? nir_i2iN(&b_, raw, bs) : nir_u2uN(&b_, raw, bs);
                        }
                    } else {
                        av.ssa = raw;
                    }
                }
                b_.shader->num_inputs = std::max(b_.shader->num_inputs, loc + 1);
                break;
            }
            default:
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "unsupported AIR entry argument metadata for arg " +
                                std::to_string(arg.arg_index) + " (" + arg.arg_name + ")");
        }
        return true;
    }

bool AirToNirLowerer::infer_const_addrspace2_buffer_size(const AirFunction &fn, uint32_t arg_vid, uint32_t &out_size) const {
        static const bool sDisableUboPromote = []() {
            const char *e = std::getenv("GM_AIR_DISABLE_UBO_PROMOTE");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        if (sDisableUboPromote || arg_vid == 0u) return false;

        std::unordered_map<uint32_t, uint64_t> ptr_off;
        ptr_off.emplace(arg_vid, 0ULL);

        auto try_const_gep_off = [&](const AirInst &inst, uint64_t base_off, uint64_t &res_off) -> bool {
            uint64_t off = base_off;
            uint32_t cur_tid = inst.aux_type_id;
            for (size_t i = 1; i < inst.operands.size(); ++i) {
                const AirConstant *ic = cur_mod_->lookup_constant(&fn, inst.operands[i]);
                int64_t idx_val = 0;
                if (ic && ic->kind == ValueKind::ConstNull) {
                    idx_val = 0;
                } else if (ic && ic->kind == ValueKind::ConstInt) {
                    const uint32_t ibw = (ic->type_id < cur_mod_->types.size() &&
                                          cur_mod_->types[ic->type_id].kind == TypeKind::Integer)
                                             ? cur_mod_->types[ic->type_id].bit_width
                                             : 64u;
                    idx_val = sext_bits(ic->int_val, ibw);
                } else {
                    return false;
                }
                if (idx_val < 0) return false;
                if (i == 1) {
                    const uint32_t stride = cur_mod_->type_size_bytes(cur_tid);
                    if (stride == 0u && idx_val != 0) return false;
                    const uint64_t delta = static_cast<uint64_t>(idx_val) * static_cast<uint64_t>(stride);
                    if (delta > 65536ULL || off > 65536ULL - delta) return false;
                    off += delta;
                } else {
                    if (cur_tid >= cur_mod_->types.size()) return false;
                    const AirType &ct = cur_mod_->types[cur_tid];
                    if (ct.kind == TypeKind::Array) {
                        const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                        const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                        const uint32_t stride = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                        const uint64_t delta = static_cast<uint64_t>(idx_val) * static_cast<uint64_t>(stride);
                        if (delta > 65536ULL || off > 65536ULL - delta) return false;
                        off += delta;
                        cur_tid = ct.elem_type;
                    } else if (ct.kind == TypeKind::Vector) {
                        const uint32_t stride = cur_mod_->type_size_bytes(ct.elem_type);
                        const uint64_t delta = static_cast<uint64_t>(idx_val) * static_cast<uint64_t>(stride);
                        if (delta > 65536ULL || off > 65536ULL - delta) return false;
                        off += delta;
                        cur_tid = ct.elem_type;
                    } else if (ct.kind == TypeKind::Struct) {
                        const uint32_t fi = static_cast<uint32_t>(idx_val);
                        if (fi >= ct.fields.size()) return false;
                        const uint32_t foff = cur_mod_->struct_field_offset(cur_tid, fi);
                        if (foff > 65536ULL || off > 65536ULL - foff) return false;
                        off += foff;
                        cur_tid = ct.fields[fi];
                    } else {
                        return false;
                    }
                }
            }
            res_off = off;
            return true;
        };

        bool changed = true;
        for (int iter = 0; iter < 8 && changed; ++iter) {
            changed = false;
            for (const auto &bb : fn.blocks) {
                for (const auto &inst : bb.insts) {
                    if (inst.value_id == 0u || inst.operands.empty()) continue;
                    auto it = ptr_off.find(inst.operands[0]);
                    if (it == ptr_off.end()) continue;
                    if (inst.kind == InstKind::Cast && (inst.opcode == 11u || inst.opcode == 12u) &&
                        inst.type_id < cur_mod_->types.size() &&
                        cur_mod_->types[inst.type_id].kind == TypeKind::Pointer) {
                        if (ptr_off.emplace(inst.value_id, it->second).second) changed = true;
                    } else if (inst.kind == InstKind::Gep) {
                        uint64_t goff = 0;
                        if (!try_const_gep_off(inst, it->second, goff)) return false;
                        if (ptr_off.emplace(inst.value_id, goff).second) changed = true;
                    }
                }
            }
        }

        uint64_t max_end = 0;
        bool saw_load = false;
        for (const auto &bb : fn.blocks) {
            for (const auto &inst : bb.insts) {
                bool touches = false;
                if (inst.br_is_cond && ptr_off.count(inst.br_cond_val)) touches = true;
                if (inst.callee_val_id != 0u && ptr_off.count(inst.callee_val_id)) touches = true;
                for (uint32_t op : inst.operands) {
                    if (ptr_off.count(op)) {
                        touches = true;
                        break;
                    }
                }
                if (!touches) {
                    for (const auto &p : inst.phi) {
                        if (ptr_off.count(p.val_id)) {
                            touches = true;
                            break;
                        }
                    }
                }
                if (!touches) continue;

                if (inst.kind == InstKind::Load && inst.operands.size() >= 1u &&
                    ptr_off.count(inst.operands[0])) {
                    const uint32_t sz = cur_mod_->type_size_bytes(inst.type_id);
                    const uint64_t base_off = ptr_off[inst.operands[0]];
                    if (sz == 0u || sz > 65536u || base_off > 65536ULL - sz) return false;
                    max_end = std::max(max_end, base_off + sz);
                    saw_load = true;
                } else if (inst.kind == InstKind::Gep && inst.operands.size() >= 1u &&
                           ptr_off.count(inst.operands[0]) && ptr_off.count(inst.value_id)) {
                    // Verify no index operand is itself a tracked pointer.
                    for (size_t i = 1; i < inst.operands.size(); ++i) {
                        if (ptr_off.count(inst.operands[i])) return false;
                    }
                } else if (inst.kind == InstKind::Cast && inst.operands.size() == 1u &&
                           ptr_off.count(inst.operands[0]) && ptr_off.count(inst.value_id)) {
                    // Tracked BitCast / AddrSpaceCast.
                } else {
                    return false;
                }
            }
        }

        if (!saw_load || max_end == 0ULL || max_end > 65536ULL) return false;
        const uint64_t aligned = (max_end + 15ULL) & ~15ULL;
        if (aligned > 65536ULL) return false;
        out_size = static_cast<uint32_t>(aligned);
        return true;
    }

bool AirToNirLowerer::bind_entry_args(const AirFunction &fn, std::unordered_map<uint32_t, AirVal> &vals) {
        uint32_t next_frag_var = 0;
        uint32_t next_vert_attr = 0;
        std::unordered_set<uint32_t> explicit_frag_vars;
        for (const auto &raw_a : entry_.inputs) {
            if (raw_a.kind != AirArgKind::FragmentInput || raw_a.unused) continue;
            if (raw_a.fc_pred_global_val_id != UINT32_MAX) {
                uint32_t pv = 1;
                if (eval_static_global_u32(raw_a.fc_pred_global_val_id, pv) && pv == 0u) continue;
            }
            uint32_t locn = 0;
            if (parse_user_locn_tag(raw_a.stage_io_tag, locn)) {
                explicit_frag_vars.insert(locn);
            } else if (raw_a.has_location_index) {
                uint32_t lv = raw_a.location_index;
                if (raw_a.location_index_global_val_id != UINT32_MAX) {
                    (void)eval_static_global_u32(raw_a.location_index_global_val_id, lv);
                }
                explicit_frag_vars.insert(lv);
            }
        }

        reset_compact_slot_allocator(can_compact_bindless_slots());

        struct ResolvedEntryArg {
            AirArgMeta arg;
            uint32_t vid = 0u;
            uint32_t tid = 0u;
            uint8_t pass = 0u; // 0 = non-tex/smp + arrays, 1 = scalar Sampler, 2 = scalar Texture
        };
        std::vector<ResolvedEntryArg> resolved_args;
        resolved_args.reserve(entry_.inputs.size());
        for (const auto &raw_arg : entry_.inputs) {
            if (raw_arg.arg_index >= fn.arg_value_ids.size()) continue;
            AirArgMeta arg = raw_arg;
            if (arg.fc_pred_global_val_id != UINT32_MAX) {
                uint32_t pv = 1;
                if (eval_static_global_u32(arg.fc_pred_global_val_id, pv) && pv == 0u) {
                    arg.unused = true;
                }
            }
            if (arg.location_index_global_val_id != UINT32_MAX) {
                uint32_t lv = 0;
                if (eval_static_global_u32(arg.location_index_global_val_id, lv)) {
                    arg.location_index = lv;
                    arg.has_location_index = true;
                }
            }
            if (arg.array_length_global_val_id != UINT32_MAX) {
                uint32_t al = 1;
                if (eval_static_global_u32(arg.array_length_global_val_id, al)) {
                    arg.array_length = std::max(1u, al);
                } else {
                    arg.array_length = 0u;
                }
            }

            const uint32_t vid = fn.arg_value_ids[arg.arg_index];
            const uint32_t tid = fn.arg_type_ids[arg.arg_index];
            if (!arg.unused && arg.kind == AirArgKind::Buffer &&
                arg.address_space == 2 && !(arg.access & GM_AIR_ACCESS_WRITE) &&
                arg.buffer_size == 0u) {
                uint32_t inferred_sz = 0u;
                if (infer_const_addrspace2_buffer_size(fn, vid, inferred_sz)) {
                    arg.buffer_size = inferred_sz;
                }
            }
            uint8_t pass = 0u;
            if (compact_slots_enabled_ && !arg.unused &&
                (arg.kind == AirArgKind::Sampler || arg.kind == AirArgKind::Texture)) {
                uint32_t ac = 0u, et = 0u;
                bool wr = false;
                bool is_arr = (arg.array_length > 1u) || unwrap_resource_array_type(tid, ac, et, wr);
                if (!is_arr && tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer &&
                    !cur_mod_->types[tid].is_opaque_ptr) {
                    const uint32_t ptid = cur_mod_->types[tid].elem_type;
                    uint32_t pac = 0u, pet = 0u;
                    bool pwr = false;
                    if (ptid != tid && ptid < cur_mod_->types.size() &&
                        (unwrap_resource_array_type(ptid, pac, pet, pwr) ||
                         cur_mod_->types[ptid].kind == TypeKind::Pointer)) {
                        is_arr = true;
                    }
                }
                if (!is_arr) {
                    pass = (arg.kind == AirArgKind::Sampler) ? 1u : 2u;
                }
            }
            resolved_args.push_back(ResolvedEntryArg{std::move(arg), vid, tid, pass});
        }
        // Pass 0: buffers/argbufs/VFTs/stage I/O/resource arrays (preserves exact varying/attr indices
        // and reserves all fixed bindless buffer/array slots before compacting scalar samplers/textures).
        // Pass 1: scalar samplers (highest priority for <16 CAT5_BINDLESS_IMM).
        // Pass 2: scalar textures (second priority for <16 CAT5_BINDLESS_IMM).
        for (uint8_t cur_pass = 0u; cur_pass <= 2u; ++cur_pass) {
            for (const auto &ra : resolved_args) {
                if (ra.pass != cur_pass) continue;
                AirVal av;
                const bool allow_compact = (cur_pass > 0u);
                if (!bind_single_entry_arg(ra.arg, ra.tid, explicit_frag_vars, next_frag_var, next_vert_attr,
                                           av, allow_compact)) {
                    return false;
                }
                vals[ra.vid] = std::move(av);
            }
        }
        return true;
    }

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
