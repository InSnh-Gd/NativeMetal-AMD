// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

bool AirToNirLowerer::compute_gep(const AirFunction &fn, const std::unordered_map<uint32_t, AirVal> &vals, const PointerRef &base, uint32_t src_elem_tid, const std::vector<uint32_t> &idx_val_ids, uint32_t result_ptr_tid, AirVal &out) {
        PointerRef pr = base;
        nir_def *off = pr.byte_offset ? pr.byte_offset : nir_imm_int(&b_, 0);
        uint64_t init_bo = 0;
        if (!pr.byte_offset || (eval_const_u64(pr.byte_offset, init_bo) && init_bo == 0)) {
            pr.byte_offset_unsigned = true;
        }
        uint32_t cur_tid = src_elem_tid;

        for (size_t i = 0; i < idx_val_ids.size(); ++i) {
            AirVal iv = get_val(fn, vals, idx_val_ids[i]);
            nir_def *idx32 = as_i32_sext(iv.ssa);
            if (i == 0) {
                const uint32_t stride = cur_mod_->type_size_bytes(cur_tid);
                if (stride > 0) {
                    const AirConstant *ic = cur_mod_->lookup_constant(&fn, idx_val_ids[i]);
                    if (ic && (ic->kind == ValueKind::ConstNull || (ic->kind == ValueKind::ConstInt && ic->int_val == 0))) {
                        // offset += 0
                    } else if (ic && ic->kind == ValueKind::ConstInt) {
                        if (ic->int_val < 0) pr.byte_offset_unsigned = false;
                        off = nir_iadd_imm(&b_, off, static_cast<int>(ic->int_val * stride));
                    } else {
                        if (!is_nonneg_gep_index(iv.ssa)) pr.byte_offset_unsigned = false;
                        off = nir_iadd(&b_, off, nir_imul_imm(&b_, idx32, static_cast<int>(stride)));
                    }
                }
            } else {
                if (cur_tid >= cur_mod_->types.size()) break;
                const AirType &ct = cur_mod_->types[cur_tid];
                if (ct.kind == TypeKind::Array) {
                    const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                    const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                    const uint32_t stride = (eal > 1) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                    if (!is_nonneg_gep_index(iv.ssa)) pr.byte_offset_unsigned = false;
                    off = nir_iadd(&b_, off, nir_imul_imm(&b_, idx32, static_cast<int>(stride)));
                    cur_tid = ct.elem_type;
                } else if (ct.kind == TypeKind::Vector) {
                    const uint32_t stride = cur_mod_->type_size_bytes(ct.elem_type);
                    if (!is_nonneg_gep_index(iv.ssa)) pr.byte_offset_unsigned = false;
                    off = nir_iadd(&b_, off, nir_imul_imm(&b_, idx32, static_cast<int>(stride)));
                    cur_tid = ct.elem_type;
                } else if (ct.kind == TypeKind::Struct) {
                    const AirConstant *ic = cur_mod_->lookup_constant(&fn, idx_val_ids[i]);
                    const uint32_t fi = (ic && ic->kind == ValueKind::ConstInt)
                                            ? static_cast<uint32_t>(ic->int_val)
                                            : 0;
                    const uint32_t foff = cur_mod_->struct_field_offset(cur_tid, fi);
                    if (foff > 0) off = nir_iadd_imm(&b_, off, static_cast<int>(foff));
                    if (fi < ct.fields.size()) cur_tid = ct.fields[fi];
                }
            }
        }

        pr.byte_offset = off;
        pr.pointee_tid = cur_tid;
        out.is_ptr = true;
        out.type_id = result_ptr_tid;
        out.ptr = std::move(pr);
        return true;
    }

nir_def * AirToNirLowerer::load_from_word_array(nir_variable *var, nir_def *byte_off, uint32_t dst_tid) {
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        get_vec_info(dst_tid, nc, bs, fp);
        const uint32_t mem_bs = (cur_mod_->types[dst_tid].kind == TypeKind::Half ||
                                 (cur_mod_->types[dst_tid].kind == TypeKind::Vector &&
                                  cur_mod_->types[cur_mod_->types[dst_tid].elem_type].kind == TypeKind::Half))
                                    ? 16u
                                    : bs;
        const uint32_t elem_bytes = std::max(1u, mem_bs / 8u);
        nir_def *lanes[16];
        for (uint32_t i = 0; i < nc; ++i) {
            nir_def *bo = (i == 0) ? byte_off : nir_iadd_imm(&b_, byte_off, static_cast<int>(i * elem_bytes));
            nir_def *widx = nir_ushr_imm(&b_, bo, 2);
            nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, var), widx);
            nir_def *w = nir_load_deref(&b_, d);
            if (elem_bytes == 4) {
                lanes[i] = w;
            } else if (elem_bytes == 2) {
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, bo, 2), 3);
                nir_def *v16 = nir_u2u16(&b_, nir_ushr(&b_, w, sh));
                lanes[i] = (fp && bs == 32) ? nir_f2f32(&b_, v16) : v16;
            } else if (elem_bytes == 1) {
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, bo, 3), 3);
                nir_def *v8 = nir_u2u8(&b_, nir_ushr(&b_, w, sh));
                lanes[i] = (bs == 1) ? nir_i2b(&b_, v8) : v8;
            } else {
                nir_deref_instr *d1 = nir_build_deref_array(&b_, nir_build_deref_var(&b_, var), nir_iadd_imm(&b_, widx, 1));
                nir_def *w1 = nir_load_deref(&b_, d1);
                lanes[i] = nir_pack_64_2x32_split(&b_, w, w1);
            }
        }
        return (nc == 1) ? lanes[0] : nir_vec(&b_, lanes, nc);
    }

void AirToNirLowerer::store_to_word_array(nir_variable *var, nir_def *byte_off, nir_def *val, uint32_t val_tid) {
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        get_vec_info(val_tid, nc, bs, fp);
        const bool is_half = (cur_mod_->types[val_tid].kind == TypeKind::Half ||
                              (cur_mod_->types[val_tid].kind == TypeKind::Vector &&
                               cur_mod_->types[cur_mod_->types[val_tid].elem_type].kind == TypeKind::Half));
        const uint32_t mem_bs = is_half ? 16u : bs;
        const uint32_t elem_bytes = std::max(1u, mem_bs / 8u);
        for (uint32_t i = 0; i < nc; ++i) {
            nir_def *lane = nir_channel(&b_, val, i);
            nir_def *bo = (i == 0) ? byte_off : nir_iadd_imm(&b_, byte_off, static_cast<int>(i * elem_bytes));
            nir_def *widx = nir_ushr_imm(&b_, bo, 2);
            nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, var), widx);
            if (elem_bytes == 4) {
                nir_store_deref(&b_, d, lane, 1);
            } else if (elem_bytes == 2) {
                nir_def *v16 = (is_half && bs == 32) ? nir_f2f16(&b_, lane) : lane;
                nir_def *cur = nir_load_deref(&b_, d);
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, bo, 2), 3);
                nir_def *mask = nir_inot(&b_, nir_ishl(&b_, nir_imm_int(&b_, 0xFFFF), sh));
                nir_def *upd = nir_ior(&b_, nir_iand(&b_, cur, mask), nir_ishl(&b_, nir_u2u32(&b_, v16), sh));
                nir_store_deref(&b_, d, upd, 1);
            } else if (elem_bytes == 1) {
                nir_def *v32 = (bs == 1) ? nir_b2i32(&b_, lane) : nir_iand_imm(&b_, nir_u2u32(&b_, lane), 0xFF);
                nir_def *cur = nir_load_deref(&b_, d);
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, bo, 3), 3);
                nir_def *mask = nir_inot(&b_, nir_ishl(&b_, nir_imm_int(&b_, 0xFF), sh));
                nir_def *upd = nir_ior(&b_, nir_iand(&b_, cur, mask), nir_ishl(&b_, v32, sh));
                nir_store_deref(&b_, d, upd, 1);
            } else {
                nir_store_deref(&b_, d, nir_unpack_64_2x32_split_x(&b_, lane), 1);
                nir_deref_instr *d1 = nir_build_deref_array(&b_, nir_build_deref_var(&b_, var), nir_iadd_imm(&b_, widx, 1));
                nir_store_deref(&b_, d1, nir_unpack_64_2x32_split_y(&b_, lane), 1);
            }
        }
    }

bool AirToNirLowerer::resolve_argbuf_ptr_field(const PointerRef &ab_ptr, uint32_t byte_off, uint32_t res_ptr_tid, PointerRef &out_ptr, bool record_meta) {
        if (!ab_ptr.argbuf_fields) return false;
        const AirArgBufField *hit = nullptr;
        uint32_t array_elem = 0;
        for (const auto &f : *ab_ptr.argbuf_fields) {
            const uint32_t min_span = std::max(1u, f.array_length) * 8u;
            const uint32_t span = std::max(min_span, f.byte_size);
            if (byte_off >= f.byte_offset && byte_off < f.byte_offset + span) {
                hit = &f;
                array_elem = (byte_off - f.byte_offset) / 8u;
                break;
            }
        }
        if (!hit) return false;
        const uint32_t field_id = hit->location_index + array_elem;
        // Tier-1 argument buffer slot layout:
        //   slot = 256 + metal_index * 32 + field_id  (max 32 argbufs x 32 fields = 1024 slots, total 1280).
        // Reject out-of-range indices honestly instead of colliding with metal_index + 1!
        if (ab_ptr.metal_index >= 32u || field_id >= 32u) {
            if (record_meta) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "argument buffer '" + ab_ptr.argbuf_name + "' slot out of 32-slot-per-argbuf range: buffer(" +
                                std::to_string(ab_ptr.metal_index) + ") id(" + std::to_string(field_id) + ")");
            }
            return false;
        }
        const uint32_t slot = 256u + ab_ptr.metal_index * 32u + field_id;
        out_ptr = PointerRef{};
        out_ptr.metal_index = field_id;
        out_ptr.desc_slot = slot;
        out_ptr.access = hit->access ? hit->access : static_cast<uint32_t>(GM_AIR_ACCESS_READ);
        out_ptr.address_space = hit->address_space;
        out_ptr.buffer_size = hit->buffer_size;
        out_ptr.pointee_tid = (res_ptr_tid < cur_mod_->types.size() && cur_mod_->types[res_ptr_tid].kind == TypeKind::Pointer)
                                  ? cur_mod_->types[res_ptr_tid].elem_type
                                  : 0;
        out_ptr.byte_offset = nir_imm_int(&b_, 0);

        AirArgMeta rec_arg{};
        rec_arg.location_index = field_id;
        rec_arg.address_space = hit->address_space;
        rec_arg.access = out_ptr.access;
        rec_arg.type_size = hit->type_size;
        rec_arg.buffer_size = hit->buffer_size;
        rec_arg.tex_dim = hit->tex_dim;
        rec_arg.tex_array = hit->tex_array;
        rec_arg.tex_depth = hit->tex_depth;
        rec_arg.arg_name = ab_ptr.argbuf_name.empty() ? hit->field_name : (ab_ptr.argbuf_name + "." + hit->field_name);

        if (hit->kind == AirArgKind::Buffer) {
            if (hit->address_space == 2 && !(out_ptr.access & GM_AIR_ACCESS_WRITE) &&
                hit->buffer_size > 0u && hit->buffer_size <= 65536u) {
                out_ptr.kind = PtrKind::ConstantBuffer;
                if (record_meta) record_binding(GM_AIR_BIND_BUFFER_CONSTANT, rec_arg, slot);
            } else {
                out_ptr.kind = PtrKind::DeviceBuffer;
                if (record_meta) record_binding(GM_AIR_BIND_BUFFER_DEVICE, rec_arg, slot);
            }
            return true;
        }
        if (hit->kind == AirArgKind::Texture) {
            out_ptr.kind = PtrKind::Texture;
            out_ptr.tex_dim = hit->tex_dim;
            out_ptr.tex_array = hit->tex_array;
            out_ptr.tex_depth = hit->tex_depth;
            if (record_meta) record_binding(GM_AIR_BIND_TEXTURE, rec_arg, slot);
            return true;
        }
        if (hit->kind == AirArgKind::Sampler) {
            out_ptr.kind = PtrKind::Sampler;
            if (record_meta) record_binding(GM_AIR_BIND_SAMPLER, rec_arg, slot);
            return true;
        }
        if (hit->kind == AirArgKind::VisibleFunctionTable) {
            out_ptr.kind = PtrKind::VisibleFuncTable;
            out_ptr.vft_location = field_id;
            if (record_meta) record_binding(GM_AIR_BIND_VISIBLE_FN_TABLE, rec_arg, slot);
            return true;
        }
        return false;
    }

nir_def * AirToNirLowerer::try_fold_const_global_load(nir_variable *var, nir_def *byte_off, uint32_t res_tid) {
        auto it = const_global_shadow_.find(var);
        if (it == const_global_shadow_.end()) return nullptr;
        uint64_t bo = 0;
        if (!eval_const_u64(byte_off, bo)) return nullptr;
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!get_vec_info(res_tid, nc, bs, fp) || nc > 16) return nullptr;
        const bool is_half = (cur_mod_->types[res_tid].kind == TypeKind::Half ||
                              (cur_mod_->types[res_tid].kind == TypeKind::Vector &&
                               cur_mod_->types[cur_mod_->types[res_tid].elem_type].kind == TypeKind::Half));
        const uint32_t mem_bs = is_half ? 16u : bs;
        const uint32_t elem_bytes = std::max(1u, mem_bs / 8u);
        const auto &words = it->second;
        const uint64_t total_bytes = static_cast<uint64_t>(words.size()) * 4u;
        if (bo + static_cast<uint64_t>(nc) * elem_bytes > total_bytes) return nullptr;

        auto read_byte = [&](uint64_t pos) -> uint8_t {
            const uint32_t wi = static_cast<uint32_t>(pos / 4u);
            const uint32_t sh = static_cast<uint32_t>((pos % 4u) * 8u);
            return static_cast<uint8_t>((words[wi] >> sh) & 0xFFu);
        };
        nir_def *lanes[16];
        for (uint32_t ci = 0; ci < nc; ++ci) {
            uint64_t raw = 0;
            for (uint32_t bi = 0; bi < elem_bytes; ++bi) {
                raw |= static_cast<uint64_t>(read_byte(bo + ci * elem_bytes + bi)) << (bi * 8u);
            }
            if (bs == 1) {
                lanes[ci] = nir_imm_bool(&b_, (raw & 1u) != 0);
            } else if (is_half && bs == 32) {
                lanes[ci] = nir_imm_float(&b_, fp16_bits_to_float32(static_cast<uint16_t>(raw & 0xFFFFu)));
            } else {
                lanes[ci] = nir_imm_intN_t(&b_, raw, bs);
            }
        }
        return (nc == 1) ? lanes[0] : nir_vec(&b_, lanes, nc);
    }

bool AirToNirLowerer::lower_load(const PointerRef &ptr, uint32_t res_tid, uint32_t align, AirVal &out,
                                 uint32_t load_val_id, enum gl_access_qualifier extra_access) {
        const bool is_coh_or_vol =
            (static_cast<unsigned>(extra_access) & (ACCESS_COHERENT | ACCESS_VOLATILE)) != 0u;
        auto merge_acc = [&](unsigned base) -> enum gl_access_qualifier {
            if (is_coh_or_vol) base &= ~static_cast<unsigned>(ACCESS_CAN_REORDER);
            return static_cast<enum gl_access_qualifier>(base | static_cast<unsigned>(extra_access));
        };
        out.type_id = res_tid;
        if (ptr.kind == PtrKind::PredicatedOff ||
            (ptr.kind == PtrKind::Invalid && ptr.is_null_or_dead_const)) {
            out = make_zero_val(res_tid);
            return true;
        }
        if (ptr.kind == PtrKind::FuncConstGlobal) {
            out.ssa = load_func_constant(ptr.fc_index, res_tid, ptr.byte_offset);
            return true;
        }
        if (auto matrices = matrix_arrays_.find(ptr.local_var);
            ptr.kind == PtrKind::LocalAlloca && matrices != matrix_arrays_.end()) {
            nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
            if (is_simd_matrix_type(res_tid)) {
                const uint32_t words = matrices->second / 128;
                nir_def *first = nir_imul_imm(&b_, nir_udiv_imm(&b_, off, matrices->second), words), *w[2];
                nir_deref_instr *array = nir_build_deref_var(&b_, ptr.local_var);
                for (uint32_t i = 0; i < words; ++i)
                    w[i] = nir_load_deref(&b_, nir_build_deref_array(&b_, array, nir_iadd_imm(&b_, first, i)));
                out.is_cmat = simd_matrix_elem(res_tid, out.cmat_elem);
                out.cmat_lane = words == 2 ? nir_vec2(&b_, w[0], w[1]) : nir_unpack_32_2x16(&b_, w[0]);
                return true;
            }
            nir_def *owned = nullptr, *kept = simd_matrix_array_offset(matrices->second, off, owned);
            uint32_t nc = 1, bs = 32;
            bool fp = false, known = false;
            if (!get_vec_info(res_tid, nc, bs, fp) || nc * bs > matrices->second / 4)
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "mismatched load from an array of matrices");
            if (owned && eval_const_bool(owned, known) && !known) {
                out = make_zero_val(res_tid);
                return true;
            }
            out.ssa = load_from_word_array(ptr.local_var, kept, res_tid);
            return true;
        }
        if (ptr.kind == PtrKind::LocalAlloca && ptr.local_var &&
            res_tid < cur_mod_->types.size() && cur_mod_->types[res_tid].kind == TypeKind::Pointer) {
            nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
            const uint32_t ptid = cur_mod_->types[res_tid].elem_type;
            auto vit = local_alloca_ptrs_.find(ptr.local_var);
            uint64_t bo = 0;
            if (eval_const_u64(off, bo)) {
                if (vit != local_alloca_ptrs_.end()) {
                    auto oit = vit->second.find(bo);
                    if (oit != vit->second.end()) {
                        const LocalPtrSlot &lps = oit->second;
                        if (lps.bases.empty()) {
                            out = make_zero_val(res_tid);
                            if (out.is_ptr) out.ptr.is_null_or_dead_const = true;
                            return true;
                        }
                        out.is_ptr = true;
                        out.ptr = load_local_ptr_slot(lps, ptid);
                        return true;
                    }
                }
            } else if (vit != local_alloca_ptrs_.end() && !vit->second.empty()) {
                std::vector<std::pair<uint64_t, const LocalPtrSlot *>> all_slots;
                std::vector<std::pair<uint64_t, const LocalPtrSlot *>> matched_slots;
                all_slots.reserve(vit->second.size());
                matched_slots.reserve(vit->second.size());
                bool any_non_empty = false;
                bool any_matched_non_empty = false;
                for (const auto &[slot_off, lps] : vit->second) {
                    if (!lps.bases.empty()) any_non_empty = true;
                    all_slots.push_back({slot_off, &lps});
                    bool slot_compat = lps.bases.empty();
                    for (const auto &b : lps.bases) {
                        if (ptr_base_matches_result_ptr_type(b, res_tid)) {
                            slot_compat = true;
                            any_matched_non_empty = true;
                            break;
                        }
                    }
                    if (slot_compat) matched_slots.push_back({slot_off, &lps});
                }
                auto &slots = any_matched_non_empty ? matched_slots : all_slots;
                if (any_non_empty && !slots.empty()) {
                    std::sort(slots.begin(), slots.end(),
                              [](const auto &a, const auto &b) { return a.first < b.first; });
                    auto build_dyn_slot_tree = [&](auto &self, size_t lo, size_t hi) -> PointerRef {
                        if (lo + 1u >= hi) {
                            return load_local_ptr_slot(*slots[lo].second, ptid);
                        }
                        const size_t mid = lo + (hi - lo) / 2u;
                        nir_def *cond = (lo + 1u == mid)
                                            ? nir_ieq(&b_, off, nir_imm_intN_t(&b_, slots[lo].first, off->bit_size))
                                            : nir_ult(&b_, off, nir_imm_intN_t(&b_, slots[mid].first, off->bit_size));
                        PointerRef lhs = self(self, lo, mid);
                        PointerRef rhs = self(self, mid, hi);
                        return combine_selected_ptrs(cond, lhs, rhs, ptid);
                    };
                    out.is_ptr = true;
                    out.ptr = build_dyn_slot_tree(build_dyn_slot_tree, 0u, slots.size());
                    return true;
                }
            }
            if (opts_.tier2_argbuf && ptr.local_var && !ptr.local_is_scalar_or_vec) {
                nir_def *widx = nir_ushr_imm(&b_, off, 2);
                nir_def *w0 = nir_load_deref(&b_, nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), widx));
                nir_def *w1 = nir_load_deref(&b_, nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), nir_iadd_imm(&b_, widx, 1)));
                out.is_ptr = true;
                out.ptr = PointerRef{};
                out.ptr.kind = PtrKind::GlobalAddr;
                out.ptr.global_va = nir_pack_64_2x32_split(&b_, w0, w1);
                out.ptr.pointee_tid = ptid;
                out.ptr.byte_offset = nir_imm_int(&b_, 0);
                out.ptr.is_constant_space = (cur_mod_->types[res_tid].addr_space == 2u);
                return true;
            }
            out = make_zero_val(res_tid);
            return true;
        }
        // Handle struct & small array load by decomposing into element loads
        if (res_tid < cur_mod_->types.size() && cur_mod_->types[res_tid].kind == TypeKind::Struct) {
            out.is_agg = true;
            const AirType &st = cur_mod_->types[res_tid];
            for (uint32_t fi = 0; fi < st.fields.size(); ++fi) {
                PointerRef fp = ptr;
                const uint32_t foff = cur_mod_->struct_field_offset(res_tid, fi);
                if (foff > 0) {
                    fp.byte_offset = fp.byte_offset ? nir_iadd_imm(&b_, fp.byte_offset, static_cast<int>(foff))
                                                    : nir_imm_int(&b_, static_cast<int>(foff));
                }
                AirVal fv;
                if (!lower_load(fp, st.fields[fi], 1, fv, 0u, extra_access)) return false;
                out.agg.push_back(std::move(fv));
            }
            return true;
        }
        if (res_tid < cur_mod_->types.size() &&
            ((cur_mod_->types[res_tid].kind == TypeKind::Array && cur_mod_->types[res_tid].count <= 64u) ||
             is_wide_vector_type(res_tid))) {
            out.is_agg = true;
            const AirType &at = cur_mod_->types[res_tid];
            const uint32_t esz = cur_mod_->type_size_bytes(at.elem_type);
            const uint32_t eal = cur_mod_->type_align_bytes(at.elem_type);
            const uint32_t stride = (eal > 1) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
            for (uint32_t ei = 0; ei < static_cast<uint32_t>(at.count); ++ei) {
                PointerRef ep = ptr;
                if (ei * stride > 0) {
                    ep.byte_offset = ep.byte_offset ? nir_iadd_imm(&b_, ep.byte_offset, static_cast<int>(ei * stride))
                                                    : nir_imm_int(&b_, static_cast<int>(ei * stride));
                }
                AirVal ev;
                if (!lower_load(ep, at.elem_type, 1, ev, 0u, extra_access)) return false;
                out.agg.push_back(std::move(ev));
            }
            return true;
        }
        // Handle loading a resource handle from a pointer-to-resource-array entry arg (e.g. array<texture2d, N>).
        if (ptr.is_resource_array_ptr &&
            (ptr.kind == PtrKind::Texture || ptr.kind == PtrKind::Sampler ||
             ptr.kind == PtrKind::DeviceBuffer || ptr.kind == PtrKind::ConstantBuffer) &&
            res_tid < cur_mod_->types.size()) {
            const AirType &rt = cur_mod_->types[res_tid];
            if (rt.kind == TypeKind::Pointer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                out.is_ptr = true;
                out.ptr = resolve_resource_array_ptr_load(ptr, off, rt.elem_type);
                return true;
            }
            if (rt.kind == TypeKind::Integer && rt.bit_width == 64u) {
                // LLVM SROA / InstCombine scalarized 8-byte opaque handle copy (bitcast + load i64).
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                out.is_ptr = true;
                out.ptr = resolve_resource_array_ptr_load(ptr, off, 0u);
                out.ssa = nir_imm_int64(&b_, 1);
                return true;
            }
        }
        // Handle loading a resource pointer (device/constant buffer, texture, sampler, VFT) from an Argument Buffer!
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false &&
            res_tid < cur_mod_->types.size() && cur_mod_->types[res_tid].kind == TypeKind::Pointer) {
            nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                return lower_load(chosen, res_tid, align, out, 0u, extra_access);
            }
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            tp.byte_offset = off;
            fp_p.byte_offset = off;
            AirVal tv, fv;
            if (!lower_load(tp, res_tid, align, tv, 0u, extra_access) ||
                !lower_load(fp_p, res_tid, align, fv, 0u, extra_access)) return false;
            if (!tv.is_ptr || !fv.is_ptr) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "Selected pointer load yielded non-pointer");
            const uint32_t ptid = cur_mod_->types[res_tid].elem_type;
            out.is_ptr = true;
            out.ptr = combine_selected_ptrs(ptr.sel_cond, tv.ptr, fv.ptr, ptid);
            return true;
        }
        if (res_tid < cur_mod_->types.size() && cur_mod_->types[res_tid].kind == TypeKind::Pointer) {
            if (ptr.kind == PtrKind::BufferArray) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                const uint32_t ptid = cur_mod_->types[res_tid].elem_type;
                uint64_t bo = 0;
                if (eval_const_u64(off, bo)) {
                    const uint32_t elem_idx = static_cast<uint32_t>(bo / 8u);
                    const uint32_t slot = ptr.metal_index + elem_idx;
                    if (elem_idx < ptr.array_length && slot < 31u) {
                        out.is_ptr = true;
                        out.ptr = PointerRef{};
                        out.ptr.kind = PtrKind::DeviceBuffer;
                        out.ptr.metal_index = slot;
                        out.ptr.desc_slot = slot;
                        out.ptr.access = ptr.access ? ptr.access
                                                    : static_cast<uint32_t>(GM_AIR_ACCESS_READ | GM_AIR_ACCESS_WRITE);
                        out.ptr.pointee_tid = ptid;
                        out.ptr.byte_offset = nir_imm_int(&b_, 0);
                        return true;
                    }
                    out = make_zero_val(res_tid);
                    return true;
                }
                const uint32_t n = std::min<uint32_t>(ptr.array_length, 31u - std::min<uint32_t>(ptr.metal_index, 31u));
                if (n == 0u) {
                    out = make_zero_val(res_tid);
                    return true;
                }
                std::vector<PointerRef> elems;
                elems.reserve(n);
                for (uint32_t k = 0; k < n; ++k) {
                    PointerRef ep{};
                    ep.kind = PtrKind::DeviceBuffer;
                    ep.metal_index = ptr.metal_index + k;
                    ep.desc_slot = ptr.metal_index + k;
                    ep.access = ptr.access ? ptr.access
                                           : static_cast<uint32_t>(GM_AIR_ACCESS_READ | GM_AIR_ACCESS_WRITE);
                    ep.pointee_tid = ptid;
                    elems.push_back(std::move(ep));
                }
                nir_def *elem_idx = nir_ushr_imm(&b_, off, 3);
                out.is_ptr = true;
                out.ptr = build_selected_ptr_tree_rec(elems, 0u, elems.size(), elem_idx, nir_imm_int(&b_, 0), ptid);
                return true;
            }
            if (!opts_.tier2_argbuf && ptr.kind == PtrKind::ArgumentBuffer && ptr.argbuf_fields && !ptr.argbuf_fields->empty()) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                uint64_t bo = 0;
                if (eval_const_u64(off, bo)) {
                    PointerRef resolved;
                    if (resolve_argbuf_ptr_field(ptr, static_cast<uint32_t>(bo), res_tid, resolved, true)) {
                        out.is_ptr = true;
                        out.ptr = std::move(resolved);
                        return true;
                    }
                    if (status_ != GM_AIR_OK) return false;
                } else {
                    const uint32_t ptid = cur_mod_->types[res_tid].elem_type;
                    std::vector<std::pair<uint64_t, PointerRef>> cands;
                    for (const auto &f : *ptr.argbuf_fields) {
                        if (f.kind == AirArgKind::Unknown) continue;
                        const uint32_t min_span = std::max(1u, f.array_length) * 8u;
                        const uint32_t span = std::max(min_span, f.byte_size);
                        for (uint32_t foff = f.byte_offset; foff + 8u <= f.byte_offset + span; foff += 8u) {
                            PointerRef resolved;
                            if (resolve_argbuf_ptr_field(ptr, foff, res_tid, resolved, false) &&
                                ptr_base_matches_result_ptr_type(resolved, res_tid)) {
                                if (!resolve_argbuf_ptr_field(ptr, foff, res_tid, resolved, true)) {
                                    if (status_ != GM_AIR_OK) return false;
                                    continue;
                                }
                                cands.push_back({foff, std::move(resolved)});
                            }
                        }
                    }
                    if (!cands.empty()) {
                        std::sort(cands.begin(), cands.end(),
                                  [](const auto &a, const auto &b) { return a.first < b.first; });
                        auto build_ab_tree = [&](auto &self, size_t lo, size_t hi) -> PointerRef {
                            if (lo + 1u >= hi) return cands[lo].second;
                            const size_t mid = lo + (hi - lo) / 2u;
                            nir_def *cond = (lo + 1u == mid)
                                                ? nir_ieq(&b_, off, nir_imm_intN_t(&b_, cands[lo].first, off->bit_size))
                                                : nir_ult(&b_, off, nir_imm_intN_t(&b_, cands[mid].first, off->bit_size));
                            return combine_selected_ptrs(cond, self(self, lo, mid), self(self, mid, hi), ptid);
                        };
                        out.is_ptr = true;
                        out.ptr = build_ab_tree(build_ab_tree, 0u, cands.size());
                        return true;
                    }
                }
            }
            // Tier 2 Argument Buffer / device pointer / descriptor-table load -> 64-bit GlobalAddr
            nir_def *va64 = nullptr;
            if (ptr.kind == PtrKind::GlobalAddr) {
                nir_def *addr = effective_global_va(ptr);
                struct _nir_load_global_indices gidx{};
                unsigned base_acc = ptr.is_constant_space
                                        ? static_cast<unsigned>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)
                                        : 0u;
                gidx.access = merge_acc(base_acc);
                gidx.align_mul = std::max(8u, align);
                gidx.align_offset = 0;
                nir_def *pair = _nir_build_load_global(&b_, 2, 32, addr, gidx);
                va64 = nir_pack_64_2x32(&b_, pair);
            } else if (ptr.kind == PtrKind::ArgumentBuffer || ptr.kind == PtrKind::ConstantBuffer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                // Tier-2 ArgBuf Constant Pointer -> Bindless UBO (ubo_load / ubo_load) promotion:
                // When this 64-bit constant-space (as=2) pointer is strictly read-only, bind a
                // dedicated constant buffer descriptor in slots 200..231 at commit time (folding
                // spvDynamicOffsets into base_va + dyn_off when present!) so constant offsets
                // lower to hardware ubo_load in the preamble and dynamic offsets use legacy backend's
                // dedicated Constant Cache (ubo_load) with zero TP contention or SP Memory Read!
                if (!is_coh_or_vol && load_val_id != 0u && !ptr.is_promoted_tp_argbuf && ptr.metal_index < 31u &&
                    can_promote_argbuf_tp_in_stage()) {
                    uint32_t tp_slot = UINT32_MAX;
                    bool has_folded_dyn = false;
                    uint8_t promoted_ssbo_mode = 0u;
                    if (has_pre_an_) {
                        if (auto pit = promoted_load_slot_.find(load_val_id); pit != promoted_load_slot_.end()) {
                            tp_slot = pit->second;
                            auto dit = promoted_load_has_dyn_.find(load_val_id);
                            has_folded_dyn = (dit != promoted_load_has_dyn_.end() && dit->second);
                            auto sit = promoted_load_ssbo_mode_.find(load_val_id);
                            promoted_ssbo_mode = (sit != promoted_load_ssbo_mode_.end()) ? sit->second : 0u;
                        }
                    } else if (auto ait = promotable_argbuf_tp_loads_.find(load_val_id);
                               ait != promotable_argbuf_tp_loads_.end()) {
                        uint64_t bo = 0;
                        if (eval_const_u64(off, bo) && bo <= 0xFFFFu) {
                            promoted_ssbo_mode = ait->second.ssbo_mode;
                            tp_slot = get_or_alloc_argbuf_tp_slot(
                                ptr.metal_index, static_cast<uint32_t>(bo),
                                cur_mod_->types[res_tid].addr_space,
                                ait->second.dyn_buf_idx, ait->second.dyn_byte_off,
                                ait->second.max_bytes, promoted_ssbo_mode);
                            has_folded_dyn = (ait->second.dyn_buf_idx < 31u);
                        }
                    }
                    const bool is_valid_tp = (tp_slot != UINT32_MAX);
                    const bool is_direct_ubo = (is_valid_tp && (tp_slot & 0x80000000u) != 0u);
                    if (is_direct_ubo || (is_valid_tp && tp_slot < 232u)) {
                        out.is_ptr = true;
                        out.ptr = PointerRef{};
                        if (!is_direct_ubo && (promoted_ssbo_mode == 4u || promoted_ssbo_mode == 5u)) {
                            out.ptr.kind = (promoted_ssbo_mode == 4u) ? PtrKind::Texture : PtrKind::Sampler;
                            out.ptr.metal_index = ptr.metal_index;
                            out.ptr.desc_slot = tp_slot;
                            out.ptr.access = GM_AIR_ACCESS_READ;
                            out.ptr.is_promoted_tp_argbuf = true;
                            out.ptr.pointee_tid = cur_mod_->types[res_tid].elem_type;
                            if (promoted_ssbo_mode == 4u &&
                                out.ptr.pointee_tid < cur_mod_->types.size() &&
                                cur_mod_->types[out.ptr.pointee_tid].kind == TypeKind::Opaque) {
                                parse_tex_type_from_opaque_name(
                                    cur_mod_->types[out.ptr.pointee_tid].name,
                                    out.ptr.tex_dim, out.ptr.tex_array, out.ptr.tex_depth);
                            }
                            return true;
                        }
                        const bool is_promoted_ssbo = (!is_direct_ubo && promoted_ssbo_mode != 0u);
                        out.ptr.kind = is_promoted_ssbo ? PtrKind::DeviceBuffer : PtrKind::ConstantBuffer;
                        out.ptr.metal_index = ptr.metal_index;
                        out.ptr.desc_slot = is_direct_ubo ? (tp_slot & 0xFFu) : tp_slot;
                        out.ptr.is_direct_ubo = is_direct_ubo;
                        out.ptr.address_space = is_promoted_ssbo ? 1u : 2u;
                        out.ptr.access = GM_AIR_ACCESS_READ;
                        out.ptr.is_constant_space = !is_promoted_ssbo;
                        out.ptr.is_promoted_tp_argbuf = true;
                        out.ptr.is_promoted_tp_u8_buf = (!is_direct_ubo && promoted_ssbo_mode == 2u);
                        out.ptr.is_promoted_lsu_ssbo = (!is_direct_ubo && promoted_ssbo_mode == 3u);
                        out.ptr.has_folded_dyn_off = has_folded_dyn;
                        out.ptr.pointee_tid = cur_mod_->types[res_tid].elem_type;
                        out.ptr.byte_offset = nir_imm_int(&b_, 0);
                        return true;
                    }
                }
                nir_def *buf = (opts_.bindless && !ptr.is_direct_ubo)
                                   ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                                   : nir_imm_int(&b_, static_cast<int>(ptr.is_direct_ubo ? ptr.desc_slot : ptr.metal_index));
                struct _nir_load_ubo_indices idx{};
                idx.align_mul = std::max(4u, align);
                idx.align_offset = 0;
                idx.range_base = 0;
                idx.range = ptr.buffer_size ? ptr.buffer_size : 65536u;
                nir_def *pair = _nir_build_load_ubo(&b_, 2, 32, buf, off, idx);
                va64 = nir_pack_64_2x32(&b_, pair);
            } else if (ptr.kind == PtrKind::DeviceBuffer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                nir_def *buf = opts_.bindless
                                   ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                                   : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
                struct _nir_load_ssbo_indices idx{};
                const bool is_cfg_ro_direct =
                    !ptr.is_promoted_tp_argbuf && ptr.metal_index < 31u &&
                    ((cfg_ro_direct_dev_mask_ & (1u << ptr.metal_index)) != 0u);
                (void)is_cfg_ro_direct;
                unsigned base_acc = 0u;
                if (ptr.address_space == 2u) {
                    base_acc = static_cast<unsigned>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
                } else if (!(ptr.access & GM_AIR_ACCESS_WRITE)) {
                    base_acc = static_cast<unsigned>(ACCESS_NON_WRITEABLE);
                }
                idx.access = merge_acc(base_acc);
                idx.align_mul = std::max(4u, align);
                idx.align_offset = 0;
                nir_def *pair = _nir_build_load_ssbo(&b_, 2, 32, buf, off, idx);
                va64 = nir_pack_64_2x32(&b_, pair);
            } else if (ptr.kind == PtrKind::ThreadgroupBuffer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                nir_def *sh_off = threadgroup_offset(ptr, off);
                struct _nir_load_shared_indices idx{};
                idx.base = 0;
                idx.align_mul = std::max(4u, align);
                idx.align_offset = 0;
                nir_def *pair = _nir_build_load_shared(&b_, 2, 32, sh_off, idx);
                va64 = nir_pack_64_2x32(&b_, pair);
            }
            /* An os_log object holds the keys of its strings. */
            if (ptr.kind == PtrKind::ConstGlobalData && module_logs()) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                auto load_word = [&](uint32_t offset) {
                    return nir_load_deref(&b_, nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var),
                                                                     nir_ushr_imm(&b_, nir_iadd_imm(&b_, off, offset), 2)));
                };
                va64 = nir_pack_64_2x32_split(&b_, load_word(0), load_word(4));
            }
            if (va64) {
                out.is_ptr = true;
                out.ptr = PointerRef{};
                out.ptr.kind = PtrKind::GlobalAddr;
                out.ptr.global_va = va64;
                out.ptr.pointee_tid = cur_mod_->types[res_tid].elem_type;
                out.ptr.byte_offset = nir_imm_int(&b_, 0);
                out.ptr.is_constant_space = (cur_mod_->types[res_tid].addr_space == 2u);
                return true;
            }
            if (ptr.kind == PtrKind::ArgumentBuffer) {
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                            "argument buffer '" + ptr.argbuf_name + "' pointer load failed");
            }
        }

        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!get_vec_info(res_tid, nc, bs, fp)) {
            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported load result type");
        }
        const bool is_half_mem = (cur_mod_->types[res_tid].kind == TypeKind::Half ||
                                  (cur_mod_->types[res_tid].kind == TypeKind::Vector &&
                                   cur_mod_->types[cur_mod_->types[res_tid].elem_type].kind == TypeKind::Half));
        const uint32_t load_bs = (is_half_mem && !opts_.allow_fp16) ? 16u : (bs == 1 ? 8u : bs);
        const uint32_t eff_align = std::max(1u, align ? align : (load_bs / 8u));
        nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);

        if (ptr.kind == PtrKind::LocalAlloca) {
            if (ptr.local_is_scalar_or_vec && ptr.local_elem_tid == res_tid) {
                out.ssa = nir_load_var(&b_, ptr.local_var);
                return true;
            }
            if (ptr.local_is_typed_array && ptr.local_elem_tid == res_tid && ptr.local_elem_stride > 0) {
                nir_def *idx = nir_udiv_imm(&b_, off, ptr.local_elem_stride);
                nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), idx);
                out.ssa = nir_load_deref(&b_, d);
                return true;
            }
            if (!ptr.local_var || !glsl_type_is_array(ptr.local_var->type)) {
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "mismatched raw load from typed alloca");
            }
            out.ssa = load_from_word_array(ptr.local_var, off, res_tid);
            // Preserve pointer provenance across SROA/InstCombine i64 handle copies through LocalAlloca.
            if (res_tid < cur_mod_->types.size() && cur_mod_->types[res_tid].kind == TypeKind::Integer &&
                cur_mod_->types[res_tid].bit_width == 64u) {
                uint64_t bo = 0;
                if (eval_const_u64(off, bo)) {
                    if (auto vit = local_alloca_ptrs_.find(ptr.local_var); vit != local_alloca_ptrs_.end()) {
                        if (auto oit = vit->second.find(bo); oit != vit->second.end() && !oit->second.bases.empty()) {
                            out.is_ptr = true;
                            out.ptr = load_local_ptr_slot(oit->second, 0u);
                        }
                    }
                }
            }
            return true;
        }
        if (ptr.kind == PtrKind::ConstGlobalData) {
            if (nir_def *folded = try_fold_const_global_load(ptr.local_var, off, res_tid)) {
                out.ssa = folded;
                return true;
            }
            out.ssa = load_from_word_array(ptr.local_var, off, res_tid);
            return true;
        }
        if (ptr.kind == PtrKind::ConstantBuffer || ptr.kind == PtrKind::ArgumentBuffer) {
            nir_def *buf = (opts_.bindless && !ptr.is_direct_ubo)
                               ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                               : nir_imm_int(&b_, static_cast<int>(ptr.is_direct_ubo ? ptr.desc_slot : ptr.metal_index));
            const uint32_t elem_bytes = std::max(1u, load_bs / 8u);
            uint64_t const_off_u64 = 0u;
            const bool off_is_const = eval_const_u64(off, const_off_u64);
            auto emit_ubo_chunk = [&](uint32_t chunk_nc, nir_def *chunk_off) -> nir_def * {
                struct _nir_load_ubo_indices idx{};
                idx.align_mul = eff_align;
                idx.align_offset = 0;
                idx.range_base = 0;
                if (ptr.is_promoted_tp_argbuf) {
                    idx.range = off_is_const ? (chunk_nc * elem_bytes) : ~0u;
                } else {
                    idx.range = ptr.buffer_size ? ptr.buffer_size : 65536u;
                }
                return _nir_build_load_ubo(&b_, chunk_nc, load_bs, buf, chunk_off, idx);
            };
            nir_def *v = nullptr;
            if (nc <= 4u) {
                v = emit_ubo_chunk(nc, off);
            } else {
                nir_def *lanes[16];
                for (uint32_t ci = 0; ci < nc; ) {
                    const uint32_t chunk = std::min(4u, nc - ci);
                    nir_def *coff = (ci == 0) ? off : nir_iadd_imm(&b_, off, static_cast<int>(ci * elem_bytes));
                    nir_def *cv = emit_ubo_chunk(chunk, coff);
                    for (uint32_t k = 0; k < chunk; ++k) {
                        lanes[ci + k] = (chunk == 1) ? cv : nir_channel(&b_, cv, k);
                    }
                    ci += chunk;
                }
                v = nir_vec(&b_, lanes, nc);
            }
            if (is_half_mem && !opts_.allow_fp16) v = nir_f2f32(&b_, v);
            else if (bs == 1) v = nir_i2b(&b_, v);
            out.ssa = v;
            return true;
        }
        if (ptr.kind == PtrKind::GlobalAddr) {
            nir_def *addr = effective_global_va(ptr);
            const uint32_t elem_bytes = std::max(1u, load_bs / 8u);
            const enum gl_access_qualifier gacc = merge_acc(
                ptr.is_constant_space ? static_cast<unsigned>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER) : 0u);
            nir_def *v = nullptr;
            if (nc <= 4u) {
                struct _nir_load_global_indices gidx{};
                gidx.access = gacc;
                gidx.align_mul = eff_align;
                gidx.align_offset = 0;
                v = _nir_build_load_global(&b_, nc, load_bs, addr, gidx);
            } else {
                nir_def *lanes[16];
                for (uint32_t ci = 0; ci < nc; ) {
                    const uint32_t chunk = std::min(4u, nc - ci);
                    nir_def *caddr = (ci == 0) ? addr : nir_iadd_imm(&b_, addr, static_cast<int64_t>(ci * elem_bytes));
                    struct _nir_load_global_indices gidx{};
                    gidx.access = gacc;
                    gidx.align_mul = eff_align;
                    gidx.align_offset = 0;
                    nir_def *cv = _nir_build_load_global(&b_, chunk, load_bs, caddr, gidx);
                    for (uint32_t k = 0; k < chunk; ++k) {
                        lanes[ci + k] = (chunk == 1) ? cv : nir_channel(&b_, cv, k);
                    }
                    ci += chunk;
                }
                v = nir_vec(&b_, lanes, nc);
            }
            if (is_half_mem && !opts_.allow_fp16) v = nir_f2f32(&b_, v);
            else if (bs == 1) v = nir_i2b(&b_, v);
            out.ssa = v;
            return true;
        }
        if (ptr.kind == PtrKind::DeviceBuffer) {
            nir_def *buf = opts_.bindless
                               ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                               : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
            if (!is_coh_or_vol && ptr.is_promoted_tp_u8_buf && opts_.bindless && load_bs == 8u && nc == 1u) {
                // Pure-i8 promoted Tier-2 ArgBuf buffer packed as 1D u8_buf 1D buffer texture:
                // emit single-instruction nir_texop_txf (GLSL_SAMPLER_DIM_BUF) -> hardware
                // `isam.base1.1d (u32)(x)` through 32 KiB/SP TP L1 cache (zero shift/mask/cov)!
                nir_tex_instr *tex = nir_tex_instr_create(b_.shader, 2u);
                tex->op = nir_texop_txf;
                tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
                tex->is_array = false;
                tex->is_shadow = false;
                tex->coord_components = 1;
                tex->dest_type = nir_type_uint32;
                tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, buf);
                tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, as_u32(off));
                nir_def_init(&tex->instr, &tex->def, 4, 32);
                nir_builder_instr_insert(&b_, &tex->instr);
                nir_def *u32_v = nir_channel(&b_, &tex->def, 0);
                nir_def *v = nir_u2u8(&b_, u32_v);
                promoted_u8_txf_u32_[v] = u32_v;
                if (bs == 1) v = nir_i2b(&b_, v);
                out.ssa = v;
                return true;
            }
            struct _nir_load_ssbo_indices idx{};
            const bool is_cfg_ro_direct =
                !ptr.is_promoted_tp_argbuf && ptr.metal_index < 31u &&
                ((cfg_ro_direct_dev_mask_ & (1u << ptr.metal_index)) != 0u);
            const bool can_reorder_tp =
                !ptr.is_promoted_lsu_ssbo &&
                ((ptr.address_space == 2u) || ptr.is_promoted_tp_argbuf ||
                 !module_has_device_writes_ || is_cfg_ro_direct);
            (void)is_cfg_ro_direct;
            (void)can_reorder_tp;
            // Scalar cache (SMEM/K$) reordering is permitted strictly for Metal constant
            // address space (addrspace(2)); device buffers remain on VMEM to stay coherent
            // with writable aliases in the same dispatch or command buffer.
            unsigned base_acc = 0u;
            if (ptr.address_space == 2u) {
                base_acc = static_cast<unsigned>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
            } else if (!(ptr.access & GM_AIR_ACCESS_WRITE)) {
                base_acc = static_cast<unsigned>(ACCESS_NON_WRITEABLE);
            }
            idx.access = merge_acc(base_acc);
            idx.align_mul = eff_align;
            idx.align_offset = 0;
            nir_def *v = nullptr;
            if (ptr.is_promoted_tp_argbuf && (load_bs == 8u || load_bs == 64u || eff_align < (load_bs / 8u))) {
                auto load_tp_u8 = [&](nir_def *boff) -> nir_def * {
                    nir_def *a2 = nir_iand_imm(&b_, boff, ~1u);
                    struct _nir_load_ssbo_indices bidx{};
                    bidx.access = idx.access;
                    bidx.align_mul = 2u;
                    bidx.align_offset = 0u;
                    nir_def *w16 = _nir_build_load_ssbo(&b_, 1, 16, buf, a2, bidx);
                    nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, boff, 1u), 3u);
                    return nir_u2u8(&b_, nir_ushr(&b_, nir_u2u32(&b_, w16), sh));
                };
                auto load_tp_u16 = [&](nir_def *boff, uint32_t al) -> nir_def * {
                    if (al >= 2u) {
                        struct _nir_load_ssbo_indices hidx{};
                        hidx.access = idx.access;
                        hidx.align_mul = al;
                        hidx.align_offset = 0u;
                        return _nir_build_load_ssbo(&b_, 1, 16, buf, boff, hidx);
                    }
                    nir_def *b0 = nir_u2u16(&b_, load_tp_u8(boff));
                    nir_def *b1 = nir_u2u16(&b_, load_tp_u8(nir_iadd_imm(&b_, boff, 1)));
                    return nir_ior(&b_, b0, nir_ishl_imm(&b_, b1, 8));
                };
                auto load_tp_u32 = [&](nir_def *boff, uint32_t al) -> nir_def * {
                    if (al >= 4u) {
                        struct _nir_load_ssbo_indices widx{};
                        widx.access = idx.access;
                        widx.align_mul = al;
                        widx.align_offset = 0u;
                        return _nir_build_load_ssbo(&b_, 1, 32, buf, boff, widx);
                    }
                    nir_def *h0 = nir_u2u32(&b_, load_tp_u16(boff, al));
                    nir_def *h1 = nir_u2u32(&b_, load_tp_u16(nir_iadd_imm(&b_, boff, 2), al));
                    return nir_ior(&b_, h0, nir_ishl_imm(&b_, h1, 16));
                };
                if (load_bs == 8u && nc == 2u && eff_align >= 2u) {
                    nir_def *w16 = load_tp_u16(off, eff_align);
                    nir_def *lanes[2] = {
                        nir_u2u8(&b_, w16),
                        nir_u2u8(&b_, nir_ushr_imm(&b_, nir_u2u32(&b_, w16), 8)),
                    };
                    v = nir_vec(&b_, lanes, 2);
                } else if (load_bs == 8u && nc == 4u && eff_align >= 4u) {
                    nir_def *w32 = load_tp_u32(off, eff_align);
                    nir_def *lanes[4] = {
                        nir_u2u8(&b_, w32),
                        nir_u2u8(&b_, nir_ushr_imm(&b_, w32, 8)),
                        nir_u2u8(&b_, nir_ushr_imm(&b_, w32, 16)),
                        nir_u2u8(&b_, nir_ushr_imm(&b_, w32, 24)),
                    };
                    v = nir_vec(&b_, lanes, 4);
                } else if (load_bs == 8u) {
                    nir_def *lanes[16]{};
                    for (uint32_t ci = 0; ci < nc; ++ci) {
                        lanes[ci] = load_tp_u8(ci == 0u ? off : nir_iadd_imm(&b_, off, static_cast<int>(ci)));
                    }
                    v = (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
                } else if (load_bs == 16u) {
                    nir_def *lanes[16]{};
                    for (uint32_t ci = 0; ci < nc; ++ci) {
                        lanes[ci] = load_tp_u16(ci == 0u ? off : nir_iadd_imm(&b_, off, static_cast<int>(ci * 2u)), eff_align);
                    }
                    v = (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
                } else if (load_bs == 32u) {
                    nir_def *lanes[16]{};
                    for (uint32_t ci = 0; ci < nc; ++ci) {
                        lanes[ci] = load_tp_u32(ci == 0u ? off : nir_iadd_imm(&b_, off, static_cast<int>(ci * 4u)), eff_align);
                    }
                    v = (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
                } else if (load_bs == 64u) {
                    nir_def *lanes[16]{};
                    for (uint32_t ci = 0; ci < nc; ++ci) {
                        nir_def *bo = (ci == 0u) ? off : nir_iadd_imm(&b_, off, static_cast<int>(ci * 8u));
                        nir_def *lo = load_tp_u32(bo, eff_align);
                        nir_def *hi = load_tp_u32(nir_iadd_imm(&b_, bo, 4), eff_align);
                        lanes[ci] = nir_pack_64_2x32_split(&b_, lo, hi);
                    }
                    v = (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
                }
            }
            if (!v) {
                v = _nir_build_load_ssbo(&b_, nc, load_bs, buf, off, idx);
            }
            if (is_half_mem && !opts_.allow_fp16) v = nir_f2f32(&b_, v);
            else if (bs == 1) v = nir_i2b(&b_, v);
            out.ssa = v;
            return true;
        }
        if (ptr.kind == PtrKind::ThreadgroupBuffer) {
            if (ptr.shared_var && ptr.shared_elem_bytes > 0u) {
                auto div_elem = [&](auto &self, nir_def *x, uint32_t eb, int depth) -> nir_def * {
                    if (eb <= 1u || !x) return x;
                    unsigned sh = 0u;
                    while ((1u << sh) < eb) ++sh;
                    uint64_t cv = 0;
                    if (eval_const_u64(x, cv) && (cv % eb) == 0ull)
                        return nir_imm_intN_t(&b_, static_cast<int64_t>(cv / eb), x->bit_size);
                    if (depth < 12 && nir_def_instr(x)->type == nir_instr_type_alu) {
                        nir_alu_instr *alu = nir_def_as_alu(x);
                        if (alu->op == nir_op_u2u32 || alu->op == nir_op_i2i32 ||
                            alu->op == nir_op_u2u64 || alu->op == nir_op_i2i64) {
                            nir_def *inner = self(self, alu->src[0].src.ssa, eb, depth + 1);
                            if (inner) return (x->bit_size == 32) ? as_u32(inner) : inner;
                        } else if (alu->op == nir_op_ishl && alu->src[0].src.ssa->num_components == 1) {
                            uint64_t k = 0;
                            if (eval_const_u64(alu->src[1].src.ssa, k) && k >= sh && k < 32u) {
                                nir_def *a = alu->src[0].src.ssa;
                                return (k == sh) ? a : nir_ishl_imm(&b_, a, static_cast<unsigned>(k - sh));
                            }
                        } else if (alu->op == nir_op_imul && alu->src[0].src.ssa->num_components == 1) {
                            uint64_t c0 = 0, c1 = 0;
                            if (eval_const_u64(alu->src[1].src.ssa, c1) && c1 > 0 && (c1 % eb) == 0ull) {
                                nir_def *a = alu->src[0].src.ssa;
                                return (c1 == eb) ? a : nir_imul_imm(&b_, a, static_cast<int64_t>(c1 / eb));
                            }
                            if (eval_const_u64(alu->src[0].src.ssa, c0) && c0 > 0 && (c0 % eb) == 0ull) {
                                nir_def *a = alu->src[1].src.ssa;
                                return (c0 == eb) ? a : nir_imul_imm(&b_, a, static_cast<int64_t>(c0 / eb));
                            }
                        } else if (alu->op == nir_op_iadd && alu->src[0].src.ssa->num_components == 1) {
                            nir_def *d0 = self(self, alu->src[0].src.ssa, eb, depth + 1);
                            nir_def *d1 = self(self, alu->src[1].src.ssa, eb, depth + 1);
                            if (d0 && d1) return nir_iadd(&b_, d0, d1);
                        }
                    }
                    return nullptr;
                };
                unsigned shift = 0u;
                while ((1u << shift) < ptr.shared_elem_bytes) ++shift;
                nir_def *eidx = div_elem(div_elem, off, ptr.shared_elem_bytes, 0);
                eidx = eidx ? as_u32(eidx) : (shift ? nir_ushr_imm(&b_, off, shift) : off);
                nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.shared_var), eidx);
                nir_def *v = nir_load_deref(&b_, d);
                if (is_half_mem && !opts_.allow_fp16 && v->bit_size == 16) v = nir_f2f32(&b_, v);
                else if (bs == 1 && v->bit_size != 1) v = nir_i2b(&b_, v);
                out.ssa = v;
                return true;
            }
            nir_def *sh_off = threadgroup_offset(ptr, off);
            struct _nir_load_shared_indices idx{};
            idx.base = 0;
            idx.align_mul = eff_align;
            idx.align_offset = 0;
            nir_def *v = _nir_build_load_shared(&b_, nc, load_bs, sh_off, idx);
            if (is_half_mem && !opts_.allow_fp16) v = nir_f2f32(&b_, v);
            else if (bs == 1) v = nir_i2b(&b_, v);
            out.ssa = v;
            return true;
        }
        if (ptr.kind == PtrKind::TaskPayload) {
            return lower_task_payload_load(ptr, res_tid, eff_align, out);
        }
        if (ptr.kind == PtrKind::PatchControlPoint) {
            return lower_patch_cp_load(ptr, res_tid, out);
        }
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                return lower_load(chosen, res_tid, align, out, 0u, extra_access);
            }
            const bool t_dead = ptr_tree_is_dead_or_null(*ptr.sel_true);
            const bool f_dead = ptr_tree_is_dead_or_null(*ptr.sel_false);
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            const bool t_ok = !t_dead && can_scalar_load_from_ptr(tp);
            const bool f_ok = !f_dead && can_scalar_load_from_ptr(fp_p);
            if (!t_ok && !f_ok) {
                // Fall through to honest failure below
            } else if (t_ok && !f_ok && !f_dead) {
                tp.byte_offset = off;
                return lower_load(tp, res_tid, align, out, 0u, extra_access);
            } else if (f_ok && !t_ok && !t_dead) {
                fp_p.byte_offset = off;
                return lower_load(fp_p, res_tid, align, out, 0u, extra_access);
            } else {
                nir_variable *tmp = create_temp_var(glsl_type_for(res_tid), "sel_ld");
                tp.byte_offset = off;
                fp_p.byte_offset = off;
                nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
                AirVal tv = t_ok ? AirVal{} : make_zero_val(res_tid);
                if (t_ok && !lower_load(tp, res_tid, align, tv, 0u, extra_access)) return false;
                if (tv.ssa) nir_store_var(&b_, tmp, tv.ssa, (1u << tv.ssa->num_components) - 1u);
                nir_push_else(&b_, nif);
                AirVal fv = f_ok ? AirVal{} : make_zero_val(res_tid);
                if (f_ok && !lower_load(fp_p, res_tid, align, fv, 0u, extra_access)) return false;
                if (fv.ssa) nir_store_var(&b_, tmp, fv.ssa, (1u << fv.ssa->num_components) - 1u);
                nir_pop_if(&b_, nif);
                out.ssa = nir_load_var(&b_, tmp);
                return true;
            }
        }
        const int res_kind = (res_tid < cur_mod_->types.size()) ? static_cast<int>(cur_mod_->types[res_tid].kind) : -1;
        const uint32_t res_bw = (res_tid < cur_mod_->types.size()) ? cur_mod_->types[res_tid].bit_width : 0u;
        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                    "load from invalid/untracked pointer origin (fn=" +
                        (cur_fn_ ? cur_fn_->name : std::string("<none>")) +
                        ", ptr_kind=" + ptr_kind_name(ptr.kind) +
                        ", res_tid=" + std::to_string(res_tid) +
                        ", res_kind=" + std::to_string(res_kind) +
                        ", res_bw=" + std::to_string(res_bw) +
                        ", mloc=" + std::to_string(ptr.metal_index) +
                        ", alen=" + std::to_string(ptr.array_length) + ")");
    }

bool AirToNirLowerer::ptr_tree_is_dead_or_null(const PointerRef &p, int depth) {
        if (depth > 32) return false;
        switch (p.kind) {
            case PtrKind::PredicatedOff:
                return true;
            case PtrKind::Invalid:
                return p.is_null_or_dead_const;
            case PtrKind::Texture:
                return p.is_null_tex;
            case PtrKind::Selected:
                return p.sel_true && p.sel_false &&
                       ptr_tree_is_dead_or_null(*p.sel_true, depth + 1) &&
                       ptr_tree_is_dead_or_null(*p.sel_false, depth + 1);
            default:
                return false;
        }
    }

bool AirToNirLowerer::ptr_tree_has_scalar_readable_leaf(const PointerRef &p, int depth) {
        if (depth > 32) return false;
        switch (p.kind) {
            case PtrKind::LocalAlloca:
            case PtrKind::ConstGlobalData:
            case PtrKind::FuncConstGlobal:
            case PtrKind::ConstantBuffer:
            case PtrKind::ArgumentBuffer:
            case PtrKind::GlobalAddr:
            case PtrKind::DeviceBuffer:
            case PtrKind::ThreadgroupBuffer:
            case PtrKind::TaskPayload:
            case PtrKind::PatchControlPoint:
            case PtrKind::PredicatedOff:
                return !p.is_resource_array_ptr;
            case PtrKind::Invalid:
                return p.is_null_or_dead_const;
            case PtrKind::Selected:
                return (p.sel_true && ptr_tree_has_scalar_readable_leaf(*p.sel_true, depth + 1)) ||
                       (p.sel_false && ptr_tree_has_scalar_readable_leaf(*p.sel_false, depth + 1));
            default:
                return false;
        }
    }

bool AirToNirLowerer::ptr_tree_has_writable_leaf(const PointerRef &p, int depth) {
        if (depth > 32) return false;
        switch (p.kind) {
            case PtrKind::LocalAlloca:
            case PtrKind::GlobalAddr:
            case PtrKind::DeviceBuffer:
            case PtrKind::ThreadgroupBuffer:
            case PtrKind::TaskPayload:
                return true;
            case PtrKind::Selected:
                return (p.sel_true && ptr_tree_has_writable_leaf(*p.sel_true, depth + 1)) ||
                       (p.sel_false && ptr_tree_has_writable_leaf(*p.sel_false, depth + 1));
            default:
                return false;
        }
    }

bool AirToNirLowerer::lower_store(const PointerRef &ptr, const AirVal &val, uint32_t align,
                                  enum gl_access_qualifier extra_access) {
        if (ptr.kind == PtrKind::PredicatedOff ||
            (ptr.kind == PtrKind::Invalid && ptr.is_null_or_dead_const)) {
            return true;
        }
        const auto matrices = matrix_arrays_.find(ptr.local_var);
        const bool to_matrices = ptr.kind == PtrKind::LocalAlloca && matrices != matrix_arrays_.end();
        if (val.is_cmat || (to_matrices && is_simd_matrix_type(val.type_id))) {
            nir_def *lane = simd_matrix_lane(val);
            nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
            if (!lane) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "store of a matrix without elements");
            if (!to_matrices) {
                for (unsigned i = 0; i < 2; ++i) {
                    AirVal element;
                    element.type_id = cur_mod_->types[val.type_id].elem_type;
                    element.ssa = nir_channel(&b_, lane, i);
                    PointerRef at = ptr;
                    at.byte_offset = nir_iadd_imm(&b_, off, i * lane->bit_size / 8);
                    if (!lower_store(at, element, lane->bit_size / 8, extra_access)) return false;
                }
                return true;
            }
            const uint32_t words = matrices->second / 128;
            if (lane->bit_size != words * 16)
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "mismatched store to an array of matrices");
            nir_def *first = nir_imul_imm(&b_, nir_udiv_imm(&b_, off, matrices->second), words);
            nir_deref_instr *array = nir_build_deref_var(&b_, ptr.local_var);
            for (uint32_t i = 0; i < words; ++i)
                nir_store_deref(&b_, nir_build_deref_array(&b_, array, nir_iadd_imm(&b_, first, i)),
                                words == 2 ? nir_channel(&b_, lane, i) : nir_pack_32_2x16(&b_, lane), 0x1);
            return true;
        }
        if (to_matrices && !val.is_agg) {
            nir_def *owned = nullptr, *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
            if (!val.ssa || val.ssa->num_components * val.ssa->bit_size > matrices->second / 4)
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "mismatched store to an array of matrices");
            nir_def *kept = simd_matrix_array_offset(matrices->second, off, owned);
            nir_if *nif = owned ? nir_push_if(&b_, owned) : nullptr;
            store_to_word_array(ptr.local_var, kept, val.ssa, val.type_id);
            if (nif) nir_pop_if(&b_, nif);
            return true;
        }
        if (val.is_agg && val.type_id < cur_mod_->types.size() && cur_mod_->types[val.type_id].kind == TypeKind::Struct) {
            const AirType &st = cur_mod_->types[val.type_id];
            for (uint32_t fi = 0; fi < st.fields.size() && fi < val.agg.size(); ++fi) {
                PointerRef fp = ptr;
                const uint32_t foff = cur_mod_->struct_field_offset(val.type_id, fi);
                if (foff > 0) {
                    fp.byte_offset = fp.byte_offset ? nir_iadd_imm(&b_, fp.byte_offset, static_cast<int>(foff))
                                                    : nir_imm_int(&b_, static_cast<int>(foff));
                }
                if (!lower_store(fp, val.agg[fi], 1, extra_access)) return false;
            }
            return true;
        }
        if (val.is_agg && val.type_id < cur_mod_->types.size() &&
            (cur_mod_->types[val.type_id].kind == TypeKind::Array || is_wide_vector_type(val.type_id))) {
            const AirType &at = cur_mod_->types[val.type_id];
            const uint32_t esz = cur_mod_->type_size_bytes(at.elem_type);
            const uint32_t eal = cur_mod_->type_align_bytes(at.elem_type);
            const uint32_t stride = (eal > 1) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
            for (uint32_t ei = 0; ei < static_cast<uint32_t>(at.count) && ei < val.agg.size(); ++ei) {
                PointerRef ep = ptr;
                if (ei * stride > 0) {
                    ep.byte_offset = ep.byte_offset ? nir_iadd_imm(&b_, ep.byte_offset, static_cast<int>(ei * stride))
                                                    : nir_imm_int(&b_, static_cast<int>(ei * stride));
                }
                if (!lower_store(ep, val.agg[ei], 1, extra_access)) return false;
            }
            return true;
        }
        if (val.is_ptr && ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                return lower_store(chosen, val, align, extra_access);
            }
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            tp.byte_offset = off;
            fp_p.byte_offset = off;
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
            bool ok = lower_store(tp, val, align, extra_access);
            nir_push_else(&b_, nif);
            if (ok) ok = lower_store(fp_p, val, align, extra_access);
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            return ok;
        }
        if (val.is_ptr && ptr.kind == PtrKind::LocalAlloca && ptr.local_var) {
            nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
            uint64_t bo = 0;
            if (eval_const_u64(off, bo)) {
                return store_local_ptr_slot(local_alloca_ptrs_[ptr.local_var][bo], val.ptr, nullptr);
            }
            // Dynamic-offset pointer store into a LocalAlloca (e.g. stack pointer array written in a loop):
            // update every candidate pointer slot matching `off == slot_off`.
            std::vector<uint64_t> target_offs;
            if (auto oit = local_alloca_ptr_offsets_.find(ptr.local_var);
                oit != local_alloca_ptr_offsets_.end() && !oit->second.empty()) {
                target_offs = oit->second;
            }
            auto &slot_map = local_alloca_ptrs_[ptr.local_var];
            for (const auto &[so, _] : slot_map) {
                if (std::find(target_offs.begin(), target_offs.end(), so) == target_offs.end()) {
                    target_offs.push_back(so);
                }
            }
            if (target_offs.empty() && glsl_type_is_array(ptr.local_var->type)) {
                const uint32_t total_bytes = glsl_get_length(ptr.local_var->type) * 4u;
                const uint32_t ptr_stride = 8u;
                if (total_bytes >= ptr_stride && total_bytes / ptr_stride <= 64u) {
                    for (uint32_t so = 0; so + ptr_stride <= total_bytes; so += ptr_stride) {
                        target_offs.push_back(so);
                    }
                }
            }
            if (!target_offs.empty()) {
                std::sort(target_offs.begin(), target_offs.end());
                for (uint64_t slot_off : target_offs) {
                    nir_def *match = nir_ieq(&b_, off, nir_imm_intN_t(&b_, slot_off, off->bit_size));
                    if (!store_local_ptr_slot(slot_map[slot_off], val.ptr, match)) return false;
                }
                return true;
            }
        }
        if (val.is_ptr && val.ptr.kind == PtrKind::GlobalAddr) {
            nir_def *pair = nir_unpack_64_2x32(&b_, effective_global_va(val.ptr));
            if (ptr.kind == PtrKind::GlobalAddr) {
                nir_def *addr = effective_global_va(ptr);
                struct _nir_store_global_indices gidx{};
                gidx.access = extra_access;
                gidx.write_mask = 0x3u;
                gidx.align_mul = std::max(4u, align);
                gidx.align_offset = 0;
                _nir_build_store_global(&b_, pair, addr, gidx);
                return true;
            }
            if (ptr.kind == PtrKind::DeviceBuffer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                nir_def *buf = opts_.bindless
                                   ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                                   : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
                struct _nir_store_ssbo_indices idx{};
                idx.access = extra_access;
                idx.write_mask = 0x3u;
                idx.align_mul = std::max(4u, align);
                idx.align_offset = 0;
                _nir_build_store_ssbo(&b_, pair, buf, off, idx);
                return true;
            }
            if (ptr.kind == PtrKind::ThreadgroupBuffer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                nir_def *sh_off = threadgroup_offset(ptr, off);
                struct _nir_store_shared_indices idx{};
                idx.base = 0;
                idx.write_mask = 0x3u;
                idx.align_mul = std::max(4u, align);
                idx.align_offset = 0;
                _nir_build_store_shared(&b_, pair, sh_off, idx);
                return true;
            }
            if (opts_.tier2_argbuf && ptr.kind == PtrKind::LocalAlloca && ptr.local_var && !ptr.local_is_scalar_or_vec) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                nir_def *widx = nir_ushr_imm(&b_, off, 2);
                nir_store_deref(&b_, nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), widx),
                                nir_channel(&b_, pair, 0), 0x1u);
                nir_store_deref(&b_, nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), nir_iadd_imm(&b_, widx, 1)),
                                nir_channel(&b_, pair, 1), 0x1u);
                return true;
            }
        }
        if (!val.ssa) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "store of non-SSA value (ptr=" + std::string(ptr_kind_name(ptr.kind)) + ", val_is_ptr=" + std::to_string(val.is_ptr) + ", val_ptr=" + std::string(ptr_kind_name(val.ptr.kind)) + ", val_is_agg=" + std::to_string(val.is_agg) + ", val_tid=" + std::to_string(val.type_id) + ")");
        uint32_t nc = val.ssa->num_components;
        uint32_t bs = val.ssa->bit_size;
        const bool is_half_mem = (val.type_id < cur_mod_->types.size()) &&
                                 (cur_mod_->types[val.type_id].kind == TypeKind::Half ||
                                  (cur_mod_->types[val.type_id].kind == TypeKind::Vector &&
                                   cur_mod_->types[cur_mod_->types[val.type_id].elem_type].kind == TypeKind::Half));
        nir_def *sv = val.ssa;
        if (is_half_mem && !opts_.allow_fp16 && bs == 32) {
            sv = nir_f2f16(&b_, sv);
            bs = 16;
        } else if (bs == 1) {
            sv = nir_b2i8(&b_, sv);
            bs = 8;
        }
        const uint32_t eff_align = std::max(1u, align ? align : (bs / 8u));
        nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
        const uint32_t wrmask = (1u << nc) - 1u;

        if (in_static_init_) {
            if (ptr.kind == PtrKind::FuncConstGlobal) {
                return true; // Direct FC globals already resolve via load_func_constant()
            }
            if (ptr.kind == PtrKind::ConstGlobalData && ptr.local_var && glsl_type_is_array(ptr.local_var->type)) {
                store_to_word_array(ptr.local_var, off, val.ssa, val.type_id);
                // Keep compile-time constant shadow buffer in sync for FC-derived static_init globals,
                // but immediately invalidate if this store executes inside a non-folded dynamic branch/loop!
                auto sit = const_global_shadow_.find(ptr.local_var);
                if (sit != const_global_shadow_.end()) {
                    if (dynamic_cf_depth_ > 0) {
                        const_global_shadow_.erase(sit);
                        return true;
                    }
                    uint64_t bo = 0;
                    bool ok = eval_const_u64(off, bo);
                    const uint32_t mem_bs = is_half_mem ? 16u : (val.ssa->bit_size == 1 ? 8u : val.ssa->bit_size);
                    const uint32_t eb = std::max(1u, mem_bs / 8u);
                    if (ok && !(is_half_mem && val.ssa->bit_size == 32)) {
                        for (uint32_t ci = 0; ci < nc && ok; ++ci) {
                            uint64_t lane_v = 0;
                            if (!eval_const_u64(val.ssa, lane_v, ci)) { ok = false; break; }
                            for (uint32_t bi = 0; bi < eb; ++bi) {
                                const uint64_t pos = bo + ci * eb + bi;
                                const uint32_t wi = static_cast<uint32_t>(pos / 4u);
                                const uint32_t sh = static_cast<uint32_t>((pos % 4u) * 8u);
                                if (wi < sit->second.size()) {
                                    const uint32_t byte = static_cast<uint32_t>((lane_v >> (bi * 8u)) & 0xFFu);
                                    sit->second[wi] = (sit->second[wi] & ~(0xFFu << sh)) | (byte << sh);
                                }
                            }
                        }
                    } else {
                        ok = false;
                    }
                    if (!ok) const_global_shadow_.erase(sit);
                }
                return true;
            }
        }
        if (ptr.kind == PtrKind::LocalAlloca) {
            if (ptr.local_is_scalar_or_vec && ptr.local_elem_tid == val.type_id) {
                nir_store_var(&b_, ptr.local_var, val.ssa, wrmask);
                return true;
            }
            if (ptr.local_is_typed_array && ptr.local_elem_tid == val.type_id && ptr.local_elem_stride > 0) {
                nir_def *idx = nir_udiv_imm(&b_, off, ptr.local_elem_stride);
                nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), idx);
                nir_store_deref(&b_, d, val.ssa, wrmask);
                return true;
            }
            if (!ptr.local_var || !glsl_type_is_array(ptr.local_var->type)) {
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "mismatched raw store to typed alloca");
            }
            store_to_word_array(ptr.local_var, off, val.ssa, val.type_id);
            return true;
        }
        if (ptr.kind == PtrKind::GlobalAddr) {
            nir_def *addr = effective_global_va(ptr);
            const uint32_t elem_bytes = std::max(1u, bs / 8u);
            if (nc <= 4u) {
                struct _nir_store_global_indices gidx{};
                gidx.access = extra_access;
                gidx.write_mask = wrmask;
                gidx.align_mul = eff_align;
                gidx.align_offset = 0;
                _nir_build_store_global(&b_, sv, addr, gidx);
            } else {
                for (uint32_t ci = 0; ci < nc; ) {
                    const uint32_t chunk = std::min(4u, nc - ci);
                    nir_def *caddr = (ci == 0) ? addr : nir_iadd_imm(&b_, addr, static_cast<int64_t>(ci * elem_bytes));
                    nir_def *clanes[4];
                    for (uint32_t k = 0; k < chunk; ++k) clanes[k] = nir_channel(&b_, sv, ci + k);
                    nir_def *cv = (chunk == 1) ? clanes[0] : nir_vec(&b_, clanes, chunk);
                    struct _nir_store_global_indices gidx{};
                    gidx.access = extra_access;
                    gidx.write_mask = (1u << chunk) - 1u;
                    gidx.align_mul = eff_align;
                    gidx.align_offset = 0;
                    _nir_build_store_global(&b_, cv, caddr, gidx);
                    ci += chunk;
                }
            }
            return true;
        }
        if (ptr.kind == PtrKind::DeviceBuffer) {
            nir_def *buf = opts_.bindless
                               ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                               : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
            struct _nir_store_ssbo_indices idx{};
            idx.access = extra_access;
            idx.write_mask = wrmask;
            idx.align_mul = eff_align;
            idx.align_offset = 0;
            _nir_build_store_ssbo(&b_, sv, buf, off, idx);
            return true;
        }
        if (ptr.kind == PtrKind::ThreadgroupBuffer) {
            if (ptr.shared_var && ptr.shared_elem_bytes > 0u) {
                auto div_elem = [&](auto &self, nir_def *x, uint32_t eb, int depth) -> nir_def * {
                    if (eb <= 1u || !x) return x;
                    unsigned sh = 0u;
                    while ((1u << sh) < eb) ++sh;
                    uint64_t cv = 0;
                    if (eval_const_u64(x, cv) && (cv % eb) == 0ull)
                        return nir_imm_intN_t(&b_, static_cast<int64_t>(cv / eb), x->bit_size);
                    if (depth < 12 && nir_def_instr(x)->type == nir_instr_type_alu) {
                        nir_alu_instr *alu = nir_def_as_alu(x);
                        if (alu->op == nir_op_u2u32 || alu->op == nir_op_i2i32 ||
                            alu->op == nir_op_u2u64 || alu->op == nir_op_i2i64) {
                            nir_def *inner = self(self, alu->src[0].src.ssa, eb, depth + 1);
                            if (inner) return (x->bit_size == 32) ? as_u32(inner) : inner;
                        } else if (alu->op == nir_op_ishl && alu->src[0].src.ssa->num_components == 1) {
                            uint64_t k = 0;
                            if (eval_const_u64(alu->src[1].src.ssa, k) && k >= sh && k < 32u) {
                                nir_def *a = alu->src[0].src.ssa;
                                return (k == sh) ? a : nir_ishl_imm(&b_, a, static_cast<unsigned>(k - sh));
                            }
                        } else if (alu->op == nir_op_imul && alu->src[0].src.ssa->num_components == 1) {
                            uint64_t c0 = 0, c1 = 0;
                            if (eval_const_u64(alu->src[1].src.ssa, c1) && c1 > 0 && (c1 % eb) == 0ull) {
                                nir_def *a = alu->src[0].src.ssa;
                                return (c1 == eb) ? a : nir_imul_imm(&b_, a, static_cast<int64_t>(c1 / eb));
                            }
                            if (eval_const_u64(alu->src[0].src.ssa, c0) && c0 > 0 && (c0 % eb) == 0ull) {
                                nir_def *a = alu->src[1].src.ssa;
                                return (c0 == eb) ? a : nir_imul_imm(&b_, a, static_cast<int64_t>(c0 / eb));
                            }
                        } else if (alu->op == nir_op_iadd && alu->src[0].src.ssa->num_components == 1) {
                            nir_def *d0 = self(self, alu->src[0].src.ssa, eb, depth + 1);
                            nir_def *d1 = self(self, alu->src[1].src.ssa, eb, depth + 1);
                            if (d0 && d1) return nir_iadd(&b_, d0, d1);
                        }
                    }
                    return nullptr;
                };
                unsigned shift = 0u;
                while ((1u << shift) < ptr.shared_elem_bytes) ++shift;
                nir_def *eidx = div_elem(div_elem, off, ptr.shared_elem_bytes, 0);
                eidx = eidx ? as_u32(eidx) : (shift ? nir_ushr_imm(&b_, off, shift) : off);
                nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.shared_var), eidx);
                nir_store_deref(&b_, d, sv, wrmask);
                return true;
            }
            nir_def *sh_off = threadgroup_offset(ptr, off);
            struct _nir_store_shared_indices idx{};
            idx.base = 0;
            idx.write_mask = wrmask;
            idx.align_mul = eff_align;
            idx.align_offset = 0;
            _nir_build_store_shared(&b_, sv, sh_off, idx);
            return true;
        }
        if (ptr.kind == PtrKind::TaskPayload) {
            return lower_task_payload_store(ptr, val, eff_align);
        }
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                return lower_store(chosen, val, align, extra_access);
            }
            const bool t_writable = ptr_tree_has_writable_leaf(*ptr.sel_true);
            const bool f_writable = ptr_tree_has_writable_leaf(*ptr.sel_false);
            if (!t_writable && !f_writable) {
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                            "store to read-only or untracked Selected pointer (fn=" +
                                (cur_fn_ ? cur_fn_->name : std::string("<none>")) + ")");
            }
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            tp.byte_offset = off;
            fp_p.byte_offset = off;
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
            bool ok = true;
            if (t_writable) ok = lower_store(tp, val, align, extra_access);
            if (f_writable) {
                nir_push_else(&b_, nif);
                if (ok) ok = lower_store(fp_p, val, align, extra_access);
            }
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            return ok;
        }
        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                    "store to read-only or untracked pointer origin (fn=" +
                        (cur_fn_ ? cur_fn_->name : std::string("<none>")) +
                        ", ptr_kind=" + ptr_kind_name(ptr.kind) +
                        ", is_null=" + std::to_string(ptr.is_null_or_dead_const ? 1 : 0) + ")");
    }

bool AirToNirLowerer::lower_cast_val(const AirVal &src, uint32_t dst_tid, uint32_t opcode, AirVal &out) {
        out.type_id = dst_tid;
        if (opcode == 0xFFFFu) { // Freeze / identity
            out = src;
            return true;
        }
        if (src.is_ptr && (opcode == 11 || opcode == 12)) { // BitCast / AddrSpaceCast on pointer
            out = src;
            out.type_id = dst_tid;
            if (dst_tid < cur_mod_->types.size() && cur_mod_->types[dst_tid].kind == TypeKind::Pointer) {
                out.ptr.pointee_tid = cur_mod_->types[dst_tid].elem_type;
                if (opcode == 12) {
                    out.ptr.is_constant_space = (cur_mod_->types[dst_tid].addr_space == 2u);
                } else if (cur_mod_->types[dst_tid].addr_space == 2u) {
                    out.ptr.is_constant_space = true;
                }
            }
            return true;
        }
        if (src.is_ptr && opcode == 9) { // PtrToInt
            uint32_t dnc = 1, dbs = 64;
            bool dfp = false;
            if (!get_vec_info(dst_tid, dnc, dbs, dfp)) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "PtrToInt unsupported dst type");
            nir_def *va = (src.ptr.kind == PtrKind::GlobalAddr)
                              ? effective_global_va(src.ptr)
                              : (src.ptr.byte_offset ? nir_u2u64(&b_, src.ptr.byte_offset) : nir_imm_int64(&b_, 0));
            out.ssa = (dbs == 64) ? va : nir_u2uN(&b_, va, dbs);
            return true;
        }
        if (opcode == 10 && src.ssa &&
            dst_tid < cur_mod_->types.size() && cur_mod_->types[dst_tid].kind == TypeKind::Pointer) { // IntToPtr
            out.is_ptr = true;
            out.ptr = PointerRef{};
            out.ptr.kind = PtrKind::GlobalAddr;
            out.ptr.global_va = (src.ssa->bit_size == 64) ? src.ssa : nir_u2u64(&b_, src.ssa);
            out.ptr.pointee_tid = cur_mod_->types[dst_tid].elem_type;
            out.ptr.byte_offset = nir_imm_int(&b_, 0);
            out.ptr.is_constant_space = (cur_mod_->types[dst_tid].addr_space == 2u);
            return true;
        }
        if (!src.ssa) {
            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "cast on non-SSA value (opcode=" + std::to_string(opcode) + ")");
        }
        uint32_t dnc = 1, dbs = 32;
        bool dfp = false;
        if (!get_vec_info(dst_tid, dnc, dbs, dfp)) {
            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "cast to unsupported destination type");
        }
        nir_def *s = src.ssa;
        const uint32_t sbs = s->bit_size;
        const bool src_bf = is_bfloat_type(src.type_id);
        const bool dst_bf = is_bfloat_type(dst_tid);
        switch (opcode) {
            case 0: // Trunc
                if (dbs == 1) out.ssa = (sbs == 1) ? s : nir_i2b(&b_, nir_iand_imm(&b_, s, 1));
                else if (sbs == 1) out.ssa = nir_b2iN(&b_, s, dbs);
                else out.ssa = nir_u2uN(&b_, s, dbs);
                return true;
            case 1: // ZExt
                if (sbs == 1) out.ssa = nir_b2iN(&b_, s, dbs);
                else out.ssa = nir_u2uN(&b_, s, dbs);
                return true;
            case 2: // SExt
                if (sbs == 1) out.ssa = nir_bcsel(&b_, s, nir_imm_intN_t(&b_, ~uint64_t(0), dbs), nir_imm_intN_t(&b_, 0, dbs));
                else out.ssa = nir_i2iN(&b_, s, dbs);
                return true;
            case 3: // FPToUI
                if (src_bf) s = nir_bf2f(&b_, s);
                out.ssa = nir_f2uN(&b_, s, dbs);
                return true;
            case 4: // FPToSI
                if (src_bf) s = nir_bf2f(&b_, s);
                out.ssa = nir_f2iN(&b_, s, dbs);
                return true;
            case 5: // UIToFP
                if (dst_bf) {
                    nir_def *f32 = (sbs == 1) ? nir_b2f32(&b_, s) : nir_u2f32(&b_, s);
                    out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, f32);
                } else {
                    out.ssa = (sbs == 1) ? nir_b2fN(&b_, s, dbs) : nir_u2fN(&b_, s, dbs);
                }
                return true;
            case 6: // SIToFP
                if (dst_bf) {
                    nir_def *f32 = (sbs == 1) ? nir_fneg(&b_, nir_b2f32(&b_, s)) : nir_i2f32(&b_, s);
                    out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, f32);
                } else {
                    out.ssa = (sbs == 1) ? nir_fneg(&b_, nir_b2fN(&b_, s, dbs)) : nir_i2fN(&b_, s, dbs);
                }
                return true;
            case 7: // FPTrunc
                if (src_bf && dst_bf) {
                    out.ssa = s;
                } else if (dst_bf) {
                    nir_def *f32 = (sbs == 32) ? s : nir_f2f32(&b_, s);
                    out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, f32);
                } else if (src_bf) {
                    nir_def *f32 = nir_bf2f(&b_, s);
                    out.ssa = (dbs == 32) ? f32 : nir_f2fN(&b_, f32, dbs);
                } else {
                    out.ssa = nir_f2fN(&b_, s, dbs);
                }
                return true;
            case 8: // FPExt
                if (src_bf && dst_bf) {
                    out.ssa = s;
                } else if (src_bf) {
                    nir_def *f32 = nir_bf2f(&b_, s);
                    out.ssa = (dbs == 32) ? f32 : nir_f2fN(&b_, f32, dbs);
                } else if (dst_bf) {
                    nir_def *f32 = (sbs == 32) ? s : nir_f2f32(&b_, s);
                    out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, f32);
                } else {
                    out.ssa = nir_f2fN(&b_, s, dbs);
                }
                return true;
            case 11: // BitCast
                if (s->num_components == dnc && sbs == dbs) {
                    out.ssa = s;
                    return true;
                }
                if (s->num_components * sbs == dnc * dbs) {
                    out.ssa = nir_bitcast_vector(&b_, s, dbs);
                    return true;
                }
                // Handle promoted half bitcast (e.g. half <-> i16 when allow_fp16=false)
                if (!opts_.allow_fp16 && s->num_components == dnc) {
                    if (sbs == 32 && dbs == 16) { out.ssa = nir_f2f16(&b_, s); return true; }
                    if (sbs == 16 && dbs == 32) { out.ssa = nir_f2f32(&b_, s); return true; }
                }
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "mismatched bitcast width");
            default:
                return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM cast opcode " + std::to_string(opcode));
        }
    }

nir_def * AirToNirLowerer::lower_air_convert(const std::string &name, nir_def *src) {
        // Pattern: air.convert.<dst_cls>.<dst_ty>.<src_cls>.<src_ty>[.sat][_rte|_rtz|_rtp|_rtn]
        // Example: air.convert.f.f32.u.i32, air.convert.u.i32.f.f32, air.convert.f.v2f32.u.v2i16
        std::vector<std::string> parts;
        size_t pos = 0;
        while (pos < name.size()) {
            size_t dot = name.find('.', pos);
            if (dot == std::string::npos) dot = name.size();
            parts.push_back(name.substr(pos, dot - pos));
            pos = dot + 1;
        }
        if (parts.size() < 6) return nullptr;
        const std::string &dcls = parts[2];
        const std::string &dty = parts[3];
        const std::string &scls = parts[4];
        bool sat = false;
        enum class RoundMode { None, Rte, Rtp, Rtn, Rtz } rmode = RoundMode::None;
        for (size_t i = 6; i < parts.size(); ++i) {
            if (parts[i] == "sat") sat = true;
            else if (parts[i] == "rte" || parts[i] == "_rte") rmode = RoundMode::Rte;
            else if (parts[i] == "rtp" || parts[i] == "_rtp") rmode = RoundMode::Rtp;
            else if (parts[i] == "rtn" || parts[i] == "_rtn") rmode = RoundMode::Rtn;
            else if (parts[i] == "rtz" || parts[i] == "_rtz") rmode = RoundMode::Rtz;
        }
        if (rmode == RoundMode::None) {
            if (contains(name, "_rte")) rmode = RoundMode::Rte;
            else if (contains(name, "_rtp")) rmode = RoundMode::Rtp;
            else if (contains(name, "_rtn")) rmode = RoundMode::Rtn;
            else if (contains(name, "_rtz")) rmode = RoundMode::Rtz;
        }
        auto apply_fp_round = [&](nir_def *v) -> nir_def * {
            if (rmode == RoundMode::Rte) return nir_fround_even(&b_, v);
            if (rmode == RoundMode::Rtp) return nir_fceil(&b_, v);
            if (rmode == RoundMode::Rtn) return nir_ffloor(&b_, v);
            return v;
        };
        auto parse_bits = [&](const std::string &ty) -> uint32_t {
            size_t p = ty.find_first_of("fi", 0);
            if (ty[0] == 'v') p = ty.find_first_of("fi", 2);
            if (p == std::string::npos) return 32;
            uint32_t bw = static_cast<uint32_t>(std::strtoul(ty.c_str() + p + 1, nullptr, 10));
            if (ty[p] == 'f' && bw == 16 && !opts_.allow_fp16) return 32;
            return bw;
        };
        auto is_bf_ty = [](const std::string &ty) {
            return contains(ty, "bf16") || contains(ty, "bfloat");
        };
        const bool dbf = is_bf_ty(dty);
        const bool sbf = is_bf_ty(parts[5]);
        const uint32_t dbs = dbf ? 16u : parse_bits(dty);
        nir_def *x = src;

        if (dcls != "f" && scls == "f" && sbf) x = nir_bf2f(&b_, x);

        if (dcls == "f") {
            if (dbf) {
                if (scls == "f") {
                    if (sbf) return x;
                    nir_def *f32 = (x->bit_size == 32) ? x : nir_f2fN(&b_, x, 32);
                    return air_to_nir_f32_to_bfloat_rte(&b_, f32);
                }
                if (scls == "u") {
                    nir_def *f32 = (x->bit_size == 1) ? nir_b2fN(&b_, x, 32) : nir_u2fN(&b_, x, 32);
                    return air_to_nir_f32_to_bfloat_rte(&b_, f32);
                }
                if (scls == "s") {
                    nir_def *f32 = (x->bit_size == 1) ? nir_fneg(&b_, nir_b2fN(&b_, x, 32))
                                                      : nir_i2fN(&b_, x, 32);
                    return air_to_nir_f32_to_bfloat_rte(&b_, f32);
                }
            }
            if (scls == "f") {
                if (sbf) x = nir_bf2f(&b_, x);
                return (x->bit_size == dbs) ? x : nir_f2fN(&b_, x, dbs);
            }
            if (scls == "u") {
                return (x->bit_size == 1) ? nir_b2fN(&b_, x, dbs) : nir_u2fN(&b_, x, dbs);
            }
            if (scls == "s") {
                return (x->bit_size == 1) ? nir_fneg(&b_, nir_b2fN(&b_, x, dbs)) : nir_i2fN(&b_, x, dbs);
            }
        } else if (dcls == "u") {
            if (dbs == 1) {
                if (x->bit_size == 1) return x;
                return (scls == "f") ? nir_fneu(&b_, x, nir_imm_floatN_t(&b_, 0.0, x->bit_size))
                                     : nir_ine_imm(&b_, x, 0);
            }
            if (scls == "f") {
                x = apply_fp_round(x);
                if (sat) {
                    // Use exact max representable IEEE-754 float strictly within destination integer range
                    // so f32(UINT32_MAX) never rounds up to 2^32 (4294967296.0f) and overflows f2u32!
                    double maxv = 0.0;
                    if (x->bit_size == 16 && dbs >= 16) {
                        maxv = 65504.0;
                    } else if (dbs >= 64) {
                        maxv = (x->bit_size == 32) ? 18446742974197923840.0 : 18446744073709549568.0;
                    } else if (dbs == 32 && x->bit_size == 32) {
                        maxv = 4294967040.0; // 0x1.fffffep+31
                    } else {
                        maxv = static_cast<double>((1ull << dbs) - 1ull);
                    }
                    x = nir_fclamp(&b_, x, nir_imm_floatN_t(&b_, 0.0, x->bit_size),
                                   nir_imm_floatN_t(&b_, maxv, x->bit_size));
                }
                return nir_f2uN(&b_, x, dbs);
            }
            if (x->bit_size == 1) {
                return nir_b2iN(&b_, x, dbs);
            }
            if (scls == "s") {
                if (sat) {
                    x = nir_imax(&b_, x, nir_imm_intN_t(&b_, 0, x->bit_size));
                    if (dbs < x->bit_size) {
                        x = nir_imin(&b_, x, nir_imm_intN_t(&b_, (1ull << dbs) - 1ull, x->bit_size));
                    }
                    return nir_u2uN(&b_, x, dbs);
                }
                // Non-saturating signed-to-unsigned conversion sign-extends narrow signed inputs (s8(-1) -> u32(0xFFFFFFFF)).
                return nir_i2iN(&b_, x, dbs);
            }
            if (scls == "u") {
                if (sat && dbs < x->bit_size) {
                    x = nir_umin(&b_, x, nir_imm_intN_t(&b_, (1ull << dbs) - 1ull, x->bit_size));
                }
                return nir_u2uN(&b_, x, dbs);
            }
        } else if (dcls == "s") {
            if (dbs == 1) {
                if (x->bit_size == 1) return x;
                return (scls == "f") ? nir_fneu(&b_, x, nir_imm_floatN_t(&b_, 0.0, x->bit_size))
                                     : nir_ine_imm(&b_, x, 0);
            }
            if (scls == "f") {
                x = apply_fp_round(x);
                if (sat) {
                    double minv = -static_cast<double>(1ull << (dbs - 1));
                    double maxv = 0.0;
                    if (x->bit_size == 16 && dbs >= 17) {
                        minv = -65504.0;
                        maxv = 65504.0;
                    } else if (dbs == 16 && x->bit_size == 16) {
                        minv = -32768.0;
                        maxv = 32752.0; // max f16 < 32768
                    } else if (dbs >= 64) {
                        minv = -9223372036854775808.0;
                        maxv = (x->bit_size == 32) ? 9223371487098961920.0 : 9223372036854774784.0;
                    } else if (dbs == 32 && x->bit_size == 32) {
                        maxv = 2147483520.0; // 0x1.fffffep+30
                    } else {
                        maxv = static_cast<double>((1ull << (dbs - 1)) - 1ull);
                    }
                    x = nir_fclamp(&b_, x, nir_imm_floatN_t(&b_, minv, x->bit_size),
                                   nir_imm_floatN_t(&b_, maxv, x->bit_size));
                }
                return nir_f2iN(&b_, x, dbs);
            }
            if (x->bit_size == 1) {
                if (scls == "s") {
                    return nir_bcsel(&b_, x, nir_imm_intN_t(&b_, ~uint64_t(0), dbs),
                                     nir_imm_intN_t(&b_, 0, dbs));
                }
                return nir_b2iN(&b_, x, dbs);
            }
            if (scls == "u") {
                if (sat && dbs <= x->bit_size) {
                    x = nir_umin(&b_, x, nir_imm_intN_t(&b_, (1ull << (dbs - 1)) - 1ull, x->bit_size));
                }
                return nir_u2uN(&b_, x, dbs);
            }
            if (scls == "s") {
                if (sat && dbs < x->bit_size) {
                    const int64_t mn = -(int64_t(1) << (dbs - 1));
                    const int64_t mx = (int64_t(1) << (dbs - 1)) - 1;
                    x = nir_imax(&b_, x, nir_imm_intN_t(&b_, static_cast<uint64_t>(mn), x->bit_size));
                    x = nir_imin(&b_, x, nir_imm_intN_t(&b_, static_cast<uint64_t>(mx), x->bit_size));
                }
                return nir_i2iN(&b_, x, dbs);
            }
        }
        return nullptr;
    }

bool AirToNirLowerer::lower_atomic_rmw(const PointerRef &ptr, nir_atomic_op aop, nir_def *val, bool force_local, nir_def *&out_def, enum gl_access_qualifier extra_access) {
        nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
        if (ptr.kind == PtrKind::PredicatedOff) {
            out_def = nir_imm_zero(&b_, val ? val->num_components : 1u, val ? val->bit_size : 32u);
            return true;
        }
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                return lower_atomic_rmw(chosen, aop, val, force_local, out_def, extra_access);
            }
            const struct glsl_type *vt = (val->bit_size == 64) ? glsl_uint64_t_type()
                                       : ((val->bit_size == 16) ? glsl_uint16_t_type() : glsl_uint_type());
            nir_variable *tmp = create_temp_var(vt, "sel_atom");
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            tp.byte_offset = off;
            fp_p.byte_offset = off;
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
            nir_def *tv = nullptr;
            bool ok = lower_atomic_rmw(tp, aop, val, force_local, tv, extra_access);
            if (ok && tv) nir_store_var(&b_, tmp, tv, 1);
            nir_push_else(&b_, nif);
            nir_def *fv = nullptr;
            if (ok) ok = lower_atomic_rmw(fp_p, aop, val, force_local, fv, extra_access);
            if (ok && fv) nir_store_var(&b_, tmp, fv, 1);
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            if (!ok) return false;
            out_def = nir_load_var(&b_, tmp);
            return true;
        }
        if (force_local || ptr.kind == PtrKind::ThreadgroupBuffer) {
            // shared atomic offset folding: shared atomic lowering ignores nir_intrinsic_base(intr)
            // and only reads src[0] -> fold shared_base + off into src[0] and set idx.base = 0!
            nir_def *sh_off = threadgroup_offset(ptr, off);
            struct _nir_shared_atomic_indices idx{};
            idx.access = extra_access;
            idx.base = 0;
            idx.atomic_op = aop;
            out_def = _nir_build_shared_atomic(&b_, val->bit_size, sh_off, val, idx);
            return true;
        }
        if (ptr.kind == PtrKind::GlobalAddr) {
            nir_def *addr = effective_global_va(ptr);
            struct _nir_global_atomic_indices gidx{};
            gidx.access = extra_access;
            gidx.atomic_op = aop;
            out_def = _nir_build_global_atomic(&b_, val->bit_size, addr, val, gidx);
            return true;
        }
        if (ptr.kind != PtrKind::DeviceBuffer) {
            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "atomic RMW on non-device/non-threadgroup pointer");
        }
        nir_def *buf = opts_.bindless ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                                      : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
        struct _nir_ssbo_atomic_indices idx{};
        idx.access = extra_access;
        idx.atomic_op = aop;
        out_def = _nir_build_ssbo_atomic(&b_, val->bit_size, buf, off, val, idx);
        return true;
    }

bool AirToNirLowerer::lower_atomic_cmpxchg(const PointerRef &ptr, nir_def *cmp, nir_def *nw, bool force_local, nir_def *&out_def, enum gl_access_qualifier extra_access) {
        nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
        if (ptr.kind == PtrKind::PredicatedOff) {
            out_def = nir_imm_zero(&b_, cmp ? cmp->num_components : 1u, cmp ? cmp->bit_size : 32u);
            return true;
        }
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                return lower_atomic_cmpxchg(chosen, cmp, nw, force_local, out_def, extra_access);
            }
            const struct glsl_type *vt = (cmp->bit_size == 64) ? glsl_uint64_t_type()
                                       : ((cmp->bit_size == 16) ? glsl_uint16_t_type() : glsl_uint_type());
            nir_variable *tmp = create_temp_var(vt, "sel_cas");
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            tp.byte_offset = off;
            fp_p.byte_offset = off;
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
            nir_def *tv = nullptr;
            bool ok = lower_atomic_cmpxchg(tp, cmp, nw, force_local, tv, extra_access);
            if (ok && tv) nir_store_var(&b_, tmp, tv, 1);
            nir_push_else(&b_, nif);
            nir_def *fv = nullptr;
            if (ok) ok = lower_atomic_cmpxchg(fp_p, cmp, nw, force_local, fv, extra_access);
            if (ok && fv) nir_store_var(&b_, tmp, fv, 1);
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            if (!ok) return false;
            out_def = nir_load_var(&b_, tmp);
            return true;
        }
        if (force_local || ptr.kind == PtrKind::ThreadgroupBuffer) {
            // shared atomic offset folding: fold shared_base + off into src[0] and set idx.base = 0!
            nir_def *sh_off = threadgroup_offset(ptr, off);
            struct _nir_shared_atomic_swap_indices idx{};
            idx.access = extra_access;
            idx.base = 0;
            idx.atomic_op = nir_atomic_op_cmpxchg;
            out_def = _nir_build_shared_atomic_swap(&b_, cmp->bit_size, sh_off, cmp, nw, idx);
            return true;
        }
        if (ptr.kind == PtrKind::GlobalAddr) {
            nir_def *addr = effective_global_va(ptr);
            struct _nir_global_atomic_swap_indices gidx{};
            gidx.access = extra_access;
            gidx.atomic_op = nir_atomic_op_cmpxchg;
            out_def = _nir_build_global_atomic_swap(&b_, cmp->bit_size, addr, cmp, nw, gidx);
            return true;
        }
        if (ptr.kind != PtrKind::DeviceBuffer) {
            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "atomic cmpxchg on non-device/non-threadgroup pointer");
        }
        nir_def *buf = opts_.bindless ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                                      : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
        struct _nir_ssbo_atomic_swap_indices idx{};
        idx.access = extra_access;
        idx.atomic_op = nir_atomic_op_cmpxchg;
        out_def = _nir_build_ssbo_atomic_swap(&b_, cmp->bit_size, buf, off, cmp, nw, idx);
        return true;
    }

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
