// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

GmAirNirOutput AirToNirLowerer::run() {
        GmAirNirOutput out;
        if (!opts_.standalone_stitch_symbol.empty()) {
            return run_standalone_stitch();
        }
        const AirFunction *entry_fn = cur_mod_->lookup_function(entry_.func_val_id);
        if (!entry_fn || entry_fn->is_declaration) {
            out.status = GM_AIR_ERR_FUNCTION_NOT_FOUND;
            out.error_detail = "entry function body missing: " + entry_.func_name;
            return out;
        }
        {
            std::string tensor_error;
            if (!classify_entry_tensor_slots(*cur_mod_, entry_, tensor_slots_, &tensor_error)) {
                out.status = GM_AIR_ERR_UNSUPPORTED_INTRINSIC;
                out.error_detail = "tensor slot classification failed: " + tensor_error;
                return out;
            }
        }

        if (!compiler_opts_.nir_options) {
            out.status = GM_AIR_ERR_INVALID_ARGUMENT;
            out.error_detail = "compiler_opts.nir_options must be populated via ac_nir_set_options()";
            return out;
        }
        if (!validate_rt_options()) {
            out.status = (status_ != GM_AIR_OK) ? status_ : GM_AIR_ERR_INVALID_ARGUMENT;
            out.error_detail = err_;
            return out;
        }

        mesa_shader_stage stage = MESA_SHADER_COMPUTE;
        if (!configure_mesh_object_tess_tile_stage(stage)) {
            out.status = (status_ != GM_AIR_OK) ? status_ : GM_AIR_ERR_UNSUPPORTED_STAGE;
            out.error_detail = err_;
            return out;
        }
        if (entry_.uses_rt) {
            meta_.uses_rt = true;
            meta_.rt_uses_triangle |= entry_.rt_uses_triangle;
            meta_.rt_uses_bounding_box |= entry_.rt_uses_bounding_box;
            meta_.rt_uses_curve |= entry_.rt_uses_curve;
            meta_.rt_uses_motion |= entry_.rt_uses_motion;
            meta_.rt_uses_multi_level |= entry_.rt_uses_multi_level || opts_.rt_allow_multi_level ||
                                         opts_.rt_max_instancing_levels > 1u;
            meta_.rt_mlas_levels = std::max(entry_.rt_max_instancing_levels, opts_.rt_max_instancing_levels);
            meta_.rt_uses_ift |= entry_.rt_uses_ift;
            meta_.rt_uses_vft |= entry_.rt_uses_vft;
        }

        b_ = nir_builder_init_simple_shader(stage, compiler_opts_.nir_options,
                                            "%s", entry_.func_name.c_str());
        b_.shader->info.internal = false;
        b_.shader->info.use_legacy_math_rules = false;
        b_.shader->info.num_ubos = 0;
        b_.shader->info.num_ssbos = 0;
        b_.shader->info.shared_size = 0;
        if (stage == MESA_SHADER_FRAGMENT) {
            b_.shader->info.fs.early_fragment_tests = entry_.early_fragment_tests;
        }
        apply_stage_info_post_init(stage);

        if (stage == MESA_SHADER_COMPUTE && opts_.dynamic_workgroup_size) {
            /* ICB compute kernels run with dispatch-time threadsPerThreadgroup:
             * never bake a static local size or full-subgroup wave assumption. */
            for (int i = 0; i < 3; ++i) {
                b_.shader->info.workgroup_size[i] = 0;
                meta_.local_size[i] = 0;
            }
            b_.shader->info.workgroup_size_variable = true;
            meta_.has_partial_tg_guard = true;
            meta_.uses_grid_size = true;
            meta_.uses_stage_table = true;
        } else if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_TASK || stage == MESA_SHADER_MESH) {
            const bool has_fixed_ls =
                (opts_.local_size_override[0] || opts_.local_size_override[1] || opts_.local_size_override[2]) ||
                (entry_.reqd_workgroup_size[0] || entry_.reqd_workgroup_size[1] || entry_.reqd_workgroup_size[2]);
            if (has_fixed_ls) {
                for (int i = 0; i < 3; ++i) {
                    uint32_t ls = opts_.local_size_override[i];
                    if (ls == 0) ls = entry_.reqd_workgroup_size[i];
                    if (ls == 0) ls = 1u;
                    b_.shader->info.workgroup_size[i] = static_cast<uint16_t>(ls);
                    meta_.local_size[i] = ls;
                }
                b_.shader->info.workgroup_size_variable = false;
            } else if (stage == MESA_SHADER_TASK || stage == MESA_SHADER_MESH) {
                const uint32_t def_wg = entry_.max_total_threads_per_threadgroup
                                            ? std::min(entry_.max_total_threads_per_threadgroup, 128u)
                                            : 32u;
                b_.shader->info.workgroup_size[0] = static_cast<uint16_t>(def_wg);
                b_.shader->info.workgroup_size[1] = 1;
                b_.shader->info.workgroup_size[2] = 1;
                meta_.local_size[0] = def_wg;
                meta_.local_size[1] = 1;
                meta_.local_size[2] = 1;
                b_.shader->info.workgroup_size_variable = false;
            } else {
                // Metal compute kernels receive threadsPerThreadgroup dynamically at dispatch time
                // via dispatch workgroup size system values; do not constant-fold {64,1,1}.
                for (int i = 0; i < 3; ++i) {
                    b_.shader->info.workgroup_size[i] = 0;
                    meta_.local_size[i] = 0;
                }
                b_.shader->info.workgroup_size_variable = true;
            }
        }

        // Record function constant metadata & enforce required function constants (strict fail-closed policy).
        for (const auto &fc : cur_mod_->func_constants) {
            GmAirFuncConstInfo info{};
            info.index = fc.index;
            info.type = encode_air_fc_type_str(fc.type_name);
            info.required = fc.required ? 1u : 0u;
            const bool supplied = cur_func_constants_->find(fc.index) != cur_func_constants_->end();
            info.specialized = supplied ? 1u : 0u;
            std::snprintf(info.name, sizeof(info.name), "%s", fc.user_name.c_str());
            meta_.func_constants.push_back(info);
            if (fc.required && !supplied) {
                fail(GM_AIR_ERR_MISSING_REQUIRED_FC,
                     "required Metal function constant missing: index=" +
                         std::to_string(fc.index) + " (" + fc.user_name + ")");
                ralloc_free(b_.shader);
                out.status = status_;
                out.error_detail = err_;
                return out;
            }
        }

        meta_.uses_bindless = opts_.bindless;

        // Check across the callgraph reachable from entry_fn whether any reachable function
        // writes/atomics to device memory (addrspace(1)), so read-only buffer loads in pure-read
        // shaders can safely set ACCESS_CAN_REORDER and use backend constant/read-only cache.
        module_has_device_writes_ = false;
        {
            std::vector<const AirFunction *> cg_worklist;
            std::unordered_set<const AirFunction *> cg_seen;
            cg_worklist.push_back(entry_fn);
            cg_seen.insert(entry_fn);
            for (size_t fi = 0; fi < cg_worklist.size() && !module_has_device_writes_; ++fi) {
                const AirFunction *mfn = cg_worklist[fi];
                if (!mfn || mfn->is_declaration) continue;
                for (const auto &mbb : mfn->blocks) {
                    for (const auto &mi : mbb.insts) {
                        if (mi.kind == InstKind::AtomicRmw || mi.kind == InstKind::CmpXchg) {
                            module_has_device_writes_ = true;
                            break;
                        }
                        if (mi.kind == InstKind::Store && !mi.operands.empty()) {
                            uint32_t ptid = 0u;
                            if (const AirValueRef *vr = cur_mod_->lookup_value(mfn, mi.operands[0])) {
                                ptid = vr->type_id;
                            }
                            if (ptid < cur_mod_->types.size() && cur_mod_->types[ptid].kind == TypeKind::Pointer) {
                                const uint32_t as = cur_mod_->types[ptid].addr_space;
                                if (as == 1u) {
                                    module_has_device_writes_ = true;
                                    break;
                                }
                            } else {
                                module_has_device_writes_ = true;
                                break;
                            }
                        } else if (mi.kind == InstKind::Call) {
                            const AirFunction *cf = cur_mod_->lookup_function(mi.callee_val_id);
                            if (cf) {
                                if (!cf->is_declaration) {
                                    if (cg_seen.insert(cf).second) cg_worklist.push_back(cf);
                                } else if (cf->name.find("atomic") != std::string::npos ||
                                           starts_with(cf->name, "llvm.memcpy") ||
                                           starts_with(cf->name, "llvm.memmove") ||
                                           starts_with(cf->name, "llvm.memset")) {
                                    // Only count memcpy/memset if dst pointer is addrspace(1) (not local alloca!).
                                    bool is_dev_intrinsic = (cf->name.find("atomic") != std::string::npos);
                                    if (!is_dev_intrinsic && !mi.operands.empty()) {
                                        if (const AirValueRef *vr = cur_mod_->lookup_value(mfn, mi.operands[0])) {
                                            if (vr->type_id < cur_mod_->types.size() &&
                                                cur_mod_->types[vr->type_id].kind == TypeKind::Pointer &&
                                                cur_mod_->types[vr->type_id].addr_space == 1u) {
                                                is_dev_intrinsic = true;
                                            }
                                        }
                                    }
                                    if (is_dev_intrinsic) {
                                        module_has_device_writes_ = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (module_has_device_writes_) break;
                }
            }
        }

        // Execute module air.static_init constructors BEFORE bind_entry_args() so FC-derived
        // attribute indices (_ZL32__metal_implicit_attr_int_expr_*) and predicates
        // (__metal_implicit_fc_pred_*) are populated in const_global_shadow_!
        initialized_mods_.insert(cur_mod_);
        in_static_init_ = true;
        for (const auto &sfn : cur_mod_->functions) {
            const bool is_ctor = (sfn.section == "air.static_init") || starts_with(sfn.name, "_GLOBAL__sub_I_");
            if (!sfn.is_declaration && is_ctor && sfn.arg_value_ids.empty()) {
                std::unordered_map<uint32_t, AirVal> init_vals;
                AirVal init_ret;
                if (!lower_function(sfn, init_vals, false, init_ret)) {
                    ralloc_free(b_.shader);
                    out.status = status_;
                    out.error_detail = err_;
                    return out;
                }
            }
        }
        in_static_init_ = false;

        // Bind entry function arguments (buffers, textures, samplers, system values, stage_in)
        // using resolved FC predicates & dynamic [[color(expr)]]/[[texture(expr)]]/[[buffer(expr)]] indices!
        std::unordered_map<uint32_t, AirVal> root_vals;
        if (!bind_entry_args(*entry_fn, root_vals)) {
            ralloc_free(b_.shader);
            out.status = status_;
            out.error_detail = err_;
            return out;
        }

        // Lower entry function body (with return emission -> NIR outputs).
        AirVal ret_dummy;
        if (!lower_function(*entry_fn, root_vals, true, ret_dummy) || status_ != GM_AIR_OK) {
            ralloc_free(b_.shader);
            out.status = (status_ != GM_AIR_OK) ? status_ : GM_AIR_ERR_NIR_LOWERING_FAILED;
            out.error_detail = err_;
            return out;
        }

        eliminate_redundant_u8_txf_casts();

        if (!finalize_dynamic_threadgroup_layout()) {
            ralloc_free(b_.shader);
            out.status = (status_ != GM_AIR_OK) ? status_ : GM_AIR_ERR_NIR_LOWERING_FAILED;
            out.error_detail = err_;
            return out;
        }

        if (uses_buffer_va_table_) {
            meta_.uses_stage_table = true;
            GmAirBinding vb{};
            vb.kind = GM_AIR_BIND_STAGE_TABLE;
            vb.access = GM_AIR_ACCESS_READ;
            vb.metal_index = kGmStageTableSlot;
            vb.desc_set = stage_desc_set();
            vb.desc_slot = kGmStageTableSlot;
            vb.address_space = 2u;
            vb.buffer_size = kGmStageTableTotalBytes;
            vb.type_size = imageblock_stride_;
            std::snprintf(vb.name, sizeof(vb.name), "%s", "__gm_stage_table");
            meta_.bindings.push_back(vb);
        }

        // Enforce explicit Metal simdgroup=32 contract on GFX12 (where CS default is 64).
        if (meta_.uses_subgroups || meta_.requires_simdgroup_32 || entry_.requires_simdgroup_32) {
            meta_.uses_subgroups = true;
            meta_.requires_simdgroup_32 = true;
            const uint8_t sg_sz = static_cast<uint8_t>(
                compiler_opts_.simdgroup_wave_size ? compiler_opts_.simdgroup_wave_size : 32u);
            b_.shader->info.min_subgroup_size = sg_sz;
            b_.shader->info.max_subgroup_size = sg_sz;
            b_.shader->info.api_subgroup_size = sg_sz;
        }

        if (stage == MESA_SHADER_COMPUTE && opts_.partial_threadgroups) {
            bool partition_oblivious =
                !meta_.uses_shared_mem && !meta_.uses_subgroups && !meta_.requires_simdgroup_32 &&
                b_.shader->info.shared_size == 0u && !b_.shader->info.cs.has_cooperative_matrix;
            if (partition_oblivious) {
                nir_foreach_variable_with_modes (var, b_.shader, nir_var_mem_shared) {
                    (void)var;
                    partition_oblivious = false;
                    break;
                }
            }
            if (partition_oblivious) {
                nir_foreach_function_impl (impl, b_.shader) {
                    nir_foreach_block (block, impl) {
                        nir_foreach_instr (instr, block) {
                            if (instr->type != nir_instr_type_intrinsic) continue;
                            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
                                case nir_intrinsic_load_local_invocation_id:
                                case nir_intrinsic_load_local_invocation_index:
                                case nir_intrinsic_load_workgroup_id:
                                case nir_intrinsic_load_workgroup_size:
                                case nir_intrinsic_load_num_workgroups:
                                case nir_intrinsic_barrier:
                                case nir_intrinsic_load_shared:
                                case nir_intrinsic_store_shared:
                                case nir_intrinsic_shared_atomic:
                                case nir_intrinsic_shared_atomic_swap:
                                case nir_intrinsic_load_subgroup_size:
                                case nir_intrinsic_load_subgroup_invocation:
                                case nir_intrinsic_load_subgroup_id:
                                case nir_intrinsic_load_num_subgroups:
                                case nir_intrinsic_ballot:
                                case nir_intrinsic_ballot_relaxed:
                                case nir_intrinsic_vote_all:
                                case nir_intrinsic_vote_any:
                                case nir_intrinsic_vote_feq:
                                case nir_intrinsic_vote_ieq:
                                case nir_intrinsic_elect:
                                case nir_intrinsic_first_invocation:
                                case nir_intrinsic_last_invocation:
                                case nir_intrinsic_read_first_invocation:
                                case nir_intrinsic_read_invocation:
                                case nir_intrinsic_shuffle:
                                case nir_intrinsic_shuffle_xor:
                                case nir_intrinsic_shuffle_up:
                                case nir_intrinsic_shuffle_down:
                                case nir_intrinsic_rotate:
                                case nir_intrinsic_quad_broadcast:
                                case nir_intrinsic_quad_swap_horizontal:
                                case nir_intrinsic_quad_swap_vertical:
                                case nir_intrinsic_quad_swap_diagonal:
                                case nir_intrinsic_reduce:
                                case nir_intrinsic_inclusive_scan:
                                case nir_intrinsic_exclusive_scan:
                                    partition_oblivious = false;
                                    break;
                                default:
                                    break;
                            }
                            if (!partition_oblivious) break;
                        }
                        if (!partition_oblivious) break;
                    }
                    if (!partition_oblivious) break;
                }
            }
            meta_.uses_grid_tiles = partition_oblivious;
            meta_.has_partial_tg_guard = true;
            meta_.uses_grid_size = true;
            meta_.uses_stage_table = true;
            if (!uses_buffer_va_table_) {
                uses_buffer_va_table_ = true;
                GmAirBinding vb{};
                vb.kind = GM_AIR_BIND_STAGE_TABLE;
                vb.access = GM_AIR_ACCESS_READ;
                vb.metal_index = kGmStageTableSlot;
                vb.desc_set = stage_desc_set();
                vb.desc_slot = kGmStageTableSlot;
                vb.address_space = 2u;
                vb.buffer_size = kGmStageTableTotalBytes;
                vb.type_size = imageblock_stride_;
                std::snprintf(vb.name, sizeof(vb.name), "%s", "__gm_stage_table");
                meta_.bindings.push_back(vb);
            }
            if (partition_oblivious) {
                b_.shader->info.workgroup_size[0] = 256u;
                b_.shader->info.workgroup_size[1] = 1u;
                b_.shader->info.workgroup_size[2] = 1u;
                b_.shader->info.workgroup_size_variable = false;
                meta_.local_size[0] = 256u;
                meta_.local_size[1] = 1u;
                meta_.local_size[2] = 1u;
            }
        }

        out.status = GM_AIR_OK;
        out.nir = b_.shader;
        out.meta = std::move(meta_);
        return out;
    }

void AirToNirLowerer::eliminate_redundant_u8_txf_casts() {
        if (promoted_u8_txf_u32_.empty() || !b_.shader) return;
        nir_foreach_function_impl (impl, b_.shader) {
            bool progress = false;
            nir_builder ub = nir_builder_create(impl);
            auto find_promoted = [&](const nir_alu_src &asrc) -> nir_def * {
                if (asrc.swizzle[0] != 0u) return nullptr;
                auto it = promoted_u8_txf_u32_.find(asrc.src.ssa);
                return (it != promoted_u8_txf_u32_.end()) ? it->second : nullptr;
            };
            auto can_lift_u8 = [&](const nir_alu_src &asrc, nir_def *prom) -> bool {
                if (prom != nullptr) return true;
                return asrc.swizzle[0] == 0u && asrc.src.ssa->bit_size == 8u && nir_src_is_const(asrc.src);
            };
            auto lift_u8 = [&](nir_instr *before, const nir_alu_src &asrc, nir_def *prom) -> nir_def * {
                if (prom != nullptr) return prom;
                ub.cursor = nir_before_instr(before);
                return nir_imm_int(&ub, static_cast<uint32_t>(nir_src_as_uint(asrc.src) & 0xFFu));
            };
            nir_foreach_block (block, impl) {
                nir_foreach_instr_safe (instr, block) {
                    if (instr->type != nir_instr_type_alu) continue;
                    nir_alu_instr *alu = nir_instr_as_alu(instr);
                    if (alu->def.num_components != 1u) continue;
                    // Propagate known 0..255 u32 representation across 8-bit bitwise ops & bcsel
                    // (e.g. blue-noise `u8_txf ^ u8_txf` in SNL DeferredIlluminationPS), avoiding
                    // cov.u32u8 + 8-bit xor.b + and.b h(255) chains completely.
                    if (alu->def.bit_size == 8u &&
                        (alu->op == nir_op_ixor || alu->op == nir_op_iand || alu->op == nir_op_ior)) {
                        nir_def *p0 = find_promoted(alu->src[0]);
                        nir_def *p1 = find_promoted(alu->src[1]);
                        if ((p0 || p1) && can_lift_u8(alu->src[0], p0) && can_lift_u8(alu->src[1], p1)) {
                            nir_def *v0 = lift_u8(instr, alu->src[0], p0);
                            nir_def *v1 = lift_u8(instr, alu->src[1], p1);
                            ub.cursor = nir_before_instr(instr);
                            nir_def *r32 = (alu->op == nir_op_ixor)
                                               ? nir_ixor(&ub, v0, v1)
                                               : ((alu->op == nir_op_iand) ? nir_iand(&ub, v0, v1)
                                                                           : nir_ior(&ub, v0, v1));
                            promoted_u8_txf_u32_[&alu->def] = r32;
                            progress = true;
                        }
                        continue;
                    }
                    if (alu->def.bit_size == 8u && alu->op == nir_op_bcsel &&
                        alu->src[0].swizzle[0] == 0u) {
                        nir_def *p1 = find_promoted(alu->src[1]);
                        nir_def *p2 = find_promoted(alu->src[2]);
                        if ((p1 || p2) && can_lift_u8(alu->src[1], p1) && can_lift_u8(alu->src[2], p2)) {
                            nir_def *v1 = lift_u8(instr, alu->src[1], p1);
                            nir_def *v2 = lift_u8(instr, alu->src[2], p2);
                            ub.cursor = nir_before_instr(instr);
                            nir_def *r32 = nir_bcsel(&ub, alu->src[0].src.ssa, v1, v2);
                            promoted_u8_txf_u32_[&alu->def] = r32;
                            progress = true;
                        }
                        continue;
                    }
                    if (alu->op == nir_op_ieq || alu->op == nir_op_ine ||
                        alu->op == nir_op_ult || alu->op == nir_op_uge) {
                        if (alu->src[0].src.ssa->bit_size == 8u && alu->src[1].src.ssa->bit_size == 8u) {
                            nir_def *p0 = find_promoted(alu->src[0]);
                            nir_def *p1 = find_promoted(alu->src[1]);
                            if ((p0 || p1) && can_lift_u8(alu->src[0], p0) && can_lift_u8(alu->src[1], p1)) {
                                nir_def *v0 = lift_u8(instr, alu->src[0], p0);
                                nir_def *v1 = lift_u8(instr, alu->src[1], p1);
                                nir_src_rewrite(&alu->src[0].src, v0);
                                nir_src_rewrite(&alu->src[1].src, v1);
                                progress = true;
                            }
                        }
                        continue;
                    }
                    nir_def *u32_v = find_promoted(alu->src[0]);
                    if (!u32_v) continue;
                    if (alu->op == nir_op_u2u32) {
                        nir_def_rewrite_uses(&alu->def, u32_v);
                        nir_instr_remove(instr);
                        progress = true;
                    } else if (alu->op == nir_op_u2u16 || alu->op == nir_op_u2u64 ||
                               alu->op == nir_op_u2f32 || alu->op == nir_op_u2f16) {
                        nir_src_rewrite(&alu->src[0].src, u32_v);
                        progress = true;
                    }
                }
            }
            if (progress) {
                nir_progress(true, impl, nir_metadata_control_flow);
            }
        }
    }

uint32_t AirToNirLowerer::alloc_compact_cat5_slot(int priority) {
        if (priority >= 2 && compact_sampler_reserve_mask_lo16_ != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(compact_sampler_reserve_mask_lo16_));
            compact_sampler_reserve_mask_lo16_ &= ~(1u << bit);
            if (!is_compact_slot_used(bit)) {
                mark_compact_slot_used(bit);
                return bit;
            }
        }
        if (priority == 1 && compact_tex_reserve_mask_lo16_ != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(compact_tex_reserve_mask_lo16_));
            compact_tex_reserve_mask_lo16_ &= ~(1u << bit);
            if (!is_compact_slot_used(bit)) {
                mark_compact_slot_used(bit);
                return bit;
            }
        }
        const uint32_t skip = (priority >= 2)
            ? 0u
            : ((priority == 1)
                   ? compact_sampler_reserve_mask_lo16_
                   : (compact_sampler_reserve_mask_lo16_ | compact_tex_reserve_mask_lo16_));
        uint32_t s = alloc_compact_slot_range(0u, 15u, skip);
        if (s != UINT32_MAX) return s;
        s = alloc_compact_slot_range(16u, 30u);
        if (s != UINT32_MAX) return s;
        s = alloc_compact_slot_range(32u, 159u);
        if (s != UINT32_MAX) return s;
        s = alloc_compact_slot_range(160u, 191u);
        if (s != UINT32_MAX) return s;
        return alloc_compact_slot_range(200u, 231u);
    }

uint32_t AirToNirLowerer::get_or_alloc_argbuf_tp_slot(uint32_t argbuf_metal_index, uint32_t field_byte_off, uint32_t ptr_addr_space, uint8_t dyn_buf_idx, uint16_t dyn_byte_off, uint32_t max_bytes, uint8_t ssbo_mode) {
        const bool is_tex_or_smp = (ssbo_mode == 4u || ssbo_mode == 5u);
        if (argbuf_metal_index >= 31u || field_byte_off > 0xFFFFu ||
            (!is_tex_or_smp && ptr_addr_space != 1u && ptr_addr_space != 2u)) return UINT32_MAX;
        const bool has_dyn = (!is_tex_or_smp && dyn_buf_idx < 31u);
        const uint64_t key =
            (static_cast<uint64_t>(argbuf_metal_index) << 48) |
            (static_cast<uint64_t>(field_byte_off & 0xFFFFu) << 32) |
            (static_cast<uint64_t>(ssbo_mode & 7u) << 25) |
            (has_dyn ? ((1ULL << 24) | (static_cast<uint64_t>(dyn_buf_idx) << 16) | dyn_byte_off) : 0ULL);
        if (auto it = promoted_argbuf_tp_slots_.find(key); it != promoted_argbuf_tp_slots_.end()) {
            if (ssbo_mode == 0u) {
                if (auto bi = promoted_argbuf_tp_binding_idx_.find(it->second);
                    bi != promoted_argbuf_tp_binding_idx_.end() && bi->second < meta_.bindings.size()) {
                    uint32_t &cur_max = meta_.bindings[bi->second].tex_dim;
                    if (cur_max == 0u || max_bytes == 0u) cur_max = 0u;
                    else if (max_bytes > cur_max) cur_max = max_bytes;
                }
            }
            return it->second;
        }
        if (ssbo_mode == 0u && can_use_direct_ubo()) {
            const uint32_t ubo_idx = alloc_direct_ubo_idx();
            if (ubo_idx < 0u) {
                const uint32_t encoded_slot = 0x80000000u | ubo_idx;
                promoted_argbuf_tp_slots_[key] = encoded_slot;
                const uint64_t bkey =
                    (static_cast<uint64_t>(GM_AIR_BIND_BUFFER_DEVICE) << 32) |
                    (static_cast<uint64_t>(0xFFu) << 24) | ubo_idx;
                if (recorded_bindings_.insert(bkey).second) {
                    GmAirBinding b{};
                    b.kind = GM_AIR_BIND_BUFFER_DEVICE;
                    b.metal_index = argbuf_metal_index;
                    b.desc_set = 0xFFu;
                    b.desc_slot = ubo_idx;
                    b.access = GM_AIR_ACCESS_READ;
                    b.address_space = 2u;
                    b.tex_dim = max_bytes;
                    b.type_size = field_byte_off;
                    b.buffer_size = has_dyn
                        ? ((1u << 24u) | (static_cast<uint32_t>(dyn_buf_idx) << 16u) | static_cast<uint32_t>(dyn_byte_off))
                        : 0u;
                    if (has_dyn) {
                        std::snprintf(b.name, sizeof(b.name), "__nm_st6_ab_%u_%u_d%u_%u",
                                      argbuf_metal_index, field_byte_off, static_cast<unsigned>(dyn_buf_idx),
                                      static_cast<unsigned>(dyn_byte_off));
                    } else {
                        std::snprintf(b.name, sizeof(b.name), "__nm_st6_ab_%u_%u", argbuf_metal_index, field_byte_off);
                    }
                    promoted_argbuf_tp_binding_idx_[encoded_slot] = meta_.bindings.size();
                    meta_.bindings.push_back(b);
                    if (log_argbuf_ubo()) {
                        std::fprintf(stderr, "[NM-AIR-ST6UBO] fn=%s stg=%u ubo=%u ab=%u+%u dyn=%d(%u+%u) maxB=%u\n",
                                     entry_.func_name.c_str(), static_cast<unsigned>(entry_.stage), ubo_idx,
                                     argbuf_metal_index, field_byte_off, has_dyn ? 1 : 0,
                                     static_cast<unsigned>(dyn_buf_idx), static_cast<unsigned>(dyn_byte_off),
                                     max_bytes);
                    }
                }
                return encoded_slot;
            }
        }
        if (promoted_argbuf_bindless_count_ >= 96u) return UINT32_MAX;
        uint32_t desc_slot = UINT32_MAX;
        if (compact_slots_enabled_) {
            if (ssbo_mode == 5u) {
                desc_slot = alloc_compact_cat5_slot(2);
            } else if (ssbo_mode == 4u) {
                desc_slot = alloc_compact_cat5_slot(1);
            } else if (ssbo_mode == 2u || ssbo_mode == 1u) {
                desc_slot = alloc_compact_cat5_slot(0);
            } else {
                desc_slot = alloc_compact_non_cat5_slot();
            }
            if (desc_slot == UINT32_MAX || desc_slot >= 232u) return UINT32_MAX;
        } else {
            const uint32_t idx = promoted_argbuf_bindless_count_;
            desc_slot = argbuf_ubo_slot_base_ + idx;
            if (argbuf_ubo_slot_base_ < 160u && desc_slot >= 160u) {
                desc_slot = 200u + (desc_slot - 160u);
            }
            if (desc_slot < 32u || (desc_slot >= 160u && desc_slot < 200u) || desc_slot >= 232u) return UINT32_MAX;
        }
        ++promoted_argbuf_bindless_count_;
        promoted_argbuf_tp_slots_[key] = desc_slot;
        const uint64_t bkey =
            (static_cast<uint64_t>(GM_AIR_BIND_BUFFER_DEVICE) << 32) |
            (static_cast<uint64_t>(stage_desc_set() & 0xFFu) << 24) | desc_slot;
        if (recorded_bindings_.insert(bkey).second) {
            GmAirBinding b{};
            b.kind = GM_AIR_BIND_BUFFER_DEVICE;
            b.metal_index = argbuf_metal_index;
            b.desc_set = stage_desc_set();
            b.desc_slot = desc_slot;
            b.access = GM_AIR_ACCESS_READ;
            b.address_space = (ssbo_mode == 4u) ? 20u
                            : ((ssbo_mode == 5u) ? 21u
                            : ((ssbo_mode == 2u) ? 11u
                            : ((ssbo_mode == 1u || ssbo_mode == 3u) ? 1u : 2u)));
            b.tex_dim = (ssbo_mode != 0u) ? 0u : max_bytes;
            b.type_size = field_byte_off;
            b.buffer_size = has_dyn
                ? ((1u << 24u) | (static_cast<uint32_t>(dyn_buf_idx) << 16u) | static_cast<uint32_t>(dyn_byte_off))
                : 0u;
            const char *pfx = (ssbo_mode == 4u) ? "__nm_ab_tex_"
                            : ((ssbo_mode == 5u) ? "__nm_ab_smp_"
                            : ((ssbo_mode == 2u) ? "__nm_ab_u8_"
                            : ((ssbo_mode == 3u) ? "__nm_ab_lsu_"
                            : ((ssbo_mode == 1u) ? "__nm_ab_ssbo_" : "__nm_ab_ubo_"))));
            if (has_dyn) {
                std::snprintf(b.name, sizeof(b.name), "%s%u_%u_d%u_%u",
                              pfx, argbuf_metal_index, field_byte_off, static_cast<unsigned>(dyn_buf_idx),
                              static_cast<unsigned>(dyn_byte_off));
            } else {
                std::snprintf(b.name, sizeof(b.name), "%s%u_%u", pfx, argbuf_metal_index, field_byte_off);
            }
            promoted_argbuf_tp_binding_idx_[desc_slot] = meta_.bindings.size();
            meta_.bindings.push_back(b);
            if (log_argbuf_ubo()) {
                std::fprintf(stderr, "[NM-AIR-UBO] fn=%s stg=%u slot=%u ab=%u+%u dyn=%d(%u+%u) ssbo=%u maxB=%u\n",
                             entry_.func_name.c_str(), static_cast<unsigned>(entry_.stage), desc_slot,
                             argbuf_metal_index, field_byte_off, has_dyn ? 1 : 0,
                             static_cast<unsigned>(dyn_buf_idx), static_cast<unsigned>(dyn_byte_off),
                             static_cast<unsigned>(ssbo_mode), (ssbo_mode != 0u) ? 0u : max_bytes);
            }
        }
        return desc_slot;
    }

void AirToNirLowerer::analyze_promotable_argbuf_tp_loads(const AirFunction &fn, const std::unordered_map<uint32_t, AirVal> &vals, bool is_entry) {
        promotable_argbuf_tp_loads_.clear();
        cfg_ro_direct_dev_mask_ = 0u;
        promoted_load_slot_.clear();
        promoted_load_has_dyn_.clear();
        promoted_load_ssbo_mode_.clear();
        folded_argbuf_dyn_geps_.clear();
        if (is_entry) {
            // Place promoted ArgBuf UBO descriptors in the lowest unused texture slots (32..63 when
            // no direct textures are bound, as in Tier-2 shaders!) so descriptor slices stay <= 2.5 KiB
            // (<= 4 KiB lock-free arena fast path) instead of 12.86 KiB at slots 200..231!
            bool has_direct_tex = false;
            uint32_t max_direct_tex_slot = 31u;
            for (const auto &[vid, av] : vals) {
                (void)vid;
                if (!av.is_ptr || av.ptr.kind != PtrKind::Texture) continue;
                has_direct_tex = true;
                if (av.ptr.is_resource_array_ptr) {
                    max_direct_tex_slot = 159u;
                    break;
                }
                if (av.ptr.desc_slot >= 32u && av.ptr.desc_slot < 160u &&
                    av.ptr.desc_slot > max_direct_tex_slot) {
                    max_direct_tex_slot = av.ptr.desc_slot;
                }
            }
            if (!has_direct_tex) {
                argbuf_ubo_slot_base_ = 32u;
            } else if (max_direct_tex_slot + 1u < 160u) {
                argbuf_ubo_slot_base_ = max_direct_tex_slot + 1u;
            } else {
                argbuf_ubo_slot_base_ = 200u;
            }
        }
        if (!can_promote_argbuf_tp_in_stage() || fn.blocks.empty()) return;

        // Collect read-only stage buffer parameters (constant as=2 AND read-only device as=1,
        // e.g. MoltenVK `device const uint* spvDynamicOffsets [[buffer(19)]]`) so dynamic UBO offsets
        // `gep i8, %ab_ptr, (zext/sext)? (load i32, dyn_buf[k])` can be folded into the commit-time
        // constant buffer descriptor base VA (`base_va + dyn_off`)!
        std::unordered_map<uint32_t, uint8_t> ro_const_buf_params;
        for (const auto &[vid, av] : vals) {
            if (!av.is_ptr || av.ptr.metal_index >= 31u) continue;
            if (av.ptr.kind != PtrKind::ConstantBuffer && av.ptr.kind != PtrKind::DeviceBuffer) continue;
            const bool is_as2_buf = (av.ptr.address_space == 2u);
            const bool is_ro_as1_buf =
                (av.ptr.address_space == 1u && !(av.ptr.access & GM_AIR_ACCESS_WRITE) &&
                 (!module_has_device_writes_ || av.ptr.argbuf_name == "spvDynamicOffsets"));
            if (is_as2_buf || is_ro_as1_buf) {
                ro_const_buf_params[vid] = static_cast<uint8_t>(av.ptr.metal_index);
            }
        }

        auto match_pure_dyn_load = [&](uint32_t vid, uint8_t &out_buf, uint16_t &out_off) -> bool {
            uint32_t cur = vid;
            uint64_t extra_lane_off = 0ULL;
            bool have_lane = false;
            for (int depth = 0; depth < 6; ++depth) {
                const AirInst *ci = fn.get_inst(cur);
                if (!ci) return false;
                if (ci->kind == InstKind::Cast && !ci->operands.empty() &&
                    (ci->opcode == 1u || ci->opcode == 2u || ci->opcode == 11u || ci->opcode == 0xFFFFu)) {
                    cur = ci->operands[0];
                    continue;
                }
                if (!have_lane && ci->kind == InstKind::ExtractElement && ci->operands.size() >= 2u) {
                    const AirConstant *lc = cur_mod_->lookup_constant(&fn, ci->operands[1]);
                    uint64_t lane = 0ULL;
                    if (lc && lc->kind == ValueKind::ConstNull) {
                        lane = 0ULL;
                    } else if (lc && lc->kind == ValueKind::ConstInt && lc->int_val >= 0 && lc->int_val < 16) {
                        lane = static_cast<uint64_t>(lc->int_val);
                    } else {
                        return false;
                    }
                    extra_lane_off = lane * 4ULL;
                    have_lane = true;
                    cur = ci->operands[0];
                    continue;
                }
                if (ci->kind == InstKind::Load && !ci->operands.empty() && ci->type_id < cur_mod_->types.size()) {
                    const AirType &t = cur_mod_->types[ci->type_id];
                    if (have_lane) {
                        if (t.kind != TypeKind::Vector || t.elem_type >= cur_mod_->types.size()) return false;
                        const AirType &et = cur_mod_->types[t.elem_type];
                        if (et.kind != TypeKind::Integer || et.bit_width != 32u) return false;
                    } else {
                        if (t.kind != TypeKind::Integer || t.bit_width != 32u) return false;
                    }
                    uint64_t bo = 0;
                    bool is_const = false;
                    uint32_t root = 0;
                    trace_const_ptr_chain(fn, ci->operands[0], 0u, bo, is_const, root);
                    const uint64_t total_bo = bo + extra_lane_off;
                    if (!is_const || total_bo > 0xFFFFu || (total_bo & 3u) != 0u) return false;
                    auto pit = ro_const_buf_params.find(root);
                    if (pit == ro_const_buf_params.end()) return false;
                    out_buf = pit->second;
                    out_off = static_cast<uint16_t>(total_bo);
                    return true;
                }
                return false;
            }
            return false;
        };

        // Match either pure `%dyn` (rem=0) or `add/or(%dyn, %rem)` (including inside zext/sext) on a byte GEP.
        auto match_dyn_gep_index = [&](uint32_t idx_vid, uint8_t &out_buf, uint16_t &out_off,
                                       uint32_t &out_rem_vid) -> bool {
            out_rem_vid = 0u;
            if (match_pure_dyn_load(idx_vid, out_buf, out_off)) {
                return true;
            }
            uint32_t cur = idx_vid;
            const AirInst *ci = fn.get_inst(cur);
            if (ci && ci->kind == InstKind::Cast && !ci->operands.empty() &&
                (ci->opcode == 1u || ci->opcode == 2u || ci->opcode == 0xFFFFu)) {
                cur = ci->operands[0];
                ci = fn.get_inst(cur);
            }
            if (!ci || ci->kind != InstKind::BinOp || ci->operands.size() < 2u || is_fp_type(ci->type_id)) {
                return false;
            }
            if (ci->opcode != 0u && ci->opcode != 11u) return false; // iadd (0) or ior (11)
            for (int side = 0; side < 2; ++side) {
                const uint32_t a = ci->operands[side];
                const uint32_t b = ci->operands[1 - side];
                if (match_pure_dyn_load(a, out_buf, out_off)) {
                    if (ci->opcode == 11u) {
                        // Only fold `ior %dyn, small_const` (Vulkan 256B-aligned dynamic offset + small field offset).
                        const AirConstant *bc = cur_mod_->lookup_constant(&fn, b);
                        if (!bc || bc->kind != ValueKind::ConstInt || bc->int_val < 0 || bc->int_val >= 256) {
                            continue;
                        }
                    }
                    out_rem_vid = b;
                    return true;
                }
            }
            return false;
        };

        std::unordered_map<uint32_t, std::vector<const AirInst *>> uses;
        for (const auto &bb : fn.blocks) {
            for (const auto &inst : bb.insts) {
                for (uint32_t op : inst.operands) {
                    if (op != 0u) uses[op].push_back(&inst);
                }
                for (const auto &inc : inst.phi) {
                    if (inc.val_id != 0u) uses[inc.val_id].push_back(&inst);
                }
            }
        }

        const bool no_sub32 = argbuf_ubo_no_sub32();
        const bool vlog = log_argbuf_ubo_verbose();
        if (vlog && is_entry) {
            std::fprintf(stderr, "[NM-AIR-UBO-FN] fn=%s stg=%u bbs=%zu mod_dev_wr=%d ro_bufs=%zu:",
                         entry_.func_name.c_str(), static_cast<unsigned>(entry_.stage),
                         fn.blocks.size(), module_has_device_writes_ ? 1 : 0,
                         ro_const_buf_params.size());
            for (const auto &[pvid, pmi] : ro_const_buf_params) {
                std::fprintf(stderr, " %u(b%u)", pvid, static_cast<unsigned>(pmi));
            }
            std::fprintf(stderr, "\n");
        }
        // Count static texture ops in Fragment shaders: on legacy backend, TP-saturated deferred
        // fragment shaders (e.g. DeferredIlluminationPS with 30+ texture ops -> 90M dynamic
        // tex/frame) suffer TP port contention and L1 eviction when dynamic-index as=1 lookup
        // tables (blue-noise/light-lists) are moved off LSU (ldg) onto TP (isam). Keep those
        // on LSU so LSU executes in parallel with TP, while promoting Compute/VS and low-TP FS!
        uint32_t fn_tex_ops = 0u;
        const uint32_t fs_tp_cap = fs_as1_max_tex_ops();
        if (entry_.stage == AirStage::Fragment && fs_tp_cap > 0u) {
            for (const auto &bb : fn.blocks) {
                for (const auto &mi : bb.insts) {
                    if (mi.kind != InstKind::Call) continue;
                    const AirFunction *cf = cur_mod_->lookup_function(mi.callee_val_id);
                    if (!cf || !cf->is_declaration) continue;
                    const std::string &cn = cf->name;
                    if (starts_with(cn, "air.sample_texture_") ||
                        starts_with(cn, "air.sample_depth_") ||
                        starts_with(cn, "air.sample_compare_") ||
                        starts_with(cn, "air.read_texture_") ||
                        starts_with(cn, "air.read_depth_") ||
                        starts_with(cn, "air.gather_")) {
                        ++fn_tex_ops;
                    }
                }
            }
        }
        const bool fs_tp_saturated =
            (entry_.stage == AirStage::Fragment && fs_tp_cap > 0u && fn_tex_ops >= fs_tp_cap);

        // Per-pointer CFG write-reachability analysis for shaders with device writes (e.g. Skin /
        // ComputeTriangleNormals): allows promoting strictly read-only input `as=1` argbuf pointers
        // to bindless TPL1 SSBO (`ro_ssbo`) when NO device write in `fn` can reach ANY load through
        // that pointer (neither earlier in the same block nor via any CFG/loop path) and no write
        // targets the same argbuf field slot.
        struct DevWriteSite {
            uint32_t bb = 0u;
            uint32_t idx = 0u;
            bool has_ab_src = false;
            uint32_t ab_root = 0u;
            uint64_t ab_bo = 0ULL;
        };
        const bool can_check_devwr_ro =
            module_has_device_writes_ && !disable_as1_ssbo_promote() && !disable_devwr_ro_ssbo() &&
            fn.blocks.size() > 0u && fn.blocks.size() <= 64u;
        std::unordered_map<const AirInst *, std::pair<uint32_t, uint32_t>> inst_pos;
        uint64_t cfg_reach_mask[64]{};
        std::vector<DevWriteSite> dev_writes;
        if (can_check_devwr_ro) {
            const uint32_t nbb = static_cast<uint32_t>(fn.blocks.size());
            for (uint32_t bi = 0u; bi < nbb; ++bi) {
                const auto &bb = fn.blocks[bi];
                for (uint32_t ii = 0u; ii < bb.insts.size(); ++ii) {
                    const AirInst &mi = bb.insts[ii];
                    inst_pos[&mi] = {bi, ii};
                    bool is_dw = false;
                    uint32_t ptr_op = 0u;
                    if (mi.kind == InstKind::AtomicRmw || mi.kind == InstKind::CmpXchg) {
                        is_dw = true;
                        if (!mi.operands.empty()) ptr_op = mi.operands[0];
                    } else if (mi.kind == InstKind::Store && !mi.operands.empty()) {
                        ptr_op = mi.operands[0];
                        uint32_t ptid = 0u;
                        if (const AirValueRef *vr = cur_mod_->lookup_value(&fn, ptr_op)) ptid = vr->type_id;
                        if (ptid < cur_mod_->types.size() && cur_mod_->types[ptid].kind == TypeKind::Pointer) {
                            if (cur_mod_->types[ptid].addr_space == 1u) is_dw = true;
                        } else {
                            is_dw = true;
                        }
                    } else if (mi.kind == InstKind::Call) {
                        const AirFunction *cf = cur_mod_->lookup_function(mi.callee_val_id);
                        if (cf) {
                            if (!cf->is_declaration) {
                                is_dw = true;
                            } else if (cf->name.find("atomic") != std::string::npos ||
                                       starts_with(cf->name, "llvm.memcpy") ||
                                       starts_with(cf->name, "llvm.memmove") ||
                                       starts_with(cf->name, "llvm.memset")) {
                                bool is_dev_intr = (cf->name.find("atomic") != std::string::npos);
                                if (!is_dev_intr && !mi.operands.empty()) {
                                    if (const AirValueRef *vr = cur_mod_->lookup_value(&fn, mi.operands[0])) {
                                        if (vr->type_id < cur_mod_->types.size() &&
                                            cur_mod_->types[vr->type_id].kind == TypeKind::Pointer &&
                                            cur_mod_->types[vr->type_id].addr_space == 1u) {
                                            is_dev_intr = true;
                                        }
                                    }
                                }
                                if (is_dev_intr) is_dw = true;
                            }
                        }
                    }
                    if (is_dw) {
                        DevWriteSite ws{};
                        ws.bb = bi;
                        ws.idx = ii;
                        // Trace written pointer back through Gep/Cast to see if it originated from an argbuf slot.
                        uint32_t cur_p = ptr_op;
                        for (int d = 0; d < 16 && cur_p != 0u; ++d) {
                            const AirInst *pi = fn.get_inst(cur_p);
                            if (!pi || pi->operands.empty()) break;
                            if (pi->kind == InstKind::Gep || pi->kind == InstKind::Cast) {
                                cur_p = pi->operands[0];
                                continue;
                            }
                            if (pi->kind == InstKind::Load) {
                                uint64_t wbo = 0ULL;
                                bool wconst = false;
                                uint32_t wroot = 0u;
                                trace_const_ptr_chain(fn, pi->operands[0], 0u, wbo, wconst, wroot);
                                if (wconst) {
                                    ws.has_ab_src = true;
                                    ws.ab_root = wroot;
                                    ws.ab_bo = wbo;
                                }
                            }
                            break;
                        }
                        dev_writes.push_back(ws);
                    }
                }
                if (!bb.insts.empty()) {
                    const auto &term = bb.insts.back();
                    if (term.kind == InstKind::Br) {
                        if (term.br_true_bb < nbb) cfg_reach_mask[bi] |= (1ULL << term.br_true_bb);
                        if (term.br_is_cond && term.br_false_bb < nbb) cfg_reach_mask[bi] |= (1ULL << term.br_false_bb);
                    } else if (term.kind == InstKind::Switch) {
                        if (term.br_false_bb < nbb) cfg_reach_mask[bi] |= (1ULL << term.br_false_bb);
                        for (const auto &sc : term.sw_cases) {
                            if (sc.bb_idx < nbb) cfg_reach_mask[bi] |= (1ULL << sc.bb_idx);
                        }
                    }
                }
            }
            // Floyd-Warshall transitive closure over non-empty CFG paths (bit j set iff bi ->+ j).
            for (uint32_t k = 0u; k < nbb; ++k) {
                const uint64_t kbit = (1ULL << k);
                const uint64_t kmask = cfg_reach_mask[k];
                for (uint32_t bi = 0u; bi < nbb; ++bi) {
                    if (cfg_reach_mask[bi] & kbit) cfg_reach_mask[bi] |= kmask;
                }
            }
            // CFG-safe read-only direct `device` (as=1) Metal [[buffer(k)]] parameters:
            // When a shader has device writes (e.g. SNL culling/skinning compute shaders), any
            // direct `device` buffer parameter whose loads are NEVER reachable from ANY device
            // write/atomic (neither earlier in the same block nor via any CFG/loop path) cannot
            // observe any in-shader write even under aliasing, so its loads can safely set
            // ACCESS_CAN_REORDER and use read-only buffer cache instead of
            // uncached LSU `ssbo_load`.
            static const bool s_no_dir_ro = []() {
                const char *e = std::getenv("GM_AIR_NO_DIR_RO");
                return e && e[0] != '\0' && e[0] != '0';
            }();
            if (!s_no_dir_ro)
            for (const auto &[pvid, av] : vals) {
                if (!av.is_ptr || av.ptr.kind != PtrKind::DeviceBuffer ||
                    av.ptr.address_space != 1u || av.ptr.metal_index >= 31u ||
                    av.ptr.is_promoted_tp_argbuf) {
                    continue;
                }
                bool ok_direct_ro = true;
                bool has_direct_load = false;
                std::vector<const AirInst *> direct_loads;
                std::unordered_set<uint32_t> dseen;
                std::vector<uint32_t> dwl;
                dseen.insert(pvid);
                dwl.push_back(pvid);
                for (size_t wi = 0u; wi < dwl.size() && ok_direct_ro; ++wi) {
                    const uint32_t cur_v = dwl[wi];
                    auto uit = uses.find(cur_v);
                    if (uit == uses.end()) continue;
                    for (const AirInst *ui : uit->second) {
                        if (!ui) continue;
                        if (ui->kind == InstKind::Gep || ui->kind == InstKind::Cast) {
                            if (ui->value_id != 0u && dseen.insert(ui->value_id).second) {
                                dwl.push_back(ui->value_id);
                            }
                        } else if (ui->kind == InstKind::Select) {
                            if (ui->operands.size() >= 3u &&
                                (ui->operands[1] == cur_v || ui->operands[2] == cur_v)) {
                                if (ui->value_id != 0u && dseen.insert(ui->value_id).second) {
                                    dwl.push_back(ui->value_id);
                                }
                            } else {
                                ok_direct_ro = false;
                                break;
                            }
                        } else if (ui->kind == InstKind::Phi) {
                            if (ui->value_id != 0u && dseen.insert(ui->value_id).second) {
                                dwl.push_back(ui->value_id);
                            }
                        } else if (ui->kind == InstKind::Load) {
                            if (!ui->operands.empty() && ui->operands[0] == cur_v) {
                                has_direct_load = true;
                                direct_loads.push_back(ui);
                            } else {
                                ok_direct_ro = false;
                                break;
                            }
                        } else if (ui->kind == InstKind::Cmp) {
                            // Pointer null/equality check is read-only.
                            continue;
                        } else {
                            // Store, AtomicRmw, CmpXchg, Call, PtrToInt, etc. -> conservatively reject.
                            ok_direct_ro = false;
                            break;
                        }
                    }
                }
                if (!ok_direct_ro || !has_direct_load) continue;
                for (const AirInst *li : direct_loads) {
                    auto pit = inst_pos.find(li);
                    if (pit == inst_pos.end()) {
                        ok_direct_ro = false;
                        break;
                    }
                    const uint32_t bL = pit->second.first;
                    const uint32_t iL = pit->second.second;
                    for (const auto &ws : dev_writes) {
                        if (ws.bb == bL) {
                            if (ws.idx < iL || ((cfg_reach_mask[ws.bb] >> bL) & 1ULL)) {
                                ok_direct_ro = false;
                                break;
                            }
                        } else if ((cfg_reach_mask[ws.bb] >> bL) & 1ULL) {
                            ok_direct_ro = false;
                            break;
                        }
                    }
                    if (!ok_direct_ro) break;
                }
                if (ok_direct_ro) {
                    cfg_ro_direct_dev_mask_ |= (1u << av.ptr.metal_index);
                }
            }
        }
        for (const auto &bb : fn.blocks) {
            for (const auto &inst : bb.insts) {
                if (inst.kind != InstKind::Load || inst.value_id == 0u || inst.operands.empty()) continue;
                if (inst.type_id >= cur_mod_->types.size()) continue;
                const AirType &lt = cur_mod_->types[inst.type_id];
                if (lt.kind != TypeKind::Pointer) continue;
                // v322: Promote read-only opaque Texture/Sampler handles loaded at constant offset
                // from Tier-2 Argument Buffers directly into static per-stage bindless slots
                // (`base0`/`base1`), eliminating `s2en.uniform.base2`, `alias.tex` pairs, and
                // unlocking preamble TP descriptor prefetch + hardware FS initial texture prefetch!
                if (!lt.is_opaque_ptr && lt.elem_type < cur_mod_->types.size() &&
                    cur_mod_->types[lt.elem_type].kind == TypeKind::Opaque) {
                    if (!disable_argbuf_tex_promote()) {
                        const std::string &oname = cur_mod_->types[lt.elem_type].name;
                        const bool is_tex_type =
                            (oname.find("texture") != std::string::npos || oname.find("depth") != std::string::npos) &&
                            oname.find("visible_function_table") == std::string::npos &&
                            oname.find("intersection_function_table") == std::string::npos;
                        const bool is_smp_type = (!is_tex_type && oname.find("sampler") != std::string::npos);
                        if (is_tex_type || is_smp_type) {
                            auto is_ro_tex_intrinsic = [](const std::string &cn, bool for_tex, size_t arg_idx) -> bool {
                                if (for_tex) {
                                    if (arg_idx != 0u) return false;
                                    return starts_with(cn, "air.sample_texture_") ||
                                           starts_with(cn, "air.sample_depth_") ||
                                           starts_with(cn, "air.sample_compare_") ||
                                           starts_with(cn, "air.read_texture_") ||
                                           starts_with(cn, "air.read_depth_") ||
                                           starts_with(cn, "air.gather_") ||
                                           starts_with(cn, "air.get_width_") ||
                                           starts_with(cn, "air.get_height_") ||
                                           starts_with(cn, "air.get_depth_") ||
                                           starts_with(cn, "air.get_array_size_") ||
                                           starts_with(cn, "air.get_num_mip_levels_") ||
                                           starts_with(cn, "air.get_num_samples_") ||
                                           starts_with(cn, "air.calculate_clamped_lod_") ||
                                           starts_with(cn, "air.calculate_unclamped_lod_");
                                }
                                if (arg_idx != 1u) return false;
                                return starts_with(cn, "air.sample_texture_") ||
                                       starts_with(cn, "air.sample_depth_") ||
                                       starts_with(cn, "air.sample_compare_") ||
                                       starts_with(cn, "air.gather_") ||
                                       starts_with(cn, "air.calculate_clamped_lod_") ||
                                       starts_with(cn, "air.calculate_unclamped_lod_");
                            };
                            std::string rej_reason;
                            auto check_handle_uses = [&](auto &self, const AirFunction &cfn,
                                                         const std::unordered_map<uint32_t, std::vector<const AirInst *>> *use_map,
                                                         uint32_t root_vid, bool for_tex, int depth,
                                                         bool &saw_leaf) -> bool {
                                if (depth > 4) {
                                    if (vlog) rej_reason = "depth>4";
                                    return false;
                                }
                                std::unordered_map<uint32_t, std::vector<const AirInst *>> local_uses;
                                if (!use_map) {
                                    for (const auto &cbb : cfn.blocks) {
                                        for (const auto &ci : cbb.insts) {
                                            for (uint32_t op : ci.operands) {
                                                if (op != 0u) local_uses[op].push_back(&ci);
                                            }
                                            for (const auto &inc : ci.phi) {
                                                if (inc.val_id != 0u) local_uses[inc.val_id].push_back(&ci);
                                            }
                                        }
                                    }
                                    use_map = &local_uses;
                                }
                                std::vector<uint32_t> wl = {root_vid};
                                std::unordered_set<uint32_t> vis = {root_vid};
                                for (size_t wi = 0u; wi < wl.size(); ++wi) {
                                    const uint32_t v = wl[wi];
                                    auto uit = use_map->find(v);
                                    if (uit == use_map->end()) continue;
                                    for (const AirInst *u : uit->second) {
                                        if (!u) continue;
                                        if (u->kind == InstKind::Cast &&
                                            (u->opcode == 11u || u->opcode == 12u || u->opcode == 0xFFFFu) &&
                                            u->type_id < cur_mod_->types.size() &&
                                            cur_mod_->types[u->type_id].kind == TypeKind::Pointer) {
                                            if (u->value_id != 0u && vis.insert(u->value_id).second) {
                                                wl.push_back(u->value_id);
                                            }
                                            continue;
                                        }
                                        if (u->kind == InstKind::Call) {
                                            const AirFunction *callee = cur_mod_->lookup_function(u->callee_val_id);
                                            if (!callee) {
                                                if (vlog) rej_reason = "call_null_callee";
                                                return false;
                                            }
                                            if (callee->is_declaration) {
                                                bool matched_any = false;
                                                for (size_t ai = 0u; ai < u->operands.size(); ++ai) {
                                                    if (u->operands[ai] == v) {
                                                        if (!is_ro_tex_intrinsic(callee->name, for_tex, ai)) {
                                                            if (vlog) rej_reason = "decl:" + callee->name + "@a" + std::to_string(ai);
                                                            return false;
                                                        }
                                                        matched_any = true;
                                                        saw_leaf = true;
                                                    }
                                                }
                                                if (!matched_any) {
                                                    if (vlog) rej_reason = "decl_unmatched:" + callee->name;
                                                    return false;
                                                }
                                                continue;
                                            }
                                            // Internal helper function: recursively verify every parameter slot receiving `v`.
                                            if (callee->blocks.empty()) {
                                                if (vlog) rej_reason = "empty_callee:" + callee->name;
                                                return false;
                                            }
                                            for (size_t ai = 0u; ai < u->operands.size(); ++ai) {
                                                if (u->operands[ai] != v) continue;
                                                if (ai >= callee->arg_value_ids.size()) {
                                                    if (vlog) rej_reason = "arg_oob:" + callee->name;
                                                    return false;
                                                }
                                                if (!self(self, *callee, nullptr, callee->arg_value_ids[ai],
                                                          for_tex, depth + 1, saw_leaf)) {
                                                    return false;
                                                }
                                            }
                                            continue;
                                        }
                                        // Cmp (null check), Store, Select, Phi, PtrToInt, etc. -> keep on dynamic base2/3.
                                        if (vlog) {
                                            rej_reason = "inst_kind=" + std::to_string(static_cast<unsigned>(u->kind)) +
                                                         "_op=" + std::to_string(u->opcode);
                                        }
                                        return false;
                                    }
                                }
                                return true;
                            };
                            bool saw_leaf = false;
                            if (check_handle_uses(check_handle_uses, fn, &uses, inst.value_id,
                                                  is_tex_type, 0, saw_leaf) && saw_leaf) {
                                PromotedArgbufDynInfo pal{};
                                pal.ssbo_mode = is_tex_type ? 4u : 5u;
                                promotable_argbuf_tp_loads_[inst.value_id] = pal;
                            } else if (vlog) {
                                std::fprintf(stderr, "[NM-AIR-TEX-REJ] fn=%s v=%u type=%s saw_leaf=%d reason=%s\n",
                                             entry_.func_name.c_str(), inst.value_id, oname.c_str(),
                                             saw_leaf ? 1 : 0,
                                             rej_reason.empty() ? "no_leaf" : rej_reason.c_str());
                            }
                        }
                    }
                    continue;
                }
                // Promote read-only constant-space (addrspace 2 = Vulkan UNIFORM_BUFFER /
                // UNIFORM_BUFFER_DYNAMIC) pointers AND strictly read-only device-space (addrspace 1)
                // argbuf pointers to bindless UBO / SSBO / 1D R8_UINT descriptors.
                const bool is_as2 = (lt.addr_space == 2u);
                const bool is_ro_as1 =
                    (lt.addr_space == 1u && !module_has_device_writes_ &&
                     (!disable_as1_ubo_promote() || !disable_as1_ssbo_promote()));
                const bool is_devwr_ro_as1 =
                    (lt.addr_space == 1u && can_check_devwr_ro);
                if (!is_as2 && !is_ro_as1 && !is_devwr_ro_as1) {
                    if (vlog && (lt.addr_space == 1u || lt.addr_space == 2u)) {
                        std::fprintf(stderr, "[NM-AIR-UBO-REJ] fn=%s v=%u reason=as%u_devwr%d\n",
                                     entry_.func_name.c_str(), inst.value_id, lt.addr_space,
                                     module_has_device_writes_ ? 1 : 0);
                    }
                    continue;
                }

                // Step 1: Check whether all immediate non-Cast uses of `inst.value_id` are byte GEPs
                // adding the exact same `spvDynamicOffsets[k]` load (Pattern B).
                bool have_dyn = false;
                bool all_roots_dyn = true;
                bool saw_any_root_use = false;
                uint8_t dyn_buf = 0xFFu;
                uint16_t dyn_off = 0u;
                std::vector<std::pair<uint32_t, uint32_t>> cand_folded_geps;
                {
                    std::vector<uint32_t> rwork = {inst.value_id};
                    std::unordered_set<uint32_t> rvis = {inst.value_id};
                    for (size_t ri = 0; ri < rwork.size(); ++ri) {
                        auto uit = uses.find(rwork[ri]);
                        if (uit == uses.end()) continue;
                        for (const AirInst *u : uit->second) {
                            if (u->kind == InstKind::Cast &&
                                (u->opcode == 11u || u->opcode == 12u || u->opcode == 0xFFFFu) &&
                                u->type_id < cur_mod_->types.size() &&
                                cur_mod_->types[u->type_id].kind == TypeKind::Pointer) {
                                if (u->value_id != 0u && rvis.insert(u->value_id).second) {
                                    rwork.push_back(u->value_id);
                                }
                                continue;
                            }
                            saw_any_root_use = true;
                            uint8_t db = 0xFFu;
                            uint16_t doff = 0u;
                            uint32_t rem = 0u;
                            bool matched_this = false;
                            if (u->kind == InstKind::Gep &&
                                (u->operands.size() == 2u || u->operands.size() == 3u) &&
                                u->operands[0] == rwork[ri] && u->value_id != 0u) {
                                uint32_t ct_id = u->aux_type_id;
                                if (ct_id == 0u) {
                                    if (const AirValueRef *op0 = cur_mod_->lookup_value(&fn, u->operands[0]);
                                        op0 && op0->type_id < cur_mod_->types.size() &&
                                        cur_mod_->types[op0->type_id].kind == TypeKind::Pointer) {
                                        ct_id = cur_mod_->types[op0->type_id].elem_type;
                                    }
                                }
                                uint32_t dyn_idx_vid = 0u;
                                if (u->operands.size() == 2u && ct_id != 0u &&
                                    cur_mod_->type_size_bytes(ct_id) == 1u) {
                                    dyn_idx_vid = u->operands[1];
                                } else if (u->operands.size() == 3u && ct_id < cur_mod_->types.size() &&
                                           cur_mod_->types[ct_id].kind == TypeKind::Array &&
                                           cur_mod_->type_size_bytes(cur_mod_->types[ct_id].elem_type) == 1u) {
                                    const AirConstant *c1 = cur_mod_->lookup_constant(&fn, u->operands[1]);
                                    if (c1 && (c1->kind == ValueKind::ConstNull ||
                                               (c1->kind == ValueKind::ConstInt && c1->int_val == 0))) {
                                        dyn_idx_vid = u->operands[2];
                                    }
                                }
                                if (dyn_idx_vid != 0u &&
                                    match_dyn_gep_index(dyn_idx_vid, db, doff, rem)) {
                                    if (!have_dyn) {
                                        have_dyn = true;
                                        dyn_buf = db;
                                        dyn_off = doff;
                                        matched_this = true;
                                    } else if (dyn_buf == db && dyn_off == doff) {
                                        matched_this = true;
                                    }
                                }
                            }
                            if (matched_this) {
                                cand_folded_geps.push_back({u->value_id, rem});
                            } else {
                                all_roots_dyn = false;
                            }
                        }
                    }
                }
                // If some root GEPs added spvDynamicOffsets and others did not (or disagreed),
                // refuse promotion so we never partially fold or clip a dynamic ring buffer!
                if (have_dyn && !all_roots_dyn) {
                    if (vlog) {
                        std::fprintf(stderr, "[NM-AIR-UBO-REJ] fn=%s v=%u as=%u reason=mixed_dyn(b%u+%u)\n",
                                     entry_.func_name.c_str(), inst.value_id, lt.addr_space,
                                     static_cast<unsigned>(dyn_buf), static_cast<unsigned>(dyn_off));
                    }
                    continue;
                }
                const bool fold_dyn = have_dyn && all_roots_dyn && saw_any_root_use;

                // Step 2: Walk ALL transitive uses to guarantee strictly read-only Gep/Cast/Load usage
                // and compute exact max_const_end when all load offsets are compile-time constants
                // (used by runtime to minimally stage 4B/8B-aligned Metal constant sub-allocations).
                bool ok = true;
                bool has_load = false;
                bool all_loads_const = true;
                bool all_loads_u8_scalar = true;
                bool all_loads_ge32 = true;
                uint64_t max_const_end = 0ULL;
                std::vector<const AirInst *> reached_loads;
                const char *rej_reason = "no_load";
                uint32_t rej_kind = 0u, rej_opc = 0u, rej_opsz = 0u;
                std::unordered_map<uint32_t, uint32_t> cand_folded_map;
                if (fold_dyn) {
                    for (const auto &[gvid, rvid] : cand_folded_geps) {
                        cand_folded_map[gvid] = rvid;
                    }
                }
                std::unordered_map<uint32_t, std::pair<bool, uint64_t>> off_map;
                off_map[inst.value_id] = {true, 0ULL};
                std::vector<uint32_t> worklist;
                std::unordered_set<uint32_t> visited;
                worklist.push_back(inst.value_id);
                visited.insert(inst.value_id);
                for (size_t wi = 0; wi < worklist.size() && ok; ++wi) {
                    const uint32_t vid = worklist[wi];
                    const auto cur_off = off_map[vid];
                    auto uit = uses.find(vid);
                    if (uit == uses.end()) continue;
                    for (const AirInst *u : uit->second) {
                        if (u->kind == InstKind::Gep) {
                            if (u->operands.empty() || u->operands[0] != vid) {
                                ok = false;
                                break;
                            }
                            if (u->value_id != 0u && visited.insert(u->value_id).second) {
                                std::pair<bool, uint64_t> next_off = {false, 0ULL};
                                auto fit = cand_folded_map.find(u->value_id);
                                if (fit != cand_folded_map.end()) {
                                    if (fit->second == 0u) {
                                        next_off = {true, 0ULL};
                                    } else if (const AirConstant *rc = cur_mod_->lookup_constant(&fn, fit->second);
                                               rc && rc->kind == ValueKind::ConstInt && rc->int_val >= 0) {
                                        next_off = {true, static_cast<uint64_t>(rc->int_val)};
                                    }
                                } else if (cur_off.first && u->operands.size() >= 2u) {
                                    uint32_t ct_id = u->aux_type_id;
                                    if (ct_id == 0u) {
                                        if (const AirValueRef *op0 = cur_mod_->lookup_value(&fn, u->operands[0]);
                                            op0 && op0->type_id < cur_mod_->types.size() &&
                                            cur_mod_->types[op0->type_id].kind == TypeKind::Pointer) {
                                            ct_id = cur_mod_->types[op0->type_id].elem_type;
                                        }
                                    }
                                    bool step_const = (ct_id != 0u);
                                    uint64_t step_bo = 0ULL;
                                    for (size_t gi = 1u; gi < u->operands.size() && step_const; ++gi) {
                                        const AirConstant *ic = cur_mod_->lookup_constant(&fn, u->operands[gi]);
                                        uint64_t iv = 0ULL;
                                        if (ic && ic->kind == ValueKind::ConstNull) {
                                            iv = 0ULL;
                                        } else if (ic && ic->kind == ValueKind::ConstInt && ic->int_val >= 0) {
                                            iv = static_cast<uint64_t>(ic->int_val);
                                        } else {
                                            step_const = false;
                                            break;
                                        }
                                        if (gi == 1u) {
                                            step_bo += iv * static_cast<uint64_t>(cur_mod_->type_size_bytes(ct_id));
                                        } else if (ct_id < cur_mod_->types.size()) {
                                            const AirType &ct = cur_mod_->types[ct_id];
                                            if (ct.kind == TypeKind::Struct) {
                                                step_bo += cur_mod_->struct_field_offset(ct_id, static_cast<uint32_t>(iv));
                                                if (iv < ct.fields.size()) ct_id = ct.fields[static_cast<size_t>(iv)];
                                                else step_const = false;
                                            } else if (ct.kind == TypeKind::Array) {
                                                const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                                                const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                                                const uint64_t str = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                                                step_bo += iv * str;
                                                ct_id = ct.elem_type;
                                            } else if (ct.kind == TypeKind::Vector) {
                                                step_bo += iv * static_cast<uint64_t>(cur_mod_->type_size_bytes(ct.elem_type));
                                                ct_id = ct.elem_type;
                                            } else {
                                                step_const = false;
                                            }
                                        } else {
                                            step_const = false;
                                        }
                                    }
                                    if (step_const) {
                                        next_off = {true, cur_off.second + step_bo};
                                    }
                                }
                                off_map[u->value_id] = next_off;
                                worklist.push_back(u->value_id);
                            }
                        } else if (u->kind == InstKind::Cast) {
                            if ((u->opcode != 11u && u->opcode != 12u && u->opcode != 0xFFFFu) ||
                                u->type_id >= cur_mod_->types.size() ||
                                cur_mod_->types[u->type_id].kind != TypeKind::Pointer) {
                                ok = false;
                                rej_reason = "bad_cast";
                                rej_kind = static_cast<uint32_t>(u->kind);
                                rej_opc = u->opcode;
                                rej_opsz = static_cast<uint32_t>(u->operands.size());
                                break;
                            }
                            if (u->value_id != 0u && visited.insert(u->value_id).second) {
                                off_map[u->value_id] = cur_off;
                                worklist.push_back(u->value_id);
                            }
                        } else if (u->kind == InstKind::Load) {
                            if (u->operands.empty() || u->operands[0] != vid) {
                                ok = false;
                                rej_reason = "bad_load";
                                break;
                            }
                            if (u->type_id < cur_mod_->types.size()) {
                                uint32_t lnc = 1, lbs = 32;
                                bool lfp = false;
                                const bool is_ptr_ld = (cur_mod_->types[u->type_id].kind == TypeKind::Pointer);
                                const bool got_vi = !is_ptr_ld && get_vec_info(u->type_id, lnc, lbs, lfp);
                                if (no_sub32 && got_vi && lbs < 32u) {
                                    ok = false;
                                    rej_reason = "sub32";
                                    break;
                                }
                                if (!got_vi || lfp || lnc != 1u || lbs != 8u) {
                                    all_loads_u8_scalar = false;
                                }
                                if (is_ptr_ld || !got_vi || lbs < 32u) {
                                    all_loads_ge32 = false;
                                }
                            } else {
                                all_loads_u8_scalar = false;
                                all_loads_ge32 = false;
                            }
                            if (cur_off.first) {
                                uint64_t lsz = cur_mod_->type_size_bytes(u->type_id);
                                if (lsz == 0ULL) lsz = 16ULL;
                                if (cur_off.second + lsz > max_const_end) {
                                    max_const_end = cur_off.second + lsz;
                                }
                            } else {
                                all_loads_const = false;
                            }
                            if (is_devwr_ro_as1) reached_loads.push_back(u);
                            has_load = true;
                        } else {
                            ok = false;
                            rej_reason = "bad_use";
                            rej_kind = static_cast<uint32_t>(u->kind);
                            rej_opc = u->opcode;
                            rej_opsz = static_cast<uint32_t>(u->operands.size());
                            break;
                        }
                    }
                }
                if (ok && has_load) {
                    uint8_t promote_ssbo_mode = 0u;
                    if (is_devwr_ro_as1) {
                        // Verify NO device write in `fn` can reach any reached load (same block
                        // earlier or via any CFG/loop path) and no write targets the same argbuf field.
                        uint64_t cbo = 0ULL;
                        bool cconst = false;
                        uint32_t croot = 0u;
                        trace_const_ptr_chain(fn, inst.operands[0], 0u, cbo, cconst, croot);
                        bool safe_ro = true;
                        const char *dw_why = "write_reaches_load";
                        for (const AirInst *ld : reached_loads) {
                            auto pit = inst_pos.find(ld);
                            if (pit == inst_pos.end()) { safe_ro = false; break; }
                            const uint32_t bL = pit->second.first;
                            const uint32_t iL = pit->second.second;
                            for (const auto &ws : dev_writes) {
                                if (cconst && ws.has_ab_src && ws.ab_root == croot && ws.ab_bo == cbo) {
                                    safe_ro = false;
                                    dw_why = "same_ab_slot";
                                    break;
                                }
                                if (ws.bb == bL) {
                                    if (ws.idx <= iL || ((cfg_reach_mask[ws.bb] >> bL) & 1ULL)) {
                                        safe_ro = false;
                                        break;
                                    }
                                } else if ((cfg_reach_mask[ws.bb] >> bL) & 1ULL) {
                                    safe_ro = false;
                                    break;
                                }
                            }
                            if (!safe_ro) break;
                        }
                        if (!safe_ro) {
                            if (vlog) {
                                std::fprintf(stderr, "[NM-AIR-UBO-REJ] fn=%s v=%u as=1 reason=devwr_%s\n",
                                             entry_.func_name.c_str(), inst.value_id, dw_why);
                            }
                            continue;
                        }
                        const bool fs_dyn_ubo_ok =
                            (!disable_as1_ubo_promote() && !disable_fs_dyn_as1_ubo() &&
                             entry_.stage == AirStage::Fragment && !all_loads_const &&
                             all_loads_ge32 && !fold_dyn);
                        const bool ubo_ok = (!disable_as1_ubo_promote() && all_loads_const &&
                                             max_const_end > 0ULL && max_const_end <= 65536ULL) ||
                                            fs_dyn_ubo_ok;
                        if (!ubo_ok) {
                            promote_ssbo_mode = fs_tp_saturated
                                                    ? 3u
                                                    : ((all_loads_u8_scalar && !disable_as1_u8_texbuf()) ? 2u : 1u);
                        }
                    } else if (is_ro_as1) {
                        const bool fs_dyn_ubo_ok =
                            (!disable_as1_ubo_promote() && !disable_fs_dyn_as1_ubo() &&
                             entry_.stage == AirStage::Fragment && !all_loads_const &&
                             all_loads_ge32 && !fold_dyn);
                        const bool ubo_ok = (!disable_as1_ubo_promote() && all_loads_const &&
                                             max_const_end > 0ULL && max_const_end <= 65536ULL) ||
                                            fs_dyn_ubo_ok;
                        if (!ubo_ok) {
                            if (!disable_as1_ssbo_promote()) {
                                // Strictly read-only dynamic-index device storage buffer:
                                // mode 3 = TP-saturated Fragment shader (>= 16 static tex ops, e.g.
                                //          DeferredIlluminationPS): hardware-bounds-checked u16_ssbo
                                //          SSBO routed via LSU (`ssbo_load`) instead of TP
                                //          (`ro_ssbo`) AND instead of raw unguarded 64-bit `global_load`!
                                // mode 2 = pure-i8 1D u8_buf buffer texture (single-insn txf_1d),
                                // mode 1 = general 1D u16_ssbo SSBO (ro_ssbo through 32 KiB/SP TP L1).
                                promote_ssbo_mode = fs_tp_saturated
                                                        ? 3u
                                                        : ((all_loads_u8_scalar && !disable_as1_u8_texbuf()) ? 2u : 1u);
                            } else {
                                if (vlog) {
                                    std::fprintf(stderr, "[NM-AIR-UBO-REJ] fn=%s v=%u as=1 dyn=%d reason=as1_nonconst(tex=%u,allc=%d,max=%llu)\n",
                                                 entry_.func_name.c_str(), inst.value_id, fold_dyn ? 1 : 0,
                                                 fn_tex_ops, all_loads_const ? 1 : 0,
                                                 static_cast<unsigned long long>(max_const_end));
                                }
                                continue;
                            }
                        }
                    }
                    PromotedArgbufDynInfo dinfo{};
                    dinfo.ssbo_mode = promote_ssbo_mode;
                    // For bindless SSBOs (ssbo_mode != 0) when Direct ST6 UBOs are active, avoid folding
                    // spvDynamicOffsets into the bindless descriptor VA so per-batch dynamic-offset
                    // updates stay purely in Direct ST6 UBO c[] without flushing bindless base!
                    const bool keep_fold_dyn =
                        fold_dyn && (promote_ssbo_mode == 0u || !can_use_direct_ubo() || allow_ssbo_dyn_fold());
                    if (keep_fold_dyn) {
                        dinfo.dyn_buf_idx = dyn_buf;
                        dinfo.dyn_byte_off = dyn_off;
                        for (const auto &[gvid, rvid] : cand_folded_geps) {
                            folded_argbuf_dyn_geps_[gvid] = rvid;
                        }
                    }
                    if (promote_ssbo_mode == 0u && all_loads_const && max_const_end > 0ULL && max_const_end <= 65536ULL) {
                        dinfo.max_bytes = static_cast<uint32_t>((max_const_end + 15ULL) & ~15ULL);
                    }
                    promotable_argbuf_tp_loads_[inst.value_id] = dinfo;
                } else if (vlog) {
                    std::fprintf(stderr, "[NM-AIR-UBO-REJ] fn=%s v=%u as=%u dyn=%d reason=%s(k=%u,op=%u,n=%u) has_ld=%d\n",
                                 entry_.func_name.c_str(), inst.value_id, lt.addr_space, fold_dyn ? 1 : 0,
                                 rej_reason, rej_kind, rej_opc, rej_opsz, has_load ? 1 : 0);
                }
            }
        }
        // When compact <16 bindless slot packing is enabled, reserve exact free <16 slots for
        // promoted ArgBuf samplers FIRST and promoted ArgBuf textures SECOND (deduplicated by
        // (argbuf_root, field_off)), so u8/ssbo loads visited earlier in IR order cannot evict
        // samplers/textures out of compact bindless immediate (<16, zero mova1!).
        if (is_entry && compact_slots_enabled_ && !promotable_argbuf_tp_loads_.empty()) {
            std::unordered_set<uint64_t> uniq_smp;
            std::unordered_set<uint64_t> uniq_tex;
            for (const auto &bb : fn.blocks) {
                for (const auto &inst : bb.insts) {
                    if (inst.kind != InstKind::Load || inst.operands.empty()) continue;
                    auto pit = promotable_argbuf_tp_loads_.find(inst.value_id);
                    if (pit == promotable_argbuf_tp_loads_.end()) continue;
                    const uint8_t m = pit->second.ssbo_mode;
                    if (m != 4u && m != 5u) continue;
                    uint64_t bo = 0ULL;
                    bool is_c = false;
                    uint32_t rvid = 0u;
                    trace_const_ptr_chain(fn, inst.operands[0], 0u, bo, is_c, rvid);
                    const uint64_t k = is_c
                        ? ((static_cast<uint64_t>(rvid) << 32) | (bo & 0xFFFFFFFFULL))
                        : (0x8000000000000000ULL | inst.value_id);
                    if (m == 5u) uniq_smp.insert(k);
                    else uniq_tex.insert(k);
                }
            }
            compact_sampler_reserve_mask_lo16_ = 0u;
            compact_tex_reserve_mask_lo16_ = 0u;
            uint32_t need_smp = static_cast<uint32_t>(uniq_smp.size());
            uint32_t need_tex = static_cast<uint32_t>(uniq_tex.size());
            for (uint32_t s = 0u; s < 16u && (need_smp > 0u || need_tex > 0u); ++s) {
                if (is_compact_slot_used(s)) continue;
                if (need_smp > 0u) {
                    compact_sampler_reserve_mask_lo16_ |= (1u << s);
                    --need_smp;
                } else if (need_tex > 0u) {
                    compact_tex_reserve_mask_lo16_ |= (1u << s);
                    --need_tex;
                }
            }
        }
    }

void AirToNirLowerer::remap_val_types(AirVal &v, const AirModule &dst_mod, uint32_t dst_tid) {
        if (dst_tid >= dst_mod.types.size()) {
            v.type_id = dst_tid;
            return;
        }
        const AirType &t = dst_mod.types[dst_tid];
        // Unwrap single-field wrapper struct (e.g. %struct.metal::texture2d{ opaque* } -> opaque*)
        if (v.is_agg && v.agg.size() == 1u && t.kind != TypeKind::Struct && t.kind != TypeKind::Array) {
            AirVal inner = std::move(v.agg[0]);
            v = std::move(inner);
        }
        // Wrap scalar/ptr into single-field wrapper struct (e.g. opaque* -> %struct.metal::texture2d{ opaque* })
        if (!v.is_agg && t.kind == TypeKind::Struct && t.fields.size() == 1u) {
            AirVal inner = std::move(v);
            remap_val_types(inner, dst_mod, t.fields[0]);
            v = AirVal{};
            v.is_agg = true;
            v.type_id = dst_tid;
            v.agg.push_back(std::move(inner));
            return;
        }
        v.type_id = dst_tid;
        if (v.is_ptr && t.kind == TypeKind::Pointer) {
            v.ptr.pointee_tid = t.elem_type;
        } else if (v.is_agg && t.kind == TypeKind::Struct) {
            for (size_t fi = 0; fi < v.agg.size() && fi < t.fields.size(); ++fi) {
                remap_val_types(v.agg[fi], dst_mod, t.fields[fi]);
            }
        } else if (v.is_agg && t.kind == TypeKind::Array) {
            for (auto &el : v.agg) {
                remap_val_types(el, dst_mod, t.elem_type);
            }
        }
    }

bool AirToNirLowerer::inline_call_target(const AirModule &target_mod, const AirFunction &target_fn, const std::vector<AirVal> &cargs, uint32_t caller_ret_tid, AirVal &out_ret, const std::unordered_map<uint32_t, GmAirFuncConstBinding> *callee_fcs) {
        if (inline_depth_ >= 16) {
            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "max helper inline depth exceeded: " + target_fn.name);
        }
        const AirModule *saved_mod = cur_mod_;
        const AirFunction *saved_fn = cur_fn_;
        const auto *saved_fcs = cur_func_constants_;
        cur_mod_ = &target_mod;
        if (callee_fcs) {
            cur_func_constants_ = callee_fcs;
        }

        // Enforce required function constants on cross-module linked targets (strict fail-closed policy)
        if (callee_fcs) {
            for (const auto &fc : target_mod.func_constants) {
                if (fc.required && cur_func_constants_->find(fc.index) == cur_func_constants_->end()) {
                    cur_mod_ = saved_mod;
                    cur_fn_ = saved_fn;
                    cur_func_constants_ = saved_fcs;
                    return fail(GM_AIR_ERR_MISSING_REQUIRED_FC,
                                "required Metal function constant missing in linked function '" + target_fn.name +
                                    "': index=" + std::to_string(fc.index) + " (" + fc.user_name + ")");
                }
            }
        }

        // Run any unexecuted air.static_init constructors in cross-module linked targets once.
        if (initialized_mods_.insert(&target_mod).second) {
            const bool saved_init = in_static_init_;
            in_static_init_ = true;
            for (const auto &sfn : target_mod.functions) {
                const bool is_ctor = (sfn.section == "air.static_init") || starts_with(sfn.name, "_GLOBAL__sub_I_");
                if (!sfn.is_declaration && is_ctor && sfn.arg_value_ids.empty()) {
                    std::unordered_map<uint32_t, AirVal> init_vals;
                    AirVal init_ret;
                    if (!lower_function(sfn, init_vals, false, init_ret)) {
                        in_static_init_ = saved_init;
                        cur_mod_ = saved_mod;
                        cur_fn_ = saved_fn;
                        cur_func_constants_ = saved_fcs;
                        return false;
                    }
                }
            }
            in_static_init_ = saved_init;
        }

        // If a stitch graph passed an aggregate struct where the callee ABI flattened struct fields,
        // unpack matching aggregates left-to-right ONLY when cargs.size() < target_fn.arg_value_ids.size().
        std::vector<AirVal> bound_args = cargs;
        if (bound_args.size() < target_fn.arg_value_ids.size()) {
            std::vector<AirVal> expanded;
            expanded.reserve(target_fn.arg_value_ids.size());
            size_t ti = 0;
            for (size_t ci = 0; ci < bound_args.size(); ++ci) {
                const AirVal &a = bound_args[ci];
                const size_t rem_c = bound_args.size() - ci;
                const size_t rem_t = (ti < target_fn.arg_value_ids.size()) ? (target_fn.arg_value_ids.size() - ti) : 0u;
                bool should_unpack = false;
                if (a.is_agg && a.agg.size() > 1u && rem_c < rem_t && ti < target_fn.arg_type_ids.size()) {
                    const uint32_t ttid = target_fn.arg_type_ids[ti];
                    const bool target_same_struct =
                        (ttid < target_mod.types.size() && target_mod.types[ttid].kind == TypeKind::Struct &&
                         target_mod.types[ttid].fields.size() == a.agg.size());
                    if (!target_same_struct) should_unpack = true;
                }
                if (should_unpack) {
                    for (const auto &ch : a.agg) {
                        expanded.push_back(ch);
                        ++ti;
                    }
                } else {
                    expanded.push_back(a);
                    ++ti;
                }
            }
            if (expanded.size() == target_fn.arg_value_ids.size()) {
                bound_args = std::move(expanded);
            }
        }

        std::unordered_map<uint32_t, AirVal> sub_vals;
        for (size_t i = 0; i < target_fn.arg_value_ids.size() && i < bound_args.size(); ++i) {
            AirVal av = bound_args[i];
            if (i < target_fn.arg_type_ids.size()) {
                remap_val_types(av, target_mod, target_fn.arg_type_ids[i]);
            }
            sub_vals[target_fn.arg_value_ids[i]] = std::move(av);
        }
        ++inline_depth_;
        AirVal sub_ret;
        const bool ok = lower_function(target_fn, sub_vals, false, sub_ret);
        --inline_depth_;
        cur_mod_ = saved_mod;
        cur_fn_ = saved_fn;
        cur_func_constants_ = saved_fcs;
        if (!ok) return false;
        if (saved_mod && caller_ret_tid < saved_mod->types.size()) {
            remap_val_types(sub_ret, *saved_mod, caller_ret_tid);
        }
        out_ret = std::move(sub_ret);
        return true;
    }

bool AirToNirLowerer::resolve_stitch_callee(const GmAirStitchGraphDef &graph, const std::string &raw_name, const AirModule *&out_mod, const AirFunction *&out_fn, const std::unordered_map<uint32_t, GmAirFuncConstBinding> *&out_fcs, const GmAirStitchGraphDef *&out_sub_graph) const {
        out_mod = nullptr;
        out_fn = nullptr;
        out_fcs = nullptr;
        out_sub_graph = nullptr;
        const std::string stripped = strip_vis_suffix(raw_name);
        if (auto it = graph.functions.find(stripped); it != graph.functions.end() && it->second.module) {
            out_mod = it->second.module.get();
            out_fn = out_mod->find_function_by_name(it->second.entry_name);
            out_fcs = &it->second.func_constants;
            return out_fn && !out_fn->is_declaration;
        }
        auto lit = opts_.linked_functions.find(raw_name);
        if (lit == opts_.linked_functions.end() && stripped != raw_name) {
            lit = opts_.linked_functions.find(stripped);
        }
        if (lit != opts_.linked_functions.end()) {
            if (lit->second.module) {
                out_mod = lit->second.module.get();
                out_fn = out_mod->find_function_by_name(lit->second.entry_name);
                out_fcs = &lit->second.func_constants;
                return out_fn && !out_fn->is_declaration;
            }
            if (!lit->second.stitched_symbol.empty()) {
                auto git = opts_.stitched_functions.find(lit->second.stitched_symbol);
                if (git != opts_.stitched_functions.end()) {
                    out_sub_graph = &git->second;
                    return true;
                }
            }
        }
        if (auto git = opts_.stitched_functions.find(stripped); git != opts_.stitched_functions.end()) {
            out_sub_graph = &git->second;
            return true;
        }
        if (cur_mod_) {
            if (const AirFunction *same = cur_mod_->find_function_by_name(stripped); same && !same->is_declaration) {
                out_mod = cur_mod_;
                out_fn = same;
                out_fcs = cur_func_constants_;
                return true;
            }
        }
        return false;
    }

bool AirToNirLowerer::inline_stitch_graph(const GmAirStitchGraphDef &graph, const std::vector<AirVal> &inputs, const AirModule *caller_mod, uint32_t caller_ret_tid, AirVal &out_ret, const AirModule **out_ret_mod, uint32_t *out_ret_tid) {
        if (inline_depth_ >= 16) {
            return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                        "max stitch graph inline depth exceeded: " + graph.symbol_name);
        }
        if (graph.nodes.empty() || graph.output_node_index >= graph.nodes.size()) {
            return fail(GM_AIR_ERR_INVALID_ARGUMENT,
                        "invalid stitch graph output_node_index: " + graph.symbol_name);
        }
        const size_t nnodes = graph.nodes.size();
        std::vector<uint8_t> state(nnodes, 0u); // 0=unvisited, 1=visiting, 2=done
        std::vector<AirVal> results(nnodes);
        std::vector<const AirModule *> res_mods(nnodes, nullptr);
        std::vector<uint32_t> res_tids(nnodes, 0u);

        std::function<bool(uint32_t)> eval_node = [&](uint32_t ni) -> bool {
            if (ni >= nnodes) {
                return fail(GM_AIR_ERR_INVALID_ARGUMENT, "stitch node index out of bounds");
            }
            if (state[ni] == 2u) return true;
            if (state[ni] == 1u) {
                return fail(GM_AIR_ERR_INVALID_ARGUMENT,
                            "cycle detected in MTLFunctionStitchingGraph: " + graph.symbol_name);
            }
            state[ni] = 1u;
            const GmAirStitchNodeDef &node = graph.nodes[ni];
            std::vector<AirVal> nargs;
            nargs.reserve(node.args.size());
            for (const GmAirStitchArgDef &sa : node.args) {
                if (sa.is_input) {
                    if (sa.index >= inputs.size()) {
                        return fail(GM_AIR_ERR_INVALID_ARGUMENT,
                                    "stitch input index " + std::to_string(sa.index) +
                                        " out of range in graph: " + graph.symbol_name);
                    }
                    nargs.push_back(inputs[sa.index]);
                } else {
                    if (!eval_node(sa.index)) return false;
                    nargs.push_back(results[sa.index]);
                }
            }
            const AirModule *cmod = nullptr;
            const AirFunction *cfn = nullptr;
            const std::unordered_map<uint32_t, GmAirFuncConstBinding> *cfcs = nullptr;
            const GmAirStitchGraphDef *csub = nullptr;
            if (!resolve_stitch_callee(graph, node.callee_name, cmod, cfn, cfcs, csub)) {
                return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                            "unresolved stitchable function '" + node.callee_name +
                                "' in stitched graph: " + graph.symbol_name);
            }
            AirVal rval;
            if (csub) {
                const AirModule *rm = nullptr;
                uint32_t rt = 0;
                ++inline_depth_;
                const bool ok = inline_stitch_graph(*csub, nargs, nullptr, 0u, rval, &rm, &rt);
                --inline_depth_;
                if (!ok) return false;
                res_mods[ni] = rm;
                res_tids[ni] = rt;
            } else {
                const uint32_t fn_ret_tid =
                    (cfn->func_type_id < cmod->types.size()) ? cmod->types[cfn->func_type_id].elem_type : 0u;
                // Keep return types in cmod's type space until the caller remaps them!
                const AirModule *saved_m = cur_mod_;
                cur_mod_ = cmod;
                const bool ok = inline_call_target(*cmod, *cfn, nargs, fn_ret_tid, rval, cfcs);
                cur_mod_ = saved_m;
                if (!ok) return false;
                res_mods[ni] = cmod;
                res_tids[ni] = fn_ret_tid;
            }
            results[ni] = std::move(rval);
            state[ni] = 2u;
            return true;
        };

        if (!eval_node(graph.output_node_index)) return false;
        AirVal final_ret = std::move(results[graph.output_node_index]);
        if (caller_mod && caller_ret_tid < caller_mod->types.size()) {
            remap_val_types(final_ret, *caller_mod, caller_ret_tid);
        }
        if (out_ret_mod) *out_ret_mod = res_mods[graph.output_node_index];
        if (out_ret_tid) *out_ret_tid = res_tids[graph.output_node_index];
        out_ret = std::move(final_ret);
        return true;
    }

GmAirNirOutput AirToNirLowerer::run_standalone_stitch() {
        GmAirNirOutput out;
        auto git = opts_.stitched_functions.find(opts_.standalone_stitch_symbol);
        if (git == opts_.stitched_functions.end()) {
            out.status = GM_AIR_ERR_FUNCTION_NOT_FOUND;
            out.error_detail = "standalone stitched function not found: " + opts_.standalone_stitch_symbol;
            return out;
        }
        const GmAirStitchGraphDef &root_graph = git->second;

        mesa_shader_stage stage = MESA_SHADER_COMPUTE;
        if (entry_.stage == AirStage::Vertex) stage = MESA_SHADER_VERTEX;
        else if (entry_.stage == AirStage::Fragment) stage = MESA_SHADER_FRAGMENT;

        if (!compiler_opts_.nir_options) {
            out.status = GM_AIR_ERR_INVALID_ARGUMENT;
            out.error_detail = "compiler_opts.nir_options must be populated via ac_nir_set_options()";
            return out;
        }
        b_ = nir_builder_init_simple_shader(stage, compiler_opts_.nir_options,
                                            "%s", root_graph.symbol_name.c_str());
        b_.shader->info.internal = false;
        b_.shader->info.use_legacy_math_rules = false;
        b_.shader->info.num_ubos = 0;
        b_.shader->info.num_ssbos = 0;
        b_.shader->info.shared_size = 0;
        if (stage == MESA_SHADER_FRAGMENT) {
            b_.shader->info.fs.early_fragment_tests = entry_.early_fragment_tests;
        }
        if (stage == MESA_SHADER_COMPUTE) {
            const bool has_fixed_ls =
                (opts_.local_size_override[0] || opts_.local_size_override[1] || opts_.local_size_override[2]);
            if (has_fixed_ls) {
                for (int i = 0; i < 3; ++i) {
                    const uint32_t ls = opts_.local_size_override[i] ? opts_.local_size_override[i] : 1u;
                    b_.shader->info.workgroup_size[i] = static_cast<uint16_t>(ls);
                    meta_.local_size[i] = ls;
                }
                b_.shader->info.workgroup_size_variable = false;
            } else {
                for (int i = 0; i < 3; ++i) {
                    b_.shader->info.workgroup_size[i] = 0;
                    meta_.local_size[i] = 0;
                }
                b_.shader->info.workgroup_size_variable = true;
            }
        }
        meta_.uses_bindless = opts_.bindless;

        // Discover graph inputs by walking reachable nodes from output_node_index.
        struct InputSpec {
            bool seen = false;
            const AirModule *mod = nullptr;
            const AirFunction *fn = nullptr;
            uint32_t param_pos = 0;
            uint32_t tid = 0;
            AirArgMeta meta;
        };
        std::map<uint32_t, InputSpec> input_specs;
        uint32_t max_input_idx = 0;
        bool has_any_input = false;
        std::function<bool(const GmAirStitchGraphDef &, uint32_t, const std::vector<int32_t> &, int)> scan_graph;
        scan_graph = [&](const GmAirStitchGraphDef &g, uint32_t start_ni,
                         const std::vector<int32_t> &input_remap, int depth) -> bool {
            if (depth > 16) return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "max nested stitch scan depth exceeded");
            std::unordered_set<uint32_t> vis_nodes;
            std::function<bool(uint32_t)> walk = [&](uint32_t ni) -> bool {
                if (ni >= g.nodes.size()) return false;
                if (!vis_nodes.insert(ni).second) return true;
                const GmAirStitchNodeDef &node = g.nodes[ni];
                const AirModule *cmod = nullptr;
                const AirFunction *cfn = nullptr;
                const std::unordered_map<uint32_t, GmAirFuncConstBinding> *cfcs = nullptr;
                const GmAirStitchGraphDef *csub = nullptr;
                if (!resolve_stitch_callee(g, node.callee_name, cmod, cfn, cfcs, csub)) {
                    return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                "unresolved stitchable function '" + node.callee_name +
                                    "' in standalone stitched graph: " + g.symbol_name);
                }
                std::vector<int32_t> child_remap;
                if (csub) child_remap.resize(node.args.size(), -1);
                for (size_t ai = 0; ai < node.args.size(); ++ai) {
                    const GmAirStitchArgDef &sa = node.args[ai];
                    if (!sa.is_input) {
                        if (!walk(sa.index)) return false;
                        continue;
                    }
                    int32_t root_in = -1;
                    if (depth == 0) {
                        root_in = static_cast<int32_t>(sa.index);
                        has_any_input = true;
                        max_input_idx = std::max(max_input_idx, sa.index);
                    } else if (sa.index < input_remap.size()) {
                        root_in = input_remap[sa.index];
                    }
                    if (csub) {
                        child_remap[ai] = root_in;
                    } else if (root_in >= 0 && cmod && cfn && ai < cfn->arg_type_ids.size()) {
                        auto &sp = input_specs[static_cast<uint32_t>(root_in)];
                        if (!sp.seen) {
                            sp.seen = true;
                            sp.mod = cmod;
                            sp.fn = cfn;
                            sp.param_pos = static_cast<uint32_t>(ai);
                            sp.tid = cfn->arg_type_ids[ai];
                            for (const auto &ep : cmod->entries) {
                                if (ep.func_name == cfn->name) {
                                    for (const auto &inm : ep.inputs) {
                                        if (inm.arg_index == ai) {
                                            sp.meta = inm;
                                            break;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
                if (csub) {
                    if (!scan_graph(*csub, csub->output_node_index, child_remap, depth + 1)) return false;
                }
                return true;
            };
            return walk(start_ni);
        };
        if (!scan_graph(root_graph, root_graph.output_node_index, {}, 0)) {
            ralloc_free(b_.shader);
            out.status = status_;
            out.error_detail = err_;
            return out;
        }

        const uint32_t num_inputs = has_any_input ? (max_input_idx + 1u) : 0u;
        std::vector<AirVal> graph_inputs(num_inputs);
        uint32_t next_buf = 0, next_tex = 0, next_samp = 0, next_frag_var = 0, next_vert_attr = 0;
        std::unordered_set<uint32_t> explicit_frag_vars;
        for (uint32_t k = 0; k < num_inputs; ++k) {
            auto it = input_specs.find(k);
            if (it == input_specs.end() || !it->second.seen || !it->second.mod) continue;
            const auto &sp = it->second;
            cur_mod_ = sp.mod;
            AirArgMeta am = sp.meta;
            am.arg_index = k;
            uint32_t bind_tid = sp.tid;
            if (am.kind == AirArgKind::Unknown && bind_tid < cur_mod_->types.size()) {
                uint32_t check_tid = bind_tid;
                if (cur_mod_->types[check_tid].kind == TypeKind::Struct &&
                    cur_mod_->types[check_tid].fields.size() == 1u) {
                    check_tid = cur_mod_->types[check_tid].fields[0];
                }
                const AirType &t = cur_mod_->types[check_tid];
                if (t.kind == TypeKind::Pointer) {
                    const std::string opq =
                        (t.elem_type < cur_mod_->types.size() && cur_mod_->types[t.elem_type].kind == TypeKind::Opaque)
                            ? cur_mod_->types[t.elem_type].name
                            : std::string();
                    if (opq.find("texture") != std::string::npos || opq.find("depth") != std::string::npos) {
                        am.kind = AirArgKind::Texture;
                        am.location_index = next_tex++;
                        am.has_location_index = true;
                        am.access = 1u;
                        am.tex_depth = (opq.find("depth") != std::string::npos);
                        am.tex_array = (opq.find("array") != std::string::npos);
                        if (opq.find("buffer") != std::string::npos) am.tex_dim = 5;
                        else if (opq.find("2d_ms") != std::string::npos) am.tex_dim = 6;
                        else if (opq.find("cube") != std::string::npos) am.tex_dim = 4;
                        else if (opq.find("3d") != std::string::npos) am.tex_dim = 3;
                        else if (opq.find("1d") != std::string::npos) am.tex_dim = 1;
                        else am.tex_dim = 2;
                        bind_tid = check_tid;
                    } else if (opq.find("sampler") != std::string::npos) {
                        am.kind = AirArgKind::Sampler;
                        am.location_index = next_samp++;
                        am.has_location_index = true;
                        bind_tid = check_tid;
                    } else {
                        am.kind = AirArgKind::Buffer;
                        am.location_index = next_buf++;
                        am.has_location_index = true;
                        am.address_space = t.addr_space ? t.addr_space : 1u;
                        am.access = (am.address_space == 2u) ? 1u : 3u;
                        bind_tid = check_tid;
                    }
                } else if (entry_.stage == AirStage::Vertex) {
                    am.kind = AirArgKind::VertexInput;
                    am.location_index = next_vert_attr++;
                    am.has_location_index = true;
                } else if (entry_.stage == AirStage::Fragment) {
                    if (am.arg_name == "position" && t.kind == TypeKind::Vector && t.count == 4) {
                        am.kind = AirArgKind::Position;
                    } else {
                        am.kind = AirArgKind::FragmentInput;
                        am.location_index = next_frag_var;
                        am.has_location_index = true;
                        explicit_frag_vars.insert(next_frag_var++);
                    }
                } else {
                    am.kind = AirArgKind::ThreadPosInGrid;
                }
            }
            if (!bind_single_entry_arg(am, bind_tid, explicit_frag_vars, next_frag_var, next_vert_attr, graph_inputs[k])) {
                ralloc_free(b_.shader);
                out.status = status_;
                out.error_detail = err_;
                return out;
            }
        }

        AirVal ret_val;
        const AirModule *ret_mod = nullptr;
        uint32_t ret_tid = 0;
        if (!inline_stitch_graph(root_graph, graph_inputs, nullptr, 0u, ret_val, &ret_mod, &ret_tid)) {
            ralloc_free(b_.shader);
            out.status = status_;
            out.error_detail = err_;
            return out;
        }

        if (entry_.stage != AirStage::Compute && ret_mod) {
            cur_mod_ = ret_mod;
            std::vector<AirOutputMeta> out_list;
            const std::string out_cname = root_graph.nodes[root_graph.output_node_index].callee_name;
            for (const auto &ep : ret_mod->entries) {
                if (ep.func_name == out_cname && !ep.outputs.empty() &&
                    ep.stage != AirStage::Visible) {
                    out_list = ep.outputs;
                    break;
                }
            }
            if (out_list.empty()) {
                AirOutputMeta om{};
                om.struct_elem_index = 0;
                if (entry_.stage == AirStage::Fragment) {
                    om.kind = AirOutputKind::RenderTarget;
                    om.rt_index = 0;
                } else if (entry_.stage == AirStage::Vertex) {
                    om.kind = AirOutputKind::Position;
                }
                out_list.push_back(om);
            }
            if (!emit_stage_outputs_list(out_list, ret_val)) {
                ralloc_free(b_.shader);
                out.status = status_;
                out.error_detail = err_;
                return out;
            }
        }

        if (status_ != GM_AIR_OK || !finalize_dynamic_threadgroup_layout()) {
            ralloc_free(b_.shader);
            out.status = (status_ != GM_AIR_OK) ? status_ : GM_AIR_ERR_NIR_LOWERING_FAILED;
            out.error_detail = err_;
            return out;
        }
        out.status = GM_AIR_OK;
        out.nir = b_.shader;
        out.meta = std::move(meta_);
        return out;
    }

} // namespace detail

GmAirNirOutput lower_air_to_nir(const GmAirCompilerOptions &compiler_opts,
                                const AirModule &mod,
                                const AirEntryPointMeta &entry,
                                const GmAirLoweringOptions &opts) {
    detail::AirToNirLowerer lowerer(compiler_opts, mod, entry, opts);
    return lowerer.run();
}

#else

GmAirNirOutput lower_air_to_nir(const GmAirCompilerOptions &,
                                const AirModule &,
                                const AirEntryPointMeta &,
                                const GmAirLoweringOptions &) {
    GmAirNirOutput out;
    out.status = GM_AIR_ERR_BACKEND_UNAVAILABLE;
    out.error_detail = "UNSUPPORTED(backend: built without Mesa NIR headers)";
    return out;
}

#endif // GM_AIR_HAS_MESA
} // namespace gm::air
