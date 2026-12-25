// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

bool AirToNirLowerer::lower_texture_call(const std::string &name, const AirInst &inst, const std::vector<AirVal> &args, AirVal &out) {
        if (args.empty() || !args[0].is_ptr) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing texture handle operand");
        }

        const AirType *result = inst.type_id < cur_mod_->types.size() ? &cur_mod_->types[inst.type_id] : nullptr;
        const bool aggregate = result && result->kind == TypeKind::Struct;
        if (aggregate) {
            if (result->fields.size() != 2 || result->fields[0] >= cur_mod_->types.size() ||
                result->fields[1] >= cur_mod_->types.size())
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid texture result");
            const AirType &status = cur_mod_->types[result->fields[1]];
            if (status.kind != TypeKind::Integer || status.bit_width != 8)
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " expected i8 texture feedback");
        }
        auto null_result = [&]() {
            out = make_zero_val(inst.type_id);
            if (aggregate) out.agg[1].ssa = nir_imm_intN_t(&b_, 1, 8);
            return true;
        };

        // Recursively handle dynamic PtrKind::Selected texture/sampler pointers (from Select or
        // multi-base pointer PHI) instead of silently collapsing to sel_true!
        if (args[0].ptr.kind == PtrKind::PredicatedOff ||
            (args[0].ptr.kind == PtrKind::Texture && args[0].ptr.is_null_tex && !args[0].ptr.null_tex_cond))
            return null_result();
        auto is_valid_tex_or_smp = [](const PointerRef &p) -> bool {
            if (p.kind == PtrKind::Invalid || p.kind == PtrKind::PredicatedOff) return false;
            if (p.kind == PtrKind::Texture && p.is_null_tex) return false;
            return true;
        };
        auto dispatch_selected_arg = [&](size_t arg_idx, bool &handled) -> bool {
            handled = false;
            if (arg_idx >= args.size() || !args[arg_idx].is_ptr) return true;
            const PointerRef &sp = args[arg_idx].ptr;
            if (sp.kind != PtrKind::Selected || !sp.sel_true || !sp.sel_false) return true;
            handled = true;
            bool bv = false;
            if (sp.sel_cond && eval_const_bool(sp.sel_cond, bv)) {
                std::vector<AirVal> next_args = args;
                next_args[arg_idx].ptr = bv ? *sp.sel_true : *sp.sel_false;
                return lower_texture_call(name, inst, next_args, out);
            }
            const bool t_valid = is_valid_tex_or_smp(*sp.sel_true);
            const bool f_valid = is_valid_tex_or_smp(*sp.sel_false);
            if (t_valid && !f_valid) {
                std::vector<AirVal> next_args = args;
                next_args[arg_idx].ptr = *sp.sel_true;
                return lower_texture_call(name, inst, next_args, out);
            }
            if (!t_valid && f_valid) {
                std::vector<AirVal> next_args = args;
                next_args[arg_idx].ptr = *sp.sel_false;
                return lower_texture_call(name, inst, next_args, out);
            }
            if (!sp.sel_cond) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            name + " selected texture/sampler missing dynamic condition");
            }
            const bool is_void_op = starts_with(name, "air.write_texture_");
            nir_variable *res_var0 = nullptr;
            nir_variable *res_var1 = nullptr;
            if (!is_void_op) {
                if (aggregate) {
                    res_var0 = create_temp_var(glsl_type_for(cur_mod_->types[inst.type_id].fields[0]), "sel_tex0");
                    res_var1 = create_temp_var(glsl_type_for(cur_mod_->types[inst.type_id].fields[1]), "sel_tex1");
                } else {
                    res_var0 = create_temp_var(glsl_type_for(inst.type_id), "sel_tex");
                }
            }
            std::vector<AirVal> args_t = args;
            std::vector<AirVal> args_f = args;
            args_t[arg_idx].ptr = *sp.sel_true;
            args_f[arg_idx].ptr = *sp.sel_false;

            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, sp.sel_cond);
            AirVal tv;
            bool ok = lower_texture_call(name, inst, args_t, tv);
            if (ok && !is_void_op) {
                if (aggregate && tv.is_agg && tv.agg.size() >= 2) {
                    if (tv.agg[0].ssa) nir_store_var(&b_, res_var0, tv.agg[0].ssa, (1u << tv.agg[0].ssa->num_components) - 1u);
                    if (tv.agg[1].ssa) nir_store_var(&b_, res_var1, tv.agg[1].ssa, (1u << tv.agg[1].ssa->num_components) - 1u);
                } else if (res_var0 && tv.ssa) {
                    nir_store_var(&b_, res_var0, tv.ssa, (1u << tv.ssa->num_components) - 1u);
                }
            }
            nir_push_else(&b_, nif);
            AirVal fv;
            if (ok) ok = lower_texture_call(name, inst, args_f, fv);
            if (ok && !is_void_op) {
                if (aggregate && fv.is_agg && fv.agg.size() >= 2) {
                    if (fv.agg[0].ssa) nir_store_var(&b_, res_var0, fv.agg[0].ssa, (1u << fv.agg[0].ssa->num_components) - 1u);
                    if (fv.agg[1].ssa) nir_store_var(&b_, res_var1, fv.agg[1].ssa, (1u << fv.agg[1].ssa->num_components) - 1u);
                } else if (res_var0 && fv.ssa) {
                    nir_store_var(&b_, res_var0, fv.ssa, (1u << fv.ssa->num_components) - 1u);
                }
            }
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            if (!ok) return false;
            out.type_id = inst.type_id;
            if (!is_void_op) {
                if (aggregate) {
                    out.is_agg = true;
                    AirVal cval; cval.type_id = cur_mod_->types[inst.type_id].fields[0]; cval.ssa = nir_load_var(&b_, res_var0);
                    AirVal rval; rval.type_id = cur_mod_->types[inst.type_id].fields[1]; rval.ssa = nir_load_var(&b_, res_var1);
                    out.agg = {cval, rval};
                } else {
                    out.ssa = nir_load_var(&b_, res_var0);
                }
            }
            return true;
        };

        // null pointer check: If texture pointer carries a dynamic null condition (e.g. 3-way PHI (T0, T1, null)),
        // guard the entire texture operation BEFORE dispatching into Selected leaves so null never samples T0!
        if (args[0].ptr.null_tex_cond) {
            nir_def *ncond = args[0].ptr.null_tex_cond;
            bool const_null = false;
            const bool is_void_op = starts_with(name, "air.write_texture_");
            if (eval_const_bool(ncond, const_null)) {
                if (const_null) return null_result();
                std::vector<AirVal> next_args = args;
                next_args[0].ptr.null_tex_cond = nullptr;
                next_args[0].ptr.is_null_tex = false;
                return lower_texture_call(name, inst, next_args, out);
            }
            nir_variable *res_var0 = nullptr;
            nir_variable *res_var1 = nullptr;
            if (!is_void_op) {
                if (aggregate) {
                    const uint32_t f0 = cur_mod_->types[inst.type_id].fields[0];
                    const uint32_t f1 = cur_mod_->types[inst.type_id].fields[1];
                    res_var0 = create_temp_var(glsl_type_for(f0), "ntex0");
                    res_var1 = create_temp_var(glsl_type_for(f1), "ntex1");
                    AirVal z0 = make_zero_val(f0);
                    if (z0.ssa) nir_store_var(&b_, res_var0, z0.ssa, (1u << z0.ssa->num_components) - 1u);
                    nir_store_var(&b_, res_var1, nir_imm_intN_t(&b_, 1, 8), 1u);
                } else {
                    res_var0 = create_temp_var(glsl_type_for(inst.type_id), "ntex");
                    AirVal z0 = make_zero_val(inst.type_id);
                    if (z0.ssa) nir_store_var(&b_, res_var0, z0.ssa, (1u << z0.ssa->num_components) - 1u);
                }
            }
            std::vector<AirVal> next_args = args;
            next_args[0].ptr.null_tex_cond = nullptr;
            next_args[0].ptr.is_null_tex = false;
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, nir_inot(&b_, ncond));
            AirVal nv;
            const bool ok = lower_texture_call(name, inst, next_args, nv);
            if (ok && !is_void_op) {
                if (aggregate && nv.is_agg && nv.agg.size() >= 2) {
                    if (nv.agg[0].ssa) nir_store_var(&b_, res_var0, nv.agg[0].ssa, (1u << nv.agg[0].ssa->num_components) - 1u);
                    if (nv.agg[1].ssa) nir_store_var(&b_, res_var1, nv.agg[1].ssa, (1u << nv.agg[1].ssa->num_components) - 1u);
                } else if (res_var0 && nv.ssa) {
                    nir_store_var(&b_, res_var0, nv.ssa, (1u << nv.ssa->num_components) - 1u);
                }
            }
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            if (!ok) return false;
            out.type_id = inst.type_id;
            if (!is_void_op) {
                if (aggregate) {
                    out.is_agg = true;
                    AirVal cval; cval.type_id = cur_mod_->types[inst.type_id].fields[0]; cval.ssa = nir_load_var(&b_, res_var0);
                    AirVal rval; rval.type_id = cur_mod_->types[inst.type_id].fields[1]; rval.ssa = nir_load_var(&b_, res_var1);
                    out.agg = {cval, rval};
                } else {
                    out.ssa = nir_load_var(&b_, res_var0);
                }
            }
            return true;
        }

        bool handled_sel = false;
        if (!dispatch_selected_arg(0u, handled_sel)) return false;
        if (handled_sel) return true;
        const bool uses_sampler_arg = starts_with(name, "air.sample_texture_") ||
                                      starts_with(name, "air.sample_depth_") ||
                                      starts_with(name, "air.sample_compare_") ||
                                      starts_with(name, "air.gather_") ||
                                      starts_with(name, "air.calculate_clamped_lod_") ||
                                      starts_with(name, "air.calculate_unclamped_lod_");
        if (uses_sampler_arg) {
            if (!dispatch_selected_arg(1u, handled_sel)) return false;
            if (handled_sel) return true;
        }

        const PointerRef &tex_ptr = args[0].ptr;
        uint32_t eff_tex_dim = tex_ptr.tex_dim;
        bool is_array = tex_ptr.tex_array;
        if (tex_ptr.kind == PtrKind::GlobalAddr || tex_ptr.is_promoted_tp_argbuf) {
            parse_tex_dim_from_intrinsic(name, eff_tex_dim, is_array);
        }
        const enum glsl_sampler_dim dim = tex_dim_to_glsl(eff_tex_dim);
        const bool is_depth = tex_ptr.tex_depth || contains(name, "depth_");
        const uint32_t ccomps = tex_coord_comps(eff_tex_dim, is_array);

        // Ordinary AIR reads also return {color, i8}. Only request TFE if a user
        // can observe the status byte. Passing the entire aggregate counts as a use.
        bool feedback = aggregate;
        if (aggregate && cur_fn_) {
            auto [it, inserted] = texture_feedback_uses_.try_emplace(cur_fn_);
            if (inserted) {
                auto mark = [&](uint32_t id) {
                    const AirInst *def = cur_fn_->get_inst(id);
                    if (def && def->kind == InstKind::Call && def->type_id < cur_mod_->types.size() &&
                        cur_mod_->types[def->type_id].kind == TypeKind::Struct)
                        it->second.insert(id);
                };
                for (const auto &block : cur_fn_->blocks) {
                    for (const auto &use : block.insts) {
                        if (use.kind == InstKind::ExtractValue && !use.indices.empty() && use.indices[0] == 0)
                            continue;
                        for (uint32_t id : use.operands) mark(id);
                        for (const auto &incoming : use.phi) mark(incoming.val_id);
                    }
                }
            }
            feedback = it->second.count(inst.value_id) != 0;
        }

        const uint32_t color_tid = aggregate ? result->fields[0] : inst.type_id;
        uint32_t dnc = 4, dbs = 32;
        bool dfp = true;
        const bool valid_color = get_vec_info(color_tid, dnc, dbs, dfp);
        if (feedback && (!valid_color || dnc > 4 || (dbs != 32 && dbs != 16 && (dfp || dbs != 8))))
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " unsupported sparse texel type");
        // The extra GFX12 status component is one DWORD even for half texels.
        const uint32_t bits = feedback ? 32 : dbs;
        const auto dest_alu = static_cast<nir_alu_type>(
            (dfp ? nir_type_float : contains(name, ".s.") ? nir_type_int : nir_type_uint) | bits);
        auto emit_result = [&](nir_tex_instr *tex) {
            tex->is_sparse = feedback;
            tex->dest_type = dest_alu;
            nir_def_init(&tex->instr, &tex->def, nir_tex_instr_dest_size(tex), bits);
            nir_builder_instr_insert(&b_, &tex->instr);
            return &tex->def;
        };
        auto unpack_result = [&](nir_def *raw) {
            nir_def *data = feedback ? nir_trim_vector(&b_, raw, raw->num_components - 1) : raw;
            nir_def *color = resize_vec(data, dnc);
            if (bits != dbs)
                color = dfp ? nir_f2f16(&b_, color) : nir_u2uN(&b_, color, dbs);
            out.type_id = inst.type_id;
            if (!aggregate) {
                out.ssa = color;
                return true;
            }
            AirVal cval, rval;
            cval.type_id = color_tid;
            cval.ssa = color;
            rval.type_id = result->fields[1];
            // AIR tests (status & 1) == 0. AMD reports zero for resident texels.
            rval.ssa = feedback
                ? nir_b2i8(&b_, nir_ine_imm(&b_, nir_channel(&b_, raw, raw->num_components - 1), 0))
                : nir_undef(&b_, 1, 8);
            out.is_agg = true;
            out.agg = {cval, rval};
            return true;
        };

        // 1. Write texture -> image_store / bindless_image_store
        if (starts_with(name, "air.write_texture_")) {
            if (args.size() < 3 || !args[1].ssa || !args[2].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " malformed write args");
            }
            // Metal write_texture args:
            //   non-MS    : (tex, coord[, array_idx], color[, lod])
            //   cube      : (tex, coord_2d, face, color[, lod])
            //   cube_array: (tex, coord_2d, face, array_idx, color[, lod])
            //   2d_ms     : (tex, coord[, array_idx], color, sample_idx)
            const bool is_ms_write = (dim == GLSL_SAMPLER_DIM_MS) || contains(name, "2d_ms");
            const bool is_cube_write = (dim == GLSL_SAMPLER_DIM_CUBE);
            nir_def *coord = args[1].ssa;
            nir_def *color = nullptr;
            nir_def *lod = nir_imm_int(&b_, 0);
            nir_def *sample_idx = nir_imm_int(&b_, 0);
            size_t color_arg_idx = 2u;
            if (is_cube_write && is_array && args.size() >= 5 &&
                args[2].ssa && args[3].ssa && args[4].ssa && args[2].ssa->num_components == 1) {
                nir_def *cx = as_u32(nir_channel(&b_, coord, 0));
                nir_def *cy = as_u32(coord->num_components > 1 ? nir_channel(&b_, coord, 1) : nir_imm_int(&b_, 0));
                nir_def *face = as_u32(args[2].ssa);
                nir_def *slice = as_u32(args[3].ssa);
                nir_def *layer = nir_iadd(&b_, face, nir_imul_imm(&b_, slice, 6));
                nir_def *lanes[4] = {cx, cy, layer, nir_imm_int(&b_, 0)};
                coord = nir_vec(&b_, lanes, 4);
                color_arg_idx = 4u;
                color = args[4].ssa;
                if (args.size() >= 6 && args[5].ssa) lod = as_u32(args[5].ssa);
            } else if (is_cube_write && !is_array && args.size() >= 4 &&
                       args[2].ssa && args[3].ssa && args[2].ssa->num_components == 1) {
                nir_def *cx = as_u32(nir_channel(&b_, coord, 0));
                nir_def *cy = as_u32(coord->num_components > 1 ? nir_channel(&b_, coord, 1) : nir_imm_int(&b_, 0));
                nir_def *face = as_u32(args[2].ssa);
                nir_def *lanes[4] = {cx, cy, face, nir_imm_int(&b_, 0)};
                coord = nir_vec(&b_, lanes, 4);
                color_arg_idx = 3u;
                color = args[3].ssa;
                if (args.size() >= 5 && args[4].ssa) lod = as_u32(args[4].ssa);
            } else if (is_array && args.size() >= 4 && args[2].ssa && args[3].ssa) {
                nir_def *lanes[4];
                for (uint32_t i = 0; i < ccomps - 1; ++i) {
                    lanes[i] = as_u32(nir_channel(&b_, coord, std::min<uint32_t>(i, coord->num_components - 1u)));
                }
                lanes[ccomps - 1] = as_u32(args[2].ssa);
                coord = nir_vec(&b_, lanes, ccomps);
                color_arg_idx = 3u;
                color = args[3].ssa;
                if (args.size() >= 5 && args[4].ssa) {
                    if (is_ms_write) sample_idx = as_u32(args[4].ssa);
                    else lod = as_u32(args[4].ssa);
                }
            } else {
                coord = resize_vec(as_u32(coord), 4);
                color_arg_idx = 2u;
                color = args[2].ssa;
                if (args.size() >= 4 && args[3].ssa) {
                    if (is_ms_write) sample_idx = as_u32(args[3].ssa);
                    else lod = as_u32(args[3].ssa);
                }
            }
            if (coord->num_components < 4) coord = resize_vec(coord, 4);
            if (color->num_components < 4) color = resize_vec(color, 4);
            if (lod->num_components != 1) lod = nir_channel(&b_, lod, 0);
            if (sample_idx->num_components != 1) sample_idx = nir_channel(&b_, sample_idx, 0);

            nir_alu_type store_src_type = nir_alu_type_for(args[color_arg_idx].type_id);
            if (!is_fp_type(args[color_arg_idx].type_id) && contains(name, ".s.")) {
                store_src_type = static_cast<nir_alu_type>(nir_type_int | color->bit_size);
            }
            const enum glsl_sampler_dim store_dim =
                (opts_.single_sample && (is_ms_write || dim == GLSL_SAMPLER_DIM_MS))
                    ? GLSL_SAMPLER_DIM_2D
                    : dim;
            nir_def *eff_sample_idx =
                (opts_.single_sample && (is_ms_write || dim == GLSL_SAMPLER_DIM_MS))
                    ? nir_imm_int(&b_, 0)
                    : sample_idx;
            if (opts_.bindless) {
                nir_def *h = make_tex_bindless_handle(tex_ptr);
                struct _nir_bindless_image_store_indices idx{};
                idx.image_dim = store_dim;
                idx.image_array = is_array;
                idx.format = PIPE_FORMAT_NONE;
                idx.access = ACCESS_COHERENT;
                idx.src_type = store_src_type;
                _nir_build_bindless_image_store(&b_, h, coord, eff_sample_idx, color, lod, idx);
            } else {
                struct _nir_image_store_indices idx{};
                idx.image_dim = store_dim;
                idx.image_array = is_array;
                idx.format = PIPE_FORMAT_NONE;
                idx.access = ACCESS_COHERENT;
                idx.src_type = store_src_type;
                _nir_build_image_store(&b_, nir_imm_int(&b_, static_cast<int>(tex_ptr.metal_index)),
                                       coord, eff_sample_idx, color, lod, idx);
            }
            return true;
        }

        // 1b. Texture atomics: air.atomic_fetch_<op>_explicit_texture_* / air.atomic_exchange_explicit_texture_*
        if (starts_with(name, "air.atomic_fetch_") || starts_with(name, "air.atomic_exchange_explicit_texture_") ||
            starts_with(name, "air.atomic_compare_exchange_weak_explicit_texture_")) {
            if (args.size() < 3 || !args[1].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " malformed texture atomic args");
            }
            const bool is_cmpxchg = starts_with(name, "air.atomic_compare_exchange_weak_explicit_texture_");
            const bool is_signed = contains(name, ".s.");
            nir_atomic_op aop = nir_atomic_op_iadd;
            if (starts_with(name, "air.atomic_exchange_")) aop = nir_atomic_op_xchg;
            else if (contains(name, "_add_")) aop = nir_atomic_op_iadd;
            else if (contains(name, "_sub_")) aop = nir_atomic_op_iadd;
            else if (contains(name, "_min_")) aop = is_signed ? nir_atomic_op_imin : nir_atomic_op_umin;
            else if (contains(name, "_max_")) aop = is_signed ? nir_atomic_op_imax : nir_atomic_op_umax;
            else if (contains(name, "_and_")) aop = nir_atomic_op_iand;
            else if (contains(name, "_or_")) aop = nir_atomic_op_ior;
            else if (contains(name, "_xor_")) aop = nir_atomic_op_ixor;

            nir_def *coord = args[1].ssa;
            const uint32_t spatial_c = is_array ? (ccomps - 1u) : ccomps;
            if (ccomps == 0u || ccomps > 4u || spatial_c == 0u || spatial_c > 3u ||
                coord->num_components < spatial_c || coord->num_components > 4u) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid texture atomic coord dims");
            }
            size_t data_idx = 2u;
            if (is_array && args.size() >= 4 && args[2].ssa && args[2].ssa->num_components == 1) {
                nir_def *lanes[4]{};
                for (uint32_t i = 0; i < spatial_c; ++i) {
                    lanes[i] = as_u32(nir_channel(&b_, coord, i));
                }
                lanes[spatial_c] = as_u32(args[2].ssa);
                coord = nir_vec(&b_, lanes, ccomps);
                data_idx = 3u;
            } else {
                coord = as_u32(coord);
            }
            // AIR 2.x texture atomics (e.g. air.atomic_fetch_max_explicit_texture_2d.i16.u.v4i32)
            // pass an optional spatial texel-offset vector (matching coord's spatial component count,
            // often 16-bit) before the <4 x i32>/<4 x i64> data vector.
            if (data_idx + 1u < args.size() && args[data_idx].ssa && args[data_idx + 1u].ssa &&
                args[data_idx].ssa->num_components == spatial_c &&
                args[data_idx + 1u].ssa->num_components == 4 &&
                args[data_idx + 1u].ssa->bit_size >= 32) {
                nir_def *off_i32 = as_i32_sext(args[data_idx].ssa);
                const uint32_t ncomp = std::min<uint32_t>(coord->num_components, 4u);
                nir_def *lanes[4]{};
                for (uint32_t i = 0; i < ncomp; ++i) {
                    nir_def *c_i = nir_channel(&b_, coord, i);
                    if (i < spatial_c) {
                        nir_def *o_i = nir_channel(&b_, off_i32, i);
                        lanes[i] = nir_iadd(&b_, c_i, o_i);
                    } else {
                        lanes[i] = c_i;
                    }
                }
                coord = nir_vec(&b_, lanes, ncomp);
                ++data_idx;
            }
            if (coord->num_components < 4) coord = resize_vec(coord, 4);
            nir_def *sample0 = nir_imm_int(&b_, 0);
            nir_def *h = opts_.bindless ? make_tex_bindless_handle(tex_ptr)
                                        : nir_imm_int(&b_, static_cast<int>(tex_ptr.metal_index));
            auto atomic_pipe_format = [&](uint32_t bits) -> enum pipe_format {
                if (bits == 32u) return is_signed ? PIPE_FORMAT_R32_SINT : PIPE_FORMAT_R32_UINT;
                if (bits == 64u) return is_signed ? PIPE_FORMAT_R64_SINT : PIPE_FORMAT_R64_UINT;
                return PIPE_FORMAT_NONE;
            };
            nir_def *old_scalar = nullptr;
            if (is_cmpxchg) {
                if (data_idx + 1u >= args.size() || !args[data_idx].ssa || !args[data_idx + 1u].ssa) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing cmpxchg operands");
                }
                nir_def *cmp_s = nir_channel(&b_, args[data_idx].ssa, 0);
                nir_def *val_s = nir_channel(&b_, args[data_idx + 1u].ssa, 0);
                const enum pipe_format afmt = atomic_pipe_format(cmp_s->bit_size);
                if (afmt == PIPE_FORMAT_NONE || cmp_s->bit_size != val_s->bit_size) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " unsupported texture atomic bit size");
                }
                if (opts_.bindless) {
                    struct _nir_bindless_image_atomic_swap_indices aidx{};
                    aidx.image_dim = dim;
                    aidx.image_array = is_array;
                    aidx.format = afmt;
                    aidx.access = ACCESS_COHERENT;
                    aidx.atomic_op = nir_atomic_op_cmpxchg;
                    old_scalar = _nir_build_bindless_image_atomic_swap(&b_, cmp_s->bit_size, h, coord, sample0, cmp_s, val_s, aidx);
                } else {
                    struct _nir_image_atomic_swap_indices aidx{};
                    aidx.image_dim = dim;
                    aidx.image_array = is_array;
                    aidx.format = afmt;
                    aidx.access = ACCESS_COHERENT;
                    aidx.atomic_op = nir_atomic_op_cmpxchg;
                    old_scalar = _nir_build_image_atomic_swap(&b_, cmp_s->bit_size, h, coord, sample0, cmp_s, val_s, aidx);
                }
            } else {
                if (data_idx >= args.size() || !args[data_idx].ssa) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing data operand");
                }
                nir_def *val_s = nir_channel(&b_, args[data_idx].ssa, 0);
                const enum pipe_format afmt = atomic_pipe_format(val_s->bit_size);
                if (afmt == PIPE_FORMAT_NONE) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " unsupported texture atomic bit size");
                }
                if (contains(name, "_sub_")) val_s = nir_ineg(&b_, val_s);
                if (opts_.bindless) {
                    struct _nir_bindless_image_atomic_indices aidx{};
                    aidx.image_dim = dim;
                    aidx.image_array = is_array;
                    aidx.format = afmt;
                    aidx.access = ACCESS_COHERENT;
                    aidx.atomic_op = aop;
                    old_scalar = _nir_build_bindless_image_atomic(&b_, val_s->bit_size, h, coord, sample0, val_s, aidx);
                } else {
                    struct _nir_image_atomic_indices aidx{};
                    aidx.image_dim = dim;
                    aidx.image_array = is_array;
                    aidx.format = afmt;
                    aidx.access = ACCESS_COHERENT;
                    aidx.atomic_op = aop;
                    old_scalar = _nir_build_image_atomic(&b_, val_s->bit_size, h, coord, sample0, val_s, aidx);
                }
            }
            out.type_id = inst.type_id;
            if (dnc > 1u) {
                nir_def *z = nir_imm_intN_t(&b_, 0, old_scalar->bit_size);
                nir_def *lanes[4] = {old_scalar, z, z, z};
                out.ssa = nir_vec(&b_, lanes, std::min(dnc, 4u));
            } else {
                out.ssa = old_scalar;
            }
            return true;
        }

        // 2. Texture & depth dimension / query intrinsics
        if (starts_with(name, "air.get_width_texture_") || starts_with(name, "air.get_width_depth_") ||
            starts_with(name, "air.get_height_texture_") || starts_with(name, "air.get_height_depth_") ||
            starts_with(name, "air.get_depth_texture_") ||
            starts_with(name, "air.get_array_size_texture_") || starts_with(name, "air.get_array_size_depth_") ||
            starts_with(name, "air.get_num_mip_levels_texture_") || starts_with(name, "air.get_num_mip_levels_depth_") ||
            starts_with(name, "air.get_num_samples_texture_") || starts_with(name, "air.get_num_samples_depth_")) {
            if (opts_.single_sample && starts_with(name, "air.get_num_samples_")) {
                out.type_id = inst.type_id;
                out.ssa = cast_sysval_to_type(nir_imm_int(&b_, 1), inst.type_id);
                return true;
            }
            nir_texop op = nir_texop_txs;
            if (starts_with(name, "air.get_num_mip_levels_")) {
                op = nir_texop_query_levels;
            } else if (starts_with(name, "air.get_num_samples_")) {
                op = nir_texop_texture_samples;
            }
            const bool has_lod = (op == nir_texop_txs);
            /* Metal has no mipmapped 1D textures and reports zero levels for them. */
            if (op == nir_texop_query_levels && dim == GLSL_SAMPLER_DIM_1D) {
                out.type_id = inst.type_id;
                out.ssa = cast_sysval_to_type(nir_imm_int(&b_, 0), inst.type_id);
                return true;
            }
            const unsigned nsrcs = (opts_.bindless ? 1u : 0u) + (has_lod ? 1u : 0u);
            nir_tex_instr *tex = nir_tex_instr_create(b_.shader, nsrcs);
            tex->op = op;
            tex->sampler_dim = (opts_.single_sample && dim == GLSL_SAMPLER_DIM_MS)
                                   ? GLSL_SAMPLER_DIM_2D
                                   : dim;
            tex->is_array = is_array;
            tex->dest_type = nir_type_uint32;
            const uint32_t res_comps = nir_tex_instr_dest_size(tex);
            uint32_t comp = 0;
            if (starts_with(name, "air.get_height_")) {
                comp = 1;
            } else if (starts_with(name, "air.get_depth_")) {
                comp = 2;
            } else if (starts_with(name, "air.get_array_size_")) {
                comp = (res_comps > 0) ? (res_comps - 1u) : 0u;
            }
            unsigned si = 0;
            if (opts_.bindless) {
                tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, make_tex_bindless_handle(tex_ptr));
            } else {
                tex->texture_index = tex_ptr.metal_index;
            }
            if (has_lod) {
                const bool takes_lod_arg = (dim != GLSL_SAMPLER_DIM_MS && dim != GLSL_SAMPLER_DIM_BUF);
                nir_def *lod = (takes_lod_arg && args.size() >= 2 && args[1].ssa)
                                   ? as_u32(args[1].ssa)
                                   : nir_imm_int(&b_, 0);
                tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
            }
            nir_def_init(&tex->instr, &tex->def, res_comps, 32);
            nir_builder_instr_insert(&b_, &tex->instr);
            nir_def *val = (res_comps > 1) ? nir_channel(&b_, &tex->def, std::min(comp, res_comps - 1)) : &tex->def;
            /* The descriptor counts faces; Metal counts cubes. */
            if (dim == GLSL_SAMPLER_DIM_CUBE && starts_with(name, "air.get_array_size_"))
                val = nir_udiv_imm(&b_, val, 6);
            out.type_id = inst.type_id;
            out.ssa = cast_sysval_to_type(val, inst.type_id);
            return true;
        }

        auto is_const_zero_vec = [](nir_def *d) -> bool {
            if (!d) return true;
            nir_instr *ins = nir_def_instr(d);
            if (!ins || ins->type != nir_instr_type_load_const) return false;
            auto *lc = nir_instr_as_load_const(ins);
            for (unsigned ci = 0; ci < d->num_components; ++ci) {
                if (lc->value[ci].u64 != 0) return false;
            }
            return true;
        };

        // 3. Read texture / depth -> txf / txf_ms
        if (starts_with(name, "air.read_texture_") || starts_with(name, "air.read_depth_")) {
            // Apple AIR 2.x passes:
            //   read_texture_*: (tex, read_sampler_ptr, coord[, array_idx][, offset], lod_or_sample[, clamp_mode])
            //   read_depth_*  : (tex, read_sampler_ptr, i32 mode_flag, coord[, array_idx][, offset], lod_or_sample[, clamp_mode])
            const PointerRef &rtex_ptr = tex_ptr;
            size_t ai = (args.size() >= 2 && args[1].is_ptr) ? 2u : 1u;
            if (starts_with(name, "air.read_depth_") && ai < args.size() && args[ai].ssa &&
                !is_fp_type(args[ai].type_id) && args[ai].ssa->num_components == 1) {
                ++ai; // skip i32 depth read mode flag
            }
            if (ai >= args.size() || !args[ai].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing coord");
            }
            const bool is_ms = (dim == GLSL_SAMPLER_DIM_MS) || contains(name, "2d_ms");
            nir_def *coord = as_u32(args[ai++].ssa);
            /* Cube reads address a face as an array layer. NIR has no texel fetch for cubes (the
             * coordinate lowering would treat x, y, face as a direction), so load them as images. */
            if (dim == GLSL_SAMPLER_DIM_CUBE) {
                if (ai >= args.size() || !args[ai].ssa || coord->num_components < 2)
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing cube face");
                nir_def *layer = as_u32(args[ai++].ssa);
                if (is_array) {
                    if (ai >= args.size() || !args[ai].ssa)
                        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing cube array index");
                    layer = nir_iadd(&b_, layer, nir_imul_imm(&b_, as_u32(args[ai++].ssa), 6));
                }
                nir_def *lod = (ai < args.size() && args[ai].ssa) ? as_u32(args[ai].ssa) : nir_imm_int(&b_, 0);
                nir_def *lanes[4] = {nir_channel(&b_, coord, 0), nir_channel(&b_, coord, 1), layer,
                                     nir_imm_int(&b_, 0)};
                nir_def *texel = nir_vec(&b_, lanes, 4);
                const unsigned comps = feedback ? 5u : 4u;
                nir_intrinsic_op op = opts_.bindless
                    ? (feedback ? nir_intrinsic_bindless_image_sparse_load : nir_intrinsic_bindless_image_load)
                    : (feedback ? nir_intrinsic_image_sparse_load : nir_intrinsic_image_load);
                nir_intrinsic_instr *load = nir_intrinsic_instr_create(b_.shader, op);
                load->num_components = comps;
                load->src[0] = nir_src_for_ssa(opts_.bindless
                                                   ? make_tex_bindless_handle(rtex_ptr)
                                                   : nir_imm_int(&b_, static_cast<int>(rtex_ptr.metal_index)));
                load->src[1] = nir_src_for_ssa(texel);
                load->src[2] = nir_src_for_ssa(nir_undef(&b_, 1, 32));
                load->src[3] = nir_src_for_ssa(lod);
                nir_intrinsic_set_image_dim(load, GLSL_SAMPLER_DIM_CUBE);
                nir_intrinsic_set_image_array(load, is_array);
                nir_intrinsic_set_format(load, PIPE_FORMAT_NONE);
                if ((rtex_ptr.access & GM_AIR_ACCESS_WRITE) != 0u || contains(name, ".device_coherent.")) {
                    nir_intrinsic_set_access(load, ACCESS_COHERENT);
                }
                nir_intrinsic_set_dest_type(load, dest_alu);
                nir_def_init(&load->instr, &load->def, comps, bits);
                nir_builder_instr_insert(&b_, &load->instr);
                return unpack_result(&load->def);
            }
            const uint32_t spatial_c = is_array ? (ccomps - 1u) : ccomps;
            nir_def *arr_idx = nullptr;
            if (is_array && ai < args.size() && args[ai].ssa && args[ai].ssa->num_components == 1) {
                arr_idx = as_u32(args[ai++].ssa);
            }
            // Wire optional texel offset (vector <2/3 x i32/i16> for 2D/3D, or scalar i32/i16 for
            // 1D when trailing (offset, lod, access) operands are present) directly onto spatial coord.
            if (!is_ms && ai < args.size() && args[ai].ssa) {
                const bool is_vec_offset = (spatial_c > 1u && args[ai].ssa->num_components > 1u);
                const bool is_1d_scalar_offset =
                    (dim == GLSL_SAMPLER_DIM_1D && spatial_c == 1u &&
                     args[ai].ssa->num_components == 1u && (ai + 2u) < args.size() &&
                     args[ai + 1u].ssa && args[ai + 2u].ssa);
                if (is_vec_offset || is_1d_scalar_offset) {
                    nir_def *off_v = as_i32_sext(args[ai++].ssa);
                    if (!is_const_zero_vec(off_v)) {
                        coord = nir_iadd(&b_, resize_vec(coord, spatial_c), resize_vec(off_v, spatial_c));
                    }
                }
            }
            if (is_array && arr_idx) {
                nir_def *lanes[4];
                for (uint32_t i = 0; i < spatial_c; ++i) {
                    lanes[i] = nir_channel(&b_, coord, std::min<uint32_t>(i, static_cast<uint32_t>(coord->num_components - 1)));
                }
                lanes[spatial_c] = arr_idx;
                coord = nir_vec(&b_, lanes, ccomps);
            }
            nir_def *extra = (ai < args.size() && args[ai].ssa) ? as_u32(args[ai].ssa) : nir_imm_int(&b_, 0);

            // A texture instruction may be merged with, or moved across, the shader's own writes
            // or device-coherent writes. Writable or device_coherent textures therefore read with
            // an ACCESS_COHERENT image load (using sparse_load when residency feedback is needed).
            const bool is_dev_coh_tex = contains(name, ".device_coherent.");
            if (opts_.bindless && (((rtex_ptr.access & GM_AIR_ACCESS_WRITE) != 0u) || is_dev_coh_tex) &&
                dim != GLSL_SAMPLER_DIM_CUBE) {
                const bool one_sample = is_ms && opts_.single_sample;
                nir_def *zero = nir_imm_int(&b_, 0);
                nir_def *sel = extra->num_components > 1u ? nir_channel(&b_, extra, 0) : extra;
                const enum glsl_sampler_dim img_dim = one_sample ? GLSL_SAMPLER_DIM_2D : dim;
                const bool has_lod = !is_ms && dim != GLSL_SAMPLER_DIM_BUF;
                nir_def *handle = make_tex_bindless_handle(rtex_ptr);
                nir_def *icoord = resize_vec(resize_vec(coord, ccomps), 4);
                nir_def *isample = (is_ms && !one_sample) ? sel : zero;
                nir_def *ilod = has_lod ? sel : zero;
                if (feedback) {
                    struct _nir_bindless_image_sparse_load_indices sli{};
                    sli.image_dim = img_dim;
                    sli.image_array = is_array;
                    sli.format = PIPE_FORMAT_NONE;
                    sli.access = ACCESS_COHERENT;
                    sli.dest_type = dest_alu;
                    return unpack_result(_nir_build_bindless_image_sparse_load(
                        &b_, 5, bits, handle, icoord, isample, ilod, sli));
                }
                struct _nir_bindless_image_load_indices li{};
                li.image_dim = img_dim;
                li.image_array = is_array;
                li.format = PIPE_FORMAT_NONE;
                li.access = ACCESS_COHERENT;
                li.dest_type = dest_alu;
                return unpack_result(_nir_build_bindless_image_load(
                    &b_, 4, bits, handle, icoord, isample, ilod, li));
            }

            std::vector<nir_tex_src> srcs;
            if (opts_.bindless) {
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_texture_handle, make_tex_bindless_handle(rtex_ptr)));
            }
            srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_coord, resize_vec(coord, ccomps)));
            const bool lower_ms_to_1x = (is_ms && opts_.single_sample);
            if (lower_ms_to_1x) {
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b_, 0)));
            } else if (is_ms) {
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ms_index, extra));
            } else if (dim != GLSL_SAMPLER_DIM_BUF) {
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, extra));
            }

            nir_tex_instr *tex = nir_tex_instr_create(b_.shader, static_cast<unsigned>(srcs.size()));
            tex->op = (is_ms && !lower_ms_to_1x) ? nir_texop_txf_ms : nir_texop_txf;
            tex->sampler_dim = lower_ms_to_1x ? GLSL_SAMPLER_DIM_2D : dim;
            tex->is_array = is_array;
            tex->is_shadow = false;
            tex->coord_components = static_cast<uint8_t>(ccomps);
            if (!opts_.bindless) tex->texture_index = rtex_ptr.metal_index;
            for (size_t i = 0; i < srcs.size(); ++i) tex->src[i] = srcs[i];
            return unpack_result(emit_result(tex));
        }

        // LOD queries: nir_texop_lod yields (clamped, unclamped) and takes no array layer.
        if (starts_with(name, "air.calculate_clamped_lod_") || starts_with(name, "air.calculate_unclamped_lod_")) {
            if (args.size() < 3 || !args[1].is_ptr || !args[2].ssa)
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing sampler or coord");
            if (entry_.stage != AirStage::Fragment)
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " needs implicit derivatives");
            const unsigned dims = is_array ? (ccomps - 1u) : ccomps;
            nir_def *coord = args[2].ssa;
            if (coord->bit_size == 16) coord = nir_f2f32(&b_, coord);
            nir_tex_instr *tex = nir_tex_instr_create(b_.shader, opts_.bindless ? 3u : 1u);
            tex->op = nir_texop_lod;
            tex->sampler_dim = dim;
            tex->is_array = is_array;
            tex->dest_type = nir_type_float32;
            tex->coord_components = static_cast<uint8_t>(dims);
            unsigned si = 0;
            if (opts_.bindless) {
                tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, make_tex_bindless_handle(tex_ptr));
                tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, make_sampler_bindless_handle(args[1].ptr));
            } else {
                tex->texture_index = tex_ptr.metal_index;
                tex->sampler_index = args[1].ptr.metal_index;
            }
            tex->src[si] = nir_tex_src_for_ssa(nir_tex_src_coord, resize_vec(coord, dims));
            nir_def_init(&tex->instr, &tex->def, 2, 32);
            nir_builder_instr_insert(&b_, &tex->instr);
            out.type_id = inst.type_id;
            out.ssa = nir_channel(&b_, &tex->def, starts_with(name, "air.calculate_unclamped_lod_") ? 1u : 0u);
            return true;
        }

        // 4. Sample / Sample-Depth / Sample-Compare / Gather / Gather-Compare -> tex / txb / txl / txd / tg4
        if (starts_with(name, "air.sample_texture_") || starts_with(name, "air.sample_depth_") ||
            starts_with(name, "air.sample_compare_") || starts_with(name, "air.gather_")) {
            if (args.size() < 3 || !args[1].is_ptr) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing sampler");
            }
            const PointerRef &stex_ptr = tex_ptr;
            const PointerRef &smp_ptr = args[1].ptr;
            const bool is_gather = starts_with(name, "air.gather_");
            const bool is_grad = contains(name, "_grad");
            const bool is_compare = starts_with(name, "air.sample_compare_") || contains(name, "compare_");

            // Apple AIR signatures (verified against xcrun metal 32023.883):
            //   sample_texture_2d      : (tex, smp, coord[, arr], i1 is_off_const, <2xi32> offset, i1 is_bias, f32 bias_or_lod, f32 min_lod, i32 lod_mode)
            //   sample_depth_2d[_array]: (tex, smp, i32 depth_flag, coord[, arr], i1 is_off_const, <2xi32> offset, i1 is_bias, f32 bias_or_lod, f32 min_lod, i32 lod_mode)
            //   sample_depth_cube_array: (tex, smp, i32 depth_flag, <3xf32> dir, i32 arr, i1 is_bias, f32 bias_or_lod, f32 min_lod, i32 lod_mode)
            //   sample_compare_depth_* : (tex, smp, i32 cmp_flag, coord[, arr], f32 cmp_ref, [i1, offset,] i1 is_bias, f32 bias_or_lod, f32 min_lod, i32 lod_mode)
            //   gather_texture_2d      : (tex, smp, coord[, arr], i1 is_off_const, <2xi32> offset, i32 component, i32 clamp_mode)
            //   gather_compare_depth_2d: (tex, smp, i32 cmp_flag, coord[, arr], f32 cmp_ref, i1 is_off_const, <2xi32> offset, i32 clamp_mode)
            size_t ai = 2;
            if ((is_compare || is_depth) && ai < args.size() && args[ai].ssa &&
                !is_fp_type(args[ai].type_id) && args[ai].ssa->num_components == 1) {
                ++ai; // skip i32 depth/compare mode flag
            }
            if (ai >= args.size() || !args[ai].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing coord");
            }
            nir_def *coord = args[ai++].ssa;
            if (coord->bit_size == 16) coord = nir_f2f32(&b_, coord);
            const uint32_t spatial_c = is_array ? (ccomps - 1u) : ccomps;
            if (is_array && ai < args.size() && args[ai].ssa) {
                nir_def *arr = nir_u2f32(&b_, as_u32(args[ai++].ssa));
                nir_def *lanes[4];
                for (uint32_t i = 0; i < spatial_c; ++i) {
                    lanes[i] = nir_channel(&b_, coord, std::min<uint32_t>(i, static_cast<uint32_t>(coord->num_components - 1)));
                }
                lanes[spatial_c] = arr;
                coord = nir_vec(&b_, lanes, ccomps);
            }
            nir_def *cmp_val = nullptr;
            if (is_compare && ai < args.size() && args[ai].ssa && is_fp_type(args[ai].type_id)) {
                cmp_val = args[ai++].ssa;
                if (cmp_val->bit_size == 16) cmp_val = nir_f2f32(&b_, cmp_val);
            }

            nir_texop op = is_gather ? nir_texop_tg4 : nir_texop_tex;
            nir_def *lod_val = nullptr;
            nir_def *bias_val = nullptr;
            nir_def *ddx_val = nullptr;
            nir_def *ddy_val = nullptr;
            nir_def *offset_val = nullptr;
            nir_def *min_lod_val = nullptr;
            uint32_t gather_comp = 0;

            nir_def *dyn_is_lod = nullptr;
            nir_def *dyn_lod_or_bias = nullptr;

            if (is_grad && ai + 1 < args.size() && args[ai].ssa && args[ai + 1].ssa) {
                op = nir_texop_txd;
                ddx_val = args[ai++].ssa;
                ddy_val = args[ai++].ssa;
                if (ddx_val->bit_size == 16) ddx_val = nir_f2f32(&b_, ddx_val);
                if (ddy_val->bit_size == 16) ddy_val = nir_f2f32(&b_, ddy_val);
                // Optional f32 min_lod_clamp right after ddy
                if (ai < args.size() && args[ai].ssa && is_fp_type(args[ai].type_id)) {
                    nir_def *ml = args[ai++].ssa;
                    if (ml->bit_size == 16) ml = nir_f2f32(&b_, ml);
                    if (!is_const_zero_vec(ml)) min_lod_val = ml;
                }
                // Optional i1 is_offset_const + <N x i32> offset
                if (dim != GLSL_SAMPLER_DIM_CUBE && ai + 1 < args.size() &&
                    args[ai].ssa && args[ai].ssa->bit_size == 1 && args[ai + 1].ssa &&
                    !is_fp_type(args[ai + 1].type_id)) {
                    ++ai;
                    nir_def *ov = as_i32_sext(args[ai++].ssa);
                    if (!is_const_zero_vec(ov)) offset_val = resize_vec(ov, spatial_c);
                }
            } else if (is_gather) {
                // (..., i1 is_offset_const, <N x i32> offset, i32 component, i32 clamp_mode)
                if (dim != GLSL_SAMPLER_DIM_CUBE && ai + 1 < args.size() &&
                    args[ai].ssa && args[ai].ssa->bit_size == 1 && args[ai + 1].ssa &&
                    !is_fp_type(args[ai + 1].type_id)) {
                    ++ai;
                    nir_def *ov = as_i32_sext(args[ai++].ssa);
                    if (!is_const_zero_vec(ov)) offset_val = resize_vec(ov, spatial_c);
                }
                if (ai < args.size() && !is_compare) {
                    const AirConstant *cc = cur_mod_->lookup_constant(cur_fn_, inst.operands[ai]);
                    if (cc && cc->kind == ValueKind::ConstInt) {
                        gather_comp = static_cast<uint32_t>(cc->int_val) & 3u;
                    }
                }
            } else {
                // Apple AIR 2.x non-grad/non-gather optional offset + trailing operands:
                //   Optional offset (non-cube): i1 is_offset_const, <N x i32> offset
                //   AIR 2.2+ trailing (4 args): i1 is_lod, f32 lod_or_bias, f32 min_lod_clamp, i32 clamp_mode
                //   AIR 2.0  trailing (3 args): i1 is_lod, f32 lod_or_bias, i32 clamp_mode (no min_lod_clamp)
                if (dim != GLSL_SAMPLER_DIM_CUBE && ai + 3 < args.size() &&
                    args[ai].ssa && args[ai].ssa->bit_size == 1 && args[ai + 1].ssa &&
                    !is_fp_type(args[ai + 1].type_id)) {
                    ++ai;
                    nir_def *ov = as_i32_sext(args[ai++].ssa);
                    if (!is_const_zero_vec(ov)) offset_val = resize_vec(ov, spatial_c);
                }
                if (ai + 2 < args.size() && args[ai].ssa && args[ai].ssa->bit_size == 1 &&
                    args[ai + 1].ssa && is_fp_type(args[ai + 1].type_id)) {
                    const size_t is_lod_idx = ai;
                    const size_t val_idx = ai + 1;
                    const bool has_min_lod =
                        (ai + 3 < args.size() && args[ai + 2].ssa && is_fp_type(args[ai + 2].type_id));
                    bool has_const_is_lod = false;
                    bool is_lod_const = false;
                    if (nir_def_instr(args[is_lod_idx].ssa) &&
                        nir_def_instr(args[is_lod_idx].ssa)->type == nir_instr_type_load_const) {
                        nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(args[is_lod_idx].ssa));
                        has_const_is_lod = true;
                        is_lod_const = (lc->value[0].u64 != 0);
                    } else if (const AirConstant *lc = cur_mod_->lookup_constant(cur_fn_, inst.operands[is_lod_idx])) {
                        if (lc->kind == ValueKind::ConstInt) {
                            has_const_is_lod = true;
                            is_lod_const = (lc->int_val != 0);
                        } else if (lc->kind == ValueKind::ConstNull) {
                            has_const_is_lod = true;
                            is_lod_const = false;
                        }
                    }

                    nir_def *val = args[val_idx].ssa;
                    if (val && val->bit_size == 16) val = nir_f2f32(&b_, val);
                    nir_def *ml = has_min_lod ? args[ai + 2].ssa : nullptr;
                    if (ml && ml->bit_size == 16) ml = nir_f2f32(&b_, ml);
                    if (ml && is_const_zero_vec(ml)) ml = nullptr;

                    if (has_const_is_lod) {
                        if (is_lod_const) {
                            op = nir_texop_txl;
                            lod_val = val ? val : nir_imm_float(&b_, 0.0f);
                        } else {
                            if (val && !is_const_zero_vec(val)) {
                                op = nir_texop_txb;
                                bias_val = val;
                            }
                            if (ml) min_lod_val = ml;
                        }
                    } else {
                        dyn_is_lod = args[is_lod_idx].ssa;
                        dyn_lod_or_bias = val ? val : nir_imm_float(&b_, 0.0f);
                        if (ml) min_lod_val = ml;
                    }
                }
            }

            auto emit_sample_tex = [&](nir_texop emit_op, nir_def *emit_lod, nir_def *emit_bias,
                                       nir_def *emit_min_lod) -> nir_def * {
                if ((emit_op == nir_texop_tex || emit_op == nir_texop_txb) &&
                    entry_.stage != AirStage::Fragment) {
                    emit_op = nir_texop_txl;
                    emit_lod = emit_min_lod ? emit_min_lod : nir_imm_float(&b_, 0.0f);
                    emit_bias = nullptr;
                    emit_min_lod = nullptr;
                }
                std::vector<nir_tex_src> srcs;
                if (opts_.bindless) {
                    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_texture_handle, make_tex_bindless_handle(stex_ptr)));
                    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_sampler_handle, make_sampler_bindless_handle(smp_ptr)));
                }
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_coord, resize_vec(coord, ccomps)));
                if (cmp_val) srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_comparator, cmp_val));
                if (offset_val) srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_offset, offset_val));
                if (emit_lod) srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, emit_lod));
                if (emit_bias) srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_bias, emit_bias));
                if (emit_min_lod) srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_min_lod, emit_min_lod));
                if (ddx_val && ddy_val) {
                    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ddx, ddx_val));
                    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ddy, ddy_val));
                }

                nir_tex_instr *tex = nir_tex_instr_create(b_.shader, static_cast<unsigned>(srcs.size()));
                tex->op = emit_op;
                tex->sampler_dim = dim;
                tex->is_array = is_array;
                tex->is_shadow = (cmp_val != nullptr);
                tex->component = gather_comp;
                tex->coord_components = static_cast<uint8_t>(ccomps);
                if (!opts_.bindless) {
                    tex->texture_index = stex_ptr.metal_index;
                    tex->sampler_index = smp_ptr.metal_index;
                }
                for (size_t i = 0; i < srcs.size(); ++i) tex->src[i] = srcs[i];
                return emit_result(tex);
            };

            nir_def *color_res = nullptr;
            if (dyn_is_lod) {
                nir_if *nif = nir_push_if(&b_, dyn_is_lod);
                nir_def *then_res = emit_sample_tex(nir_texop_txl, dyn_lod_or_bias, nullptr, nullptr);
                nir_push_else(&b_, nif);
                nir_def *else_res = (!is_const_zero_vec(dyn_lod_or_bias))
                                        ? emit_sample_tex(nir_texop_txb, nullptr, dyn_lod_or_bias, min_lod_val)
                                        : emit_sample_tex(nir_texop_tex, nullptr, nullptr, min_lod_val);
                nir_pop_if(&b_, nif);
                color_res = nir_if_phi(&b_, then_res, else_res);
            } else {
                color_res = emit_sample_tex(op, lod_val, bias_val, min_lod_val);
            }
            return unpack_result(color_res);
        }

        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported texture intrinsic: " + name);
    }

bool AirToNirLowerer::lower_imageblock_call(const std::string &name, const AirInst &inst, const std::vector<AirVal> &args, AirVal &out) {
    if (!imageblock_stride_) return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                          "imageblock operation without explicit compute layout");
    auto zero = [&](unsigned i) {
        uint64_t value;
        return i<args.size() && eval_const_u64(args[i].ssa,value) && value==0;
    };
    auto vec2 = [&](unsigned i) {
        return i<args.size() && args[i].ssa && args[i].ssa->num_components==2;
    };
    if (name=="air.get_imageblock_width" || name=="air.get_imageblock_height") {
        out.ssa=nir_u2uN(&b_,imageblock_parameter(name=="air.get_imageblock_height"),
                         nir_bit_size_for_scalar(cur_mod_->types[inst.type_id]));
        return true;
    }
    if (name=="air.imageblock_data") {
        if (args.size()!=3 || !vec2(0) || !zero(1) || !zero(2))
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,"unsupported imageblock sample or slice");
        nir_def *xy=nir_u2u32(&b_,args[0].ssa);
        nir_def *w=imageblock_parameter(0);
        nir_def *h=imageblock_parameter(1);
        nir_def *x=nir_umin(&b_,nir_channel(&b_,xy,0),nir_iadd_imm(&b_,w,-1));
        nir_def *y=nir_umin(&b_,nir_channel(&b_,xy,1),nir_iadd_imm(&b_,h,-1));
        out.is_ptr=true;
        out.ptr.kind=PtrKind::ThreadgroupBuffer;
        out.ptr.address_space=4;
        out.ptr.dyn_shared_base=imageblock_parameter(2);
        out.ptr.byte_offset=nir_imul_imm(&b_,nir_iadd(&b_,x,nir_imul(&b_,y,w)),imageblock_stride_);
        return true;
    }
    // The slice copy is issued by the invoking shader lane, after the
    // shader's own workgroup barrier. Do not insert a subgroup barrier in
    // divergent control flow and do not assume one lane per output pixel.
    if (!starts_with(name,"air.write_imageblock_slice_to_texture_2d.") ||
        args.size()!=9 || !args[0].is_ptr || args[0].ptr.kind!=PtrKind::Texture ||
        args[0].ptr.tex_dim!=2 || args[0].ptr.tex_array ||
        !args[1].is_ptr || args[1].ptr.kind!=PtrKind::ThreadgroupBuffer ||
        args[1].ptr.address_space!=4 || !vec2(3) || !vec2(5) || !args[6].ssa ||
        !zero(7))
        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,"unsupported imageblock operation "+name);
    const size_t dot = name.rfind('.');
    const std::string tail = (dot != std::string::npos) ? name.substr(dot + 1u) : std::string();
    const bool is_fp = (tail == "v4f32" || tail == "v2f32" || tail == "f32" ||
                        tail == "v4f16" || tail == "v2f16" || tail == "f16");
    const bool is_int = (tail == "v4i32" || tail == "v2i32" || tail == "i32" ||
                         tail == "v4i16" || tail == "v2i16" || tail == "i16");
    const bool is_signed = is_int && contains(name, ".s.");
    const unsigned elem_bits =
        (tail == "v4f32" || tail == "v2f32" || tail == "f32" ||
         tail == "v4i32" || tail == "v2i32" || tail == "i32") ? 32u : 16u;
    const unsigned count =
        (tail == "v4f16" || tail == "v4f32" || tail == "v4i16" || tail == "v4i32") ? 4u
      : (tail == "v2f16" || tail == "v2f32" || tail == "v2i16" || tail == "v2i32") ? 2u
      : (tail == "f16"   || tail == "f32"   || tail == "i16"   || tail == "i32")   ? 1u
                                                                                    : 0u;
    if (!is_fp && !is_int)
        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported imageblock element type: " + name);
    uint64_t region=0;
    if (!count || count*(elem_bits/8u)>imageblock_stride_ || !eval_const_u64(args[2].ssa,region) ||
        (region && !vec2(4)))
        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,"invalid imageblock copy type or extent");
    nir_def *w=imageblock_parameter(0);
    nir_def *h=imageblock_parameter(1);
    nir_def *dims=nir_vec2(&b_,w,h);
    nir_def *origin=nir_umin(&b_,nir_u2u32(&b_,args[3].ssa),dims);
    nir_def *extent=nir_isub(&b_,dims,origin);
    if (region) extent=nir_umin(&b_,extent,nir_u2u32(&b_,args[4].ssa));
    nir_def *dst=nir_u2u32(&b_,args[5].ssa);
    nir_def *lod=nir_u2u32(&b_,args[6].ssa);
    const auto &ptr=args[1].ptr;
    nir_def *base=threadgroup_offset(ptr,ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_,0));
    nir_def *texture=make_tex_bindless_handle(args[0].ptr);
    auto begin_axis = [&](unsigned axis) {
        auto *var=create_temp_var(glsl_uint_type(),"imageblock_index");
        nir_store_var(&b_,var,nir_imm_int(&b_,0),1);
        auto *loop=nir_push_loop(&b_);
        auto *i=nir_load_var(&b_,var);
        auto *test=nir_push_if(&b_,nir_uge(&b_,i,nir_channel(&b_,extent,axis)));
        nir_jump(&b_,nir_jump_break);
        nir_pop_if(&b_,test);
        nir_store_var(&b_,var,nir_iadd_imm(&b_,i,1),1);
        return std::make_pair(loop,i);
    };
    const auto y=begin_axis(1);
    const auto x=begin_axis(0);
    nir_def *delta=nir_vec2(&b_,x.second,y.second);
    nir_def *src=nir_iadd(&b_,origin,delta);
    nir_def *index=nir_iadd(&b_,nir_channel(&b_,src,0),nir_imul(&b_,nir_channel(&b_,src,1),w));
    nir_def *address=nir_iadd(&b_,base,nir_imul_imm(&b_,index,imageblock_stride_));
    struct _nir_load_shared_indices load{};
    load.align_mul=elem_bits/8u;
    nir_def *v = _nir_build_load_shared(&b_, count, elem_bits, address, load);
    nir_def *v32 = v;
    if (v->bit_size != 32u) {
        if (is_fp) v32 = nir_f2f32(&b_, v);
        else v32 = is_signed ? nir_i2i32(&b_, v) : nir_u2u32(&b_, v);
    }
    nir_def *color = resize_vec(v32, 4);
    nir_def *coord = resize_vec(nir_iadd(&b_, dst, delta), 4);
    struct _nir_bindless_image_store_indices write{};
    write.image_dim = GLSL_SAMPLER_DIM_2D;
    write.format = PIPE_FORMAT_NONE;
    write.access = ACCESS_COHERENT;
    write.src_type = is_fp ? nir_type_float32 : (is_signed ? nir_type_int32 : nir_type_uint32);
    _nir_build_bindless_image_store(&b_, texture, coord, nir_imm_int(&b_, 0), color, lod, write);
    nir_pop_loop(&b_,x.first);
    nir_pop_loop(&b_,y.first);
    return true;
}

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
