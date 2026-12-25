// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

/* ---- Metal 3 GPU Compute Indirect Command Buffer (ICB) encoding lowering ----
 * Maps air.*_compute_command intrinsics onto the 384-byte NativeIcbComputeSlot
 * ABI (gm_native_icb.h). A compute_pipeline_state handle is a 64-bit GPU VA of
 * a 64-byte NativeIcbComputePsoMirror whose reserved0 (+60) holds the mirror
 * table index. All slot accesses are bounds-guarded to fail closed. */
bool AirToNirLowerer::lower_icb_compute_intrinsic(const std::string &name,
                                                  const std::string &op,
                                                  const AirInst &inst,
                                                  const std::vector<AirVal> &args,
                                                  AirVal &out, bool &handled) {
    (void)inst;
    handled = false;
    const bool is_reset = (op == "air.reset_compute_command");
    const bool is_pso = (op == "air.set_pipeline_state_compute_command");
    const bool is_kbuf = starts_with(op, "air.set_kernel_buffer_compute_command");
    const bool is_set_bar = (op == "air.set_barrier_compute_command");
    const bool is_clr_bar = (op == "air.clear_barrier_compute_command");
    const bool is_tgmem = (op == "air.set_threadgroup_memory_length_compute_command");
    const bool is_stage = (op == "air.set_stage_in_region_compute_command");
    const bool is_disp_tg = (op == "air.concurrent_dispatch_threadgroups_compute_command");
    const bool is_disp_t = (op == "air.concurrent_dispatch_threads_compute_command");
    const bool is_copy = (op == "air.copy_compute_command");
    if (!is_reset && !is_pso && !is_kbuf && !is_set_bar && !is_clr_bar && !is_tgmem &&
        !is_stage && !is_disp_tg && !is_disp_t && !is_copy)
        return false;
    handled = true;

    constexpr uint32_t kSlotBytes = 384u;
    constexpr uint32_t kSlotOffKind = 0u;
    constexpr uint32_t kSlotOffFlags = 4u;
    constexpr uint32_t kSlotOffPsoId = 8u;
    constexpr uint32_t kSlotOffBindMask = 12u;
    constexpr uint32_t kSlotOffTgMask = 16u;
    constexpr uint32_t kSlotOffTotalTg = 20u;
    constexpr uint32_t kSlotOffGrid = 24u;
    constexpr uint32_t kSlotOffThreads = 36u;
    constexpr uint32_t kSlotOffStageOrigin = 48u;
    constexpr uint32_t kSlotOffStageSize = 60u;
    constexpr uint32_t kSlotOffBufVas = 88u;
    constexpr uint32_t kSlotOffTgLens = 336u;
    constexpr uint32_t kMaxSlots = 65536u;
    constexpr uint32_t kMaxBind = 31u;
    constexpr uint32_t kMaxTgLens = 12u;
    constexpr uint32_t kSlotFlagPipelineSet = 1u << 0;
    constexpr uint32_t kSlotFlagInvalid = 1u << 1;
    constexpr uint32_t kSlotFlagBarrier = 1u << 2;
    constexpr uint32_t kSlotFlagStageIn = 1u << 3;
    constexpr uint32_t kKindDispatch = 1u;
    constexpr uint32_t kKindDispatchThreads = 2u;
    constexpr uint32_t kPsoMirrorIdOff = 60u; /* NativeIcbComputePsoMirror::reserved0 */

    auto resolve_va = [&](const AirVal &v) -> nir_def * {
        if (v.is_ptr) {
            if (v.ptr.kind == PtrKind::GlobalAddr) return effective_global_va(v.ptr);
            if (v.ptr.kind == PtrKind::DeviceBuffer ||
                v.ptr.kind == PtrKind::ConstantBuffer ||
                v.ptr.kind == PtrKind::ArgumentBuffer)
                return materialize_buffer_va(v.ptr);
        }
        if (v.ssa) {
            if (v.ssa->bit_size == 64) return v.ssa;
            return nir_u2u64(&b_, as_u32(v.ssa));
        }
        return nullptr;
    };
    auto load_u32 = [&](nir_def *base, uint32_t off) -> nir_def * {
        return nir_load_global(&b_, 1, 32, nir_iadd_imm(&b_, base, static_cast<int>(off)),
                               .align_mul = 4);
    };
    auto load_u32_dyn = [&](nir_def *base, nir_def *off32) -> nir_def * {
        return nir_load_global(&b_, 1, 32, nir_iadd(&b_, base, nir_u2u64(&b_, off32)),
                               .align_mul = 4);
    };
    auto store_u32 = [&](nir_def *base, uint32_t off, nir_def *val) {
        nir_store_global(&b_, as_u32(val), nir_iadd_imm(&b_, base, static_cast<int>(off)),
                         .write_mask = 1, .align_mul = 4);
    };
    auto store_u32_dyn = [&](nir_def *base, nir_def *off32, nir_def *val) {
        nir_store_global(&b_, as_u32(val), nir_iadd(&b_, base, nir_u2u64(&b_, off32)),
                         .write_mask = 1, .align_mul = 4);
    };
    auto slot_va = [&](nir_def *icb_va, nir_def *slot) -> nir_def * {
        return nir_iadd(&b_, icb_va,
                        nir_u2u64(&b_, nir_imul_imm(&b_, slot, static_cast<int>(kSlotBytes))));
    };
    auto set_flag = [&](nir_def *sva, uint32_t mask) {
        nir_def *flags = load_u32(sva, kSlotOffFlags);
        store_u32(sva, kSlotOffFlags, nir_ior_imm(&b_, flags, static_cast<int>(mask)));
    };

    if (is_reset) {
        if (args.size() < 2 || !args[1].ssa)
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing operands");
        nir_def *icb_va = resolve_va(args[0]);
        if (!icb_va) return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid ICB handle");
        nir_def *slot = as_u32(args[1].ssa);
        nir_if *guard = nir_push_if(
            &b_, nir_iand(&b_, nir_ine_imm(&b_, icb_va, 0),
                          nir_ult_imm(&b_, slot, static_cast<int>(kMaxSlots))));
        nir_def *sva = slot_va(icb_va, slot);
        nir_variable *zi = create_temp_var(glsl_uint_type(), "icb_zero_i");
        nir_store_var(&b_, zi, nir_imm_int(&b_, 0), 1);
        nir_loop *lp = nir_push_loop(&b_);
        nir_def *cur = nir_load_var(&b_, zi);
        nir_if *done = nir_push_if(
            &b_, nir_uge_imm(&b_, cur, static_cast<int>(kSlotBytes / 4u)));
        nir_jump(&b_, nir_jump_break);
        nir_pop_if(&b_, done);
        store_u32_dyn(sva, nir_ishl_imm(&b_, cur, 2), nir_imm_int(&b_, 0));
        nir_store_var(&b_, zi, nir_iadd_imm(&b_, cur, 1), 1);
        nir_pop_loop(&b_, lp);
        nir_pop_if(&b_, guard);
        out.ssa = nullptr;
        return true;
    }

    if (is_copy) {
        if (args.size() < 4 || !args[1].ssa || !args[3].ssa)
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing operands");
        nir_def *dst_va = resolve_va(args[0]);
        nir_def *src_va = resolve_va(args[2]);
        if (!dst_va || !src_va)
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid ICB handle");
        nir_def *dst_slot = as_u32(args[1].ssa);
        nir_def *src_slot = as_u32(args[3].ssa);
        nir_if *guard = nir_push_if(
            &b_, nir_iand(&b_, nir_ine_imm(&b_, dst_va, 0),
                          nir_iand(&b_, nir_ine_imm(&b_, src_va, 0),
                                   nir_iand(&b_, nir_ult_imm(&b_, dst_slot, static_cast<int>(kMaxSlots)),
                                            nir_ult_imm(&b_, src_slot, static_cast<int>(kMaxSlots))))));
        nir_def *dst_sva = slot_va(dst_va, dst_slot);
        nir_def *src_sva = slot_va(src_va, src_slot);
        nir_variable *ci = create_temp_var(glsl_uint_type(), "icb_copy_i");
        nir_store_var(&b_, ci, nir_imm_int(&b_, 0), 1);
        nir_loop *lp = nir_push_loop(&b_);
        nir_def *cur = nir_load_var(&b_, ci);
        nir_if *done = nir_push_if(
            &b_, nir_uge_imm(&b_, cur, static_cast<int>(kSlotBytes / 4u)));
        nir_jump(&b_, nir_jump_break);
        nir_pop_if(&b_, done);
        nir_def *off = nir_ishl_imm(&b_, cur, 2);
        store_u32_dyn(dst_sva, off, load_u32_dyn(src_sva, off));
        nir_store_var(&b_, ci, nir_iadd_imm(&b_, cur, 1), 1);
        nir_pop_loop(&b_, lp);
        nir_pop_if(&b_, guard);
        out.ssa = nullptr;
        return true;
    }

    if (args.size() < 2 || !args[1].ssa)
        return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing operands");
    nir_def *icb_va = resolve_va(args[0]);
    if (!icb_va) return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " invalid ICB handle");
    nir_def *slot = as_u32(args[1].ssa);
    nir_if *guard = nir_push_if(
        &b_, nir_iand(&b_, nir_ine_imm(&b_, icb_va, 0),
                      nir_ult_imm(&b_, slot, static_cast<int>(kMaxSlots))));
    nir_def *sva = slot_va(icb_va, slot);

    if (is_pso) {
        if (args.size() < 3) return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing pso");
        nir_def *pso_va = resolve_va(args[2]);
        nir_variable *pv = create_temp_var(glsl_uint_type(), "icb_pso_id");
        nir_store_var(&b_, pv, nir_imm_int(&b_, -1), 1);
        if (pso_va) {
            nir_if *pif = nir_push_if(&b_, nir_ine_imm(&b_, pso_va, 0));
            nir_store_var(&b_, pv, load_u32(pso_va, kPsoMirrorIdOff), 1);
            nir_pop_if(&b_, pif);
        }
        store_u32(sva, kSlotOffPsoId, nir_load_var(&b_, pv));
        set_flag(sva, kSlotFlagPipelineSet);
    } else if (is_kbuf) {
        if (args.size() < 5 || !args[3].ssa || !args[4].ssa)
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing kernel buffer operands");
        nir_def *buf_va = resolve_va(args[2]);
        nir_def *idx = as_u32(args[4].ssa);
        nir_if *bguard = nir_push_if(
            &b_, nir_ult_imm(&b_, idx, static_cast<int>(kMaxBind)));
        /* args[3] is the attribute stride, -1 for none; the pointer already
         * carries the offset. Per-command strides are unsupported. */
        nir_def *has_stride = nir_ine_imm(&b_, as_u32(args[3].ssa), -1);
        store_u32(sva, kSlotOffFlags,
                  nir_ior(&b_, load_u32(sva, kSlotOffFlags),
                          nir_bcsel(&b_, has_stride, nir_imm_int(&b_, kSlotFlagInvalid),
                                    nir_imm_int(&b_, 0))));
        nir_def *va64 = buf_va ? buf_va : nir_imm_int64(&b_, 0);
        nir_def *vas_off = nir_iadd_imm(
            &b_, nir_ishl_imm(&b_, nir_u2u64(&b_, idx), 3),
            static_cast<int>(kSlotOffBufVas));
        store_u32_dyn(sva, nir_u2u32(&b_, vas_off), nir_unpack_64_2x32_split_x(&b_, va64));
        store_u32_dyn(sva, nir_iadd_imm(&b_, nir_u2u32(&b_, vas_off), 4),
                      nir_unpack_64_2x32_split_y(&b_, va64));
        nir_def *mask = nir_ishl(&b_, nir_imm_int(&b_, 1), idx);
        store_u32(sva, kSlotOffBindMask,
                  nir_ior(&b_, load_u32(sva, kSlotOffBindMask), mask));
        nir_pop_if(&b_, bguard);
    } else if (is_set_bar) {
        set_flag(sva, kSlotFlagBarrier);
    } else if (is_clr_bar) {
        nir_def *flags = load_u32(sva, kSlotOffFlags);
        store_u32(sva, kSlotOffFlags,
                  nir_iand_imm(&b_, flags, ~static_cast<int>(kSlotFlagBarrier)));
    } else if (is_tgmem) {
        if (args.size() < 4 || !args[2].ssa || !args[3].ssa)
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing tgmem operands");
        nir_def *length = as_u32(args[2].ssa);
        if (args[2].ssa->bit_size > 32u) {
            nir_def *hi = nir_ushr_imm(&b_, args[2].ssa, 32u);
            length = nir_bcsel(&b_, nir_ine_imm(&b_, hi, 0),
                               nir_imm_int(&b_, -1), length);
        }
        nir_def *idx = as_u32(args[3].ssa);
        nir_if *tguard = nir_push_if(
            &b_, nir_ult_imm(&b_, idx, static_cast<int>(kMaxTgLens)));
        nir_def *lens_off = nir_iadd_imm(
            &b_, nir_ishl_imm(&b_, idx, 2), static_cast<int>(kSlotOffTgLens));
        nir_def *old_len = load_u32_dyn(sva, lens_off);
        nir_def *total = load_u32(sva, kSlotOffTotalTg);
        nir_def *base = nir_isub(&b_, total, old_len);
        nir_def *sum = nir_iadd(&b_, base, length);
        nir_def *wrapped = nir_ior(&b_, nir_ult(&b_, total, old_len),
                                   nir_ult(&b_, sum, base));
        nir_def *stored_total = nir_bcsel(&b_, wrapped, nir_imm_int(&b_, -1), sum);
        store_u32_dyn(sva, lens_off, length);
        store_u32(sva, kSlotOffTotalTg, stored_total);
        nir_def *mask = nir_ishl(&b_, nir_imm_int(&b_, 1), idx);
        store_u32(sva, kSlotOffTgMask,
                  nir_ior(&b_, load_u32(sva, kSlotOffTgMask), mask));
        nir_push_else(&b_, tguard);
        store_u32(sva, kSlotOffFlags,
                  nir_ior(&b_, load_u32(sva, kSlotOffFlags),
                          nir_imm_int(&b_, static_cast<int>(kSlotFlagInvalid))));
        nir_pop_if(&b_, tguard);
    } else if (is_stage) {
        if (args.size() < 4 || !args[2].ssa || !args[3].ssa ||
            args[2].ssa->num_components < 3u || args[3].ssa->num_components < 3u)
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing stage region operands");
        for (uint32_t c = 0u; c < 3u; ++c) {
            store_u32(sva, kSlotOffStageOrigin + c * 4u, nir_channel(&b_, args[2].ssa, c));
            store_u32(sva, kSlotOffStageSize + c * 4u, nir_channel(&b_, args[3].ssa, c));
        }
        set_flag(sva, kSlotFlagStageIn);
    } else if (is_disp_tg || is_disp_t) {
        if (args.size() < 4 || !args[2].ssa || !args[3].ssa ||
            args[2].ssa->num_components < 3u || args[3].ssa->num_components < 3u)
            return fail(GM_AIR_ERR_INVALID_ARGUMENT, name + " missing dispatch operands");
        store_u32(sva, kSlotOffKind,
                  nir_imm_int(&b_, static_cast<int>(is_disp_tg ? kKindDispatch
                                                               : kKindDispatchThreads)));
        for (uint32_t c = 0u; c < 3u; ++c) {
            store_u32(sva, kSlotOffGrid + c * 4u, nir_channel(&b_, args[2].ssa, c));
            store_u32(sva, kSlotOffThreads + c * 4u, nir_channel(&b_, args[3].ssa, c));
        }
    }
    nir_pop_if(&b_, guard);
    out.ssa = nullptr;
    return true;
}

bool AirToNirLowerer::lower_intrinsic_call(const std::string &name, const AirInst &inst, const std::vector<AirVal> &args, AirVal &out) {
        out.type_id = inst.type_id;

        if (name.find(".MTL_CONTROL_POINT_FN") != std::string::npos)
            return lower_control_point_call(inst, args, out);

        if (starts_with(name,"air.imageblock_") || starts_with(name,"air.get_imageblock_") ||
            starts_with(name,"air.write_imageblock_") || starts_with(name,"air.read_imageblock_") ||
            starts_with(name,"air.load.implicit_imageblock.") ||
            starts_with(name,"air.store.implicit_imageblock.")) {
            bool ext_handled = false;
            if (!lower_tile_imageblock_ext(name, inst, args, out, ext_handled)) return false;
            if (ext_handled) return true;
            return lower_imageblock_call(name, inst, args, out);
        }

        if (starts_with(name, "air.mesh.") || starts_with(name, "air.set_mesh_") ||
            (starts_with(name, "air.set_") && contains(name, "_mesh")) ||
            starts_with(name, "air.mesh_grid_properties.") ||
            starts_with(name, "air.set_threadgroups_per_grid") ||
            starts_with(name, "air.object.")) {
            bool mesh_handled = false;
            if (!lower_mesh_object_call(name, inst, args, out, mesh_handled)) return false;
            if (mesh_handled) return true;
        }

        if (starts_with(name, "air.interpolate_")) {
            auto stem_is = [&name](const char *s) -> bool {
                const size_t n = std::strlen(s);
                return name.size() >= n && name.compare(0, n, s) == 0 &&
                       (name.size() == n || name[n] == '.');
            };
            enum { kAtCenter, kAtCentroid, kAtSample, kAtOffset } at = kAtCenter;
            unsigned imode = INTERP_MODE_SMOOTH;
            if (stem_is("air.interpolate_center_perspective")) {
                at = kAtCenter;
            } else if (stem_is("air.interpolate_center_no_perspective")) {
                at = kAtCenter;
                imode = INTERP_MODE_NOPERSPECTIVE;
            } else if (stem_is("air.interpolate_centroid_perspective")) {
                at = kAtCentroid;
            } else if (stem_is("air.interpolate_centroid_no_perspective")) {
                at = kAtCentroid;
                imode = INTERP_MODE_NOPERSPECTIVE;
            } else if (stem_is("air.interpolate_sample_perspective")) {
                at = kAtSample;
            } else if (stem_is("air.interpolate_sample_no_perspective")) {
                at = kAtSample;
                imode = INTERP_MODE_NOPERSPECTIVE;
            } else if (stem_is("air.interpolate_offset_perspective")) {
                at = kAtOffset;
            } else if (stem_is("air.interpolate_offset_no_perspective")) {
                at = kAtOffset;
                imode = INTERP_MODE_NOPERSPECTIVE;
            } else {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(pull_model: " + name + ")");
            }
            if (entry_.stage != AirStage::Fragment) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(pull_model: non-fragment stage: " + name + ")");
            }
            if (args.empty() || !args[0].is_ptr || args[0].ptr.kind != PtrKind::InterpolantHandle) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(pull_model: non-interpolant handle: " + name + ")");
            }
            auto hit = frag_input_handles_.find(args[0].ptr.metal_index);
            if (hit == frag_input_handles_.end()) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(pull_model: unknown interpolant handle: " + name + ")");
            }
            const FragInputHandleInfo &h = hit->second;
            uint32_t nc = 1, bs = 32;
            bool fp = false;
            if (!get_vec_info(inst.type_id, nc, bs, fp) || !fp ||
                (bs != 16u && bs != 32u) || nc < 1u || nc > 4u) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(pull_model: result type: " + name + ")");
            }
            if (nc != h.nc || bs != h.bs) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(pull_model: handle/result type mismatch: " + name + ")");
            }
            const unsigned expected_mode = (h.interp == AirInterpMode::NoPerspective)
                                               ? INTERP_MODE_NOPERSPECTIVE
                                               : INTERP_MODE_SMOOTH;
            if (imode != expected_mode) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "UNSUPPORTED(pull_model: handle/suffix interp mismatch: " + name + ")");
            }
            nir_def *bary = nullptr;
            if (at == kAtCenter) {
                struct _nir_load_barycentric_pixel_indices bi{};
                bi.interp_mode = imode;
                bary = _nir_build_load_barycentric_pixel(&b_, 32, bi);
            } else if (at == kAtCentroid) {
                struct _nir_load_barycentric_centroid_indices bi{};
                bi.interp_mode = imode;
                bary = _nir_build_load_barycentric_centroid(&b_, 32, bi);
            } else if (at == kAtSample) {
                if (args.size() < 2 || !args[1].ssa) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                "UNSUPPORTED(pull_model: missing sample id: " + name + ")");
                }
                struct _nir_load_barycentric_at_sample_indices si{};
                si.interp_mode = imode;
                bary = _nir_build_load_barycentric_at_sample(&b_, 32, as_u32(args[1].ssa), si);
            } else {
                if (args.size() < 2 || !args[1].ssa || args[1].ssa->num_components != 2 ||
                    args[1].ssa->bit_size != 32) {
                    return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                "UNSUPPORTED(pull_model: bad offset operand: " + name + ")");
                }
                struct _nir_load_barycentric_at_offset_indices oi{};
                oi.interp_mode = imode;
                bary = _nir_build_load_barycentric_at_offset(&b_, 32, args[1].ssa, oi);
            }
            const uint32_t load_bs = (compiler_opts_.widen_io_to_32 && bs < 32u) ? 32u : bs;
            struct _nir_load_interpolated_input_indices idx{};
            idx.base = static_cast<int>(h.loc);
            idx.component = 0;
            idx.dest_type = static_cast<nir_alu_type>(nir_type_float | load_bs);
            idx.io_semantics.location = h.vslot;
            idx.io_semantics.num_slots = 1;
            nir_def *raw = _nir_build_load_interpolated_input(&b_, nc, load_bs, bary, nir_imm_int(&b_, 0), idx);
            out.ssa = (load_bs != bs) ? nir_f2f16(&b_, raw) : raw;
            b_.shader->num_inputs = std::max(b_.shader->num_inputs, h.loc + 1u);
            return true;
        }

        // No-op LLVM metadata/lifetime/hint intrinsics
        if (starts_with(name, "llvm.lifetime.") || starts_with(name, "llvm.dbg.") ||
            starts_with(name, "llvm.assume") || starts_with(name, "llvm.experimental.noalias") ||
            starts_with(name, "air.alias") || starts_with(name, "llvm.va_start") ||
            starts_with(name, "llvm.va_end") || name == "llvm.agx3.yield") {
            return true;
        }
        if (name == "air.os_log") return lower_os_log(args);

        // Function constant predicates
        if (name == "air.is_function_constant_defined") {
            if (args.empty() || !args[0].is_ptr || args[0].ptr.kind != PtrKind::FuncConstGlobal) {
                out.ssa = nir_imm_false(&b_);
                return true;
            }
            const bool defined = cur_func_constants_->find(args[0].ptr.fc_index) != cur_func_constants_->end();
            out.ssa = nir_imm_bool(&b_, defined);
            return true;
        }
        if (starts_with(name, "air.normalize_function_constant_predicate")) {
            if (!args.empty() && args[0].ssa) {
                nir_def *nz = (args[0].ssa->bit_size == 1u)
                                  ? args[0].ssa
                                  : nir_ine_imm(&b_, args[0].ssa, 0);
                uint32_t nc = 1, bs = args[0].ssa->bit_size;
                bool fp = false;
                get_vec_info(inst.type_id, nc, bs, fp);
                out.ssa = (bs == 1u) ? nz : nir_b2iN(&b_, nz, bs);
                return true;
            }
        }
        if (name == "air.get_read_sampler") {
            out.is_ptr = true;
            out.ptr.kind = PtrKind::Sampler;
            out.ptr.metal_index = 0;
            out.ptr.desc_slot = compact_direct_samp_slot_[0];
            return true;
        }

        // Memory intrinsics: llvm.memcpy / llvm.memmove / llvm.memset (constant size)
        if ((starts_with(name, "llvm.memcpy.") || starts_with(name, "llvm.memmove.")) &&
            args.size() >= 3 && args[0].is_ptr && args[1].is_ptr) {
            const AirConstant *len_c = cur_mod_->lookup_constant(cur_fn_, inst.operands[2]);
            if (!len_c || len_c->kind != ValueKind::ConstInt || len_c->int_val > 4096) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " with non-constant or >4KB length");
            }
            uint32_t i32_tid = 0;
            for (uint32_t t = 0; t < cur_mod_->types.size(); ++t) {
                if (cur_mod_->types[t].kind == TypeKind::Integer && cur_mod_->types[t].bit_width == 32) { i32_tid = t; break; }
            }
            uint32_t i8_tid = 0;
            for (uint32_t t = 0; t < cur_mod_->types.size(); ++t) {
                if (cur_mod_->types[t].kind == TypeKind::Integer && cur_mod_->types[t].bit_width == 8) { i8_tid = t; break; }
            }
            auto add_off = [&](nir_def *base, uint32_t o) -> nir_def * {
                if (!base) return nir_imm_int(&b_, static_cast<int>(o));
                return (o > 0) ? nir_iadd_imm(&b_, base, static_cast<int>(o)) : base;
            };
            const uint32_t nbytes = static_cast<uint32_t>(len_c->int_val);
            const PointerRef &dst_p = args[0].ptr;
            const PointerRef &src_p = args[1].ptr;

            // Handle copying opaque resource handles (array<texture2d/sampler/buffer, N>, Texture, Sampler)
            // into LocalAlloca without erroneously attempting scalar i32 loads from PtrKind::Texture!
            if (dst_p.kind == PtrKind::LocalAlloca && dst_p.local_var &&
                (src_p.kind == PtrKind::Texture || src_p.kind == PtrKind::Sampler || src_p.is_resource_array_ptr)) {
                for (uint32_t off = 0; off + 8u <= nbytes; off += 8u) {
                    AirVal ev{};
                    ev.is_ptr = true;
                    if (src_p.is_resource_array_ptr) {
                        nir_def *soff = add_off(src_p.byte_offset, off);
                        ev.ptr = resolve_resource_array_ptr_load(src_p, soff, 0u);
                    } else {
                        ev.ptr = src_p;
                        ev.ptr.byte_offset = nir_imm_int(&b_, 0);
                    }
                    PointerRef dp = dst_p;
                    dp.byte_offset = add_off(dp.byte_offset, off);
                    if (!lower_store(dp, ev, 8)) return false;
                }
                return true;
            }

            // Preserve tracked pointer slots when copying from LocalAlloca or ArgumentBuffer into LocalAlloca.
            if (dst_p.kind == PtrKind::LocalAlloca && dst_p.local_var &&
                src_p.kind == PtrKind::LocalAlloca && src_p.local_var) {
                nir_def *soff = src_p.byte_offset ? src_p.byte_offset : nir_imm_int(&b_, 0);
                uint64_t sbo = 0;
                if (eval_const_u64(soff, sbo)) {
                    if (auto vit = local_alloca_ptrs_.find(src_p.local_var); vit != local_alloca_ptrs_.end()) {
                        std::vector<std::pair<uint64_t, LocalPtrSlot>> to_copy;
                        for (const auto &[slot_off, lps] : vit->second) {
                            if (slot_off >= sbo && slot_off < sbo + nbytes && !lps.bases.empty()) {
                                to_copy.push_back({slot_off - sbo, lps});
                            }
                        }
                        for (const auto &[rel_off, lps] : to_copy) {
                            AirVal ev{};
                            ev.is_ptr = true;
                            ev.ptr = load_local_ptr_slot(lps, 0u);
                            PointerRef dp = dst_p;
                            dp.byte_offset = add_off(dp.byte_offset, static_cast<uint32_t>(rel_off));
                            if (!lower_store(dp, ev, 8)) return false;
                        }
                    }
                }
            } else if (!opts_.tier2_argbuf && dst_p.kind == PtrKind::LocalAlloca && dst_p.local_var &&
                       src_p.kind == PtrKind::ArgumentBuffer && src_p.argbuf_fields) {
                nir_def *soff = src_p.byte_offset ? src_p.byte_offset : nir_imm_int(&b_, 0);
                uint64_t sbo = 0;
                if (eval_const_u64(soff, sbo)) {
                    for (const auto &f : *src_p.argbuf_fields) {
                        if (f.kind == AirArgKind::Unknown) continue;
                        const uint32_t min_span = std::max(1u, f.array_length) * 8u;
                        const uint32_t span = std::max(min_span, f.byte_size);
                        for (uint32_t foff = f.byte_offset; foff + 8u <= f.byte_offset + span; foff += 8u) {
                            if (foff >= sbo && foff < sbo + nbytes) {
                                PointerRef resolved;
                                if (resolve_argbuf_ptr_field(src_p, foff, 0u, resolved, true)) {
                                    AirVal ev{};
                                    ev.is_ptr = true;
                                    ev.ptr = std::move(resolved);
                                    PointerRef dp = dst_p;
                                    dp.byte_offset = add_off(dp.byte_offset, static_cast<uint32_t>(foff - sbo));
                                    if (!lower_store(dp, ev, 8)) return false;
                                }
                            }
                        }
                    }
                }
            }

            uint32_t off = 0;
            while (off + 4 <= nbytes) {
                PointerRef dp = args[0].ptr; dp.byte_offset = add_off(dp.byte_offset, off);
                PointerRef sp = args[1].ptr; sp.byte_offset = add_off(sp.byte_offset, off);
                AirVal tmp;
                if (!lower_load(sp, i32_tid, 4, tmp) || !lower_store(dp, tmp, 4)) return false;
                off += 4;
            }
            while (off < nbytes) {
                PointerRef dp = args[0].ptr; dp.byte_offset = add_off(dp.byte_offset, off);
                PointerRef sp = args[1].ptr; sp.byte_offset = add_off(sp.byte_offset, off);
                AirVal tmp;
                if (!lower_load(sp, i8_tid, 1, tmp) || !lower_store(dp, tmp, 1)) return false;
                off += 1;
            }
            return true;
        }
        if (starts_with(name, "llvm.memset.") && args.size() >= 3 && args[0].is_ptr && args[1].ssa) {
            const AirConstant *len_c = cur_mod_->lookup_constant(cur_fn_, inst.operands[2]);
            if (!len_c || len_c->kind != ValueKind::ConstInt || len_c->int_val > 4096) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " with non-constant or >4KB length");
            }
            uint32_t i8_tid = 0;
            for (uint32_t t = 0; t < cur_mod_->types.size(); ++t) {
                if (cur_mod_->types[t].kind == TypeKind::Integer && cur_mod_->types[t].bit_width == 8) { i8_tid = t; break; }
            }
            AirVal bv; bv.type_id = i8_tid; bv.ssa = args[1].ssa;
            for (uint32_t off = 0; off < static_cast<uint32_t>(len_c->int_val); ++off) {
                PointerRef dp = args[0].ptr;
                dp.byte_offset = dp.byte_offset
                                     ? (off ? nir_iadd_imm(&b_, dp.byte_offset, static_cast<int>(off)) : dp.byte_offset)
                                     : nir_imm_int(&b_, static_cast<int>(off));
                if (!lower_store(dp, bv, 1)) return false;
            }
            return true;
        }

        // Discard / derivatives (fragment)
        if (name == "air.discard_fragment") {
            meta_.uses_discard = true;
            nir_demote(&b_);
            return true;
        }
        // Widen FP16 derivatives to FP32 when requested by compiler options;
        // widen FP16 inputs to FP32 before taking derivatives and narrow back, and use
        // fine derivatives in fragment shaders (matching Metal dfdx/dfdy semantics).
        const bool derivative_x = starts_with(name, "air.dfdx.") || starts_with(name, "air.fast_dfdx.");
        const bool derivative_y = starts_with(name, "air.dfdy.") || starts_with(name, "air.fast_dfdy.");
        if ((derivative_x || derivative_y || starts_with(name, "air.fwidth.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *value = args[0].ssa;
            const bool widen_f16 = compiler_opts_.widen_f16_derivs && (value->bit_size == 16);
            nir_def *src = widen_f16 ? nir_f2f32(&b_, value) : value;
            const bool fine = (entry_.stage == AirStage::Fragment);
            nir_def *deriv = nullptr;
            if (derivative_x) {
                deriv = fine ? nir_ddx_fine(&b_, src) : nir_ddx(&b_, src);
            } else if (derivative_y) {
                deriv = fine ? nir_ddy_fine(&b_, src) : nir_ddy(&b_, src);
            } else {
                nir_def *dx = fine ? nir_ddx_fine(&b_, src) : nir_ddx(&b_, src);
                nir_def *dy = fine ? nir_ddy_fine(&b_, src) : nir_ddy(&b_, src);
                deriv = nir_fadd(&b_, nir_fabs(&b_, dx), nir_fabs(&b_, dy));
            }
            out.ssa = widen_f16 ? nir_f2f16(&b_, deriv) : deriv;
            return true;
        }

        // Workgroup / SIMD barriers:
        // Apple AIR (verified on macOS 27.3):
        //   air.wg.barrier(i32 %mem_flags, i32 %mem_order, i32 %scope)  [or legacy 2-arg (mem_flags, scope)]
        //   air.simdgroup.barrier(i32 %mem_flags, i32 %mem_order, i32 %scope)
        //   mem_flags: 0=none, 1=device, 2=threadgroup, 4=texture, 8=imageblock, 16=object_data
        //   mem_order: 0=relaxed, 2=acquire, 3=release, 4=acq_rel, 5=seq_cst
        //   scope:     0=thread, 1=threadgroup, 2=device, 3=system, 4=simdgroup
        auto decode_air_barrier_args = [&](mesa_scope default_scope,
                                           nir_variable_mode &out_modes,
                                           nir_memory_semantics &out_sem,
                                           mesa_scope &out_scope) {
            // mem_flags (arg 0)
            uint64_t mf = 0;
            if (!args.empty() && args[0].ssa && eval_const_u64(args[0].ssa, mf)) {
                unsigned m = 0u;
                if (mf & 1u)  m |= nir_var_mem_ssbo | nir_var_mem_global; // mem_device
                if (mf & 2u)  m |= nir_var_mem_shared;                    // mem_threadgroup
                if (mf & 4u)  m |= nir_var_image;                         // mem_texture
                if (mf & 8u)  m |= nir_var_mem_shared;                    // mem_threadgroup_imageblock
                if (mf & 16u) m |= nir_var_mem_shared | nir_var_mem_ssbo; // mem_object_data
                out_modes = static_cast<nir_variable_mode>(m);
            } else {
                out_modes = static_cast<nir_variable_mode>(
                    nir_var_mem_shared | nir_var_mem_ssbo | nir_var_mem_global | nir_var_image);
            }

            // mem_order & scope (3-arg: (flags, order, scope); legacy 2-arg: (flags, scope))
            uint64_t order_val = 5u; // default seq_cst
            uint64_t scope_val = 0xFFFFu;
            bool has_scope = false;
            if (args.size() >= 3) {
                if (args[1].ssa) {
                    uint64_t ov = 5u;
                    if (eval_const_u64(args[1].ssa, ov)) order_val = ov;
                }
                if (args[2].ssa) {
                    has_scope = eval_const_u64(args[2].ssa, scope_val);
                }
            } else if (args.size() == 2) {
                if (args[1].ssa) {
                    has_scope = eval_const_u64(args[1].ssa, scope_val);
                }
            }

            switch (order_val) {
                case 0u: out_sem = static_cast<nir_memory_semantics>(0); break;
                case 2u: out_sem = NIR_MEMORY_ACQUIRE; break;
                case 3u: out_sem = NIR_MEMORY_RELEASE; break;
                case 4u:
                case 5u:
                default: out_sem = NIR_MEMORY_ACQ_REL; break;
            }

            if (has_scope) {
                switch (scope_val) {
                    case 0u: out_scope = SCOPE_INVOCATION; break;
                    case 4u: out_scope = SCOPE_SUBGROUP; break;
                    case 1u: out_scope = SCOPE_WORKGROUP; break;
                    case 2u:
                    case 3u: out_scope = SCOPE_DEVICE; break;
                    default: out_scope = default_scope; break;
                }
            } else {
                out_scope = (out_modes & (nir_var_mem_ssbo | nir_var_mem_global | nir_var_image))
                                ? SCOPE_DEVICE
                                : default_scope;
            }
        };

        if (name == "air.wg.barrier" || name == "air.simdgroup.barrier") {
            struct _nir_barrier_indices idx{};
            const bool is_simd = (name == "air.simdgroup.barrier");
            if (is_simd) meta_.uses_subgroups = true;
            if (legacy_v34_mode()) {
                idx.execution_scope = is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
                idx.memory_scope = is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
                idx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
                idx.memory_modes = static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_ssbo | nir_var_image);
                _nir_build_barrier(&b_, idx);
                return true;
            }
            nir_variable_mode modes = static_cast<nir_variable_mode>(0);
            nir_memory_semantics sem = static_cast<nir_memory_semantics>(0);
            mesa_scope mscope = is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
            decode_air_barrier_args(is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP, modes, sem, mscope);
            idx.execution_scope = is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
            if (modes != 0 && sem != 0 && mscope > SCOPE_INVOCATION) {
                idx.memory_scope = mscope;
                idx.memory_semantics = sem;
                idx.memory_modes = modes;
            } else {
                idx.memory_scope = SCOPE_NONE;
                idx.memory_semantics = static_cast<nir_memory_semantics>(0);
                idx.memory_modes = static_cast<nir_variable_mode>(0);
            }
            _nir_build_barrier(&b_, idx);
            return true;
        }

        // Visible function table lookup: ptr @air.get_function_pointer_visible_function_table(ptr %vft, i32 %idx)
        if (name == "air.get_function_pointer_visible_function_table") {
            if (args.size() >= 1 && args[0].is_ptr && args[0].ptr.kind == PtrKind::PredicatedOff) {
                out.is_ptr = true;
                out.ptr.kind = PtrKind::PredicatedOff;
                out.ptr.byte_offset = nir_imm_int(&b_, 0);
                return true;
            }
            if (args.size() < 2 || !args[0].is_ptr || args[0].ptr.kind != PtrKind::VisibleFuncTable || !args[1].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid operands");
            }
            nir_def *vidx = as_u32(args[1].ssa);
            out.is_ptr = true;
            out.ptr.kind = PtrKind::VisibleFuncPtr;
            out.ptr.vft_location = args[0].ptr.vft_location;
            out.ptr.vft_index = vidx;
            out.ptr.byte_offset = vidx;
            return true;
        }

        // Null texture helpers: air.get_null_texture_* / air.is_null_texture_*
        if (starts_with(name, "air.get_null_texture_")) {
            out.is_ptr = true;
            out.ptr.kind = PtrKind::Texture;
            out.ptr.is_null_tex = true;
            out.ptr.null_tex_cond = nir_imm_true(&b_);
            out.ptr.byte_offset = nir_imm_int(&b_, 0);
            return true;
        }
        if (starts_with(name, "air.is_null_texture_")) {
            // null pointer check: Check null_tex_cond BEFORE recursing into Selected leaves so 3-way texture
            // PHIs (T0, T1, null) properly report true when null!
            auto eval_tex_is_null = [&](auto &self, const PointerRef &tp) -> nir_def * {
                if (tp.null_tex_cond) return tp.null_tex_cond;
                if (tp.kind == PtrKind::Selected && tp.sel_cond && tp.sel_true && tp.sel_false) {
                    return nir_bcsel(&b_, tp.sel_cond, self(self, *tp.sel_true), self(self, *tp.sel_false));
                }
                return nir_imm_bool(&b_, tp.is_null_tex || tp.kind == PtrKind::Invalid || tp.kind == PtrKind::PredicatedOff);
            };
            if (!args.empty() && args[0].is_ptr) {
                out.ssa = eval_tex_is_null(eval_tex_is_null, args[0].ptr);
            } else {
                out.ssa = nir_imm_true(&b_);
            }
            return true;
        }

        // Render-target raster sample count query (MSL get_num_samples() -> air.get_num_samples{.i32,.i16})
        if (name == "air.get_num_samples.i32" || name == "air.get_num_samples.i16" ||
            name == "air.get_num_samples") {
            const uint32_t raw_ns = opts_.single_sample
                ? 1u
                : ((opts_.raster_sample_count > 1u) ? opts_.raster_sample_count : 1u);
            const uint32_t ns = (raw_ns == 2u || raw_ns == 4u || raw_ns == 8u) ? raw_ns : 1u;
            out.ssa = (name == "air.get_num_samples.i16")
                ? nir_imm_intN_t(&b_, ns, 16)
                : nir_imm_int(&b_, static_cast<int>(ns));
            return true;
        }
        // Render-target MSAA sample position query (MSL get_sample_position(uint) -> float2 in [0, 1]^2)
        if ((name == "air.get_sample_position" || starts_with(name, "air.get_sample_position.")) &&
            !args.empty() && args[0].ssa) {
            const uint32_t raw_ns = opts_.single_sample
                ? 1u
                : ((opts_.raster_sample_count > 1u) ? opts_.raster_sample_count : 1u);
            const uint32_t ns = (raw_ns == 2u || raw_ns == 4u || raw_ns == 8u) ? raw_ns : 1u;
            nir_def *idx = nir_umin(&b_, nir_u2u32(&b_, args[0].ssa),
                                    nir_imm_int(&b_, static_cast<int>(ns - 1u)));
            nir_def *tbl = make_bindless_handle(stage_desc_set(), kGmStageTableSlot);
            struct _nir_load_ubo_indices li{};
            li.align_mul = 8;
            li.range_base = kGmStageTableSamplePositionsBase;
            li.range = 8u * 8u;
            nir_def *pos = _nir_build_load_ubo(
                &b_, 2, 32, tbl,
                nir_iadd_imm(&b_, nir_ishl_imm(&b_, idx, 3), kGmStageTableSamplePositionsBase), li);
            uint32_t dnc = 2, dbs = 32; bool dfp = true;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            out.ssa = (dbs == 16u) ? nir_f2f16(&b_, pos) : pos;
            return true;
        }

        // Texture, depth-texture & image operations
        if (starts_with(name, "air.fence_texture_")) {
            struct _nir_barrier_indices idx{};
            idx.execution_scope = SCOPE_NONE;
            idx.memory_scope = SCOPE_DEVICE;
            idx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
            idx.memory_modes = static_cast<nir_variable_mode>(nir_var_image | nir_var_mem_ssbo);
            _nir_build_barrier(&b_, idx);
            return true;
        }
        if (starts_with(name, "air.sample_texture_") || starts_with(name, "air.sample_depth_") ||
            starts_with(name, "air.sample_compare_") ||
            starts_with(name, "air.read_texture_") || starts_with(name, "air.read_depth_") ||
            starts_with(name, "air.write_texture_") ||
            starts_with(name, "air.atomic_fetch_") ||
            starts_with(name, "air.atomic_exchange_explicit_texture_") ||
            starts_with(name, "air.atomic_compare_exchange_weak_explicit_texture_") ||
            starts_with(name, "air.gather_") ||
            starts_with(name, "air.get_width_texture_") || starts_with(name, "air.get_width_depth_") ||
            starts_with(name, "air.get_height_texture_") || starts_with(name, "air.get_height_depth_") ||
            starts_with(name, "air.get_depth_texture_") ||
            starts_with(name, "air.get_array_size_texture_") || starts_with(name, "air.get_array_size_depth_") ||
            starts_with(name, "air.get_num_mip_levels_texture_") || starts_with(name, "air.get_num_mip_levels_depth_") ||
            starts_with(name, "air.get_num_samples_texture_") || starts_with(name, "air.get_num_samples_depth_") ||
            starts_with(name, "air.calculate_clamped_lod_") || starts_with(name, "air.calculate_unclamped_lod_")) {
            return lower_texture_call(name, inst, args, out);
        }

        // Conversions
        if (starts_with(name, "air.convert.") && !args.empty() && args[0].ssa) {
            nir_def *r = lower_air_convert(name, args[0].ssa);
            if (!r) return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported air.convert variant: " + name);
            out.ssa = r;
            return true;
        }

        // Pack / Unpack helpers (both air.unpack.unorm4x8.* and air.unpack.unorm.4x8.* spellings).
        // Honor inst.type_id for 16-bit half outputs; when allow_fp16 is disabled, round through
        // f16 -> f32 so value precision matches half while keeping 32-bit SSA consistency.
        auto finalize_unpack_result = [&](nir_def *v) -> nir_def * {
            uint32_t dnc = 1, dbs = 32; bool dfp = true;
            const bool has_ty = get_vec_info(inst.type_id, dnc, dbs, dfp);
            const bool is_half_ty =
                (inst.type_id < cur_mod_->types.size()) &&
                (cur_mod_->types[inst.type_id].kind == TypeKind::Half ||
                 (cur_mod_->types[inst.type_id].kind == TypeKind::Vector &&
                  cur_mod_->types[inst.type_id].elem_type < cur_mod_->types.size() &&
                  cur_mod_->types[cur_mod_->types[inst.type_id].elem_type].kind == TypeKind::Half));
            const bool want_half_prec = is_half_ty || contains(name, "f16");
            if ((has_ty && dbs == 16u) || (!has_ty && want_half_prec && opts_.allow_fp16)) {
                return nir_f2f16(&b_, v);
            }
            if (want_half_prec) {
                return nir_f2f32(&b_, nir_f2f16(&b_, v));
            }
            return v;
        };
        if ((starts_with(name, "air.unpack.unorm.rgb10a2.") || starts_with(name, "air.unpack.unorm10a2.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *u = as_u32(args[0].ssa);
            nir_def *c0 = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, u, 0x3FF)), 1.0 / 1023.0);
            nir_def *c1 = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, nir_ushr_imm(&b_, u, 10), 0x3FF)), 1.0 / 1023.0);
            nir_def *c2 = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, nir_ushr_imm(&b_, u, 20), 0x3FF)), 1.0 / 1023.0);
            nir_def *c3 = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_ushr_imm(&b_, u, 30)), 1.0 / 3.0);
            nir_def *v = nir_vec4(&b_, c0, c1, c2, c3);
            out.ssa = finalize_unpack_result(v);
            return true;
        }
        if ((starts_with(name, "air.pack.unorm.rgb10a2.") || starts_with(name, "air.pack.unorm10a2.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            nir_def *r = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 0)), 1023.0)));
            nir_def *g = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 1)), 1023.0)));
            nir_def *bl = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 2)), 1023.0)));
            nir_def *a = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 3)), 3.0)));
            out.ssa = nir_ior(&b_, nir_ior(&b_, r, nir_ishl_imm(&b_, g, 10)),
                              nir_ior(&b_, nir_ishl_imm(&b_, bl, 20), nir_ishl_imm(&b_, a, 30)));
            return true;
        }
        if ((starts_with(name, "air.unpack.unorm.4x8.") || starts_with(name, "air.unpack.unorm4x8.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = nir_unpack_unorm_4x8(&b_, as_u32(args[0].ssa));
            out.ssa = finalize_unpack_result(v);
            return true;
        }
        if ((starts_with(name, "air.pack.unorm.4x8.") || starts_with(name, "air.pack.unorm4x8.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            out.ssa = nir_pack_unorm_4x8(&b_, v);
            return true;
        }
        if ((starts_with(name, "air.unpack.snorm.4x8.") || starts_with(name, "air.unpack.snorm4x8.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = nir_unpack_snorm_4x8(&b_, as_u32(args[0].ssa));
            out.ssa = finalize_unpack_result(v);
            return true;
        }
        if ((starts_with(name, "air.pack.snorm.4x8.") || starts_with(name, "air.pack.snorm4x8.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            out.ssa = nir_pack_snorm_4x8(&b_, v);
            return true;
        }
        if ((starts_with(name, "air.unpack.unorm.2x16.") || starts_with(name, "air.unpack.unorm2x16.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = nir_unpack_unorm_2x16(&b_, as_u32(args[0].ssa));
            out.ssa = finalize_unpack_result(v);
            return true;
        }
        if ((starts_with(name, "air.pack.unorm.2x16.") || starts_with(name, "air.pack.unorm2x16.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            out.ssa = nir_pack_unorm_2x16(&b_, v);
            return true;
        }
        if ((starts_with(name, "air.unpack.snorm.2x16.") || starts_with(name, "air.unpack.snorm2x16.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = nir_unpack_snorm_2x16(&b_, as_u32(args[0].ssa));
            out.ssa = finalize_unpack_result(v);
            return true;
        }
        if ((starts_with(name, "air.pack.snorm.2x16.") || starts_with(name, "air.pack.snorm2x16.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            out.ssa = nir_pack_snorm_2x16(&b_, v);
            return true;
        }
        if ((starts_with(name, "air.pack.unorm.rgb565.") || starts_with(name, "air.pack.unorm565.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            nir_def *r = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 0)), 31.0)));
            nir_def *g = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 1)), 63.0)));
            nir_def *bl = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 2)), 31.0)));
            nir_def *packed = nir_ior(&b_, r, nir_ior(&b_, nir_ishl_imm(&b_, g, 5), nir_ishl_imm(&b_, bl, 11)));
            uint32_t dnc = 1, dbs = 16; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            out.ssa = (dbs == 16) ? nir_u2u16(&b_, packed) : packed;
            return true;
        }
        if ((starts_with(name, "air.unpack.unorm.rgb565.") || starts_with(name, "air.unpack.unorm565.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *u = as_u32(args[0].ssa);
            nir_def *r = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, u, 0x1F)), 1.0 / 31.0);
            nir_def *g = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, nir_ushr_imm(&b_, u, 5), 0x3F)), 1.0 / 63.0);
            nir_def *bl = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, nir_ushr_imm(&b_, u, 11), 0x1F)), 1.0 / 31.0);
            nir_def *v = nir_vec3(&b_, r, g, bl);
            out.ssa = finalize_unpack_result(v);
            return true;
        }

        // Memory fence & device-coherent load/store
        if (name == "air.atomic.fence") {
            if (legacy_v34_mode()) {
                struct _nir_barrier_indices idx{};
                idx.execution_scope = SCOPE_NONE;
                idx.memory_scope = SCOPE_DEVICE;
                idx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
                idx.memory_modes = static_cast<nir_variable_mode>(nir_var_mem_ssbo | nir_var_mem_shared | nir_var_image);
                _nir_build_barrier(&b_, idx);
                return true;
            }
            nir_variable_mode modes = static_cast<nir_variable_mode>(0);
            nir_memory_semantics sem = static_cast<nir_memory_semantics>(0);
            mesa_scope mscope = SCOPE_DEVICE;
            decode_air_barrier_args(SCOPE_DEVICE, modes, sem, mscope);
            if (modes == 0 || sem == 0 || mscope <= SCOPE_INVOCATION) {
                return true; // mem_none / memory_order_relaxed / thread scope -> no-op
            }
            struct _nir_barrier_indices idx{};
            idx.execution_scope = SCOPE_NONE;
            idx.memory_scope = mscope;
            idx.memory_semantics = sem;
            idx.memory_modes = modes;
            _nir_build_barrier(&b_, idx);
            return true;
        }
        if ((starts_with(name, "air.store.device_coherent.") ||
             starts_with(name, "air.store.system_coherent.")) && args.size() >= 2) {
            const auto coh = static_cast<enum gl_access_qualifier>(ACCESS_COHERENT | ACCESS_VOLATILE);
            if (args[0].is_ptr) return lower_store(args[0].ptr, args[1], 4, coh);
            if (args[1].is_ptr) return lower_store(args[1].ptr, args[0], 4, coh);
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing pointer");
        }
        if ((starts_with(name, "air.load.device_coherent.") ||
             starts_with(name, "air.load.system_coherent.")) && !args.empty() && args[0].is_ptr) {
            const auto coh = static_cast<enum gl_access_qualifier>(ACCESS_COHERENT | ACCESS_VOLATILE);
            return lower_load(args[0].ptr, inst.type_id, 4, out, 0u, coh);
        }
        if ((starts_with(name, "llvm.fshl.") || starts_with(name, "llvm.fshr.")) &&
            args.size() >= 3 && args[0].ssa && args[1].ssa && args[2].ssa) {
            const bool is_left = starts_with(name, "llvm.fshl.");
            nir_def *a = args[0].ssa;
            nir_def *bv = args[1].ssa;
            const uint32_t w = a->bit_size;
            nir_def *s = nir_iand_imm(&b_, args[2].ssa, static_cast<int64_t>(w - 1u));
            nir_def *inv_s = nir_isub(&b_, nir_imm_intN_t(&b_, w, s->bit_size), s);
            nir_def *s32 = as_u32(s);
            nir_def *inv32 = as_u32(inv_s);
            nir_def *shifted = is_left
                                   ? nir_ior(&b_, nir_ishl(&b_, a, s32), nir_ushr(&b_, bv, inv32))
                                   : nir_ior(&b_, nir_ishl(&b_, a, inv32), nir_ushr(&b_, bv, s32));
            out.ssa = nir_bcsel(&b_, nir_ieq_imm(&b_, s, 0), is_left ? a : bv, shifted);
            return true;
        }

        // Atomics: air.atomic.global.<op>.* / air.atomic.local.<op>.*
        if (starts_with(name, "air.atomic.global.") || starts_with(name, "air.atomic.local.")) {
            const bool is_local = starts_with(name, "air.atomic.local.");
            if (args.empty() || !args[0].is_ptr) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing pointer");
            }
            const PointerRef &ptr = args[0].ptr;
            const nir_variable_mode atom_modes =
                is_local ? nir_var_mem_shared
                         : static_cast<nir_variable_mode>(nir_var_mem_ssbo | nir_var_mem_global);
            auto decode_atomic_sync = [&](size_t order_idx, size_t fail_order_idx, size_t scope_idx,
                                          bool &want_release, bool &want_acquire, mesa_scope &mscope) {
                uint64_t ord = 0u;
                if (order_idx < args.size() && args[order_idx].ssa) {
                    if (!eval_const_u64(args[order_idx].ssa, ord)) ord = 5u;
                }
                uint64_t ford = 0u;
                if (fail_order_idx < args.size() && args[fail_order_idx].ssa) {
                    if (!eval_const_u64(args[fail_order_idx].ssa, ford)) ford = 5u;
                }
                want_release = (ord == 3u || ord == 4u || ord == 5u);
                want_acquire = (ord == 2u || ord == 4u || ord == 5u) ||
                               (ford == 2u || ford == 4u || ford == 5u);
                mscope = is_local ? SCOPE_WORKGROUP : SCOPE_DEVICE;
                uint64_t sc = 0xFFFFu;
                if (scope_idx < args.size() && args[scope_idx].ssa && eval_const_u64(args[scope_idx].ssa, sc)) {
                    switch (sc) {
                        case 0u: mscope = SCOPE_INVOCATION; break;
                        case 4u: mscope = SCOPE_SUBGROUP; break;
                        case 1u: mscope = SCOPE_WORKGROUP; break;
                        case 2u:
                        case 3u: mscope = SCOPE_DEVICE; break;
                        default: break;
                    }
                }
            };
            auto emit_atomic_barrier = [&](bool is_release, mesa_scope mscope) {
                if (mscope <= SCOPE_INVOCATION) return;
                struct _nir_barrier_indices bidx{};
                bidx.execution_scope = SCOPE_NONE;
                bidx.memory_scope = mscope;
                bidx.memory_modes = atom_modes;
                bidx.memory_semantics = static_cast<nir_memory_semantics>(
                    is_release ? (NIR_MEMORY_RELEASE | NIR_MEMORY_MAKE_AVAILABLE)
                               : (NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE));
                _nir_build_barrier(&b_, bidx);
            };

            if (contains(name, ".load.")) {
                bool rel = false, acq = false; mesa_scope mscope = SCOPE_DEVICE;
                decode_atomic_sync(1u, SIZE_MAX, 2u, rel, acq, mscope);
                const auto lacc = static_cast<enum gl_access_qualifier>(ACCESS_COHERENT | ACCESS_VOLATILE);
                if (!lower_load(ptr, inst.type_id, 4, out, 0u, lacc)) return false;
                if (acq) emit_atomic_barrier(false, mscope);
                return true;
            }
            if (contains(name, ".store.") && args.size() >= 2) {
                bool rel = false, acq = false; mesa_scope mscope = SCOPE_DEVICE;
                decode_atomic_sync(2u, SIZE_MAX, 3u, rel, acq, mscope);
                if (rel) emit_atomic_barrier(true, mscope);
                const auto sacc = static_cast<enum gl_access_qualifier>(ACCESS_COHERENT | ACCESS_VOLATILE);
                return lower_store(ptr, args[1], 4, sacc);
            }
            if (contains(name, ".cmpxchg.")) {
                bool rel = false, acq = false; mesa_scope mscope = SCOPE_DEVICE;
                decode_atomic_sync(3u, 4u, 5u, rel, acq, mscope);
                // AIR compare-exchange-weak takes a pointer to the expected value:
                //   (ptr addrspace(1) addr, ptr expected, i32 desired, order, order, scope, volatile)
                // Load *expected, run the hardware CAS, then write the observed value back to
                // *expected (matching the LLVM/AIR cmpxchg compare-pointer contract).
                if (args.size() >= 3 && args[1].is_ptr && args[2].ssa) {
                    AirVal expected;
                    if (!lower_load(args[1].ptr, inst.type_id, 4, expected)) return false;
                    if (!expected.ssa) {
                        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing expected value");
                    }
                    if (rel) emit_atomic_barrier(true, mscope);
                    nir_def *old = nullptr;
                    if (!lower_atomic_cmpxchg(ptr, expected.ssa, args[2].ssa, is_local, old, ACCESS_COHERENT))
                        return false;
                    if (acq) emit_atomic_barrier(false, mscope);
                    AirVal observed;
                    observed.type_id = inst.type_id;
                    observed.ssa = old;
                    if (!lower_store(args[1].ptr, observed, 4)) return false;
                    out.ssa = old;
                    return true;
                }
                // Legacy scalar form: (ptr, expected_value, desired_value, ...).
                if (args.size() >= 3 && args[1].ssa && args[2].ssa) {
                    if (rel) emit_atomic_barrier(true, mscope);
                    nir_def *old = nullptr;
                    if (!lower_atomic_cmpxchg(ptr, args[1].ssa, args[2].ssa, is_local, old, ACCESS_COHERENT))
                        return false;
                    if (acq) emit_atomic_barrier(false, mscope);
                    out.ssa = old;
                    return true;
                }
            }
            if (args.size() >= 2 && args[1].ssa) {
                bool rel = false, acq = false; mesa_scope mscope = SCOPE_DEVICE;
                decode_atomic_sync(2u, SIZE_MAX, 3u, rel, acq, mscope);
                const bool is_fp = contains(name, ".f32") || contains(name, ".f16");
                const bool is_s = contains(name, ".s.");
                nir_def *val = args[1].ssa;
                std::string op_str;
                if (contains(name, ".add.")) op_str = "add";
                else if (contains(name, ".sub.")) { op_str = "add"; val = is_fp ? nir_fneg(&b_, val) : nir_ineg(&b_, val); }
                else if (contains(name, ".xchg.") || contains(name, ".exchange.")) op_str = "xchg";
                else if (contains(name, ".and.")) op_str = "and";
                else if (contains(name, ".or."))  op_str = "or";
                else if (contains(name, ".xor.")) op_str = "xor";
                else if (contains(name, ".min.")) op_str = "min";
                else if (contains(name, ".max.")) op_str = "max";
                else return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported atomic intrinsic: " + name);
                const nir_atomic_op aop = map_atomic_op(op_str, is_s, is_fp);
                if (rel) emit_atomic_barrier(true, mscope);
                nir_def *old = nullptr;
                if (!lower_atomic_rmw(ptr, aop, val, is_local, old, ACCESS_COHERENT)) return false;
                if (acq) emit_atomic_barrier(false, mscope);
                out.ssa = old;
                return true;
            }
        }

        // Normalize air.fast_<op> -> air.<op> for math intrinsics
        std::string op = name;
        if (starts_with(op, "air.fast_")) {
            op = "air." + op.substr(9);
        }

        // Math & ALU intrinsics (preserves native FP16 bit_size=16 directly!)
        auto a0 = [&]() -> nir_def * { return (!args.empty() && args[0].ssa) ? args[0].ssa : nullptr; };
        auto a1 = [&]() -> nir_def * { return (args.size() >= 2 && args[1].ssa) ? args[1].ssa : nullptr; };
        auto a2 = [&]() -> nir_def * { return (args.size() >= 3 && args[2].ssa) ? args[2].ssa : nullptr; };

        // Production AIR bfloat16 math intrinsics MUST run before generic FP16/FP32 matchers
        // (promote via nir_bf2f -> FP32 op -> nir_f2bf so 16-bit bfloat bits are never passed to FP16 ALU).
        const bool op_is_bf16 = is_bfloat_type(inst.type_id) || (!args.empty() && is_bfloat_type(args[0].type_id));
        if (op_is_bf16) {
            if ((starts_with(op, "air.fma.") || starts_with(op, "air.mad.") ||
                 starts_with(op, "llvm.fma.") || starts_with(op, "llvm.fmuladd.")) &&
                a0() && a1() && a2()) {
                nir_def *r = nir_ffma_weak(&b_, nir_bf2f(&b_, a0()), nir_bf2f(&b_, a1()), nir_bf2f(&b_, a2()));
                out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, r);
                return true;
            }
            if ((starts_with(op, "air.fabs.") || starts_with(op, "llvm.fabs.")) && a0()) {
                out.ssa = nir_iand(&b_, a0(), nir_imm_intN_t(&b_, 0x7FFFu, 16));
                return true;
            }
            if (starts_with(op, "air.saturate.") && a0()) {
                out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, nir_fsat(&b_, nir_bf2f(&b_, a0())));
                return true;
            }
            if ((starts_with(op, "air.fmin.") || starts_with(op, "llvm.minnum.")) && a0() && a1()) {
                out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, nir_fmin(&b_, nir_bf2f(&b_, a0()), nir_bf2f(&b_, a1())));
                return true;
            }
            if ((starts_with(op, "air.fmax.") || starts_with(op, "llvm.maxnum.")) && a0() && a1()) {
                out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, nir_fmax(&b_, nir_bf2f(&b_, a0()), nir_bf2f(&b_, a1())));
                return true;
            }
            if (starts_with(op, "air.fmin3.") && a0() && a1() && a2()) {
                nir_def *r = nir_fmin(&b_, nir_fmin(&b_, nir_bf2f(&b_, a0()), nir_bf2f(&b_, a1())), nir_bf2f(&b_, a2()));
                out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, r);
                return true;
            }
            if (starts_with(op, "air.fmax3.") && a0() && a1() && a2()) {
                nir_def *r = nir_fmax(&b_, nir_fmax(&b_, nir_bf2f(&b_, a0()), nir_bf2f(&b_, a1())), nir_bf2f(&b_, a2()));
                out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, r);
                return true;
            }
            if (starts_with(op, "air.clamp.") && a0() && a1() && a2()) {
                nir_def *v = nir_fmin(&b_, nir_fmax(&b_, nir_bf2f(&b_, a0()), nir_bf2f(&b_, a1())), nir_bf2f(&b_, a2()));
                out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, v);
                return true;
            }
            if (starts_with(op, "air.mix.") && a0() && a1() && a2()) {
                nir_def *v = nir_flrp(&b_, nir_bf2f(&b_, a0()), nir_bf2f(&b_, a1()), nir_bf2f(&b_, a2()));
                out.ssa = air_to_nir_f32_to_bfloat_rte(&b_, v);
                return true;
            }
            if (starts_with(op, "air.isnan.") && a0()) {
                nir_def *f = nir_bf2f(&b_, a0());
                out.ssa = nir_fneu(&b_, f, f);
                return true;
            }
            if (starts_with(op, "air.isinf.") && a0()) {
                out.ssa = nir_ieq_imm(&b_, nir_iand_imm(&b_, a0(), 0x7FFFu), 0x7F80u);
                return true;
            }
            if (starts_with(op, "air.isfinite.") && a0()) {
                out.ssa = nir_ult_imm(&b_, nir_iand_imm(&b_, a0(), 0x7FFFu), 0x7F80u);
                return true;
            }
        }

        if ((starts_with(name, "air.fast_fma.") || starts_with(name, "llvm.fmuladd.") ||
             starts_with(name, "air.mad.") || starts_with(name, "air.fast_mad.")) && a0() && a1() && a2()) {
            // Fast/contractable MAD -> native hardware fma
            out.ssa = nir_fmad(&b_, a0(), a1(), a2());
            return true;
        }
        if ((starts_with(name, "air.fma.") || starts_with(name, "llvm.fma.")) && a0() && a1() && a2()) {
            // Match Mesa SPIR-V GLSLstd450Fma (vtn_glsl450.c:172): emit nir_ffma_weak so backends with
            // hardware ffma emit fused FMA, while target backend (has_fmad, !has_ffma) lowers cleanly to
            // hardware mad.f16 / mad.f32 without hitting unsupported nir_op_ffma!
            out.ssa = nir_ffma_weak(&b_, a0(), a1(), a2());
            return true;
        }
        if (starts_with(op, "air.saturate.") && a0()) {
            out.ssa = nir_fsat(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.fabs.") || starts_with(op, "llvm.fabs.")) && a0()) {
            out.ssa = nir_fabs(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.fmax.") || starts_with(op, "llvm.maxnum.")) && a0() && a1()) {
            out.ssa = nir_fmax(&b_, a0(), a1());
            return true;
        }
        if ((starts_with(op, "air.fmin.") || starts_with(op, "llvm.minnum.")) && a0() && a1()) {
            out.ssa = nir_fmin(&b_, a0(), a1());
            return true;
        }
        if (starts_with(op, "llvm.maximum.") && a0() && a1()) {
            nir_def *x = a0(), *y = a1();
            nir_def *x_nan = nir_fneu(&b_, x, x);
            nir_def *y_nan = nir_fneu(&b_, y, y);
            out.ssa = nir_bcsel(&b_, x_nan, x, nir_bcsel(&b_, y_nan, y, nir_fmax(&b_, x, y)));
            return true;
        }
        if (starts_with(op, "llvm.minimum.") && a0() && a1()) {
            nir_def *x = a0(), *y = a1();
            nir_def *x_nan = nir_fneu(&b_, x, x);
            nir_def *y_nan = nir_fneu(&b_, y, y);
            out.ssa = nir_bcsel(&b_, x_nan, x, nir_bcsel(&b_, y_nan, y, nir_fmin(&b_, x, y)));
            return true;
        }
        if (starts_with(op, "air.fmax3.") && a0() && a1() && a2()) {
            out.ssa = nir_fmax(&b_, nir_fmax(&b_, a0(), a1()), a2());
            return true;
        }
        if (starts_with(op, "air.fmin3.") && a0() && a1() && a2()) {
            out.ssa = nir_fmin(&b_, nir_fmin(&b_, a0(), a1()), a2());
            return true;
        }
        if (starts_with(op, "air.fmedian3.") && a0() && a1() && a2()) {
            nir_def *a = a0(), *b = a1(), *c = a2();
            out.ssa = nir_fmax(&b_, nir_fmin(&b_, a, b), nir_fmin(&b_, nir_fmax(&b_, a, b), c));
            return true;
        }
        if (starts_with(op, "air.median3.") && a0() && a1() && a2()) {
            nir_def *a = a0(), *b = a1(), *c = a2();
            if (contains(op, ".s.")) {
                out.ssa = nir_imax(&b_, nir_imin(&b_, a, b), nir_imin(&b_, nir_imax(&b_, a, b), c));
                return true;
            }
            if (contains(op, ".u.")) {
                out.ssa = nir_umax(&b_, nir_umin(&b_, a, b), nir_umin(&b_, nir_umax(&b_, a, b), c));
                return true;
            }
        }
        if (starts_with(op, "air.clamp.") && a0() && a1() && a2()) {
            if (contains(op, ".s.")) out.ssa = nir_imin(&b_, nir_imax(&b_, a0(), a1()), a2());
            else if (contains(op, ".u.")) out.ssa = nir_umin(&b_, nir_umax(&b_, a0(), a1()), a2());
            else out.ssa = nir_fclamp(&b_, a0(), a1(), a2());
            return true;
        }
        if (starts_with(op, "air.mix.") && a0() && a1() && a2()) {
            out.ssa = nir_flrp(&b_, a0(), a1(), a2());
            return true;
        }
        if (starts_with(op, "air.dot.") && a0() && a1()) {
            out.ssa = nir_fdot(&b_, a0(), a1());
            return true;
        }
        if (starts_with(op, "air.cross.") && a0() && a1()) {
            nir_def *x = a0(), *y = a1();
            nir_def *c0 = nir_fsub(&b_, nir_fmul(&b_, nir_channel(&b_, x, 1), nir_channel(&b_, y, 2)),
                                        nir_fmul(&b_, nir_channel(&b_, x, 2), nir_channel(&b_, y, 1)));
            nir_def *c1 = nir_fsub(&b_, nir_fmul(&b_, nir_channel(&b_, x, 2), nir_channel(&b_, y, 0)),
                                        nir_fmul(&b_, nir_channel(&b_, x, 0), nir_channel(&b_, y, 2)));
            nir_def *c2 = nir_fsub(&b_, nir_fmul(&b_, nir_channel(&b_, x, 0), nir_channel(&b_, y, 1)),
                                        nir_fmul(&b_, nir_channel(&b_, x, 1), nir_channel(&b_, y, 0)));
            out.ssa = nir_vec3(&b_, c0, c1, c2);
            return true;
        }
        if (starts_with(op, "air.length.") && a0()) {
            out.ssa = (a0()->num_components == 1) ? nir_fabs(&b_, a0()) : nir_fsqrt(&b_, nir_fdot(&b_, a0(), a0()));
            return true;
        }
        if (starts_with(op, "air.distance.") && a0() && a1()) {
            nir_def *d = nir_fsub(&b_, a0(), a1());
            out.ssa = (d->num_components == 1) ? nir_fabs(&b_, d) : nir_fsqrt(&b_, nir_fdot(&b_, d, d));
            return true;
        }
        if (starts_with(op, "air.normalize.") && a0()) {
            nir_def *inv_len = nir_frsq(&b_, nir_fdot(&b_, a0(), a0()));
            out.ssa = nir_fmul(&b_, a0(), inv_len);
            return true;
        }
        if (starts_with(op, "air.sign.") && a0()) {
            out.ssa = nir_fsign(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.sqrt.") || starts_with(op, "llvm.sqrt.")) && a0()) {
            out.ssa = nir_fsqrt(&b_, a0());
            return true;
        }
        if (starts_with(op, "air.rsqrt.") && a0()) {
            out.ssa = nir_frsq(&b_, a0());
            return true;
        }
        if (starts_with(op, "air.rcp.") && a0()) {
            out.ssa = nir_frcp(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.floor.") || starts_with(op, "llvm.floor.")) && a0()) {
            out.ssa = nir_ffloor(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.ceil.") || starts_with(op, "llvm.ceil.")) && a0()) {
            out.ssa = nir_fceil(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.trunc.") || starts_with(op, "llvm.trunc.")) && a0()) {
            out.ssa = nir_ftrunc(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.rint.") ||
             starts_with(op, "llvm.rint.") || starts_with(op, "llvm.roundeven.")) && a0()) {
            out.ssa = nir_fround_even(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.round.") || starts_with(op, "llvm.round.")) && a0()) {
            // MSL round(x): round to nearest integer, ties away from zero.
            // Using t = trunc(x), frac = |x - t|, result = (frac >= 0.5) ? t + copysign(1, x) : t
            // preserves -0.0, NaN, +-Inf, and exact rounding around 0.5 - ulp and 2^23 - 0.5.
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            nir_def *t = nir_ftrunc(&b_, x);
            nir_def *frac = nir_fabs(&b_, nir_fsub(&b_, x, t));
            nir_def *sign_mask = (bs == 16u) ? nir_imm_intN_t(&b_, 0x8000u, 16)
                               : (bs == 64u) ? nir_imm_int64(&b_, static_cast<int64_t>(0x8000000000000000ULL))
                                             : nir_imm_int(&b_, static_cast<int>(0x80000000u));
            nir_def *one_bits = nir_imm_floatN_t(&b_, 1.0, bs);
            nir_def *signed_one = nir_ior(&b_, nir_iand(&b_, x, sign_mask), one_bits);
            nir_def *away = nir_fadd(&b_, t, signed_one);
            out.ssa = nir_bcsel(&b_, nir_fge(&b_, frac, nir_imm_floatN_t(&b_, 0.5, bs)), away, t);
            return true;
        }
        if (starts_with(op, "air.fract.") && a0()) {
            // MSL fract(x) = min(x - floor(x), nextafter(1.0, 0.0)), preserving NaN and -0.0.
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            nir_def *f = nir_ffract(&b_, x);
            const double cap_v = (bs == 16u) ? 0.99951171875
                               : (bs == 64u) ? 0.99999999999999989
                                             : 0.99999994039535522;
            nir_def *cap = nir_imm_floatN_t(&b_, cap_v, bs);
            out.ssa = nir_bcsel(&b_, nir_flt(&b_, cap, f), cap, f);
            return true;
        }
        if ((starts_with(op, "air.sin.") || starts_with(op, "llvm.sin.")) && a0()) {
            out.ssa = nir_fsin(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.cos.") || starts_with(op, "llvm.cos.")) && a0()) {
            out.ssa = nir_fcos(&b_, a0());
            return true;
        }
        if (starts_with(op, "air.tan.") && a0()) {
            out.ssa = nir_fdiv(&b_, nir_fsin(&b_, a0()), nir_fcos(&b_, a0()));
            return true;
        }
        // Helper for pi-scaled trigonometry: reduce x mod 2 into [-1, 1] in FP32 so half inputs
        // never lose precision or overflow when multiplying by pi.
        auto scaled_pi_rad32 = [&](nir_def *x) -> nir_def * {
            nir_def *x32 = (x->bit_size == 16) ? nir_f2f32(&b_, x) : x;
            nir_def *x_red = nir_fsub(&b_, x32,
                                      nir_fmul_imm(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, x32, 0.5)), 2.0));
            return nir_fmul_imm(&b_, x_red, 3.14159265358979323846);
        };
        if (starts_with(op, "air.sinpi.") && a0()) {
            nir_def *x = a0();
            nir_def *s32 = nir_fsin(&b_, scaled_pi_rad32(x));
            out.ssa = (x->bit_size == 16) ? nir_f2f16(&b_, s32) : s32;
            return true;
        }
        if (starts_with(op, "air.cospi.") && a0()) {
            nir_def *x = a0();
            nir_def *c32 = nir_fcos(&b_, scaled_pi_rad32(x));
            out.ssa = (x->bit_size == 16) ? nir_f2f16(&b_, c32) : c32;
            return true;
        }
        if (starts_with(op, "air.tanpi.") && a0()) {
            nir_def *x = a0();
            nir_def *rad = scaled_pi_rad32(x);
            nir_def *t32 = nir_fdiv(&b_, nir_fsin(&b_, rad), nir_fcos(&b_, rad));
            out.ssa = (x->bit_size == 16) ? nir_f2f16(&b_, t32) : t32;
            return true;
        }
        if ((starts_with(op, "air.sincos.") || starts_with(op, "air.sincospi.")) && a0()) {
            nir_def *x = a0();
            const bool is_pi = starts_with(op, "air.sincospi.");
            nir_def *sv = nullptr;
            nir_def *cv = nullptr;
            if (is_pi) {
                nir_def *rad = scaled_pi_rad32(x);
                nir_def *s32 = nir_fsin(&b_, rad);
                nir_def *c32 = nir_fcos(&b_, rad);
                sv = (x->bit_size == 16) ? nir_f2f16(&b_, s32) : s32;
                cv = (x->bit_size == 16) ? nir_f2f16(&b_, c32) : c32;
            } else {
                sv = nir_fsin(&b_, x);
                cv = nir_fcos(&b_, x);
            }
            if (args.size() >= 2 && args[1].is_ptr) {
                AirVal cos_val;
                cos_val.type_id = args[0].type_id;
                cos_val.ssa = cv;
                const uint32_t align = std::max(1u, (x->bit_size / 8u) * x->num_components);
                if (!lower_store(args[1].ptr, cos_val, align)) return false;
                out.ssa = sv;
                return true;
            }
            if (inst.type_id < cur_mod_->types.size() &&
                cur_mod_->types[inst.type_id].kind == TypeKind::Struct &&
                cur_mod_->types[inst.type_id].fields.size() >= 2) {
                out.is_agg = true;
                AirVal f0, f1;
                f0.type_id = cur_mod_->types[inst.type_id].fields[0]; f0.ssa = sv;
                f1.type_id = cur_mod_->types[inst.type_id].fields[1]; f1.ssa = cv;
                out.agg = {f0, f1};
                return true;
            }
            out.ssa = sv;
            return true;
        }
        if (starts_with(op, "air.modf.") && a0()) {
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            nir_def *intpart = nir_ftrunc(&b_, x);
            nir_def *inf_bits = (bs == 16) ? nir_imm_intN_t(&b_, 0x7C00u, 16)
                                           : nir_imm_int(&b_, 0x7F800000);
            nir_def *sign_mask = (bs == 16) ? nir_imm_intN_t(&b_, 0x8000u, 16)
                                            : nir_imm_int(&b_, static_cast<int>(0x80000000u));
            nir_def *signed_zero = nir_iand(&b_, x, sign_mask);
            nir_def *is_inf = nir_feq(&b_, nir_fabs(&b_, x), inf_bits);
            nir_def *fracpart = nir_bcsel(&b_, is_inf, signed_zero, nir_fsub(&b_, x, intpart));
            if (args.size() >= 2 && args[1].is_ptr) {
                AirVal iv;
                iv.type_id = args[0].type_id;
                iv.ssa = intpart;
                const uint32_t align = std::max(1u, (bs / 8u) * x->num_components);
                if (!lower_store(args[1].ptr, iv, align)) return false;
                out.ssa = fracpart;
                return true;
            }
            if (inst.type_id < cur_mod_->types.size() &&
                cur_mod_->types[inst.type_id].kind == TypeKind::Struct &&
                cur_mod_->types[inst.type_id].fields.size() >= 2) {
                out.is_agg = true;
                AirVal f0, f1;
                f0.type_id = cur_mod_->types[inst.type_id].fields[0]; f0.ssa = fracpart;
                f1.type_id = cur_mod_->types[inst.type_id].fields[1]; f1.ssa = intpart;
                out.agg = {f0, f1};
                return true;
            }
            out.ssa = fracpart;
            return true;
        }
        if ((starts_with(op, "air.exp2.") || starts_with(op, "llvm.exp2.")) && a0()) {
            out.ssa = nir_fexp2(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.exp.") || starts_with(op, "llvm.exp.")) && a0()) {
            out.ssa = nir_fexp2(&b_, nir_fmul_imm(&b_, a0(), 1.4426950408889634));
            return true;
        }
        if (starts_with(op, "air.exp10.") && a0()) {
            out.ssa = nir_fexp2(&b_, nir_fmul_imm(&b_, a0(), 3.3219280948873623));
            return true;
        }
        if ((starts_with(op, "air.log2.") || starts_with(op, "llvm.log2.")) && a0()) {
            out.ssa = nir_flog2(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.log.") || starts_with(op, "llvm.log.")) && a0()) {
            out.ssa = nir_fmul_imm(&b_, nir_flog2(&b_, a0()), 0.6931471805599453);
            return true;
        }
        if (starts_with(op, "air.log10.") && a0()) {
            out.ssa = nir_fmul_imm(&b_, nir_flog2(&b_, a0()), 0.3010299956639812);
            return true;
        }
        if (starts_with(op, "air.powr.") && a0() && a1()) {
            out.ssa = nir_fexp2(&b_, nir_fmul(&b_, a1(), nir_flog2(&b_, a0())));
            return true;
        }
        if ((starts_with(op, "air.pow.") || starts_with(op, "llvm.pow.")) && a0() && a1()) {
            nir_def *x = a0(), *y = a1();
            const uint32_t bs = x->bit_size;
            // Exact direct multiplication for small constant integer exponents (2,3,4,5,6,8):
            // preserves exact IEEE sign for negative bases without fabs/flt/bcsel guards or EFU.
            if ((bs == 16 || bs == 32) && y->bit_size == bs &&
                nir_def_instr(y)->type == nir_instr_type_load_const) {
                nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(y));
                const double yv = nir_const_value_as_float(lc->value[0], bs);
                bool all_same = true;
                for (unsigned c = 1; c < y->num_components; ++c) {
                    if (nir_const_value_as_float(lc->value[c], bs) != yv) {
                        all_same = false;
                        break;
                    }
                }
                if (all_same) {
                    if (yv == 2.0) {
                        out.ssa = nir_fmul(&b_, x, x);
                        return true;
                    }
                    if (yv == 3.0) {
                        out.ssa = nir_fmul(&b_, nir_fmul(&b_, x, x), x);
                        return true;
                    }
                    if (yv == 4.0) {
                        nir_def *x2 = nir_fmul(&b_, x, x);
                        out.ssa = nir_fmul(&b_, x2, x2);
                        return true;
                    }
                    if (yv == 5.0) {
                        nir_def *x2 = nir_fmul(&b_, x, x);
                        nir_def *x4 = nir_fmul(&b_, x2, x2);
                        out.ssa = nir_fmul(&b_, x4, x);
                        return true;
                    }
                    if (yv == 6.0) {
                        nir_def *x2 = nir_fmul(&b_, x, x);
                        out.ssa = nir_fmul(&b_, nir_fmul(&b_, x2, x2), x2);
                        return true;
                    }
                    if (yv == 8.0) {
                        nir_def *x2 = nir_fmul(&b_, x, x);
                        nir_def *x4 = nir_fmul(&b_, x2, x2);
                        out.ssa = nir_fmul(&b_, x4, x4);
                        return true;
                    }
                }
            }
            nir_def *mag = nir_fexp2(&b_, nir_fmul(&b_, y, nir_flog2(&b_, nir_fabs(&b_, x))));
            nir_def *is_neg = nir_flt(&b_, x, nir_imm_floatN_t(&b_, 0.0, bs));
            nir_def *is_int = nir_feq(&b_, y, nir_ftrunc(&b_, y));
            nir_def *half_y = nir_fmul(&b_, y, nir_imm_floatN_t(&b_, 0.5, bs));
            nir_def *is_odd = nir_fneu(&b_, half_y, nir_ftrunc(&b_, half_y));
            nir_def *nan_v = nir_imm_floatN_t(&b_, std::numeric_limits<double>::quiet_NaN(), bs);
            nir_def *neg_res = nir_bcsel(&b_, is_int, nir_bcsel(&b_, is_odd, nir_fneg(&b_, mag), mag), nan_v);
            nir_def *res = nir_bcsel(&b_, is_neg, neg_res, mag);
            // IEEE 754 / MSL: pow(x, +-0.0) == 1.0 (including pow(0.0, 0.0) == 1.0).
            nir_def *y_zero = nir_feq(&b_, y, nir_imm_floatN_t(&b_, 0.0, bs));
            out.ssa = nir_bcsel(&b_, y_zero, nir_imm_floatN_t(&b_, 1.0, bs), res);
            return true;
        }
        if (starts_with(op, "air.fmod.") && a0() && a1()) {
            out.ssa = nir_frem(&b_, a0(), a1());
            return true;
        }
        if (starts_with(op, "air.step.") && a0() && a1()) {
            const uint32_t bs = a0()->bit_size;
            out.ssa = nir_bcsel(&b_, nir_flt(&b_, a1(), a0()),
                                nir_imm_floatN_t(&b_, 0.0, bs), nir_imm_floatN_t(&b_, 1.0, bs));
            return true;
        }
        if (starts_with(op, "air.smoothstep.") && a0() && a1() && a2()) {
            const uint32_t bs = a0()->bit_size;
            nir_def *t = nir_fsat(&b_, nir_fdiv(&b_, nir_fsub(&b_, a2(), a0()), nir_fsub(&b_, a1(), a0())));
            nir_def *t2 = nir_fmul(&b_, t, t);
            nir_def *f = nir_fsub(&b_, nir_imm_floatN_t(&b_, 3.0, bs),
                                  nir_fmul(&b_, nir_imm_floatN_t(&b_, 2.0, bs), t));
            out.ssa = nir_fmul(&b_, t2, f);
            return true;
        }
        if (starts_with(op, "air.isnan.") && a0()) {
            out.ssa = nir_fneu(&b_, a0(), a0());
            return true;
        }
        if (starts_with(op, "air.isinf.") && a0()) {
            const uint32_t bs = a0()->bit_size;
            nir_def *inf = (bs == 16) ? nir_imm_intN_t(&b_, 0x7C00u, 16)
                                      : nir_imm_int(&b_, 0x7F800000);
            out.ssa = nir_feq(&b_, nir_fabs(&b_, a0()), inf);
            return true;
        }
        if (starts_with(op, "air.isfinite.") && a0()) {
            const uint32_t bs = a0()->bit_size;
            nir_def *inf = (bs == 16) ? nir_imm_intN_t(&b_, 0x7C00u, 16)
                                      : nir_imm_int(&b_, 0x7F800000);
            out.ssa = nir_flt(&b_, nir_fabs(&b_, a0()), inf);
            return true;
        }
        // Integer min/max/abs/bitops
        if ((starts_with(op, "air.max.s.") || starts_with(op, "llvm.smax.")) && a0() && a1()) {
            out.ssa = nir_imax(&b_, a0(), a1()); return true;
        }
        if ((starts_with(op, "air.max.u.") || starts_with(op, "llvm.umax.")) && a0() && a1()) {
            out.ssa = nir_umax(&b_, a0(), a1()); return true;
        }
        if ((starts_with(op, "air.min.s.") || starts_with(op, "llvm.smin.")) && a0() && a1()) {
            out.ssa = nir_imin(&b_, a0(), a1()); return true;
        }
        if ((starts_with(op, "air.min.u.") || starts_with(op, "llvm.umin.")) && a0() && a1()) {
            out.ssa = nir_umin(&b_, a0(), a1()); return true;
        }
        if (starts_with(op, "llvm.uadd.sat.") && a0() && a1()) {
            out.ssa = nir_uadd_sat(&b_, a0(), a1()); return true;
        }
        if (starts_with(op, "llvm.usub.sat.") && a0() && a1()) {
            out.ssa = nir_usub_sat(&b_, a0(), a1()); return true;
        }
        if (starts_with(op, "llvm.sadd.sat.") && a0() && a1()) {
            out.ssa = nir_iadd_sat(&b_, a0(), a1()); return true;
        }
        if (starts_with(op, "llvm.ssub.sat.") && a0() && a1()) {
            out.ssa = nir_isub_sat(&b_, a0(), a1()); return true;
        }
        if ((starts_with(op, "air.abs.s.") || starts_with(op, "llvm.abs.")) && a0()) {
            out.ssa = nir_iabs(&b_, a0()); return true;
        }
        if (starts_with(op, "air.abs.u.") && a0()) {
            out.ssa = a0(); return true;
        }
        if (starts_with(op, "air.abs_diff.s.") && a0() && a1()) {
            // Two's-complement modulo-2^N (imax(a,b) - imin(a,b)) yields exact unsigned |a - b| in [0, 2^N - 1].
            out.ssa = nir_isub(&b_, nir_imax(&b_, a0(), a1()), nir_imin(&b_, a0(), a1()));
            return true;
        }
        if (starts_with(op, "air.abs_diff.u.") && a0() && a1()) {
            out.ssa = nir_isub(&b_, nir_umax(&b_, a0(), a1()), nir_umin(&b_, a0(), a1()));
            return true;
        }
        if ((starts_with(op, "air.clz.") || starts_with(op, "llvm.ctlz.")) && a0()) {
            nir_def *v = a0();
            const uint32_t bs = v->bit_size;
            if (bs == 64) {
                nir_def *lo = nir_unpack_64_2x32_split_x(&b_, v);
                nir_def *hi = nir_unpack_64_2x32_split_y(&b_, v);
                nir_def *clz_hi = nir_isub(&b_, nir_imm_int(&b_, 31), nir_ufind_msb(&b_, hi));
                nir_def *clz_lo = nir_iadd_imm(&b_, nir_isub(&b_, nir_imm_int(&b_, 31), nir_ufind_msb(&b_, lo)), 32);
                out.ssa = nir_u2u64(&b_, nir_bcsel(&b_, nir_ieq_imm(&b_, hi, 0), clz_lo, clz_hi));
            } else {
                nir_def *v32 = (bs == 32) ? v : (bs == 1 ? nir_b2i32(&b_, v) : nir_u2u32(&b_, v));
                nir_def *r32 = nir_isub(&b_, nir_imm_int(&b_, static_cast<int>(bs) - 1), nir_ufind_msb(&b_, v32));
                out.ssa = (bs == 32) ? r32 : (bs == 1 ? nir_ine_imm(&b_, r32, 0) : nir_u2uN(&b_, r32, bs));
            }
            return true;
        }
        if ((starts_with(op, "air.ctz.") || starts_with(op, "llvm.cttz.")) && a0()) {
            nir_def *v = a0();
            const uint32_t bs = v->bit_size;
            if (bs == 64) {
                nir_def *lo = nir_unpack_64_2x32_split_x(&b_, v);
                nir_def *hi = nir_unpack_64_2x32_split_y(&b_, v);
                nir_def *lsb_lo = nir_find_lsb(&b_, lo);
                nir_def *lsb_hi = nir_bcsel(&b_, nir_ieq_imm(&b_, hi, 0),
                                            nir_imm_int(&b_, 64), nir_iadd_imm(&b_, nir_find_lsb(&b_, hi), 32));
                out.ssa = nir_u2u64(&b_, nir_bcsel(&b_, nir_ieq_imm(&b_, lo, 0), lsb_hi, lsb_lo));
            } else {
                nir_def *v32 = (bs == 32) ? v : (bs == 1 ? nir_b2i32(&b_, v) : nir_u2u32(&b_, v));
                nir_def *r32 = nir_bcsel(&b_, nir_ieq_imm(&b_, v32, 0),
                                         nir_imm_int(&b_, static_cast<int>(bs)), nir_find_lsb(&b_, v32));
                out.ssa = (bs == 32) ? r32 : (bs == 1 ? nir_ine_imm(&b_, r32, 0) : nir_u2uN(&b_, r32, bs));
            }
            return true;
        }
        if ((starts_with(op, "air.popcount.") || starts_with(op, "llvm.ctpop.")) && a0()) {
            nir_def *v = a0();
            const uint32_t bs = v->bit_size;
            if (bs == 64) {
                nir_def *lo = nir_unpack_64_2x32_split_x(&b_, v);
                nir_def *hi = nir_unpack_64_2x32_split_y(&b_, v);
                out.ssa = nir_u2u64(&b_, nir_iadd(&b_, nir_bit_count(&b_, lo), nir_bit_count(&b_, hi)));
            } else {
                nir_def *v32 = (bs == 32) ? v : (bs == 1 ? nir_b2i32(&b_, v) : nir_u2u32(&b_, v));
                nir_def *r32 = nir_bit_count(&b_, v32);
                out.ssa = (bs == 32) ? r32 : (bs == 1 ? nir_ine_imm(&b_, r32, 0) : nir_u2uN(&b_, r32, bs));
            }
            return true;
        }
        if ((starts_with(op, "air.reverse_bits.") || starts_with(op, "llvm.bitreverse.")) && a0()) {
            nir_def *v = a0();
            const uint32_t bs = v->bit_size;
            if (bs == 64) {
                nir_def *lo = nir_unpack_64_2x32_split_x(&b_, v);
                nir_def *hi = nir_unpack_64_2x32_split_y(&b_, v);
                out.ssa = nir_pack_64_2x32_split(&b_, nir_bitfield_reverse(&b_, hi), nir_bitfield_reverse(&b_, lo));
            } else {
                nir_def *v32 = (bs == 32) ? v : (bs == 1 ? nir_b2i32(&b_, v) : nir_u2u32(&b_, v));
                nir_def *r32 = nir_bitfield_reverse(&b_, v32);
                if (bs < 32) r32 = nir_ushr_imm(&b_, r32, static_cast<int>(32 - bs));
                out.ssa = (bs == 32) ? r32 : (bs == 1 ? nir_ine_imm(&b_, r32, 0) : nir_u2uN(&b_, r32, bs));
            }
            return true;
        }
        if (starts_with(op, "llvm.bswap.") && a0()) {
            nir_def *x = a0();
            if (x->bit_size == 32) {
                nir_def *b0 = nir_ishl_imm(&b_, nir_iand_imm(&b_, x, 0x000000FF), 24);
                nir_def *b1 = nir_ishl_imm(&b_, nir_iand_imm(&b_, x, 0x0000FF00), 8);
                nir_def *b2 = nir_ushr_imm(&b_, nir_iand_imm(&b_, x, 0x00FF0000), 8);
                nir_def *b3 = nir_ushr_imm(&b_, x, 24);
                out.ssa = nir_ior(&b_, nir_ior(&b_, b0, b1), nir_ior(&b_, b2, b3));
                return true;
            }
            if (x->bit_size == 16) {
                out.ssa = nir_ior(&b_, nir_ishl_imm(&b_, x, 8), nir_ushr_imm(&b_, x, 8));
                return true;
            }
        }
        if (starts_with(op, "air.mul24.") && a0() && a1()) {
            out.ssa = contains(op, ".s.") ? nir_imul24(&b_, a0(), a1()) : nir_umul24(&b_, a0(), a1());
            return true;
        }
        if (starts_with(op, "air.mul_hi.") && a0() && a1()) {
            const bool is_s = contains(op, ".s.");
            const uint32_t bs = a0()->bit_size;
            if (bs < 32u) {
                nir_def *x = is_s ? nir_i2i32(&b_, a0()) : nir_u2u32(&b_, a0());
                nir_def *y = is_s ? nir_i2i32(&b_, a1()) : nir_u2u32(&b_, a1());
                nir_def *p = nir_imul(&b_, x, y);
                nir_def *hi = is_s ? nir_ishr_imm(&b_, p, bs) : nir_ushr_imm(&b_, p, bs);
                out.ssa = is_s ? nir_i2iN(&b_, hi, bs) : nir_u2uN(&b_, hi, bs);
            } else {
                out.ssa = is_s ? nir_imul_high(&b_, a0(), a1()) : nir_umul_high(&b_, a0(), a1());
            }
            return true;
        }
        if (starts_with(op, "air.mad_hi.") && a0() && a1() && a2()) {
            const bool is_s = contains(op, ".s.");
            const uint32_t bs = a0()->bit_size;
            nir_def *hi = nullptr;
            if (bs < 32u) {
                nir_def *x = is_s ? nir_i2i32(&b_, a0()) : nir_u2u32(&b_, a0());
                nir_def *y = is_s ? nir_i2i32(&b_, a1()) : nir_u2u32(&b_, a1());
                nir_def *p = nir_imul(&b_, x, y);
                nir_def *sh = is_s ? nir_ishr_imm(&b_, p, bs) : nir_ushr_imm(&b_, p, bs);
                hi = is_s ? nir_i2iN(&b_, sh, bs) : nir_u2uN(&b_, sh, bs);
            } else {
                hi = is_s ? nir_imul_high(&b_, a0(), a1()) : nir_umul_high(&b_, a0(), a1());
            }
            out.ssa = nir_iadd(&b_, hi, a2());
            return true;
        }
        if (starts_with(op, "air.mad_sat.") && a0() && a1() && a2()) {
            const bool is_s = contains(op, ".s.");
            const uint32_t bs = a0()->bit_size;
            if (bs <= 32u) {
                nir_def *x = is_s ? nir_i2i64(&b_, a0()) : nir_u2u64(&b_, a0());
                nir_def *y = is_s ? nir_i2i64(&b_, a1()) : nir_u2u64(&b_, a1());
                nir_def *z = is_s ? nir_i2i64(&b_, a2()) : nir_u2u64(&b_, a2());
                nir_def *s = nir_iadd(&b_, nir_imul(&b_, x, y), z);
                if (is_s) {
                    const int64_t lo_v = -(INT64_C(1) << (bs - 1u));
                    const int64_t hi_v = (INT64_C(1) << (bs - 1u)) - 1;
                    s = nir_imin(&b_, nir_imax(&b_, s, nir_imm_int64(&b_, lo_v)), nir_imm_int64(&b_, hi_v));
                    out.ssa = nir_i2iN(&b_, s, bs);
                } else {
                    const uint64_t hi_v = (bs == 32u) ? UINT64_C(0xFFFFFFFF) : ((UINT64_C(1) << bs) - 1u);
                    s = nir_umin(&b_, s, nir_imm_int64(&b_, static_cast<int64_t>(hi_v)));
                    out.ssa = nir_u2uN(&b_, s, bs);
                }
                return true;
            }
            // 64-bit mad_sat: exact 128-bit (hi, lo) + c saturation
            nir_def *a = a0(), *bv = a1(), *c = a2();
            nir_def *lo = nir_imul(&b_, a, bv);
            nir_def *hi = is_s ? nir_imul_high(&b_, a, bv) : nir_umul_high(&b_, a, bv);
            nir_def *sum_lo = nir_iadd(&b_, lo, c);
            nir_def *carry = nir_b2i64(&b_, nir_ult(&b_, sum_lo, lo));
            if (is_s) {
                nir_def *c_hi = nir_ishr_imm(&b_, c, 63);
                nir_def *sum_hi = nir_iadd(&b_, nir_iadd(&b_, hi, c_hi), carry);
                nir_def *exp_hi = nir_ishr_imm(&b_, sum_lo, 63);
                nir_def *ovf = nir_ine(&b_, sum_hi, exp_hi);
                nir_def *neg = nir_ilt_imm(&b_, sum_hi, 0);
                nir_def *sat = nir_bcsel(&b_, neg, nir_imm_int64(&b_, INT64_MIN),
                                         nir_imm_int64(&b_, INT64_MAX));
                out.ssa = nir_bcsel(&b_, ovf, sat, sum_lo);
            } else {
                nir_def *sum_hi = nir_iadd(&b_, hi, carry);
                out.ssa = nir_bcsel(&b_, nir_ine_imm(&b_, sum_hi, 0),
                                    nir_imm_int64(&b_, -1), sum_lo);
            }
            return true;
        }
        if ((starts_with(op, "air.hadd.") || starts_with(op, "air.rhadd.")) && a0() && a1()) {
            const bool is_s = contains(op, ".s.");
            const bool is_r = starts_with(op, "air.rhadd.");
            nir_def *a = a0(), *bv = a1();
            nir_def *x = nir_ixor(&b_, a, bv);
            nir_def *half_x = is_s ? nir_ishr_imm(&b_, x, 1) : nir_ushr_imm(&b_, x, 1);
            out.ssa = is_r ? nir_isub(&b_, nir_ior(&b_, a, bv), half_x)
                           : nir_iadd(&b_, nir_iand(&b_, a, bv), half_x);
            return true;
        }
        if (starts_with(op, "air.mad24.") && a0() && a1() && a2()) {
            nir_def *p = contains(op, ".s.") ? nir_imul24(&b_, a0(), a1()) : nir_umul24(&b_, a0(), a1());
            out.ssa = nir_iadd(&b_, p, a2());
            return true;
        }
        // Boolean vector horizontal reductions: air.all.* / air.any.*
        if ((starts_with(op, "air.all.") || starts_with(op, "air.any.")) && a0()) {
            nir_def *v = a0();
            const bool is_all = starts_with(op, "air.all.");
            nir_def *acc = nir_channel(&b_, v, 0);
            if (acc->bit_size != 1) acc = nir_ine_imm(&b_, acc, 0);
            for (unsigned ci = 1; ci < v->num_components; ++ci) {
                nir_def *ch = nir_channel(&b_, v, ci);
                if (ch->bit_size != 1) ch = nir_ine_imm(&b_, ch, 0);
                acc = is_all ? nir_iand(&b_, acc, ch) : nir_ior(&b_, acc, ch);
            }
            out.ssa = acc;
            return true;
        }
        // Bit rotation: air.rotate.* (left rotate by s mod bit_size)
        if (starts_with(op, "air.rotate.") && a0() && a1()) {
            nir_def *v = a0();
            const uint32_t w = v->bit_size;
            nir_def *s = nir_iand_imm(&b_, as_u32(a1()), static_cast<int>(w - 1));
            nir_def *inv_s = nir_iand_imm(&b_, nir_isub(&b_, nir_imm_int(&b_, static_cast<int>(w)), s), static_cast<int>(w - 1));
            out.ssa = nir_ior(&b_, nir_ishl(&b_, v, s), nir_ushr(&b_, v, inv_s));
            return true;
        }
        // Scaling by power of 2: air.ldexp.* / air.fast_ldexp.*
        // Split exponent into 3 strictly normal/finite factors so exp2(e) never prematurely
        // overflows (e >= 128 for FP32 / e >= 16 for FP16) or produces NaN on 0*Inf / Inf*0!
        if (starts_with(op, "air.ldexp.") && a0() && a1()) {
            nir_def *x = a0();
            nir_def *ei = a1();
            nir_def *e32 = (ei->bit_size == 1) ? nir_b2i32(&b_, ei) : nir_i2i32(&b_, ei);
            const uint32_t bs = x->bit_size;
            const int step_min = (bs == 16u) ? -14 : -126;
            const int step_max = (bs == 16u) ?  15 :  127;
            const int total_lim = (bs == 16u) ? 42 : 278;
            nir_def *ec = nir_imin(&b_, nir_imax(&b_, e32, nir_imm_int(&b_, -total_lim)), nir_imm_int(&b_, total_lim));
            nir_def *e1 = nir_imin(&b_, nir_imax(&b_, ec, nir_imm_int(&b_, step_min)), nir_imm_int(&b_, step_max));
            nir_def *r1 = nir_isub(&b_, ec, e1);
            nir_def *e2 = nir_imin(&b_, nir_imax(&b_, r1, nir_imm_int(&b_, step_min)), nir_imm_int(&b_, step_max));
            nir_def *e3 = nir_isub(&b_, r1, e2);
            nir_def *s1 = nir_fexp2(&b_, nir_i2fN(&b_, e1, bs));
            nir_def *s2 = nir_fexp2(&b_, nir_i2fN(&b_, e2, bs));
            nir_def *s3 = nir_fexp2(&b_, nir_i2fN(&b_, e3, bs));
            out.ssa = nir_fmul(&b_, nir_fmul(&b_, nir_fmul(&b_, x, s1), s2), s3);
            return true;
        }
        // Hyperbolic math: air.tanh.* / air.sinh.* / air.cosh.* (covers air.fast_* variants)
        if (starts_with(op, "air.tanh.") && a0()) {
            nir_def *xin = a0();
            const uint32_t orig_bs = xin->bit_size;
            const uint32_t wbs = (orig_bs == 16u) ? 32u : orig_bs;
            nir_def *x = (orig_bs == 16u) ? nir_f2f32(&b_, xin) : xin;
            nir_def *ax = nir_fabs(&b_, x);
            // Small-|x| Taylor series avoids (1 - exp(-2|x|)) cancellation near 0 (< 0.5 ULP FP32).
            nir_def *x2 = nir_fmul(&b_, x, x);
            nir_def *tp = nir_fmad(&b_, x2, nir_imm_floatN_t(&b_, 2.0 / 15.0, wbs),
                                   nir_imm_floatN_t(&b_, -1.0 / 3.0, wbs));
            nir_def *t_small = nir_fmad(&b_, nir_fmul(&b_, x, x2), tp, x);
            // Overflow-free identity: tanh(x) = sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|))
            nir_def *e = nir_fexp2(&b_, nir_fmul(&b_, ax, nir_imm_floatN_t(&b_, -2.8853900817779268, wbs)));
            nir_def *one = nir_imm_floatN_t(&b_, 1.0, wbs);
            nir_def *r = nir_fdiv(&b_, nir_fsub(&b_, one, e), nir_fadd(&b_, one, e));
            nir_def *t_big = nir_bcsel(&b_, nir_flt(&b_, x, nir_imm_floatN_t(&b_, 0.0, wbs)), nir_fneg(&b_, r), r);
            nir_def *res = nir_bcsel(&b_, nir_flt(&b_, ax, nir_imm_floatN_t(&b_, 0.125, wbs)), t_small, t_big);
            out.ssa = (orig_bs == 16u) ? nir_f2f16(&b_, res) : res;
            return true;
        }
        if ((starts_with(op, "air.sinh.") || starts_with(op, "air.cosh.")) && a0()) {
            const bool is_sinh = starts_with(op, "air.sinh.");
            nir_def *xin = a0();
            const uint32_t orig_bs = xin->bit_size;
            const uint32_t wbs = (orig_bs == 16u) ? 32u : orig_bs;
            nir_def *x = (orig_bs == 16u) ? nir_f2f32(&b_, xin) : xin;
            nir_def *kx = nir_fmul(&b_, x, nir_imm_floatN_t(&b_, 1.4426950408889634, wbs));
            nir_def *m1 = nir_imm_floatN_t(&b_, -1.0, wbs);
            // 0.5 * exp(x) = exp2(log2(e)*x - 1) avoids premature overflow by 1 extra exponent bit
            nir_def *ep = nir_fexp2(&b_, nir_fadd(&b_, kx, m1));
            nir_def *em = nir_fexp2(&b_, nir_fadd(&b_, nir_fneg(&b_, kx), m1));
            nir_def *res = is_sinh ? nir_fsub(&b_, ep, em) : nir_fadd(&b_, ep, em);
            if (is_sinh) {
                // Small-|x| Taylor series avoids ep - em cancellation near 0 (< 0.5 ULP FP32).
                nir_def *x2 = nir_fmul(&b_, x, x);
                nir_def *sp = nir_fmad(&b_, x2, nir_imm_floatN_t(&b_, 1.0 / 120.0, wbs),
                                       nir_imm_floatN_t(&b_, 1.0 / 6.0, wbs));
                nir_def *s_small = nir_fmad(&b_, nir_fmul(&b_, x, x2), sp, x);
                res = nir_bcsel(&b_, nir_flt(&b_, nir_fabs(&b_, x), nir_imm_floatN_t(&b_, 0.25, wbs)),
                                s_small, res);
            }
            out.ssa = (orig_bs == 16u) ? nir_f2f16(&b_, res) : res;
            return true;
        }
        if (starts_with(op, "air.asinh.") && a0()) {
            nir_def *xin = a0();
            const uint32_t orig_bs = xin->bit_size;
            const uint32_t wbs = (orig_bs == 16u) ? 32u : orig_bs;
            nir_def *x = (orig_bs == 16u) ? nir_f2f32(&b_, xin) : xin;
            nir_def *ax = nir_fabs(&b_, x);
            nir_def *one = nir_imm_floatN_t(&b_, 1.0, wbs);
            nir_def *ln2 = nir_imm_floatN_t(&b_, 0.6931471805599453, wbs);
            // Small-|x| Taylor series avoids log(1 + |x|) cancellation near 0 (< 0.5 ULP FP32).
            nir_def *x2 = nir_fmul(&b_, x, x);
            nir_def *ap = nir_fmad(&b_, x2, nir_imm_floatN_t(&b_, 3.0 / 40.0, wbs),
                                   nir_imm_floatN_t(&b_, -1.0 / 6.0, wbs));
            nir_def *t_small = nir_fmad(&b_, nir_fmul(&b_, x, x2), ap, x);
            // asinh(x) = sign(x) * ln(|x| + sqrt(x^2 + 1)). Switch to ln(2|x|) above overflow threshold.
            nir_def *x2p1 = nir_fadd(&b_, nir_fmul(&b_, ax, ax), one);
            nir_def *mid = nir_fmul(&b_, nir_flog2(&b_, nir_fadd(&b_, ax, nir_fsqrt(&b_, x2p1))), ln2);
            nir_def *large = nir_fmul(&b_, nir_flog2(&b_, nir_fmul(&b_, ax, nir_imm_floatN_t(&b_, 2.0, wbs))), ln2);
            nir_def *thresh = nir_imm_floatN_t(&b_, 4096.0, wbs);
            nir_def *mag = nir_bcsel(&b_, nir_flt(&b_, thresh, ax), large, mid);
            nir_def *t_big = nir_bcsel(&b_, nir_flt(&b_, x, nir_imm_floatN_t(&b_, 0.0, wbs)), nir_fneg(&b_, mag), mag);
            nir_def *res = nir_bcsel(&b_, nir_flt(&b_, ax, nir_imm_floatN_t(&b_, 0.125, wbs)), t_small, t_big);
            out.ssa = (orig_bs == 16u) ? nir_f2f16(&b_, res) : res;
            return true;
        }
        if (starts_with(op, "air.acosh.") && a0()) {
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            nir_def *one = nir_imm_floatN_t(&b_, 1.0, bs);
            nir_def *ln2 = nir_imm_floatN_t(&b_, 0.6931471805599453, bs);
            // acosh(x) = ln(x + sqrt(x^2 - 1)) for x >= 1, NaN for x < 1.
            // Switch to ln(x) + ln(2) above sqrt-overflow threshold to keep large FP16/FP32 finite.
            nir_def *x2m1 = nir_fsub(&b_, nir_fmul(&b_, x, x), one);
            nir_def *small = nir_fmul(&b_, nir_flog2(&b_, nir_fadd(&b_, x, nir_fsqrt(&b_, x2m1))), ln2);
            nir_def *large = nir_fmul(&b_, nir_fadd(&b_, nir_flog2(&b_, x), one), ln2);
            nir_def *thresh = nir_imm_floatN_t(&b_, (bs == 16u) ? 64.0 : 4096.0, bs);
            nir_def *mag = nir_bcsel(&b_, nir_flt(&b_, thresh, x), large, small);
            out.ssa = nir_bcsel(&b_, nir_flt(&b_, x, one),
                                nir_imm_floatN_t(&b_, std::numeric_limits<double>::quiet_NaN(), bs),
                                mag);
            return true;
        }
        if (starts_with(op, "air.atanh.") && a0()) {
            nir_def *xin = a0();
            const uint32_t orig_bs = xin->bit_size;
            const uint32_t wbs = (orig_bs == 16u) ? 32u : orig_bs;
            nir_def *x = (orig_bs == 16u) ? nir_f2f32(&b_, xin) : xin;
            nir_def *ax = nir_fabs(&b_, x);
            nir_def *one = nir_imm_floatN_t(&b_, 1.0, wbs);
            nir_def *half_ln2 = nir_imm_floatN_t(&b_, 0.34657359027997264, wbs);
            // Small-|x| Taylor series: x + x^3/3 + x^5/5 + x^7/7 (< 0.01 ULP FP32 for |x| < 0.125).
            nir_def *x2 = nir_fmul(&b_, x, x);
            nir_def *ap = nir_fmad(&b_, x2, nir_imm_floatN_t(&b_, 1.0 / 7.0, wbs),
                                   nir_imm_floatN_t(&b_, 1.0 / 5.0, wbs));
            ap = nir_fmad(&b_, x2, ap, nir_imm_floatN_t(&b_, 1.0 / 3.0, wbs));
            nir_def *t_small = nir_fmad(&b_, nir_fmul(&b_, x, x2), ap, x);
            // atanh(x) = 0.5 * ln((1 + x) / (1 - x)); yields +-inf at +-1 and NaN for |x| > 1.
            nir_def *ratio = nir_fdiv(&b_, nir_fadd(&b_, one, x), nir_fsub(&b_, one, x));
            nir_def *t_big = nir_fmul(&b_, nir_flog2(&b_, ratio), half_ln2);
            nir_def *res = nir_bcsel(&b_, nir_flt(&b_, ax, nir_imm_floatN_t(&b_, 0.125, wbs)), t_small, t_big);
            out.ssa = (orig_bs == 16u) ? nir_f2f16(&b_, res) : res;
            return true;
        }
        // Bitfield extract & insert: air.extract_bits.{u,s}.* / air.insert_bits.*
        if ((starts_with(op, "air.extract_bits.u.") || starts_with(op, "air.extract_bits.s.")) &&
            a0() && a1() && a2() && a0()->bit_size <= 32) {
            const bool is_signed = starts_with(op, "air.extract_bits.s.");
            nir_def *v = a0();
            const uint32_t orig_bs = v->bit_size;
            nir_def *v32 = (orig_bs == 32) ? v
                         : (orig_bs == 1)  ? nir_b2i32(&b_, v)
                         : (is_signed ? nir_i2i32(&b_, v) : nir_u2u32(&b_, v));
            nir_def *off = as_u32(a1());
            nir_def *bits = as_u32(a2());
            // Guard off >= orig_bs and bits == 0, and clamp eff_bits to orig_bs - off so shift
            // amounts strictly stay in [0, 31] without hardware mod-32 wrap.
            nir_def *zero_cond = nir_ior(&b_, nir_ieq_imm(&b_, bits, 0),
                                         nir_uge_imm(&b_, off, static_cast<int>(orig_bs)));
            nir_def *safe_off = nir_umin(&b_, off, nir_imm_int(&b_, static_cast<int>(orig_bs - 1u)));
            nir_def *max_bits = nir_isub(&b_, nir_imm_int(&b_, static_cast<int>(orig_bs)), safe_off);
            nir_def *eff_bits = nir_umax(&b_, nir_umin(&b_, bits, max_bits), nir_imm_int(&b_, 1));
            nir_def *shl_amt = nir_isub(&b_, nir_imm_int(&b_, 32), nir_iadd(&b_, safe_off, eff_bits));
            nir_def *shr_amt = nir_isub(&b_, nir_imm_int(&b_, 32), eff_bits);
            nir_def *shifted = nir_ishl(&b_, v32, shl_amt);
            nir_def *ext_nz = is_signed ? nir_ishr(&b_, shifted, shr_amt) : nir_ushr(&b_, shifted, shr_amt);
            nir_def *ext = nir_bcsel(&b_, zero_cond, nir_imm_int(&b_, 0), ext_nz);
            out.ssa = (orig_bs == 32) ? ext
                    : (orig_bs == 1)  ? nir_ine_imm(&b_, ext, 0)
                    : (is_signed ? nir_i2iN(&b_, ext, orig_bs) : nir_u2uN(&b_, ext, orig_bs));
            return true;
        }
        if (starts_with(op, "air.insert_bits.") && args.size() >= 4 &&
            a0() && a1() && a2() && args[3].ssa && a0()->bit_size >= 8 && a0()->bit_size <= 32) {
            nir_def *base = a0();
            nir_def *ins = a1();
            const uint32_t orig_bs = base->bit_size;
            nir_def *base32 = (orig_bs == 32u) ? base : nir_u2u32(&b_, base);
            nir_def *ins32 = (ins->bit_size == 32u) ? ins : nir_u2u32(&b_, ins);
            nir_def *off = as_u32(a2());
            nir_def *bits = as_u32(args[3].ssa);
            nir_def *zero_cond = nir_ior(&b_, nir_ieq_imm(&b_, bits, 0),
                                         nir_uge_imm(&b_, off, static_cast<int>(orig_bs)));
            nir_def *safe_off = nir_umin(&b_, off, nir_imm_int(&b_, static_cast<int>(orig_bs - 1u)));
            nir_def *max_bits = nir_isub(&b_, nir_imm_int(&b_, static_cast<int>(orig_bs)), safe_off);
            nir_def *eff_bits = nir_umin(&b_, bits, max_bits);
            nir_def *mask_low = nir_bcsel(
                &b_, nir_uge_imm(&b_, eff_bits, 32), nir_imm_int(&b_, -1),
                nir_iadd_imm(&b_, nir_ishl(&b_, nir_imm_int(&b_, 1), eff_bits), -1));
            nir_def *mask = nir_bcsel(&b_, zero_cond, nir_imm_int(&b_, 0),
                                      nir_ishl(&b_, mask_low, safe_off));
            nir_def *ins_shifted = nir_ishl(&b_, ins32, safe_off);
            nir_def *res32 = nir_ior(&b_, nir_iand(&b_, base32, nir_inot(&b_, mask)),
                                     nir_iand(&b_, ins_shifted, mask));
            out.ssa = (orig_bs == 32u) ? res32 : nir_u2uN(&b_, res32, orig_bs);
            return true;
        }
        // Inverse trig: air.atan.* / air.atan2.* / air.asin.* / air.acos.* (covers fast_* variants)
        auto build_atan = [&](nir_def *x) -> nir_def * {
            const uint32_t bs = x->bit_size;
            nir_def *ax = nir_fabs(&b_, x);
            nir_def *gt1 = nir_flt(&b_, nir_imm_floatN_t(&b_, 1.0, bs), ax);
            nir_def *t = nir_bcsel(&b_, gt1, nir_frcp(&b_, ax), ax);
            nir_def *t2 = nir_fmul(&b_, t, t);
            // Abramowitz-Stegun minimax polynomial for atan(t) on [0, 1]
            nir_def *p = nir_fmad(&b_, t2, nir_imm_floatN_t(&b_, -0.013480470, bs), nir_imm_floatN_t(&b_, 0.057477314, bs));
            p = nir_fmad(&b_, p, t2, nir_imm_floatN_t(&b_, -0.121239071, bs));
            p = nir_fmad(&b_, p, t2, nir_imm_floatN_t(&b_, 0.195635925, bs));
            p = nir_fmad(&b_, p, t2, nir_imm_floatN_t(&b_, -0.332994597, bs));
            p = nir_fmad(&b_, p, t2, nir_imm_floatN_t(&b_, 0.999995630, bs));
            nir_def *r = nir_fmul(&b_, t, p);
            r = nir_bcsel(&b_, gt1, nir_fsub(&b_, nir_imm_floatN_t(&b_, 1.5707963267948966, bs), r), r);
            return nir_bcsel(&b_, nir_flt(&b_, x, nir_imm_floatN_t(&b_, 0.0, bs)), nir_fneg(&b_, r), r);
        };
        if (starts_with(op, "air.atan.") && a0()) {
            out.ssa = build_atan(a0());
            return true;
        }
        if (starts_with(op, "air.atan2.") && a0() && a1()) {
            nir_def *y = a0();
            nir_def *x = a1();
            const uint32_t bs = y->bit_size;
            nir_def *zero = nir_imm_floatN_t(&b_, 0.0, bs);
            nir_def *pi = nir_imm_floatN_t(&b_, 3.1415926535897932, bs);
            nir_def *hpi = nir_imm_floatN_t(&b_, 1.5707963267948966, bs);
            nir_def *ax = nir_fabs(&b_, x);
            nir_def *ay = nir_fabs(&b_, y);
            nir_def *mn = nir_fmin(&b_, ax, ay);
            nir_def *mx = nir_fmax(&b_, ax, ay);
            nir_def *mx_zero = nir_feq(&b_, mx, zero);
            nir_def *safe_mx = nir_bcsel(&b_, mx_zero, nir_imm_floatN_t(&b_, 1.0, bs), mx);
            nir_def *ratio = nir_bcsel(&b_, mx_zero, zero, nir_fdiv(&b_, mn, safe_mx));
            nir_def *r = build_atan(ratio);
            r = nir_bcsel(&b_, nir_flt(&b_, ax, ay), nir_fsub(&b_, hpi, r), r);
            r = nir_bcsel(&b_, nir_flt(&b_, x, zero), nir_fsub(&b_, pi, r), r);
            out.ssa = nir_bcsel(&b_, nir_flt(&b_, y, zero), nir_fneg(&b_, r), r);
            return true;
        }
        if ((starts_with(op, "air.asin.") || starts_with(op, "air.acos.")) && a0()) {
            const bool is_acos = starts_with(op, "air.acos.");
            nir_def *orig_x = a0();
            const uint32_t orig_bs = orig_x->bit_size;
            // Promote FP16 to FP32 so (1 - x^2) never underflows near |x| == 1 and domain
            // checks produce exact +-pi/2, 0/pi at |x| == 1 and NaN for |x| > 1.
            nir_def *x = (orig_bs == 16u) ? nir_f2f32(&b_, orig_x) : orig_x;
            const uint32_t bs = x->bit_size;
            nir_def *one = nir_imm_floatN_t(&b_, 1.0, bs);
            nir_def *zero = nir_imm_floatN_t(&b_, 0.0, bs);
            nir_def *hpi = nir_imm_floatN_t(&b_, 1.5707963267948966, bs);
            nir_def *pi = nir_imm_floatN_t(&b_, 3.1415926535897932, bs);
            nir_def *nan_v = nir_imm_floatN_t(&b_, std::numeric_limits<double>::quiet_NaN(), bs);
            nir_def *ax = nir_fabs(&b_, x);
            nir_def *oob = nir_flt(&b_, one, ax);
            nir_def *at_one = nir_feq(&b_, ax, one);
            nir_def *rem = nir_fmax(&b_, nir_fsub(&b_, one, nir_fmul(&b_, ax, ax)),
                                    nir_imm_floatN_t(&b_, 1e-30, bs));
            nir_def *a = build_atan(nir_fdiv(&b_, x, nir_fsqrt(&b_, rem)));
            nir_def *is_neg = nir_flt(&b_, x, zero);
            nir_def *res = nullptr;
            if (is_acos) {
                nir_def *edge = nir_bcsel(&b_, is_neg, pi, zero);
                res = nir_bcsel(&b_, oob, nan_v, nir_bcsel(&b_, at_one, edge, nir_fsub(&b_, hpi, a)));
            } else {
                nir_def *edge = nir_bcsel(&b_, is_neg, nir_fneg(&b_, hpi), hpi);
                res = nir_bcsel(&b_, oob, nan_v, nir_bcsel(&b_, at_one, edge, a));
            }
            out.ssa = (orig_bs == 16u) ? nir_f2f16(&b_, res) : res;
            return true;
        }
        // Complete WebGL / WebGPU (ANGLE-Metal & Dawn-Metal) SIMD / Subgroup & Quad operations:
        auto apply_per_comp = [&](nir_def *v, const std::function<nir_def *(nir_def *)> &fn_c) -> nir_def * {
            nir_def *lanes[16];
            const unsigned nc = std::min<unsigned>(v->num_components, 16u);
            for (unsigned ci = 0; ci < nc; ++ci) {
                lanes[ci] = fn_c(nir_channel(&b_, v, ci));
            }
            return (nc == 1) ? lanes[0] : nir_vec(&b_, lanes, nc);
        };
        // 1. Subgroup reductions: simd_{sum,product,min,max,and,or,xor} & quad_{sum,product,min,max,and,or,xor}
        if ((starts_with(op, "air.simd_sum.") || starts_with(op, "air.simd_product.") ||
             starts_with(op, "air.simd_min.") || starts_with(op, "air.simd_max.") ||
             starts_with(op, "air.simd_and.") || starts_with(op, "air.simd_or.") ||
             starts_with(op, "air.simd_xor.") ||
             starts_with(op, "air.quad_sum.") || starts_with(op, "air.quad_product.") ||
             starts_with(op, "air.quad_min.") || starts_with(op, "air.quad_max.") ||
             starts_with(op, "air.quad_and.") || starts_with(op, "air.quad_or.") ||
             starts_with(op, "air.quad_xor.")) && a0()) {
            meta_.uses_subgroups = true;
            nir_def *v = a0();
            const bool is_quad = starts_with(op, "air.quad_");
            const bool is_fp = contains(op, "f32") || contains(op, "f16");
            const bool is_s = contains(op, ".s.");
            nir_op rop = nir_op_iadd;
            if (contains(op, "_sum."))          rop = is_fp ? nir_op_fadd : nir_op_iadd;
            else if (contains(op, "_product.")) rop = is_fp ? nir_op_fmul : nir_op_imul;
            else if (contains(op, "_min."))     rop = is_fp ? nir_op_fmin : (is_s ? nir_op_imin : nir_op_umin);
            else if (contains(op, "_max."))     rop = is_fp ? nir_op_fmax : (is_s ? nir_op_imax : nir_op_umax);
            else if (contains(op, "_and."))     rop = nir_op_iand;
            else if (contains(op, "_or."))      rop = nir_op_ior;
            else if (contains(op, "_xor."))     rop = nir_op_ixor;
            struct _nir_reduce_indices ridx{};
            ridx.reduction_op = static_cast<unsigned>(rop);
            ridx.cluster_size = is_quad ? 4u : 0u;
            out.ssa = apply_per_comp(v, [&](nir_def *c) { return _nir_build_reduce(&b_, c, ridx); });
            return true;
        }
        // 2. Subgroup prefix scans: simd_prefix_{inclusive,exclusive}_{sum,product}
        if ((starts_with(op, "air.simd_prefix_inclusive_sum.") ||
             starts_with(op, "air.simd_prefix_exclusive_sum.") ||
             starts_with(op, "air.simd_prefix_inclusive_product.") ||
             starts_with(op, "air.simd_prefix_exclusive_product.")) && a0()) {
            meta_.uses_subgroups = true;
            nir_def *v = a0();
            const bool is_inc = contains(op, "_inclusive_");
            const bool is_prod = contains(op, "_product.");
            const bool is_fp = contains(op, "f32") || contains(op, "f16");
            const nir_op rop = is_prod ? (is_fp ? nir_op_fmul : nir_op_imul)
                                       : (is_fp ? nir_op_fadd : nir_op_iadd);
            if (is_inc) {
                struct _nir_inclusive_scan_indices sidx{};
                sidx.reduction_op = static_cast<unsigned>(rop);
                out.ssa = apply_per_comp(v, [&](nir_def *c) { return _nir_build_inclusive_scan(&b_, c, sidx); });
            } else {
                struct _nir_exclusive_scan_indices sidx{};
                sidx.reduction_op = static_cast<unsigned>(rop);
                out.ssa = apply_per_comp(v, [&](nir_def *c) { return _nir_build_exclusive_scan(&b_, c, sidx); });
            }
            return true;
        }
        // 3. Subgroup shuffles & broadcasts
        if ((starts_with(op, "air.simd_shuffle_and_fill_up.") ||
             starts_with(op, "air.simd_shuffle_and_fill_down.")) &&
            a0() && a1() && a2()) {
            meta_.uses_subgroups = true;
            meta_.requires_simdgroup_32 = true;
            nir_def *data = a0();
            nir_def *fill = a1();
            if (data->num_components != fill->num_components ||
                data->bit_size != fill->bit_size) {
                return fail(GM_AIR_ERR_INVALID_ARGUMENT,
                            name + " data/fill type mismatch");
            }
            const bool is_down = starts_with(op, "air.simd_shuffle_and_fill_down.");
            nir_def *delta = as_u32(args[2].ssa);
            nir_def *width = (args.size() >= 4 && args[3].ssa)
                                 ? as_u32(args[3].ssa)
                                 : nir_load_subgroup_size(&b_);
            nir_def *lane = nir_load_subgroup_invocation(&b_);
            nir_def *sub_local = nir_umod(&b_, lane, width);
            nir_def *sub_base = nir_isub(&b_, lane, sub_local);
            nir_def *delta_mod = nir_umod(&b_, delta, width);
            nir_def *target_local = nullptr;
            nir_def *src_is_data = nullptr;
            if (is_down) {
                // The wrapped tail lanes in each width chunk come from fill.
                src_is_data = nir_uge(&b_, sub_local, delta);
                target_local = nir_umod(&b_, nir_iadd(&b_, sub_local, delta_mod), width);
            } else {
                // The wrapped head lanes in each width chunk come from fill.
                nir_def *delta_in_range = nir_ult(&b_, delta, width);
                nir_def *data_room = nir_isub(&b_, width, delta);
                src_is_data = nir_iand(&b_, delta_in_range,
                                       nir_ult(&b_, sub_local, data_room));
                nir_def *back = nir_isub(&b_, width, delta_mod);
                target_local = nir_umod(&b_, nir_iadd(&b_, sub_local, back), width);
            }
            nir_def *target_lane = nir_iadd(&b_, sub_base, target_local);
            auto lower_component = [&](nir_def *d, nir_def *f) -> nir_def * {
                nir_def *src = nir_bcsel(&b_, src_is_data, d, f);
                return _nir_build_shuffle(&b_, src, target_lane);
            };
            if (data->num_components == 1) {
                out.ssa = lower_component(data, fill);
            } else {
                nir_def *lanes[16];
                const unsigned nc = std::min<unsigned>(data->num_components, 16u);
                for (unsigned ci = 0; ci < nc; ++ci)
                    lanes[ci] = lower_component(nir_channel(&b_, data, ci),
                                                nir_channel(&b_, fill, ci));
                out.ssa = nir_vec(&b_, lanes, nc);
            }
            return true;
        }
        if (starts_with(op, "air.simd_shuffle.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *lane = as_u32(a1());
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, lane); });
            return true;
        }
        if (starts_with(op, "air.simd_shuffle_down.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *delta = as_u32(a1());
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle_down(&b_, c, delta); });
            return true;
        }
        if (starts_with(op, "air.simd_shuffle_up.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *delta = as_u32(a1());
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle_up(&b_, c, delta); });
            return true;
        }
        if (starts_with(op, "air.simd_shuffle_xor.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *mask = as_u32(a1());
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle_xor(&b_, c, mask); });
            return true;
        }
        if ((starts_with(op, "air.simd_shuffle_rotate_down.") || starts_with(op, "air.simd_shuffle_rotate_up.")) &&
            a0() && a1()) {
            meta_.uses_subgroups = true;
            const bool is_down = starts_with(op, "air.simd_shuffle_rotate_down.");
            nir_def *inv = nir_load_subgroup_invocation(&b_);
            nir_def *sz_m1 = nir_iadd_imm(&b_, nir_load_subgroup_size(&b_), -1);
            nir_def *d = as_u32(a1());
            nir_def *target = nir_iand(&b_, is_down ? nir_iadd(&b_, inv, d) : nir_isub(&b_, inv, d), sz_m1);
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, target); });
            return true;
        }
        if (starts_with(op, "air.simd_broadcast.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *lane = as_u32(a1());
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_read_invocation(&b_, c, lane); });
            return true;
        }
        if (starts_with(op, "air.simd_broadcast_first.") && a0()) {
            meta_.uses_subgroups = true;
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_read_first_invocation(&b_, c); });
            return true;
        }
        // 4. Subgroup votes, ballot, active_threads_mask, elect
        if (op == "air.simd_all" && a0()) {
            meta_.uses_subgroups = true;
            nir_def *cond = (a0()->bit_size == 1) ? a0() : nir_ine_imm(&b_, a0(), 0);
            out.ssa = _nir_build_vote_all(&b_, 1, cond);
            return true;
        }
        if (op == "air.simd_any" && a0()) {
            meta_.uses_subgroups = true;
            nir_def *cond = (a0()->bit_size == 1) ? a0() : nir_ine_imm(&b_, a0(), 0);
            out.ssa = _nir_build_vote_any(&b_, 1, cond);
            return true;
        }
        if (starts_with(op, "air.simd_ballot") && a0()) {
            meta_.uses_subgroups = true;
            uint32_t dnc = 1, dbs = 64; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            nir_def *cond = (a0()->bit_size == 1) ? a0() : nir_ine_imm(&b_, a0(), 0);
            out.ssa = _nir_build_ballot(&b_, 1, dbs, cond);
            return true;
        }
        if (starts_with(op, "air.simd_active_threads_mask")) {
            meta_.uses_subgroups = true;
            uint32_t dnc = 1, dbs = 64; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            out.ssa = _nir_build_ballot(&b_, 1, dbs, nir_imm_true(&b_));
            return true;
        }
        if (op == "air.simd_is_first") {
            meta_.uses_subgroups = true;
            out.ssa = _nir_build_elect(&b_, 1);
            return true;
        }
        if (op == "air.simd_is_helper_thread") {
            nir_def *h = (entry_.stage == AirStage::Fragment)
                             ? nir_is_helper_invocation(&b_, 1)
                             : nir_imm_false(&b_);
            uint32_t dnc = 1, dbs = 1; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            out.ssa = (dbs == 1) ? h : nir_b2iN(&b_, h, dbs);
            return true;
        }
        if (starts_with(op, "air.is_uniform.") && a0()) {
            uint32_t dnc = 1, dbs = 1; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            // If all uses are llvm.assume (compiler optimization hint), fold to true without
            // emitting vote_all or pinning Wave32 via uses_subgroups.
            bool assume_only = (cur_fn_ != nullptr && inst.value_id != 0u);
            if (assume_only) {
                for (const auto &bb : cur_fn_->blocks) {
                    for (const auto &u : bb.insts) {
                        if (u.br_is_cond && u.br_cond_val == inst.value_id) {
                            assume_only = false; break;
                        }
                        for (const auto &inc : u.phi) {
                            if (inc.val_id == inst.value_id) { assume_only = false; break; }
                        }
                        if (!assume_only) break;
                        bool used_in_ops = false;
                        for (uint32_t op_id : u.operands) {
                            if (op_id == inst.value_id) { used_in_ops = true; break; }
                        }
                        if (!used_in_ops) continue;
                        if (u.kind != InstKind::Call || u.callee_val_id >= cur_mod_->values.size()) {
                            assume_only = false; break;
                        }
                        const auto &cv = cur_mod_->values[u.callee_val_id];
                        if (cv.kind != ValueKind::Function || cv.index >= cur_mod_->functions.size() ||
                            !starts_with(cur_mod_->functions[cv.index].name, "llvm.assume")) {
                            assume_only = false; break;
                        }
                    }
                    if (!assume_only) break;
                }
            }
            if (assume_only) {
                out.ssa = (dbs == 1u) ? nir_imm_true(&b_) : nir_imm_intN_t(&b_, 1, dbs);
                return true;
            }
            meta_.uses_subgroups = true;
            nir_def *v = a0();
            const unsigned nc = std::min<unsigned>(v->num_components, 16u);
            nir_def *all_eq = nullptr;
            for (unsigned ci = 0; ci < nc; ++ci) {
                nir_def *c = nir_channel(&b_, v, ci);
                if (c->bit_size == 1) c = nir_b2i32(&b_, c);
                nir_def *first = _nir_build_read_first_invocation(&b_, c);
                nir_def *eq = nir_ieq(&b_, c, first);
                all_eq = all_eq ? nir_iand(&b_, all_eq, eq) : eq;
            }
            nir_def *voted = _nir_build_vote_all(&b_, 1, all_eq ? all_eq : nir_imm_true(&b_));
            out.ssa = (dbs == 1) ? voted : nir_b2iN(&b_, voted, dbs);
            return true;
        }
        if (starts_with(op, "air.get_simdgroup_size")) {
            meta_.uses_subgroups = true;
            out.ssa = cast_sysval_to_type(nir_load_subgroup_size(&b_), inst.type_id);
            return true;
        }
        // 5. Quad votes, ballot, elect, prefix scans, broadcast & shuffles
        if (starts_with(op, "air.quad_ballot") && a0()) {
            meta_.uses_subgroups = true;
            uint32_t dnc = 1, dbs = 64; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            nir_def *cond = (a0()->bit_size == 1) ? a0() : nir_ine_imm(&b_, a0(), 0);
            nir_def *b64 = _nir_build_ballot(&b_, 1, 64, cond);
            nir_def *qbase = nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), ~3);
            nir_def *qmask = nir_iand_imm(&b_, nir_u2u32(&b_, nir_ushr(&b_, b64, qbase)), 0xF);
            out.ssa = (dbs == 32u) ? qmask : nir_u2uN(&b_, qmask, dbs);
            return true;
        }
        if ((op == "air.quad_any" || starts_with(op, "air.quad_any.") ||
             op == "air.quad_all" || starts_with(op, "air.quad_all.")) && a0()) {
            meta_.uses_subgroups = true;
            const bool is_all = (op == "air.quad_all" || starts_with(op, "air.quad_all."));
            nir_def *cond = (a0()->bit_size == 1) ? a0() : nir_ine_imm(&b_, a0(), 0);
            struct _nir_reduce_indices ridx{};
            ridx.reduction_op = static_cast<unsigned>(is_all ? nir_op_iand : nir_op_ior);
            ridx.cluster_size = 4u;
            nir_def *res = _nir_build_reduce(&b_, cond, ridx);
            uint32_t dnc = 1, dbs = 1; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            out.ssa = (dbs == 1u) ? res : nir_b2iN(&b_, res, dbs);
            return true;
        }
        if (op == "air.quad_is_first" || starts_with(op, "air.quad_is_first.")) {
            meta_.uses_subgroups = true;
            nir_def *b64 = _nir_build_ballot(&b_, 1, 64, nir_imm_true(&b_));
            nir_def *inv = nir_load_subgroup_invocation(&b_);
            nir_def *qbase = nir_iand_imm(&b_, inv, ~3);
            nir_def *ql = nir_iand_imm(&b_, inv, 3);
            nir_def *qactive = nir_iand_imm(&b_, nir_u2u32(&b_, nir_ushr(&b_, b64, qbase)), 0xF);
            nir_def *res = nir_ieq(&b_, ql, nir_find_lsb(&b_, qactive));
            uint32_t dnc = 1, dbs = 1; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            out.ssa = (dbs == 1u) ? res : nir_b2iN(&b_, res, dbs);
            return true;
        }
        if (starts_with(op, "air.quad_broadcast_first.") && a0()) {
            meta_.uses_subgroups = true;
            nir_def *b64 = _nir_build_ballot(&b_, 1, 64, nir_imm_true(&b_));
            nir_def *inv = nir_load_subgroup_invocation(&b_);
            nir_def *qbase = nir_iand_imm(&b_, inv, ~3);
            nir_def *qactive = nir_iand_imm(&b_, nir_u2u32(&b_, nir_ushr(&b_, b64, qbase)), 0xF);
            nir_def *first_lane = nir_ior(&b_, qbase, nir_find_lsb(&b_, qactive));
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, first_lane); });
            return true;
        }
        if ((starts_with(op, "air.quad_prefix_inclusive_sum.") ||
             starts_with(op, "air.quad_prefix_exclusive_sum.") ||
             starts_with(op, "air.quad_prefix_inclusive_product.") ||
             starts_with(op, "air.quad_prefix_exclusive_product.")) && a0()) {
            meta_.uses_subgroups = true;
            const bool is_inc = contains(op, "_inclusive_");
            const bool is_prod = contains(op, "_product.");
            const bool is_fp = contains(op, "f32") || contains(op, "f16");
            nir_def *b64 = _nir_build_ballot(&b_, 1, 64, nir_imm_true(&b_));
            nir_def *inv = nir_load_subgroup_invocation(&b_);
            nir_def *qbase = nir_iand_imm(&b_, inv, ~3);
            nir_def *ql = nir_iand_imm(&b_, inv, 3);
            nir_def *qactive = nir_iand_imm(&b_, nir_u2u32(&b_, nir_ushr(&b_, b64, qbase)), 0xF);
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) {
                const uint32_t bs = c->bit_size;
                nir_def *id = is_prod ? (is_fp ? nir_imm_floatN_t(&b_, 1.0, bs) : nir_imm_intN_t(&b_, 1, bs))
                                      : (is_fp ? nir_imm_floatN_t(&b_, 0.0, bs) : nir_imm_intN_t(&b_, 0, bs));
                nir_def *acc = is_inc ? c : id;
                for (uint32_t k = 0; k < 3u; ++k) {
                    nir_def *ok = nir_iand(&b_, nir_ugt_imm(&b_, ql, static_cast<int>(k)),
                                           nir_ine_imm(&b_, nir_iand_imm(&b_, qactive, 1u << k), 0));
                    nir_def *safe_ql = nir_bcsel(&b_, ok, nir_imm_int(&b_, static_cast<int>(k)), ql);
                    nir_def *lk = _nir_build_shuffle(&b_, c, nir_ior(&b_, qbase, safe_ql));
                    nir_def *comb = is_prod ? (is_fp ? nir_fmul(&b_, acc, lk) : nir_imul(&b_, acc, lk))
                                            : (is_fp ? nir_fadd(&b_, acc, lk) : nir_iadd(&b_, acc, lk));
                    acc = nir_bcsel(&b_, ok, comb, acc);
                }
                return acc;
            });
            return true;
        }
        if (starts_with(op, "air.quad_broadcast.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *qlane = as_u32(a1());
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_quad_broadcast(&b_, c, qlane); });
            return true;
        }
        if (starts_with(op, "air.quad_shuffle.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *qlane = nir_iand_imm(&b_, as_u32(a1()), 3);
            uint64_t kl = 0;
            if (eval_const_u64(a1(), kl)) {
                out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_quad_broadcast(&b_, c, qlane); });
            } else {
                nir_def *inv = nir_load_subgroup_invocation(&b_);
                nir_def *sg_lane = nir_ior(&b_, nir_iand_imm(&b_, inv, ~3), qlane);
                out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, sg_lane); });
            }
            return true;
        }
        if (starts_with(op, "air.quad_shuffle_xor.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            uint64_t km = 0;
            if (eval_const_u64(a1(), km)) {
                if ((km & 3u) == 0u) {
                    out.ssa = a0();
                    return true;
                }
                if ((km & 3u) == 1u) {
                    out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_quad_swap_horizontal(&b_, c); });
                    return true;
                }
                if ((km & 3u) == 2u) {
                    out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_quad_swap_vertical(&b_, c); });
                    return true;
                }
                if ((km & 3u) == 3u) {
                    out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_quad_swap_diagonal(&b_, c); });
                    return true;
                }
            }
            nir_def *inv = nir_load_subgroup_invocation(&b_);
            nir_def *sg_lane = nir_ixor(&b_, inv, nir_iand_imm(&b_, as_u32(a1()), 3));
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, sg_lane); });
            return true;
        }
        if ((starts_with(op, "air.quad_shuffle_down.") || starts_with(op, "air.quad_shuffle_up.")) && a0() && a1()) {
            meta_.uses_subgroups = true;
            const bool is_down = starts_with(op, "air.quad_shuffle_down.");
            nir_def *inv = nir_load_subgroup_invocation(&b_);
            nir_def *ql = nir_iand_imm(&b_, inv, 3);
            nir_def *d = as_u32(a1());
            // MSL quad_shuffle_{up,down}: out-of-quad lanes keep the caller lane's own value (do not wrap).
            nir_def *in_bounds = is_down
                ? nir_iand(&b_, nir_ult_imm(&b_, d, 4), nir_ult_imm(&b_, nir_iadd(&b_, ql, d), 4))
                : nir_uge(&b_, ql, d);
            nir_def *target = nir_bcsel(&b_, in_bounds,
                                        is_down ? nir_iadd(&b_, ql, d) : nir_isub(&b_, ql, d), ql);
            nir_def *sg_lane = nir_ior(&b_, nir_iand_imm(&b_, inv, ~3), target);
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, sg_lane); });
            return true;
        }
        if ((starts_with(op, "air.quad_shuffle_rotate_down.") || starts_with(op, "air.quad_shuffle_rotate_up.")) &&
            a0() && a1()) {
            meta_.uses_subgroups = true;
            const bool is_down = starts_with(op, "air.quad_shuffle_rotate_down.");
            nir_def *inv = nir_load_subgroup_invocation(&b_);
            nir_def *ql = nir_iand_imm(&b_, inv, 3);
            nir_def *d = as_u32(a1());
            nir_def *target = nir_iand_imm(&b_, is_down ? nir_iadd(&b_, ql, d) : nir_isub(&b_, ql, d), 3);
            nir_def *sg_lane = nir_ior(&b_, nir_iand_imm(&b_, inv, ~3), target);
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, sg_lane); });
            return true;
        }

        bool render_handled = false;
        const bool render_ok = lower_icb_render_intrinsic(name, op, args, out, render_handled);
        if (render_handled) return render_ok;

        bool icb_handled = false;
        const bool icb_ok = lower_icb_compute_intrinsic(name, op, inst, args, out, icb_handled);
        if (icb_handled) return icb_ok;

        bool tensor_handled = false;
        const bool tensor_ok = lower_tensor_ops_call(name, inst, args, out, tensor_handled);
        if (tensor_handled) return tensor_ok;

        bool wmma_or_tensor_handled = false;
        const bool wmma_or_tensor_ok = lower_wmma_or_tensor_intrinsic(name, op, inst, args, out, wmma_or_tensor_handled);
        if (wmma_or_tensor_handled) return wmma_or_tensor_ok;

        bool rt_handled = false;
        const bool rt_ok = lower_rt_intrinsic(name, op, inst, args, out, rt_handled);
        if (rt_handled) return rt_ok;

        if (starts_with(op, "air.simdgroup_matrix_") || starts_with(op, "air.simd_shuffle_and_fill_")) {
            meta_.uses_subgroups = true;
            meta_.requires_simdgroup_32 = true;
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");
        }
        if (starts_with(op, "air.mesh") || starts_with(op, "air.set_mesh_") || starts_with(op, "air.object")) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(mesh_object: " + name + ")");
        }
        if (starts_with(op, "air.intersect_") || starts_with(op, "air.acceleration_structure")) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(raytracing: " + name + ")");
        }
        if (starts_with(op, "air.patch") || starts_with(op, "air.tess")) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(tessellation: " + name + ")");
        }
        if (starts_with(op, "air.indirect_command") || starts_with(op, "air.render_command") ||
            starts_with(op, "air.compute_command")) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(icb: " + name + ")");
        }
        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(intrinsic: " + name + ")");
    }

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
