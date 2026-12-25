// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// RT04 GPU-side sidecar analytic intersection lowering for Metal 3.1/4:
//   - Curves ('RTCV' 48B header + 80B rdna4rt_curve_seg_gpu_t):
//       Cubic Bezier chord refinement via Phantom tangent-cone swept-sphere
//       quadratic (Round) + Disk/Sphere end caps, and UV closest-approach ribbon
//       test (Flat). Produces real (hit, best_t, best_u).
//   - Motion Blur ('RTMG' 48B header + 36B tri / 24B AABB keyframe strides):
//       Exact motion_time_eval (Clamp/Vanish borders, k0/k1/alpha) genuinely
//       consuming motion_time, followed by Moller-Trumbore (geom_kind==0) or
//       ray-AABB slab (geom_kind==1). Produces real (hit, best_t).
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

namespace {

constexpr enum gl_access_qualifier kRoAcc =
    static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE);

nir_def *load_g_u32(nir_builder *b, nir_def *base, nir_def *byte_off) {
    return nir_load_global(b, 1, 32, nir_iadd(b, base, byte_off),
                           .access = kRoAcc, .align_mul = 4u);
}

nir_def *load_g_u32_imm(nir_builder *b, nir_def *base, uint32_t byte_off) {
    return nir_load_global(b, 1, 32, nir_iadd_imm(b, base, static_cast<int64_t>(byte_off)),
                           .access = kRoAcc, .align_mul = 4u);
}

nir_def *load_g_u64_imm(nir_builder *b, nir_def *base, uint32_t byte_off) {
    nir_def *p = nir_load_global(b, 2, 32, nir_iadd_imm(b, base, static_cast<int64_t>(byte_off)),
                                 .access = kRoAcc, .align_mul = 4u);
    return nir_pack_64_2x32(b, p);
}

nir_def *load_g_vec3(nir_builder *b, nir_def *base_va) {
    nir_def *x = nir_load_global(b, 1, 32, base_va, .access = kRoAcc, .align_mul = 4u);
    nir_def *y = nir_load_global(b, 1, 32, nir_iadd_imm(b, base_va, 4), .access = kRoAcc, .align_mul = 4u);
    nir_def *z = nir_load_global(b, 1, 32, nir_iadd_imm(b, base_va, 8), .access = kRoAcc, .align_mul = 4u);
    return nir_vec3(b, x, y, z);
}

nir_def *load_g_vec4(nir_builder *b, nir_def *base_va) {
    return nir_load_global(b, 4, 32, base_va, .access = kRoAcc, .align_mul = 4u);
}

nir_def *is_finite_f32(nir_builder *b, nir_def *x) {
    return nir_ine_imm(b, nir_iand_imm(b, x, 0x7F800000u), 0x7F800000u);
}

nir_def *cross3(nir_builder *b, nir_def *a, nir_def *c) {
    nir_def *ax = nir_channel(b, a, 0), *ay = nir_channel(b, a, 1), *az = nir_channel(b, a, 2);
    nir_def *cx = nir_channel(b, c, 0), *cy = nir_channel(b, c, 1), *cz = nir_channel(b, c, 2);
    return nir_vec3(b,
                    nir_fsub(b, nir_fmul(b, ay, cz), nir_fmul(b, az, cy)),
                    nir_fsub(b, nir_fmul(b, az, cx), nir_fmul(b, ax, cz)),
                    nir_fsub(b, nir_fmul(b, ax, cy), nir_fmul(b, ay, cx)));
}

nir_def *dot3(nir_builder *b, nir_def *a, nir_def *c) {
    return nir_fadd(b,
                    nir_fadd(b, nir_fmul(b, nir_channel(b, a, 0), nir_channel(b, c, 0)),
                             nir_fmul(b, nir_channel(b, a, 1), nir_channel(b, c, 1))),
                    nir_fmul(b, nir_channel(b, a, 2), nir_channel(b, c, 2)));
}

nir_def *lerp3(nir_builder *b, nir_def *a, nir_def *c, nir_def *alpha) {
    return nir_ffma(b, nir_fsub(b, c, a), alpha, a);
}

void eval_cubic_bezier(nir_builder *b,
                       nir_def *const cp[4],
                       nir_def *u,
                       nir_def *&out_p,
                       nir_def *&out_d) {
    nir_def *one = nir_imm_float(b, 1.0f);
    nir_def *three = nir_imm_float(b, 3.0f);
    nir_def *omt = nir_fsub(b, one, u);
    nir_def *omt2 = nir_fmul(b, omt, omt);
    nir_def *u2 = nir_fmul(b, u, u);

    nir_def *w0 = nir_fmul(b, omt2, omt);
    nir_def *w1 = nir_fmul(b, nir_fmul(b, three, omt2), u);
    nir_def *w2 = nir_fmul(b, nir_fmul(b, three, omt), u2);
    nir_def *w3 = nir_fmul(b, u2, u);

    out_p = nir_fadd(b,
                     nir_fadd(b, nir_fmul(b, cp[0], w0), nir_fmul(b, cp[1], w1)),
                     nir_fadd(b, nir_fmul(b, cp[2], w2), nir_fmul(b, cp[3], w3)));

    nir_def *dw0 = nir_fneg(b, nir_fmul(b, three, omt2));
    nir_def *dw1 = nir_fmul(b, nir_fmul(b, three, omt), nir_fsub(b, one, nir_fmul(b, three, u)));
    nir_def *dw2 = nir_fmul(b, nir_fmul(b, three, u), nir_fsub(b, nir_imm_float(b, 2.0f), nir_fmul(b, three, u)));
    nir_def *dw3 = nir_fmul(b, three, u2);

    out_d = nir_fadd(b,
                     nir_fadd(b, nir_fmul(b, cp[0], dw0), nir_fmul(b, cp[1], dw1)),
                     nir_fadd(b, nir_fmul(b, cp[2], dw2), nir_fmul(b, cp[3], dw3)));
}

void test_curve_cap_sphere(nir_builder *b,
                           nir_def *ro,
                           nir_def *wn,
                           nir_def *smin,
                           nir_def *smax,
                           nir_def *center_r,
                           nir_def *u_cap,
                           nir_variable *hit_var,
                           nir_variable *best_s_var,
                           nir_variable *best_u_var) {
    nir_def *r = nir_channel(b, center_r, 3);
    nir_def *c = nir_trim_vector(b, center_r, 3);
    nir_def *oc = nir_fsub(b, ro, c);
    nir_def *hb = dot3(b, oc, wn);
    nir_def *cc = nir_fsub(b, dot3(b, oc, oc), nir_fmul(b, r, r));
    nir_def *disc = nir_fsub(b, nir_fmul(b, hb, hb), cc);
    nir_def *ok = nir_iand(b, nir_fgt_imm(b, r, 0.0f), nir_fge_imm(b, disc, 0.0f));
    nir_if *nif = nir_push_if(b, ok);
    {
        nir_def *sq = nir_fsqrt(b, nir_fmax(b, disc, nir_imm_float(b, 0.0f)));
        nir_def *s0 = nir_fsub(b, nir_fneg(b, hb), sq);
        nir_def *s1 = nir_fadd(b, nir_fneg(b, hb), sq);
        nir_def *cand[2] = {s0, s1};
        for (int k = 0; k < 2; ++k) {
            nir_def *cur_hit = nir_load_var(b, hit_var);
            nir_def *cur_best = nir_load_var(b, best_s_var);
            nir_def *in_r = nir_iand(b, nir_fge(b, cand[k], smin), nir_fge(b, smax, cand[k]));
            nir_def *better = nir_ior(b, nir_inot(b, cur_hit), nir_flt(b, cand[k], cur_best));
            nir_def *acc = nir_iand(b, in_r, better);
            nir_store_var(b, hit_var, nir_ior(b, cur_hit, acc), 1);
            nir_store_var(b, best_s_var, nir_bcsel(b, acc, cand[k], cur_best), 1);
            nir_store_var(b, best_u_var, nir_bcsel(b, acc, u_cap, nir_load_var(b, best_u_var)), 1);
        }
    }
    nir_pop_if(b, nif);
}

void test_curve_cap_disk(nir_builder *b,
                         nir_def *ro,
                         nir_def *wn,
                         nir_def *smin,
                         nir_def *smax,
                         nir_def *center_r,
                         nir_def *tan_xyz,
                         bool negate_normal,
                         nir_def *u_cap,
                         nir_variable *hit_var,
                         nir_variable *best_s_var,
                         nir_variable *best_u_var) {
    nir_def *nlen2 = dot3(b, tan_xyz, tan_xyz);
    nir_def *r = nir_channel(b, center_r, 3);
    nir_def *ok_n = nir_iand(b, nir_fgt_imm(b, r, 0.0f), nir_fgt_imm(b, nlen2, 1e-12f));
    nir_if *nif = nir_push_if(b, ok_n);
    {
        nir_def *il = nir_fdiv(b, nir_imm_float(b, 1.0f),
                               nir_fsqrt(b, nir_fmax(b, nlen2, nir_imm_float(b, 1e-12f))));
        nir_def *n = nir_fmul(b, tan_xyz, negate_normal ? nir_fneg(b, il) : il);
        nir_def *denom = dot3(b, n, wn);
        nir_def *denom_ok = nir_fgt_imm(b, nir_fabs(b, denom), 1e-8f);
        nir_def *c = nir_trim_vector(b, center_r, 3);
        nir_def *s = nir_fdiv(b, dot3(b, nir_fsub(b, c, ro), n),
                              nir_bcsel(b, denom_ok, denom, nir_imm_float(b, 1.0f)));
        nir_def *hit_p = nir_ffma(b, wn, s, ro);
        nir_def *dp = nir_fsub(b, hit_p, c);
        nir_def *d2 = dot3(b, dp, dp);
        nir_def *in_disk = nir_fge(b, nir_fmul(b, r, r), d2);
        nir_def *in_r = nir_iand(b, nir_fge(b, s, smin), nir_fge(b, smax, s));
        nir_def *cur_hit = nir_load_var(b, hit_var);
        nir_def *cur_best = nir_load_var(b, best_s_var);
        nir_def *better = nir_ior(b, nir_inot(b, cur_hit), nir_flt(b, s, cur_best));
        nir_def *acc = nir_iand(b, nir_iand(b, denom_ok, in_disk), nir_iand(b, in_r, better));
        nir_store_var(b, hit_var, nir_ior(b, cur_hit, acc), 1);
        nir_store_var(b, best_s_var, nir_bcsel(b, acc, s, cur_best), 1);
        nir_store_var(b, best_u_var, nir_bcsel(b, acc, u_cap, nir_load_var(b, best_u_var)), 1);
    }
    nir_pop_if(b, nif);
}

/* Resolve optional 'RTDT' v1 multi-geometry sidecar directory header to the
 * per-geometry sub-sidecar VA. Non-'RTDT' buffers pass through unchanged. */
nir_def *resolve_rt_sidecar_dir_va(nir_builder *b, nir_def *sidecar_va, nir_def *geom_idx) {
    nir_def *zero64 = nir_imm_int64(b, 0);
    nir_if *if_nz = nir_push_if(b, nir_ine_imm(b, sidecar_va, 0));
    nir_def *magic = load_g_u32_imm(b, sidecar_va, 0u);
    nir_if *if_dir = nir_push_if(
        b, nir_ieq_imm(b, magic, static_cast<int>(kGmNativeRtSidecarDirMagic)));
    nir_def *dir_va = zero64;
    if (geom_idx) {
        nir_def *ver = load_g_u32_imm(b, sidecar_va, 4u);
        nir_def *geom_count = load_g_u32_imm(b, sidecar_va, 8u);
        nir_def *hdr_ok = nir_iand(b, nir_ieq_imm(b, ver, 1), nir_ult(b, geom_idx, geom_count));
        nir_if *if_ok = nir_push_if(b, hdr_ok);
        nir_def *table_off = nir_iadd_imm(b, nir_imul_imm(b, nir_u2u64(b, geom_idx), 8),
                                          static_cast<int64_t>(kGmNativeRtSidecarDirHeaderBytes));
        nir_def *sub_off = load_g_u64_imm(b, nir_iadd(b, sidecar_va, table_off), 0u);
        nir_def *min_off = nir_iadd_imm(b, nir_imul_imm(b, nir_u2u64(b, geom_count), 8),
                                        static_cast<int64_t>(kGmNativeRtSidecarDirHeaderBytes));
        nir_def *max_off = nir_isub(b, nir_imm_int64(b, ~0ull), sidecar_va);
        nir_def *off_ok = nir_iand(b, nir_uge(b, sub_off, min_off), nir_uge(b, max_off, sub_off));
        nir_def *cand_va = nir_bcsel(b, off_ok, nir_iadd(b, sidecar_va, sub_off), zero64);
        nir_pop_if(b, if_ok);
        dir_va = nir_if_phi(b, cand_va, zero64);
    }
    nir_push_else(b, if_dir);
    nir_pop_if(b, if_dir);
    nir_def *resolved = nir_if_phi(b, dir_va, sidecar_va);
    nir_pop_if(b, if_nz);
    return nir_if_phi(b, resolved, zero64);
}

} // namespace

nir_def *AirToNirLowerer::resolve_rt_sidecar_blas_va(nir_def *slot_va, nir_deref_instr *rq) {
    nir_def *zero64 = nir_imm_int64(&b_, 0);
    if (!slot_va) return zero64;
    nir_if *if_nz = nir_push_if(&b_, nir_ine_imm(&b_, slot_va, 0));
    nir_def *magic = load_g_u32_imm(&b_, slot_va, 0u);
    nir_if *if_tlas = nir_push_if(
        &b_, nir_ieq_imm(&b_, magic, static_cast<int>(kGmNativeRtTlasSidecarMagic)));
    nir_def *tlas_va = zero64;
    if (rq) {
        nir_def *inst_count = load_g_u32_imm(&b_, slot_va, 4u);
        nir_def *inst_id = nir_rq_load(
            &b_, 1, 32, &rq->def, .committed = false,
            .ray_query_value = nir_ray_query_value_intersection_instance_id);
        nir_if *if_ok = nir_push_if(&b_, nir_ult(&b_, inst_id, inst_count));
        nir_def *entry_off = nir_iadd_imm(
            &b_, nir_imul_imm(&b_, nir_u2u64(&b_, inst_id), 8),
            static_cast<int64_t>(kGmNativeRtTlasSidecarHeaderBytes));
        nir_def *blas_va = load_g_u64_imm(&b_, nir_iadd(&b_, slot_va, entry_off), 0u);
        nir_pop_if(&b_, if_ok);
        tlas_va = nir_if_phi(&b_, blas_va, zero64);
    }
    nir_push_else(&b_, if_tlas);
    nir_pop_if(&b_, if_tlas);
    nir_def *resolved = nir_if_phi(&b_, tlas_va, slot_va);
    nir_pop_if(&b_, if_nz);
    return nir_if_phi(&b_, resolved, zero64);
}

void AirToNirLowerer::emit_rt_sidecar_curve_intersect(nir_def *sidecar_va,
                                                      nir_def *geom_idx,
                                                      nir_def *prim_id,
                                                      nir_def *ro,
                                                      nir_def *rd,
                                                      nir_def *tmin,
                                                      nir_def *tmax_cur,
                                                      nir_def *&out_hit,
                                                      nir_def *&out_t,
                                                      nir_def *&out_u,
                                                      nir_def *&out_seg_id) {
    sidecar_va = resolve_rt_sidecar_dir_va(&b_, sidecar_va, geom_idx);
    /* Exact 'RTCV' 48B header + 80B rdna4rt_curve_seg_gpu_t layout (garnet_rt_curves.h). */
    nir_variable *hit_var = create_temp_var(glsl_bool_type(), "rt04_cv_hit");
    nir_variable *best_s_var = create_temp_var(glsl_float_type(), "rt04_cv_best_s");
    nir_variable *best_u_var = create_temp_var(glsl_float_type(), "rt04_cv_best_u");
    nir_variable *inv_dlen_var = create_temp_var(glsl_float_type(), "rt04_cv_inv_dlen");
    nir_variable *seg_id_out_var = create_temp_var(glsl_uint_type(), "rt04_cv_seg_id");
    nir_variable *seg_idx_var = create_temp_var(glsl_uint_type(), "rt04_cv_seed");
    nir_variable *u_var = create_temp_var(glsl_float_type(), "rt04_cv_u");
    nir_variable *it_var = create_temp_var(glsl_uint_type(), "rt04_cv_it");

    nir_store_var(&b_, hit_var, nir_imm_bool(&b_, false), 1);
    nir_store_var(&b_, best_s_var, tmax_cur, 1);
    nir_store_var(&b_, best_u_var, nir_imm_float(&b_, 0.0f), 1);
    nir_store_var(&b_, inv_dlen_var, nir_imm_float(&b_, 1.0f), 1);
    nir_store_var(&b_, seg_id_out_var, prim_id, 1);

    nir_def *dlen2 = dot3(&b_, rd, rd);
    nir_def *valid_entry = nir_iand(&b_, nir_ine_imm(&b_, sidecar_va, 0),
                                    nir_fgt_imm(&b_, dlen2, 1e-24f));
    nir_if *if_va = nir_push_if(&b_, valid_entry);
    {
        nir_def *magic = load_g_u32_imm(&b_, sidecar_va, 0u);
        nir_def *curve_type = load_g_u32_imm(&b_, sidecar_va, 4u);
        nir_def *curve_basis = load_g_u32_imm(&b_, sidecar_va, 8u);
        nir_def *end_caps = load_g_u32_imm(&b_, sidecar_va, 12u);
        nir_def *seg_count = load_g_u32_imm(&b_, sidecar_va, 20u);
        nir_def *sub_splits = nir_umax(&b_, load_g_u32_imm(&b_, sidecar_va, 24u), nir_imm_int(&b_, 1));
        nir_def *seg_table_off = load_g_u64_imm(&b_, sidecar_va, 32u);
        nir_def *sub_map_off = load_g_u64_imm(&b_, sidecar_va, 40u);

        nir_def *hdr_ok = nir_iand(&b_,
                                   nir_ieq_imm(&b_, magic, static_cast<int>(kGmNativeRtCurveMetaMagic)),
                                   nir_ine_imm(&b_, seg_table_off, 0));
        nir_def *total_entries = nir_imul(&b_, nir_u2u64(&b_, seg_count), nir_u2u64(&b_, sub_splits));
        nir_def *in_range = nir_iand(&b_, hdr_ok, nir_ult(&b_, nir_u2u64(&b_, prim_id), total_entries));
        nir_if *if_hdr = nir_push_if(&b_, in_range);
        {
            nir_def *has_map = nir_ine_imm(&b_, sub_map_off, 0);
            nir_def *mapped_idx = prim_id;
            nir_if *if_map = nir_push_if(&b_, has_map);
            nir_def *m_id = load_g_u32(&b_, nir_iadd(&b_, sidecar_va, sub_map_off),
                                       nir_imul_imm(&b_, nir_u2u64(&b_, prim_id), 4u));
            nir_pop_if(&b_, if_map);
            mapped_idx = nir_if_phi(&b_, m_id, prim_id);
            nir_def *idx_ok = nir_ult(&b_, nir_u2u64(&b_, mapped_idx), total_entries);
            nir_if *if_seg = nir_push_if(&b_, idx_ok);
            {
                nir_def *seg_off = nir_imul_imm(
                    &b_, nir_u2u64(&b_, mapped_idx), static_cast<int64_t>(kGmNativeRtCurveSegGpuBytes));
                nir_def *seg_va = nir_iadd(&b_, nir_iadd(&b_, sidecar_va, seg_table_off), seg_off);

                nir_def *b_cp[4];
                b_cp[0] = load_g_vec4(&b_, seg_va);
                b_cp[1] = load_g_vec4(&b_, nir_iadd_imm(&b_, seg_va, 16));
                b_cp[2] = load_g_vec4(&b_, nir_iadd_imm(&b_, seg_va, 32));
                b_cp[3] = load_g_vec4(&b_, nir_iadd_imm(&b_, seg_va, 48));
                nir_def *t0 = load_g_u32_imm(&b_, seg_va, 64u);
                nir_def *t1 = load_g_u32_imm(&b_, seg_va, 68u);
                nir_def *parent_seg_id = load_g_u32_imm(&b_, seg_va, 72u);
                nir_store_var(&b_, seg_id_out_var, parent_seg_id, 1);

                nir_def *dlen = nir_fsqrt(&b_, dlen2);
                nir_def *inv_dlen = nir_fdiv(&b_, nir_imm_float(&b_, 1.0f), dlen);
                nir_store_var(&b_, inv_dlen_var, inv_dlen, 1);
                nir_def *wn = nir_fmul(&b_, rd, inv_dlen);
                nir_def *smin = nir_fmul(&b_, tmin, dlen);
                nir_def *smax = nir_fmul(&b_, tmax_cur, dlen);
                nir_store_var(&b_, best_s_var, smax, 1);

                /* Orthonormal ray-local basis (ux, uy, wn). */
                nir_def *use_x = nir_flt_imm(&b_, nir_fabs(&b_, nir_channel(&b_, wn, 0)), 0.9f);
                nir_def *ref_ax = nir_bcsel(&b_, use_x,
                                            nir_vec3(&b_, nir_imm_float(&b_, 1.0f), nir_imm_float(&b_, 0.0f), nir_imm_float(&b_, 0.0f)),
                                            nir_vec3(&b_, nir_imm_float(&b_, 0.0f), nir_imm_float(&b_, 1.0f), nir_imm_float(&b_, 0.0f)));
                nir_def *ux_raw = cross3(&b_, ref_ax, wn);
                nir_def *ux_len = nir_fsqrt(&b_, nir_fmax(&b_, dot3(&b_, ux_raw, ux_raw), nir_imm_float(&b_, 1e-12f)));
                nir_def *ux = nir_fdiv(&b_, ux_raw, ux_len);
                nir_def *uy = cross3(&b_, wn, ux);

                nir_def *br[4];
                for (int k = 0; k < 4; ++k) {
                    nir_def *rel = nir_fsub(&b_, nir_trim_vector(&b_, b_cp[k], 3), ro);
                    br[k] = nir_vec4(&b_, dot3(&b_, rel, ux), dot3(&b_, rel, uy),
                                     dot3(&b_, rel, wn), nir_channel(&b_, b_cp[k], 3));
                }

                nir_def *is_flat = nir_ieq_imm(&b_, curve_type, 1);
                nir_def *is_linear_flat = nir_iand(&b_, is_flat, nir_ieq_imm(&b_, curve_basis, 2));
                nir_if *if_lin_flat = nir_push_if(&b_, is_linear_flat);
                {
                    /* Exact closed-form 2D closest approach for linear flat ribbon (garnet_rt_curves.h). */
                    nir_def *p0u = nir_channel(&b_, br[0], 0), *p0v = nir_channel(&b_, br[0], 1);
                    nir_def *p0w = nir_channel(&b_, br[0], 2), *p0r = nir_channel(&b_, br[0], 3);
                    nir_def *p1u = nir_channel(&b_, br[3], 0), *p1v = nir_channel(&b_, br[3], 1);
                    nir_def *p1w = nir_channel(&b_, br[3], 2), *p1r = nir_channel(&b_, br[3], 3);
                    nir_def *su = nir_fsub(&b_, p1u, p0u);
                    nir_def *sv = nir_fsub(&b_, p1v, p0v);
                    nir_def *s2 = nir_fadd(&b_, nir_fmul(&b_, su, su), nir_fmul(&b_, sv, sv));
                    nir_def *s2_ok = nir_fgt_imm(&b_, s2, 1e-12f);
                    nir_def *safe_s2 = nir_bcsel(&b_, s2_ok, s2, nir_imm_float(&b_, 1.0f));
                    nir_def *dot_p0s = nir_fadd(&b_, nir_fmul(&b_, p0u, su), nir_fmul(&b_, p0v, sv));
                    nir_def *cand_u = nir_bcsel(
                        &b_, s2_ok,
                        nir_fsat(&b_, nir_fdiv(&b_, nir_fneg(&b_, dot_p0s), safe_s2)),
                        nir_imm_float(&b_, 0.5f));
                    nir_def *cu = nir_ffma(&b_, cand_u, su, p0u);
                    nir_def *cv = nir_ffma(&b_, cand_u, sv, p0v);
                    nir_def *r = nir_ffma(&b_, cand_u, nir_fsub(&b_, p1r, p0r), p0r);
                    nir_def *w_s = nir_ffma(&b_, cand_u, nir_fsub(&b_, p1w, p0w), p0w);
                    nir_def *d2_uv = nir_fadd(&b_, nir_fmul(&b_, cu, cu), nir_fmul(&b_, cv, cv));
                    nir_def *r2_tol = nir_fmul(&b_, nir_fmul(&b_, r, r), nir_imm_float(&b_, 1.00001f));
                    nir_def *acc = nir_iand(
                        &b_, nir_iand(&b_, nir_fge_imm(&b_, r, 0.0f), nir_fge(&b_, r2_tol, d2_uv)),
                        nir_iand(&b_, nir_fge(&b_, w_s, smin), nir_fge(&b_, smax, w_s)));
                    nir_store_var(&b_, hit_var, acc, 1);
                    nir_store_var(&b_, best_s_var, nir_bcsel(&b_, acc, w_s, smax), 1);
                    nir_store_var(&b_, best_u_var, nir_bcsel(&b_, acc, cand_u, nir_imm_float(&b_, 0.0f)), 1);
                }
                nir_push_else(&b_, if_lin_flat);
                {
                static constexpr uint32_t kSeeds = 16u;
                nir_def *max_iters = nir_bcsel(&b_, is_flat, nir_imm_int(&b_, 8), nir_imm_int(&b_, 4));
                nir_store_var(&b_, seg_idx_var, nir_imm_int(&b_, 0), 1);

                nir_push_loop(&b_);
                {
                    nir_def *sidx = nir_load_var(&b_, seg_idx_var);
                    nir_push_if(&b_, nir_uge_imm(&b_, sidx, kSeeds));
                    nir_jump(&b_, nir_jump_break);
                    nir_pop_if(&b_, nullptr);

                    nir_def *u_init = nir_fdiv(&b_, nir_fadd(&b_, nir_u2f32(&b_, sidx), nir_imm_float(&b_, 0.5f)),
                                               nir_imm_float(&b_, static_cast<float>(kSeeds)));
                    nir_store_var(&b_, u_var, u_init, 1);
                    nir_store_var(&b_, it_var, nir_imm_int(&b_, 0), 1);

                    nir_push_loop(&b_);
                    {
                        nir_def *it = nir_load_var(&b_, it_var);
                        nir_push_if(&b_, nir_uge(&b_, it, max_iters));
                        nir_jump(&b_, nir_jump_break);
                        nir_pop_if(&b_, nullptr);

                        nir_def *u = nir_load_var(&b_, u_var);
                        nir_def *p = nullptr, *d = nullptr;
                        eval_cubic_bezier(&b_, br, u, p, d);
                        nir_def *px = nir_channel(&b_, p, 0), *py = nir_channel(&b_, p, 1);
                        nir_def *pz = nir_channel(&b_, p, 2), *pw = nir_channel(&b_, p, 3);
                        nir_def *dx = nir_channel(&b_, d, 0), *dy = nir_channel(&b_, d, 1);
                        nir_def *dz = nir_channel(&b_, d, 2), *dw = nir_channel(&b_, d, 3);

                        nir_def *pxdx_pydy = nir_fadd(&b_, nir_fmul(&b_, px, dx), nir_fmul(&b_, py, dy));
                        nir_def *dx2_dy2 = nir_fadd(&b_, nir_fmul(&b_, dx, dx), nir_fmul(&b_, dy, dy));
                        nir_def *dw2 = nir_fmul(&b_, dw, dw);
                        nir_def *denom = nir_fsub(&b_, nir_fadd(&b_, dx2_dy2, nir_fmul(&b_, dz, dz)), dw2);
                        nir_def *denom_ok = nir_fgt_imm(&b_, nir_fabs(&b_, denom), 1e-10f);
                        nir_def *safe_d = nir_bcsel(&b_, denom_ok, denom, nir_imm_float(&b_, 1.0f));
                        nir_def *k0 = nir_fdiv(&b_, nir_fsub(&b_, nir_fmul(&b_, pw, dw), pxdx_pydy), safe_d);
                        nir_def *k1 = nir_fdiv(&b_, dz, safe_d);
                        nir_def *tx = nir_ffma(&b_, k0, dx, px);
                        nir_def *ty = nir_ffma(&b_, k0, dy, py);
                        nir_def *tz = nir_fmul(&b_, k0, dz);
                        nir_def *tr0 = nir_ffma(&b_, k0, dw, pw);
                        nir_def *a = nir_fdiv(&b_, nir_fsub(&b_, dx2_dy2, dw2), safe_d);
                        nir_def *c = nir_fsub(&b_, nir_fadd(&b_, nir_fmul(&b_, tx, tx),
                                                            nir_fadd(&b_, nir_fmul(&b_, ty, ty), nir_fmul(&b_, tz, tz))),
                                              nir_fmul(&b_, tr0, tr0));
                        nir_def *disc = nir_fsub(&b_, nir_fmul(&b_, tz, tz), nir_fmul(&b_, a, c));
                        nir_def *cone_ok = nir_iand(&b_, nir_inot(&b_, is_flat),
                                                    nir_iand(&b_, nir_iand(&b_, denom_ok, nir_fgt_imm(&b_, nir_fabs(&b_, a), 1e-8f)),
                                                             nir_fge_imm(&b_, disc, 0.0f)));
                        nir_def *sq = nir_fsqrt(&b_, nir_fmax(&b_, disc, nir_imm_float(&b_, 0.0f)));
                        nir_def *safe_a = nir_bcsel(&b_, nir_fgt_imm(&b_, nir_fabs(&b_, a), 1e-8f), a, nir_imm_float(&b_, 1.0f));
                        nir_def *tau0 = nir_fdiv(&b_, nir_fsub(&b_, tz, sq), safe_a);
                        nir_def *tau1 = nir_fdiv(&b_, nir_fadd(&b_, tz, sq), safe_a);
                        nir_def *t_lo = nir_fmin(&b_, tau0, tau1);
                        nir_def *t_hi = nir_fmax(&b_, tau0, tau1);
                        nir_def *tau_pick = nir_bcsel(&b_, nir_fge(&b_, nir_fadd(&b_, pz, t_lo), smin), t_lo, t_hi);
                        nir_def *du_cone = nir_fclamp(&b_, nir_ffma(&b_, k1, tau_pick, k0),
                                                      nir_imm_float(&b_, -0.25f), nir_imm_float(&b_, 0.25f));

                        /* Fallback Newton step (Flat ribbon & grazing Round). */
                        nir_def *f_n = nir_bcsel(&b_, is_flat, pxdx_pydy,
                                                 nir_fsub(&b_, pxdx_pydy, nir_fmul(&b_, pw, dw)));
                        nir_def *df_n = nir_bcsel(&b_, is_flat, dx2_dy2, nir_fsub(&b_, dx2_dy2, dw2));
                        nir_def *df_ok = nir_fgt_imm(&b_, nir_fabs(&b_, df_n), 1e-10f);
                        nir_def *du_n = nir_bcsel(
                            &b_, df_ok,
                            nir_fneg(&b_, nir_fclamp(&b_, nir_fdiv(&b_, f_n, nir_bcsel(&b_, df_ok, df_n, nir_imm_float(&b_, 1.0f))),
                                                     nir_imm_float(&b_, -0.2f), nir_imm_float(&b_, 0.2f))),
                            nir_imm_float(&b_, 0.0f));

                        nir_def *du = nir_bcsel(&b_, cone_ok, du_cone, du_n);
                        nir_store_var(&b_, u_var, nir_fsat(&b_, nir_fadd(&b_, u, du)), 1);
                        nir_store_var(&b_, it_var, nir_iadd_imm(&b_, it, 1), 1);
                    }
                    nir_pop_loop(&b_, nullptr);

                    /* Final hit evaluation at refined u. */
                    nir_def *u = nir_load_var(&b_, u_var);
                    nir_def *p = nullptr, *d = nullptr;
                    eval_cubic_bezier(&b_, br, u, p, d);
                    nir_def *px = nir_channel(&b_, p, 0), *py = nir_channel(&b_, p, 1);
                    nir_def *pz = nir_channel(&b_, p, 2), *pw = nir_channel(&b_, p, 3);
                    nir_def *dx = nir_channel(&b_, d, 0), *dy = nir_channel(&b_, d, 1);
                    nir_def *dz = nir_channel(&b_, d, 2), *dw = nir_channel(&b_, d, 3);

                    nir_if *if_mode = nir_push_if(&b_, is_flat);
                    {
                        /* Cubic flat ray-oriented ribbon quad check: require converged closest
                         * approach (stationary point or clamped endpoint) so unconverged seeds
                         * on tilted ribbons cannot steal a closer pz from the true root. */
                        nir_def *f_flat = nir_fadd(&b_, nir_fmul(&b_, px, dx), nir_fmul(&b_, py, dy));
                        nir_def *df_flat = nir_fadd(&b_, nir_fmul(&b_, dx, dx), nir_fmul(&b_, dy, dy));
                        nir_def *conv_int = nir_fge(
                            &b_, nir_fmul(&b_, nir_fmax(&b_, df_flat, nir_imm_float(&b_, 1e-6f)),
                                          nir_imm_float(&b_, 1e-3f)),
                            nir_fabs(&b_, f_flat));
                        nir_def *conv_lo = nir_iand(&b_, nir_fge(&b_, nir_imm_float(&b_, 1e-4f), u),
                                                    nir_fge_imm(&b_, f_flat, -1e-4f));
                        nir_def *conv_hi = nir_iand(&b_, nir_fge(&b_, u, nir_imm_float(&b_, 1.0f - 1e-4f)),
                                                    nir_fge(&b_, nir_imm_float(&b_, 1e-4f), f_flat));
                        nir_def *conv_ok = nir_ior(&b_, conv_int, nir_ior(&b_, conv_lo, conv_hi));
                        nir_def *d2_uv = nir_fadd(&b_, nir_fmul(&b_, px, px), nir_fmul(&b_, py, py));
                        nir_def *r2_tol = nir_fmul(&b_, nir_fmul(&b_, pw, pw), nir_imm_float(&b_, 1.00001f));
                        nir_def *cur_hit = nir_load_var(&b_, hit_var);
                        nir_def *cur_best = nir_load_var(&b_, best_s_var);
                        nir_def *ok_f = nir_iand(
                            &b_, conv_ok,
                            nir_iand(&b_, nir_fge_imm(&b_, pw, 0.0f), nir_fge(&b_, r2_tol, d2_uv)));
                        nir_def *in_r = nir_iand(&b_, nir_fge(&b_, pz, smin), nir_fge(&b_, smax, pz));
                        nir_def *better = nir_ior(&b_, nir_inot(&b_, cur_hit), nir_flt(&b_, pz, cur_best));
                        nir_def *acc = nir_iand(&b_, nir_iand(&b_, ok_f, in_r), better);
                        nir_store_var(&b_, hit_var, nir_ior(&b_, cur_hit, acc), 1);
                        nir_store_var(&b_, best_s_var, nir_bcsel(&b_, acc, pz, cur_best), 1);
                        nir_store_var(&b_, best_u_var, nir_bcsel(&b_, acc, u, nir_load_var(&b_, best_u_var)), 1);
                    }
                    nir_push_else(&b_, if_mode);
                    {
                        /* Round tangent-cone / cylinder quadratic intersection. */
                        nir_def *pxdx_pydy = nir_fadd(&b_, nir_fmul(&b_, px, dx), nir_fmul(&b_, py, dy));
                        nir_def *dx2_dy2 = nir_fadd(&b_, nir_fmul(&b_, dx, dx), nir_fmul(&b_, dy, dy));
                        nir_def *dw2 = nir_fmul(&b_, dw, dw);
                        nir_def *denom = nir_fsub(&b_, nir_fadd(&b_, dx2_dy2, nir_fmul(&b_, dz, dz)), dw2);
                        nir_def *denom_ok = nir_fgt_imm(&b_, nir_fabs(&b_, denom), 1e-10f);
                        nir_def *safe_d = nir_bcsel(&b_, denom_ok, denom, nir_imm_float(&b_, 1.0f));
                        nir_def *k0 = nir_fdiv(&b_, nir_fsub(&b_, nir_fmul(&b_, pw, dw), pxdx_pydy), safe_d);
                        nir_def *k1 = nir_fdiv(&b_, dz, safe_d);
                        nir_def *tx = nir_ffma(&b_, k0, dx, px);
                        nir_def *ty = nir_ffma(&b_, k0, dy, py);
                        nir_def *tz = nir_fmul(&b_, k0, dz);
                        nir_def *tr0 = nir_ffma(&b_, k0, dw, pw);
                        nir_def *a = nir_fdiv(&b_, nir_fsub(&b_, dx2_dy2, dw2), safe_d);
                        nir_def *c = nir_fsub(&b_, nir_fadd(&b_, nir_fmul(&b_, tx, tx),
                                                            nir_fadd(&b_, nir_fmul(&b_, ty, ty), nir_fmul(&b_, tz, tz))),
                                              nir_fmul(&b_, tr0, tr0));
                        nir_def *disc = nir_fsub(&b_, nir_fmul(&b_, tz, tz), nir_fmul(&b_, a, c));
                        nir_def *quad_ok = nir_iand(&b_, nir_iand(&b_, denom_ok, nir_fgt_imm(&b_, nir_fabs(&b_, a), 1e-8f)),
                                                    nir_fge_imm(&b_, disc, 0.0f));
                        nir_if *if_q = nir_push_if(&b_, quad_ok);
                        {
                            nir_def *sq = nir_fsqrt(&b_, nir_fmax(&b_, disc, nir_imm_float(&b_, 0.0f)));
                            nir_def *taus[2] = {
                                nir_fdiv(&b_, nir_fsub(&b_, tz, sq), a),
                                nir_fdiv(&b_, nir_fadd(&b_, tz, sq), a),
                            };
                            for (int k = 0; k < 2; ++k) {
                                nir_def *s = nir_fadd(&b_, pz, taus[k]);
                                nir_def *du = nir_ffma(&b_, k1, taus[k], k0);
                                nir_def *u_raw = nir_fadd(&b_, u, du);
                                nir_def *r_hit = nir_ffma(&b_, du, dw, pw);
                                nir_def *cur_hit = nir_load_var(&b_, hit_var);
                                nir_def *cur_best = nir_load_var(&b_, best_s_var);
                                nir_def *ok_h = nir_iand(
                                    &b_,
                                    nir_iand(&b_, nir_fge_imm(&b_, r_hit, 0.0f),
                                             nir_fge(&b_, nir_imm_float(&b_, 0.05f), nir_fabs(&b_, du))),
                                    nir_iand(&b_, nir_fge_imm(&b_, u_raw, -1e-4f),
                                             nir_fge(&b_, nir_imm_float(&b_, 1.0001f), u_raw)));
                                nir_def *in_r = nir_iand(&b_, nir_fge(&b_, s, smin), nir_fge(&b_, smax, s));
                                nir_def *better = nir_ior(&b_, nir_inot(&b_, cur_hit), nir_flt(&b_, s, cur_best));
                                nir_def *acc = nir_iand(&b_, nir_iand(&b_, ok_h, in_r), better);
                                nir_store_var(&b_, hit_var, nir_ior(&b_, cur_hit, acc), 1);
                                nir_store_var(&b_, best_s_var, nir_bcsel(&b_, acc, s, cur_best), 1);
                                nir_store_var(&b_, best_u_var,
                                              nir_bcsel(&b_, acc, nir_fsat(&b_, u_raw), nir_load_var(&b_, best_u_var)), 1);
                            }
                        }
                        nir_pop_if(&b_, if_q);
                    }
                    nir_pop_if(&b_, if_mode);

                    nir_store_var(&b_, seg_idx_var, nir_iadd_imm(&b_, sidx, 1), 1);
                }
                nir_pop_loop(&b_, nullptr);
                }
                nir_pop_if(&b_, if_lin_flat);

                /* Round end caps: 1 = Disk, 2 = Sphere. For subdivided segments (sub_splits > 1),
                 * only emit caps at true parent curve ends (t0 == 0 / t1 == 1), never interior splits. */
                nir_if *if_round = nir_push_if(&b_, nir_inot(&b_, is_flat));
                {
                    nir_def *sub_range_ok = nir_flt(&b_, t0, t1);
                    nir_def *has_start_cap = nir_ior(&b_, nir_inot(&b_, sub_range_ok),
                                                     nir_fge(&b_, nir_imm_float(&b_, 1e-6f), t0));
                    nir_def *has_end_cap = nir_ior(&b_, nir_inot(&b_, sub_range_ok),
                                                   nir_fge(&b_, t1, nir_imm_float(&b_, 1.0f - 1e-6f)));
                    nir_if *if_sph = nir_push_if(&b_, nir_ieq_imm(&b_, end_caps, 2));
                    {
                        nir_if *if_sc = nir_push_if(&b_, has_start_cap);
                        test_curve_cap_sphere(&b_, ro, wn, smin, smax, b_cp[0],
                                              nir_imm_float(&b_, 0.0f), hit_var, best_s_var, best_u_var);
                        nir_pop_if(&b_, if_sc);
                        nir_if *if_ec = nir_push_if(&b_, has_end_cap);
                        test_curve_cap_sphere(&b_, ro, wn, smin, smax, b_cp[3],
                                              nir_imm_float(&b_, 1.0f), hit_var, best_s_var, best_u_var);
                        nir_pop_if(&b_, if_ec);
                    }
                    nir_push_else(&b_, if_sph);
                    {
                        nir_if *if_dsk = nir_push_if(&b_, nir_ieq_imm(&b_, end_caps, 1));
                        {
                            nir_if *if_sc = nir_push_if(&b_, has_start_cap);
                            {
                                nir_def *p0 = nullptr, *d0 = nullptr;
                                eval_cubic_bezier(&b_, b_cp, nir_imm_float(&b_, 0.0f), p0, d0);
                                test_curve_cap_disk(&b_, ro, wn, smin, smax, p0, nir_trim_vector(&b_, d0, 3),
                                                    true, nir_imm_float(&b_, 0.0f), hit_var, best_s_var, best_u_var);
                            }
                            nir_pop_if(&b_, if_sc);
                            nir_if *if_ec = nir_push_if(&b_, has_end_cap);
                            {
                                nir_def *p1 = nullptr, *d1 = nullptr;
                                eval_cubic_bezier(&b_, b_cp, nir_imm_float(&b_, 1.0f), p1, d1);
                                test_curve_cap_disk(&b_, ro, wn, smin, smax, p1, nir_trim_vector(&b_, d1, 3),
                                                    false, nir_imm_float(&b_, 1.0f), hit_var, best_s_var, best_u_var);
                            }
                            nir_pop_if(&b_, if_ec);
                        }
                        nir_pop_if(&b_, if_dsk);
                    }
                    nir_pop_if(&b_, if_sph);
                }
                nir_pop_if(&b_, if_round);

                /* Map local sub-segment u in [0, 1] into parent curve [t0, t1] when valid. */
                nir_def *u_loc = nir_load_var(&b_, best_u_var);
                nir_def *u_mapped = nir_bcsel(&b_, nir_flt(&b_, t0, t1),
                                              nir_fsat(&b_, nir_ffma(&b_, u_loc, nir_fsub(&b_, t1, t0), t0)),
                                              u_loc);
                nir_store_var(&b_, best_u_var, u_mapped, 1);
            }
            nir_pop_if(&b_, if_seg);
        }
        nir_pop_if(&b_, if_hdr);
    }
    nir_pop_if(&b_, if_va);

    out_hit = nir_load_var(&b_, hit_var);
    out_t = nir_fmul(&b_, nir_load_var(&b_, best_s_var), nir_load_var(&b_, inv_dlen_var));
    out_u = nir_load_var(&b_, best_u_var);
    out_seg_id = nir_load_var(&b_, seg_id_out_var);
}

void AirToNirLowerer::emit_rt_sidecar_motion_intersect(nir_def *sidecar_va,
                                                       nir_def *geom_idx,
                                                       nir_def *prim_id,
                                                       nir_def *ro,
                                                       nir_def *rd,
                                                       nir_def *tmin,
                                                       nir_def *tmax_cur,
                                                       nir_def *motion_time,
                                                       nir_def *&out_hit,
                                                       nir_def *&out_t,
                                                       nir_def *&out_bary,
                                                       nir_def *&out_front_face,
                                                       nir_def *&out_is_tri) {
    sidecar_va = resolve_rt_sidecar_dir_va(&b_, sidecar_va, geom_idx);
    /* Exact 'RTMG' 48B header + 36B tri / 24B AABB strides (garnet_rt_motion.h). */
    nir_variable *hit_var = create_temp_var(glsl_bool_type(), "rt04_mt_hit");
    nir_variable *best_t_var = create_temp_var(glsl_float_type(), "rt04_mt_best_t");
    nir_variable *bary_var = create_temp_var(glsl_vec2_type(), "rt04_mt_bary");
    nir_variable *ff_var = create_temp_var(glsl_bool_type(), "rt04_mt_ff");
    nir_variable *is_tri_var = create_temp_var(glsl_bool_type(), "rt04_mt_is_tri");
    nir_store_var(&b_, hit_var, nir_imm_bool(&b_, false), 1);
    nir_store_var(&b_, best_t_var, tmax_cur, 1);
    nir_store_var(&b_, bary_var, nir_imm_vec2(&b_, 0.0f, 0.0f), 3);
    nir_store_var(&b_, ff_var, nir_imm_bool(&b_, false), 1);
    nir_store_var(&b_, is_tri_var, nir_imm_bool(&b_, false), 1);

    nir_if *if_va = nir_push_if(&b_, nir_ine_imm(&b_, sidecar_va, 0));
    {
        nir_def *magic = load_g_u32_imm(&b_, sidecar_va, 0u);
        nir_def *geom_kind = load_g_u32_imm(&b_, sidecar_va, 4u);
        nir_def *kf_count = load_g_u32_imm(&b_, sidecar_va, 8u);
        nir_def *prim_count = load_g_u32_imm(&b_, sidecar_va, 12u);
        nir_def *start_border = load_g_u32_imm(&b_, sidecar_va, 16u);
        nir_def *end_border = load_g_u32_imm(&b_, sidecar_va, 20u);
        nir_def *start_time = load_g_u32_imm(&b_, sidecar_va, 24u);
        nir_def *end_time = load_g_u32_imm(&b_, sidecar_va, 28u);
        nir_def *data_off = load_g_u64_imm(&b_, sidecar_va, 32u);
        nir_def *prim_stride = load_g_u32_imm(&b_, sidecar_va, 40u);

        nir_def *hdr_ok = nir_iand(
            &b_,
            nir_iand(&b_, nir_ieq_imm(&b_, magic, static_cast<int>(kGmNativeRtMotionGeomMagic)),
                     nir_ine_imm(&b_, data_off, 0)),
            nir_iand(&b_, nir_ugt_imm(&b_, kf_count, 0), nir_ult(&b_, prim_id, prim_count)));
        nir_def *border_ok = nir_iand(&b_, nir_ule_imm(&b_, start_border, 1),
                                      nir_ule_imm(&b_, end_border, 1));
        nir_def *time_ok = nir_iand(
            &b_,
            nir_iand(&b_, is_finite_f32(&b_, motion_time), is_finite_f32(&b_, start_time)),
            nir_iand(&b_, is_finite_f32(&b_, end_time), nir_fge(&b_, end_time, start_time)));

        /* Exact motion_time_eval: Clamp (0) vs Vanish (1) borders. */
        nir_def *vanish_lo = nir_iand(&b_, nir_flt(&b_, motion_time, start_time),
                                      nir_ieq_imm(&b_, start_border, 1));
        nir_def *vanish_hi = nir_iand(&b_, nir_flt(&b_, end_time, motion_time),
                                      nir_ieq_imm(&b_, end_border, 1));
        nir_def *active = nir_iand(&b_, nir_iand(&b_, hdr_ok, border_ok),
                                   nir_iand(&b_, time_ok, nir_inot(&b_, nir_ior(&b_, vanish_lo, vanish_hi))));

        nir_if *if_act = nir_push_if(&b_, active);
        {
            nir_def *clamped = nir_fclamp(&b_, motion_time, start_time, end_time);
            nir_def *span = nir_fsub(&b_, end_time, start_time);
            nir_def *multi_kf = nir_iand(&b_, nir_ugt_imm(&b_, kf_count, 1),
                                         nir_fgt_imm(&b_, span, 0.0f));
            nir_def *u = nir_bcsel(&b_, multi_kf,
                                   nir_fsat(&b_, nir_fdiv(&b_, nir_fsub(&b_, clamped, start_time),
                                                          nir_bcsel(&b_, multi_kf, span, nir_imm_float(&b_, 1.0f)))),
                                   nir_imm_float(&b_, 0.0f));
            nir_def *last = nir_iadd_imm(&b_, kf_count, -1);
            nir_def *scaled = nir_fmul(&b_, u, nir_u2f32(&b_, last));
            nir_def *k0_raw = nir_f2u32(&b_, nir_ffloor(&b_, scaled));
            nir_def *at_end = nir_uge(&b_, k0_raw, last);
            nir_def *k0 = nir_bcsel(&b_, at_end, last, k0_raw);
            nir_def *k1 = nir_umin(&b_, nir_iadd_imm(&b_, k0, 1), last);
            nir_def *alpha = nir_bcsel(&b_, nir_ior(&b_, nir_inot(&b_, multi_kf), at_end),
                                       nir_imm_float(&b_, 0.0f),
                                       nir_fsat(&b_, nir_fsub(&b_, scaled, nir_u2f32(&b_, k0))));

            nir_def *base_va = nir_iadd(&b_, sidecar_va, data_off);
            nir_def *prim_kf_base64 = nir_imul(&b_, nir_u2u64(&b_, prim_id), nir_u2u64(&b_, kf_count));

            nir_if *if_tri = nir_push_if(&b_, nir_ieq_imm(&b_, geom_kind, 0));
            {
                /* geom_kind == 0: triangles (36B stride: 3 x packed vec3). */
                nir_def *stride = nir_bcsel(&b_, nir_uge_imm(&b_, prim_stride, static_cast<int>(kGmNativeRtMotionTriStrideBytes)),
                                              prim_stride, nir_imm_int(&b_, static_cast<int>(kGmNativeRtMotionTriStrideBytes)));
                nir_def *stride64 = nir_u2u64(&b_, stride);
                nir_def *va0 = nir_iadd(&b_, base_va, nir_imul(&b_, nir_iadd(&b_, prim_kf_base64, nir_u2u64(&b_, k0)), stride64));
                nir_def *va1 = nir_iadd(&b_, base_va, nir_imul(&b_, nir_iadd(&b_, prim_kf_base64, nir_u2u64(&b_, k1)), stride64));

                nir_def *v0 = lerp3(&b_, load_g_vec3(&b_, va0), load_g_vec3(&b_, va1), alpha);
                nir_def *v1 = lerp3(&b_, load_g_vec3(&b_, nir_iadd_imm(&b_, va0, 12)),
                                    load_g_vec3(&b_, nir_iadd_imm(&b_, va1, 12)), alpha);
                nir_def *v2 = lerp3(&b_, load_g_vec3(&b_, nir_iadd_imm(&b_, va0, 24)),
                                    load_g_vec3(&b_, nir_iadd_imm(&b_, va1, 24)), alpha);

                /* Exact Moller-Trumbore intersection (garnet_rt_motion.h:596-614). */
                nir_def *e1 = nir_fsub(&b_, v1, v0);
                nir_def *e2 = nir_fsub(&b_, v2, v0);
                nir_def *h = cross3(&b_, rd, e2);
                nir_def *det = dot3(&b_, e1, h);
                nir_def *det_ok = nir_fgt_imm(&b_, nir_fabs(&b_, det), 1e-10f);
                nir_def *inv_det = nir_fdiv(&b_, nir_imm_float(&b_, 1.0f),
                                            nir_bcsel(&b_, det_ok, det, nir_imm_float(&b_, 1.0f)));
                nir_def *s = nir_fsub(&b_, ro, v0);
                nir_def *bu = nir_fmul(&b_, inv_det, dot3(&b_, s, h));
                nir_def *q = cross3(&b_, s, e1);
                nir_def *bv = nir_fmul(&b_, inv_det, dot3(&b_, rd, q));
                nir_def *thit = nir_fmul(&b_, inv_det, dot3(&b_, e2, q));

                nir_def *bary_ok = nir_iand(&b_,
                                            nir_iand(&b_, nir_fge_imm(&b_, bu, 0.0f), nir_fge_imm(&b_, bv, 0.0f)),
                                            nir_fge(&b_, nir_imm_float(&b_, 1.0f), nir_fadd(&b_, bu, bv)));
                nir_def *t_ok = nir_iand(&b_, nir_fge(&b_, thit, tmin), nir_fge(&b_, tmax_cur, thit));
                nir_def *tri_hit = nir_iand(&b_, nir_iand(&b_, det_ok, bary_ok), t_ok);
                /* Metal CW default front-facing: dot((v1-v0)x(v2-v0), rd) >= 0 <=> det <= 0. */
                nir_def *cw_front = nir_fge(&b_, nir_imm_float(&b_, 0.0f), det);
                nir_store_var(&b_, hit_var, tri_hit, 1);
                nir_store_var(&b_, best_t_var, nir_bcsel(&b_, tri_hit, thit, tmax_cur), 1);
                nir_store_var(&b_, bary_var, nir_vec2(&b_, bu, bv), 3);
                nir_store_var(&b_, ff_var, cw_front, 1);
                nir_store_var(&b_, is_tri_var, nir_imm_bool(&b_, true), 1);
            }
            nir_push_else(&b_, if_tri);
            {
                nir_if *if_aabb = nir_push_if(&b_, nir_ieq_imm(&b_, geom_kind, 1));
                {
                    /* geom_kind == 1: AABBs (24B stride: min_xyz, max_xyz). */
                    nir_def *stride = nir_bcsel(&b_, nir_uge_imm(&b_, prim_stride, static_cast<int>(kGmNativeRtMotionAabbStrideBytes)),
                                                  prim_stride, nir_imm_int(&b_, static_cast<int>(kGmNativeRtMotionAabbStrideBytes)));
                    nir_def *stride64 = nir_u2u64(&b_, stride);
                    nir_def *va0 = nir_iadd(&b_, base_va, nir_imul(&b_, nir_iadd(&b_, prim_kf_base64, nir_u2u64(&b_, k0)), stride64));
                    nir_def *va1 = nir_iadd(&b_, base_va, nir_imul(&b_, nir_iadd(&b_, prim_kf_base64, nir_u2u64(&b_, k1)), stride64));

                    nir_def *bmin = lerp3(&b_, load_g_vec3(&b_, va0), load_g_vec3(&b_, va1), alpha);
                    nir_def *bmax = lerp3(&b_, load_g_vec3(&b_, nir_iadd_imm(&b_, va0, 12)),
                                          load_g_vec3(&b_, nir_iadd_imm(&b_, va1, 12)), alpha);

                    nir_def *t_enter = tmin;
                    nir_def *t_exit = tmax_cur;
                    nir_def *slab_ok = nir_imm_bool(&b_, true);
                    for (unsigned ax = 0u; ax < 3u; ++ax) {
                        nir_def *ro_a = nir_channel(&b_, ro, ax);
                        nir_def *rd_a = nir_channel(&b_, rd, ax);
                        nir_def *mn_a = nir_channel(&b_, bmin, ax);
                        nir_def *mx_a = nir_channel(&b_, bmax, ax);
                        nir_def *par = nir_fge(&b_, nir_imm_float(&b_, 1e-12f), nir_fabs(&b_, rd_a));
                        nir_def *safe_d = nir_bcsel(&b_, par, nir_imm_float(&b_, 1.0f), rd_a);
                        nir_def *t0_a = nir_fdiv(&b_, nir_fsub(&b_, mn_a, ro_a), safe_d);
                        nir_def *t1_a = nir_fdiv(&b_, nir_fsub(&b_, mx_a, ro_a), safe_d);
                        nir_def *t_lo = nir_fmin(&b_, t0_a, t1_a);
                        nir_def *t_hi = nir_fmax(&b_, t0_a, t1_a);
                        nir_def *inside_par = nir_iand(&b_, nir_fge(&b_, ro_a, mn_a), nir_fge(&b_, mx_a, ro_a));
                        slab_ok = nir_iand(&b_, slab_ok, nir_ior(&b_, nir_inot(&b_, par), inside_par));
                        t_enter = nir_bcsel(&b_, par, t_enter, nir_fmax(&b_, t_enter, t_lo));
                        t_exit = nir_bcsel(&b_, par, t_exit, nir_fmin(&b_, t_exit, t_hi));
                    }
                    nir_def *box_hit = nir_iand(&b_, slab_ok,
                                                nir_iand(&b_, nir_fge(&b_, t_exit, t_enter),
                                                         nir_iand(&b_, nir_fge(&b_, t_enter, tmin),
                                                                  nir_fge(&b_, tmax_cur, t_enter))));
                    nir_store_var(&b_, hit_var, box_hit, 1);
                    nir_store_var(&b_, best_t_var, nir_bcsel(&b_, box_hit, t_enter, tmax_cur), 1);
                }
                nir_pop_if(&b_, if_aabb);
            }
            nir_pop_if(&b_, if_tri);
        }
        nir_pop_if(&b_, if_act);
    }
    nir_pop_if(&b_, if_va);

    out_hit = nir_load_var(&b_, hit_var);
    out_t = nir_load_var(&b_, best_t_var);
    out_bary = nir_load_var(&b_, bary_var);
    out_front_face = nir_load_var(&b_, ff_var);
    out_is_tri = nir_load_var(&b_, is_tri_var);
}

void AirToNirLowerer::emit_rt_sidecar_motion_tlas_eval(nir_def *rtmt_va,
                                                       nir_def *inst_id,
                                                       nir_def *world_ro,
                                                       nir_def *world_rd,
                                                       nir_def *cull_mask,
                                                       nir_def *motion_time,
                                                       RtMotionTlasEvalResult &out) {
    /* Exact 'RTMT' motion-instance TLAS sidecar evaluation matching garnet_rt_motion.h:
     *   - Header (32B, 64B-padded): magic('RTMT'), instance_count, xform_type (0=4x3, 1=SRT),
     *     xform_count, inst_meta_off, xform_data_off, optional child_sidecar_table_off @ +32
     *     (present iff inst_meta_off >= 40).
     *   - Per-instance record (64B @ inst_meta_off + inst_id*64): blas_bda, xform_start,
     *     xform_count, start_border, end_border, start_time, end_time, options, ift_offset,
     *     user_id, mask.
     *   - Transform keyframes (@ xform_data_off): 48B PackedFloat4x3 or 64B Component SRT. */
    auto dot4 = [](nir_builder *b, nir_def *a, nir_def *c) -> nir_def * {
        return nir_fadd(
            b,
            nir_fadd(b, nir_fmul(b, nir_channel(b, a, 0), nir_channel(b, c, 0)),
                     nir_fmul(b, nir_channel(b, a, 1), nir_channel(b, c, 1))),
            nir_fadd(b, nir_fmul(b, nir_channel(b, a, 2), nir_channel(b, c, 2)),
                     nir_fmul(b, nir_channel(b, a, 3), nir_channel(b, c, 3))));
    };
    auto atan_f32 = [](nir_builder *b, nir_def *x) -> nir_def * {
        nir_def *ax = nir_fabs(b, x);
        nir_def *gt1 = nir_flt(b, nir_imm_float(b, 1.0f), ax);
        nir_def *t = nir_bcsel(b, gt1, nir_frcp(b, ax), ax);
        nir_def *t2 = nir_fmul(b, t, t);
        nir_def *p = nir_ffma(b, t2, nir_imm_float(b, -0.013480470f), nir_imm_float(b, 0.057477314f));
        p = nir_ffma(b, p, t2, nir_imm_float(b, -0.121239071f));
        p = nir_ffma(b, p, t2, nir_imm_float(b, 0.195635925f));
        p = nir_ffma(b, p, t2, nir_imm_float(b, -0.332994597f));
        p = nir_ffma(b, p, t2, nir_imm_float(b, 0.999995630f));
        nir_def *r = nir_fmul(b, t, p);
        r = nir_bcsel(b, gt1, nir_fsub(b, nir_imm_float(b, 1.5707963268f), r), r);
        return nir_bcsel(b, nir_flt(b, x, nir_imm_float(b, 0.0f)), nir_fneg(b, r), r);
    };
    auto acos_unit_f32 = [&](nir_builder *b, nir_def *x) -> nir_def * {
        nir_def *xc = nir_fclamp(b, x, nir_imm_float(b, 0.0f), nir_imm_float(b, 1.0f));
        nir_def *denom = nir_fsqrt(
            b, nir_fmax(b, nir_fsub(b, nir_imm_float(b, 1.0f), nir_fmul(b, xc, xc)),
                        nir_imm_float(b, 1e-20f)));
        return nir_fsub(b, nir_imm_float(b, 1.5707963268f), atan_f32(b, nir_fdiv(b, xc, denom)));
    };
    auto load_g_u64 = [](nir_builder *b, nir_def *va) -> nir_def * {
        return nir_pack_64_2x32(b, nir_load_global(b, 2, 32, va, .access = kRoAcc, .align_mul = 4u));
    };

    nir_variable *valid_var = create_temp_var(glsl_bool_type(), "rtmt_valid");
    nir_variable *blas_var = create_temp_var(glsl_uint64_t_type(), "rtmt_blas");
    nir_variable *csc_var = create_temp_var(glsl_uint64_t_type(), "rtmt_csc");
    nir_variable *opts_var = create_temp_var(glsl_uint_type(), "rtmt_opts");
    nir_variable *lro_var = create_temp_var(glsl_vec_type(3), "rtmt_lro");
    nir_variable *lrd_var = create_temp_var(glsl_vec_type(3), "rtmt_lrd");
    nir_variable *otw_vars[4];
    nir_variable *wto_vars[4];
    for (unsigned c = 0u; c < 4u; ++c) {
        std::string on = "rtmt_otw_" + std::to_string(c);
        std::string wn = "rtmt_wto_" + std::to_string(c);
        otw_vars[c] = create_temp_var(glsl_vec_type(3), on.c_str());
        wto_vars[c] = create_temp_var(glsl_vec_type(3), wn.c_str());
        nir_def *id = nir_imm_vec3(&b_, c == 0u ? 1.0f : 0.0f,
                                   c == 1u ? 1.0f : 0.0f,
                                   c == 2u ? 1.0f : 0.0f);
        nir_store_var(&b_, otw_vars[c], id, 7);
        nir_store_var(&b_, wto_vars[c], id, 7);
    }
    nir_store_var(&b_, valid_var, nir_imm_bool(&b_, false), 1);
    nir_store_var(&b_, blas_var, nir_imm_int64(&b_, 0), 1);
    nir_store_var(&b_, csc_var, nir_imm_int64(&b_, 0), 1);
    nir_store_var(&b_, opts_var, nir_imm_int(&b_, 0), 1);
    nir_store_var(&b_, lro_var, world_ro, 7);
    nir_store_var(&b_, lrd_var, world_rd, 7);

    nir_if *if_va = nir_push_if(&b_, nir_ine_imm(&b_, rtmt_va, 0));
    {
        nir_def *magic = load_g_u32_imm(&b_, rtmt_va, 0u);
        nir_def *inst_count = load_g_u32_imm(&b_, rtmt_va, 4u);
        nir_def *xform_type = load_g_u32_imm(&b_, rtmt_va, 8u);
        nir_def *total_xforms = load_g_u32_imm(&b_, rtmt_va, 12u);
        nir_def *inst_meta_off = load_g_u64_imm(&b_, rtmt_va, 16u);
        nir_def *xform_data_off = load_g_u64_imm(&b_, rtmt_va, 24u);

        nir_def *hdr_ok = nir_iand(
            &b_,
            nir_iand(&b_, nir_ieq_imm(&b_, magic, static_cast<int>(kGmNativeRtMotionTlasMagic)),
                     nir_ult(&b_, inst_id, inst_count)),
            nir_iand(&b_, nir_iand(&b_, nir_ine_imm(&b_, inst_meta_off, 0),
                                   nir_ine_imm(&b_, xform_data_off, 0)),
                     nir_ule_imm(&b_, xform_type, 1)));
        nir_if *if_hdr = nir_push_if(&b_, hdr_ok);
        {
            nir_def *inst_va = nir_iadd(&b_, nir_iadd(&b_, rtmt_va, inst_meta_off),
                                        nir_imul_imm(&b_, nir_u2u64(&b_, inst_id), 64));
            nir_def *blas_bda = load_g_u64_imm(&b_, inst_va, 0u);
            nir_def *xf_start = load_g_u32_imm(&b_, inst_va, 8u);
            nir_def *xf_cnt = load_g_u32_imm(&b_, inst_va, 12u);
            nir_def *start_border = load_g_u32_imm(&b_, inst_va, 16u);
            nir_def *end_border = load_g_u32_imm(&b_, inst_va, 20u);
            nir_def *start_time = load_g_u32_imm(&b_, inst_va, 24u);
            nir_def *end_time = load_g_u32_imm(&b_, inst_va, 28u);
            nir_def *inst_opts = load_g_u32_imm(&b_, inst_va, 32u);
            nir_def *inst_mask = load_g_u32_imm(&b_, inst_va, 44u);

            nir_def *mask_ok = nir_ine_imm(&b_, nir_iand(&b_, inst_mask, cull_mask), 0);
            nir_def *xf_range_ok = nir_iand(
                &b_, nir_iand(&b_, nir_ine_imm(&b_, blas_bda, 0), nir_ugt_imm(&b_, xf_cnt, 0)),
                nir_iand(&b_, nir_uge(&b_, total_xforms, xf_start),
                         nir_uge(&b_, nir_isub(&b_, total_xforms, xf_start), xf_cnt)));
            nir_def *border_ok = nir_iand(&b_, nir_ule_imm(&b_, start_border, 1),
                                          nir_ule_imm(&b_, end_border, 1));
            nir_def *time_ok = nir_iand(
                &b_,
                nir_iand(&b_, is_finite_f32(&b_, motion_time), is_finite_f32(&b_, start_time)),
                nir_iand(&b_, is_finite_f32(&b_, end_time), nir_fge(&b_, end_time, start_time)));
            nir_def *vanish_lo = nir_iand(&b_, nir_flt(&b_, motion_time, start_time),
                                          nir_ieq_imm(&b_, start_border, 1));
            nir_def *vanish_hi = nir_iand(&b_, nir_flt(&b_, end_time, motion_time),
                                          nir_ieq_imm(&b_, end_border, 1));
            nir_def *active = nir_iand(
                &b_, nir_iand(&b_, mask_ok, xf_range_ok),
                nir_iand(&b_, nir_iand(&b_, border_ok, time_ok),
                         nir_inot(&b_, nir_ior(&b_, vanish_lo, vanish_hi))));

            nir_if *if_act = nir_push_if(&b_, active);
            {
                nir_def *clamped = nir_fclamp(&b_, motion_time, start_time, end_time);
                nir_def *span = nir_fsub(&b_, end_time, start_time);
                nir_def *multi_kf = nir_iand(&b_, nir_ugt_imm(&b_, xf_cnt, 1),
                                             nir_fgt_imm(&b_, span, 0.0f));
                nir_def *u = nir_bcsel(
                    &b_, multi_kf,
                    nir_fsat(&b_, nir_fdiv(&b_, nir_fsub(&b_, clamped, start_time),
                                           nir_bcsel(&b_, multi_kf, span, nir_imm_float(&b_, 1.0f)))),
                    nir_imm_float(&b_, 0.0f));
                nir_def *last = nir_iadd_imm(&b_, xf_cnt, -1);
                nir_def *scaled = nir_fmul(&b_, u, nir_u2f32(&b_, last));
                nir_def *k0_raw = nir_f2u32(&b_, nir_ffloor(&b_, scaled));
                nir_def *at_end = nir_uge(&b_, k0_raw, last);
                nir_def *k0 = nir_bcsel(&b_, at_end, last, k0_raw);
                nir_def *k1 = nir_umin(&b_, nir_iadd_imm(&b_, k0, 1), last);
                nir_def *alpha = nir_bcsel(&b_, nir_ior(&b_, nir_inot(&b_, multi_kf), at_end),
                                           nir_imm_float(&b_, 0.0f),
                                           nir_fsat(&b_, nir_fsub(&b_, scaled, nir_u2f32(&b_, k0))));

                nir_def *xf_base = nir_iadd(&b_, rtmt_va, xform_data_off);
                nir_def *idx0 = nir_iadd(&b_, xf_start, k0);
                nir_def *idx1 = nir_iadd(&b_, xf_start, k1);

                nir_variable *mat_ok_var = create_temp_var(glsl_bool_type(), "rtmt_mat_ok");
                nir_store_var(&b_, mat_ok_var, nir_imm_bool(&b_, false), 1);

                nir_if *if_4x3 = nir_push_if(&b_, nir_ieq_imm(&b_, xform_type, 0));
                {
                    /* xform_type == 0: MTLPackedFloat4x3 (48B: 4 column vec3s). */
                    nir_def *va0 = nir_iadd(&b_, xf_base, nir_imul_imm(&b_, nir_u2u64(&b_, idx0), 48));
                    nir_def *va1 = nir_iadd(&b_, xf_base, nir_imul_imm(&b_, nir_u2u64(&b_, idx1), 48));
                    for (unsigned c = 0u; c < 4u; ++c) {
                        nir_def *a_c = load_g_vec3(&b_, nir_iadd_imm(&b_, va0, static_cast<int64_t>(c * 12u)));
                        nir_def *b_c = load_g_vec3(&b_, nir_iadd_imm(&b_, va1, static_cast<int64_t>(c * 12u)));
                        nir_store_var(&b_, otw_vars[c], lerp3(&b_, a_c, b_c, alpha), 7);
                    }
                    nir_store_var(&b_, mat_ok_var, nir_imm_bool(&b_, true), 1);
                }
                nir_push_else(&b_, if_4x3);
                {
                    /* xform_type == 1: MTLComponentTransform (64B: scale, shear, pivot, rot4, trans). */
                    nir_def *va0 = nir_iadd(&b_, xf_base, nir_imul_imm(&b_, nir_u2u64(&b_, idx0), 64));
                    nir_def *va1 = nir_iadd(&b_, xf_base, nir_imul_imm(&b_, nir_u2u64(&b_, idx1), 64));
                    nir_def *sc = lerp3(&b_, load_g_vec3(&b_, va0), load_g_vec3(&b_, va1), alpha);
                    nir_def *sh = lerp3(&b_, load_g_vec3(&b_, nir_iadd_imm(&b_, va0, 12)),
                                        load_g_vec3(&b_, nir_iadd_imm(&b_, va1, 12)), alpha);
                    nir_def *pv = lerp3(&b_, load_g_vec3(&b_, nir_iadd_imm(&b_, va0, 24)),
                                        load_g_vec3(&b_, nir_iadd_imm(&b_, va1, 24)), alpha);
                    nir_def *q0_raw = load_g_vec4(&b_, nir_iadd_imm(&b_, va0, 36));
                    nir_def *q1_raw = load_g_vec4(&b_, nir_iadd_imm(&b_, va1, 36));
                    nir_def *tr = lerp3(&b_, load_g_vec3(&b_, nir_iadd_imm(&b_, va0, 52)),
                                        load_g_vec3(&b_, nir_iadd_imm(&b_, va1, 52)), alpha);

                    nir_def *n0 = nir_fsqrt(&b_, dot4(&b_, q0_raw, q0_raw));
                    nir_def *n1 = nir_fsqrt(&b_, dot4(&b_, q1_raw, q1_raw));
                    nir_def *q_ok = nir_iand(&b_, nir_fgt_imm(&b_, n0, 1e-12f),
                                             nir_fgt_imm(&b_, n1, 1e-12f));
                    nir_if *if_qok = nir_push_if(&b_, q_ok);
                    {
                        nir_def *qa = nir_fdiv(&b_, q0_raw, n0);
                        nir_def *qb0 = nir_fdiv(&b_, q1_raw, n1);
                        nir_def *d0 = dot4(&b_, qa, qb0);
                        nir_def *neg_d = nir_flt_imm(&b_, d0, 0.0f);
                        nir_def *qb = nir_bcsel(&b_, neg_d, nir_fneg(&b_, qb0), qb0);
                        nir_def *d = nir_fmin(&b_, nir_fabs(&b_, d0), nir_imm_float(&b_, 1.0f));

                        /* Shortest-arc SLERP (nlerp when dot > 0.9995, else sin/cos slerp). */
                        nir_def *nlerp = nir_ffma(&b_, nir_fsub(&b_, qb, qa), alpha, qa);
                        nir_def *theta0 = acos_unit_f32(&b_, d);
                        nir_def *sin0 = nir_fsin(&b_, theta0);
                        nir_def *safe_sin0 = nir_bcsel(&b_, nir_fgt_imm(&b_, nir_fabs(&b_, sin0), 1e-12f),
                                                       sin0, nir_imm_float(&b_, 1.0f));
                        nir_def *theta = nir_fmul(&b_, theta0, alpha);
                        nir_def *s1 = nir_fdiv(&b_, nir_fsin(&b_, theta), safe_sin0);
                        nir_def *s0 = nir_fsub(&b_, nir_fcos(&b_, theta), nir_fmul(&b_, d, s1));
                        nir_def *slerp = nir_fadd(&b_, nir_fmul(&b_, qa, s0), nir_fmul(&b_, qb, s1));
                        nir_def *q_mix = nir_bcsel(&b_, nir_fgt_imm(&b_, d, 0.9995f), nlerp, slerp);
                        nir_def *qn = nir_fsqrt(&b_, nir_fmax(&b_, dot4(&b_, q_mix, q_mix),
                                                              nir_imm_float(&b_, 1e-24f)));
                        nir_def *q = nir_fdiv(&b_, q_mix, qn);

                        nir_def *qx = nir_channel(&b_, q, 0), *qy = nir_channel(&b_, q, 1);
                        nir_def *qz = nir_channel(&b_, q, 2), *qw = nir_channel(&b_, q, 3);
                        nir_def *x2 = nir_fadd(&b_, qx, qx), *y2 = nir_fadd(&b_, qy, qy), *z2 = nir_fadd(&b_, qz, qz);
                        nir_def *xx = nir_fmul(&b_, qx, x2), *xy = nir_fmul(&b_, qx, y2), *xz = nir_fmul(&b_, qx, z2);
                        nir_def *yy = nir_fmul(&b_, qy, y2), *yz = nir_fmul(&b_, qy, z2), *zz = nir_fmul(&b_, qz, z2);
                        nir_def *wx = nir_fmul(&b_, qw, x2), *wy = nir_fmul(&b_, qw, y2), *wz = nir_fmul(&b_, qw, z2);
                        nir_def *one = nir_imm_float(&b_, 1.0f);

                        /* Rotation matrix columns r0, r1, r2 (garnet_rt_motion.h:181-185). */
                        nir_def *r0 = nir_vec3(&b_, nir_fsub(&b_, one, nir_fadd(&b_, yy, zz)),
                                               nir_fadd(&b_, xy, wz), nir_fsub(&b_, xz, wy));
                        nir_def *r1 = nir_vec3(&b_, nir_fsub(&b_, xy, wz),
                                               nir_fsub(&b_, one, nir_fadd(&b_, xx, zz)),
                                               nir_fadd(&b_, yz, wx));
                        nir_def *r2 = nir_vec3(&b_, nir_fadd(&b_, xz, wy),
                                               nir_fsub(&b_, yz, wx),
                                               nir_fsub(&b_, one, nir_fadd(&b_, xx, yy)));

                        /* M = R * SS, T_col = R * pivot + translation (garnet_rt_motion.h:186-201). */
                        nir_def *sx = nir_channel(&b_, sc, 0), *sy = nir_channel(&b_, sc, 1), *sz = nir_channel(&b_, sc, 2);
                        nir_def *sh0 = nir_channel(&b_, sh, 0), *sh1 = nir_channel(&b_, sh, 1), *sh2 = nir_channel(&b_, sh, 2);
                        nir_def *px = nir_channel(&b_, pv, 0), *py = nir_channel(&b_, pv, 1), *pz = nir_channel(&b_, pv, 2);

                        nir_def *c0 = nir_fmul(&b_, r0, sx);
                        nir_def *c1 = nir_ffma(&b_, r0, sh0, nir_fmul(&b_, r1, sy));
                        nir_def *c2 = nir_ffma(&b_, r0, sh1, nir_ffma(&b_, r1, sh2, nir_fmul(&b_, r2, sz)));
                        nir_def *c3 = nir_ffma(&b_, r0, px, nir_ffma(&b_, r1, py, nir_ffma(&b_, r2, pz, tr)));

                        nir_store_var(&b_, otw_vars[0], c0, 7);
                        nir_store_var(&b_, otw_vars[1], c1, 7);
                        nir_store_var(&b_, otw_vars[2], c2, 7);
                        nir_store_var(&b_, otw_vars[3], c3, 7);
                        nir_store_var(&b_, mat_ok_var, nir_imm_bool(&b_, true), 1);
                    }
                    nir_pop_if(&b_, if_qok);
                }
                nir_pop_if(&b_, if_4x3);

                nir_if *if_mok = nir_push_if(&b_, nir_load_var(&b_, mat_ok_var));
                {
                    /* Exact 3x4 affine inversion (garnet_rt_motion.h:242-278). */
                    nir_def *mc0 = nir_load_var(&b_, otw_vars[0]);
                    nir_def *mc1 = nir_load_var(&b_, otw_vars[1]);
                    nir_def *mc2 = nir_load_var(&b_, otw_vars[2]);
                    nir_def *mc3 = nir_load_var(&b_, otw_vars[3]);

                    nir_def *a00 = nir_channel(&b_, mc0, 0), *a10 = nir_channel(&b_, mc0, 1), *a20 = nir_channel(&b_, mc0, 2);
                    nir_def *a01 = nir_channel(&b_, mc1, 0), *a11 = nir_channel(&b_, mc1, 1), *a21 = nir_channel(&b_, mc1, 2);
                    nir_def *a02 = nir_channel(&b_, mc2, 0), *a12 = nir_channel(&b_, mc2, 1), *a22 = nir_channel(&b_, mc2, 2);

                    nir_def *cof00 = nir_fsub(&b_, nir_fmul(&b_, a11, a22), nir_fmul(&b_, a12, a21));
                    nir_def *cof01 = nir_fsub(&b_, nir_fmul(&b_, a12, a20), nir_fmul(&b_, a10, a22));
                    nir_def *cof02 = nir_fsub(&b_, nir_fmul(&b_, a10, a21), nir_fmul(&b_, a11, a20));
                    nir_def *det = nir_ffma(&b_, a00, cof00, nir_ffma(&b_, a01, cof01, nir_fmul(&b_, a02, cof02)));
                    nir_def *det_ok = nir_iand(&b_, is_finite_f32(&b_, det),
                                               nir_fgt_imm(&b_, nir_fabs(&b_, det), 1e-12f));
                    nir_if *if_det = nir_push_if(&b_, det_ok);
                    {
                        nir_def *idet = nir_fdiv(&b_, nir_imm_float(&b_, 1.0f), det);
                        nir_def *i00 = nir_fmul(&b_, cof00, idet);
                        nir_def *i01 = nir_fmul(&b_, nir_fsub(&b_, nir_fmul(&b_, a02, a21), nir_fmul(&b_, a01, a22)), idet);
                        nir_def *i02 = nir_fmul(&b_, nir_fsub(&b_, nir_fmul(&b_, a01, a12), nir_fmul(&b_, a02, a11)), idet);
                        nir_def *i10 = nir_fmul(&b_, cof01, idet);
                        nir_def *i11 = nir_fmul(&b_, nir_fsub(&b_, nir_fmul(&b_, a00, a22), nir_fmul(&b_, a02, a20)), idet);
                        nir_def *i12 = nir_fmul(&b_, nir_fsub(&b_, nir_fmul(&b_, a02, a10), nir_fmul(&b_, a00, a12)), idet);
                        nir_def *i20 = nir_fmul(&b_, cof02, idet);
                        nir_def *i21 = nir_fmul(&b_, nir_fsub(&b_, nir_fmul(&b_, a01, a20), nir_fmul(&b_, a00, a21)), idet);
                        nir_def *i22 = nir_fmul(&b_, nir_fsub(&b_, nir_fmul(&b_, a00, a11), nir_fmul(&b_, a01, a10)), idet);

                        nir_def *ic0 = nir_vec3(&b_, i00, i10, i20);
                        nir_def *ic1 = nir_vec3(&b_, i01, i11, i21);
                        nir_def *ic2 = nir_vec3(&b_, i02, i12, i22);
                        nir_def *tx = nir_channel(&b_, mc3, 0), *ty = nir_channel(&b_, mc3, 1), *tz = nir_channel(&b_, mc3, 2);
                        nir_def *ic3 = nir_fneg(
                            &b_, nir_ffma(&b_, ic0, tx, nir_ffma(&b_, ic1, ty, nir_fmul(&b_, ic2, tz))));

                        nir_store_var(&b_, wto_vars[0], ic0, 7);
                        nir_store_var(&b_, wto_vars[1], ic1, 7);
                        nir_store_var(&b_, wto_vars[2], ic2, 7);
                        nir_store_var(&b_, wto_vars[3], ic3, 7);

                        nir_def *lro = nir_ffma(
                            &b_, ic0, nir_channel(&b_, world_ro, 0),
                            nir_ffma(&b_, ic1, nir_channel(&b_, world_ro, 1),
                                     nir_ffma(&b_, ic2, nir_channel(&b_, world_ro, 2), ic3)));
                        nir_def *lrd = nir_ffma(
                            &b_, ic0, nir_channel(&b_, world_rd, 0),
                            nir_ffma(&b_, ic1, nir_channel(&b_, world_rd, 1),
                                     nir_fmul(&b_, ic2, nir_channel(&b_, world_rd, 2))));

                        nir_store_var(&b_, lro_var, lro, 7);
                        nir_store_var(&b_, lrd_var, lrd, 7);
                        nir_store_var(&b_, blas_var, blas_bda, 1);
                        nir_store_var(&b_, opts_var, inst_opts, 1);

                        /* Optional per-instance child sidecar table offset @ rtmt_va + 32
                         * (present when inst_meta_off >= 40, e.g. 64B-aligned header). */
                        nir_if *if_ext = nir_push_if(&b_, nir_uge_imm(&b_, inst_meta_off, 40));
                        {
                            nir_def *ctbl_off = load_g_u64_imm(&b_, rtmt_va, 32u);
                            nir_if *if_ctbl = nir_push_if(&b_, nir_ine_imm(&b_, ctbl_off, 0));
                            {
                                nir_def *entry_va = nir_iadd(
                                    &b_, nir_iadd(&b_, rtmt_va, ctbl_off),
                                    nir_imul_imm(&b_, nir_u2u64(&b_, inst_id), 8));
                                nir_store_var(&b_, csc_var, load_g_u64(&b_, entry_va), 1);
                            }
                            nir_pop_if(&b_, if_ctbl);
                        }
                        nir_pop_if(&b_, if_ext);

                        nir_store_var(&b_, valid_var, nir_imm_bool(&b_, true), 1);
                    }
                    nir_pop_if(&b_, if_det);
                }
                nir_pop_if(&b_, if_mok);
            }
            nir_pop_if(&b_, if_act);
        }
        nir_pop_if(&b_, if_hdr);
    }
    nir_pop_if(&b_, if_va);

    out.valid = nir_load_var(&b_, valid_var);
    out.blas_bda = nir_load_var(&b_, blas_var);
    out.child_sc_va = nir_load_var(&b_, csc_var);
    out.options = nir_load_var(&b_, opts_var);
    out.local_ro = nir_load_var(&b_, lro_var);
    out.local_rd = nir_load_var(&b_, lrd_var);
    for (unsigned c = 0u; c < 4u; ++c) {
        out.otw_cols[c] = nir_load_var(&b_, otw_vars[c]);
        out.wto_cols[c] = nir_load_var(&b_, wto_vars[c]);
    }
}

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
