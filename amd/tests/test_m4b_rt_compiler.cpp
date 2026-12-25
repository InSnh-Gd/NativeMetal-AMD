// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// GFX12 Hardware Ray Tracing Compiler Verification Suite:
//   1. AIR RT Front-End lowering (triangle, bounding-box, curve, motion, MLAS, IFT, VFT)
//   2. Single-level HW LDS stack (image_bvh8_intersect_ray + ds_bvh_stack_push8_pop1_rtn_b32)
//   3. Multi-level MLAS software stack (LDS & 256B odd-interleaved scratch, zero bvh_stack_rtn)
//   4. Dual-strategy IFT & VFT (small inline switch <= 4 vs large ACO indirect call s_swappc_b64)
//   5. Fail-closed invalid stack/MLAS/table/ABI rejections
//   6. GFX1200 & GFX1201 ISA verification + zero SPIR-V magic in serialized NIR blobs

#include "gm_air_metadata.h"
#include "gm_air_to_nir.h"
#include "gm_bitcode_reader.h"
#include "gm_mesa_aco_bridge.h"
#include "gm_mesa_gfx_bridge.h"
#include "aco_nir_call_attribs.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace gm::air;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char *label, const std::string &detail = {}) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", label);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s%s%s\n", label,
                     detail.empty() ? "" : ": ", detail.c_str());
    }
}

bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    if (sz <= 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), sz));
}

bool contains_spirv_magic(const std::vector<uint8_t> &buf) {
    static constexpr uint8_t kLe[4] = {0x03u, 0x02u, 0x23u, 0x07u};
    static constexpr uint8_t kBe[4] = {0x07u, 0x23u, 0x02u, 0x03u};
    if (buf.size() < 4u) return false;
    for (size_t i = 0; i + 4u <= buf.size(); ++i) {
        if (std::memcmp(&buf[i], kLe, 4u) == 0 || std::memcmp(&buf[i], kBe, 4u) == 0)
            return true;
    }
    return false;
}

const AirEntryPointMeta *find_entry(const AirModule &mod, const char *name) {
    for (const auto &ep : mod.entries) {
        if (ep.func_name == name) return &ep;
    }
    return nullptr;
}

bool has_insn(const std::string &disasm, const char *mnemonic) {
    return disasm.find(mnemonic) != std::string::npos;
}

uint32_t count_nir_ifs_in_list(const struct exec_list *cf_list) {
    uint32_t n = 0u;
    foreach_list_typed (nir_cf_node, node, node, cf_list) {
        if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            ++n;
            n += count_nir_ifs_in_list(&nif->then_list);
            n += count_nir_ifs_in_list(&nif->else_list);
        } else if (node->type == nir_cf_node_loop) {
            nir_loop *loop = nir_cf_node_as_loop(node);
            n += count_nir_ifs_in_list(&loop->body);
        }
    }
    return n;
}

uint32_t count_global_loads(nir_shader *nir) {
    uint32_t n = 0u;
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                auto *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic == nir_intrinsic_load_global) ++n;
            }
        }
    }
    return n;
}

nir_def *emit_stage_table_rq_distance(nir_builder *b) {
    nir_variable *rq_var = nir_variable_create(b->shader, nir_var_shader_temp,
                                               glsl_uint_type(), "test_stage_rq");
    b->shader->info.ray_queries = static_cast<uint8_t>(
        std::min<uint32_t>(255u, static_cast<uint32_t>(b->shader->info.ray_queries) + 1u));
    nir_deref_instr *rq = nir_build_deref_var(b, rq_var);
    nir_def *tbl = nir_vulkan_resource_index(b, 1, 32, nir_imm_int(b, 0),
                                             .desc_set = 0, .binding = gm::air::kGmStageTableSlot,
                                             .desc_type = static_cast<nir_descriptor_type>(6));
    struct _nir_load_ubo_indices idx = {};
    idx.align_mul = 8u;
    idx.range = gm::air::kGmStageTableTotalBytes;
    nir_def *as_va = nir_pack_64_2x32(
        b, _nir_build_load_ubo(b, 2, 32, tbl, nir_imm_int(b, 0), idx));
    nir_rq_initialize(b, &rq->def, as_va, nir_imm_int(b, 0), nir_imm_int(b, 0xFF),
                      nir_imm_vec3(b, 0.0f, 0.0f, -5.0f), nir_imm_float(b, 0.001f),
                      nir_imm_vec3(b, 0.0f, 0.0f, 1.0f), nir_imm_float(b, 100.0f));
    nir_push_loop(b);
    {
        nir_def *cont = nir_rq_proceed(b, 1, &rq->def);
        nir_push_if(b, nir_inot(b, cont));
        nir_jump(b, nir_jump_break);
        nir_pop_if(b, nullptr);
        nir_rq_confirm_intersection(b, &rq->def);
    }
    nir_pop_loop(b, nullptr);
    return nir_rq_load(b, 1, 32, &rq->def, .committed = true,
                       .ray_query_value = nir_ray_query_value_intersection_t);
}

void emit_stage_store_out(nir_builder *b, nir_def *val, unsigned base, unsigned loc) {
    struct _nir_store_output_indices idx = {};
    idx.base = static_cast<int>(base);
    idx.range = 1;
    idx.write_mask = (1u << val->num_components) - 1u;
    idx.src_type = nir_type_float32;
    idx.io_semantics.location = loc;
    idx.io_semantics.num_slots = 1;
    _nir_build_store_output(b, val, nir_imm_int(b, 0), idx);
    b->shader->info.outputs_written |= BITFIELD64_BIT(loc);
    b->shader->num_outputs = std::max<unsigned>(b->shader->num_outputs, base + 1u);
}

nir_shader *make_rt_vs_nir(const nir_shader_compiler_options *nir_opts) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, nir_opts, "rt_vs");
    nir_def *d = emit_stage_table_rq_distance(&b);
    emit_stage_store_out(&b, nir_vec4(&b, d, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.5f), nir_imm_float(&b, 1.0f)),
                         0u, VARYING_SLOT_POS);
    return b.shader;
}

nir_shader *make_rt_fs_nir(const nir_shader_compiler_options *nir_opts, bool with_rt) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, nir_opts,
                                                   with_rt ? "rt_fs" : "plain_fs");
    nir_def *v = with_rt ? emit_stage_table_rq_distance(&b) : nir_imm_float(&b, 1.0f);
    emit_stage_store_out(&b, nir_vec4(&b, v, v, v, nir_imm_float(&b, 1.0f)),
                         0u, FRAG_RESULT_DATA0);
    return b.shader;
}

nir_shader *make_rt_tes_nir(const nir_shader_compiler_options *nir_opts) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL, nir_opts, "rt_tes");
    b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
    b.shader->info.tess.tcs_vertices_out = 3;
    nir_def *tc = nir_load_tess_coord(&b);
    nir_def *d = emit_stage_table_rq_distance(&b);
    emit_stage_store_out(&b, nir_vec4(&b, nir_channel(&b, tc, 0), nir_channel(&b, tc, 1), d, nir_imm_float(&b, 1.0f)),
                         0u, VARYING_SLOT_POS);
    return b.shader;
}

nir_shader *make_rt_mesh_nir(const nir_shader_compiler_options *nir_opts) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH, nir_opts, "rt_mesh");
    b.shader->info.workgroup_size[0] = 32;
    b.shader->info.workgroup_size[1] = 1;
    b.shader->info.workgroup_size[2] = 1;
    b.shader->info.mesh.max_vertices_out = 3;
    b.shader->info.mesh.max_primitives_out = 1;
    b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
    nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3), nir_imm_int(&b, 1), nir_imm_int(&b, 0));
    nir_def *d = emit_stage_table_rq_distance(&b);
    nir_def *lid = nir_load_local_invocation_index(&b);
    nir_push_if(&b, nir_ult_imm(&b, lid, 3));
    {
        struct _nir_store_per_vertex_output_indices vidx = {};
        vidx.base = 0;
        vidx.write_mask = 0xF;
        vidx.src_type = nir_type_float32;
        vidx.io_semantics.location = VARYING_SLOT_POS;
        vidx.io_semantics.num_slots = 1;
        _nir_build_store_per_vertex_output(
            &b, nir_vec4(&b, d, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.5f), nir_imm_float(&b, 1.0f)),
            lid, nir_imm_int(&b, 0), vidx);
    }
    nir_pop_if(&b, nullptr);
    nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
    {
        struct _nir_store_per_primitive_output_indices pidx = {};
        pidx.base = 0;
        pidx.write_mask = 0x7;
        pidx.src_type = nir_type_uint32;
        pidx.io_semantics.location = VARYING_SLOT_PRIMITIVE_INDICES;
        pidx.io_semantics.num_slots = 1;
        _nir_build_store_per_primitive_output(&b, nir_imm_ivec3(&b, 0, 1, 2),
                                              nir_imm_int(&b, 0), nir_imm_int(&b, 0), pidx);
    }
    nir_pop_if(&b, nullptr);
    return b.shader;
}

nir_shader *make_rt_task_nir(const nir_shader_compiler_options *nir_opts) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TASK, nir_opts, "rt_task");
    b.shader->info.workgroup_size[0] = 32;
    b.shader->info.workgroup_size[1] = 1;
    b.shader->info.workgroup_size[2] = 1;
    nir_def *d = emit_stage_table_rq_distance(&b);
    nir_def *cnt = nir_bcsel(&b, nir_fgt_imm(&b, d, 0.0f), nir_imm_int(&b, 1), nir_imm_int(&b, 0));
    nir_launch_mesh_workgroups(&b, nir_vec3(&b, cnt, nir_imm_int(&b, 1), nir_imm_int(&b, 1)));
    return b.shader;
}

} // namespace

int main(int argc, char **argv) {
    std::string bc_path = "fixtures/air_m4b_rt.bc";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--bc") == 0) bc_path = argv[i + 1];
    }

    std::vector<uint8_t> bc;
    check(read_file_bytes(bc_path, bc), "load AIR RT fixture bitcode", bc_path);
    if (bc.empty()) return 1;

    auto mod = std::make_shared<AirModule>();
    std::string perr;
    check(parse_air_bitcode(bc.data(), bc.size(), *mod, perr), "parse_air_bitcode (RT)", perr);
    check(parse_air_metadata(*mod, perr), "parse_air_metadata (RT)", perr);

    const AirEntryPointMeta *ep_tri = find_entry(*mod, "rt_triangle_query");
    const AirEntryPointMeta *ep_bbox = find_entry(*mod, "rt_bbox_custom_query");
    const AirEntryPointMeta *ep_curve = find_entry(*mod, "rt_curve_motion_query");
    const AirEntryPointMeta *ep_mlas = find_entry(*mod, "rt_mlas_multi_level_query");
    const AirEntryPointMeta *ep_ift = find_entry(*mod, "rt_ift_dispatch");
    const AirEntryPointMeta *ep_vft = find_entry(*mod, "rt_vft_dispatch");
    const AirEntryPointMeta *ep_vft_const0 = find_entry(*mod, "rt_vft_dispatch_const0");
    const AirEntryPointMeta *ep_vft_bad_slot = find_entry(*mod, "rt_vft_bad_slot");
    const AirEntryPointMeta *ep_vft_frag = find_entry(*mod, "rt_vft_frag");
    const AirEntryPointMeta *ep_shadow_vs = find_entry(*mod, "shadow_vs");
    const AirEntryPointMeta *ep_shadow_fs = find_entry(*mod, "shadow_fs");
    const AirEntryPointMeta *ep_ift_remap = find_entry(*mod, "rt_ift_intersector_remap");
    const AirEntryPointMeta *ep_ift_remap_bad = find_entry(*mod, "rt_ift_remap_bad_slot");
    const AirEntryPointMeta *ep_curve_sc = find_entry(*mod, "rt_curve_sidecar_ift");
    const AirEntryPointMeta *ep_motion_sc = find_entry(*mod, "rt_motion_sidecar_query");
    const AirEntryPointMeta *ep_mlas3 = find_entry(*mod, "rt_air_intersect_mlas3");
    const AirEntryPointMeta *ep_mlas4 = find_entry(*mod, "rt_air_intersect_mlas4");
    const AirEntryPointMeta *ep_mlas5_bad = find_entry(*mod, "rt_air_intersect_mlas5_bad");
    const AirEntryPointMeta *ep_iq_tri = find_entry(*mod, "rt_iq_instancing_tri");
    const AirEntryPointMeta *ep_iq_notags = find_entry(*mod, "rt_iq_notags_default");
    const AirEntryPointMeta *ep_iq_mlas3 = find_entry(*mod, "rt_iq_mlas3");
    const AirEntryPointMeta *ep_iq_mlas4 = find_entry(*mod, "rt_iq_mlas4");
    const AirEntryPointMeta *ep_iq_mlas5_bad = find_entry(*mod, "rt_iq_mlas5_bad");
    const AirEntryPointMeta *ep_air_ift_aabb = find_entry(*mod, "rt_air_intersect_ift_aabb");
    const AirEntryPointMeta *ep_air_curve_null = find_entry(*mod, "rt_air_intersect_curve_null");
    const AirEntryPointMeta *ep_air_curve_ift = find_entry(*mod, "rt_air_intersect_curve_ift");
    const AirEntryPointMeta *ep_var_wg_curve = find_entry(*mod, "rt_var_wg_curve");

    check(ep_tri && ep_tri->uses_rt, "metadata: rt_triangle_query uses_rt");
    check(ep_bbox && ep_bbox->uses_rt && ep_bbox->rt_uses_bounding_box,
          "metadata: rt_bbox_custom_query bounding_box");
    check(ep_curve && ep_curve->uses_rt && ep_curve->rt_uses_curve && ep_curve->rt_uses_motion,
          "metadata: rt_curve_motion_query curve + motion");
    check(ep_mlas && ep_mlas->uses_rt && ep_mlas->rt_uses_multi_level &&
              ep_mlas->rt_max_instancing_levels == 3u,
          "metadata: rt_mlas_multi_level_query MLAS depth=3");
    check(ep_mlas3 && ep_mlas3->uses_rt && ep_mlas3->rt_uses_multi_level &&
              ep_mlas3->rt_max_instancing_levels == 3u,
          "metadata: rt_air_intersect_mlas3 detects multi_level_instancing max_levels=3");
    check(ep_mlas4 && ep_mlas4->uses_rt && ep_mlas4->rt_uses_multi_level &&
              ep_mlas4->rt_max_instancing_levels == 4u,
          "metadata: rt_air_intersect_mlas4 detects multi_level_instancing max_levels=4");
    check(ep_iq_tri && ep_iq_tri->uses_rt && ep_iq_tri->rt_uses_triangle && ep_iq_tri->rt_uses_bounding_box,
          "metadata: rt_iq_instancing_tri detects intersection_query triangle+bbox");
    check(ep_iq_notags && ep_iq_notags->uses_rt,
          "metadata: rt_iq_notags_default detects untagged intersection_query");
    check(ep_iq_mlas3 && ep_iq_mlas3->uses_rt && ep_iq_mlas3->rt_uses_multi_level &&
              ep_iq_mlas3->rt_max_instancing_levels == 3u,
          "metadata: rt_iq_mlas3 detects intersection_query multi_level_instancing max_levels=3");
    check(ep_iq_mlas4 && ep_iq_mlas4->uses_rt && ep_iq_mlas4->rt_uses_multi_level &&
              ep_iq_mlas4->rt_max_instancing_levels == 4u,
          "metadata: rt_iq_mlas4 detects intersection_query multi_level_instancing max_levels=4");
    check(ep_ift && ep_ift->uses_rt && ep_ift->rt_uses_ift, "metadata: rt_ift_dispatch uses_ift");
    check(ep_vft && ep_vft->rt_uses_vft, "metadata: rt_vft_dispatch uses_vft");

    const enum radeon_family families[2] = {CHIP_GFX1200, CHIP_GFX1201};

    for (enum radeon_family fam : families) {
        const char *fam_tag = (fam == CHIP_GFX1200) ? "GFX1200" : "GFX1201";
        struct radeon_info rad_info = {};
        nir_shader_compiler_options nir_opts = {};
        check(gm_mesa_init_gfx12_target(fam, &rad_info, &nir_opts),
              (std::string("init target ") + fam_tag).c_str());

        GmAirCompilerOptions copts;
        copts.nir_options = &nir_opts;

        /* 1. Single-level Triangle Ray Query -> HW LDS stack (bvh8 + ds_bvh_stack_push8_pop1_rtn) */
        {
            GmAirLoweringOptions lopts;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_tri, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr,
                  (std::string(fam_tag) + ": lower rt_triangle_query").c_str(), nout.error_detail);
            check(nout.meta.uses_rt && nout.meta.ray_query_count == 1u && nout.meta.rt_uses_triangle &&
                      nout.nir->info.ray_queries == 1u,
                  (std::string(fam_tag) + ": triangle RQ reflection + shader->info.ray_queries").c_str());

            /* Verify zero SPIR-V magic in serialized canonical RT NIR */
            gm_mesa_cleanup_air_nir(nout.nir);
            std::vector<uint8_t> blob;
            std::string serr;
            check(gm_mesa_serialize_nir(nout.nir, false, blob, serr) && !contains_spirv_magic(blob),
                  (std::string(fam_tag) + ": rt_triangle_query NIR serialize zero SPIR-V magic").c_str(),
                  serr);

            gm_aco_compute_compile_options aopts;
            aopts.family = fam;
            aopts.rt_opts.stack_mode = GM_GFX12_RT_STACK_HW_LDS;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
            check(res.ok && res.rt.lowered_ray_queries && res.rt.used_hw_lds_stack &&
                      !res.rt.used_sw_mlas_stack && res.rt.stack_lds_bytes > 0u,
                  (std::string(fam_tag) + ": triangle RQ HW LDS stack compile").c_str(), res.error);
            check(has_insn(res.disasm, "image_bvh8_intersect_ray"),
                  (std::string(fam_tag) + ": triangle RQ emits image_bvh8_intersect_ray").c_str());
            check(has_insn(res.disasm, "ds_bvh_stack_push8_pop1_rtn_b32"),
                  (std::string(fam_tag) + ": triangle RQ emits ds_bvh_stack_push8_pop1_rtn_b32").c_str());
            ralloc_free(nout.nir);
        }

        /* 1b. Single-level RT shader with rt_allow_multi_level=true, rt_max_instancing_levels=4
         * must keep meta.rt_uses_multi_level==false && meta.rt_mlas_levels==1u (capability
         * permission must never force MLAS onto single-level shaders). */
        {
            GmAirLoweringOptions lopts;
            lopts.rt_allow_multi_level = true;
            lopts.rt_max_instancing_levels = 4u;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_tri, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                      !nout.meta.rt_uses_multi_level && nout.meta.rt_mlas_levels == 1u,
                  (std::string(fam_tag) +
                   ": single-level RT with rt_allow_multi_level=true keeps rt_uses_multi_level=false, levels=1")
                      .c_str(),
                  nout.error_detail);
            if (nout.nir) {
                gm_aco_compute_compile_options aopts;
                aopts.family = fam;
                aopts.rt_opts.allow_multi_level = nout.meta.rt_uses_multi_level;
                aopts.rt_opts.max_mlas_levels = nout.meta.rt_mlas_levels;
                gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
                check(res.ok && res.rt.used_hw_lds_stack && !res.rt.used_sw_mlas_stack &&
                          res.rt.mlas_levels == 1u &&
                          has_insn(res.disasm, "ds_bvh_stack_push8_pop1_rtn_b32"),
                      (std::string(fam_tag) +
                       ": single-level RT with runtime MLAS permission stays single-level HW stack")
                          .c_str(),
                      res.error);
                ralloc_free(nout.nir);
            }
            if (ep_iq_tri) {
                GmAirLoweringOptions lopts_dyn = lopts;
                lopts_dyn.dynamic_workgroup_size = true;
                GmAirNirOutput nout_iq = lower_air_to_nir(copts, *mod, *ep_iq_tri, lopts_dyn);
                check(nout_iq.status == GM_AIR_OK && nout_iq.nir != nullptr &&
                          !nout_iq.meta.rt_uses_multi_level && nout_iq.meta.rt_mlas_levels == 1u,
                      (std::string(fam_tag) +
                       ": single-level intersection_query with rt_allow_multi_level=true keeps levels=1")
                          .c_str(),
                      nout_iq.error_detail);
                if (nout_iq.nir) {
                    gm_aco_compute_compile_options aopts;
                    aopts.family = fam;
                    aopts.dynamic_workgroup_size = true;
                    aopts.rt_opts.allow_multi_level = nout_iq.meta.rt_uses_multi_level;
                    aopts.rt_opts.max_mlas_levels = nout_iq.meta.rt_mlas_levels;
                    gm_aco_compiled_shader res =
                        gm_mesa_compile_compute_nir_gfx12(nout_iq.nir, &rad_info, aopts);
                    check(res.ok && res.rt.used_scratch_stack && res.rt.mlas_levels == 1u,
                          (std::string(fam_tag) +
                           ": dynamic-WG single-level IQ stays single-level scratch stack (mlas_levels=1)")
                              .c_str(),
                          res.error);
                    ralloc_free(nout_iq.nir);
                }
            }
        }

        /* 2. Procedural AABB / Bounding-Box Ray Query (HW LDS stack) */
        {
            GmAirLoweringOptions lopts;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_bbox, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr && nout.meta.rt_uses_bounding_box,
                  (std::string(fam_tag) + ": lower rt_bbox_custom_query").c_str(), nout.error_detail);
            gm_aco_compute_compile_options aopts;
            aopts.family = fam;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
            check(res.ok && res.rt.used_hw_lds_stack &&
                      has_insn(res.disasm, "image_bvh8_intersect_ray") &&
                      has_insn(res.disasm, "ds_bvh_stack_push8_pop1_rtn_b32"),
                  (std::string(fam_tag) + ": bbox RQ HW LDS stack ISA").c_str(), res.error);
            ralloc_free(nout.nir);
        }

        /* 3. Curve & Motion Ray Query (multi-RQ: 2 RQs -> 8 HW stack entries per lane) */
        {
            GmAirLoweringOptions lopts;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_curve, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                      nout.meta.rt_uses_curve && nout.meta.rt_uses_motion &&
                      nout.meta.ray_query_count == 2u,
                  (std::string(fam_tag) + ": lower rt_curve_motion_query").c_str(), nout.error_detail);
            gm_aco_compute_compile_options aopts;
            aopts.family = fam;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
            check(res.ok && res.rt.used_hw_lds_stack && res.rt.stack_entries == 8u &&
                      has_insn(res.disasm, "image_bvh8_intersect_ray"),
                  (std::string(fam_tag) + ": curve+motion dual-RQ compile (8 stack entries)").c_str(),
                  res.error);
            ralloc_free(nout.nir);
        }

        /* 4. Multi-level MLAS Software Stack (explicit scratch stack: 256B odd-interleaved, ZERO HW stack) */
        {
            GmAirLoweringOptions lopts;
            lopts.rt_allow_multi_level = true;
            lopts.rt_max_instancing_levels = 3u;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_mlas, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr && nout.meta.rt_uses_multi_level &&
                      nout.meta.rt_mlas_levels == 3u,
                  (std::string(fam_tag) + ": lower rt_mlas_multi_level_query").c_str(), nout.error_detail);

            gm_aco_compute_compile_options aopts;
            aopts.family = fam;
            aopts.rt_opts.stack_mode = GM_GFX12_RT_STACK_SW_MLAS;
            aopts.rt_opts.allow_multi_level = true;
            aopts.rt_opts.max_mlas_levels = 3u;
            aopts.rt_opts.force_scratch_stack = true;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
            const bool odd_256 =
                res.rt.scratch_odd_stride_bytes > 0u &&
                (res.rt.scratch_odd_stride_bytes % 256u) == 0u &&
                (((res.rt.scratch_odd_stride_bytes / 256u) & 1u) == 1u);
            check(res.ok && res.rt.used_sw_mlas_stack && !res.rt.used_hw_lds_stack &&
                      res.rt.used_scratch_stack && res.rt.mlas_levels == 3u && odd_256,
                  (std::string(fam_tag) + ": MLAS scratch stack + 256B odd-interleaved stride").c_str(),
                  res.error);
            check(has_insn(res.disasm, "image_bvh8_intersect_ray"),
                  (std::string(fam_tag) + ": MLAS emits image_bvh8_intersect_ray").c_str());
            check(!has_insn(res.disasm, "ds_bvh_stack_push8_pop1_rtn_b32") &&
                      !has_insn(res.disasm, "ds_bvh_stack"),
                  (std::string(fam_tag) + ": MLAS NEVER emits HW LDS ds_bvh_stack").c_str());
            ralloc_free(nout.nir);
        }

        /* 4b. Real Apple AIR @air.intersect.multi_level_instancing (max_levels<3/4>) + depth guard + >4 fail-closed */
        if (ep_mlas3 && ep_mlas4 && ep_mlas5_bad) {
            GmAirLoweringOptions lopts;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_mlas3, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                      nout.meta.rt_uses_multi_level && nout.meta.rt_mlas_levels == 3u,
                  (std::string(fam_tag) + ": air.intersect.multi_level_instancing sets rt_uses_multi_level + levels=3").c_str(),
                  nout.error_detail);
            if (nout.nir) {
                /* Verify MLAS traversal emits explicit clvl >= 3 guard before descending */
                gm_gfx12_rt_lower_options ropts;
                ropts.allow_multi_level = nout.meta.rt_uses_multi_level;
                ropts.max_mlas_levels = nout.meta.rt_mlas_levels;
                gm_gfx12_rt_lower_result rres;
                check(gm_mesa_lower_ray_queries_gfx12(nout.nir, &rad_info, ropts, &rres) &&
                          rres.lowered_ray_queries && rres.used_sw_mlas_stack && !rres.used_hw_lds_stack,
                      (std::string(fam_tag) + ": MLAS lower_ray_queries succeeds with SW stack").c_str(),
                      rres.error);
                bool saw_depth_guard = false;
                nir_foreach_function_impl (impl, nout.nir) {
                    nir_foreach_block (blk, impl) {
                        nir_foreach_instr (instr, blk) {
                            if (instr->type != nir_instr_type_alu) continue;
                            auto *alu = nir_instr_as_alu(instr);
                            if (alu->op == nir_op_uge &&
                                nir_src_is_const(alu->src[1].src) &&
                                nir_src_as_uint(alu->src[1].src) == kGmNativeRtMaxMlasDepth) {
                                saw_depth_guard = true;
                            }
                        }
                    }
                }
                check(saw_depth_guard,
                      (std::string(fam_tag) + ": MLAS traversal emits clvl >= 4 depth-overflow guard").c_str());
                ralloc_free(nout.nir);

                /* Full compile via gm_mesa_compile_compute_nir_gfx12 */
                GmAirNirOutput nout2 = lower_air_to_nir(copts, *mod, *ep_mlas3, lopts);
                gm_aco_compute_compile_options aopts;
                aopts.family = fam;
                aopts.rt_opts.allow_multi_level = nout2.meta.rt_uses_multi_level;
                aopts.rt_opts.max_mlas_levels = nout2.meta.rt_mlas_levels;
                gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout2.nir, &rad_info, aopts);
                check(res.ok && res.rt.used_sw_mlas_stack && !res.rt.used_hw_lds_stack &&
                          has_insn(res.disasm, "image_bvh8_intersect_ray") &&
                          !has_insn(res.disasm, "ds_bvh_stack"),
                      (std::string(fam_tag) + ": air.intersect.multi_level_instancing compiles cleanly to GFX12 ACO").c_str(),
                      res.error);
                ralloc_free(nout2.nir);
            }

            /* max_levels<4> must lower + compile cleanly via SW MLAS stack */
            {
                GmAirNirOutput nout4 = lower_air_to_nir(copts, *mod, *ep_mlas4, lopts);
                check(nout4.status == GM_AIR_OK && nout4.nir != nullptr &&
                          nout4.meta.rt_uses_multi_level && nout4.meta.rt_mlas_levels == 4u,
                      (std::string(fam_tag) + ": air.intersect.multi_level_instancing max_levels<4> lowers cleanly").c_str(),
                      nout4.error_detail);
                if (nout4.nir) {
                    gm_aco_compute_compile_options aopts;
                    aopts.family = fam;
                    aopts.rt_opts.allow_multi_level = nout4.meta.rt_uses_multi_level;
                    aopts.rt_opts.max_mlas_levels = nout4.meta.rt_mlas_levels;
                    gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout4.nir, &rad_info, aopts);
                    check(res.ok && res.rt.used_sw_mlas_stack && !res.rt.used_hw_lds_stack &&
                              res.rt.mlas_levels == 4u &&
                              has_insn(res.disasm, "image_bvh8_intersect_ray") &&
                              !has_insn(res.disasm, "ds_bvh_stack"),
                          (std::string(fam_tag) + ": air.intersect.multi_level_instancing<4> compiles cleanly to GFX12 ACO").c_str(),
                          res.error);
                    ralloc_free(nout4.nir);
                }
            }

            GmAirNirOutput bad_out = lower_air_to_nir(copts, *mod, *ep_mlas5_bad, lopts);
            check(bad_out.status == GM_AIR_ERR_BUDGET_EXCEEDED && !bad_out.nir,
                  (std::string(fam_tag) + ": fail-closed reject air.intersect.multi_level_instancing max_levels=5").c_str(),
                  bad_out.error_detail);
        }

        /* 4c. Real macOS 26 AIR intersection_query (instancing.triangle_data, untagged, multi_level_instancing<3/4>) */
        if (ep_iq_tri && ep_iq_notags && ep_iq_mlas3 && ep_iq_mlas4 && ep_iq_mlas5_bad) {
            GmAirLoweringOptions lopts;
            {
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_iq_tri, lopts);
                check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                          nout.meta.uses_rt && nout.meta.ray_query_count == 1u &&
                          nout.meta.rt_uses_triangle && nout.meta.rt_uses_bounding_box,
                      (std::string(fam_tag) + ": lower intersection_query<instancing, triangle_data>").c_str(),
                      nout.error_detail);
                if (nout.nir) {
                    gm_aco_compute_compile_options aopts;
                    aopts.family = fam;
                    gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
                    check(res.ok && res.rt.lowered_ray_queries &&
                              has_insn(res.disasm, "image_bvh8_intersect_ray"),
                          (std::string(fam_tag) + ": intersection_query<instancing, triangle_data> compiles to GFX12 ACO").c_str(),
                          res.error);
                    ralloc_free(nout.nir);
                }
            }
            {
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_iq_notags, lopts);
                check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                          nout.meta.uses_rt && nout.meta.ray_query_count == 1u,
                      (std::string(fam_tag) + ": lower untagged intersection_query<> (16-arg reset)").c_str(),
                      nout.error_detail);
                if (nout.nir) {
                    gm_aco_compute_compile_options aopts;
                    aopts.family = fam;
                    gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
                    check(res.ok && res.rt.lowered_ray_queries &&
                              has_insn(res.disasm, "image_bvh8_intersect_ray"),
                          (std::string(fam_tag) + ": untagged intersection_query<> compiles to GFX12 ACO").c_str(),
                          res.error);
                    ralloc_free(nout.nir);
                }
            }
            {
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_iq_mlas3, lopts);
                check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                          nout.meta.rt_uses_multi_level && nout.meta.rt_mlas_levels == 3u,
                      (std::string(fam_tag) + ": lower intersection_query<multi_level_instancing, max_levels<3>>").c_str(),
                      nout.error_detail);
                if (nout.nir) {
                    gm_aco_compute_compile_options aopts;
                    aopts.family = fam;
                    aopts.rt_opts.allow_multi_level = nout.meta.rt_uses_multi_level;
                    aopts.rt_opts.max_mlas_levels = nout.meta.rt_mlas_levels;
                    gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
                    check(res.ok && res.rt.used_sw_mlas_stack && !res.rt.used_hw_lds_stack &&
                              has_insn(res.disasm, "image_bvh8_intersect_ray") &&
                              !has_insn(res.disasm, "ds_bvh_stack"),
                          (std::string(fam_tag) + ": intersection_query MLAS<3> compiles cleanly to GFX12 ACO").c_str(),
                          res.error);
                    ralloc_free(nout.nir);
                }
            }
            {
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_iq_mlas4, lopts);
                check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                          nout.meta.rt_uses_multi_level && nout.meta.rt_mlas_levels == 4u,
                      (std::string(fam_tag) + ": lower intersection_query<multi_level_instancing, max_levels<4>>").c_str(),
                      nout.error_detail);
                if (nout.nir) {
                    gm_aco_compute_compile_options aopts;
                    aopts.family = fam;
                    aopts.rt_opts.allow_multi_level = nout.meta.rt_uses_multi_level;
                    aopts.rt_opts.max_mlas_levels = nout.meta.rt_mlas_levels;
                    gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
                    check(res.ok && res.rt.used_sw_mlas_stack && !res.rt.used_hw_lds_stack &&
                              res.rt.mlas_levels == 4u &&
                              has_insn(res.disasm, "image_bvh8_intersect_ray") &&
                              !has_insn(res.disasm, "ds_bvh_stack"),
                          (std::string(fam_tag) + ": intersection_query MLAS<4> compiles cleanly to GFX12 ACO").c_str(),
                          res.error);
                    ralloc_free(nout.nir);
                }
            }
            {
                GmAirNirOutput bad_out = lower_air_to_nir(copts, *mod, *ep_iq_mlas5_bad, lopts);
                check(bad_out.status == GM_AIR_ERR_BUDGET_EXCEEDED && !bad_out.nir,
                      (std::string(fam_tag) + ": fail-closed reject intersection_query max_levels=5").c_str(),
                      bad_out.error_detail);
            }
        }

        /* 5a. Dual-Strategy IFT: Small table (2 <= GM_NATIVE_RT_IFT_INLINE_MAX) -> inline switch, zero s_swappc_b64 */
        {
            GmAirLoweringOptions lopts;
            GmAirLinkedFunctionTarget t0, t1;
            t0.module = mod;
            t0.entry_name = "ift_hit_a";
            t1.module = mod;
            t1.entry_name = "ift_hit_b";
            lopts.intersection_function_tables[1u] = {t0, t1};
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_ift, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                      nout.meta.rt_uses_ift && !nout.meta.rt_uses_indirect_ift,
                  (std::string(fam_tag) + ": small IFT inline switch lowering").c_str(),
                  nout.error_detail);
            gm_aco_compute_compile_options aopts;
            aopts.family = fam;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
            check(res.ok && res.rt.indirect_call_count == 0u &&
                      !has_insn(res.disasm, "s_swappc_b64"),
                  (std::string(fam_tag) + ": small IFT zero indirect call overhead").c_str(), res.error);
            ralloc_free(nout.nir);
        }

        /* 5b. Dual-Strategy IFT: Large table (16 > GM_NATIVE_RT_IFT_INLINE_MAX) -> ACO native indirect call */
        {
            GmAirLoweringOptions lopts;
            lopts.ift_slot_counts[1u] = 16u;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_ift, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                      nout.meta.rt_uses_ift && nout.meta.rt_uses_indirect_ift,
                  (std::string(fam_tag) + ": large IFT ACO indirect call lowering").c_str(),
                  nout.error_detail);
            gm_aco_compute_compile_options aopts;
            aopts.family = fam;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
            check(res.ok && res.rt.indirect_call_count == 1u &&
                      has_insn(res.disasm, "s_swappc_b64"),
                  (std::string(fam_tag) + ": large IFT emits ACO s_swappc_b64").c_str(), res.error);
            ralloc_free(nout.nir);
        }

        /* 6a. Dual-Strategy VFT: Small table (2 <= 4) -> inline switch, zero s_swappc_b64 */
        {
            GmAirLoweringOptions lopts;
            GmAirLinkedFunctionTarget t0, t1;
            t0.module = mod;
            t0.entry_name = "vft_shade_a";
            t1.module = mod;
            t1.entry_name = "vft_shade_b";
            lopts.visible_function_tables[0u] = {t0, t1};
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_vft, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr && !nout.meta.rt_uses_indirect_vft,
                  (std::string(fam_tag) + ": small VFT inline switch lowering").c_str(),
                  nout.error_detail);
            gm_aco_compute_compile_options aopts;
            aopts.family = fam;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
            check(res.ok && res.rt.indirect_call_count == 0u &&
                      !has_insn(res.disasm, "s_swappc_b64"),
                  (std::string(fam_tag) + ": small VFT zero indirect call overhead").c_str(), res.error);
            ralloc_free(nout.nir);
        }

        /* 6b. Dual-Strategy VFT: Large table (32 > 4) -> ACO native indirect call (s_swappc_b64) */
        {
            GmAirLoweringOptions lopts;
            lopts.vft_slot_counts[0u] = 32u;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_vft, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr && nout.meta.rt_uses_indirect_vft,
                  (std::string(fam_tag) + ": large VFT ACO indirect call lowering").c_str(),
                  nout.error_detail);
            gm_aco_compute_compile_options aopts;
            aopts.family = fam;
            gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
            check(res.ok && res.rt.indirect_call_count == 1u &&
                      has_insn(res.disasm, "s_swappc_b64"),
                  (std::string(fam_tag) + ": large VFT emits ACO s_swappc_b64").c_str(), res.error);
            ralloc_free(nout.nir);
        }

        /* 6c. Runtime VFT Remap BO (Compute 2-target, 1-target const0 non-fold, Fragment) */
        {
            check(ep_vft_const0 != nullptr && ep_vft_frag != nullptr && ep_vft_bad_slot != nullptr,
                  (std::string(fam_tag) + ": VFT remap fixture entries present").c_str());
            GmAirLinkedFunctionTarget t0, t1;
            t0.module = mod;
            t0.entry_name = "vft_shade_a";
            t1.module = mod;
            t1.entry_name = "vft_shade_b";

            /* 6c-i. Compute 2-target with remap BO */
            {
                GmAirLoweringOptions lopts;
                lopts.visible_function_tables[0u] = {t0, t1};
                lopts.rt_vft_use_remap_table = true;
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_vft, lopts);
                const uint32_t n_ifs = nout.nir ? count_nir_ifs_in_list(&nir_shader_get_entrypoint(nout.nir)->body) : 0u;
                const uint32_t n_gloads = nout.nir ? count_global_loads(nout.nir) : 0u;
                check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                          !nout.meta.rt_uses_indirect_vft && nout.meta.uses_stage_table &&
                          n_ifs >= 4u && n_gloads >= 2u,
                      (std::string(fam_tag) + ": VFT remap compute 2-target NIR (stage_table, 4+ ifs, 2+ global loads)").c_str(),
                      "ifs=" + std::to_string(n_ifs) + " gloads=" + std::to_string(n_gloads) +
                          " st=" + std::to_string(nout.meta.uses_stage_table) + " err=" + nout.error_detail);
                if (nout.nir) {
                    gm_aco_compute_compile_options aopts;
                    aopts.family = fam;
                    gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
                    check(res.ok && res.rt.indirect_call_count == 0u &&
                              !has_insn(res.disasm, "s_swappc_b64"),
                          (std::string(fam_tag) + ": VFT remap compute compiles cleanly without s_swappc_b64").c_str(),
                          res.error);
                    ralloc_free(nout.nir);
                }
            }

            /* 6c-ii. Compute 1-target const slot 0 must NOT constant-fold */
            {
                GmAirLoweringOptions lopts;
                lopts.visible_function_tables[0u] = {t0};
                lopts.rt_vft_use_remap_table = true;
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_vft_const0, lopts);
                const uint32_t n_ifs = nout.nir ? count_nir_ifs_in_list(&nir_shader_get_entrypoint(nout.nir)->body) : 0u;
                const uint32_t n_gloads = nout.nir ? count_global_loads(nout.nir) : 0u;
                check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                          nout.meta.uses_stage_table && n_ifs >= 3u && n_gloads >= 2u,
                      (std::string(fam_tag) + ": VFT remap 1-target const0 not folded").c_str(),
                      "ifs=" + std::to_string(n_ifs) + " gloads=" + std::to_string(n_gloads) +
                          " st=" + std::to_string(nout.meta.uses_stage_table) + " err=" + nout.error_detail);
                if (nout.nir) ralloc_free(nout.nir);
            }

            /* 6c-iii. Fragment 2-target with remap BO */
            if (ep_vft_frag) {
                GmAirLoweringOptions lopts;
                lopts.visible_function_tables[0u] = {t0, t1};
                lopts.rt_vft_use_remap_table = true;
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_vft_frag, lopts);
                const uint32_t n_ifs = nout.nir ? count_nir_ifs_in_list(&nir_shader_get_entrypoint(nout.nir)->body) : 0u;
                const uint32_t n_gloads = nout.nir ? count_global_loads(nout.nir) : 0u;
                check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                          nout.meta.uses_stage_table && !nout.meta.rt_uses_indirect_vft &&
                          n_ifs >= 4u && n_gloads >= 2u,
                      (std::string(fam_tag) + ": VFT remap fragment 2-target NIR").c_str(),
                      "ifs=" + std::to_string(n_ifs) + " gloads=" + std::to_string(n_gloads) +
                          " st=" + std::to_string(nout.meta.uses_stage_table) + " err=" + nout.error_detail);
                if (nout.nir) ralloc_free(nout.nir);
            }

            /* 6c-iv. Fail-closed: location_index >= kGmStageTableSlot (31) rejected */
            if (ep_vft_bad_slot) {
                GmAirLoweringOptions lopts;
                lopts.visible_function_tables[31u] = {t0};
                lopts.rt_vft_use_remap_table = true;
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_vft_bad_slot, lopts);
                check(nout.status == GM_AIR_ERR_BUDGET_EXCEEDED && !nout.nir,
                      (std::string(fam_tag) + ": VFT remap rejects location_index >= 31").c_str(),
                      nout.error_detail);
            }
        }

        /* 6d. Render-stage Fragment ray_query (shadow_vs + shadow_fs via gm_mesa_compile_graphics_gfx12) */
        {
            check(ep_shadow_vs != nullptr && ep_shadow_fs != nullptr,
                  (std::string(fam_tag) + ": shadow_vs/shadow_fs fixture entries present").c_str());
            if (ep_shadow_vs && ep_shadow_fs) {
                GmAirLoweringOptions lopts;
                GmAirNirOutput vs_out = lower_air_to_nir(copts, *mod, *ep_shadow_vs, lopts);
                GmAirNirOutput fs_out = lower_air_to_nir(copts, *mod, *ep_shadow_fs, lopts);
                check(vs_out.status == GM_AIR_OK && vs_out.nir && fs_out.status == GM_AIR_OK && fs_out.nir,
                      (std::string(fam_tag) + ": lower shadow_vs/shadow_fs AIR->NIR").c_str(),
                      vs_out.error_detail + " " + fs_out.error_detail);
                if (vs_out.nir && fs_out.nir) {
                    GmGfxCompileOptions gopts;
                    gopts.family = fam;
                    gopts.color_formats[0] = GM_COLOR_FMT_RGBA8_UNORM;
                    GmGfxCompiledPipeline gpipe =
                        gm_mesa_compile_graphics_gfx12(vs_out.nir, fs_out.nir, &rad_info, gopts);
                    check(gpipe.ok && gpipe.fs.rt.lowered_ray_queries &&
                              gpipe.fs.rt.used_scratch_stack && !gpipe.fs.rt.used_hw_lds_stack &&
                              gpipe.fs.uses_stage_table &&
                              has_insn(gpipe.fs.disasm, "image_bvh8_intersect_ray") &&
                              !has_insn(gpipe.fs.disasm, "ds_bvh_stack") &&
                              gpipe.fs.config.scratch_bytes_per_wave > 0u,
                          (std::string(fam_tag) + ": shadow_fs RT lowers via scratch stack to GFX12 ACO").c_str(),
                          gpipe.error + " scratch=" + std::to_string(gpipe.fs.config.scratch_bytes_per_wave) +
                              " rq=" + std::to_string(gpipe.fs.rt.lowered_ray_queries) +
                              " sw=" + std::to_string(gpipe.fs.rt.used_scratch_stack));
                    ralloc_free(vs_out.nir);
                    ralloc_free(fs_out.nir);
                }

                /* Fail-closed: explicit HW_LDS stack requested on Fragment stage must be rejected */
                GmAirNirOutput vs_bad = lower_air_to_nir(copts, *mod, *ep_shadow_vs, lopts);
                GmAirNirOutput fs_bad = lower_air_to_nir(copts, *mod, *ep_shadow_fs, lopts);
                if (vs_bad.nir && fs_bad.nir) {
                    GmGfxCompileOptions gopts;
                    gopts.family = fam;
                    gopts.color_formats[0] = GM_COLOR_FMT_RGBA8_UNORM;
                    gopts.rt_opts.stack_mode = GM_GFX12_RT_STACK_HW_LDS;
                    GmGfxCompiledPipeline gpipe =
                        gm_mesa_compile_graphics_gfx12(vs_bad.nir, fs_bad.nir, &rad_info, gopts);
                    check(!gpipe.ok,
                          (std::string(fam_tag) + ": fail-closed reject HW_LDS RT stack on fragment stage").c_str(),
                          gpipe.error);
                    ralloc_free(vs_bad.nir);
                    ralloc_free(fs_bad.nir);
                }
            }

            /* 6d-ii. Vertex-stage RT (gm_mesa_compile_graphics_gfx12) */
            {
                nir_shader *vs = make_rt_vs_nir(&nir_opts);
                nir_shader *fs = make_rt_fs_nir(&nir_opts, false);
                GmGfxCompileOptions gopts;
                gopts.family = fam;
                gopts.color_formats[0] = GM_COLOR_FMT_RGBA8_UNORM;
                GmGfxCompiledPipeline gpipe = gm_mesa_compile_graphics_gfx12(vs, fs, &rad_info, gopts);
                check(gpipe.ok && gpipe.vs.rt.lowered_ray_queries &&
                          gpipe.vs.rt.used_scratch_stack && !gpipe.vs.rt.used_hw_lds_stack &&
                          has_insn(gpipe.vs.disasm, "image_bvh8_intersect_ray") &&
                          !has_insn(gpipe.vs.disasm, "ds_bvh_stack"),
                      (std::string(fam_tag) + ": VS RT lowers via scratch stack to GFX12 ACO").c_str(),
                      gpipe.error);
                ralloc_free(vs);
                ralloc_free(fs);

                nir_shader *vs_bad = make_rt_vs_nir(&nir_opts);
                GmGfxCompileOptions bopts;
                bopts.family = fam;
                bopts.rt_opts.stack_mode = GM_GFX12_RT_STACK_HW_LDS;
                check(!gm_mesa_compile_graphics_gfx12(vs_bad, nullptr, &rad_info, bopts).ok,
                      (std::string(fam_tag) + ": fail-closed reject HW_LDS RT stack on VS stage").c_str());
                ralloc_free(vs_bad);
            }

            /* 6d-iii. TessEval + paired FS RT (gm_mesa_compile_tess_eval_gfx12) */
            {
                nir_shader *tes = make_rt_tes_nir(&nir_opts);
                nir_shader *fs = make_rt_fs_nir(&nir_opts, true);
                GmTessCompileOptions topts;
                topts.family = fam;
                topts.color_formats[0] = GM_COLOR_FMT_RGBA8_UNORM;
                GmGfxCompiledPipeline tpipe = gm_mesa_compile_tess_eval_gfx12(tes, fs, &rad_info, topts);
                check(tpipe.ok && tpipe.vs.rt.lowered_ray_queries && tpipe.fs.rt.lowered_ray_queries &&
                          tpipe.vs.rt.used_scratch_stack && !tpipe.vs.rt.used_hw_lds_stack &&
                          tpipe.fs.rt.used_scratch_stack && !tpipe.fs.rt.used_hw_lds_stack &&
                          has_insn(tpipe.vs.disasm, "image_bvh8_intersect_ray") &&
                          !has_insn(tpipe.vs.disasm, "ds_bvh_stack") &&
                          has_insn(tpipe.fs.disasm, "image_bvh8_intersect_ray") &&
                          !has_insn(tpipe.fs.disasm, "ds_bvh_stack"),
                      (std::string(fam_tag) + ": TES + paired FS RT lowers via scratch stack to GFX12 ACO").c_str(),
                      tpipe.error);
                ralloc_free(tes);
                ralloc_free(fs);

                nir_shader *tes_off = make_rt_tes_nir(&nir_opts);
                GmTessCompileOptions off_opts;
                off_opts.family = fam;
                off_opts.enable_rt_lowering = false;
                check(!gm_mesa_compile_tess_eval_gfx12(tes_off, nullptr, &rad_info, off_opts).ok,
                      (std::string(fam_tag) + ": fail-closed reject TES RT when enable_rt_lowering=false").c_str());
                ralloc_free(tes_off);
            }

            /* 6d-iv. Mesh + paired FS RT (gm_mesa_compile_mesh_gfx12) */
            {
                nir_shader *ms = make_rt_mesh_nir(&nir_opts);
                nir_shader *fs = make_rt_fs_nir(&nir_opts, true);
                GmMeshCompileOptions mopts;
                mopts.family = fam;
                mopts.color_formats[0] = GM_COLOR_FMT_RGBA8_UNORM;
                GmMeshCompiledPipeline mpipe = gm_mesa_compile_mesh_gfx12(ms, fs, &rad_info, mopts);
                check(mpipe.ok && mpipe.mesh.rt.lowered_ray_queries && mpipe.fs.rt.lowered_ray_queries &&
                          mpipe.mesh.rt.used_scratch_stack && !mpipe.mesh.rt.used_hw_lds_stack &&
                          mpipe.fs.rt.used_scratch_stack && !mpipe.fs.rt.used_hw_lds_stack &&
                          has_insn(mpipe.mesh.disasm, "image_bvh8_intersect_ray") &&
                          !has_insn(mpipe.mesh.disasm, "ds_bvh_stack") &&
                          has_insn(mpipe.fs.disasm, "image_bvh8_intersect_ray") &&
                          !has_insn(mpipe.fs.disasm, "ds_bvh_stack"),
                      (std::string(fam_tag) + ": Mesh + paired FS RT lowers via scratch stack to GFX12 ACO").c_str(),
                      mpipe.error);
                ralloc_free(ms);
                ralloc_free(fs);

                nir_shader *ms_off = make_rt_mesh_nir(&nir_opts);
                GmMeshCompileOptions off_opts;
                off_opts.family = fam;
                off_opts.enable_rt_lowering = false;
                check(!gm_mesa_compile_mesh_gfx12(ms_off, nullptr, &rad_info, off_opts).ok,
                      (std::string(fam_tag) + ": fail-closed reject Mesh RT when enable_rt_lowering=false").c_str());
                ralloc_free(ms_off);
            }

            /* 6d-v. Object/Task RT (gm_mesa_compile_task_gfx12) */
            {
                nir_shader *ts = make_rt_task_nir(&nir_opts);
                GmTaskCompileOptions topts;
                topts.family = fam;
                gm_aco_compiled_shader tres = gm_mesa_compile_task_gfx12(ts, &rad_info, topts);
                check(tres.ok && tres.rt.lowered_ray_queries &&
                          tres.rt.used_scratch_stack && !tres.rt.used_hw_lds_stack &&
                          has_insn(tres.disasm, "image_bvh8_intersect_ray") &&
                          !has_insn(tres.disasm, "ds_bvh_stack"),
                      (std::string(fam_tag) + ": Task/Object RT lowers via scratch stack to GFX12 ACO").c_str(),
                      tres.error);
                ralloc_free(ts);

                nir_shader *ts_off = make_rt_task_nir(&nir_opts);
                GmTaskCompileOptions off_opts;
                off_opts.family = fam;
                off_opts.enable_rt_lowering = false;
                check(!gm_mesa_compile_task_gfx12(ts_off, &rad_info, off_opts).ok,
                      (std::string(fam_tag) + ": fail-closed reject Task RT when enable_rt_lowering=false").c_str());
                ralloc_free(ts_off);
            }
        }

        /* 6e. RT03 Slice C: IFT remap BO inside intersector::intersect */
        {
            check(ep_ift_remap != nullptr && ep_ift_remap_bad != nullptr,
                  (std::string(fam_tag) + ": ift_remap fixture entries present").c_str());
            if (ep_ift_remap) {
                GmAirLinkedFunctionTarget ts, ta;
                ts.module = mod;
                ts.entry_name = "ift_aabb_sphere";
                ta.module = mod;
                ta.entry_name = "ift_tri_anyhit";

                GmAirLoweringOptions lopts;
                lopts.intersection_function_tables[1u] = {ts, ta};
                lopts.rt_ift_use_remap_table = true;
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_ift_remap, lopts);

                bool saw_sbt_idx = false;
                bool saw_cand_type = false;
                bool saw_gen_isec = false;
                bool saw_conf_isec = false;
                bool saw_opaque_sentinel = false;
                bool saw_empty_sentinel = false;
                if (nout.nir) {
                    nir_foreach_function_impl (impl, nout.nir) {
                        nir_foreach_block (blk, impl) {
                            nir_foreach_instr (instr, blk) {
                                if (instr->type == nir_instr_type_intrinsic) {
                                    auto *intr = nir_instr_as_intrinsic(instr);
                                    if (intr->intrinsic == nir_intrinsic_rq_load) {
                                        if (nir_intrinsic_ray_query_value(intr) ==
                                                nir_ray_query_value_intersection_instance_sbt_index &&
                                            !nir_intrinsic_committed(intr)) {
                                            saw_sbt_idx = true;
                                        }
                                        if (nir_intrinsic_ray_query_value(intr) ==
                                                nir_ray_query_value_intersection_type &&
                                            !nir_intrinsic_committed(intr)) {
                                            saw_cand_type = true;
                                        }
                                    } else if (intr->intrinsic == nir_intrinsic_rq_generate_intersection) {
                                        saw_gen_isec = true;
                                    } else if (intr->intrinsic == nir_intrinsic_rq_confirm_intersection) {
                                        saw_conf_isec = true;
                                    }
                                } else if (instr->type == nir_instr_type_load_const) {
                                    auto *lc = nir_instr_as_load_const(instr);
                                    if (lc->def.bit_size == 32 && lc->def.num_components == 1) {
                                        if (lc->value[0].u32 == kGmNativeIftOpaqueTriSlot)
                                            saw_opaque_sentinel = true;
                                        if (lc->value[0].u32 == kGmNativeVftEmptySlot)
                                            saw_empty_sentinel = true;
                                    }
                                }
                            }
                        }
                    }
                }
                const uint32_t n_gloads = nout.nir ? count_global_loads(nout.nir) : 0u;
                check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                          !nout.meta.rt_uses_indirect_ift && nout.meta.rt_uses_ift &&
                          nout.meta.uses_stage_table && n_gloads >= 2u &&
                          saw_sbt_idx && saw_cand_type && saw_gen_isec && saw_conf_isec &&
                          saw_opaque_sentinel && saw_empty_sentinel,
                      (std::string(fam_tag) + ": IFT remap intersector NIR (sbt_idx, cand_type, gen/conf, sentinels)").c_str(),
                      "sbt=" + std::to_string(saw_sbt_idx) + " ctype=" + std::to_string(saw_cand_type) +
                          " gen=" + std::to_string(saw_gen_isec) + " conf=" + std::to_string(saw_conf_isec) +
                          " opq=" + std::to_string(saw_opaque_sentinel) + " emp=" + std::to_string(saw_empty_sentinel) +
                          " gloads=" + std::to_string(n_gloads) + " err=" + nout.error_detail);
                if (nout.nir) {
                    gm_aco_compute_compile_options aopts;
                    aopts.family = fam;
                    gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
                    check(res.ok && res.rt.indirect_call_count == 0u &&
                              has_insn(res.disasm, "image_bvh8_intersect_ray") &&
                              !has_insn(res.disasm, "s_swappc_b64"),
                          (std::string(fam_tag) + ": IFT remap intersector compiles cleanly without s_swappc_b64").c_str(),
                          res.error);
                    ralloc_free(nout.nir);
                }

                /* 6e-ii. Empty/unbound IFT remap (0-slot) still compiles and handles AABB miss / tri confirm */
                {
                    GmAirLoweringOptions eopts;
                    eopts.rt_ift_use_remap_table = true;
                    GmAirNirOutput enout = lower_air_to_nir(copts, *mod, *ep_ift_remap, eopts);
                    bool e_gen = false, e_conf = false, e_sbt = false;
                    if (enout.nir) {
                        nir_foreach_function_impl (impl, enout.nir) {
                            nir_foreach_block (blk, impl) {
                                nir_foreach_instr (instr, blk) {
                                    if (instr->type != nir_instr_type_intrinsic) continue;
                                    auto *intr = nir_instr_as_intrinsic(instr);
                                    if (intr->intrinsic == nir_intrinsic_rq_generate_intersection) e_gen = true;
                                    if (intr->intrinsic == nir_intrinsic_rq_confirm_intersection) e_conf = true;
                                    if (intr->intrinsic == nir_intrinsic_rq_load &&
                                        nir_intrinsic_ray_query_value(intr) ==
                                            nir_ray_query_value_intersection_instance_sbt_index)
                                        e_sbt = true;
                                }
                            }
                        }
                    }
                    check(enout.status == GM_AIR_OK && enout.nir != nullptr &&
                              !e_gen && e_conf && e_sbt,
                          (std::string(fam_tag) + ": IFT remap 0-slot empty table confirms tri and skips AABB generate").c_str(),
                          "gen=" + std::to_string(e_gen) + " conf=" + std::to_string(e_conf) +
                              " sbt=" + std::to_string(e_sbt) + " err=" + enout.error_detail);
                    if (enout.nir) ralloc_free(enout.nir);
                }
                /* 6e-iii. Real macOS 26 @air.intersect.instancing.triangle_data + IFT remap:
                 * verifies cand_type == 1 (kIsecTypeTriangle, NOT 0), decoded sphere hit distance
                 * (NOT RQ_TMIN), all bbox return encodings (<{i1,f32}>, {f32,i8}, i64, <2 x i32>),
                 * and fail-closed rejection of unknown scalar f32 return. */
                if (ep_air_ift_aabb) {
                    const char *valid_bbox_fns[] = {
                        "ift_aabb_packed_sphere",
                        "ift_aabb_swapped",
                        "ift_aabb_packed_i64",
                        "ift_aabb_v2i32",
                    };
                    for (const char *bfn : valid_bbox_fns) {
                        GmAirLinkedFunctionTarget tb;
                        tb.module = mod;
                        tb.entry_name = bfn;
                        GmAirLoweringOptions bopts;
                        bopts.intersection_function_tables[1u] = {tb};
                        bopts.rt_ift_use_remap_table = true;
                        GmAirNirOutput bnout = lower_air_to_nir(copts, *mod, *ep_air_ift_aabb, bopts);
                        bool saw_tri_eq_1 = false;
                        bool gen_uses_non_tmin = false;
                        if (bnout.nir) {
                            nir_foreach_function_impl (impl, bnout.nir) {
                                nir_foreach_block (blk, impl) {
                                    nir_foreach_instr (instr, blk) {
                                        if (instr->type == nir_instr_type_alu) {
                                            auto *alu = nir_instr_as_alu(instr);
                                            if (alu->op == nir_op_ieq &&
                                                nir_src_is_const(alu->src[1].src) &&
                                                nir_src_as_uint(alu->src[1].src) == 1u) {
                                                nir_instr *lhs = nir_def_instr(alu->src[0].src.ssa);
                                                if (lhs->type == nir_instr_type_intrinsic) {
                                                    auto *li = nir_instr_as_intrinsic(lhs);
                                                    if (li->intrinsic == nir_intrinsic_rq_load &&
                                                        !nir_intrinsic_committed(li) &&
                                                        nir_intrinsic_ray_query_value(li) ==
                                                            nir_ray_query_value_intersection_type) {
                                                        saw_tri_eq_1 = true;
                                                    }
                                                }
                                            }
                                        } else if (instr->type == nir_instr_type_intrinsic) {
                                            auto *intr = nir_instr_as_intrinsic(instr);
                                            if (intr->intrinsic == nir_intrinsic_rq_generate_intersection) {
                                                nir_instr *t_src = nir_def_instr(intr->src[1].ssa);
                                                bool is_cand_tmin = false;
                                                if (t_src->type == nir_instr_type_intrinsic) {
                                                    auto *ti = nir_instr_as_intrinsic(t_src);
                                                    if (ti->intrinsic == nir_intrinsic_rq_load &&
                                                        !nir_intrinsic_committed(ti) &&
                                                        nir_intrinsic_ray_query_value(ti) ==
                                                            nir_ray_query_value_intersection_t) {
                                                        is_cand_tmin = true;
                                                    }
                                                }
                                                if (!is_cand_tmin) gen_uses_non_tmin = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        check(bnout.status == GM_AIR_OK && bnout.nir != nullptr &&
                                  saw_tri_eq_1 && gen_uses_non_tmin,
                              (std::string(fam_tag) + ": air.intersect IFT bbox decode (" + bfn +
                               ", cand_type==1, real hit_t)")
                                  .c_str(),
                              "tri1=" + std::to_string(saw_tri_eq_1) +
                                  " non_tmin=" + std::to_string(gen_uses_non_tmin) +
                                  " err=" + bnout.error_detail);
                        if (bnout.nir) {
                            gm_aco_compute_compile_options aopts;
                            aopts.family = fam;
                            auto r = gm_mesa_compile_compute_nir_gfx12(bnout.nir, &rad_info, aopts);
                            check(r.ok && has_insn(r.disasm, "image_bvh8_intersect_ray"),
                                  (std::string(fam_tag) + ": air.intersect IFT bbox (" + bfn + ") ACO compile")
                                      .c_str(),
                                  r.error);
                            ralloc_free(bnout.nir);
                        }
                    }

                    /* Fail-closed: unrecognized scalar f32 bbox return must NOT fall back to RQ_TMIN */
                    GmAirLinkedFunctionTarget tbad;
                    tbad.module = mod;
                    tbad.entry_name = "ift_aabb_bad_f32";
                    GmAirLoweringOptions bad_bopts;
                    bad_bopts.intersection_function_tables[1u] = {tbad};
                    bad_bopts.rt_ift_use_remap_table = true;
                    GmAirNirOutput bad_bnout = lower_air_to_nir(copts, *mod, *ep_air_ift_aabb, bad_bopts);
                    check(bad_bnout.status == GM_AIR_ERR_UNSUPPORTED_INTRINSIC && !bad_bnout.nir,
                          (std::string(fam_tag) + ": fail-closed reject unknown scalar f32 bbox IFT return").c_str(),
                          bad_bnout.error_detail);
                }

                /* 6e-iv. Real macOS 26 @air.intersect.instancing.curve_data (null IFT & real IFT) with RT04 sidecar */
                if (ep_air_curve_null && ep_air_curve_ift) {
                    GmAirLoweringOptions copts_null;
                    copts_null.rt_enable_sidecar_curves_motion = true;
                    copts_null.rt_sidecar_slot = 5u;
                    GmAirNirOutput cnout = lower_air_to_nir(copts, *mod, *ep_air_curve_null, copts_null);
                    bool saw_rtcv = false, saw_type3 = false;
                    if (cnout.nir) {
                        nir_foreach_function_impl (impl, cnout.nir) {
                            nir_foreach_block (blk, impl) {
                                nir_foreach_instr (instr, blk) {
                                    if (instr->type != nir_instr_type_load_const) continue;
                                    auto *lc = nir_instr_as_load_const(instr);
                                    if (lc->def.num_components == 1 && lc->def.bit_size == 32) {
                                        if (lc->value[0].u32 == kGmNativeRtCurveMetaMagic) saw_rtcv = true;
                                        if (lc->value[0].u32 == 3u) saw_type3 = true;
                                    }
                                }
                            }
                        }
                    }
                    check(cnout.status == GM_AIR_OK && cnout.nir != nullptr && saw_rtcv && saw_type3,
                          (std::string(fam_tag) + ": air.intersect.instancing.curve_data (null IFT) sidecar + type=3")
                              .c_str(),
                          cnout.error_detail);
                    if (cnout.nir) {
                        gm_aco_compute_compile_options aopts;
                        aopts.family = fam;
                        auto r = gm_mesa_compile_compute_nir_gfx12(cnout.nir, &rad_info, aopts);
                        check(r.ok && has_insn(r.disasm, "image_bvh8_intersect_ray"),
                              (std::string(fam_tag) + ": air.intersect.instancing.curve_data (null IFT) ACO compile")
                                  .c_str(),
                              r.error);
                        ralloc_free(cnout.nir);
                    }

                    GmAirLinkedFunctionTarget tc;
                    tc.module = mod;
                    tc.entry_name = "ift_curve_filter";
                    GmAirLoweringOptions copts_ift;
                    copts_ift.intersection_function_tables[1u] = {tc};
                    copts_ift.rt_ift_use_remap_table = true;
                    copts_ift.rt_enable_sidecar_curves_motion = true;
                    copts_ift.rt_sidecar_slot = 5u;
                    GmAirNirOutput cinout = lower_air_to_nir(copts, *mod, *ep_air_curve_ift, copts_ift);
                    check(cinout.status == GM_AIR_OK && cinout.nir != nullptr &&
                              cinout.meta.rt_uses_curve && cinout.meta.rt_uses_ift,
                          (std::string(fam_tag) + ": air.intersect.instancing.curve_data (real IFT) sidecar lower")
                              .c_str(),
                          cinout.error_detail);
                    if (cinout.nir) {
                        gm_aco_compute_compile_options aopts;
                        aopts.family = fam;
                        auto r = gm_mesa_compile_compute_nir_gfx12(cinout.nir, &rad_info, aopts);
                        check(r.ok && has_insn(r.disasm, "image_bvh8_intersect_ray"),
                              (std::string(fam_tag) + ": air.intersect.instancing.curve_data (real IFT) ACO compile")
                                  .c_str(),
                              r.error);
                        ralloc_free(cinout.nir);
                    }

                    /* 6e-iv: Real macOS 26.7 metalfe metadata-less IFT signature fallback + Apple Clang 21
                     * direct string tags + 3-field Cycles bbox return + fail-closed non-canonical shape. */
                    {
                        GmAirLinkedFunctionTarget tb;
                        tb.module = mod;
                        tb.entry_name = "ift_nometa_aabb_sphere";
                        GmAirLoweringOptions bopts;
                        bopts.intersection_function_tables[1u] = {tb};
                        bopts.rt_ift_use_remap_table = true;
                        GmAirNirOutput bnout = lower_air_to_nir(copts, *mod, *ep_air_ift_aabb, bopts);
                        check(bnout.status == GM_AIR_OK && bnout.nir != nullptr && bnout.meta.rt_uses_ift,
                              (std::string(fam_tag) + ": metadata-less aabb_sphere signature fallback lowers cleanly")
                                  .c_str(),
                              bnout.error_detail);
                        if (bnout.nir) {
                            gm_aco_compute_compile_options aopts;
                            aopts.family = fam;
                            auto r = gm_mesa_compile_compute_nir_gfx12(bnout.nir, &rad_info, aopts);
                            check(r.ok && has_insn(r.disasm, "image_bvh8_intersect_ray"),
                                  (std::string(fam_tag) + ": metadata-less aabb_sphere compiles to GFX12 ACO")
                                      .c_str(),
                                  r.error);
                            ralloc_free(bnout.nir);
                        }

                        GmAirLinkedFunctionTarget tc2;
                        tc2.module = mod;
                        tc2.entry_name = "ift_nometa_curve_filter";
                        GmAirLoweringOptions c2opts;
                        c2opts.intersection_function_tables[1u] = {tc2};
                        c2opts.rt_ift_use_remap_table = true;
                        c2opts.rt_enable_sidecar_curves_motion = true;
                        c2opts.rt_sidecar_slot = 5u;
                        GmAirNirOutput c2nout = lower_air_to_nir(copts, *mod, *ep_air_curve_ift, c2opts);
                        check(c2nout.status == GM_AIR_OK && c2nout.nir != nullptr &&
                                  c2nout.meta.rt_uses_curve && c2nout.meta.rt_uses_ift,
                              (std::string(fam_tag) + ": metadata-less curve_accept signature fallback lowers cleanly")
                                  .c_str(),
                              c2nout.error_detail);
                        if (c2nout.nir) ralloc_free(c2nout.nir);

                        GmAirLinkedFunctionTarget td;
                        td.module = mod;
                        td.entry_name = "ift_clang21_direct_bbox";
                        GmAirLoweringOptions dopts;
                        dopts.intersection_function_tables[1u] = {td};
                        dopts.rt_ift_use_remap_table = true;
                        GmAirNirOutput dnout = lower_air_to_nir(copts, *mod, *ep_air_ift_aabb, dopts);
                        const AirEntryPointMeta *ep_direct = find_entry(*mod, "ift_clang21_direct_bbox");
                        check(ep_direct != nullptr && ep_direct->rt_uses_bounding_box &&
                                  dnout.status == GM_AIR_OK && dnout.nir != nullptr,
                              (std::string(fam_tag) + ": Apple Clang 21 direct string tags + 3-field bbox lowers cleanly")
                                  .c_str(),
                              dnout.error_detail);
                        if (dnout.nir) ralloc_free(dnout.nir);

                        GmAirLinkedFunctionTarget tbad;
                        tbad.module = mod;
                        tbad.entry_name = "ift_nometa_bad";
                        GmAirLoweringOptions badopts;
                        badopts.intersection_function_tables[1u] = {tbad};
                        badopts.rt_ift_use_remap_table = true;
                        GmAirNirOutput badnout = lower_air_to_nir(copts, *mod, *ep_air_ift_aabb, badopts);
                        check(badnout.status == GM_AIR_ERR_MISSING_LINKED_FUNCTION && !badnout.nir,
                              (std::string(fam_tag) + ": fail-closed reject non-canonical metadata-less IFT target")
                                  .c_str(),
                              badnout.error_detail);
                        if (badnout.nir) ralloc_free(badnout.nir);
                    }
                }

                /* 6e-v. Variable-workgroup compute shader (workgroup_size_variable=true, no reqd_workgroup_size):
                 * MUST NEVER select HW_LDS or SW_LDS (would collapse raw_wg->32 and stomp LDS across waves);
                 * must use per-lane scratch stack and reject explicit GM_GFX12_RT_STACK_HW_LDS. */
                if (ep_var_wg_curve) {
                    GmAirLoweringOptions vopts;
                    vopts.rt_enable_sidecar_curves_motion = true;
                    vopts.rt_sidecar_slot = 5u;
                    GmAirNirOutput vnout = lower_air_to_nir(copts, *mod, *ep_var_wg_curve, vopts);
                    check(vnout.status == GM_AIR_OK && vnout.nir != nullptr &&
                              vnout.nir->info.workgroup_size_variable,
                          (std::string(fam_tag) + ": variable-WG curve shader preserves workgroup_size_variable=true")
                              .c_str(),
                          vnout.error_detail);
                    if (vnout.nir) {
                        gm_aco_compute_compile_options aopts;
                        aopts.family = fam;
                        auto r = gm_mesa_compile_compute_nir_gfx12(vnout.nir, &rad_info, aopts);
                        check(r.ok && r.rt.used_scratch_stack && !r.rt.used_hw_lds_stack &&
                                  r.rt.stack_lds_bytes == 0u &&
                                  r.rt.stack_entries == 64u &&
                                  r.rt.scratch_stack_bytes_per_lane == 256u &&
                                  has_insn(r.disasm, "image_bvh8_intersect_ray") &&
                                  has_insn(r.disasm, "scratch_load_dword") &&
                                  has_insn(r.disasm, "scratch_store_dword") &&
                                  has_insn(r.disasm, "v_and_b32 63") &&
                                  has_insn(r.disasm, "v_max_i32") &&
                                  !has_insn(r.disasm, "offset:-4") &&
                                  !has_insn(r.disasm, "0x1af286bd") &&
                                  !has_insn(r.disasm, "ds_bvh_stack"),
                              (std::string(fam_tag) + ": variable-WG curve shader compiles to power-of-2 64-entry scratch stack (offset:0, no umod76, no ds_bvh_stack)")
                                  .c_str(),
                              r.error);
                        ralloc_free(vnout.nir);
                    }

                    /* 6e-vi. Dynamic-WG single-level & MLAS RT with non-trivial runtime ray dir:
                     * verifies ACO_DEBUG=validateir,validatera passes with killed tied image_bvh8_intersect_ray
                     * inputs (guards against ACO resolve_vector_operands copy_kill RA corruption). */
                    if (const AirEntryPointMeta *ep_tri_dyn = find_entry(*mod, "rt_triangle_query")) {
                        GmAirLoweringOptions dopts;
                        dopts.dynamic_workgroup_size = true;
                        GmAirNirOutput dnout = lower_air_to_nir(copts, *mod, *ep_tri_dyn, dopts);
                        if (dnout.nir) {
                            gm_aco_compute_compile_options aopts;
                            aopts.family = fam;
                            aopts.dynamic_workgroup_size = true;
                            auto r = gm_mesa_compile_compute_nir_gfx12(dnout.nir, &rad_info, aopts);
                            check(r.ok && r.rt.used_scratch_stack && r.rt.stack_entries == 64u &&
                                      has_insn(r.disasm, "image_bvh8_intersect_ray") &&
                                      !has_insn(r.disasm, "offset:-4"),
                                  (std::string(fam_tag) + ": dynamic-WG instancing triangle RT passes ACO RA validation on 64-entry scratch stack")
                                      .c_str(),
                                  r.error);
                            ralloc_free(dnout.nir);
                        }
                    }
                    if (const AirEntryPointMeta *ep_mlas_dyn = find_entry(*mod, "rt_air_intersect_mlas4")) {
                        GmAirLoweringOptions mopts;
                        mopts.dynamic_workgroup_size = true;
                        GmAirNirOutput mnout = lower_air_to_nir(copts, *mod, *ep_mlas_dyn, mopts);
                        if (mnout.nir) {
                            gm_aco_compute_compile_options aopts;
                            aopts.family = fam;
                            aopts.dynamic_workgroup_size = true;
                            aopts.rt_opts.allow_multi_level = true;
                            aopts.rt_opts.max_mlas_levels = 4u;
                            auto r = gm_mesa_compile_compute_nir_gfx12(mnout.nir, &rad_info, aopts);
                            check(r.ok && r.rt.used_scratch_stack && r.rt.stack_entries == 64u &&
                                      has_insn(r.disasm, "image_bvh8_intersect_ray") &&
                                      !has_insn(r.disasm, "offset:-4"),
                                  (std::string(fam_tag) + ": dynamic-WG MLAS-4 RT passes ACO RA validation with killed tied bvh8 inputs")
                                      .c_str(),
                                  r.error);
                            ralloc_free(mnout.nir);
                        }
                    }

                    GmAirNirOutput vnout_bad = lower_air_to_nir(copts, *mod, *ep_var_wg_curve, vopts);
                    if (vnout_bad.nir) {
                        gm_gfx12_rt_lower_options bad_ropts;
                        bad_ropts.stack_mode = GM_GFX12_RT_STACK_HW_LDS;
                        gm_gfx12_rt_lower_result bad_rres;
                        check(!gm_mesa_lower_ray_queries_gfx12(vnout_bad.nir, &rad_info, bad_ropts, &bad_rres) &&
                                  !bad_rres.ok,
                              (std::string(fam_tag) + ": fail-closed reject explicit HW_LDS stack on variable-WG RT shader")
                                  .c_str());
                        ralloc_free(vnout_bad.nir);
                    }
                }
            }
            if (ep_ift_remap_bad) {
                GmAirLinkedFunctionTarget ts;
                ts.module = mod;
                ts.entry_name = "ift_aabb_sphere";
                GmAirLoweringOptions lopts;
                lopts.intersection_function_tables[31u] = {ts};
                lopts.rt_ift_use_remap_table = true;
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_ift_remap_bad, lopts);
                check(nout.status == GM_AIR_ERR_BUDGET_EXCEEDED && !nout.nir,
                      (std::string(fam_tag) + ": IFT remap rejects location_index >= 31").c_str(),
                      nout.error_detail);
            }
        }

        /* 6f. RT04: Curves ('RTCV', 80B seg) & Motion ('RTMG', motion_time live) sidecar analytic intersection */
        {
            check(ep_curve_sc != nullptr && ep_motion_sc != nullptr,
                  (std::string(fam_tag) + ": RT04 sidecar fixture entries present").c_str());
            if (ep_curve_sc) {
                GmAirLinkedFunctionTarget tc;
                tc.module = mod;
                tc.entry_name = "ift_curve_filter";
                GmAirLoweringOptions copts_rt;
                copts_rt.intersection_function_tables[1u] = {tc};
                copts_rt.rt_ift_use_remap_table = true;
                copts_rt.rt_enable_sidecar_curves_motion = true;
                copts_rt.rt_sidecar_slot = 5u;
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_curve_sc, copts_rt);

                bool saw_rtcv_magic = false;
                bool saw_rtdt_magic = false;
                bool saw_rtts_magic = false;
                bool saw_geom_idx = false;
                bool saw_inst_id = false;
                bool saw_seg_stride_80 = false;
                bool saw_gen = false;
                bool saw_curve_cmp = false; /* fge(u, 0.5) from inlined ift_curve_filter */
                bool saw_null_va_guard = false;
                if (nout.nir) {
                    nir_foreach_function_impl (impl, nout.nir) {
                        nir_foreach_block (blk, impl) {
                            nir_foreach_instr (instr, blk) {
                                if (instr->type == nir_instr_type_intrinsic) {
                                    auto *intr = nir_instr_as_intrinsic(instr);
                                    if (intr->intrinsic == nir_intrinsic_rq_generate_intersection)
                                        saw_gen = true;
                                    if (intr->intrinsic == nir_intrinsic_rq_load &&
                                        nir_intrinsic_ray_query_value(intr) ==
                                            nir_ray_query_value_intersection_geometry_index)
                                        saw_geom_idx = true;
                                    if (intr->intrinsic == nir_intrinsic_rq_load &&
                                        !nir_intrinsic_committed(intr) &&
                                        nir_intrinsic_ray_query_value(intr) ==
                                            nir_ray_query_value_intersection_instance_id)
                                        saw_inst_id = true;
                                } else if (instr->type == nir_instr_type_load_const) {
                                    auto *lc = nir_instr_as_load_const(instr);
                                    if (lc->def.num_components == 1) {
                                        if (lc->def.bit_size == 32 &&
                                            lc->value[0].u32 == kGmNativeRtCurveMetaMagic)
                                            saw_rtcv_magic = true;
                                        if (lc->def.bit_size == 32 &&
                                            lc->value[0].u32 == kGmNativeRtSidecarDirMagic)
                                            saw_rtdt_magic = true;
                                        if (lc->def.bit_size == 32 &&
                                            lc->value[0].u32 == kGmNativeRtTlasSidecarMagic)
                                            saw_rtts_magic = true;
                                        if ((lc->def.bit_size == 32 && lc->value[0].u32 == kGmNativeRtCurveSegGpuBytes) ||
                                            (lc->def.bit_size == 64 && lc->value[0].u64 == kGmNativeRtCurveSegGpuBytes))
                                            saw_seg_stride_80 = true;
                                    }
                                } else if (instr->type == nir_instr_type_alu) {
                                    auto *alu = nir_instr_as_alu(instr);
                                    if (alu->op == nir_op_fge) saw_curve_cmp = true;
                                    if (alu->op == nir_op_ine && alu->src[0].src.ssa->bit_size == 64u)
                                        saw_null_va_guard = true;
                                }
                            }
                        }
                    }
                }
                const uint32_t gloads = nout.nir ? count_global_loads(nout.nir) : 0u;
                check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                          saw_rtcv_magic && saw_rtdt_magic && saw_rtts_magic &&
                          saw_geom_idx && saw_inst_id && saw_null_va_guard &&
                          saw_seg_stride_80 && saw_gen && saw_curve_cmp &&
                          gloads >= 8u && nout.meta.rt_uses_curve && nout.meta.rt_uses_ift,
                      (std::string(fam_tag) + ": RT04 curve sidecar NIR ('RTTS'+'RTDT'+'RTCV', null-VA guard, 80B seg, IFT)").c_str(),
                      "rtcv=" + std::to_string(saw_rtcv_magic) + " rtdt=" + std::to_string(saw_rtdt_magic) +
                          " rtts=" + std::to_string(saw_rtts_magic) + " gidx=" + std::to_string(saw_geom_idx) +
                          " iid=" + std::to_string(saw_inst_id) + " nz=" + std::to_string(saw_null_va_guard) +
                          " s80=" + std::to_string(saw_seg_stride_80) + " gen=" + std::to_string(saw_gen) +
                          " cmp=" + std::to_string(saw_curve_cmp) + " gloads=" + std::to_string(gloads) +
                          " err=" + nout.error_detail);
                if (nout.nir) {
                    gm_aco_compute_compile_options aopts;
                    aopts.family = fam;
                    gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
                    check(res.ok && has_insn(res.disasm, "image_bvh8_intersect_ray"),
                          (std::string(fam_tag) + ": RT04 curve sidecar compiles cleanly to GFX12 ACO").c_str(),
                          res.error);
                    ralloc_free(nout.nir);
                }
            }
            if (ep_motion_sc) {
                GmAirLoweringOptions mopts_rt;
                mopts_rt.rt_enable_sidecar_curves_motion = true;
                mopts_rt.rt_sidecar_slot = 6u;
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_motion_sc, mopts_rt);

                bool saw_rtmg_magic = false;
                bool saw_rtdt_magic = false;
                bool saw_rtts_magic = false;
                bool saw_geom_idx = false;
                bool saw_inst_id = false;
                bool saw_null_va_guard = false;
                bool saw_tri_stride_36 = false;
                bool saw_aabb_stride_24 = false;
                bool saw_gen = false;
                bool saw_motion_eval_floor = false;
                bool saw_time_buf_to_motion_eval = false;
                if (nout.nir) {
                    /* Verify time_buf load genuinely feeds motion_time_eval (fclamp/ffloor)
                     * and is not dead-eliminated or confused with Stage Table load_ubo. */
                    auto def_feeds_fmin_fmax_or_cmp = [](nir_def *d) -> bool {
                        if (!d) return false;
                        nir_foreach_use (use, d) {
                            nir_instr *ui = nir_src_use_instr(use);
                            if (ui->type == nir_instr_type_alu) {
                                nir_op op = nir_instr_as_alu(ui)->op;
                                if (op == nir_op_fmin || op == nir_op_fmax ||
                                    op == nir_op_flt || op == nir_op_fge ||
                                    op == nir_op_iand || op == nir_op_ffloor)
                                    return true;
                            }
                        }
                        return false;
                    };
                    uint32_t gload_count = 0u;
                    nir_foreach_function_impl (impl, nout.nir) {
                        nir_foreach_block (blk, impl) {
                            nir_foreach_instr (instr, blk) {
                                if (instr->type == nir_instr_type_intrinsic) {
                                    auto *intr = nir_instr_as_intrinsic(instr);
                                    if (intr->intrinsic == nir_intrinsic_rq_generate_intersection)
                                        saw_gen = true;
                                    if (intr->intrinsic == nir_intrinsic_rq_load &&
                                        nir_intrinsic_ray_query_value(intr) ==
                                            nir_ray_query_value_intersection_geometry_index)
                                        saw_geom_idx = true;
                                    if (intr->intrinsic == nir_intrinsic_rq_load &&
                                        !nir_intrinsic_committed(intr) &&
                                        nir_intrinsic_ray_query_value(intr) ==
                                            nir_ray_query_value_intersection_instance_id)
                                        saw_inst_id = true;
                                    if (intr->intrinsic == nir_intrinsic_load_global) {
                                        ++gload_count;
                                        if (def_feeds_fmin_fmax_or_cmp(&intr->def))
                                            saw_time_buf_to_motion_eval = true;
                                    }
                                    if (intr->intrinsic == nir_intrinsic_load_ssbo &&
                                        def_feeds_fmin_fmax_or_cmp(&intr->def)) {
                                        saw_time_buf_to_motion_eval = true;
                                    }
                                } else if (instr->type == nir_instr_type_alu) {
                                    auto *alu = nir_instr_as_alu(instr);
                                    if (alu->op == nir_op_ffloor) saw_motion_eval_floor = true;
                                    if (alu->op == nir_op_ine && alu->src[0].src.ssa->bit_size == 64u)
                                        saw_null_va_guard = true;
                                } else if (instr->type == nir_instr_type_load_const) {
                                    auto *lc = nir_instr_as_load_const(instr);
                                    if (lc->def.bit_size == 32 && lc->def.num_components == 1) {
                                        if (lc->value[0].u32 == kGmNativeRtMotionGeomMagic)
                                            saw_rtmg_magic = true;
                                        if (lc->value[0].u32 == kGmNativeRtSidecarDirMagic)
                                            saw_rtdt_magic = true;
                                        if (lc->value[0].u32 == kGmNativeRtTlasSidecarMagic)
                                            saw_rtts_magic = true;
                                        if (lc->value[0].u32 == kGmNativeRtMotionTriStrideBytes)
                                            saw_tri_stride_36 = true;
                                        if (lc->value[0].u32 == kGmNativeRtMotionAabbStrideBytes)
                                            saw_aabb_stride_24 = true;
                                    }
                                }
                            }
                        }
                    }
                    check(nout.status == GM_AIR_OK && saw_rtmg_magic && saw_rtdt_magic &&
                              saw_rtts_magic && saw_geom_idx && saw_inst_id && saw_null_va_guard &&
                              saw_tri_stride_36 && saw_aabb_stride_24 && saw_gen &&
                              saw_motion_eval_floor && saw_time_buf_to_motion_eval &&
                              gload_count >= 8u && nout.meta.rt_uses_motion,
                          (std::string(fam_tag) + ": RT04 motion sidecar NIR ('RTTS'+'RTDT'+'RTMG', null-VA guard, 36B/24B strides, live motion_time_eval)").c_str(),
                          "rtmg=" + std::to_string(saw_rtmg_magic) + " rtdt=" + std::to_string(saw_rtdt_magic) +
                              " rtts=" + std::to_string(saw_rtts_magic) + " gidx=" + std::to_string(saw_geom_idx) +
                              " iid=" + std::to_string(saw_inst_id) + " nz=" + std::to_string(saw_null_va_guard) +
                              " s36=" + std::to_string(saw_tri_stride_36) +
                              " s24=" + std::to_string(saw_aabb_stride_24) + " gen=" + std::to_string(saw_gen) +
                              " flr=" + std::to_string(saw_motion_eval_floor) +
                              " mt=" + std::to_string(saw_time_buf_to_motion_eval) +
                              " gloads=" + std::to_string(gload_count) + " err=" + nout.error_detail);
                    gm_aco_compute_compile_options aopts;
                    aopts.family = fam;
                    gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
                    check(res.ok && has_insn(res.disasm, "image_bvh8_intersect_ray"),
                          (std::string(fam_tag) + ": RT04 motion sidecar compiles cleanly to GFX12 ACO").c_str(),
                          res.error);
                    ralloc_free(nout.nir);
                } else {
                    check(false, (std::string(fam_tag) + ": RT04 motion sidecar NIR failed").c_str(),
                          nout.error_detail);
                }

                /* Fail-closed: rt_sidecar_slot >= 31 rejected */
                GmAirLoweringOptions bad_slot;
                bad_slot.rt_enable_sidecar_curves_motion = true;
                bad_slot.rt_sidecar_slot = 31u;
                GmAirNirOutput bout = lower_air_to_nir(copts, *mod, *ep_motion_sc, bad_slot);
                check(bout.status == GM_AIR_ERR_BUDGET_EXCEEDED && !bout.nir,
                      (std::string(fam_tag) + ": RT04 sidecar rejects rt_sidecar_slot >= 31").c_str(),
                      bout.error_detail);

                /* Fail-closed: combined curve+motion intersector under sidecar rejected */
                GmAirLoweringOptions cm_opts;
                cm_opts.rt_enable_sidecar_curves_motion = true;
                cm_opts.rt_sidecar_slot = 6u;
                GmAirNirOutput cmout = lower_air_to_nir(copts, *mod, *ep_curve, cm_opts);
                check(cmout.status == GM_AIR_ERR_UNSUPPORTED_INTRINSIC && !cmout.nir,
                      (std::string(fam_tag) + ": RT04 sidecar rejects combined curve+motion").c_str(),
                      cmout.error_detail);

                /* Motion intersector + IFT remap under sidecar now lowers cleanly (motion AABB/tri IFT). */
                const AirEntryPointMeta *ep_mot_ift = find_entry(*mod, "rt_motion_sidecar_ift");
                check(ep_mot_ift != nullptr, (std::string(fam_tag) + ": rt_motion_sidecar_ift entry present").c_str());
                if (ep_mot_ift) {
                    GmAirLinkedFunctionTarget tb;
                    tb.module = mod;
                    tb.entry_name = "ift_aabb_packed_sphere";
                    GmAirLoweringOptions mi_opts;
                    mi_opts.intersection_function_tables[1u] = {tb};
                    mi_opts.rt_enable_sidecar_curves_motion = true;
                    mi_opts.rt_sidecar_slot = 6u;
                    mi_opts.rt_ift_use_remap_table = true;
                    GmAirNirOutput miout = lower_air_to_nir(copts, *mod, *ep_mot_ift, mi_opts);
                    check(miout.status == GM_AIR_OK && miout.nir != nullptr &&
                              miout.meta.rt_uses_motion && miout.meta.rt_uses_ift,
                          (std::string(fam_tag) + ": RT04 sidecar lowers motion+IFT remap").c_str(),
                          miout.error_detail);
                    if (miout.nir) {
                        gm_aco_compute_compile_options aopts;
                        aopts.family = fam;
                        auto r = gm_mesa_compile_compute_nir_gfx12(miout.nir, &rad_info, aopts);
                        check(r.ok && has_insn(r.disasm, "image_bvh8_intersect_ray"),
                              (std::string(fam_tag) + ": RT04 motion+IFT remap compiles to GFX12 ACO").c_str(),
                              r.error);
                        ralloc_free(miout.nir);
                    }
                }

                /* 6f-ii. Real Apple AIR @air.intersect.*motion* (non-instancing prim, AABB+IFT, world_space_data)
                 * + partial_threadgroups null inst_addr guard + curve segment_id/cap guard checks. */
                {
                    /* Curve parent segment_id (offset 72) + partial_threadgroups null inst_addr guard */
                    const AirEntryPointMeta *ep_vwg = find_entry(*mod, "rt_var_wg_curve");
                    if (ep_vwg) {
                        GmAirLoweringOptions vopts;
                        vopts.dynamic_workgroup_size = true;
                        vopts.rt_enable_sidecar_curves_motion = true;
                        vopts.rt_sidecar_slot = 30u;
                        GmAirNirOutput vnout = lower_air_to_nir(copts, *mod, *ep_vwg, vopts);
                        bool saw_seg_id_off72 = false;
                        if (vnout.nir) {
                            nir_foreach_function_impl (impl, vnout.nir) {
                                nir_foreach_block (blk, impl) {
                                    nir_foreach_instr (instr, blk) {
                                        if (instr->type != nir_instr_type_load_const) continue;
                                        auto *lc = nir_instr_as_load_const(instr);
                                        if (lc->def.num_components == 1 && lc->def.bit_size == 64 &&
                                            lc->value[0].u64 == 72ull) {
                                            saw_seg_id_off72 = true;
                                        }
                                    }
                                }
                            }
                        }
                        check(vnout.status == GM_AIR_OK && vnout.nir != nullptr && saw_seg_id_off72,
                              (std::string(fam_tag) + ": curve sidecar loads parent segment_id @ offset 72").c_str(),
                              vnout.error_detail);
                        if (vnout.nir) {
                            gm_aco_compute_compile_options aopts;
                            aopts.family = fam;
                            aopts.dynamic_workgroup_size = true;
                            aopts.partial_threadgroups = true;
                            auto r = gm_mesa_compile_compute_nir_gfx12(vnout.nir, &rad_info, aopts);
                            /* Verify NO unguarded top-level offset:180 load (every inst_addr load must be guarded). */
                            bool saw_inst_off180 = has_insn(r.disasm, "offset:180");
                            bool saw_null_cmp = has_insn(r.disasm, "v_cmpx_lg_i64") ||
                                                has_insn(r.disasm, "v_cmp_lg_i64") ||
                                                has_insn(r.disasm, "v_cmpx_ne_u64") ||
                                                has_insn(r.disasm, "v_cmp_ne_u64");
                            check(r.ok && saw_inst_off180 && saw_null_cmp,
                                  (std::string(fam_tag) + ": partial_tg curve trace guards inst_addr != 0 before offset:180 load")
                                      .c_str(),
                                  r.error);
                            ralloc_free(vnout.nir);
                        }

                        /* Regression guard: partial_threadgroups=true + local_size_override=(64,1,1) on an RT
                         * shader MUST NOT rewrite workgroup_size to (256,1,1) while uses_grid_tiles is false. */
                        GmAirLoweringOptions popts;
                        popts.partial_threadgroups = true;
                        popts.local_size_override[0] = 64u;
                        popts.local_size_override[1] = 1u;
                        popts.local_size_override[2] = 1u;
                        popts.rt_enable_sidecar_curves_motion = true;
                        popts.rt_sidecar_slot = 30u;
                        GmAirNirOutput pnout = lower_air_to_nir(copts, *mod, *ep_vwg, popts);
                        check(pnout.status == GM_AIR_OK && pnout.nir != nullptr &&
                                  !pnout.meta.uses_grid_tiles && pnout.meta.local_size[0] == 64u &&
                                  pnout.nir->info.workgroup_size[0] == 64u,
                              (std::string(fam_tag) + ": partial_tg RT shader preserves local_size=64 (never rewrites to 256 without grid_tiles)")
                                  .c_str(),
                              pnout.error_detail);
                        if (pnout.nir) {
                            gm_aco_compute_compile_options paopts;
                            paopts.family = fam;
                            paopts.partial_threadgroups = true;
                            auto pr = gm_mesa_compile_compute_nir_gfx12(pnout.nir, &rad_info, paopts);
                            check(pr.ok && !pr.uses_grid_tiles && pr.lowered_workgroup_size[0] == 64u,
                                  (std::string(fam_tag) + ": partial_tg RT shader ACO preserves lowered_workgroup_size=64")
                                      .c_str(),
                                  pr.error);
                            ralloc_free(pnout.nir);
                        }
                    }

                    /* Non-instancing @air.intersect.triangle_data.primitive_motion */
                    const AirEntryPointMeta *ep_mprim = find_entry(*mod, "rt_air_intersect_motion_prim");
                    check(ep_mprim != nullptr, (std::string(fam_tag) + ": rt_air_intersect_motion_prim present").c_str());
                    if (ep_mprim) {
                        GmAirLoweringOptions mopts;
                        mopts.rt_enable_sidecar_curves_motion = true;
                        mopts.rt_sidecar_slot = 30u;
                        GmAirNirOutput mnout = lower_air_to_nir(copts, *mod, *ep_mprim, mopts);
                        bool saw_rtmg = false, saw_floor = false;
                        if (mnout.nir) {
                            nir_foreach_function_impl (impl, mnout.nir) {
                                nir_foreach_block (blk, impl) {
                                    nir_foreach_instr (instr, blk) {
                                        if (instr->type == nir_instr_type_load_const) {
                                            auto *lc = nir_instr_as_load_const(instr);
                                            if (lc->def.num_components == 1 && lc->def.bit_size == 32 &&
                                                lc->value[0].u32 == kGmNativeRtMotionGeomMagic)
                                                saw_rtmg = true;
                                        } else if (instr->type == nir_instr_type_alu) {
                                            if (nir_instr_as_alu(instr)->op == nir_op_ffloor)
                                                saw_floor = true;
                                        }
                                    }
                                }
                            }
                        }
                        check(mnout.status == GM_AIR_OK && mnout.nir != nullptr && saw_rtmg && saw_floor &&
                                  mnout.meta.rt_uses_motion,
                              (std::string(fam_tag) + ": air.intersect.triangle_data.primitive_motion lowers with live motion_time")
                                  .c_str(),
                              mnout.error_detail);
                        if (mnout.nir) {
                            gm_aco_compute_compile_options aopts;
                            aopts.family = fam;
                            aopts.partial_threadgroups = true;
                            auto r = gm_mesa_compile_compute_nir_gfx12(mnout.nir, &rad_info, aopts);
                            check(r.ok && has_insn(r.disasm, "image_bvh8_intersect_ray"),
                                  (std::string(fam_tag) + ": air.intersect.triangle_data.primitive_motion compiles to GFX12 ACO")
                                      .c_str(),
                                  r.error);
                            ralloc_free(mnout.nir);
                        }
                    }

                    /* Instancing @air.intersect.instancing.primitive_motion + bounding_box IFT */
                    const AirEntryPointMeta *ep_maabb = find_entry(*mod, "rt_air_intersect_motion_aabb_ift");
                    check(ep_maabb != nullptr, (std::string(fam_tag) + ": rt_air_intersect_motion_aabb_ift present").c_str());
                    if (ep_maabb) {
                        GmAirLinkedFunctionTarget tb;
                        tb.module = mod;
                        tb.entry_name = "ift_aabb_packed_sphere";
                        GmAirLoweringOptions mopts;
                        mopts.intersection_function_tables[1u] = {tb};
                        mopts.rt_enable_sidecar_curves_motion = true;
                        mopts.rt_sidecar_slot = 30u;
                        mopts.rt_ift_use_remap_table = true;
                        GmAirNirOutput mnout = lower_air_to_nir(copts, *mod, *ep_maabb, mopts);
                        check(mnout.status == GM_AIR_OK && mnout.nir != nullptr &&
                                  mnout.meta.rt_uses_motion && mnout.meta.rt_uses_ift,
                              (std::string(fam_tag) + ": air.intersect.instancing.primitive_motion + AABB IFT lowers cleanly")
                                  .c_str(),
                              mnout.error_detail);
                        if (mnout.nir) {
                            gm_aco_compute_compile_options aopts;
                            aopts.family = fam;
                            auto r = gm_mesa_compile_compute_nir_gfx12(mnout.nir, &rad_info, aopts);
                            check(r.ok && has_insn(r.disasm, "image_bvh8_intersect_ray"),
                                  (std::string(fam_tag) + ": air.intersect.instancing.primitive_motion + AABB IFT compiles to GFX12 ACO")
                                      .c_str(),
                                  r.error);
                            ralloc_free(mnout.nir);
                        }
                    }

                    /* @air.intersect.instancing.triangle_data.world_space_data.primitive_motion.instance_motion
                     * ('RTMT' motion-instance TLAS traversal: PackedFloat4x3 + Component SLERP + child 'RTMG' + OTW field 16) */
                    const AirEntryPointMeta *ep_mworld = find_entry(*mod, "rt_air_intersect_motion_world");
                    check(ep_mworld != nullptr, (std::string(fam_tag) + ": rt_air_intersect_motion_world present").c_str());
                    if (ep_mworld) {
                        GmAirLoweringOptions mopts;
                        mopts.rt_enable_sidecar_curves_motion = true;
                        mopts.rt_sidecar_slot = 30u;
                        GmAirNirOutput mnout = lower_air_to_nir(copts, *mod, *ep_mworld, mopts);
                        bool saw_rtmt = false, saw_rtmg = false, saw_fsin = false, saw_fcos = false;
                        bool saw_off36 = false, saw_off52 = false;
                        if (mnout.nir) {
                            nir_foreach_function_impl (impl, mnout.nir) {
                                nir_foreach_block (blk, impl) {
                                    nir_foreach_instr (instr, blk) {
                                        if (instr->type == nir_instr_type_load_const) {
                                            auto *lc = nir_instr_as_load_const(instr);
                                            if (lc->def.num_components == 1 && lc->def.bit_size == 32) {
                                                if (lc->value[0].u32 == 0x52544D54u) saw_rtmt = true;
                                                if (lc->value[0].u32 == kGmNativeRtMotionGeomMagic) saw_rtmg = true;
                                            } else if (lc->def.num_components == 1 && lc->def.bit_size == 64) {
                                                if (lc->value[0].u64 == 36ull) saw_off36 = true;
                                                if (lc->value[0].u64 == 52ull) saw_off52 = true;
                                            }
                                        } else if (instr->type == nir_instr_type_alu) {
                                            auto op = nir_instr_as_alu(instr)->op;
                                            if (op == nir_op_fsin) saw_fsin = true;
                                            if (op == nir_op_fcos) saw_fcos = true;
                                        }
                                    }
                                }
                            }
                        }
                        check(mnout.status == GM_AIR_OK && mnout.nir != nullptr &&
                                  mnout.meta.rt_uses_motion && mnout.meta.ray_query_count == 2u &&
                                  saw_rtmt && saw_rtmg && saw_fsin && saw_fcos &&
                                  saw_off36 && saw_off52,
                              (std::string(fam_tag) + ": RTMT motion TLAS lowers dual-RQ + Packed4x3(48B) + Component SLERP(64B) + nested RTMG")
                                  .c_str(),
                              mnout.error_detail);
                        if (mnout.nir) {
                            gm_aco_compute_compile_options aopts;
                            aopts.family = fam;
                            aopts.partial_threadgroups = true;
                            auto r = gm_mesa_compile_compute_nir_gfx12(mnout.nir, &rad_info, aopts);
                            /* world_space_data field 16 = object_to_world_transform[3] (fallback HW OTW @ offset:128..160 + RTMT override) */
                            check(r.ok && has_insn(r.disasm, "image_bvh8_intersect_ray") &&
                                      (has_insn(r.disasm, "offset:128") || has_insn(r.disasm, "offset:140") ||
                                       has_insn(r.disasm, "offset:144") || has_insn(r.disasm, "offset:160")),
                                  (std::string(fam_tag) + ": RTMT motion TLAS + world_space_data field 16 compiles cleanly to GFX12 ACO")
                                      .c_str(),
                                  r.error);
                            ralloc_free(mnout.nir);
                        }
                    }

                    /* Depth-2 Motion MLAS (@air.intersect.multi_level_instancing.triangle_data.instance_motion) */
                    const AirEntryPointMeta *ep_mmlas2 = find_entry(*mod, "rt_air_intersect_motion_mlas2");
                    check(ep_mmlas2 != nullptr, (std::string(fam_tag) + ": rt_air_intersect_motion_mlas2 present").c_str());
                    if (ep_mmlas2) {
                        GmAirLoweringOptions mopts;
                        mopts.rt_enable_sidecar_curves_motion = true;
                        mopts.rt_sidecar_slot = 30u;
                        GmAirNirOutput mnout = lower_air_to_nir(copts, *mod, *ep_mmlas2, mopts);
                        check(mnout.status == GM_AIR_OK && mnout.nir != nullptr &&
                                  mnout.meta.rt_uses_motion && mnout.meta.rt_uses_multi_level &&
                                  mnout.meta.ray_query_count == 2u,
                              (std::string(fam_tag) + ": Depth-2 motion MLAS lowers with dual-RQ RTMT + MLAS")
                                  .c_str(),
                              mnout.error_detail);
                        if (mnout.nir) {
                            gm_aco_compute_compile_options aopts;
                            aopts.family = fam;
                            aopts.partial_threadgroups = true;
                            aopts.rt_opts.allow_multi_level = true;
                            aopts.rt_opts.max_mlas_levels = 2u;
                            auto r = gm_mesa_compile_compute_nir_gfx12(mnout.nir, &rad_info, aopts);
                            check(r.ok && has_insn(r.disasm, "image_bvh8_intersect_ray"),
                                  (std::string(fam_tag) + ": Depth-2 motion MLAS compiles cleanly to GFX12 ACO")
                                      .c_str(),
                                  r.error);
                            ralloc_free(mnout.nir);
                        }
                    }
                }

                /* Fail-closed: two-phase get_curve_parameter without sidecar store rejected */
                const AirEntryPointMeta *ep_cv_2p = find_entry(*mod, "rt_curve_twophase_param");
                check(ep_cv_2p != nullptr, (std::string(fam_tag) + ": rt_curve_twophase_param entry present").c_str());
                if (ep_cv_2p) {
                    GmAirLoweringOptions tp_opts;
                    tp_opts.rt_enable_sidecar_curves_motion = true;
                    tp_opts.rt_sidecar_slot = 5u;
                    GmAirNirOutput tpout = lower_air_to_nir(copts, *mod, *ep_cv_2p, tp_opts);
                    check(tpout.status == GM_AIR_ERR_UNSUPPORTED_INTRINSIC && !tpout.nir,
                          (std::string(fam_tag) + ": RT04 sidecar rejects two-phase get_curve_parameter without store").c_str(),
                          tpout.error_detail);
                }
            }
        }
    }

    /* 7. Fail-Closed Rejection Matrix */
    {
        struct radeon_info rad_info = {};
        nir_shader_compiler_options nir_opts = {};
        gm_mesa_init_gfx12_target(CHIP_GFX1201, &rad_info, &nir_opts);
        GmAirCompilerOptions copts;
        copts.nir_options = &nir_opts;

        /* 7a. Invalid MLAS depth (> 4 or 0) */
        {
            GmAirLoweringOptions bad;
            bad.rt_max_instancing_levels = 5u;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_tri, bad);
            check(nout.status == GM_AIR_ERR_INVALID_ARGUMENT && !nout.nir,
                  "fail-closed: reject rt_max_instancing_levels=5");
        }

        /* 7b. Invalid IFT inline threshold (0 or > 8) */
        {
            GmAirLoweringOptions bad;
            bad.rt_ift_inline_max = 9u;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_ift, bad);
            check(nout.status == GM_AIR_ERR_INVALID_ARGUMENT && !nout.nir,
                  "fail-closed: reject rt_ift_inline_max=9");
        }

        /* 7c. Unbound 0-slot IFT fails closed */
        {
            GmAirLoweringOptions bad;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_ift, bad);
            check(nout.status == GM_AIR_ERR_MISSING_LINKED_FUNCTION && !nout.nir,
                  "fail-closed: reject unbound 0-slot IFT");
        }

        /* 7d. Excessive IFT slot count (> 65536) fails closed */
        {
            GmAirLoweringOptions bad;
            bad.ift_slot_counts[1u] = 70000u;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_ift, bad);
            check(nout.status == GM_AIR_ERR_BUDGET_EXCEEDED && !nout.nir,
                  "fail-closed: reject IFT slot_count > 65536");
        }

        /* 7e. Mixing HW LDS stack with allow_multi_level fails closed */
        {
            GmAirLoweringOptions lopts;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_tri, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr,
                  "setup nir for HW+MLAS conflict check");
            gm_gfx12_rt_lower_options ropts;
            ropts.stack_mode = GM_GFX12_RT_STACK_HW_LDS;
            ropts.allow_multi_level = true;
            gm_gfx12_rt_lower_result rres;
            check(!gm_mesa_lower_ray_queries_gfx12(nout.nir, &rad_info, ropts, &rres) && !rres.ok,
                  "fail-closed: reject HW LDS stack combined with allow_multi_level");
            ralloc_free(nout.nir);
        }

        /* 7f. Requesting HW LDS stack on MLAS rq_load_at_level_amdx shader fails closed */
        {
            GmAirLoweringOptions lopts;
            lopts.rt_allow_multi_level = true;
            lopts.rt_max_instancing_levels = 2u;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_mlas, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr,
                  "setup MLAS nir for HW stack rejection check");
            gm_gfx12_rt_lower_options ropts;
            ropts.stack_mode = GM_GFX12_RT_STACK_HW_LDS;
            ropts.allow_multi_level = false;
            gm_gfx12_rt_lower_result rres;
            check(!gm_mesa_lower_ray_queries_gfx12(nout.nir, &rad_info, ropts, &rres) && !rres.ok,
                  "fail-closed: reject HW LDS stack for MLAS rq_load_at_level_amdx shader");
            ralloc_free(nout.nir);
        }

        /* 7g. HW LDS stack fails closed when LDS budget / 16384-dword GFX12 base exceeded */
        {
            GmAirLoweringOptions lopts;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_tri, lopts);
            check(nout.status == GM_AIR_OK && nout.nir != nullptr,
                  "setup nir for HW LDS overflow check");
            nout.nir->info.shared_size = 64000u; /* leaves < 4096B needed for 64*16*4 */
            gm_gfx12_rt_lower_options ropts;
            ropts.stack_mode = GM_GFX12_RT_STACK_HW_LDS;
            gm_gfx12_rt_lower_result rres;
            check(!gm_mesa_lower_ray_queries_gfx12(nout.nir, &rad_info, ropts, &rres) && !rres.ok,
                  "fail-closed: reject HW LDS stack when LDS capacity exceeded");
            ralloc_free(nout.nir);
        }

        /* 7h. Indirect call ABI validator rejects AHIT_ISEC from compute entrypoint */
        {
            nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "bad_abi");
            nir_def *zero64 = nir_imm_int64(&b, 0x10000ull);
            nir_def *res = gm_mesa_emit_rt_table_indirect_call(
                &b, zero64, nir_imm_int(&b, 0), 8u, true, {}, 1u, 32u, 0u);
            check(res != nullptr, "build helper indirect call for negative ABI check");
            nir_foreach_function (f, b.shader) {
                if (f->is_exported) {
                    f->driver_attributes =
                        static_cast<uint32_t>(ACO_NIR_CALL_ABI_AHIT_ISEC) |
                        ACO_NIR_FUNCTION_ATTRIB_DIVERGENT_CALL;
                }
            }
            uint32_t cnt = 0;
            std::string verr;
            check(!gm_mesa_validate_rt_indirect_calls_gfx12(b.shader, &cnt, &verr),
                  "fail-closed: reject ACO_NIR_CALL_ABI_AHIT_ISEC from compute entrypoint");
            ralloc_free(b.shader);
        }

        /* 7i. Internal compute shader with control flow must NOT set uses_full_subgroups=true
         * (ACO would otherwise emit s_mov_b64 exec, -1 and clobber partial hardware EXEC masks). */
        {
            nir_builder b = nir_builder_init_simple_shader(
                MESA_SHADER_COMPUTE, &nir_opts, "internal_unaligned_exec_check");
            b.shader->info.internal = true;
            b.shader->info.workgroup_size[0] = 64;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
            nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
            nir_def *ptr = nir_pack_64_2x32(&b, nir_load_scalar_arg_amd(&b, 2u, .base = 1u));
            nir_def *cond = nir_ieq_imm(&b, nir_iand_imm(&b, gid, 1), 0);
            nir_push_if(&b, cond);
            nir_store_global(&b, gid, nir_iadd(&b, ptr, nir_u2u64(&b, nir_ishl_imm(&b, gid, 2u))),
                             .write_mask = 1, .align_mul = 4);
            nir_pop_if(&b, nullptr);
            nir_store_global(&b, nir_imm_int(&b, 1),
                             nir_iadd(&b, ptr, nir_u2u64(&b, nir_ishl_imm(&b, gid, 2u))),
                             .write_mask = 1, .align_mul = 4);

            gm_gfx12_compute_args gargs = {};
            gm_mesa_build_gfx12_compute_args(b.shader, &rad_info, false, &gargs);
            gm_aco_compute_compile_options aopts;
            aopts.family = CHIP_GFX1200;
            aopts.record_asm = true;
            gm_aco_compiled_shader res =
                gm_mesa_compile_compute_nir(b.shader, &rad_info, &gargs.ac, aopts);
            check(res.ok && !has_insn(res.disasm, "s_mov_b64 exec, -1"),
                  "internal unaligned compute preserves hardware EXEC (no s_mov_b64 exec, -1)",
                  res.error);
            ralloc_free(b.shader);
        }
    }

    /* 8. Standalone RT Callee Compiler (RT_RECURSIVE / TRAVERSAL / AHIT_ISEC + ABI Parity + Fail-Closed) */
    {
        for (enum radeon_family fam : families) {
            const char *fam_tag = (fam == CHIP_GFX1200) ? "GFX1200" : "GFX1201";
            struct radeon_info rad_info = {};
            nir_shader_compiler_options nir_opts = {};
            gm_mesa_init_gfx12_target(fam, &rad_info, &nir_opts);

            const std::vector<gm_rt_param_spec> payload = {{1u, 32u, false}};
            const unsigned ret_idx = ACO_NIR_CALL_SYSTEM_ARG_COUNT + 2u + 1u;

            /* 8a. RT_RECURSIVE Wave64 & Wave32, TRAVERSAL Wave64, AHIT_ISEC Wave64 */
            struct Case {
                const char *label;
                gm_gfx12_rt_callee_abi abi;
                bool is_ift;
                unsigned wave_size;
            };
            const Case cases[] = {
                {"RT_RECURSIVE w64", GM_GFX12_RT_CALLEE_ABI_RT_RECURSIVE, false, 64u},
                {"RT_RECURSIVE w32", GM_GFX12_RT_CALLEE_ABI_RT_RECURSIVE, false, 32u},
                {"TRAVERSAL w64", GM_GFX12_RT_CALLEE_ABI_TRAVERSAL, true, 64u},
                {"AHIT_ISEC w64", GM_GFX12_RT_CALLEE_ABI_AHIT_ISEC, true, 64u},
            };
            for (const auto &c : cases) {
                nir_shader *callee = gm_mesa_create_rt_table_callee_nir(
                    &nir_opts, "rt_callee_test", c.is_ift, payload, 1u, 32u, c.abi);
                check(callee != nullptr,
                      (std::string(fam_tag) + ": create callee " + c.label).c_str());
                if (!callee) continue;
                nir_function_impl *cimpl = nullptr;
                nir_foreach_function_impl (it, callee) { cimpl = it; break; }
                nir_builder b = nir_builder_create(cimpl);
                b.cursor = nir_after_block(nir_start_block(b.impl));
                if (c.abi == GM_GFX12_RT_CALLEE_ABI_AHIT_ISEC) {
                    const unsigned base =
                        static_cast<unsigned>(ACO_NIR_CALL_SYSTEM_ARG_COUNT) +
                        static_cast<unsigned>(AHIT_ISEC_ARG_HIT_ATTRIB_PAYLOAD_BASE);
                    nir_def *prim_id = nir_load_param(
                        &b, static_cast<unsigned>(ACO_NIR_CALL_SYSTEM_ARG_COUNT) +
                                static_cast<unsigned>(AHIT_ISEC_ARG_PRIMITIVE_ID));
                    nir_def *pay = nir_load_param(&b, base);
                    gm_mesa_emit_rt_callee_return(&b, nir_iadd(&b, prim_id, pay), base + 1u);
                } else {
                    nir_def *arg_va = nir_load_param(&b, ACO_NIR_CALL_SYSTEM_ARG_COUNT + 0u);
                    nir_def *slot = nir_load_param(&b, ACO_NIR_CALL_SYSTEM_ARG_COUNT + 1u);
                    nir_def *gid = nir_load_param(&b, ACO_NIR_CALL_SYSTEM_ARG_COUNT + 2u);
                    nir_def *zero_k = nir_imm_int(&b, 0);
                    nir_def *non_null = nir_ine_imm(&b, arg_va, 0);
                    nir_push_if(&b, non_null);
                    nir_def *k = nir_load_global(&b, 1, 32, arg_va, .access = ACCESS_NON_WRITEABLE, .align_mul = 4u);
                    nir_pop_if(&b, nullptr);
                    nir_def *k_safe = nir_if_phi(&b, k, zero_k);
                    nir_def *ret = nir_iadd(&b, nir_iadd(&b, gid, nir_imul_imm(&b, slot, 1000)), k_safe);
                    gm_mesa_emit_rt_callee_return(&b, ret, ret_idx);
                }

                gm_aco_rt_callee_compile_options copts;
                copts.family = fam;
                copts.abi = c.abi;
                copts.wave_size = c.wave_size;
                copts.record_asm = true;
                gm_aco_compiled_shader res = gm_mesa_compile_rt_callee_nir(callee, &rad_info, copts);
                check(res.ok && res.wave_size == c.wave_size && !res.code.empty() &&
                          has_insn(res.disasm, "s_setpc_b64") &&
                          !has_insn(res.disasm, "s_endpgm") &&
                          !has_insn(res.disasm, "s_mov_b64 exec, -1"),
                      (std::string(fam_tag) + ": standalone callee " + c.label +
                       " emits s_setpc_b64 (no s_endpgm, preserves EXEC)").c_str(),
                      res.error);
                ralloc_free(callee);
            }

            /* 8a-ii. Standalone RT callee with i8/i16 ALU, fpow (algebraic_late),
             *        1-bit bool subgroup ops, and dynamic quad_broadcast. */
            {
                const std::vector<gm_rt_param_spec> payload = {{1u, 32u, false}};
                nir_shader *callee = gm_mesa_create_rt_table_callee_nir(
                    &nir_opts, "rt_callee_full_passes", false, payload, 1u, 32u);
                check(callee != nullptr, (std::string(fam_tag) + ": create full-pass RT callee").c_str());
                if (callee) {
                    nir_function_impl *cimpl = nullptr;
                    nir_foreach_function_impl (it, callee) { cimpl = it; break; }
                    nir_builder b = nir_builder_create(cimpl);
                    b.cursor = nir_after_block(nir_start_block(b.impl));
                    nir_def *gid = nir_load_param(&b, ACO_NIR_CALL_SYSTEM_ARG_COUNT + 2u);
                    nir_def *u8a = nir_u2u8(&b, gid);
                    nir_def *u8b = nir_iadd_imm(&b, u8a, 7);
                    nir_def *u16 = nir_imul_imm(&b, nir_u2u16(&b, u8b), 3);
                    nir_def *fp = nir_fpow(&b, nir_u2f32(&b, nir_u2u32(&b, u16)), nir_imm_float(&b, 1.5f));
                    nir_def *cond = nir_ine_imm(&b, gid, 0);
                    nir_def *qb = nir_quad_broadcast(&b, nir_f2u32(&b, fp), nir_iand_imm(&b, gid, 3));
                    nir_def *bs = nir_shuffle(&b, cond, nir_iand_imm(&b, gid, 31));
                    nir_def *br = nir_reduce(&b, cond, .reduction_op = nir_op_ior);
                    nir_def *ret = nir_iadd(&b, qb, nir_b2i32(&b, nir_iand(&b, bs, br)));
                    gm_mesa_emit_rt_callee_return(&b, ret, ret_idx);

                    gm_aco_rt_callee_compile_options copts;
                    copts.family = fam;
                    copts.abi = GM_GFX12_RT_CALLEE_ABI_RT_RECURSIVE;
                    copts.wave_size = 64u;
                    gm_aco_compiled_shader res = gm_mesa_compile_rt_callee_nir(callee, &rad_info, copts);
                    check(res.ok && !res.code.empty(),
                          (std::string(fam_tag) + ": standalone RT callee lowers i8/i16/fpow/bool-sg/dyn-quad").c_str(),
                          res.error);
                    ralloc_free(callee);
                }
            }

            /* 8b. Caller/Callee ABI pairing (s_swappc_b64 <-> s_setpc_b64) */
            if (fam == CHIP_GFX1200) {
                nir_builder cb = nir_builder_init_simple_shader(
                    MESA_SHADER_COMPUTE, &nir_opts, "rt_pair_caller");
                cb.shader->info.internal = true;
                cb.shader->info.workgroup_size[0] = 64;
                cb.shader->info.workgroup_size[1] = 1;
                cb.shader->info.workgroup_size[2] = 1;
                nir_def *gid = nir_channel(&cb, nir_load_global_invocation_id(&cb, 32), 0);
                nir_def *tbl = nir_pack_64_2x32(&cb, nir_load_scalar_arg_amd(&cb, 2u, .base = 1u));
                nir_def *rv = gm_mesa_emit_rt_table_indirect_call(
                    &cb, tbl, gid, 16u, false, {gid}, 1u, 32u, 0u);
                nir_store_global(&cb, rv, nir_iadd(&cb, tbl, nir_u2u64(&cb, nir_ishl_imm(&cb, gid, 2u))),
                                 .write_mask = 1, .align_mul = 4);
                gm_gfx12_compute_args gargs = {};
                gm_mesa_build_gfx12_compute_args(cb.shader, &rad_info, false, &gargs);
                gm_aco_compute_compile_options aopts;
                aopts.family = fam;
                aopts.record_asm = true;
                gm_aco_compiled_shader cres =
                    gm_mesa_compile_compute_nir(cb.shader, &rad_info, &gargs.ac, aopts);
                check(cres.ok && cres.wave_size == 64u && has_insn(cres.disasm, "s_swappc_b64"),
                      "GFX1200: paired caller emits Wave64 s_swappc_b64", cres.error);
                ralloc_free(cb.shader);
            }
        }

        /* 8c. Fail-closed negative matrix for standalone callee compiler */
        {
            struct radeon_info rad_info = {};
            nir_shader_compiler_options nir_opts = {};
            gm_mesa_init_gfx12_target(CHIP_GFX1200, &rad_info, &nir_opts);
            const std::vector<gm_rt_param_spec> payload = {{1u, 32u, false}};

            /* Missing set_next_call_pc_amd */
            {
                nir_shader *s = gm_mesa_create_rt_table_callee_nir(
                    &nir_opts, "missing_ret", false, payload, 1u, 32u);
                gm_aco_rt_callee_compile_options copts;
                copts.family = CHIP_GFX1200;
                gm_aco_compiled_shader r = gm_mesa_compile_rt_callee_nir(s, &rad_info, copts);
                check(!r.ok, "fail-closed: callee missing set_next_call_pc_amd rejected");
                ralloc_free(s);
            }
            /* Wrong shader stage (COMPUTE) */
            {
                nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "bad_stage");
                gm_aco_rt_callee_compile_options copts;
                gm_aco_compiled_shader r = gm_mesa_compile_rt_callee_nir(b.shader, &rad_info, copts);
                check(!r.ok, "fail-closed: non-RT stage rejected by callee compiler");
                ralloc_free(b.shader);
            }
            /* Invalid wave_size */
            {
                nir_shader *s = gm_mesa_create_rt_table_callee_nir(
                    &nir_opts, "bad_wave", false, payload, 1u, 32u);
                nir_function_impl *simp = nullptr;
                nir_foreach_function_impl (it, s) { simp = it; break; }
                nir_builder b = nir_builder_create(simp);
                b.cursor = nir_after_block(nir_start_block(b.impl));
                gm_mesa_emit_rt_callee_return(&b, nir_imm_int(&b, 1), ACO_NIR_CALL_SYSTEM_ARG_COUNT + 3u);
                gm_aco_rt_callee_compile_options copts;
                copts.wave_size = 16u;
                gm_aco_compiled_shader r = gm_mesa_compile_rt_callee_nir(s, &rad_info, copts);
                check(!r.ok, "fail-closed: invalid wave_size=16 rejected");
                ralloc_free(s);
            }
            /* Conflicting ABI attribute */
            {
                nir_shader *s = gm_mesa_create_rt_table_callee_nir(
                    &nir_opts, "bad_abi", false, payload, 1u, 32u, GM_GFX12_RT_CALLEE_ABI_TRAVERSAL);
                nir_function_impl *simp = nullptr;
                nir_foreach_function_impl (it, s) { simp = it; break; }
                nir_builder b = nir_builder_create(simp);
                b.cursor = nir_after_block(nir_start_block(b.impl));
                gm_mesa_emit_rt_callee_return(&b, nir_imm_int(&b, 1), ACO_NIR_CALL_SYSTEM_ARG_COUNT + 3u);
                gm_aco_rt_callee_compile_options copts;
                copts.abi = GM_GFX12_RT_CALLEE_ABI_RT_RECURSIVE;
                gm_aco_compiled_shader r = gm_mesa_compile_rt_callee_nir(s, &rad_info, copts);
                check(!r.ok, "fail-closed: conflicting ABI driver_attributes rejected");
                ralloc_free(s);
            }
            /* Uniform return parameter */
            {
                nir_shader *s = gm_mesa_create_rt_table_callee_nir(
                    &nir_opts, "bad_ret_uniform", false, payload, 1u, 32u);
                nir_function_impl *simp = nullptr;
                nir_foreach_function_impl (it, s) { simp = it; break; }
                simp->function->params[ACO_NIR_CALL_SYSTEM_ARG_COUNT + 3u].is_uniform = true;
                nir_builder b = nir_builder_create(simp);
                b.cursor = nir_after_block(nir_start_block(b.impl));
                gm_mesa_emit_rt_callee_return(&b, nir_imm_int(&b, 1), ACO_NIR_CALL_SYSTEM_ARG_COUNT + 3u);
                gm_aco_rt_callee_compile_options copts;
                gm_aco_compiled_shader r = gm_mesa_compile_rt_callee_nir(s, &rad_info, copts);
                check(!r.ok, "fail-closed: uniform return param rejected");
                ralloc_free(s);
            }
            /* AHIT_ISEC missing traversal declaration */
            {
                nir_shader *s = nir_shader_create(nullptr, MESA_SHADER_INTERSECTION, &nir_opts);
                nir_function *entry = nir_function_create(s, "main");
                entry->is_entrypoint = false;
                entry->is_exported = true;
                entry->driver_attributes =
                    static_cast<uint32_t>(ACO_NIR_CALL_ABI_AHIT_ISEC) | ACO_NIR_FUNCTION_ATTRIB_DIVERGENT_CALL;
                entry->num_params = 2u;
                entry->params = static_cast<nir_parameter *>(rzalloc_array_size(s, 2u, sizeof(nir_parameter)));
                entry->params[0].num_components = 1;
                entry->params[0].bit_size = 64;
                entry->params[0].driver_attributes = ACO_NIR_PARAM_ATTRIB_DISCARDABLE;
                entry->params[1].num_components = 1;
                entry->params[1].bit_size = 64;
                entry->params[1].is_uniform = true;
                entry->params[1].driver_attributes = ACO_NIR_PARAM_ATTRIB_DISCARDABLE;
                nir_function_impl *impl = nir_function_impl_create(entry);
                nir_builder b = nir_builder_create(impl);
                b.cursor = nir_after_block(nir_start_block(impl));
                gm_mesa_emit_rt_callee_return(&b, nullptr, 0u);
                gm_aco_rt_callee_compile_options copts;
                copts.abi = GM_GFX12_RT_CALLEE_ABI_AHIT_ISEC;
                gm_aco_compiled_shader r = gm_mesa_compile_rt_callee_nir(s, &rad_info, copts);
                check(!r.ok, "fail-closed: AHIT_ISEC without traversal declaration rejected");
                ralloc_free(s);
            }
            /* AHIT_ISEC with undersized traversal declaration fails closed */
            {
                nir_shader *s = gm_mesa_create_rt_table_callee_nir(
                    &nir_opts, "short_trav", true, payload, 1u, 32u, GM_GFX12_RT_CALLEE_ABI_AHIT_ISEC);
                nir_foreach_function (f, s) {
                    if ((f->driver_attributes & ACO_NIR_FUNCTION_ATTRIB_ABI_MASK) == ACO_NIR_CALL_ABI_TRAVERSAL)
                        f->num_params = 4u;
                }
                nir_function_impl *simp = nullptr;
                nir_foreach_function_impl (it, s) { simp = it; break; }
                nir_builder b = nir_builder_create(simp);
                b.cursor = nir_after_block(nir_start_block(b.impl));
                gm_mesa_emit_rt_callee_return(&b, nir_imm_int(&b, 1), ACO_NIR_CALL_SYSTEM_ARG_COUNT + 3u);
                gm_aco_rt_callee_compile_options copts;
                copts.abi = GM_GFX12_RT_CALLEE_ABI_AHIT_ISEC;
                gm_aco_compiled_shader r = gm_mesa_compile_rt_callee_nir(s, &rad_info, copts);
                check(!r.ok, "fail-closed: AHIT_ISEC with undersized traversal decl rejected");
                ralloc_free(s);
            }
            /* LDS > 65536 B */
            {
                nir_shader *s = gm_mesa_create_rt_table_callee_nir(
                    &nir_opts, "big_lds", false, payload, 1u, 32u);
                s->info.shared_size = 65540u;
                nir_function_impl *simp = nullptr;
                nir_foreach_function_impl (it, s) { simp = it; break; }
                nir_builder b = nir_builder_create(simp);
                b.cursor = nir_after_block(nir_start_block(b.impl));
                gm_mesa_emit_rt_callee_return(&b, nir_imm_int(&b, 1), ACO_NIR_CALL_SYSTEM_ARG_COUNT + 3u);
                gm_aco_rt_callee_compile_options copts;
                gm_aco_compiled_shader r = gm_mesa_compile_rt_callee_nir(s, &rad_info, copts);
                check(!r.ok, "fail-closed: callee LDS > 65536 B rejected");
                ralloc_free(s);
            }
        }

        /* GVFT v2 table-private buffer slots (IFT + VFT) & cross-library stitch + linked_function_groups */
        for (enum radeon_family fam : families) {
            const char *fam_tag = (fam == CHIP_GFX1200) ? "GFX1200" : "GFX1201";
            struct radeon_info rad_info = {};
            nir_shader_compiler_options nir_opts = {};
            if (!gm_mesa_init_gfx12_target(fam, &rad_info, &nir_opts)) {
                check(false, (std::string(fam_tag) + ": init target for G3.2").c_str());
                continue;
            }
            GmAirCompilerOptions copts;
            copts.nir_options = &nir_opts;
            /* 1. IFT callee declaring air.buffer(location_index=4) resolved via GVFT v2 private table + Stage Table fallback */
            auto ift_mod = std::make_shared<AirModule>();
            AirType t_void; t_void.kind = TypeKind::Void;
            AirType t_i1;   t_i1.kind = TypeKind::Integer; t_i1.bit_width = 1;
            AirType t_i32;  t_i32.kind = TypeKind::Integer; t_i32.bit_width = 32;
            AirType t_f32;  t_f32.kind = TypeKind::Float;
            AirType t_ptr;  t_ptr.kind = TypeKind::Pointer; t_ptr.addr_space = 1; t_ptr.elem_type = 3;
            ift_mod->types = {t_void, t_i1, t_i32, t_f32, t_ptr};
            ift_mod->values.emplace_back(); /* reserve 0 */

            AirFunction isec_fn;
            isec_fn.name = "ift_priv_buf_fn";
            isec_fn.is_declaration = false;
            isec_fn.arg_type_ids = {4u};
            AirValueRef bvr; bvr.kind = ValueKind::Argument; bvr.index = 0; bvr.type_id = 4u;
            const uint32_t bvid = static_cast<uint32_t>(ift_mod->values.size());
            ift_mod->values.push_back(bvr);
            isec_fn.arg_value_ids = {bvid};
            auto push_const_i = [&](uint32_t type_id, uint64_t val) -> uint32_t {
                AirConstant c; c.kind = ValueKind::ConstInt; c.type_id = type_id; c.int_val = val;
                const uint32_t cidx = static_cast<uint32_t>(ift_mod->constants.size());
                ift_mod->constants.push_back(c);
                AirValueRef vr; vr.kind = ValueKind::ConstInt; vr.type_id = type_id; vr.index = cidx;
                const uint32_t vid = static_cast<uint32_t>(ift_mod->values.size());
                ift_mod->values.push_back(vr);
                return vid;
            };
            const uint32_t true_vid = push_const_i(1u, 1u);
            const uint32_t z_vid = push_const_i(2u, 0u);
            const uint32_t four_vid = push_const_i(2u, 4u);
            AirBasicBlock ibb;
            AirInst rinst; rinst.kind = InstKind::Ret; rinst.type_id = 1u; rinst.operands = {true_vid};
            ibb.insts.push_back(rinst);
            isec_fn.blocks.push_back(ibb);
            isec_fn.value_id = static_cast<uint32_t>(ift_mod->values.size());
            ift_mod->functions.push_back(isec_fn);
            AirValueRef fvr; fvr.kind = ValueKind::Function; fvr.type_id = 1u; fvr.index = 0u;
            ift_mod->values.push_back(fvr);

            /* Attach !air.intersection metadata: arg 0 = air.buffer, air.location_index = 4, tag = bounding_box */
            ift_mod->metadata.emplace_back(); /* reserve 0 */
            auto add_md_str = [&](const char *s) -> uint32_t {
                AirMetadata m; m.kind = MdKind::String; m.str = s;
                ift_mod->metadata.push_back(m);
                return static_cast<uint32_t>(ift_mod->metadata.size() - 1);
            };
            auto add_md_val = [&](uint32_t vid) -> uint32_t {
                AirMetadata m; m.kind = MdKind::Value; m.val_id = vid;
                ift_mod->metadata.push_back(m);
                return static_cast<uint32_t>(ift_mod->metadata.size() - 1);
            };
            auto add_md_node = [&](std::initializer_list<uint32_t> ops) -> uint32_t {
                AirMetadata m; m.kind = MdKind::Node; m.operands.assign(ops.begin(), ops.end());
                ift_mod->metadata.push_back(m);
                return static_cast<uint32_t>(ift_mod->metadata.size() - 1);
            };
            const uint32_t m_arg0 = add_md_node({add_md_val(z_vid), add_md_str("air.buffer"),
                                                 add_md_str("air.location_index"), add_md_val(four_vid)});
            const uint32_t m_args = add_md_node({m_arg0});
            const uint32_t m_tags = add_md_node({add_md_str("air.intersection_tags"), add_md_str("bounding_box")});
            const uint32_t m_fn_val = add_md_val(ift_mod->functions[0].value_id);
            const uint32_t m_root = add_md_node({m_fn_val, add_md_node({}), m_args, m_tags});
            ift_mod->named_metadata["air.intersection"] = {m_root};

            if (ep_ift_remap) {
                GmAirLinkedFunctionTarget tgt;
                tgt.module = ift_mod;
                tgt.entry_name = "ift_priv_buf_fn";
                GmAirLoweringOptions ropts;
                ropts.rt_ift_use_remap_table = true;
                ropts.intersection_function_tables[1u] = {tgt};
                GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_ift_remap, ropts);
                bool saw_gvft_magic = false;
                bool saw_hdr16 = false;
                if (nout.nir) {
                    nir_foreach_function_impl (impl, nout.nir) {
                        nir_foreach_block (blk, impl) {
                            nir_foreach_instr (instr, blk) {
                                if (instr->type != nir_instr_type_load_const) continue;
                                auto *lc = nir_instr_as_load_const(instr);
                                if (lc->def.num_components == 1) {
                                    if (lc->def.bit_size == 32 && lc->value[0].u32 == kGmNativeVftRemapMagic)
                                        saw_gvft_magic = true;
                                    if ((lc->def.bit_size == 32 && lc->value[0].u32 == kGmNativeVftRemapHeaderBytes) ||
                                        (lc->def.bit_size == 64 && lc->value[0].u64 == kGmNativeVftRemapHeaderBytes))
                                        saw_hdr16 = true;
                                }
                            }
                        }
                    }
                }
                check(nout.status == GM_AIR_OK && nout.nir && saw_gvft_magic && saw_hdr16,
                      (std::string(fam_tag) + ": GVFT v2 IFT private buffer slot NIR ('GVFT', hdr=16)").c_str(),
                      nout.error_detail);
                if (nout.nir) {
                    gm_aco_compute_compile_options aopts;
                    aopts.family = fam;
                    auto r = gm_mesa_compile_compute_nir_gfx12(nout.nir, &rad_info, aopts);
                    check(r.ok && !r.code.empty(),
                          (std::string(fam_tag) + ": GVFT v2 IFT private buffer slot compiles to GFX12 ACO").c_str(),
                          r.error);
                    ralloc_free(nout.nir);
                }
            }

            /* 2. linked_function_groups positive (valid + duplicate + empty group) & negative fail-closed checks */
            if (ep_tri) {
                GmAirLinkedFunctionTarget lt;
                lt.module = ift_mod;
                lt.entry_name = "ift_priv_buf_fn";
                GmAirLoweringOptions gopts;
                gopts.linked_functions["ift_priv_buf_fn"] = lt;
                gopts.linked_function_groups["grp_ok"] = {"ift_priv_buf_fn", "ift_priv_buf_fn"};
                gopts.linked_function_groups["grp_empty"] = {};
                GmAirNirOutput gout = lower_air_to_nir(copts, *mod, *ep_tri, gopts);
                check(gout.status == GM_AIR_OK && gout.nir != nullptr,
                      (std::string(fam_tag) + ": linked_function_groups valid+dedup+empty PASS").c_str(),
                      gout.error_detail);
                if (gout.nir) ralloc_free(gout.nir);

                GmAirLoweringOptions bad_g1;
                bad_g1.linked_function_groups[""] = {};
                check(lower_air_to_nir(copts, *mod, *ep_tri, bad_g1).status == GM_AIR_ERR_INVALID_ARGUMENT,
                      (std::string(fam_tag) + ": linked_function_groups rejects empty group name").c_str());

                GmAirLoweringOptions bad_g2;
                bad_g2.linked_function_groups["grp_bad"] = {"missing_cross_lib_fn"};
                check(lower_air_to_nir(copts, *mod, *ep_tri, bad_g2).status == GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                      (std::string(fam_tag) + ": linked_function_groups rejects missing member").c_str());
            }

            /* 3. Cross-library stitch using Itanium mangled name lookup */
            if (ep_tri) {
                auto xmod = std::make_shared<AirModule>();
                AirType x_f32; x_f32.kind = TypeKind::Float;
                xmod->types = {x_f32};
                xmod->values.emplace_back();
                AirConstant c_one; c_one.kind = ValueKind::ConstFloat; c_one.type_id = 0u; c_one.int_val = 0x3F800000u;
                const uint32_t one_vid = static_cast<uint32_t>(xmod->values.size());
                xmod->constants.push_back(c_one);
                xmod->values.push_back({ValueKind::ConstFloat, 0u, 0u});
                AirFunction xf;
                xf.name = "_Z9xlib_gainf";
                xf.is_declaration = false;
                AirBasicBlock xbb;
                AirInst xret; xret.kind = InstKind::Ret; xret.type_id = 0u; xret.operands = {one_vid};
                xbb.insts.push_back(xret);
                xf.blocks.push_back(xbb);
                xmod->functions.push_back(xf);

                GmAirLinkedFunctionTarget xtgt;
                xtgt.module = xmod;
                xtgt.entry_name = "_Z9xlib_gainf";
                GmAirStitchGraphDef sg;
                sg.symbol_name = "xlib_stitch";
                GmAirStitchNodeDef node;
                node.callee_name = "_Z9xlib_gainf";
                sg.nodes.push_back(node);
                sg.output_node_index = 0u;
                sg.functions["xlib_gain"] = xtgt; /* base-name lookup across library boundary */

                GmAirLoweringOptions sopts;
                sopts.standalone_stitch_symbol = "xlib_stitch";
                sopts.stitched_functions["xlib_stitch"] = sg;
                sopts.linked_function_groups["stitch_grp"] = {"xlib_stitch"};
                GmAirNirOutput sout = lower_air_to_nir(copts, *mod, *ep_tri, sopts);
                check(sout.status == GM_AIR_OK && sout.nir != nullptr,
                      (std::string(fam_tag) + ": cross-library stitch mangled base-name lookup PASS").c_str(),
                      sout.error_detail);
                if (sout.nir) ralloc_free(sout.nir);
            }

            /* 4. Direct external .MTL_VISIBLE_FN_REF call via specializedName alias,
             *    Itanium-mangled entry match, and single-member linked_function_groups */
            {
                auto caller_mod = std::make_shared<AirModule>();
                AirType t_void; t_void.kind = TypeKind::Void;
                AirType t_f32; t_f32.kind = TypeKind::Float;
                AirType t_ptr_fn; t_ptr_fn.kind = TypeKind::Pointer; t_ptr_fn.addr_space = 0; t_ptr_fn.elem_type = 1;
                AirType t_ptr_dev; t_ptr_dev.kind = TypeKind::Pointer; t_ptr_dev.addr_space = 1; t_ptr_dev.elem_type = 1;
                AirType t_fn_ext; t_fn_ext.kind = TypeKind::Function; t_fn_ext.elem_type = 1;
                AirType t_fn_hlp; t_fn_hlp.kind = TypeKind::Function; t_fn_hlp.elem_type = 1; t_fn_hlp.fields = {2};
                AirType t_fn_ent; t_fn_ent.kind = TypeKind::Function; t_fn_ent.elem_type = 0; t_fn_ent.fields = {3};
                caller_mod->types = {t_void, t_f32, t_ptr_fn, t_ptr_dev, t_fn_ext, t_fn_hlp, t_fn_ent};
                caller_mod->values.emplace_back(); // 0 = null

                // fn 0: declare float @custom_fn.MTL_VISIBLE_FN_REF()
                AirFunction f_ext;
                f_ext.name = "custom_fn.MTL_VISIBLE_FN_REF";
                f_ext.value_id = 1u;
                f_ext.func_type_id = 4u;
                f_ext.is_declaration = true;
                caller_mod->functions.push_back(f_ext);
                caller_mod->values.push_back({ValueKind::Function, 4u, 0u}); // vid 1

                // fn 1: helper(ptr %fp) { %r = call %fp(); ret %r; }
                AirFunction f_hlp;
                f_hlp.name = "invoke_custom_fp";
                f_hlp.value_id = 2u;
                f_hlp.func_type_id = 5u;
                f_hlp.is_declaration = false;
                f_hlp.arg_value_ids = {10u};
                f_hlp.arg_type_ids = {2u};
                AirBasicBlock hbb;
                AirInst hcall; hcall.kind = InstKind::Call; hcall.value_id = 11u; hcall.type_id = 1u; hcall.callee_val_id = 10u;
                AirInst hret; hret.kind = InstKind::Ret; hret.type_id = 1u; hret.operands = {11u};
                hbb.insts = {hcall, hret};
                f_hlp.blocks.push_back(hbb);
                caller_mod->functions.push_back(f_hlp);
                caller_mod->values.push_back({ValueKind::Function, 5u, 1u}); // vid 2

                // fn 2: entry(ptr addrspace(1) %out) { %v = call invoke_custom_fp(@custom_fn.MTL_VISIBLE_FN_REF); store %v, %out; ret; }
                AirFunction f_ent;
                f_ent.name = "custom_fn_entry";
                f_ent.value_id = 3u;
                f_ent.func_type_id = 6u;
                f_ent.is_declaration = false;
                f_ent.arg_value_ids = {20u};
                f_ent.arg_type_ids = {3u};
                AirBasicBlock ebb;
                AirInst ecall; ecall.kind = InstKind::Call; ecall.value_id = 21u; ecall.type_id = 1u;
                ecall.callee_val_id = 2u; ecall.operands = {1u};
                AirInst est; est.kind = InstKind::Store; est.type_id = 0u; est.operands = {20u, 21u}; est.alignment = 4u;
                AirInst eret; eret.kind = InstKind::Ret; eret.type_id = 0u;
                ebb.insts = {ecall, est, eret};
                f_ent.blocks.push_back(ebb);
                caller_mod->functions.push_back(f_ent);
                caller_mod->values.push_back({ValueKind::Function, 6u, 2u}); // vid 3

                AirEntryPointMeta cep;
                cep.stage = AirStage::Compute;
                cep.func_name = "custom_fn_entry";
                cep.func_val_id = 3u;
                AirArgMeta oarg;
                oarg.arg_index = 0u;
                oarg.kind = AirArgKind::Buffer;
                oarg.location_index = 0u;
                oarg.has_location_index = true;
                oarg.address_space = 1u;
                oarg.access = 3u;
                cep.inputs.push_back(oarg);
                caller_mod->entries.push_back(cep);
                caller_mod->precompute_type_layouts();

                auto ext_mod = std::make_shared<AirModule>();
                AirType ef32; ef32.kind = TypeKind::Float;
                AirType efn_t; efn_t.kind = TypeKind::Function; efn_t.elem_type = 0u;
                ext_mod->types = {ef32, efn_t};
                ext_mod->values.emplace_back();
                AirConstant c_half; c_half.kind = ValueKind::ConstFloat; c_half.type_id = 0u; c_half.int_val = 0x3F000000u;
                ext_mod->constants.push_back(c_half);
                ext_mod->values.push_back({ValueKind::ConstFloat, 0u, 0u}); // vid 1 = 0.5f
                AirFunction ef;
                ef.name = "_Z15clampToEdges_v1v";
                ef.value_id = 2u;
                ef.func_type_id = 1u;
                ef.is_declaration = false;
                AirBasicBlock exbb;
                AirInst exret; exret.kind = InstKind::Ret; exret.type_id = 0u; exret.operands = {1u};
                exbb.insts.push_back(exret);
                ef.blocks.push_back(exbb);
                ext_mod->functions.push_back(ef);
                ext_mod->values.push_back({ValueKind::Function, 1u, 0u});
                ext_mod->precompute_type_layouts();

                GmAirLinkedFunctionTarget tgt;
                tgt.module = ext_mod;
                tgt.entry_name = "clampToEdges_v1"; // unmangled entry_name vs _Z15clampToEdges_v1v

                // 4a. specializedName alias in linked_functions["custom_fn"]
                {
                    GmAirLoweringOptions lopts;
                    lopts.local_size_override[0] = 64u;
                    lopts.local_size_override[1] = 1u;
                    lopts.local_size_override[2] = 1u;
                    lopts.linked_functions["custom_fn"] = tgt;
                    GmAirNirOutput out = lower_air_to_nir(copts, *caller_mod, caller_mod->entries[0], lopts);
                    check(out.status == GM_AIR_OK && out.nir != nullptr,
                          (std::string(fam_tag) + ": .MTL_VISIBLE_FN_REF via specializedName alias + mangled target PASS").c_str(),
                          out.error_detail);
                    if (out.nir) {
                        gm_aco_compute_compile_options aopts;
                        aopts.family = fam;
                        gm_aco_compiled_shader r = gm_mesa_compile_compute_nir_gfx12(out.nir, &rad_info, aopts);
                        check(r.ok && !r.code.empty(),
                              (std::string(fam_tag) + ": specializedName alias target compiles to GFX12 ACO").c_str(),
                              r.error);
                        ralloc_free(out.nir);
                    }
                }

                // 4b. Single-member linked_function_groups["custom_fn"] = {"clampToEdges_v1"}
                {
                    GmAirLoweringOptions lopts;
                    lopts.local_size_override[0] = 64u;
                    lopts.local_size_override[1] = 1u;
                    lopts.local_size_override[2] = 1u;
                    lopts.linked_functions["clampToEdges_v1"] = tgt;
                    lopts.linked_function_groups["custom_fn"] = {"clampToEdges_v1"};
                    GmAirNirOutput out = lower_air_to_nir(copts, *caller_mod, caller_mod->entries[0], lopts);
                    check(out.status == GM_AIR_OK && out.nir != nullptr,
                          (std::string(fam_tag) + ": .MTL_VISIBLE_FN_REF via single-member linked_function_groups PASS").c_str(),
                          out.error_detail);
                    if (out.nir) {
                        gm_aco_compute_compile_options aopts;
                        aopts.family = fam;
                        gm_aco_compiled_shader r = gm_mesa_compile_compute_nir_gfx12(out.nir, &rad_info, aopts);
                        check(r.ok && !r.code.empty(),
                              (std::string(fam_tag) + ": single-member linked_function_groups target compiles to GFX12 ACO").c_str(),
                              r.error);
                        ralloc_free(out.nir);
                    }
                }

                // 4c. Ambiguous multi-member linked_function_groups must fail closed
                {
                    GmAirLoweringOptions lopts;
                    lopts.linked_functions["clampToEdges_v1"] = tgt;
                    lopts.linked_function_groups["custom_fn"] = {"clampToEdges_v1", "clampToEdges_v1"};
                    GmAirNirOutput out = lower_air_to_nir(copts, *caller_mod, caller_mod->entries[0], lopts);
                    check(out.status == GM_AIR_ERR_MISSING_LINKED_FUNCTION &&
                              out.error_detail.find("ambiguous") != std::string::npos,
                          (std::string(fam_tag) + ": ambiguous multi-member linked_function_groups fails closed").c_str(),
                          out.error_detail);
                }
            }
        }
    }

    std::printf("\n=== M4b RT Compiler Suite Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
