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

    check(ep_tri && ep_tri->uses_rt, "metadata: rt_triangle_query uses_rt");
    check(ep_bbox && ep_bbox->uses_rt && ep_bbox->rt_uses_bounding_box,
          "metadata: rt_bbox_custom_query bounding_box");
    check(ep_curve && ep_curve->uses_rt && ep_curve->rt_uses_curve && ep_curve->rt_uses_motion,
          "metadata: rt_curve_motion_query curve + motion");
    check(ep_mlas && ep_mlas->uses_rt && ep_mlas->rt_uses_multi_level &&
              ep_mlas->rt_max_instancing_levels == 3u,
          "metadata: rt_mlas_multi_level_query MLAS depth=3");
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
                bool saw_geom_idx = false;
                bool saw_seg_stride_80 = false;
                bool saw_gen = false;
                bool saw_curve_cmp = false; /* fge(u, 0.5) from inlined ift_curve_filter */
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
                                } else if (instr->type == nir_instr_type_load_const) {
                                    auto *lc = nir_instr_as_load_const(instr);
                                    if (lc->def.num_components == 1) {
                                        if (lc->def.bit_size == 32 &&
                                            lc->value[0].u32 == kGmNativeRtCurveMetaMagic)
                                            saw_rtcv_magic = true;
                                        if (lc->def.bit_size == 32 &&
                                            lc->value[0].u32 == kGmNativeRtSidecarDirMagic)
                                            saw_rtdt_magic = true;
                                        if ((lc->def.bit_size == 32 && lc->value[0].u32 == kGmNativeRtCurveSegGpuBytes) ||
                                            (lc->def.bit_size == 64 && lc->value[0].u64 == kGmNativeRtCurveSegGpuBytes))
                                            saw_seg_stride_80 = true;
                                    }
                                } else if (instr->type == nir_instr_type_alu) {
                                    auto *alu = nir_instr_as_alu(instr);
                                    if (alu->op == nir_op_fge) saw_curve_cmp = true;
                                }
                            }
                        }
                    }
                }
                const uint32_t gloads = nout.nir ? count_global_loads(nout.nir) : 0u;
                check(nout.status == GM_AIR_OK && nout.nir != nullptr &&
                          saw_rtcv_magic && saw_rtdt_magic && saw_geom_idx &&
                          saw_seg_stride_80 && saw_gen && saw_curve_cmp &&
                          gloads >= 6u && nout.meta.rt_uses_curve && nout.meta.rt_uses_ift,
                      (std::string(fam_tag) + ": RT04 curve sidecar NIR ('RTDT'+'RTCV', 80B seg, curve_parameter IFT)").c_str(),
                      "rtcv=" + std::to_string(saw_rtcv_magic) + " rtdt=" + std::to_string(saw_rtdt_magic) +
                          " gidx=" + std::to_string(saw_geom_idx) + " s80=" + std::to_string(saw_seg_stride_80) +
                          " gen=" + std::to_string(saw_gen) + " cmp=" + std::to_string(saw_curve_cmp) +
                          " gloads=" + std::to_string(gloads) + " err=" + nout.error_detail);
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
                bool saw_geom_idx = false;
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
                                } else if (instr->type == nir_instr_type_load_const) {
                                    auto *lc = nir_instr_as_load_const(instr);
                                    if (lc->def.bit_size == 32 && lc->def.num_components == 1) {
                                        if (lc->value[0].u32 == kGmNativeRtMotionGeomMagic)
                                            saw_rtmg_magic = true;
                                        if (lc->value[0].u32 == kGmNativeRtSidecarDirMagic)
                                            saw_rtdt_magic = true;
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
                              saw_geom_idx && saw_tri_stride_36 &&
                              saw_aabb_stride_24 && saw_gen && saw_motion_eval_floor &&
                              saw_time_buf_to_motion_eval && gload_count >= 6u &&
                              nout.meta.rt_uses_motion,
                          (std::string(fam_tag) + ": RT04 motion sidecar NIR ('RTDT'+'RTMG', 36B/24B strides, live motion_time_eval)").c_str(),
                          "rtmg=" + std::to_string(saw_rtmg_magic) + " rtdt=" + std::to_string(saw_rtdt_magic) +
                              " gidx=" + std::to_string(saw_geom_idx) + " s36=" + std::to_string(saw_tri_stride_36) +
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

                /* Fail-closed: motion intersector + IFT remap under sidecar rejected */
                const AirEntryPointMeta *ep_mot_ift = find_entry(*mod, "rt_motion_sidecar_ift");
                check(ep_mot_ift != nullptr, (std::string(fam_tag) + ": rt_motion_sidecar_ift entry present").c_str());
                if (ep_mot_ift) {
                    GmAirLoweringOptions mi_opts;
                    mi_opts.rt_enable_sidecar_curves_motion = true;
                    mi_opts.rt_sidecar_slot = 6u;
                    mi_opts.rt_ift_use_remap_table = true;
                    GmAirNirOutput miout = lower_air_to_nir(copts, *mod, *ep_mot_ift, mi_opts);
                    check(miout.status == GM_AIR_ERR_UNSUPPORTED_INTRINSIC && !miout.nir,
                          (std::string(fam_tag) + ": RT04 sidecar rejects motion+IFT remap").c_str(),
                          miout.error_detail);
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

        /* 7a. Invalid MLAS depth (> 3 or 0) */
        {
            GmAirLoweringOptions bad;
            bad.rt_max_instancing_levels = 4u;
            GmAirNirOutput nout = lower_air_to_nir(copts, *mod, *ep_tri, bad);
            check(nout.status == GM_AIR_ERR_INVALID_ARGUMENT && !nout.nir,
                  "fail-closed: reject rt_max_instancing_levels=4");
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
    }

    std::printf("\n=== M4b RT Compiler Suite Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
