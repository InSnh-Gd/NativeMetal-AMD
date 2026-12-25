// SPDX-License-Identifier: BSD-2-Clause-Patent
// Focused AIR -> NIR -> GFX12 ACO verification for shader barycentrics
// ([[barycentric_coord]]) and pull-model interpolation (interpolant<T>).
#include "gm_air_metadata.h"
#include "gm_air_to_nir.h"
#include "gm_bitcode_reader.h"
#include "gm_mesa_aco_bridge.h"
#include "gm_mesa_gfx_bridge.h"

#include "amd/common/amdgfxregs.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace gm::air;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string &label, const std::string &detail = {}) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", label.c_str());
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s%s%s\n", label.c_str(),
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

const AirEntryPointMeta *find_entry(const AirModule &mod, const char *name) {
    for (const auto &ep : mod.entries) {
        if (ep.func_name == name) return &ep;
    }
    return nullptr;
}

struct Ctx {
    const AirModule *mod = nullptr;
    const AirEntryPointMeta *vs = nullptr;
    nir_shader_compiler_options nir_opts = {};
    GmAirCompilerOptions copts;
    GmAirLoweringOptions lopts;
    struct radeon_info rad = {};
};

struct IntrinsicScan {
    unsigned count = 0;
    nir_def *first_src0 = nullptr;
    nir_def *first_def = nullptr;
};

IntrinsicScan scan_intrinsic(nir_shader *nir, nir_intrinsic_op op) {
    IntrinsicScan out;
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != op) continue;
                if (out.count == 0) {
                    out.first_src0 = nir_intrinsic_infos[intr->intrinsic].num_srcs > 0
                                         ? intr->src[0].ssa
                                         : nullptr;
                    out.first_def = &intr->def;
                }
                ++out.count;
            }
        }
    }
    return out;
}

bool has_alu_op(nir_shader *nir, nir_op op) {
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == op) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool lower_fs(const Ctx &c, const char *fs_name, GmAirNirOutput &out,
              const std::string &label) {
    const AirEntryPointMeta *fep = find_entry(*c.mod, fs_name);
    check(fep != nullptr, label + ": find entry");
    if (!fep) return false;
    out = lower_air_to_nir(c.copts, *c.mod, *fep, c.lopts);
    check(out.status == GM_AIR_OK && out.nir != nullptr, label + ": lower FS",
          out.error_detail);
    return out.status == GM_AIR_OK && out.nir != nullptr;
}

bool compile_pair(const Ctx &c, const char *fs_name, uint32_t samples, bool sample_shading,
                  GmGfxCompiledPipeline &out, const std::string &label, bool expect_ok = true) {
    const AirEntryPointMeta *fep = find_entry(*c.mod, fs_name);
    check(fep != nullptr, label + ": find entry");
    if (!fep) return false;
    GmAirNirOutput fout = lower_air_to_nir(c.copts, *c.mod, *fep, c.lopts);
    check(fout.status == GM_AIR_OK && fout.nir != nullptr, label + ": lower FS",
          fout.error_detail);
    GmAirNirOutput vout = {};
    if (c.vs) vout = lower_air_to_nir(c.copts, *c.mod, *c.vs, c.lopts);
    check(vout.status == GM_AIR_OK && vout.nir != nullptr, label + ": lower VS",
          vout.error_detail);
    bool ok = false;
    if (fout.nir && vout.nir) {
        GmGfxCompileOptions gopts;
        gopts.family = CHIP_GFX1200;
        gopts.raster_sample_count = samples;
        gopts.sample_shading = sample_shading;
        gopts.enable_inline_buffer_sgprs = true;
        gopts.color_formats[0] = GM_COLOR_FMT_RGBA16_FLOAT;
        out = gm_mesa_compile_graphics_gfx12(vout.nir, fout.nir, &c.rad, gopts);
        if (expect_ok) {
            check(out.ok && out.vs.ok && out.fs.ok, label + ": compile GFX12 VS+FS", out.error);
            ok = out.ok && out.vs.ok && out.fs.ok;
        } else {
            const bool closed =
                !out.ok && out.error.find("MSAA arbitrary sample interpolation") != std::string::npos;
            check(closed, label + ": compile fails closed before ACO", out.error);
            ok = closed;
        }
    }
    if (fout.nir) ralloc_free(fout.nir);
    if (vout.nir) ralloc_free(vout.nir);
    return ok;
}

bool compile_mesh_pair(const Ctx &c, const AirModule &mesh_mod, const char *fs_name,
                       uint32_t samples, GmMeshCompiledPipeline &out,
                       const std::string &label, bool expect_ok = true) {
    const AirEntryPointMeta *mep = find_entry(mesh_mod, "mesh_tri_basic");
    const AirEntryPointMeta *fep = find_entry(*c.mod, fs_name);
    check(mep != nullptr, label + ": find mesh entry");
    check(fep != nullptr, label + ": find FS entry");
    if (!mep || !fep) return false;
    GmAirNirOutput mout = lower_air_to_nir(c.copts, mesh_mod, *mep, c.lopts);
    GmAirNirOutput fout = lower_air_to_nir(c.copts, *c.mod, *fep, c.lopts);
    check(mout.status == GM_AIR_OK && mout.nir != nullptr, label + ": lower Mesh",
          mout.error_detail);
    check(fout.status == GM_AIR_OK && fout.nir != nullptr, label + ": lower FS",
          fout.error_detail);
    bool ok = false;
    if (mout.nir && fout.nir) {
        GmMeshCompileOptions mopts;
        mopts.family = CHIP_GFX1200;
        mopts.has_task_shader = true;
        mopts.raster_sample_count = samples;
        mopts.enable_inline_buffer_sgprs = true;
        mopts.color_formats[0] = GM_COLOR_FMT_RGBA16_FLOAT;
        out = gm_mesa_compile_mesh_gfx12(mout.nir, fout.nir, &c.rad, mopts);
        if (expect_ok) {
            check(out.ok && out.mesh.ok && out.fs.ok, label + ": compile paired FS", out.error);
            ok = out.ok && out.mesh.ok && out.fs.ok;
        } else {
            const bool closed =
                !out.ok && !out.fs.ok &&
                out.error.find("MSAA arbitrary sample interpolation") != std::string::npos;
            check(closed, label + ": paired FS fails closed before ACO", out.error);
            ok = closed;
        }
    }
    if (mout.nir) ralloc_free(mout.nir);
    if (fout.nir) ralloc_free(fout.nir);
    return ok;
}

} // namespace

int main(int argc, char **argv) {
    std::string bc_path = "fixtures/air_bary_pull.bc";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--bc") == 0) bc_path = argv[i + 1];
    }

    std::vector<uint8_t> bc;
    check(read_file_bytes(bc_path, bc), "load AIR fixture bitcode", bc_path);
    if (bc.empty()) return 1;

    AirModule mod;
    std::string perr;
    check(parse_air_bitcode(bc.data(), bc.size(), mod, perr), "parse_air_bitcode", perr);
    check(parse_air_metadata(mod, perr), "parse_air_metadata", perr);
    if (!perr.empty() && mod.entries.empty()) return 1;

    Ctx ctx;
    ctx.mod = &mod;
    check(gm_mesa_init_gfx12_target(CHIP_GFX1200, &ctx.rad, &ctx.nir_opts),
          "init GFX12 target");
    ctx.copts.nir_options = &ctx.nir_opts;
    ctx.vs = find_entry(mod, "bary_pull_vs");
    check(ctx.vs != nullptr, "find bary_pull_vs");
    if (!ctx.vs) return 1;

    /* Shader barycentrics: [[barycentric_coord]] perspective + no_perspective. */
    {
        GmGfxCompiledPipeline p = {};
        if (compile_pair(ctx, "bary_persp_fs", 1, false, p, "bary_persp")) {
            check(p.io_link.fs_uses_barycentric_coord &&
                      p.io_link.fs_uses_load_provoking_vtx,
                  "bary_persp: fs_uses_barycentric_coord + load_provoking_vtx");
            check((p.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) != 0 &&
                      (p.io_link.spi_ps_input_ena & S_02865C_LINEAR_CENTER_ENA(1)) == 0,
                  "bary_persp: PERSP_CENTER_ENA set, LINEAR_CENTER_ENA clear");
        }
        p = GmGfxCompiledPipeline{};
        if (compile_pair(ctx, "bary_linear_fs", 1, false, p, "bary_linear")) {
            check(p.io_link.fs_uses_barycentric_coord &&
                      p.io_link.fs_uses_load_provoking_vtx,
                  "bary_linear: fs_uses_barycentric_coord + load_provoking_vtx");
            check((p.io_link.spi_ps_input_ena & S_02865C_LINEAR_CENTER_ENA(1)) != 0 &&
                      (p.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) == 0,
                  "bary_linear: LINEAR_CENTER_ENA set, PERSP_CENTER_ENA clear");
        }
    }

    /* AIR->NIR intrinsic shape checks (before GFX12 bridge lowering). */
    {
        GmAirNirOutput o = {};
        if (lower_fs(ctx, "pull_offset_fs", o, "pull_offset_nir")) {
            IntrinsicScan off = scan_intrinsic(o.nir, nir_intrinsic_load_barycentric_at_offset);
            IntrinsicScan cen = scan_intrinsic(o.nir, nir_intrinsic_load_barycentric_pixel);
            check(off.count > 0 && cen.count == 0 && off.first_src0 &&
                      off.first_src0->num_components == 2 && off.first_src0->bit_size == 32,
                  "pull_offset: emits load_barycentric_at_offset(vec2 f32), not center");
            ralloc_free(o.nir);
        }
    }
    {
        GmAirNirOutput o = {};
        if (lower_fs(ctx, "pull_center_fs", o, "pull_center_nir")) {
            IntrinsicScan cen = scan_intrinsic(o.nir, nir_intrinsic_load_barycentric_pixel);
            IntrinsicScan off = scan_intrinsic(o.nir, nir_intrinsic_load_barycentric_at_offset);
            check(cen.count > 0 && off.count == 0,
                  "pull_center: emits load_barycentric_pixel, not offset");
            ralloc_free(o.nir);
        }
    }
    {
        GmAirNirOutput o = {};
        if (lower_fs(ctx, "pull_centroid_fs", o, "pull_centroid_nir")) {
            IntrinsicScan c = scan_intrinsic(o.nir, nir_intrinsic_load_barycentric_centroid);
            check(c.count > 0, "pull_centroid: emits load_barycentric_centroid");
            ralloc_free(o.nir);
        }
    }
    {
        GmAirNirOutput o = {};
        if (lower_fs(ctx, "pull_sample_id_fs", o, "pull_sample_id_nir")) {
            IntrinsicScan s = scan_intrinsic(o.nir, nir_intrinsic_load_barycentric_at_sample);
            const bool is_sample_id =
                s.first_src0 && nir_def_is_intrinsic(s.first_src0) &&
                nir_def_as_intrinsic(s.first_src0)->intrinsic == nir_intrinsic_load_sample_id;
            check(s.count > 0 && is_sample_id,
                  "pull_sample_id: emits load_barycentric_at_sample(load_sample_id)");
            ralloc_free(o.nir);
        }
    }
    {
        GmAirNirOutput o = {};
        if (lower_fs(ctx, "pull_half_fs", o, "pull_half_nir")) {
            IntrinsicScan li = scan_intrinsic(o.nir, nir_intrinsic_load_interpolated_input);
            check(li.count > 0 && li.first_def && li.first_def->bit_size == 32 &&
                      li.first_def->num_components == 4 && has_alu_op(o.nir, nir_op_f2f16),
                  "pull_half: widen_io_to_32 emits 32-bit v4 load_interpolated_input + f2f16");
            ralloc_free(o.nir);
        }
        Ctx narrow_ctx = ctx;
        narrow_ctx.copts.widen_io_to_32 = false;
        GmAirNirOutput no = {};
        if (lower_fs(narrow_ctx, "pull_half_fs", no, "pull_half_narrow_nir")) {
            IntrinsicScan li = scan_intrinsic(no.nir, nir_intrinsic_load_interpolated_input);
            check(li.count > 0 && li.first_def && li.first_def->bit_size == 16 &&
                      li.first_def->num_components == 4,
                  "pull_half (widen_io_to_32=false): preserves 16-bit v4 load_interpolated_input");
            ralloc_free(no.nir);
        }
    }

    /* Pull-model interpolation: air.interpolate_* on opaque interpolant handles. */
    {
        GmGfxCompiledPipeline p = {};
        if (compile_pair(ctx, "pull_center_fs", 1, false, p, "pull_center")) {
            check(!p.io_link.fs_uses_barycentric_coord &&
                      (p.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) != 0 &&
                      (p.io_link.spi_ps_input_ena & S_02865C_LINEAR_CENTER_ENA(1)) == 0,
                  "pull_center: PERSP_CENTER_ENA only");
        }
        p = GmGfxCompiledPipeline{};
        if (compile_pair(ctx, "pull_linear_fs", 1, false, p, "pull_linear")) {
            check((p.io_link.spi_ps_input_ena & S_02865C_LINEAR_CENTER_ENA(1)) != 0 &&
                      (p.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) == 0,
                  "pull_linear: LINEAR_CENTER_ENA only");
        }
        p = GmGfxCompiledPipeline{};
        if (compile_pair(ctx, "pull_centroid_fs", 4, false, p, "pull_centroid")) {
            check((p.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTROID_ENA(1)) != 0 &&
                      (p.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) == 0,
                  "pull_centroid (MSAA4): PERSP_CENTROID_ENA set");
        }
        p = GmGfxCompiledPipeline{};
        if (compile_pair(ctx, "pull_sample_id_fs", 4, true, p, "pull_sample_id")) {
            check((p.io_link.spi_ps_input_ena & S_02865C_PERSP_SAMPLE_ENA(1)) != 0 &&
                      (p.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) == 0,
                  "pull_sample_id (MSAA4+sample_shading): PERSP_SAMPLE_ENA set");
        }
        p = GmGfxCompiledPipeline{};
        if (compile_pair(ctx, "pull_offset_fs", 1, false, p, "pull_offset")) {
            check((p.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) != 0,
                  "pull_offset: lowers through center barycentrics + derivatives");
        }
        p = GmGfxCompiledPipeline{};
        if (compile_pair(ctx, "pull_half_fs", 1, false, p, "pull_half")) {
            check((p.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) != 0,
                  "pull_half (half4): PERSP_CENTER_ENA set");
            const bool has_f32_interp = p.fs.disasm.find("v_interp_p10_f32") != std::string::npos ||
                                        p.fs.disasm.find("v_interp_p2_f32") != std::string::npos;
            const bool has_f16_interp = p.fs.disasm.find("v_interp_p10_f16") != std::string::npos ||
                                        p.fs.disasm.find("v_interp_p10_rtz_f16") != std::string::npos ||
                                        p.fs.disasm.find("v_interp_p2_f16") != std::string::npos ||
                                        p.fs.disasm.find("v_interp_p2_rtz_f16") != std::string::npos;
            check(has_f32_interp && !has_f16_interp,
                  "pull_half (half4): GFX12 ACO uses 32-bit v_interp_*_f32 (no f16 width mismatch)");
        }
    }

    /* Half-precision interpolated FS inputs (center_no_perspective & center_perspective) must
     * widen symmetrically with VS 32-bit varying exports under widen_io_to_32. */
    {
        const AirEntryPointMeta *hvs = find_entry(mod, "half_interp_vs");
        check(hvs != nullptr, "find half_interp_vs");
        if (hvs) {
            Ctx hctx = ctx;
            hctx.vs = hvs;
            const char *fs_cases[] = {"half_nopersp_fs", "half_persp_fs"};
            for (const char *fs_name : fs_cases) {
                GmAirNirOutput o = {};
                if (lower_fs(hctx, fs_name, o, std::string(fs_name) + "_nir")) {
                    IntrinsicScan li = scan_intrinsic(o.nir, nir_intrinsic_load_interpolated_input);
                    check(li.count > 0 && li.first_def && li.first_def->bit_size == 32 &&
                              has_alu_op(o.nir, nir_op_f2f16),
                          std::string(fs_name) + ": widens load_interpolated_input to 32-bit + f2f16");
                    ralloc_free(o.nir);
                }
                for (int opt_v = 0; opt_v < 2; ++opt_v) {
                    const AirEntryPointMeta *fep = find_entry(mod, fs_name);
                    GmAirNirOutput vout = lower_air_to_nir(hctx.copts, mod, *hvs, hctx.lopts);
                    GmAirNirOutput fout = lower_air_to_nir(hctx.copts, mod, *fep, hctx.lopts);
                    GmGfxCompileOptions gopts;
                    gopts.family = CHIP_GFX1200;
                    gopts.enable_inline_buffer_sgprs = true;
                    gopts.enable_link_opt_varyings = (opt_v == 1);
                    gopts.color_formats[0] = GM_COLOR_FMT_RGBA16_FLOAT;
                    GmGfxCompiledPipeline hp =
                        gm_mesa_compile_graphics_gfx12(vout.nir, fout.nir, &hctx.rad, gopts);
                    ralloc_free(vout.nir);
                    ralloc_free(fout.nir);
                    const std::string tag =
                        std::string(fs_name) + (opt_v ? "_optv1" : "_optv0");
                    check(hp.ok && hp.vs.ok && hp.fs.ok, tag + ": compile GFX12 VS+FS", hp.error);
                    if (hp.ok && hp.fs.ok) {
                        const bool has_f32_interp =
                            hp.fs.disasm.find("v_interp_p10_f32") != std::string::npos;
                        const bool has_f16_interp =
                            hp.fs.disasm.find("v_interp_p10_f16") != std::string::npos ||
                            hp.fs.disasm.find("v_interp_p10_rtz_f16") != std::string::npos ||
                            hp.fs.disasm.find("v_interp_p2_f16") != std::string::npos ||
                            hp.fs.disasm.find("v_interp_p2_rtz_f16") != std::string::npos;
                        check(has_f32_interp && !has_f16_interp,
                              tag + ": GFX12 ACO uses 32-bit v_interp_p10_f32 (no f16 attr read)");
                        check(hp.io_link.num_ps_inputs >= 1u &&
                                  G_028664_OFFSET(hp.io_link.ps_input_map[0]) != 32u &&
                                  G_028664_FLAT_SHADE(hp.io_link.ps_input_map[0]) == 0u,
                              tag + ": valid non-flat SPI_PS_INPUT_CNTL");
                        if (std::strcmp(fs_name, "half_nopersp_fs") == 0) {
                            check((hp.io_link.spi_ps_input_ena & S_02865C_LINEAR_CENTER_ENA(1)) != 0 &&
                                      (hp.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) != 0,
                                  tag + ": LINEAR_CENTER_ENA and PERSP_CENTER_ENA set");
                        } else {
                            check((hp.io_link.spi_ps_input_ena & S_02865C_PERSP_CENTER_ENA(1)) != 0,
                                  tag + ": PERSP_CENTER_ENA set");
                        }
                    }
                }
            }
        }
    }

    /* Fail-closed: runtime select of two interpolant handles is not lowered. */
    {
        const AirEntryPointMeta *fep = find_entry(mod, "pull_select_fs");
        check(fep != nullptr, "find pull_select_fs");
        if (fep) {
            GmAirNirOutput out = lower_air_to_nir(ctx.copts, mod, *fep, ctx.lopts);
            check(out.status == GM_AIR_ERR_UNSUPPORTED_INTRINSIC && out.nir == nullptr &&
                      out.error_detail.find("pull_model") != std::string::npos,
                  "pull_select_fs fails closed", out.error_detail);
        }
    }

    /* Fail-closed: flat-qualified handle and suffix/handle mismatch. */
    {
        const char *neg_names[] = {"pull_flat_fs", "pull_mismatch_fs"};
        const char *neg_errs[] = {"flat interpolant handle", "handle/suffix interp mismatch"};
        for (int i = 0; i < 2; ++i) {
            const AirEntryPointMeta *fep = find_entry(mod, neg_names[i]);
            check(fep != nullptr, std::string("find ") + neg_names[i]);
            if (!fep) continue;
            GmAirNirOutput out = lower_air_to_nir(ctx.copts, mod, *fep, ctx.lopts);
            check(out.status == GM_AIR_ERR_UNSUPPORTED_INTRINSIC && out.nir == nullptr &&
                      out.error_detail.find(neg_errs[i]) != std::string::npos,
                  std::string(neg_names[i]) + " fails closed", out.error_detail);
        }
    }

    /* MSAA arbitrary sample interpolation lowered via standard 2x/4x/8x sample positions. */
    {
        GmGfxCompiledPipeline p = {};
        compile_pair(ctx, "pull_sample_arbitrary_fs", 1, false, p,
                     "pull_sample_arbitrary_msaa1");
        p = GmGfxCompiledPipeline{};
        compile_pair(ctx, "pull_sample_arbitrary_fs", 2, false, p,
                     "pull_sample_arbitrary_msaa2");
        p = GmGfxCompiledPipeline{};
        compile_pair(ctx, "pull_sample_arbitrary_fs", 4, false, p,
                     "pull_sample_arbitrary_msaa4");
        p = GmGfxCompiledPipeline{};
        compile_pair(ctx, "pull_sample_arbitrary_fs", 8, false, p,
                     "pull_sample_arbitrary_msaa8");
        p = GmGfxCompiledPipeline{};
        compile_pair(ctx, "pull_sample_id_fs", 4, false, p,
                     "pull_sample_id_msaa4_no_sample_shading");
    }

    /* Paired-FS path shared into compile_paired_fs_gfx12 (mesh/tess FS path). */
    {
        std::string dir;
        const size_t slash = bc_path.find_last_of('/');
        if (slash != std::string::npos) dir = bc_path.substr(0, slash + 1);
        std::vector<uint8_t> mesh_bc;
        check(read_file_bytes(dir + "air_m4a_mesh_tess_tile.bc", mesh_bc),
              "load mesh fixture bitcode");
        if (!mesh_bc.empty()) {
            AirModule mesh_mod;
            std::string merr;
            check(parse_air_bitcode(mesh_bc.data(), mesh_bc.size(), mesh_mod, merr) &&
                      parse_air_metadata(mesh_mod, merr),
                  "parse mesh fixture metadata", merr);
            if (!mesh_mod.entries.empty()) {
                GmMeshCompiledPipeline mp = {};
                compile_mesh_pair(ctx, mesh_mod, "pull_sample_arbitrary_fs", 4, mp,
                                  "paired_pull_sample_arbitrary_msaa4");
                mp = GmMeshCompiledPipeline{};
                compile_mesh_pair(ctx, mesh_mod, "pull_sample_arbitrary_fs", 8, mp,
                                  "paired_pull_sample_arbitrary_msaa8");
                mp = GmMeshCompiledPipeline{};
                compile_mesh_pair(ctx, mesh_mod, "pull_sample_arbitrary_fs", 1, mp,
                                  "paired_pull_sample_arbitrary_msaa1");
                mp = GmMeshCompiledPipeline{};
                compile_mesh_pair(ctx, mesh_mod, "pull_center_fs", 4, mp,
                                  "paired_pull_center_msaa4");
            }
        }
    }

    /* [[color(n)]] reads the layer being drawn, so the fetch is an array access. */
    {
        GmAirNirOutput fout;
        if (lower_fs(ctx, "fb_fetch_fs", fout, "fb_fetch")) {
            unsigned fetches = 0, arrayed = 0;
            nir_foreach_function_impl (impl, fout.nir) {
                nir_foreach_block (block, impl) {
                    nir_foreach_instr (instr, block) {
                        if (instr->type != nir_instr_type_tex) continue;
                        const nir_tex_instr *tex = nir_instr_as_tex(instr);
                        ++fetches;
                        arrayed += tex->is_array && tex->coord_components == 3;
                    }
                }
            }
            check(fetches == 1 && arrayed == 1, "fb_fetch: one arrayed fetch");
            check(scan_intrinsic(fout.nir, nir_intrinsic_load_layer_id).count == 1,
                  "fb_fetch: the layer comes from the layer id");
            check(fout.meta.fb_fetch_mask == 1u, "fb_fetch: color 0 in the fetch mask");
        }
        if (fout.nir) ralloc_free(fout.nir);
        GmGfxCompiledPipeline p = {};
        if (compile_pair(ctx, "fb_fetch_fs", 1, false, p, "fb_fetch")) {
            check((p.io_link.spi_ps_input_ena & S_02865C_ANCILLARY_ENA(1)) != 0,
                  "fb_fetch: the fragment stage receives the layer (ANCILLARY_ENA)");
        }
    }

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
