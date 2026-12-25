// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Corpus sweep and differential-oracle verification driver for the native
// AIR (.metallib / LLVM bitcode) -> NIR -> Debug nir_validate_shader -> ACO
// GFX1200 / GFX1201 compiler pipeline.

#include "gm_mesa_aco_bridge.h"

#include "gm_air_metadata.h"
#include "gm_air_to_nir.h"
#include "gm_bitcode_reader.h"
#include "gm_mtlb_parser.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

static bool read_file_bytes(const fs::path &path, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs)
        return false;
    ifs.seekg(0, std::ios::end);
    const auto sz = ifs.tellg();
    if (sz <= 0)
        return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

struct StageTableComputeArgs {
    struct ac_shader_args ac = {};
    struct ac_arg stage_table_va = {};
};

static StageTableComputeArgs make_stage_table_args(const struct radeon_info &rad_info) {
    StageTableComputeArgs out;
    ac_add_arg(&out.ac, AC_ARG_SGPR, 2, AC_ARG_CONST_ADDR, &out.stage_table_va);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 3, AC_ARG_VALUE, &out.ac.num_work_groups);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.workgroup_ids[0]);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.workgroup_ids[1]);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.workgroup_ids[2]);
    ac_add_arg(&out.ac, AC_ARG_SGPR, 1, AC_ARG_VALUE, &out.ac.tg_size);
    if (rad_info.compiler_info.local_invocation_ids_packed) {
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_ids_packed);
    } else {
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_x);
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_y);
        ac_add_arg(&out.ac, AC_ARG_VGPR, 1, AC_ARG_VALUE, &out.ac.local_invocation_id_z);
    }
    return out;
}

static unsigned count_cf_loops_in_list(const struct exec_list *list) {
    unsigned loops = 0;
    foreach_list_typed (nir_cf_node, node, node, list) {
        if (node->type == nir_cf_node_loop) {
            ++loops;
            nir_loop *loop = nir_cf_node_as_loop(node);
            loops += count_cf_loops_in_list(&loop->body);
        } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            loops += count_cf_loops_in_list(&nif->then_list);
            loops += count_cf_loops_in_list(&nif->else_list);
        }
    }
    return loops;
}

static unsigned max_loop_depth_in_list(const struct exec_list *list, unsigned depth = 0) {
    unsigned best = depth;
    foreach_list_typed (nir_cf_node, node, node, list) {
        if (node->type == nir_cf_node_loop) {
            nir_loop *loop = nir_cf_node_as_loop(node);
            best = std::max(best, max_loop_depth_in_list(&loop->body, depth + 1));
        } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            best = std::max(best, max_loop_depth_in_list(&nif->then_list, depth));
            best = std::max(best, max_loop_depth_in_list(&nif->else_list, depth));
        }
    }
    return best;
}

static unsigned count_nir_loops(const nir_shader *nir) {
    unsigned loops = 0;
    nir_foreach_function_impl (impl, nir) {
        loops += count_cf_loops_in_list(&impl->body);
    }
    return loops;
}

static unsigned max_nir_loop_depth(const nir_shader *nir) {
    unsigned best = 0;
    nir_foreach_function_impl (impl, nir) {
        best = std::max(best, max_loop_depth_in_list(&impl->body, 0));
    }
    return best;
}

static bool has_cfg_pc_var(const nir_shader *nir) {
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_function_temp_variable (var, impl) {
            if (var->name && std::strstr(var->name, "cfg_pc") != nullptr)
                return true;
        }
    }
    return false;
}

static std::string normalize_reason(const std::string &raw) {
    if (raw.empty())
        return "unknown";
    std::string s = raw;
    for (char &c : s) {
        if (c == '\n' || c == '\r' || c == '\t')
            c = ' ';
    }
    if (s.size() > 96)
        s.resize(96);
    return s;
}

static const char *status_label(gm::air::GmAirStatus st) {
    switch (st) {
    case gm::air::GM_AIR_OK: return "OK";
    case gm::air::GM_AIR_ERR_INVALID_ARGUMENT: return "INVALID_ARG";
    case gm::air::GM_AIR_ERR_MTLB_PARSE: return "MTLB_PARSE";
    case gm::air::GM_AIR_ERR_BITCODE_PARSE: return "BITCODE_PARSE";
    case gm::air::GM_AIR_ERR_METADATA_PARSE: return "METADATA_PARSE";
    case gm::air::GM_AIR_ERR_FUNCTION_NOT_FOUND: return "FN_NOT_FOUND";
    case gm::air::GM_AIR_ERR_UNSUPPORTED_STAGE: return "UNSUPPORTED_STAGE";
    case gm::air::GM_AIR_ERR_UNSUPPORTED_OPCODE: return "UNSUPPORTED_OPCODE";
    case gm::air::GM_AIR_ERR_UNSUPPORTED_INTRINSIC: return "UNSUPPORTED_INTRINSIC";
    case gm::air::GM_AIR_ERR_MISSING_REQUIRED_FC: return "MISSING_FC";
    case gm::air::GM_AIR_ERR_MISSING_LINKED_FUNCTION: return "MISSING_LINKED";
    case gm::air::GM_AIR_ERR_BUDGET_EXCEEDED: return "BUDGET_EXCEEDED";
    case gm::air::GM_AIR_ERR_NIR_LOWERING_FAILED: return "NIR_LOWERING_FAILED";
    case gm::air::GM_AIR_ERR_BACKEND_UNAVAILABLE: return "BACKEND_UNAVAILABLE";
    }
    return "UNKNOWN";
}

struct FunctionRunResult {
    bool compiled = false;
    bool unsupported = false;
    bool crashed = false;
    bool failed = false;
    std::string reason;
    unsigned wave_size = 0;
    uint32_t vgprs = 0;
    uint32_t sgprs = 0;
    uint32_t lds_bytes = 0;
    uint32_t scratch_bytes = 0;
    size_t code_dw = 0;
    unsigned nir_loops = 0;
    unsigned max_loop_depth = 0;
    bool has_cfg_pc = false;
    bool has_wmma_mnemonic = false;
    std::string disasm_snippet;
};

static std::string strip_vis_fn_suffix(const std::string &name) {
    static constexpr const char kSuffix[] = ".MTL_VISIBLE_FN_REF";
    const size_t slen = sizeof(kSuffix) - 1u;
    if (name.size() > slen && name.compare(name.size() - slen, slen, kSuffix) == 0) {
        return name.substr(0, name.size() - slen);
    }
    return name;
}

static std::shared_ptr<gm::air::AirModule> make_synthetic_stub_module(
    const gm::air::AirModule &host_mod,
    const std::string &fn_name,
    uint32_t ret_tid,
    const std::vector<uint32_t> &arg_tids) {
    auto stub = std::make_shared<gm::air::AirModule>();
    stub->types = host_mod.types;
    stub->data_layout = host_mod.data_layout;
    stub->target_triple = host_mod.target_triple;
    stub->values.emplace_back(); // reserve index 0

    gm::air::AirFunction sf;
    sf.name = fn_name;
    sf.is_declaration = false;
    sf.arg_type_ids = arg_tids;
    for (size_t i = 0; i < arg_tids.size(); ++i) {
        const uint32_t vid = static_cast<uint32_t>(stub->values.size());
        gm::air::AirValueRef vr;
        vr.kind = gm::air::ValueKind::Argument;
        vr.index = static_cast<uint32_t>(i);
        vr.type_id = arg_tids[i];
        stub->values.push_back(vr);
        sf.arg_value_ids.push_back(vid);
    }
    gm::air::AirBasicBlock bb;
    gm::air::AirInst ret;
    ret.kind = gm::air::InstKind::Ret;
    const bool is_void = (ret_tid >= stub->types.size() ||
                          stub->types[ret_tid].kind == gm::air::TypeKind::Void);
    if (!is_void) {
        gm::air::AirConstant z;
        z.kind = gm::air::ValueKind::ConstNull;
        z.type_id = ret_tid;
        stub->constants.push_back(z);
        const uint32_t z_vid = static_cast<uint32_t>(stub->values.size());
        gm::air::AirValueRef vr;
        vr.kind = gm::air::ValueKind::ConstNull;
        vr.index = 0u;
        vr.type_id = ret_tid;
        stub->values.push_back(vr);
        ret.operands.push_back(z_vid);
        ret.type_id = ret_tid;
    }
    bb.insts.push_back(ret);
    sf.blocks.push_back(std::move(bb));
    stub->functions.push_back(std::move(sf));
    return stub;
}

static void populate_synthetic_bindings(
    const gm::air::AirModule &mod,
    const gm::air::AirEntryPointMeta &entry,
    gm::air::GmAirLoweringOptions &lopts,
    std::vector<std::shared_ptr<gm::air::AirModule>> &keep_alive) {
    for (const auto &cf : mod.functions) {
        if (!cf.is_declaration) continue;
        const std::string base = strip_vis_fn_suffix(cf.name);
        if (base == cf.name) continue;
        uint32_t ret_tid = 0u;
        if (cf.func_type_id < mod.types.size()) {
            ret_tid = mod.types[cf.func_type_id].elem_type;
        }
        auto stub = make_synthetic_stub_module(mod, base, ret_tid, cf.arg_type_ids);
        keep_alive.push_back(stub);
        gm::air::GmAirLinkedFunctionTarget tgt;
        tgt.module = stub;
        tgt.entry_name = base;
        lopts.linked_functions[base] = tgt;
        lopts.linked_functions[cf.name] = tgt;
    }

    const gm::air::AirFunction *efn = mod.find_function_by_name(entry.func_name);
    if (!efn) return;
    uint32_t vft_ret_tid = 0u;
    bool found_vft_call = false;
    for (const auto &bb : efn->blocks) {
        for (const auto &ins : bb.insts) {
            if (ins.kind == gm::air::InstKind::Call && !mod.lookup_function(ins.callee_val_id)) {
                vft_ret_tid = ins.type_id;
                found_vft_call = true;
                break;
            }
        }
        if (found_vft_call) break;
    }
    for (const auto &arg : entry.inputs) {
        if (arg.kind != gm::air::AirArgKind::VisibleFunctionTable) continue;
        if (lopts.visible_function_tables.count(arg.location_index)) continue;
        const std::string stub_name = "__corpus_synth_vft_loc" + std::to_string(arg.location_index);
        auto stub = make_synthetic_stub_module(mod, stub_name, vft_ret_tid, {});
        keep_alive.push_back(stub);
        gm::air::GmAirLinkedFunctionTarget tgt;
        tgt.module = stub;
        tgt.entry_name = stub_name;
        lopts.visible_function_tables[arg.location_index].push_back(tgt);
    }
}

static FunctionRunResult run_single_function_inproc(
    const gm::air::MtlbFunctionEntry &fn,
    enum radeon_family family,
    const struct radeon_info &rad_info,
    const nir_shader_compiler_options &nir_opts,
    const uint32_t workgroup_size[3],
    bool record_asm,
    bool synth_bindings = false,
    bool pass_local_size_override = false) {
    FunctionRunResult res;
    std::string err;

    gm::air::AirModule mod;
    if (!gm::air::parse_air_bitcode(fn.bitcode_ptr, fn.bitcode_size, mod, err)) {
        res.failed = true;
        res.reason = "BITCODE_PARSE: " + normalize_reason(err);
        return res;
    }
    if (!gm::air::parse_air_metadata(mod, err)) {
        res.failed = true;
        res.reason = "METADATA_PARSE: " + normalize_reason(err);
        return res;
    }

    const gm::air::AirEntryPointMeta *entry = nullptr;
    for (const auto &e : mod.entries) {
        if (e.func_name == fn.name) {
            entry = &e;
            break;
        }
    }
    if (!entry) {
        // Fallback: match the single entry of matching stage if renamed/mangled
        for (const auto &e : mod.entries) {
            if ((fn.type == 2 && e.stage == gm::air::AirStage::Compute) ||
                (fn.type == 0 && e.stage == gm::air::AirStage::Vertex) ||
                (fn.type == 1 && e.stage == gm::air::AirStage::Fragment)) {
                entry = &e;
                break;
            }
        }
    }
    if (!entry) {
        res.unsupported = true;
        res.reason = "NO_ENTRY_METADATA";
        return res;
    }

    gm::air::GmAirCompilerOptions comp_opts;
    comp_opts.nir_options = &nir_opts;
    comp_opts.max_shared_memory_bytes = 65536u;
    comp_opts.default_wave_size = 64u;
    comp_opts.simdgroup_wave_size = 32u;

    gm::air::GmAirLoweringOptions lopts;
    lopts.bindless = true;
    lopts.allow_fp16 = true;
    if (pass_local_size_override && entry->stage == gm::air::AirStage::Compute && workgroup_size[0] > 0) {
        lopts.local_size_override[0] = workgroup_size[0];
        lopts.local_size_override[1] = workgroup_size[1] ? workgroup_size[1] : 1u;
        lopts.local_size_override[2] = workgroup_size[2] ? workgroup_size[2] : 1u;
    }
    // Provide zeroed default values for any required function constants during corpus sweep
    // so function-constant-parameterized framework kernels can still be exercised end-to-end.
    for (const auto &fc : mod.func_constants) {
        if (fc.required) {
            gm::air::GmAirFuncConstBinding b;
            b.index = fc.index;
            b.type = gm::air::gm_air_fc_make_type(gm::air::GM_AIR_FC_UINT32, 1u);
            b.size = 16;
            std::memset(b.data, 0, sizeof(b.data));
            lopts.func_constants[fc.index] = b;
        }
    }

    std::vector<std::shared_ptr<gm::air::AirModule>> synth_mods;
    if (synth_bindings) {
        populate_synthetic_bindings(mod, *entry, lopts, synth_mods);
    }

    gm::air::GmAirNirOutput lowered = gm::air::lower_air_to_nir(comp_opts, mod, *entry, lopts);
    if (lowered.status != gm::air::GM_AIR_OK || !lowered.nir) {
        if (lowered.status == gm::air::GM_AIR_ERR_UNSUPPORTED_STAGE ||
            lowered.status == gm::air::GM_AIR_ERR_UNSUPPORTED_OPCODE ||
            lowered.status == gm::air::GM_AIR_ERR_UNSUPPORTED_INTRINSIC ||
            lowered.status == gm::air::GM_AIR_ERR_MISSING_LINKED_FUNCTION ||
            lowered.status == gm::air::GM_AIR_ERR_MISSING_REQUIRED_FC) {
            res.unsupported = true;
            res.reason = std::string(status_label(lowered.status)) + ": " +
                         normalize_reason(lowered.error_detail);
        } else {
            res.failed = true;
            res.reason = std::string(status_label(lowered.status)) + ": " +
                         normalize_reason(lowered.error_detail);
        }
        return res;
    }

    nir_shader *nir = lowered.nir;
    if (entry->stage == gm::air::AirStage::Compute) {
        if (workgroup_size[0] > 0 && nir->info.workgroup_size[0] == 0) {
            nir->info.workgroup_size[0] = workgroup_size[0];
            nir->info.workgroup_size[1] = workgroup_size[1] ? workgroup_size[1] : 1u;
            nir->info.workgroup_size[2] = workgroup_size[2] ? workgroup_size[2] : 1u;
        }
    }

    gm_mesa_cleanup_air_nir(nir);
    nir_validate_shader(nir, "corpus: post-air-cleanup");

    res.nir_loops = count_nir_loops(nir);
    res.max_loop_depth = max_nir_loop_depth(nir);
    res.has_cfg_pc = has_cfg_pc_var(nir);

    if (entry->stage == gm::air::AirStage::Vertex ||
        entry->stage == gm::air::AirStage::Fragment) {
        res.compiled = true;
        ralloc_free(nir);
        return res;
    }

    StageTableComputeArgs args = make_stage_table_args(rad_info);
    gm_mesa_lower_stage_table_descriptors(nir, &args.ac, args.stage_table_va);
    nir_validate_shader(nir, "corpus: post-stage-table");

    gm_aco_compute_compile_options copts;
    copts.family = family;
    copts.requires_simdgroup_32 = lowered.meta.requires_simdgroup_32;
    copts.record_asm = record_asm;

    gm_aco_compiled_shader compiled =
        gm_mesa_compile_compute_nir(nir, &rad_info, &args.ac, copts);
    ralloc_free(nir);

    if (!compiled.ok) {
        res.failed = true;
        res.reason = "ACO_FAIL: " + normalize_reason(compiled.error);
        return res;
    }

    res.compiled = true;
    res.wave_size = compiled.wave_size;
    res.vgprs = compiled.config.num_vgprs;
    res.sgprs = compiled.config.num_sgprs;
    res.lds_bytes = compiled.config.lds_size;
    res.scratch_bytes = compiled.config.scratch_bytes_per_wave;
    res.code_dw = compiled.code.size();
    if (record_asm) {
        res.has_wmma_mnemonic = (compiled.disasm.find("v_wmma_") != std::string::npos);
        if (compiled.disasm.size() > 256)
            res.disasm_snippet = compiled.disasm.substr(0, 256);
        else
            res.disasm_snippet = compiled.disasm;
    }
    return res;
}

static FunctionRunResult run_single_function_isolated(
    const gm::air::MtlbFunctionEntry &fn,
    enum radeon_family family,
    const struct radeon_info &rad_info,
    const nir_shader_compiler_options &nir_opts,
    const uint32_t workgroup_size[3],
    bool record_asm,
    bool synth_bindings = false,
    bool pass_local_size_override = false) {
    int pipefd[2];
    if (pipe(pipefd) != 0) {
        return run_single_function_inproc(fn, family, rad_info, nir_opts, workgroup_size, record_asm, synth_bindings, pass_local_size_override);
    }
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return run_single_function_inproc(fn, family, rad_info, nir_opts, workgroup_size, record_asm, synth_bindings, pass_local_size_override);
    }
    if (pid == 0) {
        close(pipefd[0]);
        FunctionRunResult r =
            run_single_function_inproc(fn, family, rad_info, nir_opts, workgroup_size, record_asm, synth_bindings, pass_local_size_override);
        // Serialize compact result
        uint32_t flags = (r.compiled ? 1u : 0u) | (r.unsupported ? 2u : 0u) | (r.failed ? 4u : 0u) |
                         (r.has_cfg_pc ? 8u : 0u) | (r.has_wmma_mnemonic ? 16u : 0u);
        uint32_t meta[9] = {
            flags, r.wave_size, r.vgprs, r.sgprs, r.lds_bytes, r.scratch_bytes,
            static_cast<uint32_t>(r.code_dw), r.nir_loops, r.max_loop_depth,
        };
        uint32_t rlen = static_cast<uint32_t>(r.reason.size());
        (void)write(pipefd[1], meta, sizeof(meta));
        (void)write(pipefd[1], &rlen, sizeof(rlen));
        if (rlen > 0)
            (void)write(pipefd[1], r.reason.data(), rlen);
        close(pipefd[1]);
        _exit(0);
    }
    close(pipefd[1]);
    uint32_t meta[9] = {};
    uint32_t rlen = 0;
    ssize_t n1 = read(pipefd[0], meta, sizeof(meta));
    ssize_t n2 = (n1 == static_cast<ssize_t>(sizeof(meta))) ? read(pipefd[0], &rlen, sizeof(rlen)) : 0;
    std::string reason;
    if (n2 == static_cast<ssize_t>(sizeof(rlen)) && rlen > 0 && rlen < 4096) {
        reason.resize(rlen);
        size_t got = 0;
        while (got < rlen) {
            ssize_t k = read(pipefd[0], reason.data() + got, rlen - got);
            if (k <= 0)
                break;
            got += static_cast<size_t>(k);
        }
        reason.resize(got);
    }
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);

    FunctionRunResult res;
    if (WIFSIGNALED(status) || n1 != static_cast<ssize_t>(sizeof(meta))) {
        res.crashed = true;
        int sig = WIFSIGNALED(status) ? WTERMSIG(status) : 0;
        res.reason = "CRASH_SIG_" + std::to_string(sig);
        return res;
    }
    res.compiled = (meta[0] & 1u) != 0;
    res.unsupported = (meta[0] & 2u) != 0;
    res.failed = (meta[0] & 4u) != 0;
    res.has_cfg_pc = (meta[0] & 8u) != 0;
    res.has_wmma_mnemonic = (meta[0] & 16u) != 0;
    res.wave_size = meta[1];
    res.vgprs = meta[2];
    res.sgprs = meta[3];
    res.lds_bytes = meta[4];
    res.scratch_bytes = meta[5];
    res.code_dw = meta[6];
    res.nir_loops = meta[7];
    res.max_loop_depth = meta[8];
    res.reason = std::move(reason);
    return res;
}

static int run_msl_corpus_gate(const fs::path &msl_dir, bool isolate) {
    struct MslCase {
        const char *file;
        const char *fn;
        uint8_t expected_type; // 2=kernel, 0=vertex, 1=fragment
        uint32_t wg[3];
        bool required_pass;
        unsigned expected_wave; // 0 = don't enforce
        bool expect_nested_loop;
        bool check_simdgroup_mm;
    };

    const MslCase cases[] = {
        {"01_vec_add.metallib", "vec_add", 2, {64, 1, 1}, true, 64, false, false},
        {"02_saxpy_const.metallib", "saxpy_const", 2, {64, 1, 1}, true, 64, false, false},
        {"03_loop_gemm_tiled.metallib", "loop_gemm_tiled", 2, {16, 16, 1}, true, 64, true, false},
        {"04_simd_ballot_reduce.metallib", "simd_ballot_reduce", 2, {64, 1, 1}, true, 32, false, false},
        {"05_tex_sample_copy.metallib", "tex_sample_copy", 2, {8, 8, 1}, true, 64, false, false},
        {"06_argbuf_tier1_tier2.metallib", "argbuf_tier1_tier2", 2, {64, 1, 1}, true, 64, false, false},
        {"07_atomic_hist.metallib", "atomic_hist", 2, {64, 1, 1}, true, 64, false, false},
        {"08_simdgroup_mm_f16_bf16.metallib", "simdgroup_mm_f16", 2, {32, 1, 1}, true, 32, false, true},
        {"08_simdgroup_mm_f16_bf16.metallib", "simdgroup_mm_bf16", 2, {32, 1, 1}, true, 32, false, true},
        {"09_basic_vs_fs.metallib", "basic_vs", 0, {1, 1, 1}, true, 0, false, false},
        {"09_basic_vs_fs.metallib", "basic_fs", 1, {1, 1, 1}, true, 0, false, false},
    };

    const std::pair<enum radeon_family, const char *> families[] = {
        {CHIP_GFX1200, "gfx1200"},
        {CHIP_GFX1201, "gfx1201"},
    };

    int failures = 0;
    for (const auto &[fam, fam_name] : families) {
        struct radeon_info rad_info = {};
        nir_shader_compiler_options nir_opts = {};
        if (!gm_mesa_init_gfx12_target(fam, &rad_info, &nir_opts)) {
            std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(%s)\n", fam_name);
            return 1;
        }
        std::printf("\n=== MSL Corpus Gate (%s) ===\n", fam_name);
        std::printf("%-24s %-8s %-6s %4s %5s %5s %6s %7s %7s %5s %5s %s\n",
                    "Function", "Stage", "Status", "Wave", "VGPR", "SGPR", "LDS", "Scratch",
                    "CodeDW", "Loops", "Depth", "Detail");

        for (const auto &c : cases) {
            std::vector<uint8_t> bytes;
            const fs::path p = msl_dir / c.file;
            if (!read_file_bytes(p, bytes)) {
                std::printf("%-24s %-8s %-6s %s\n", c.fn, "?", "FAIL", "missing file");
                if (c.required_pass)
                    ++failures;
                continue;
            }
            gm::air::MtlbArchive arch;
            std::string err;
            if (!gm::air::parse_mtlb(bytes.data(), bytes.size(), true, arch, err)) {
                std::printf("%-24s %-8s %-6s parse_mtlb: %s\n", c.fn, "?", "FAIL", err.c_str());
                if (c.required_pass)
                    ++failures;
                continue;
            }
            const auto *fn = arch.find_function(c.fn);
            if (!fn || !fn->has_bitcode) {
                std::printf("%-24s %-8s %-6s missing fn in MTLB\n", c.fn, "?", "FAIL");
                if (c.required_pass)
                    ++failures;
                continue;
            }
            FunctionRunResult r = isolate
                ? run_single_function_isolated(*fn, fam, rad_info, nir_opts, c.wg, true, false, true)
                : run_single_function_inproc(*fn, fam, rad_info, nir_opts, c.wg, true, false, true);

            const char *stage = (c.expected_type == 2) ? "kernel"
                              : (c.expected_type == 0) ? "vertex"
                                                       : "fragment";
            const char *st = r.compiled ? "PASS" : (r.unsupported ? "UNSUP" : (r.crashed ? "CRASH" : "FAIL"));
            std::string detail = r.reason;
            if (r.compiled && c.check_simdgroup_mm && r.has_wmma_mnemonic)
                detail = "WMMA_EMITTED";
            if (r.compiled && c.expect_nested_loop) {
                detail = std::string("cfg_pc=") + (r.has_cfg_pc ? "YES" : "NO");
            }

            std::printf("%-24s %-8s %-6s %4u %5u %5u %6u %7u %7zu %5u %5u %s\n",
                        c.fn, stage, st, r.wave_size, r.vgprs, r.sgprs, r.lds_bytes,
                        r.scratch_bytes, r.code_dw, r.nir_loops, r.max_loop_depth, detail.c_str());

            if (c.required_pass) {
                if (!r.compiled) {
                    ++failures;
                } else {
                    if (c.expected_wave != 0 && r.wave_size != c.expected_wave) {
                        std::fprintf(stderr, "  MISMATCH %s/%s: wave=%u expected=%u\n",
                                     fam_name, c.fn, r.wave_size, c.expected_wave);
                        ++failures;
                    }
                    if (c.check_simdgroup_mm && !r.has_wmma_mnemonic) {
                        std::fprintf(stderr, "  WMMA_GATE_FAIL %s/%s: missing v_wmma_ mnemonic\n",
                                     fam_name, c.fn);
                        ++failures;
                    }
                    if (c.expect_nested_loop) {
                        if (r.nir_loops < 2 || r.max_loop_depth < 2 || r.has_cfg_pc || r.scratch_bytes != 0) {
                            std::fprintf(stderr,
                                         "  LOOP_GATE_FAIL %s/%s: loops=%u depth=%u cfg_pc=%d scratch=%u\n",
                                         fam_name, c.fn, r.nir_loops, r.max_loop_depth,
                                         r.has_cfg_pc ? 1 : 0, r.scratch_bytes);
                            ++failures;
                        }
                    }
                }
            }
        }
    }
    return failures;
}

static int run_framework_sweep(const fs::path &fw_dir,
                               const std::string &filter,
                               unsigned max_fns_per_file,
                               unsigned shard_idx,
                               unsigned shard_cnt,
                               bool isolate,
                               bool verbose,
                               bool synth_bindings) {
    struct radeon_info rad_info = {};
    nir_shader_compiler_options nir_opts = {};
    if (!gm_mesa_init_gfx12_target(CHIP_GFX1200, &rad_info, &nir_opts)) {
        std::fprintf(stderr, "FAIL: gm_mesa_init_gfx12_target(gfx1200)\n");
        return 1;
    }

    std::vector<fs::path> files;
    if (fs::is_regular_file(fw_dir)) {
        files.push_back(fw_dir);
    } else {
        for (const auto &entry : fs::recursive_directory_iterator(fw_dir)) {
            if (!entry.is_regular_file())
                continue;
            if (entry.path().extension() != ".metallib")
                continue;
            if (!filter.empty() && entry.path().string().find(filter) == std::string::npos)
                continue;
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    size_t files_total = 0;
    size_t files_parsed = 0;
    size_t files_precompiled_bin = 0;
    size_t files_parse_err = 0;
    size_t total_fns = 0;
    size_t total_kernel = 0, kernel_pass = 0, kernel_unsup = 0, kernel_fail = 0, kernel_crash = 0;
    size_t total_vsfs = 0, vsfs_pass = 0, vsfs_unsup = 0, vsfs_fail = 0, vsfs_crash = 0;
    size_t total_other = 0, limited = 0;

    std::map<std::string, size_t> unsup_hist;
    std::map<std::string, size_t> fail_hist;
    std::map<std::string, size_t> crash_hist;

    std::printf("\n=== Framework .metallib Sweep (%zu files) ===\n", files.size());
    for (const auto &path : files) {
        ++files_total;
        std::vector<uint8_t> bytes;
        if (!read_file_bytes(path, bytes)) {
            ++files_parse_err;
            std::fprintf(stderr, "READ_ERR: %s\n", path.string().c_str());
            continue;
        }
        gm::air::MtlbArchive arch;
        std::string err;
        if (!gm::air::parse_mtlb(bytes.data(), bytes.size(), true, arch, err)) {
            if (err.find("precompiled GPU archive only") != std::string::npos) {
                ++files_precompiled_bin;
                std::printf("SKIP_BIN_ARCHIVE %-58s (%s)\n",
                            path.filename().string().c_str(), err.c_str());
                std::fflush(stdout);
                continue;
            }
            ++files_parse_err;
            std::printf("MTLB_PARSE_ERR %s: %s\n", path.filename().string().c_str(), err.c_str());
            continue;
        }
        ++files_parsed;

        size_t f_kern = 0, f_kpass = 0, f_kunsup = 0, f_kfail = 0, f_kcrash = 0;
        size_t f_vsfs = 0, f_vpass = 0, f_vunsup = 0, f_vfail = 0, f_vcrash = 0;
        size_t f_other = 0;
        unsigned processed_in_file = 0;

        size_t entry_idx = 0;
        for (const auto &fn : arch.functions) {
            if (shard_cnt > 1 && (entry_idx++ % shard_cnt) != shard_idx)
                continue;
            ++total_fns;
            if (!fn.has_bitcode || (fn.type != 0 && fn.type != 1 && fn.type != 2)) {
                ++total_other;
                ++f_other;
                continue;
            }
            if (max_fns_per_file > 0 && processed_in_file >= max_fns_per_file) {
                ++limited;
                continue;
            }
            ++processed_in_file;
            if (verbose) {
                std::fprintf(stderr, "[run] %s::%s\n", path.filename().string().c_str(), fn.name.c_str());
                std::fflush(stderr);
            }

            const uint32_t default_wg[3] = {64, 1, 1};
            FunctionRunResult r = isolate
                ? run_single_function_isolated(fn, CHIP_GFX1200, rad_info, nir_opts, default_wg, false, synth_bindings)
                : run_single_function_inproc(fn, CHIP_GFX1200, rad_info, nir_opts, default_wg, false, synth_bindings);

            if (verbose && r.unsupported)
                std::printf("  UNSUP %s %s::%s -> %s\n", fn.type == 2 ? "kernel" : "vs/fs",
                            path.c_str(), fn.name.c_str(), r.reason.c_str());

            if (fn.type == 2) {
                ++total_kernel;
                ++f_kern;
                if (r.compiled) {
                    ++kernel_pass;
                    ++f_kpass;
                } else if (r.unsupported) {
                    ++kernel_unsup;
                    ++f_kunsup;
                    ++unsup_hist[r.reason];
                } else if (r.crashed) {
                    ++kernel_crash;
                    ++f_kcrash;
                    ++crash_hist[r.reason + " (" + path.filename().string() + "::" + fn.name + ")"];
                    if (verbose)
                        std::printf("  CRASH kernel %s::%s -> %s\n",
                                    path.filename().string().c_str(), fn.name.c_str(), r.reason.c_str());
                } else {
                    ++kernel_fail;
                    ++f_kfail;
                    ++fail_hist[r.reason];
                    if (verbose)
                        std::printf("  FAIL  kernel %s::%s -> %s\n",
                                    path.filename().string().c_str(), fn.name.c_str(), r.reason.c_str());
                }
            } else {
                ++total_vsfs;
                ++f_vsfs;
                if (r.compiled) {
                    ++vsfs_pass;
                    ++f_vpass;
                } else if (r.unsupported) {
                    ++vsfs_unsup;
                    ++f_vunsup;
                    ++unsup_hist[r.reason];
                } else if (r.crashed) {
                    ++vsfs_crash;
                    ++f_vcrash;
                    ++crash_hist[r.reason + " (" + path.filename().string() + "::" + fn.name + ")"];
                    if (verbose)
                        std::printf("  CRASH vs/fs  %s::%s -> %s\n",
                                    path.filename().string().c_str(), fn.name.c_str(), r.reason.c_str());
                } else {
                    ++vsfs_fail;
                    ++f_vfail;
                    ++fail_hist[r.reason];
                    if (verbose)
                        std::printf("  FAIL  vs/fs  %s::%s -> %s\n",
                                    path.filename().string().c_str(), fn.name.c_str(), r.reason.c_str());
                }
            }
        }

        // Build concise relative framework label
        std::string label = path.string();
        auto pos = label.find("Frameworks/");
        if (pos != std::string::npos)
            label = label.substr(pos + 11);
        std::printf("FILE %-68s fns=%4zu | K:%4zu (pass=%4zu unsup=%4zu fail=%3zu crash=%2zu) | VF:%3zu (pass=%3zu unsup=%3zu fail=%2zu crash=%2zu) | other=%4zu\n",
                    label.c_str(), arch.functions.size(),
                    f_kern, f_kpass, f_kunsup, f_kfail, f_kcrash,
                    f_vsfs, f_vpass, f_vunsup, f_vfail, f_vcrash, f_other);
        std::fflush(stdout);
    }

    std::printf("\n=== Framework Sweep Totals ===\n");
    std::printf("Files:  total=%zu air_parsed=%zu precompiled_bin_only=%zu parse_err=%zu\n",
                files_total, files_parsed, files_precompiled_bin, files_parse_err);
    std::printf("Funcs:  total=%zu other(non-entry/no-bc)=%zu\n", total_fns, total_other);
    if (limited)
        std::printf("Entries omitted by --max-per-file: %zu\n", limited);
    std::printf("Kernel: total=%zu pass=%zu unsup=%zu fail=%zu crash=%zu\n",
                total_kernel, kernel_pass, kernel_unsup, kernel_fail, kernel_crash);
    std::printf("VS/FS:  total=%zu pass=%zu unsup=%zu fail=%zu crash=%zu\n",
                total_vsfs, vsfs_pass, vsfs_unsup, vsfs_fail, vsfs_crash);

    auto print_hist = [](const char *title, const std::map<std::string, size_t> &m, size_t top_n) {
        if (m.empty())
            return;
        std::vector<std::pair<size_t, std::string>> sorted;
        sorted.reserve(m.size());
        for (const auto &kv : m)
            sorted.emplace_back(kv.second, kv.first);
        std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) {
            if (a.first != b.first)
                return a.first > b.first;
            return a.second < b.second;
        });
        std::printf("\n--- %s (unique=%zu) ---\n", title, sorted.size());
        for (size_t i = 0; i < sorted.size() && i < top_n; ++i) {
            std::printf("  %5zu  %s\n", sorted[i].first, sorted[i].second.c_str());
        }
    };

    print_hist("UNSUPPORTED(reason) Histogram", unsup_hist, 40);
    print_hist("FAIL(reason) Histogram", fail_hist, 40);
    print_hist("CRASH Histogram", crash_hist, 40);

    if (total_kernel == 0 && total_vsfs == 0) {
        std::fprintf(stderr, "No compute, vertex or fragment AIR entries tested\n");
        return 1;
    }
    return files_parse_err || kernel_pass != total_kernel || vsfs_pass != total_vsfs;
}

} // namespace

int main(int argc, char **argv) {
    fs::path msl_dir;
    fs::path fw_dir;
    std::string filter;
    unsigned max_fns_per_file = 0;
    unsigned shard_idx = 0;
    unsigned shard_cnt = 1;
    bool isolate = false;
    bool verbose = false;
    bool synth_bindings = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--msl") == 0 && i + 1 < argc) {
            msl_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--frameworks") == 0 && i + 1 < argc) {
            fw_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else if (std::strcmp(argv[i], "--max-per-file") == 0 && i + 1 < argc) {
            max_fns_per_file = static_cast<unsigned>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--shard") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            const char *sl = std::strchr(s, '/');
            if (sl) {
                shard_idx = static_cast<unsigned>(std::strtoul(s, nullptr, 10));
                shard_cnt = static_cast<unsigned>(std::strtoul(sl + 1, nullptr, 10));
                if (shard_cnt == 0) shard_cnt = 1;
            }
        } else if (std::strcmp(argv[i], "--isolate") == 0) {
            isolate = true;
        } else if (std::strcmp(argv[i], "--verbose") == 0) {
            verbose = true;
        } else if (std::strcmp(argv[i], "--synth-bindings") == 0) {
            synth_bindings = true;
        }
    }

    if (msl_dir.empty() && fw_dir.empty()) {
        std::fprintf(stderr,
                     "Usage: %s [--msl <dir>] [--frameworks <dir>] [--filter <substr>] "
                     "[--max-per-file N] [--isolate] [--verbose]\n",
                     argv[0]);
        return 2;
    }

    glsl_type_singleton_init_or_ref();
    const gm_mesa_abi_snapshot abi = gm_mesa_get_abi_snapshot();
    std::printf("Corpus ABI: build=%s commit=%s hash=0x%016llx debug_val=%d\n",
                GARNET_MESA_BUILD_TYPE, GARNET_MESA_COMMIT,
                static_cast<unsigned long long>(abi.abi_hash),
                abi.debug_validation_enabled ? 1 : 0);

    int rc = 0;
    if (!msl_dir.empty()) {
        if (run_msl_corpus_gate(msl_dir, isolate) != 0)
            rc = 1;
    }
    if (!fw_dir.empty()) {
        if (run_framework_sweep(fw_dir, filter, max_fns_per_file, shard_idx, shard_cnt, isolate, verbose, synth_bindings) != 0)
            rc = 1;
    }

    glsl_type_singleton_decref();
    return rc;
}
