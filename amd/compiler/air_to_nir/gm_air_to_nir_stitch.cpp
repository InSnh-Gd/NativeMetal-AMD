// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "gm_air_to_nir_internal.h"

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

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
        std::vector<AirVal> variable;
        if (bound_args.size() > target_fn.arg_value_ids.size())
            variable.assign(bound_args.begin() + target_fn.arg_value_ids.size(), bound_args.end());
        va_args_.swap(variable);
        ++inline_depth_;
        AirVal sub_ret;
        const bool ok = lower_function(target_fn, sub_vals, false, sub_ret);
        --inline_depth_;
        va_args_.swap(variable);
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
        const std::string mangled_base = extract_itanium_base_name(stripped);
        auto find_in_graph = [&](const std::string &k) {
            return graph.functions.find(k);
        };
        auto git_local = find_in_graph(stripped);
        if (git_local == graph.functions.end() && raw_name != stripped) {
            git_local = find_in_graph(raw_name);
        }
        if (git_local == graph.functions.end() && !mangled_base.empty()) {
            git_local = find_in_graph(mangled_base);
        }
        auto find_defined_fn = [](const AirModule &m, const std::string &sym) -> const AirFunction * {
            if (const AirFunction *exact = m.find_function_by_name(sym);
                exact && !exact->is_declaration) {
                return exact;
            }
            const std::string s = strip_vis_suffix(sym);
            const std::string base = extract_itanium_base_name(s);
            const std::string &want = base.empty() ? s : base;
            for (const auto &cf : m.functions) {
                if (cf.is_declaration) continue;
                if (cf.name == want || extract_itanium_base_name(cf.name) == want) return &cf;
            }
            return nullptr;
        };
        if (git_local != graph.functions.end() && git_local->second.module) {
            out_mod = git_local->second.module.get();
            out_fn = find_defined_fn(*out_mod, git_local->second.entry_name);
            out_fcs = &git_local->second.func_constants;
            return out_fn != nullptr;
        }
        auto lit = opts_.linked_functions.find(raw_name);
        if (lit == opts_.linked_functions.end() && stripped != raw_name) {
            lit = opts_.linked_functions.find(stripped);
        }
        if (lit == opts_.linked_functions.end() && !mangled_base.empty()) {
            lit = opts_.linked_functions.find(mangled_base);
        }
        if (lit != opts_.linked_functions.end()) {
            if (lit->second.module) {
                out_mod = lit->second.module.get();
                out_fn = find_defined_fn(*out_mod, lit->second.entry_name);
                out_fcs = &lit->second.func_constants;
                return out_fn != nullptr;
            }
            if (!lit->second.stitched_symbol.empty()) {
                auto git = opts_.stitched_functions.find(lit->second.stitched_symbol);
                if (git != opts_.stitched_functions.end()) {
                    out_sub_graph = &git->second;
                    return true;
                }
            }
        }
        auto gpit = opts_.linked_function_groups.find(raw_name);
        if (gpit == opts_.linked_function_groups.end() && stripped != raw_name) {
            gpit = opts_.linked_function_groups.find(stripped);
        }
        if (gpit == opts_.linked_function_groups.end() && !mangled_base.empty()) {
            gpit = opts_.linked_function_groups.find(mangled_base);
        }
        if (gpit != opts_.linked_function_groups.end() && gpit->second.size() == 1u &&
            gpit->second[0] != raw_name && gpit->second[0] != stripped) {
            return resolve_stitch_callee(graph, gpit->second[0], out_mod, out_fn, out_fcs, out_sub_graph);
        }
        if (auto git = opts_.stitched_functions.find(stripped); git != opts_.stitched_functions.end()) {
            out_sub_graph = &git->second;
            return true;
        }
        if (cur_mod_) {
            if (const AirFunction *same = find_defined_fn(*cur_mod_, stripped)) {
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

bool AirToNirLowerer::validate_linked_function_groups() {
        auto resolves = [&](const std::string &raw_name) -> bool {
            const std::string stripped = strip_vis_suffix(raw_name);
            const std::string base = extract_itanium_base_name(stripped);
            auto check_key = [&](const std::string &k) -> bool {
                if (k.empty()) return false;
                if (opts_.linked_functions.find(k) != opts_.linked_functions.end()) return true;
                if (opts_.stitched_functions.find(k) != opts_.stitched_functions.end()) return true;
                if (cur_mod_) {
                    const AirFunction *f = cur_mod_->find_function_by_name(k);
                    if (f && !f->is_declaration) return true;
                }
                return false;
            };
            return check_key(raw_name) || check_key(stripped) || check_key(base);
        };
        for (const auto &[gname, members] : opts_.linked_function_groups) {
            if (gname.empty()) {
                return fail(GM_AIR_ERR_INVALID_ARGUMENT,
                            "linked_function_groups contains an empty group name");
            }
            for (const auto &mname : members) {
                if (mname.empty()) {
                    return fail(GM_AIR_ERR_INVALID_ARGUMENT,
                                "linked_function_groups['" + gname + "'] contains an empty function name");
                }
                if (!resolves(mname)) {
                    return fail(GM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                "linked_function_groups['" + gname + "'] missing function: " + mname);
                }
            }
        }
        return true;
    }

GmAirNirOutput AirToNirLowerer::run_standalone_stitch() {
        GmAirNirOutput out;
        if (!validate_linked_function_groups()) {
            out.status = status_;
            out.error_detail = err_;
            return out;
        }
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
            for (const AirArgMeta &in : entry_.inputs)
                b_.shader->info.fs.pixel_interlock_ordered |= in.raster_order_group;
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
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
