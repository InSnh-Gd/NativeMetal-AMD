// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Runs one invocation of a small compute meta shader on the host, so a GPU
// expander can be checked dword for dword against its CPU reference. Covers
// only what nir_builder expanders emit: ALU, local variables, structured
// control flow, global loads/stores and one SSBO.
#ifndef GM_TESTS_NIR_HOST_EVAL_H
#define GM_TESTS_NIR_HOST_EVAL_H

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_constant_expressions.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

namespace gm_test {

struct HostMemory {
    std::map<uint64_t, std::vector<uint8_t>> blocks;
    bool fault = false;
    uint8_t *at(uint64_t va, size_t bytes) {
        auto it = blocks.upper_bound(va);
        if (it != blocks.begin()) {
            --it;
            if (va - it->first + bytes <= it->second.size())
                return it->second.data() + (va - it->first);
        }
        fault = true;
        return nullptr;
    }
    void add(uint64_t va, const void *data, size_t bytes) {
        const auto *p = static_cast<const uint8_t *>(data);
        blocks[va].assign(p, p + bytes);
    }
};

class NirHostEval {
public:
    NirHostEval(nir_shader *nir, HostMemory &mem, const void *ssbo, size_t ssbo_bytes)
        : impl_(nir_shader_get_entrypoint(nir)), mem_(mem),
          ssbo_(static_cast<const uint8_t *>(ssbo)), ssbo_bytes_(ssbo_bytes) {
        nir_index_ssa_defs(impl_);
    }

    std::map<std::pair<unsigned, unsigned>, uint32_t> args;
    uint64_t stage_table_va = 0u; /* where load_ubo reads; its buffer addresses back store_ssbo */
    uint32_t invocation_y = 0u;

    bool run(uint32_t invocation) {
        invocation_ = invocation;
        defs_.assign(impl_->ssa_alloc, Value{});
        derefs_.assign(impl_->ssa_alloc, Deref{});
        vars_.clear();
        ok_ = true;
        prev_ = nullptr;
        list(&impl_->body);
        return ok_ && !mem_.fault;
    }

private:
    using Deref = std::pair<nir_variable *, uint64_t>; /* and the element of an array */
    using Value = std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>;

    uint64_t scalar(const nir_src &src) const {
        const nir_const_value &v = defs_[src.ssa->index][0];
        switch (src.ssa->bit_size) {
        case 1: return v.b;
        case 8: return v.u8;
        case 16: return v.u16;
        case 32: return v.u32;
        default: return v.u64;
        }
    }

    /* Returns true when a break is propagating to the enclosing loop. */
    bool list(struct exec_list *nodes) {
        foreach_list_typed(nir_cf_node, node, node, nodes) {
            if (!ok_ || mem_.fault)
                return true;
            if (node->type == nir_cf_node_block) {
                phis(nir_cf_node_as_block(node));
                nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
                    if (instr->type == nir_instr_type_phi)
                        continue;
                    if (instr->type == nir_instr_type_jump) {
                        prev_ = nir_cf_node_as_block(node);
                        ok_ &= nir_instr_as_jump(instr)->type == nir_jump_break;
                        return true;
                    }
                    exec(instr);
                }
                prev_ = nir_cf_node_as_block(node);
            } else if (node->type == nir_cf_node_if) {
                nir_if *nif = nir_cf_node_as_if(node);
                if (list(scalar(nif->condition) ? &nif->then_list : &nif->else_list))
                    return true;
            } else {
                nir_loop *loop = nir_cf_node_as_loop(node);
                for (uint32_t guard = 0u; !list(&loop->body); ++guard) {
                    if (guard > 100000u) {
                        ok_ = false;
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /* All phis of a block read the values from before any of them is written. */
    void phis(nir_block *block) {
        std::vector<std::pair<unsigned, Value>> next;
        nir_foreach_phi(phi, block) {
            nir_foreach_phi_src(src, phi) {
                if (src->pred == prev_)
                    next.push_back({phi->def.index, defs_[src->src.ssa->index]});
            }
        }
        for (const auto &n : next)
            defs_[n.first] = n.second;
    }

    void load(Value &out, const uint8_t *p, const nir_def &def) {
        for (unsigned c = 0; c < def.num_components && p; ++c) {
            out[c] = nir_const_value{};
            std::memcpy(&out[c], p + c * (def.bit_size / 8), def.bit_size / 8);
        }
    }

    void exec(nir_instr *instr) {
        switch (instr->type) {
        case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            for (unsigned c = 0; c < lc->def.num_components; ++c)
                defs_[lc->def.index][c] = lc->value[c];
            break;
        }
        case nir_instr_type_undef:
            break;
        case nir_instr_type_deref: {
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type == nir_deref_type_var) {
                derefs_[d->def.index] = {d->var, 0u};
            } else if (d->deref_type == nir_deref_type_array) {
                const Deref parent = derefs_[d->parent.ssa->index];
                derefs_[d->def.index] = {parent.first, parent.second * 65536u + scalar(d->arr.index)};
            } else {
                std::printf("  nir_host_eval: no deref type %d\n", d->deref_type);
                ok_ = false;
            }
            break;
        }
        case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const nir_op_info &info = nir_op_infos[alu->op];
            unsigned bit_size = 0;
            if (!nir_alu_type_get_type_size(info.output_type))
                bit_size = alu->def.bit_size;
            Value src[NIR_MAX_VEC_COMPONENTS];
            nir_const_value *srcp[NIR_MAX_VEC_COMPONENTS];
            for (unsigned i = 0; i < info.num_inputs; ++i) {
                if (!bit_size && !nir_alu_type_get_type_size(info.input_types[i]))
                    bit_size = alu->src[i].src.ssa->bit_size;
                for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); ++c)
                    src[i][c] = defs_[alu->src[i].src.ssa->index][alu->src[i].swizzle[c]];
                srcp[i] = src[i].data();
            }
            Value out{};
            uint16_t poison[NIR_MAX_VEC_COMPONENTS] = {};
            nir_eval_const_opcode(alu->op, out.data(), poison, alu->def.num_components,
                                  bit_size ? bit_size : 32, srcp, 0);
            defs_[alu->def.index] = out;
            break;
        }
        case nir_instr_type_intrinsic:
            intrinsic(nir_instr_as_intrinsic(instr));
            break;
        default:
            std::printf("  nir_host_eval: no instruction type %d\n", instr->type);
            ok_ = false;
        }
    }

    void intrinsic(nir_intrinsic_instr *in) {
        Value out{};
        switch (in->intrinsic) {
        case nir_intrinsic_vulkan_resource_index:
            out = defs_[in->src[0].ssa->index];
            break;
        case nir_intrinsic_load_ubo:
            load(out, mem_.at(stage_table_va + scalar(in->src[1]),
                              in->def.num_components * in->def.bit_size / 8u), in->def);
            break;
        case nir_intrinsic_load_num_workgroups:
        case nir_intrinsic_load_workgroup_size:
            out[0].u32 = out[1].u32 = out[2].u32 = 1u;
            break;
        case nir_intrinsic_load_scalar_arg_amd:
        case nir_intrinsic_load_vector_arg_amd: {
            /* Shader arguments the test set, by argument index and component. */
            const unsigned base = nir_intrinsic_base(in);
            for (unsigned c = 0; c < in->def.num_components; ++c) {
                const auto it = args.find({base, c});
                ok_ &= it != args.end();
                out[c] = nir_const_value{};
                out[c].u32 = it != args.end() ? it->second : 0u;
            }
            break;
        }
        case nir_intrinsic_load_global_invocation_id:
            out[0].u32 = invocation_;
            out[1].u32 = invocation_y;
            break;
        case nir_intrinsic_load_ssbo: {
            const uint64_t off = scalar(in->src[1]);
            const size_t bytes = in->def.num_components * in->def.bit_size / 8u;
            if (off + bytes > ssbo_bytes_) {
                ok_ = false;
                return;
            }
            load(out, ssbo_ + off, in->def);
            break;
        }
        case nir_intrinsic_load_global:
            load(out, mem_.at(scalar(in->src[0]), in->def.num_components * in->def.bit_size / 8u),
                 in->def);
            break;
        case nir_intrinsic_global_atomic: {
            uint8_t *p = mem_.at(scalar(in->src[0]), 4u);
            ok_ &= nir_intrinsic_atomic_op(in) == nir_atomic_op_iadd && in->def.bit_size == 32u;
            load(out, p, in->def);
            const uint32_t sum = out[0].u32 + static_cast<uint32_t>(scalar(in->src[1]));
            if (p) std::memcpy(p, &sum, sizeof(sum));
            break;
        }
        case nir_intrinsic_store_ssbo:
        case nir_intrinsic_store_global: {
            const nir_def *v = in->src[0].ssa;
            uint64_t va = 0u;
            if (in->intrinsic == nir_intrinsic_store_global) {
                va = scalar(in->src[1]);
            } else {
                if (const uint8_t *p = mem_.at(stage_table_va + scalar(in->src[1]) * 8u, 8u))
                    std::memcpy(&va, p, sizeof(va));
                va += scalar(in->src[2]);
            }
            const unsigned size = v->bit_size / 8u;
            for (unsigned c = 0; c < v->num_components; ++c) {
                if (!(nir_intrinsic_write_mask(in) & (1u << c)))
                    continue;
                if (uint8_t *p = mem_.at(va + c * size, size))
                    std::memcpy(p, &defs_[v->index][c], size);
            }
            return;
        }
        case nir_intrinsic_load_deref:
            out = vars_[derefs_[in->src[0].ssa->index]];
            break;
        case nir_intrinsic_store_deref:
            vars_[derefs_[in->src[0].ssa->index]] = defs_[in->src[1].ssa->index];
            return;
        default:
            std::printf("  nir_host_eval: no %s\n", nir_intrinsic_infos[in->intrinsic].name);
            ok_ = false;
            return;
        }
        defs_[in->def.index] = out;
    }

    nir_function_impl *impl_;
    HostMemory &mem_;
    const uint8_t *ssbo_;
    size_t ssbo_bytes_;
    nir_block *prev_ = nullptr;
    uint32_t invocation_ = 0u;
    bool ok_ = true;
    std::vector<Value> defs_;
    std::vector<Deref> derefs_;
    std::map<Deref, Value> vars_;
};

} // namespace gm_test

#endif
