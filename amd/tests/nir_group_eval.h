// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// Runs whole threadgroups of a compute shader on the host, all threads in lock step, before
// anything reaches hardware. Covers subgroup and cooperative matrix operations with the Wave32
// register layout: each thread holds 8 elements of a 16x16 matrix. Every memory access is checked
// against the registered blocks; the first access outside them stops the run.
#ifndef GM_TESTS_NIR_GROUP_EVAL_H
#define GM_TESTS_NIR_GROUP_EVAL_H

#include "nir_host_eval.h"

#include "util/bfloat.h"
#include "util/half_float.h"

#include <cmath>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>

namespace gm_test {

class NirGroupEval {
public:
    static constexpr unsigned kWave = 32;

    // `va_table` is what the shader reads from the internal address table; `slot_va` maps buffer
    // indices to addresses for direct buffer access.
    NirGroupEval(nir_shader *nir, HostMemory &mem, std::vector<uint8_t> va_table, std::vector<uint64_t> slot_va)
        : nir_(nir), impl_(nir_shader_get_entrypoint(nir)), mem_(mem), table_(std::move(va_table)),
          slot_va_(std::move(slot_va)) {
        nir_index_ssa_defs(impl_);
        for (unsigned d = 0; d < 3; ++d) size_[d] = nir->info.workgroup_size[d];
        // Vertex and fragment stages run one wave of vertices, or of the pixels of an 8x4 rectangle.
        if (!mesa_shader_stage_uses_workgroup(nir->info.stage)) size_[0] = 8, size_[1] = 4, size_[2] = 1;
        lanes_ = size_[0] * size_[1] * size_[2];
        shared_.assign(65536, 0xcd);
    }

    std::string error;
    size_t global_loads = 0, matrix_loads = 0, matrix_muls = 0;

    std::vector<uint8_t> payload = std::vector<uint8_t>(16384, 0xcd); // object data
    uint32_t mesh_groups[3] = {}, mesh_counts[2] = {};

    // Output `slot` of one thread of a vertex or fragment stage, or of one vertex of a mesh.
    std::array<nir_const_value, 4> output(unsigned slot, unsigned lane) const {
        const auto it = outputs_.find({slot, lane});
        return it == outputs_.end() ? std::array<nir_const_value, 4>{} : it->second;
    }

    bool run(uint32_t gx, uint32_t gy = 0, uint32_t gz = 0) {
        group_[0] = gx;
        group_[1] = gy;
        group_[2] = gz;
        defs_.assign(size_t(impl_->ssa_alloc) * lanes_, Value{});
        derefs_.assign(size_t(impl_->ssa_alloc) * lanes_, Place{});
        pred_.assign(lanes_, nullptr);
        vars_.clear();
        std::fill(shared_.begin(), shared_.end(), 0xcd);
        Mask all(lanes_, 1);
        list(&impl_->body, all, nullptr, nullptr);
        if (error.empty() && mem_.fault) error = "access outside registered memory";
        return error.empty();
    }

private:
    using Value = std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>;
    using Mask = std::vector<uint8_t>;
    struct Place {
        nir_variable *var = nullptr;
        size_t slot = 0;
        uint64_t va = 0;
    };

    static bool any(const Mask &m) {
        for (uint8_t v : m)
            if (v) return true;
        return false;
    }
    bool stopped() {
        if (error.empty() && mem_.fault) error = "access outside registered memory";
        return !error.empty();
    }
    void fail(const std::string &why) {
        if (error.empty()) error = why;
    }
    Value &def(const nir_def *d, unsigned lane) { return defs_[size_t(d->index) * lanes_ + lane]; }
    Place &place(const nir_def *d, unsigned lane) { return derefs_[size_t(d->index) * lanes_ + lane]; }
    static uint64_t get(const nir_const_value &v, unsigned bits) {
        return bits == 1 ? v.b : bits == 8 ? v.u8 : bits == 16 ? v.u16 : bits == 32 ? v.u32 : v.u64;
    }
    static nir_const_value put(uint64_t v, unsigned bits) {
        nir_const_value r{};
        if (bits == 1) r.b = v != 0;
        else if (bits == 8) r.u8 = uint8_t(v);
        else if (bits == 16) r.u16 = uint16_t(v);
        else if (bits == 32) r.u32 = uint32_t(v);
        else r.u64 = v;
        return r;
    }
    uint64_t scalar(const nir_src &src, unsigned lane) { return get(def(src.ssa, lane)[0], src.ssa->bit_size); }

    static size_t slots(const glsl_type *t) {
        if (glsl_type_is_cmat(t)) return 8;
        if (glsl_type_is_array(t)) return size_t(glsl_get_length(t)) * slots(glsl_get_array_element(t));
        if (glsl_type_is_struct_or_ifc(t)) {
            size_t n = 0;
            for (unsigned i = 0; i < glsl_get_length(t); ++i) n += slots(glsl_get_struct_field(t, i));
            return n;
        }
        return glsl_get_components(t);
    }
    nir_const_value *storage(const Place &p, unsigned lane, size_t count) {
        auto &v = vars_[p.var];
        const size_t each = slots(p.var->type);
        if (v.empty()) {
            nir_const_value poison{};
            poison.u64 = 0xcdcdcdcdcdcdcdcdull;
            v.assign(each * lanes_, poison);
        }
        if (p.slot + count > each) {
            fail(std::string("local array overrun: ") + (p.var->name ? p.var->name : "?"));
            return nullptr;
        }
        const unsigned owner = p.var->data.mode == nir_var_mem_shared ? 0 : lane;
        return v.data() + owner * each + p.slot;
    }

    void enter(nir_block *block, const Mask &m) {
        struct Copy { nir_def *d; unsigned lane; Value v; };
        std::vector<Copy> copies;
        nir_foreach_phi(phi, block) {
            nir_foreach_phi_src(src, phi)
                for (unsigned l = 0; l < lanes_; ++l)
                    if (m[l] && pred_[l] == src->pred) copies.push_back({&phi->def, l, def(src->src.ssa, l)});
        }
        for (const Copy &c : copies) def(c.d, c.lane) = c.v;
        for (unsigned l = 0; l < lanes_; ++l)
            if (m[l]) pred_[l] = block;
    }

    // Threads that leave through break or continue drop out of `m` and join that mask.
    void list(struct exec_list *nodes, Mask &m, Mask *breaks, Mask *continues) {
        foreach_list_typed(nir_cf_node, node, node, nodes) {
            if (stopped() || !any(m)) return;
            if (node->type == nir_cf_node_block) {
                nir_block *block = nir_cf_node_as_block(node);
                enter(block, m);
                nir_foreach_instr(instr, block) {
                    if (stopped()) return;
                    if (instr->type == nir_instr_type_jump) {
                        const nir_jump_type type = nir_instr_as_jump(instr)->type;
                        Mask *to = type == nir_jump_break ? breaks : type == nir_jump_continue ? continues : nullptr;
                        if (!to) return fail("jump");
                        for (unsigned l = 0; l < lanes_; ++l) {
                            (*to)[l] |= m[l];
                            m[l] = 0;
                        }
                        return;
                    }
                    exec(instr, m);
                }
            } else if (node->type == nir_cf_node_if) {
                nir_if *nif = nir_cf_node_as_if(node);
                Mask yes = m, no = m;
                for (unsigned l = 0; l < lanes_; ++l) {
                    const bool c = m[l] && scalar(nif->condition, l);
                    yes[l] = c;
                    no[l] = m[l] && !c;
                }
                list(&nif->then_list, yes, breaks, continues);
                list(&nif->else_list, no, breaks, continues);
                for (unsigned l = 0; l < lanes_; ++l) m[l] = yes[l] | no[l];
            } else {
                nir_loop *loop = nir_cf_node_as_loop(node);
                Mask left(lanes_, 0), live = m;
                for (uint32_t guard = 0; any(live); ++guard) {
                    if (stopped()) return;
                    if (guard > 100000u) return fail("endless loop");
                    Mask next(lanes_, 0);
                    list(&loop->body, live, &left, &next);
                    for (unsigned l = 0; l < lanes_; ++l) live[l] |= next[l];
                }
                m = left;
            }
        }
    }

    void exec(nir_instr *instr, const Mask &m) {
        switch (instr->type) {
        case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            for (unsigned l = 0; l < lanes_; ++l)
                for (unsigned c = 0; c < lc->def.num_components; ++c) def(&lc->def, l)[c] = lc->value[c];
            break;
        }
        case nir_instr_type_undef:
        case nir_instr_type_phi:
            break;
        case nir_instr_type_deref: deref(nir_instr_as_deref(instr), m); break;
        case nir_instr_type_alu: alu(nir_instr_as_alu(instr), m); break;
        case nir_instr_type_intrinsic: intrinsic(nir_instr_as_intrinsic(instr), m); break;
        default: fail("instruction type");
        }
    }

    void deref(nir_deref_instr *d, const Mask &m) {
        for (unsigned l = 0; l < lanes_; ++l) {
            if (!m[l]) continue;
            Place p;
            switch (d->deref_type) {
            case nir_deref_type_var: p.var = d->var; break;
            case nir_deref_type_cast: p.va = scalar(d->parent, l); break;
            case nir_deref_type_array:
                p = place(d->parent.ssa, l);
                p.slot += size_t(scalar(d->arr.index, l)) * slots(d->type);
                break;
            case nir_deref_type_struct: {
                p = place(d->parent.ssa, l);
                const glsl_type *t = nir_deref_instr_parent(d)->type;
                for (unsigned i = 0; i < d->strct.index; ++i) p.slot += slots(glsl_get_struct_field(t, i));
                break;
            }
            default: return fail("deref type");
            }
            place(&d->def, l) = p;
        }
    }

    void alu(nir_alu_instr *alu, const Mask &m) {
        const nir_op_info &info = nir_op_infos[alu->op];
        for (unsigned l = 0; l < lanes_; ++l) {
            if (!m[l]) continue;
            unsigned bits = nir_alu_type_get_type_size(info.output_type) ? 0 : alu->def.bit_size;
            Value src[NIR_MAX_VEC_COMPONENTS];
            nir_const_value *srcp[NIR_MAX_VEC_COMPONENTS];
            for (unsigned i = 0; i < info.num_inputs; ++i) {
                if (!bits && !nir_alu_type_get_type_size(info.input_types[i])) bits = alu->src[i].src.ssa->bit_size;
                for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); ++c)
                    src[i][c] = def(alu->src[i].src.ssa, l)[alu->src[i].swizzle[c]];
                srcp[i] = src[i].data();
            }
            Value out{};
            uint16_t poison[NIR_MAX_VEC_COMPONENTS] = {};
            nir_eval_const_opcode(alu->op, out.data(), poison, alu->def.num_components, bits ? bits : 32, srcp,
                                  nir_->info.float_controls_execution_mode);
            def(&alu->def, l) = out;
        }
    }

    static double to_double(const nir_const_value &v, enum glsl_base_type t) {
        switch (t) {
        case GLSL_TYPE_FLOAT: return v.f32;
        case GLSL_TYPE_FLOAT16: return _mesa_half_to_float(v.u16);
        case GLSL_TYPE_BFLOAT16: {
            const uint32_t w = uint32_t(v.u16) << 16;
            float f;
            std::memcpy(&f, &w, 4);
            return f;
        }
        case GLSL_TYPE_FLOAT_E5M2: return _mesa_half_to_float(uint16_t(v.u8 << 8));
        case GLSL_TYPE_INT8: return v.i8;
        case GLSL_TYPE_UINT8: return v.u8;
        case GLSL_TYPE_INT: return v.i32;
        default: return NAN;
        }
    }
    // Position of a thread's element `i` in its 16x16 matrix.
    static void cell(bool a, unsigned lane, unsigned i, unsigned &row, unsigned &col) {
        const unsigned narrow = lane & 15u, wide = (lane >> 4) * 8u + i;
        row = a ? narrow : wide;
        col = a ? wide : narrow;
    }
    bool whole_waves(const Mask &m) {
        for (unsigned w = 0; w < lanes_; w += kWave)
            for (unsigned l = 1; l < kWave; ++l)
                if (m[w + l] != m[w]) {
                    fail("matrix operation without the whole simdgroup");
                    return false;
                }
        return true;
    }
    static const glsl_cmat_description &matrix(const nir_src &src) {
        return *glsl_get_cmat_description(nir_src_as_deref(src)->type);
    }

    uint8_t *matrix_memory(const nir_src &src, uint64_t at, size_t bytes) {
        return nir_deref_mode_is(nir_src_as_deref(src), nir_var_mem_shared) ? shared(at, bytes) : mem_.at(at, bytes);
    }

    void matrix_store(nir_intrinsic_instr *in, const Mask &m) {
        if (!whole_waves(m)) return;
        const glsl_cmat_description &desc = matrix(in->src[1]);
        const unsigned bytes = glsl_base_type_get_bit_size(static_cast<enum glsl_base_type>(desc.element_type)) / 8u;
        for (unsigned l = 0; l < lanes_; ++l) {
            if (!m[l]) continue;
            const uint64_t va = place(in->src[0].ssa, l).va, stride = scalar(in->src[2], l);
            const nir_const_value *from = storage(place(in->src[1].ssa, l), l, 8);
            for (unsigned i = 0; i < 8; ++i) {
                unsigned row, col;
                cell(desc.use == GLSL_CMAT_USE_A, l % kWave, i, row, col);
                if (nir_intrinsic_matrix_layout(in) == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR) std::swap(row, col);
                uint8_t *p = matrix_memory(in->src[0], va + (row * stride + col) * bytes, bytes);
                if (!p || !from) return fail("matrix store outside registered memory");
                std::memcpy(p, &from[i], bytes);
            }
        }
    }

    void matrix_op(nir_intrinsic_instr *in, const Mask &m) {
        if (in->intrinsic == nir_intrinsic_cmat_load || in->intrinsic == nir_intrinsic_cmat_muladd)
            if (!whole_waves(m)) return;
        if (in->intrinsic == nir_intrinsic_cmat_muladd) ++matrix_muls;
        if (in->intrinsic == nir_intrinsic_cmat_load) ++matrix_loads;
        std::vector<std::array<nir_const_value, 8>> result(lanes_);
        for (unsigned l = 0; l < lanes_; ++l) {
            if (!m[l]) continue;
            const unsigned wave = l & ~(kWave - 1u);
            if (in->intrinsic == nir_intrinsic_cmat_extract) {
                const uint64_t i = scalar(in->src[1], l);
                const nir_const_value *p = i < 8 ? storage(place(in->src[0].ssa, l), l, 8) : nullptr;
                if (!p) return fail("matrix element");
                def(&in->def, l)[0] = p[i];
                continue;
            }
            const glsl_cmat_description &desc = matrix(in->src[0]);
            const auto type = static_cast<enum glsl_base_type>(desc.element_type);
            const unsigned bytes = glsl_base_type_get_bit_size(type) / 8u;
            switch (in->intrinsic) {
            case nir_intrinsic_cmat_copy: {
                const nir_const_value *p = storage(place(in->src[1].ssa, l), l, 8);
                if (!p) return fail("matrix copy");
                std::copy(p, p + 8, result[l].begin());
                break;
            }
            case nir_intrinsic_cmat_construct:
                for (auto &e : result[l]) e = def(in->src[1].ssa, l)[0];
                break;
            case nir_intrinsic_cmat_insert: {
                const nir_const_value *p = storage(place(in->src[2].ssa, l), l, 8);
                const uint64_t i = scalar(in->src[3], l);
                if (!p || i >= 8) return fail("matrix element");
                std::copy(p, p + 8, result[l].begin());
                result[l][i] = def(in->src[1].ssa, l)[0];
                break;
            }
            case nir_intrinsic_cmat_load: {
                const uint64_t va = place(in->src[1].ssa, l).va, stride = scalar(in->src[2], l);
                if (va != place(in->src[1].ssa, wave).va || stride != scalar(in->src[2], wave))
                    return fail("matrix load address differs inside a simdgroup");
                if (va & 7u) return fail("matrix load alignment");
                for (unsigned i = 0; i < 8; ++i) {
                    unsigned row, col;
                    cell(desc.use == GLSL_CMAT_USE_A, l - wave, i, row, col);
                    if (nir_intrinsic_matrix_layout(in) == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR) std::swap(row, col);
                    const uint8_t *p = matrix_memory(in->src[1], va + (row * stride + col) * bytes, bytes);
                    if (!p) return fail("matrix load outside registered memory");
                    result[l][i] = nir_const_value{};
                    std::memcpy(&result[l][i], p, bytes);
                }
                break;
            }
            case nir_intrinsic_cmat_muladd: {
                const auto &ad = matrix(in->src[1]), &bd = matrix(in->src[2]), &cd = matrix(in->src[3]);
                if (ad.use != GLSL_CMAT_USE_A || bd.use != GLSL_CMAT_USE_B || cd.use != GLSL_CMAT_USE_ACCUMULATOR)
                    return fail("matrix use");
                const auto at = static_cast<enum glsl_base_type>(ad.element_type);
                const auto bt = static_cast<enum glsl_base_type>(bd.element_type);
                double a[16][16], b[16][16];
                for (unsigned w = 0; w < kWave; ++w) {
                    const nir_const_value *ap = storage(place(in->src[1].ssa, wave + w), wave + w, 8);
                    const nir_const_value *bp = storage(place(in->src[2].ssa, wave + w), wave + w, 8);
                    for (unsigned i = 0; i < 8; ++i) {
                        unsigned row, col;
                        cell(true, w, i, row, col);
                        a[row][col] = to_double(ap[i], at);
                        cell(false, w, i, row, col);
                        b[row][col] = to_double(bp[i], bt);
                    }
                }
                const nir_const_value *cp = storage(place(in->src[3].ssa, l), l, 8);
                for (unsigned i = 0; i < 8; ++i) {
                    unsigned row, col;
                    cell(false, l - wave, i, row, col);
                    double sum = to_double(cp[i], type);
                    for (unsigned k = 0; k < 16; ++k) sum += a[row][k] * b[k][col];
                    result[l][i] = nir_const_value{};
                    if (type == GLSL_TYPE_FLOAT) result[l][i].f32 = float(sum);
                    else if (type == GLSL_TYPE_FLOAT16) result[l][i].u16 = _mesa_float_to_half(float(sum));
                    else if (type == GLSL_TYPE_BFLOAT16) result[l][i].u16 = _mesa_float_to_bfloat16_bits_rte(float(sum));
                    else result[l][i].i32 = int32_t(int64_t(sum));
                }
                break;
            }
            default: return fail("matrix operation");
            }
        }
        if (in->intrinsic == nir_intrinsic_cmat_extract) return;
        for (unsigned l = 0; l < lanes_; ++l) {
            if (!m[l]) continue;
            nir_const_value *p = storage(place(in->src[0].ssa, l), l, 8);
            if (!p) return fail("matrix result");
            std::copy(result[l].begin(), result[l].end(), p);
        }
    }

    void load(Value &out, const uint8_t *p, const nir_def &d) {
        if (!p) return fail(std::string("load outside registered memory"));
        for (unsigned c = 0; c < d.num_components; ++c) {
            out[c] = nir_const_value{};
            std::memcpy(&out[c], p + c * (d.bit_size / 8), d.bit_size / 8);
        }
    }
    uint8_t *shared(uint64_t offset, size_t bytes) {
        return offset + bytes <= shared_.size() ? shared_.data() + offset : nullptr;
    }
    uint8_t *object_data(uint64_t offset, size_t bytes) {
        return offset + bytes <= payload.size() ? payload.data() + offset : nullptr;
    }
    void store(nir_intrinsic_instr *in, unsigned lane, const std::function<uint8_t *(size_t, size_t)> &at) {
        const nir_def *v = in->src[0].ssa;
        const unsigned size = v->bit_size / 8u;
        for (unsigned c = 0; c < v->num_components; ++c) {
            if (!(nir_intrinsic_write_mask(in) & (1u << c))) continue;
            uint8_t *p = at(c * size, size);
            if (!p) return fail("store outside registered memory");
            std::memcpy(p, &def(v, lane)[c], size);
        }
    }

    void intrinsic(nir_intrinsic_instr *in, const Mask &m) {
        switch (in->intrinsic) {
        case nir_intrinsic_barrier: return;
        case nir_intrinsic_cmat_store: return matrix_store(in, m);
        case nir_intrinsic_cmat_copy:
        case nir_intrinsic_cmat_construct:
        case nir_intrinsic_cmat_extract:
        case nir_intrinsic_cmat_insert:
        case nir_intrinsic_cmat_load:
        case nir_intrinsic_cmat_muladd: return matrix_op(in, m);
        default: break;
        }
        std::vector<Value> results(lanes_);
        for (unsigned l = 0; l < lanes_; ++l) {
            if (!m[l]) continue;
            Value &out = results[l];
            const unsigned wave = l & ~(kWave - 1u);
            const uint32_t id[3] = {l % size_[0], l / size_[0] % size_[1], l / (size_[0] * size_[1])};
            switch (in->intrinsic) {
            case nir_intrinsic_vulkan_resource_index: out[0].u32 = uint32_t(scalar(in->src[0], l)); break;
            case nir_intrinsic_load_local_invocation_index: out[0].u32 = l; break;
            case nir_intrinsic_load_subgroup_invocation: out[0].u32 = l - wave; break;
            case nir_intrinsic_load_subgroup_id: out[0].u32 = l / kWave; break;
            case nir_intrinsic_load_subgroup_size: out[0].u32 = kWave; break;
            case nir_intrinsic_load_num_subgroups: out[0].u32 = lanes_ / kWave; break;
            case nir_intrinsic_load_workgroup_id:
                for (unsigned d = 0; d < 3; ++d) out[d].u32 = group_[d];
                break;
            case nir_intrinsic_load_workgroup_size:
                for (unsigned d = 0; d < 3; ++d) out[d].u32 = size_[d];
                break;
            case nir_intrinsic_load_local_invocation_id:
                for (unsigned d = 0; d < 3; ++d) out[d].u32 = id[d];
                break;
            case nir_intrinsic_load_global_invocation_id:
                for (unsigned d = 0; d < 3; ++d) out[d].u32 = group_[d] * size_[d] + id[d];
                break;
            case nir_intrinsic_load_ubo: {
                const uint64_t off = scalar(in->src[1], l), bytes = in->def.num_components * in->def.bit_size / 8u;
                if (scalar(in->src[0], l) != 31u) {
                    load(out, mem_.at(slot(in->src[0], l) + off, bytes), in->def);
                    break;
                }
                if (off + bytes > table_.size()) return fail("address table");
                load(out, table_.data() + off, in->def);
                break;
            }
            case nir_intrinsic_load_ssbo:
                load(out, mem_.at(slot(in->src[0], l) + scalar(in->src[1], l), in->def.num_components * in->def.bit_size / 8u), in->def);
                break;
            case nir_intrinsic_store_ssbo: {
                const uint64_t va = slot(in->src[1], l) + scalar(in->src[2], l);
                store(in, l, [&](size_t off, size_t bytes) { return mem_.at(va + off, bytes); });
                break;
            }
            case nir_intrinsic_load_global: {
                const uint64_t va = scalar(in->src[0], l);
                ++global_loads;
                if (va % (in->def.bit_size / 8u)) return fail("misaligned load");
                load(out, mem_.at(va, in->def.num_components * in->def.bit_size / 8u), in->def);
                break;
            }
            case nir_intrinsic_store_global: {
                const uint64_t va = scalar(in->src[1], l);
                if (va % (in->src[0].ssa->bit_size / 8u)) return fail("misaligned store");
                store(in, l, [&](size_t off, size_t bytes) { return mem_.at(va + off, bytes); });
                break;
            }
            case nir_intrinsic_load_shared:
                load(out, shared(scalar(in->src[0], l) + nir_intrinsic_base(in), in->def.num_components * in->def.bit_size / 8u), in->def);
                break;
            case nir_intrinsic_store_shared: {
                const uint64_t at = scalar(in->src[1], l) + nir_intrinsic_base(in);
                store(in, l, [&](size_t off, size_t bytes) { return shared(at + off, bytes); });
                break;
            }
            case nir_intrinsic_load_deref: {
                const nir_const_value *p = storage(place(in->src[0].ssa, l), l, in->def.num_components);
                if (!p) return;
                for (unsigned c = 0; c < in->def.num_components; ++c) out[c] = p[c];
                break;
            }
            case nir_intrinsic_store_deref: {
                nir_const_value *p = storage(place(in->src[0].ssa, l), l, in->src[1].ssa->num_components);
                if (!p) return;
                for (unsigned c = 0; c < in->src[1].ssa->num_components; ++c)
                    if (nir_intrinsic_write_mask(in) & (1u << c)) p[c] = def(in->src[1].ssa, l)[c];
                break;
            }
            case nir_intrinsic_load_vertex_id: out[0].u32 = l; break;
            case nir_intrinsic_load_frag_coord:
                out[0].f32 = float(id[0]) + 0.5f;
                out[1].f32 = float(id[1]) + 0.5f;
                out[3].f32 = 1.0f;
                break;
            case nir_intrinsic_store_output:
                for (unsigned c = 0; c < in->src[0].ssa->num_components; ++c)
                    outputs_[{nir_intrinsic_io_semantics(in).location, l}][nir_intrinsic_component(in) + c] = def(in->src[0].ssa, l)[c];
                break;
            case nir_intrinsic_store_per_vertex_output:
                for (unsigned c = 0; c < in->src[0].ssa->num_components; ++c)
                    outputs_[{nir_intrinsic_io_semantics(in).location, unsigned(scalar(in->src[1], l))}]
                            [nir_intrinsic_component(in) + c] = def(in->src[0].ssa, l)[c];
                break;
            case nir_intrinsic_store_per_primitive_output: break;
            case nir_intrinsic_set_vertex_and_primitive_count:
                for (unsigned c = 0; c < 2; ++c) mesh_counts[c] = uint32_t(scalar(in->src[c], l));
                break;
            case nir_intrinsic_launch_mesh_workgroups:
                for (unsigned d = 0; d < 3; ++d) mesh_groups[d] = def(in->src[0].ssa, l)[d].u32;
                break;
            case nir_intrinsic_load_task_payload:
                load(out, object_data(scalar(in->src[0], l) + nir_intrinsic_base(in), in->def.num_components * in->def.bit_size / 8u), in->def);
                break;
            case nir_intrinsic_store_task_payload: {
                const uint64_t at = scalar(in->src[1], l) + nir_intrinsic_base(in);
                store(in, l, [&](size_t off, size_t bytes) { return object_data(at + off, bytes); });
                break;
            }
            case nir_intrinsic_global_atomic: {
                const uint64_t va = scalar(in->src[0], l);
                uint8_t *p = va % 4 ? nullptr : mem_.at(va, 4);
                if (!p || in->def.bit_size != 32) return fail("atomic");
                const uint32_t value = uint32_t(scalar(in->src[1], l));
                std::memcpy(&out[0].u32, p, 4);
                const nir_atomic_op op = nir_intrinsic_atomic_op(in);
                if (op != nir_atomic_op_iand && op != nir_atomic_op_ior) return fail("atomic operation");
                const uint32_t next = op == nir_atomic_op_iand ? out[0].u32 & value : out[0].u32 | value;
                std::memcpy(p, &next, 4);
                break;
            }
            case nir_intrinsic_masked_swizzle_amd: {
                const unsigned mask = nir_intrinsic_swizzle_mask(in);
                const unsigned from = ((l % kWave & mask) | (mask >> 5 & 31)) ^ (mask >> 10 & 31);
                if (!m[wave + from]) return fail("swizzle from an inactive thread");
                out[0] = def(in->src[0].ssa, wave + from)[0];
                break;
            }
            case nir_intrinsic_lane_permute_16_amd: {
                const uint64_t select = scalar(in->src[1], l) | scalar(in->src[2], l) << 32;
                const unsigned from = (l % kWave & 16) + (select >> (l % 16 * 4) & 15);
                if (!m[wave + from]) return fail("permute from an inactive thread");
                out[0] = def(in->src[0].ssa, wave + from)[0];
                break;
            }
            case nir_intrinsic_shuffle: {
                const uint64_t from = scalar(in->src[1], l);
                if (from >= kWave || !m[wave + from]) return fail("shuffle from an inactive thread");
                out[0] = def(in->src[0].ssa, wave + from)[0];
                break;
            }
            case nir_intrinsic_reduce: {
                const unsigned cluster = nir_intrinsic_cluster_size(in) ? nir_intrinsic_cluster_size(in) : kWave;
                const nir_op op = static_cast<nir_op>(nir_intrinsic_reduction_op(in));
                const unsigned first = l & ~(cluster - 1u);
                bool started = false;
                for (unsigned o = first; o < first + cluster; ++o) {
                    if (!m[o]) continue;
                    nir_const_value next = def(in->src[0].ssa, o)[0];
                    if (!started) out[0] = next;
                    else {
                        nir_const_value acc = out[0], *srcs[2] = {&acc, &next};
                        uint16_t poison[1] = {};
                        nir_eval_const_opcode(op, out.data(), poison, 1, in->def.bit_size, srcs, 0);
                    }
                    started = true;
                }
                break;
            }
            default: return fail(std::string("intrinsic ") + nir_intrinsic_infos[in->intrinsic].name);
            }
            if (stopped()) return;
        }
        if (!nir_intrinsic_infos[in->intrinsic].has_dest) return;
        for (unsigned l = 0; l < lanes_; ++l)
            if (m[l]) def(&in->def, l) = results[l];
    }
    uint64_t slot(const nir_src &src, unsigned lane) {
        const uint64_t index = scalar(src, lane);
        return index < slot_va_.size() ? slot_va_[index] : 0u;
    }

    nir_shader *nir_;
    nir_function_impl *impl_;
    HostMemory &mem_;
    std::vector<uint8_t> table_;
    std::vector<uint64_t> slot_va_;
    uint32_t size_[3] = {1, 1, 1}, group_[3] = {0, 0, 0};
    unsigned lanes_ = 0;
    std::vector<uint8_t> shared_;
    std::map<std::pair<unsigned, unsigned>, std::array<nir_const_value, 4>> outputs_;
    std::vector<Value> defs_;
    std::vector<Place> derefs_;
    std::vector<nir_block *> pred_;
    std::unordered_map<const nir_variable *, std::vector<nir_const_value>> vars_;
};

} // namespace gm_test

#endif
