// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// GFX12 compiler verification suite for:
//   1. Object (!air.object / MESA_SHADER_TASK) & Mesh (!air.mesh / MESA_SHADER_MESH)
//      including Metal 512-primitive -> GFX12 256-primitive split & limit enforcement
//   2. Post-Tessellation Vertex (MESA_SHADER_TESS_EVAL, triangle & quad patches)
//   3. Metal 3 Tile / Imageblock (!air.tile)
//   4. Class A pure nir_builder GPU ICB Expanders ("icb_expand_compute", "icb_expand_draw")
//   5. FSR 3.1.6 pre-ACO deref-to-Stage-Table adapter (gm_mesa_lower_fsr3_nir_for_gfx12)
//   6. Zero SPIR-V magic (0x07230203 LE/BE) across all serialized NIR blobs

#include "gm_air_metadata.h"
#include "gm_air_to_nir.h"
#include "gm_bitcode_reader.h"
#include "gm_fsr3_slots.h"
#include "gm_mesa_aco_bridge.h"
#include "gm_mesa_gfx_bridge.h"
#include "gm_nir_meta_compute.h"
#include "icb_parity_scenario.h"
#include "gm_air_log.h"
#include "nir_host_eval.h"
#include "amdgfxregs.h"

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

/* The driver's CPU reference expander is held to the same digest. */
void check_icb_draw_expander_parity(const nir_shader_compiler_options &nir_opts) {
    nir_shader *nir = gm_meta_build_icb_expand_draw_nir(&nir_opts);
    if (!nir) {
        check(false, "icb_expand_draw parity: build");
        return;
    }
    uint64_t h = icb_parity::kDigestSeed;
    bool ran = true;
    for (uint32_t it = 0u; ran && it < icb_parity::kIterations; ++it) {
        const icb_parity::Case c = icb_parity::make_case(it);
        gm_test::HostMemory mem;
        const std::vector<uint8_t> ib(c.ib_bytes, 0u), stages(c.stage_bytes, 0u);
        mem.add(icb_parity::kSlotsVA, c.slots.data(), c.slots.size());
        mem.add(icb_parity::kTableVA, c.table.data(), c.table.size());
        mem.add(icb_parity::kRangeVA, c.range.data(), c.range.size());
        mem.add(icb_parity::kStateVA, c.state.data(), c.state.size());
        mem.add(icb_parity::kTemplateVA, c.templates.data(), c.templates.size());
        mem.add(icb_parity::kIbVA, ib.data(), ib.size());
        mem.add(icb_parity::kStagesVA, stages.data(), stages.size());
        gm_test::NirHostEval eval(nir, mem, c.params.data(), c.params.size());
        for (uint32_t k = 0u; ran && k < ((c.invocations + 63u) & ~63u); ++k)
            ran = eval.run(k);
        h = icb_parity::digest(h, mem.at(icb_parity::kIbVA, c.ib_bytes), c.ib_bytes);
        h = icb_parity::digest(h, mem.at(icb_parity::kStagesVA, c.stage_bytes), c.stage_bytes);
    }
    ralloc_free(nir);
    char detail[64];
    std::snprintf(detail, sizeof(detail), "digest 0x%016llx", static_cast<unsigned long long>(h));
    check(ran, "icb_expand_draw parity: host evaluation");
    check(h == icb_parity::kIcbParityDigest, "icb_expand_draw matches the CPU reference digest",
          detail);
}

/* One concurrentDispatchThreads command whose sizes live at an address, expanded for a
 * pipeline that allows `max_threads` threads per threadgroup (0: the device limit).
 * Returns the group counts of the emitted dispatch, or zeros when nothing was emitted. */
bool expand_indirect_sizes(nir_shader *nir, const uint32_t (&sizes)[6], uint32_t max_threads,
                           uint32_t (&groups)[3]) {
    constexpr uint64_t kSlotsVA = 0x100000000ull, kTableVA = 0x110000000ull;
    constexpr uint64_t kSizesVA = 0x120000000ull, kIbVA = 0x130000000ull, kZeroVA = 0x140000000ull;
    uint8_t params[144] = {}, slot[384] = {}, pso[64] = {}, ib[256] = {};
    auto put32 = [](uint8_t *at, uint32_t v) { std::memcpy(at, &v, sizeof(v)); };
    auto put64 = [](uint8_t *at, uint64_t v) { std::memcpy(at, &v, sizeof(v)); };
    put32(params + 0, 0x4E494342u); /* magic */
    put32(params + 4, 1u | 2u | 16u); /* inherit pipeline and buffers, indirect sizes */
    put32(params + 12, 1u);          /* direct length */
    put32(params + 16, 1u);          /* max commands */
    put32(params + 20, 1u);          /* commands per IB */
    put32(params + 24, 1u);          /* pipelines */
    put32(params + 36, 1u);          /* IB chunks */
    put32(params + 40, 56u);
    put32(params + 44, 1u << 6);     /* concurrentDispatchThreads */
    put64(params + 48, kSlotsVA);
    put64(params + 56, kTableVA);
    put64(params + 64, kSizesVA);
    put64(params + 72, kIbVA);
    put64(params + 96, kZeroVA);
    put32(params + 112, 2u);
    put32(params + 116, 16u);
    put32(slot + 0, 2u); /* concurrentDispatchThreads, sizes in the slot left zero */
    put64(pso + 0, 0x200000000ull);
    put32(pso + 24, 64u); /* wave size */
    put32(pso + 28, 4u);  /* user SGPRs */
    put32(pso + 36, 65536u);
    put32(pso + 52, 1u | (max_threads << 16));

    gm_test::HostMemory mem;
    mem.add(kSlotsVA, slot, sizeof(slot));
    mem.add(kTableVA, pso, sizeof(pso));
    mem.add(kSizesVA, sizes, sizeof(sizes));
    mem.add(kIbVA, ib, sizeof(ib));
    gm_test::NirHostEval eval(nir, mem, params, sizeof(params));
    for (uint32_t k = 0u; k < 64u; ++k) {
        if (!eval.run(k)) return false;
    }
    const uint8_t *out = mem.at(kIbVA, 224u);
    groups[0] = groups[1] = groups[2] = 0u;
    for (uint32_t dw = 0u; dw + 4u < 56u; ++dw) {
        uint32_t word = 0u;
        std::memcpy(&word, out + dw * 4u, sizeof(word));
        if ((word & 0xC000FF00u) != 0xC0001500u) continue; /* DISPATCH_DIRECT */
        std::memcpy(groups, out + (dw + 1u) * 4u, sizeof(groups));
        break;
    }
    return true;
}

void check_icb_compute_indirect_sizes(const nir_shader_compiler_options &nir_opts) {
    nir_shader *nir = gm_meta_build_icb_expand_compute_nir(&nir_opts);
    if (!nir) {
        check(false, "icb_expand_compute NIR for indirect sizes");
        return;
    }
    const uint32_t sizes[6] = {100u, 9u, 1u, 16u, 4u, 1u};
    uint32_t groups[3] = {};
    bool ran = expand_indirect_sizes(nir, sizes, 0u, groups);
    check(ran && groups[0] == 7u && groups[1] == 3u && groups[2] == 1u,
          "indirect sizes are read from their address and rounded up to groups");
    ran = expand_indirect_sizes(nir, sizes, 64u, groups);
    check(ran && groups[0] == 7u, "a threadgroup at the pipeline limit dispatches");
    ran = expand_indirect_sizes(nir, sizes, 63u, groups);
    check(ran && groups[0] == 0u && groups[1] == 0u,
          "a threadgroup above the pipeline limit dispatches nothing");
    const uint32_t empty[6] = {100u, 0u, 1u, 16u, 4u, 1u};
    ran = expand_indirect_sizes(nir, empty, 0u, groups);
    check(ran && groups[0] == 0u, "an empty grid dispatches nothing");
    ralloc_free(nir);
}

constexpr bool fsr3_buffer_slots_are_unique() {
    uint32_t used = 0u;
    for (uint32_t binding = 0u; binding < 192u; ++binding) {
        const uint32_t slot = gm_fsr3_buffer_slot(binding);
        if (slot == kGmFsr3InvalidSlot) continue;
        if (slot >= kGmFsr3BufferSlots || (used & (1u << slot))) return false;
        used |= 1u << slot;
    }
    return used == (1u << kGmFsr3BufferSlots) - 1u;
}
static_assert(fsr3_buffer_slots_are_unique(), "FSR3 buffer bindings must not share a Stage Table slot");
static_assert(kGmFsr3BufferSlots == kGmStageTableSlot, "FSR3 buffers must fit below the Stage Table slot");

/* Build a synthetic deref-based compute shader matching FSR 3.1.6 NIR conventions:
 * UBO (binding 128), SSBO (binding 129), workgroup shared mem, SampledImage2D (binding 0),
 * Sampler (binding 192), StorageImage2D (binding 64). */
nir_shader *build_fsr3_style_deref_compute_nir(const nir_shader_compiler_options *nir_opts,
                                               uint32_t ssbo_binding = 129u) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                   "fsr3_deref_smoke");
    b.shader->info.workgroup_size[0] = 8;
    b.shader->info.workgroup_size[1] = 8;
    b.shader->info.workgroup_size[2] = 1;
    b.shader->info.workgroup_size_variable = false;

    /* UBO struct { float4 scale; } at binding 128 -> Stage Table buffer slot 0 */
    struct glsl_struct_field ubo_field = {};
    ubo_field.type = glsl_vec4_type();
    ubo_field.name = "scale";
    ubo_field.offset = 0;
    const struct glsl_type *ubo_type =
        glsl_interface_type(&ubo_field, 1, GLSL_INTERFACE_PACKING_STD140, false, "cbFSR3");
    nir_variable *ubo_var = nir_variable_create(b.shader, nir_var_mem_ubo, ubo_type, "cb0");
    ubo_var->data.descriptor_set = 0;
    ubo_var->data.binding = 128;

    /* SSBO struct { float data[64]; }; 129 -> Stage Table buffer slot 1 */
    const struct glsl_type *ssbo_arr = glsl_array_type(glsl_float_type(), 64, 4);
    struct glsl_struct_field ssbo_field = {};
    ssbo_field.type = ssbo_arr;
    ssbo_field.name = "vals";
    ssbo_field.offset = 0;
    const struct glsl_type *ssbo_type =
        glsl_interface_type(&ssbo_field, 1, GLSL_INTERFACE_PACKING_STD430, false, "rwBuf");
    nir_variable *ssbo_var = nir_variable_create(b.shader, nir_var_mem_ssbo, ssbo_type, "ssbo0");
    ssbo_var->data.descriptor_set = 0;
    ssbo_var->data.binding = ssbo_binding;

    /* Shared array float lds[64] */
    nir_variable *sh_var =
        nir_variable_create(b.shader, nir_var_mem_shared, glsl_array_type(glsl_float_type(), 64, 0), "lds");

    /* Sampled texture2D (binding 0 -> tex slot 32) + sampler (binding 192 -> sampler slot 160) */
    const struct glsl_type *tex2d_type =
        glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT);
    nir_variable *tex_var = nir_variable_create(b.shader, nir_var_uniform, tex2d_type, "r_input_color");
    tex_var->data.descriptor_set = 0;
    tex_var->data.binding = 0;

    nir_variable *samp_var =
        nir_variable_create(b.shader, nir_var_uniform, glsl_bare_sampler_type(), "s_linear");
    samp_var->data.descriptor_set = 0;
    samp_var->data.binding = 192;

    /* Storage image2D (binding 64 -> tex slot 96) */
    const struct glsl_type *img2d_type =
        glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT);
    nir_variable *img_var = nir_variable_create(b.shader, nir_var_image, img2d_type, "rw_output");
    img_var->data.descriptor_set = 0;
    img_var->data.binding = 64;
    img_var->data.image.format = PIPE_FORMAT_R16G16B16A16_FLOAT;

    /* Build deref-based UBO load via vulkan_resource_index + load_vulkan_descriptor (32x2) */
    nir_def *ubo_vri = nir_vulkan_resource_index(
        &b, 1, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 128,
        .desc_type = static_cast<nir_descriptor_type>(6u));
    nir_def *ubo_desc = nir_load_vulkan_descriptor(&b, 2, 32, ubo_vri);
    nir_deref_instr *ubo_deref =
        nir_build_deref_cast(&b, ubo_desc, nir_var_mem_ubo, ubo_type, 0);
    nir_deref_instr *ubo_fld = nir_build_deref_struct(&b, ubo_deref, 0);
    nir_def *scale = nir_load_deref(&b, ubo_fld);

    /* Sample texture2D with separate texture & sampler derefs */
    nir_def *gid = nir_load_global_invocation_id(&b, 32);
    nir_def *lid = nir_load_local_invocation_index(&b);
    nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_trim_vector(&b, gid, 2)), 0.015625f);
    nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
    tex->op = nir_texop_txl;
    tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
    tex->dest_type = nir_type_float32;
    tex->coord_components = 2;
    tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
    tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
    tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &nir_build_deref_var(&b, tex_var)->def);
    tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &nir_build_deref_var(&b, samp_var)->def);
    nir_def_init(&tex->instr, &tex->def, 4, 32);
    nir_builder_instr_insert(&b, &tex->instr);

    /* Round-trip lane 0 through workgroup shared deref */
    nir_deref_instr *sh_arr = nir_build_deref_array(&b, nir_build_deref_var(&b, sh_var), lid);
    nir_store_deref(&b, sh_arr, nir_channel(&b, &tex->def, 0), 1);
    nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
    nir_def *sh_v = nir_load_deref(&b, sh_arr);

    /* Write SSBO via deref + storage image via image_deref_store */
    nir_def *ssbo_vri = nir_vulkan_resource_index(
        &b, 1, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = ssbo_binding,
        .desc_type = static_cast<nir_descriptor_type>(7u));
    nir_def *ssbo_desc = nir_load_vulkan_descriptor(&b, 2, 32, ssbo_vri);
    nir_deref_instr *ssbo_deref =
        nir_build_deref_cast(&b, ssbo_desc, nir_var_mem_ssbo, ssbo_type, 0);
    nir_deref_instr *ssbo_el =
        nir_build_deref_array(&b, nir_build_deref_struct(&b, ssbo_deref, 0), lid);
    nir_store_deref(&b, ssbo_el, sh_v, 1);

    /* The storage image size query reads the descriptor itself. */
    nir_def *img_size = nir_image_deref_size(
        &b, 2, 32, &nir_build_deref_var(&b, img_var)->def, nir_imm_int(&b, 0),
        .image_dim = GLSL_SAMPLER_DIM_2D);
    nir_def *out_col = nir_fmul(&b, nir_fmul(&b, &tex->def, scale),
                                nir_u2f32(&b, nir_channel(&b, img_size, 0)));
    nir_def *coord4 = nir_vec4(&b, nir_channel(&b, gid, 0), nir_channel(&b, gid, 1),
                               nir_imm_int(&b, 0), nir_imm_int(&b, 0));
    nir_image_deref_store(&b, &nir_build_deref_var(&b, img_var)->def, coord4,
                          nir_imm_int(&b, 0), out_col, nir_imm_int(&b, 0));

    return b.shader;
}

/* Post-tessellation vertex functions: patch_control_point<T> and per-patch [[stage_in]]
 * members come from the hull shader, and so do [[instance_id]] and [[base_instance]],
 * for which the tessellator has no register. Every function of the fixture is compiled
 * with its fragment function; the debug build asserts on a register that was never
 * declared. */
unsigned count_intrinsic(nir_shader *s, nir_intrinsic_op op, int location = -1) {
    unsigned n = 0;
    nir_foreach_function_impl (impl, s) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic == op &&
                    (location < 0 ||
                     nir_intrinsic_io_semantics(intr).location == static_cast<unsigned>(location)))
                    ++n;
            }
        }
    }
    return n;
}

/* Runs the lowered kernel on the host: each attribute comes from its buffer at the thread's place
 * in the stage-in region, with the descriptor's format, step, index buffer and stride. */
/* os_log: the records two threads append, with and without space, and the strings behind the keys. */
void check_os_log(const nir_shader_compiler_options &nir_opts) {
    std::vector<uint8_t> bc;
    AirModule mod;
    std::string perr;
    check(read_file_bytes("fixtures/air_os_log.bc", bc) &&
              parse_air_bitcode(bc.data(), bc.size(), mod, perr) && parse_air_metadata(mod, perr),
          "os_log: load fixture", perr);
    const AirEntryPointMeta *ep = find_entry(mod, "log_kernel");
    check(ep != nullptr, "os_log: entry");
    if (!ep) return;
    std::unordered_map<uint64_t, std::string> text;
    for (const std::string &s : air_log_strings(mod)) text[air_log_key(s.data(), s.size())] = s;
    GmAirCompilerOptions copts;
    copts.nir_options = &nir_opts;
    auto out = lower_air_to_nir(copts, mod, *ep, {});
    check(out.status == GM_AIR_OK && out.nir && out.meta.uses_log && out.meta.uses_stage_table,
          "os_log: lower", out.error_detail);
    if (!out.nir) return;

    constexpr uint64_t kTable = 0x100000000ull, kBuf = 0x200000000ull, kLog = 0x300000000ull;
    uint8_t table[1024] = {};
    uint32_t result[2] = {};
    alignas(8) uint8_t log[kGmAirLogHeaderBytes + 1024] = {};
    std::memcpy(table, &kBuf, 8u);
    auto run = [&](uint64_t ring, uint32_t capacity, uint32_t min_level) {
        const uint32_t header[4] = {0u, capacity, 0u, min_level};
        std::memset(log, 0, sizeof(log));
        std::memcpy(log, header, sizeof(header));
        std::memcpy(table + kGmStageTableLogBase, &ring, sizeof(ring));
        gm_test::HostMemory mem;
        mem.add(kTable, table, sizeof(table));
        mem.add(kBuf, result, sizeof(result));
        mem.add(kLog, log, sizeof(log));
        gm_test::NirHostEval eval(out.nir, mem, nullptr, 0u);
        eval.stage_table_va = kTable;
        const bool ok = eval.run(0) && eval.run(1);
        std::memcpy(result, mem.blocks[kBuf].data(), sizeof(result));
        std::memcpy(log, mem.blocks[kLog].data(), sizeof(log));
        return ok;
    };
    auto header = [&](uint32_t offset) {
        uint32_t v = 0;
        std::memcpy(&v, log + offset, 4u);
        return v;
    };
    struct Expected {
        uint32_t level, args;
        uint64_t types;
        const char *format, *subsystem;
        uint64_t slot[4];
    };
    auto f32 = [](float f) { uint32_t u; std::memcpy(&u, &f, 4u); return uint64_t{u}; };
    auto f64 = [](double d) { uint64_t u; std::memcpy(&u, &d, 8u); return u; };
    std::vector<Expected> want;
    for (uint32_t t = 0; t < 2u; ++t) {
        const uint64_t f = f32(float(t));
        want.push_back({3, 1, 0x1, "plain %u", nullptr, {t}});
        want.push_back({4, 3, 0x361, "args %d %f %lu", "com.example.sub",
                        {uint32_t(t - 1u), f64(t * 0.5), uint64_t{t} << 33}});
        want.push_back({1, 4, 0x5555, "vector %v4hlf", "com.example.sub", {f, f, f, f}});
        if (t) want.push_back({5, 2, 0x16, "half %.2f byte %hhu", "com.example.sub", {f64(0.5), 200u}});
    }
    auto records = [&](size_t count, uint32_t min_level) {
        uint32_t at = 0;
        for (const Expected &w : want) {
            if (w.level < min_level || count == 0u) continue;
            --count;
            GmAirLogRecord r;
            uint64_t slot[4] = {};
            std::memcpy(&r, log + kGmAirLogHeaderBytes + at, sizeof(r));
            std::memcpy(slot, log + kGmAirLogHeaderBytes + at + sizeof(r), w.args * 8u);
            const bool named = w.subsystem != nullptr;
            if (r.magic != kGmAirLogMagic || r.bytes != sizeof(r) + w.args * 8u || r.level != w.level ||
                r.arg_count != w.args || r.types != w.types || text[r.format] != w.format ||
                (named ? text[r.subsystem] != w.subsystem || text[r.category] != "cat"
                       : r.subsystem != 0u) ||
                std::memcmp(slot, w.slot, sizeof(slot)) != 0) {
                std::printf("  record '%s': level %u args %u types %llx\n", w.format, r.level, r.arg_count,
                            static_cast<unsigned long long>(r.types));
                return false;
            }
            at += r.bytes;
        }
        return count == 0u;
    };
    check(run(kLog, 1024u, 1u) && records(7u, 1u) && header(kGmAirLogDropped) == 0u && result[1] == 1u,
          "os_log: every record");
    check(run(kLog, 1024u, 4u) && records(3u, 4u), "os_log: minimum level");
    check(run(kLog, 1024u, 0u) && header(kGmAirLogWriteOffset) == 0u, "os_log: level off");
    check(run(kLog, 130u, 1u) && records(2u, 1u) && header(kGmAirLogDropped) == 5u, "os_log: a full buffer drops");
    check(run(0u, 1024u, 1u) && header(kGmAirLogWriteOffset) == 0u, "os_log: no buffer");
    ralloc_free(out.nir);
}

void check_kernel_stage_in(const nir_shader_compiler_options &nir_opts) {
    std::vector<uint8_t> bc;
    AirModule mod;
    std::string perr;
    check(read_file_bytes("fixtures/air_kernel_stage_in.bc", bc) &&
              parse_air_bitcode(bc.data(), bc.size(), mod, perr) && parse_air_metadata(mod, perr),
          "kernel stage_in: load fixture", perr);
    const AirEntryPointMeta *ep = find_entry(mod, "stagein_region");
    check(ep != nullptr, "kernel stage_in: entry");
    if (!ep) return;
    GmAirCompilerOptions copts;
    copts.nir_options = &nir_opts;
    GmAirLoweringOptions lopts;
    GmAirStageInput &in = lopts.stage_input;
    in.attributes = {{1, 0, 4, GM_VTX_FMT_UCHAR3_NORM}, {2, 3, 0, GM_VTX_FMT_SHORT2},
                     {4, 4, 0, GM_VTX_FMT_UINT}};
    in.layouts = {{0, 0, 1, GM_AIR_STAGE_INPUT_GRID_X, true},
                  {3, 4, 1, GM_AIR_STAGE_INPUT_GRID_X_INDEXED, false},
                  {4, 4, 2, GM_AIR_STAGE_INPUT_GRID_Y, false}};
    in.index_buffer_index = 5;

    auto refused = [&](GmAirLoweringOptions bad, const char *what) {
        auto out = lower_air_to_nir(copts, mod, *ep, bad);
        check(out.status == GM_AIR_ERR_INVALID_ARGUMENT, what, out.error_detail);
        if (out.nir) ralloc_free(out.nir);
    };
    GmAirLoweringOptions bad = lopts;
    bad.stage_input.attributes.pop_back();
    refused(bad, "kernel stage_in: a missing attribute is refused");
    bad = lopts;
    bad.stage_input.layouts.erase(bad.stage_input.layouts.begin());
    refused(bad, "kernel stage_in: a missing layout is refused");
    bad = lopts;
    bad.stage_input.attributes[0].format = GM_VTX_FMT_UCHAR3;
    refused(bad, "kernel stage_in: an integer format for a float attribute is refused");

    auto out = lower_air_to_nir(copts, mod, *ep, lopts);
    check(out.status == GM_AIR_OK && out.nir && out.meta.uses_stage_input, "kernel stage_in: lower",
          out.error_detail);
    if (!out.nir) return;

    constexpr uint64_t kTable = 0x100000000ull, kBuf = 0x200000000ull;
    constexpr uint32_t kW = 8u, kH = 4u, kStride = 12u;
    uint8_t table[1024] = {}, colors[kStride * 12] = {};
    int16_t pairs[16 * 2];
    uint16_t indices[10]; /* two short of the last thread */
    uint32_t words[4], result[kW * kH * 3][4] = {};
    for (uint32_t i = 0; i < 12u; ++i)
        for (uint32_t c = 0; c < 3u; ++c) colors[i * kStride + 4u + c] = uint8_t(20u * i + c);
    for (int i = 0; i < 16; ++i) { pairs[2 * i] = int16_t(-3 * i); pairs[2 * i + 1] = int16_t(100 + i); }
    for (uint32_t i = 0; i < 10u; ++i) indices[i] = uint16_t(15u - i);
    for (uint32_t i = 0; i < 4u; ++i) words[i] = 1000u + i;
    gm_test::HostMemory mem;
    auto bind = [&](uint32_t slot, const void *data, uint32_t bytes) {
        const uint64_t va = kBuf + (uint64_t{slot} << 20);
        mem.add(va, data, bytes);
        std::memcpy(table + slot * 8u, &va, 8u);
        std::memcpy(table + kGmStageTableBufferLengthBase + slot * 4u, &bytes, 4u);
    };
    bind(0, colors, sizeof(colors));
    bind(1, result, sizeof(result));
    bind(3, pairs, sizeof(pairs));
    bind(4, words, sizeof(words));
    bind(5, indices, sizeof(indices));
    const uint32_t region[6] = {4u, 1u, 0u, kW, kH, 1u}, grid[3] = {kW, kH, 1u};
    std::memcpy(table + kGmStageTableStageInputOriginBase, region, sizeof(region));
    std::memcpy(table + kGmStageTableStageInputStrideBase, &kStride, 4u);
    std::memcpy(table + kGmStageTableGridSizeBase, grid, sizeof(grid));
    mem.add(kTable, table, sizeof(table));

    gm_test::NirHostEval eval(out.nir, mem, nullptr, 0u);
    eval.stage_table_va = kTable;
    bool ran = true;
    for (uint32_t y = 0; ran && y < kH; ++y) {
        eval.invocation_y = y;
        for (uint32_t x = 0; ran && x < kW; ++x) ran = eval.run(x);
    }
    ralloc_free(out.nir);
    check(ran, "kernel stage_in: host evaluation");
    if (!ran) return;
    std::memcpy(result, mem.at(kBuf + (1ull << 20), sizeof(result)), sizeof(result));
    uint32_t wrong = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint32_t(*r)[4] = result + (y * kW + x) * 3u;
            const uint32_t at = x + 4u, index = at < 10u ? 15u - at : 0u;
            for (uint32_t c = 0; c < 3u; ++c) {
                const double v = at < 12u ? (20u * at + c) / 255.0 * 1000.0 : 0.0;
                wrong += std::abs(double(r[0][c]) - v) > 1.5;
            }
            wrong += r[0][3] != ((y + 1u) / 2u < 4u ? 1000u + (y + 1u) / 2u : 0u);
            wrong += r[1][0] != uint32_t(int32_t(pairs[2 * index])) || r[1][1] != uint32_t(pairs[2 * index + 1]);
            wrong += r[1][2] != 4u || r[1][3] != 1u;
            wrong += r[2][0] != kW || r[2][1] != kH || r[2][2] != 1u || r[2][3] != x;
        }
    }
    check(wrong == 0u, "kernel stage_in: every thread reads its own elements",
          std::to_string(wrong) + " wrong values");
}

void check_tess_stage_in(enum radeon_family fam, const struct radeon_info &rad_info,
                         const nir_shader_compiler_options &nir_opts) {
    std::vector<uint8_t> bc;
    AirModule mod;
    std::string perr;
    check(read_file_bytes("fixtures/air_tess_stage_in.bc", bc) &&
              parse_air_bitcode(bc.data(), bc.size(), mod, perr) && parse_air_metadata(mod, perr),
          "tess stage_in: load fixture", perr);
    const AirEntryPointMeta *fep = find_entry(mod, "fs");
    check(fep != nullptr, "tess stage_in: fragment entry");
    if (!fep) return;
    GmAirCompilerOptions copts;
    copts.nir_options = &nir_opts;

    GmVertexDescriptor vd;
    vd.layouts[0] = {24, false, GM_VERTEX_STEP_PER_PATCH_CONTROL_POINT, 1};
    vd.layouts[1] = {16, false, GM_VERTEX_STEP_PER_PATCH, 1};
    vd.layouts[2] = {16, false, GM_VERTEX_STEP_PER_INSTANCE, 2};
    vd.attributes = {{0, 0, 0, GM_VTX_FMT_FLOAT2}, {2, 0, 8, GM_VTX_FMT_FLOAT4},
                     {1, 1, 0, GM_VTX_FMT_FLOAT4}};

    for (const char *name : {"tri_in", "quad_in", "tri_ref", "quad_ref", "sys_tes"}) {
        const std::string tag = std::string("tess stage_in: ") + name + " ";
        const AirEntryPointMeta *ep = find_entry(mod, name);
        check(ep && ep->is_post_tess_vertex, (tag + "metadata").c_str());
        if (!ep) continue;
        const bool quad = std::string(name).rfind("quad", 0) == 0;
        GmAirLoweringOptions lopts;
        auto out = lower_air_to_nir(copts, mod, *ep, lopts);
        auto fs = lower_air_to_nir(copts, mod, *fep, lopts);
        check(out.status == GM_AIR_OK && out.nir && fs.nir, (tag + "lower").c_str(), out.error_detail);
        if (!out.nir || !fs.nir) continue;
        nir_shader_gather_info(out.nir, nir_shader_get_entrypoint(out.nir));
        const unsigned instance_reads = count_intrinsic(out.nir, nir_intrinsic_load_instance_id) +
                                        count_intrinsic(out.nir, nir_intrinsic_load_base_instance);
        check(instance_reads > 0, (tag + "reads an instance value").c_str());
        {
            nir_shader *raw = nir_shader_clone(nullptr, out.nir);
            GmTessCompileOptions unlowered;
            unlowered.family = fam;
            check(!gm_mesa_compile_tess_eval_gfx12(raw, nullptr, &rad_info, unlowered).ok,
                  (tag + "unlowered instance value is refused").c_str());
            ralloc_free(raw);
        }
        const uint32_t user_pp = out.nir->info.patch_inputs_read;
        const int slot = gm_mesa_lower_tes_instance_id(out.nir);
        check(slot == static_cast<int>(util_last_bit(user_pp)),
              (tag + "instance values take the next patch slot").c_str());
        if (slot < 0) continue;
        check(count_intrinsic(out.nir, nir_intrinsic_load_instance_id) == 0 &&
                  count_intrinsic(out.nir, nir_intrinsic_load_base_instance) == 0 &&
                  count_intrinsic(out.nir, nir_intrinsic_load_input, VARYING_SLOT_PATCH0 + slot) ==
                      instance_reads,
              (tag + "instance values are read from the patch slot").c_str());

        const uint32_t pv = static_cast<uint32_t>(out.nir->info.inputs_read >> VARYING_SLOT_VAR0);
        const bool stage_in = std::string(name).find("_in") != std::string::npos;
        check(stage_in ? (pv == 5u && user_pp == 2u) : (pv == 0u && user_pp == 0u),
              (tag + "attributes read per control point and per patch").c_str());

        const uint32_t cps = quad ? 4u : 3u;
        GmTessCompileOptions topts;
        topts.family = fam;
        topts.patch_control_points = stage_in ? cps : 1u;
        topts.num_tess_patches = gm_tess_patches_per_offchip_block(
            32u, topts.patch_control_points, util_last_bit(pv),
            util_last_bit(out.nir->info.patch_inputs_read), 16384u);
        auto pipe = gm_mesa_compile_tess_eval_gfx12(out.nir, fs.nir, &rad_info, topts);
        check(pipe.ok && pipe.vs.ok && pipe.fs.ok, (tag + "compile with its fragment function").c_str(),
              pipe.error);
        ralloc_free(out.nir);
        ralloc_free(fs.nir);

        for (int variant = 0; variant < 3; ++variant) {
            GmTessCtrlPassthroughOptions h;
            h.patch_type = quad ? 2u : 1u;
            h.control_point_count = topts.patch_control_points;
            h.tcs_num_patches = topts.num_tess_patches;
            h.vertex_descriptor = stage_in ? &vd : nullptr;
            h.per_vertex_mask = pv;
            h.per_patch_mask = user_pp;
            h.control_point_index_bytes = variant == 1 ? 2u : variant == 2 ? 4u : 0u;
            h.has_patch_index_buf = variant == 2;
            h.patch_index_bytes = 4u;
            vd.attributes[2].buffer_index = variant == 2 ? 2u : 1u;
            auto plain = gm_mesa_compile_tess_ctrl_passthrough_gfx12(&rad_info, h);
            h.instance_id_patch_slot = slot;
            auto hs = gm_mesa_compile_tess_ctrl_passthrough_gfx12(&rad_info, h);
            const bool needs_wg_barrier = (32u % h.control_point_count) != 0u;
            check(plain.ok && hs.ok && hs.code != plain.code &&
                      hs.num_user_sgprs == GmTessCtrlUserSgprLayout::kNumUserSgprs &&
                      hs.disasm.find("buffer_store") != std::string::npos &&
                      (!needs_wg_barrier || hs.disasm.find("s_barrier") != std::string::npos),
                  (tag + "compile the hull shader that passes the instance values (with LS->HS barrier when patch crosses waves)").c_str(),
                  hs.error);
            if (stage_in) {
                h.vertex_descriptor = nullptr;
                check(!gm_mesa_compile_tess_ctrl_passthrough_gfx12(&rad_info, h).ok,
                      (tag + "vertex descriptor is required").c_str());
            }
        }
    }

    GmTessCtrlPassthroughOptions bad;
    bad.tcs_num_patches = 1u;
    bad.control_point_count = 3u;
    bad.vertex_descriptor = &vd;
    bad.per_vertex_mask = 1u << 5;
    check(!gm_mesa_compile_tess_ctrl_passthrough_gfx12(&rad_info, bad).ok,
          "tess stage_in: missing attribute is an error");
    bad.per_vertex_mask = 1u << 1; /* attribute 1 steps per patch or per instance */
    check(!gm_mesa_compile_tess_ctrl_passthrough_gfx12(&rad_info, bad).ok,
          "tess stage_in: per-patch layout cannot feed a control point");
}

} // namespace

int main(int argc, char **argv) {
    std::string bc_path = "fixtures/air_m4a_mesh_tess_tile.bc";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--bc") == 0)
            bc_path = argv[i + 1];
    }

    std::vector<uint8_t> bc;
    check(read_file_bytes(bc_path, bc), "load AIR fixture bitcode", bc_path);
    if (bc.empty()) return 1;

    AirModule mod;
    std::string perr;
    check(parse_air_bitcode(bc.data(), bc.size(), mod, perr), "parse_air_bitcode", perr);
    check(parse_air_metadata(mod, perr), "parse_air_metadata", perr);

    const enum radeon_family kFamilies[2] = {CHIP_GFX1200, CHIP_GFX1201};

    for (enum radeon_family fam : kFamilies) {
        const char *ftag = (fam == CHIP_GFX1200) ? "gfx1200" : "gfx1201";
        struct radeon_info rad_info = {};
        nir_shader_compiler_options nir_opts = {};
        check(gm_mesa_init_gfx12_target(fam, &rad_info, &nir_opts),
              (std::string("gm_mesa_init_gfx12_target ") + ftag).c_str());

        GmAirCompilerOptions copts;
        copts.nir_options = &nir_opts;

        /* 1. Object (!air.object -> MESA_SHADER_TASK -> GFX12 ACE compute ISA) */
        {
            const AirEntryPointMeta *ep = find_entry(mod, "obj_cull_launch");
            check(ep && ep->stage == AirStage::Object && ep->object_payload_size == 64u,
                  (std::string("metadata !air.object ") + ftag).c_str());
            if (ep) {
                GmAirLoweringOptions lopts;
                auto nir_out = lower_air_to_nir(copts, mod, *ep, lopts);
                check(nir_out.status == GM_AIR_OK && nir_out.nir &&
                          nir_out.nir->info.stage == MESA_SHADER_TASK,
                      (std::string("lower !air.object to MESA_SHADER_TASK ") + ftag).c_str(),
                      nir_out.error_detail);
                if (nir_out.nir) {
                    nir_validate_shader(nir_out.nir, "test_m4a: task");
                    GmTaskCompileOptions topts;
                    topts.family = fam;
                    auto compiled = gm_mesa_compile_task_gfx12(nir_out.nir, &rad_info, topts);
                    check(compiled.ok && !compiled.code.empty(),
                          (std::string("ACO compile Task shader ") + ftag).c_str(), compiled.error);
                    /* Fail-closed GFX12 64 KiB LDS ceiling guard for Task shaders */
                    nir_out.nir->info.shared_size = 73728u;
                    auto oversize_task = gm_mesa_compile_task_gfx12(nir_out.nir, &rad_info, topts);
                    check(!oversize_task.ok && oversize_task.error.find("65536") != std::string::npos,
                          (std::string("fail-closed Task LDS > 65536 B ") + ftag).c_str(),
                          oversize_task.error);
                    ralloc_free(nir_out.nir);
                }
            }
        }

        /* 2. Mesh (!air.mesh -> MESA_SHADER_MESH + paired FS -> GFX12 NGG MS + PS ISA) */
        {
            const AirEntryPointMeta *mep = find_entry(mod, "mesh_tri_basic");
            const AirEntryPointMeta *fep = find_entry(mod, "mesh_frag_color");
            check(mep && mep->stage == AirStage::Mesh && mep->mesh_max_vertices == 64u &&
                      mep->mesh_max_primitives == 64u && mep->mesh_has_object_stage,
                  (std::string("metadata !air.mesh basic ") + ftag).c_str());
            if (mep && fep) {
                GmAirLoweringOptions lopts;
                auto m_out = lower_air_to_nir(copts, mod, *mep, lopts);
                auto f_out = lower_air_to_nir(copts, mod, *fep, lopts);
                check(m_out.status == GM_AIR_OK && m_out.nir &&
                          m_out.nir->info.stage == MESA_SHADER_MESH &&
                          !m_out.meta.mesh_requires_prim_split,
                      (std::string("lower !air.mesh basic ") + ftag).c_str(), m_out.error_detail);
                if (m_out.nir && f_out.nir) {
                    GmMeshCompileOptions mopts;
                    mopts.family = fam;
                    mopts.has_task_shader = true;
                    auto pipe = gm_mesa_compile_mesh_gfx12(m_out.nir, f_out.nir, &rad_info, mopts);
                    check(pipe.ok && pipe.mesh.ok && pipe.fs.ok && !pipe.mesh.code.empty(),
                          (std::string("ACO compile Mesh+FS pipeline ") + ftag).c_str(), pipe.error);
                }
                if (m_out.nir) ralloc_free(m_out.nir);
                if (f_out.nir) ralloc_free(f_out.nir);
            }
        }

        /* 2a. Paired FS inline_buffer_mask propagation + Mesh signed short widening +
         *     PatchControlPoint element stride/i8 narrowing + imageblock LDS align_mul */
        {
            const AirEntryPointMeta *mep = find_entry(mod, "mesh_signed_short_out");
            const AirEntryPointMeta *fep = find_entry(mod, "frag_inline_buf");
            check(mep && fep, (std::string("metadata mesh_signed_short_out + frag_inline_buf ") + ftag).c_str());
            if (mep && fep) {
                GmAirLoweringOptions lopts;
                auto m_out = lower_air_to_nir(copts, mod, *mep, lopts);
                auto f_out = lower_air_to_nir(copts, mod, *fep, lopts);
                check(m_out.status == GM_AIR_OK && m_out.nir && f_out.status == GM_AIR_OK && f_out.nir,
                      (std::string("lower mesh_signed_short_out + frag_inline_buf ") + ftag).c_str(),
                      m_out.error_detail + f_out.error_detail);
                if (m_out.nir && f_out.nir) {
                    unsigned i2i32_cnt = 0u, signed_store_cnt = 0u;
                    nir_foreach_function_impl (impl, m_out.nir) {
                        nir_foreach_block (blk, impl) {
                            nir_foreach_instr (ins, blk) {
                                if (ins->type == nir_instr_type_alu &&
                                    nir_instr_as_alu(ins)->op == nir_op_i2i32) {
                                    ++i2i32_cnt;
                                } else if (ins->type == nir_instr_type_intrinsic) {
                                    const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                                    if (intr->intrinsic == nir_intrinsic_store_per_vertex_output &&
                                        nir_intrinsic_src_type(intr) == nir_type_int32) {
                                        ++signed_store_cnt;
                                    }
                                }
                            }
                        }
                    }
                    check(i2i32_cnt >= 1u && signed_store_cnt >= 1u,
                          (std::string("mesh signed short2 widens via i2i32 / nir_type_int32 ") + ftag).c_str());
                    GmMeshCompileOptions mopts;
                    mopts.family = fam;
                    auto pipe = gm_mesa_compile_mesh_gfx12(m_out.nir, f_out.nir, &rad_info, mopts);
                    check(pipe.ok && pipe.mesh.ok && pipe.fs.ok && pipe.fs.inline_buffer_mask != 0u,
                          (std::string("Mesh paired FS propagates inline_buffer_mask ") + ftag).c_str(),
                          pipe.error);
                }
                if (m_out.nir) ralloc_free(m_out.nir);
                if (f_out.nir) ralloc_free(f_out.nir);
            }

            const AirEntryPointMeta *tep = find_entry(mod, "post_tess_stride_i8_cp");
            check(tep != nullptr, (std::string("metadata post_tess_stride_i8_cp ") + ftag).c_str());
            if (tep) {
                GmAirLoweringOptions lopts;
                auto t_out = lower_air_to_nir(copts, mod, *tep, lopts);
                check(t_out.status == GM_AIR_OK && t_out.nir,
                      (std::string("lower post_tess_stride_i8_cp ") + ftag).c_str(), t_out.error_detail);
                if (t_out.nir) {
                    unsigned ushr3_cnt = 0u, u2u8_cnt = 0u;
                    nir_foreach_function_impl (impl, t_out.nir) {
                        nir_foreach_block (blk, impl) {
                            nir_foreach_instr (ins, blk) {
                                if (ins->type == nir_instr_type_alu) {
                                    const nir_alu_instr *alu = nir_instr_as_alu(ins);
                                    if (alu->op == nir_op_ushr && nir_src_is_const(alu->src[1].src) &&
                                        nir_src_as_uint(alu->src[1].src) == 3u)
                                        ++ushr3_cnt;
                                    if (alu->op == nir_op_u2u8)
                                        ++u2u8_cnt;
                                }
                            }
                        }
                    }
                    check(ushr3_cnt >= 1u && u2u8_cnt >= 1u,
                          (std::string("PatchControlPoint uses element stride (8B->ushr 3) and i8 narrowing ") + ftag).c_str());
                    ralloc_free(t_out.nir);
                }
            }

            const AirEntryPointMeta *ibep = find_entry(mod, "tile_imageblock_align_edge");
            check(ibep != nullptr, (std::string("metadata tile_imageblock_align_edge ") + ftag).c_str());
            if (ibep) {
                GmAirLoweringOptions lopts;
                auto ib_out = lower_air_to_nir(copts, mod, *ibep, lopts);
                check(ib_out.status == GM_AIR_OK && ib_out.nir,
                      (std::string("lower tile_imageblock_align_edge ") + ftag).c_str(), ib_out.error_detail);
                if (ib_out.nir) {
                    unsigned load_shared_cnt = 0u, bad_align_cnt = 0u;
                    nir_foreach_function_impl (impl, ib_out.nir) {
                        nir_foreach_block (blk, impl) {
                            nir_foreach_instr (ins, blk) {
                                if (ins->type == nir_instr_type_intrinsic) {
                                    const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                                    if (intr->intrinsic == nir_intrinsic_load_shared) {
                                        ++load_shared_cnt;
                                        if (nir_intrinsic_align_mul(intr) > 1u)
                                            ++bad_align_cnt;
                                    }
                                }
                            }
                        }
                    }
                    check(load_shared_cnt == 2u && bad_align_cnt == 0u,
                          (std::string("imageblock i8/dynamic-offset LDS loads keep align_mul==1 ") + ftag).c_str());
                    ralloc_free(ib_out.nir);
                }
            }
        }

        /* 2b. Per-primitive attributes and builtin mesh outputs, as Apple's compiler emits them */
        static const char *const kMeshPairs[][2] = {{"mesh_per_prim", "frag_per_prim"},
                                                    {"mesh_builtins", "frag_builtins"}};
        for (const auto &names : kMeshPairs) {
            const bool builtins = std::string(names[0]) == "mesh_builtins";
            const std::string tag = std::string(names[0]) + " " + ftag;
            const AirEntryPointMeta *mep = find_entry(mod, names[0]);
            const AirEntryPointMeta *fep = find_entry(mod, names[1]);
            check(mep && fep, ("metadata " + tag).c_str());
            if (!mep || !fep) continue;
            GmAirLoweringOptions lopts;
            auto m_out = lower_air_to_nir(copts, mod, *mep, lopts);
            auto f_out = lower_air_to_nir(copts, mod, *fep, lopts);
            check(m_out.nir && f_out.nir, ("lower " + tag).c_str(), m_out.error_detail + f_out.error_detail);
            if (m_out.nir && f_out.nir) {
                check(link_fragment_inputs_by_name(m_out.meta, f_out), ("link " + tag).c_str());
                GmMeshCompileOptions mopts;
                mopts.family = fam;
                auto pipe = gm_mesa_compile_mesh_gfx12(m_out.nir, f_out.nir, &rad_info, mopts);
                check(pipe.ok, ("compile " + tag).c_str(), pipe.error);
                const auto &io = pipe.io_link;
                uint32_t prim_inputs = 0;
                for (uint32_t i = 0; i < io.num_ps_inputs; ++i) {
                    if (!G_028664_PRIM_ATTR(io.ps_input_map[i])) continue;
                    ++prim_inputs;
                    /* Slot 0 always belongs to a vertex attribute. */
                    check(G_028664_OFFSET(io.ps_input_map[i]) >= 1u &&
                              G_028664_OFFSET(io.ps_input_map[i]) < io.vs_out_count,
                          ("per-primitive attribute offset " + tag).c_str());
                }
                /* The linker may pack both flat values of the builtin pair into one attribute. */
                check(prim_inputs == 1u && G_00B0C4_PRIM_EXPORT_COUNT(io.spi_vs_out_config) == 1u &&
                          G_00B0C4_VS_EXPORT_COUNT(io.spi_vs_out_config) == 0u && io.vs_out_count == 2u,
                      ("per-primitive export counts " + tag).c_str());
                check(io.spi_shader_idx_format == (builtins ? 2u : 1u),
                      ("primitive export format " + tag).c_str());
                check(io.vs_writes_point_size == builtins && io.clip_dist_mask == (builtins ? 0x3u : 0u) &&
                          !io.vs_writes_layer && !io.vs_writes_viewport,
                      ("vertex builtin exports " + tag).c_str());
            }
            if (m_out.nir) ralloc_free(m_out.nir);
            if (f_out.nir) ralloc_free(f_out.nir);
        }

        /* 2c. Fragment inputs follow the producer's names, not their own order */
        for (const char *fs_name : {"link_fs_reordered", "link_fs_unused"}) {
            const std::string tag = std::string(fs_name) + " " + ftag;
            const AirEntryPointMeta *vep = find_entry(mod, "link_vs");
            const AirEntryPointMeta *fep = find_entry(mod, fs_name);
            check(vep && fep, ("metadata " + tag).c_str());
            if (!vep || !fep) continue;
            GmAirLoweringOptions lopts;
            auto v_out = lower_air_to_nir(copts, mod, *vep, lopts);
            auto f_out = lower_air_to_nir(copts, mod, *fep, lopts);
            check(v_out.nir && f_out.nir, ("lower " + tag).c_str(), v_out.error_detail + f_out.error_detail);
            if (v_out.nir && f_out.nir) {
                for (int again = 0; again < 2; ++again) {
                    check(link_fragment_inputs_by_name(v_out.meta, f_out), ("link " + tag).c_str());
                    uint64_t read = 0;
                    nir_foreach_function_impl(impl, f_out.nir) {
                        nir_foreach_block(block, impl) {
                            nir_foreach_instr(instr, block) {
                                if (instr->type != nir_instr_type_intrinsic) continue;
                                nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                                if (in->intrinsic == nir_intrinsic_load_interpolated_input)
                                    read |= BITFIELD64_BIT(nir_intrinsic_io_semantics(in).location);
                            }
                        }
                    }
                    /* The vertex shader has a, b, c in 0, 2, 3 around the explicit location 1. */
                    const uint64_t want = std::string(fs_name) == "link_fs_unused"
                                              ? VARYING_BIT_VAR(3)
                                              : VARYING_BIT_VAR(0) | VARYING_BIT_VAR(3) | VARYING_BIT_VAR(4);
                    check(read == want, ("matched locations " + tag).c_str());
                }
                GmGfxCompileOptions gopts;
                gopts.family = fam;
                auto pipe = gm_mesa_compile_graphics_gfx12(v_out.nir, f_out.nir, &rad_info, gopts);
                check(pipe.ok, ("compile " + tag).c_str(), pipe.error);
            }
            if (v_out.nir) ralloc_free(v_out.nir);
            if (f_out.nir) ralloc_free(f_out.nir);
        }

        /* 3. Metal 512-primitive -> GFX12 256-primitive split & limit contract */
        {
            const AirEntryPointMeta *mep512 = find_entry(mod, "mesh_tri_512");
            check(mep512 && mep512->mesh_max_primitives == 512u,
                  (std::string("metadata !air.mesh 512-prim ") + ftag).c_str());
            if (mep512) {
                /* 3a. Fail-closed when splitting disabled */
                GmAirLoweringOptions no_split;
                no_split.allow_mesh_prim_split = false;
                auto rej = lower_air_to_nir(copts, mod, *mep512, no_split);
                check(rej.status == GM_AIR_ERR_BUDGET_EXCEEDED && rej.nir == nullptr,
                      (std::string("fail-closed 512-prim without split ") + ftag).c_str(),
                      rej.error_detail);

                /* 3b. Split pass 0 [0..255] and pass 1 [256..511] both compile cleanly to GFX12 NGG MS */
                std::vector<uint32_t> pass_codes[2];
                for (uint32_t pass = 0; pass < 2u; ++pass) {
                    GmAirLoweringOptions sp;
                    sp.allow_mesh_prim_split = true;
                    sp.mesh_prim_pass_index = pass;
                    auto sp_out = lower_air_to_nir(copts, mod, *mep512, sp);
                    check(sp_out.status == GM_AIR_OK && sp_out.nir &&
                              sp_out.meta.mesh_requires_prim_split &&
                              sp_out.meta.mesh_prim_split_passes == 2u &&
                              sp_out.nir->info.mesh.max_vertices_out == 128u &&
                              sp_out.nir->info.mesh.max_primitives_out == 256u,
                          (std::string("lower 512->256 split pass ") + std::to_string(pass) + " " + ftag).c_str(),
                          sp_out.error_detail);
                    if (sp_out.nir) {
                        /* Verify GFX12 bridge rejects >256 if caller mutates past HW cap */
                        if (pass == 0) {
                            sp_out.nir->info.mesh.max_primitives_out = 512u;
                            GmMeshCompileOptions bad_opts;
                            bad_opts.family = fam;
                            auto bad_res = gm_mesa_compile_mesh_gfx12(sp_out.nir, nullptr, &rad_info, bad_opts);
                            check(!bad_res.ok,
                                  (std::string("GFX12 bridge fail-closed >256 prims ") + ftag).c_str());
                            sp_out.nir->info.mesh.max_primitives_out = 256u;
                        }
                        GmMeshCompileOptions mopts;
                        mopts.family = fam;
                        mopts.has_task_shader = false;
                        auto pipe = gm_mesa_compile_mesh_gfx12(sp_out.nir, nullptr, &rad_info, mopts);
                        check(pipe.ok && pipe.mesh.ok && !pipe.mesh.code.empty(),
                              (std::string("ACO compile 512->256 mesh pass ") + std::to_string(pass) + " " + ftag).c_str(),
                              pipe.error);
                        if (pipe.ok && pipe.mesh.ok)
                            pass_codes[pass] = pipe.mesh.code;
                        ralloc_free(sp_out.nir);
                    }
                }
                check(!pass_codes[0].empty() && !pass_codes[1].empty() &&
                          pass_codes[0] != pass_codes[1],
                      (std::string("split pass 0/1 compile to distinct sliced ISA ") + ftag).c_str());

                /* 3c. Non-multiple boundary: 400 prims -> pass 0 [0..255], pass 1 [256..399] */
                AirEntryPointMeta ep400 = *mep512;
                ep400.mesh_max_primitives = 400u;
                std::vector<uint32_t> pass400_codes[2];
                for (uint32_t pass = 0; pass < 2u; ++pass) {
                    GmAirLoweringOptions sp;
                    sp.allow_mesh_prim_split = true;
                    sp.mesh_prim_pass_index = pass;
                    auto sp_out = lower_air_to_nir(copts, mod, ep400, sp);
                    const uint32_t expected_cap = (pass == 0u) ? 256u : 144u;
                    check(sp_out.status == GM_AIR_OK && sp_out.nir &&
                              sp_out.meta.mesh_prim_split_passes == 2u &&
                              sp_out.nir->info.mesh.max_vertices_out == 128u &&
                              sp_out.nir->info.mesh.max_primitives_out == expected_cap,
                          (std::string("lower 400->256/144 split pass ") + std::to_string(pass) + " " + ftag).c_str(),
                          sp_out.error_detail);
                    if (sp_out.nir) {
                        GmMeshCompileOptions mopts;
                        mopts.family = fam;
                        mopts.has_task_shader = false;
                        auto pipe = gm_mesa_compile_mesh_gfx12(sp_out.nir, nullptr, &rad_info, mopts);
                        check(pipe.ok && pipe.mesh.ok && !pipe.mesh.code.empty(),
                              (std::string("ACO compile 400->256/144 mesh pass ") + std::to_string(pass) + " " + ftag).c_str(),
                              pipe.error);
                        if (pipe.ok && pipe.mesh.ok)
                            pass400_codes[pass] = pipe.mesh.code;
                        ralloc_free(sp_out.nir);
                    }
                }
                check(!pass400_codes[0].empty() && !pass400_codes[1].empty() &&
                          pass400_codes[0] != pass400_codes[1],
                      (std::string("400-prim split pass 0/1 compile to distinct windows ") + ftag).c_str());
            }
        }

        /* 4. Post-Tessellation Vertex (triangle + quad patches -> MESA_SHADER_TESS_EVAL -> GFX12 NGG TES) */
        {
            const char *tes_names[2] = {"post_tess_tri_vert", "post_tess_quad_vert"};
            const uint32_t cp_counts[2] = {3u, 4u};
            const AirEntryPointMeta *fep = find_entry(mod, "mesh_frag_color");
            for (int ti = 0; ti < 2; ++ti) {
                const AirEntryPointMeta *tep = find_entry(mod, tes_names[ti]);
                check(tep && tep->is_post_tess_vertex && tep->patch_control_points == cp_counts[ti],
                      (std::string("metadata post-tess ") + tes_names[ti] + " " + ftag).c_str());
                if (tep && fep) {
                    GmAirLoweringOptions lopts;
                    auto t_out = lower_air_to_nir(copts, mod, *tep, lopts);
                    auto f_out = lower_air_to_nir(copts, mod, *fep, lopts);
                    check(t_out.status == GM_AIR_OK && t_out.nir &&
                              t_out.nir->info.stage == MESA_SHADER_TESS_EVAL &&
                              t_out.meta.is_post_tess_vertex,
                          (std::string("lower post-tess ") + tes_names[ti] + " " + ftag).c_str(),
                          t_out.error_detail);
                    if (t_out.nir && f_out.nir) {
                        GmTessCompileOptions topts;
                        topts.family = fam;
                        topts.patch_control_points = cp_counts[ti];
                        auto pipe = gm_mesa_compile_tess_eval_gfx12(t_out.nir, f_out.nir, &rad_info, topts);
                        check(pipe.ok && pipe.vs.ok && pipe.fs.ok && !pipe.vs.code.empty(),
                              (std::string("ACO compile TES+FS ") + tes_names[ti] + " " + ftag).c_str(),
                              pipe.error);
                    }
                    if (t_out.nir) ralloc_free(t_out.nir);
                    if (f_out.nir) ralloc_free(f_out.nir);
                }
            }
        }

        /* 4b. GFX12 Passthrough LS+HS (MESA_SHADER_TESS_CTRL) compiler */
        {
            const struct {
                const char *tag;
                uint32_t patch_type;
                uint32_t cp_count;
                uint32_t num_patches;
                bool per_instance;
                bool has_patch_index;
                uint8_t patch_index_bytes;
            } hs_cases[] = {
                {"tri_direct", 1u, 3u, 8u, false, false, 2u},
                {"tri_pidx_u16", 1u, 3u, 8u, false, true, 2u},
                {"tri_pidx_u32_inst", 1u, 3u, 4u, true, true, 4u},
                {"quad_direct", 2u, 4u, 8u, false, false, 2u},
                {"quad_pidx_u16", 2u, 4u, 8u, false, true, 2u},
                {"quad_pidx_u32_inst", 2u, 4u, 4u, true, true, 4u},
            };
            for (const auto &hc : hs_cases) {
                GmTessCtrlPassthroughOptions hopts;
                hopts.patch_type = hc.patch_type;
                hopts.control_point_count = hc.cp_count;
                hopts.tcs_num_patches = hc.num_patches;
                hopts.max_tess_factor = 64u;
                hopts.factor_per_instance = hc.per_instance;
                hopts.has_patch_index_buf = hc.has_patch_index;
                hopts.patch_index_bytes = hc.patch_index_bytes;
                hopts.record_asm = true;
                auto hs = gm_mesa_compile_tess_ctrl_passthrough_gfx12(&rad_info, hopts);
                const std::string lbl =
                    std::string("ACO compile passthrough LS+HS ") + hc.tag + " " + ftag;
                const bool has_tf_store = hs.disasm.find("buffer_store") != std::string::npos;
                const bool has_global_ld = hs.disasm.find("global_load") != std::string::npos;
                check(hs.ok && !hs.code.empty() && hs.wave_size == 32u &&
                          hs.num_user_sgprs == GmTessCtrlUserSgprLayout::kNumUserSgprs &&
                          hs.config.scratch_bytes_per_wave == 0u &&
                          hs.config.lds_size >= 16u &&
                          has_tf_store && has_global_ld,
                      lbl.c_str(),
                      hs.ok ? (has_tf_store ? (has_global_ld ? "" : "missing global_load")
                                            : "missing buffer_store")
                            : hs.error);
            }

            /* Fail-closed invalid option checks */
            GmTessCtrlPassthroughOptions bad;
            bad.patch_type = 3u;
            check(!gm_mesa_compile_tess_ctrl_passthrough_gfx12(&rad_info, bad).ok,
                  (std::string("fail-closed HS invalid patch_type ") + ftag).c_str());
            bad = {};
            bad.control_point_count = 33u;
            check(!gm_mesa_compile_tess_ctrl_passthrough_gfx12(&rad_info, bad).ok,
                  (std::string("fail-closed HS cp_count > 32 ") + ftag).c_str());
            bad = {};
            bad.max_tess_factor = 65u;
            check(!gm_mesa_compile_tess_ctrl_passthrough_gfx12(&rad_info, bad).ok,
                  (std::string("fail-closed HS max_tess_factor > 64 ") + ftag).c_str());
            bad = {};
            bad.has_patch_index_buf = true;
            bad.patch_index_bytes = 3u;
            check(!gm_mesa_compile_tess_ctrl_passthrough_gfx12(&rad_info, bad).ok,
                  (std::string("fail-closed HS bad patch_index_bytes ") + ftag).c_str());
        }

        /* 5. Metal 3 Tile / Imageblock (!air.tile -> GFX12 ACO ISA, zero IR3 assumptions) */
        {
            const AirEntryPointMeta *tile_ep = find_entry(mod, "tile_imageblock_rw");
            check(tile_ep && tile_ep->stage == AirStage::Tile,
                  (std::string("metadata !air.tile ") + ftag).c_str());
            if (tile_ep) {
                GmAirLoweringOptions lopts;
                auto tile_out = lower_air_to_nir(copts, mod, *tile_ep, lopts);
                check(tile_out.status == GM_AIR_OK && tile_out.nir &&
                          tile_out.meta.is_tile_shader && tile_out.meta.imageblock_stride == 16u,
                      (std::string("lower !air.tile imageblock ") + ftag).c_str(), tile_out.error_detail);
                if (tile_out.nir) {
                    nir_validate_shader(tile_out.nir, "test_m4a: tile_imageblock");
                    gm_aco_compute_compile_options aco_opts;
                    aco_opts.family = fam;
                    auto compiled = gm_mesa_compile_compute_nir_gfx12(tile_out.nir, &rad_info, aco_opts);
                    check(compiled.ok && !compiled.code.empty(),
                          (std::string("ACO compile !air.tile imageblock ") + ftag).c_str(),
                          compiled.error);
                    ralloc_free(tile_out.nir);
                }
            }

            /* 5b. Compute implicit-layout imageblock (half4, stride from arg_type_align_size=8) */
            const AirEntryPointMeta *imp_ep = find_entry(mod, "compute_implicit_imageblock_rw");
            check(imp_ep && imp_ep->stage == AirStage::Compute,
                  (std::string("metadata compute implicit imageblock ") + ftag).c_str());
            if (imp_ep) {
                GmAirLoweringOptions lopts;
                lopts.bindless = true;
                auto imp_out = lower_air_to_nir(copts, mod, *imp_ep, lopts);
                check(imp_out.status == GM_AIR_OK && imp_out.nir &&
                          imp_out.meta.imageblock_stride == 8u && imp_out.meta.uses_shared_mem,
                      (std::string("lower compute implicit imageblock ") + ftag).c_str(),
                      imp_out.error_detail);
                if (imp_out.nir) {
                    nir_validate_shader(imp_out.nir, "test_m4a: compute_implicit_imageblock");
                    gm_aco_compute_compile_options aco_opts;
                    aco_opts.family = fam;
                    auto compiled = gm_mesa_compile_compute_nir_gfx12(imp_out.nir, &rad_info, aco_opts);
                    check(compiled.ok && !compiled.code.empty(),
                          (std::string("ACO compile compute implicit imageblock ") + ftag).c_str(),
                          compiled.error);
                    ralloc_free(imp_out.nir);
                }
            }
            const AirEntryPointMeta *imp_bad = find_entry(mod, "compute_implicit_imageblock_bad_slice");
            if (imp_bad) {
                GmAirLoweringOptions lopts;
                lopts.bindless = true;
                auto bad_out = lower_air_to_nir(copts, mod, *imp_bad, lopts);
                check(bad_out.status == GM_AIR_ERR_UNSUPPORTED_INTRINSIC && !bad_out.nir,
                      (std::string("reject implicit imageblock non-zero slice ") + ftag).c_str(),
                      bad_out.error_detail);
                if (bad_out.nir) ralloc_free(bad_out.nir);
            }
        }

        /* 6. Class A nir_builder GPU ICB Expanders ("icb_expand_compute", "icb_expand_draw") */
        {
            nir_shader *cs_icb = gm_meta_build_icb_expand_compute_nir(&nir_opts);
            check(cs_icb != nullptr && std::strcmp(cs_icb->info.name, "icb_expand_compute") == 0,
                  (std::string("build icb_expand_compute NIR ") + ftag).c_str());
            if (cs_icb) {
                nir_validate_shader(cs_icb, "icb_expand_compute: raw");
                std::vector<uint8_t> blob;
                std::string serr;
                check(gm_mesa_serialize_nir(cs_icb, false, blob, serr) && !contains_spirv_magic(blob),
                      (std::string("serialize icb_expand_compute zero-SPIR-V ") + ftag).c_str(), serr);
                nir_shader *deser = gm_mesa_deserialize_nir(blob.data(), blob.size(), &nir_opts, serr);
                check(deser != nullptr,
                      (std::string("deserialize icb_expand_compute ") + ftag).c_str(), serr);
                if (deser) {
                    nir_validate_shader(deser, "icb_expand_compute: deser");
                    gm_aco_compute_compile_options aco_opts;
                    aco_opts.family = fam;
                    auto res = gm_mesa_compile_compute_nir_gfx12(deser, &rad_info, aco_opts);
                    check(res.ok && !res.code.empty(),
                          (std::string("ACO compile icb_expand_compute ") + ftag).c_str(), res.error);
                    ralloc_free(deser);
                }
                ralloc_free(cs_icb);
            }

            nir_shader *dr_icb = gm_meta_build_icb_expand_draw_nir(&nir_opts);
            check(dr_icb != nullptr && std::strcmp(dr_icb->info.name, "icb_expand_draw") == 0,
                  (std::string("build icb_expand_draw NIR ") + ftag).c_str());
            if (dr_icb) {
                nir_validate_shader(dr_icb, "icb_expand_draw: raw");
                std::vector<uint8_t> blob;
                std::string serr;
                check(gm_mesa_serialize_nir(dr_icb, false, blob, serr) && !contains_spirv_magic(blob),
                      (std::string("serialize icb_expand_draw zero-SPIR-V ") + ftag).c_str(), serr);
                nir_shader *deser = gm_mesa_deserialize_nir(blob.data(), blob.size(), &nir_opts, serr);
                check(deser != nullptr,
                      (std::string("deserialize icb_expand_draw ") + ftag).c_str(), serr);
                if (deser) {
                    nir_validate_shader(deser, "icb_expand_draw: deser");
                    gm_aco_compute_compile_options aco_opts;
                    aco_opts.family = fam;
                    auto res = gm_mesa_compile_compute_nir_gfx12(deser, &rad_info, aco_opts);
                    check(res.ok && !res.code.empty(),
                          (std::string("ACO compile icb_expand_draw ") + ftag).c_str(), res.error);
                    ralloc_free(deser);
                }
                ralloc_free(dr_icb);
            }
        }

        /* 7. FSR 3.1.6 pre-ACO deref-to-Stage-Table adapter round-trip */
        {
            nir_shader *fsr_raw = build_fsr3_style_deref_compute_nir(&nir_opts);
            nir_validate_shader(fsr_raw, "fsr3_deref: raw");
            std::vector<uint8_t> blob;
            std::string serr;
            check(gm_mesa_serialize_nir(fsr_raw, false, blob, serr) && !contains_spirv_magic(blob),
                  (std::string("serialize FSR3 deref NIR zero-SPIR-V ") + ftag).c_str(), serr);
            ralloc_free(fsr_raw);

            nir_shader *fsr_deser = gm_mesa_deserialize_nir(blob.data(), blob.size(), &nir_opts, serr);
            check(fsr_deser != nullptr,
                  (std::string("deserialize FSR3 deref NIR ") + ftag).c_str(), serr);
            if (fsr_deser) {
                nir_validate_shader(fsr_deser, "fsr3_deref: post-deser");
                std::string lerr;
                const bool lowered = gm_mesa_lower_fsr3_nir_for_gfx12(fsr_deser, {}, &lerr);
                check(lowered, (std::string("gm_mesa_lower_fsr3_nir_for_gfx12 ") + ftag).c_str(), lerr);
                if (lowered) {
                    /* Regression check: every vulkan_resource_index must carry its
                     * mapped Stage Table slot in src[0] and clear .binding = 0 so
                     * downstream passes can never double-count the slot offset. */
                    bool vri_slots_ok = true;
                    unsigned vri_seen = 0;
                    unsigned vri_nonzero_slot = 0;
                    nir_foreach_function_impl (impl, fsr_deser) {
                        nir_foreach_block (block, impl) {
                            nir_foreach_instr (instr, block) {
                                if (instr->type != nir_instr_type_intrinsic)
                                    continue;
                                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                                if (intr->intrinsic != nir_intrinsic_vulkan_resource_index)
                                    continue;
                                ++vri_seen;
                                if (nir_intrinsic_binding(intr) != 0u ||
                                    !nir_src_is_const(intr->src[0])) {
                                    vri_slots_ok = false;
                                } else if (nir_src_as_uint(intr->src[0]) > 0u) {
                                    ++vri_nonzero_slot;
                                }
                            }
                        }
                    }
                    check(vri_slots_ok && vri_seen >= 3 && vri_nonzero_slot >= 2,
                          (std::string("FSR3 vulkan_resource_index src[0] slot parity & binding==0 ") + ftag).c_str());

                    gm_aco_compute_compile_options aco_opts;
                    aco_opts.family = fam;
                    auto res = gm_mesa_compile_compute_nir_gfx12(fsr_deser, &rad_info, aco_opts);
                    check(res.ok && !res.code.empty(),
                          (std::string("ACO compile FSR3 lowered NIR ") + ftag).c_str(), res.error);
                }
                ralloc_free(fsr_deser);
            }
        }

        /* Counter buffers of the interpolation passes sit in the SRV and UAV banks. */
        for (const uint32_t binding : {8u, 64u, 69u, 14u, 79u, 130u}) {
            nir_shader *nir = build_fsr3_style_deref_compute_nir(&nir_opts, binding);
            const uint32_t want = gm_fsr3_buffer_slot(binding);
            const std::string tag = " binding " + std::to_string(binding) + " " + ftag;
            std::string lerr;
            const bool lowered = gm_mesa_lower_fsr3_nir_for_gfx12(nir, {}, &lerr);
            check(lowered == (want != kGmFsr3InvalidSlot),
                  ("FSR3 storage buffer range check" + tag).c_str(), lerr);
            if (lowered) {
                bool found = false;
                nir_foreach_function_impl (impl, nir) {
                    nir_foreach_block (block, impl) {
                        nir_foreach_instr (instr, block) {
                            if (instr->type != nir_instr_type_intrinsic) continue;
                            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                            if (intr->intrinsic == nir_intrinsic_vulkan_resource_index &&
                                nir_intrinsic_desc_type(intr) == static_cast<nir_descriptor_type>(7u) &&
                                nir_src_is_const(intr->src[0]) && nir_src_as_uint(intr->src[0]) == want)
                                found = true;
                        }
                    }
                }
                check(found, ("FSR3 storage buffer slot" + tag).c_str());
                gm_aco_compute_compile_options aco_opts;
                aco_opts.family = fam;
                auto res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, aco_opts);
                check(res.ok && !res.code.empty(), ("ACO compile FSR3 storage buffer" + tag).c_str(), res.error);
            }
            ralloc_free(nir);
        }

        /* 8. Fail-closed GFX12 64 KiB per-workgroup LDS ceiling guard */
        {
            nir_shader *oversize = build_fsr3_style_deref_compute_nir(&nir_opts);
            std::string lerr;
            const bool lowered = gm_mesa_lower_fsr3_nir_for_gfx12(oversize, {}, &lerr);
            check(lowered, (std::string("prep oversize-LDS shader ") + ftag).c_str(), lerr);
            if (lowered) {
                oversize->info.shared_size = 73728u;
                gm_aco_compute_compile_options aco_opts;
                aco_opts.family = fam;
                auto res = gm_mesa_compile_compute_nir_gfx12(oversize, &rad_info, aco_opts);
                check(!res.ok && res.error.find("65536") != std::string::npos,
                      (std::string("fail-closed compute LDS > 65536 B ") + ftag).c_str(),
                      res.error);
            }
            ralloc_free(oversize);
        }
    }

    {
        struct radeon_info rad_info = {};
        nir_shader_compiler_options nir_opts = {};
        if (gm_mesa_init_gfx12_target(CHIP_GFX1201, &rad_info, &nir_opts)) {
            check_icb_draw_expander_parity(nir_opts);
            check_icb_compute_indirect_sizes(nir_opts);
        }
        else
            check(false, "icb_expand_draw parity: target");
    }

    for (enum radeon_family fam : {CHIP_GFX1200, CHIP_GFX1201}) {
        struct radeon_info rad_info = {};
        nir_shader_compiler_options nir_opts = {};
        if (gm_mesa_init_gfx12_target(fam, &rad_info, &nir_opts)) {
            check_kernel_stage_in(nir_opts);
            check_os_log(nir_opts);
            check_tess_stage_in(fam, rad_info, nir_opts);
        }
        else
            check(false, "tess stage_in: target");
    }

    std::printf("SUMMARY: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
