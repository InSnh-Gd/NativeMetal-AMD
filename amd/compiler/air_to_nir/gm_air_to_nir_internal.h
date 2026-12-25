// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#pragma once

// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
// Adapted for Garnet Metal Compiler (AMD GFX12 native AIR frontend)
#include "../gm_air_to_nir.h"
#include "../gm_air_metadata.h"

#ifdef GM_AIR_HAS_MESA
#ifdef GM_AIR_USE_MESA_ABI_FLAGS
#include "garnet_mesa_abi_flags.h"
#endif
#ifndef HAVE_FUNC_ATTRIBUTE_PACKED
#define HAVE_FUNC_ATTRIBUTE_PACKED 1
#endif
#ifndef UTIL_ARCH_LITTLE_ENDIAN
#define UTIL_ARCH_LITTLE_ENDIAN 1
#endif
#ifndef UTIL_ARCH_BIG_ENDIAN
#define UTIL_ARCH_BIG_ENDIAN 0
#endif
#ifndef HAVE_PTHREAD
#define HAVE_PTHREAD 1
#endif
#ifndef HAVE_TIMESPEC_GET
#define HAVE_TIMESPEC_GET 1
#endif
#ifndef HAVE_STRUCT_TIMESPEC
#define HAVE_STRUCT_TIMESPEC 1
#endif
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/ralloc.h"
static_assert(sizeof(nir_instr_type) == 1, "ENUM_PACKED mismatch with Mesa libnir.a");
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gm::air {

#ifdef GM_AIR_HAS_MESA

namespace detail {

/* MSL bfloat conversions are round-to-nearest-even; Mesa's generic Vulkan
 * lowering may legally truncate, so AIR-originated casts use this explicit path. */
uint16_t air_f32_bits_to_bfloat_rte(uint32_t bits);
nir_def *air_to_nir_f32_to_bfloat_rte(nir_builder *b, nir_def *value);

enum class PtrKind : uint8_t {
    Invalid,
    DeviceBuffer,
    ConstantBuffer,
    ThreadgroupBuffer,
    Texture,
    Sampler,
    InlineSampler,
    ArgumentBuffer,
    VisibleFuncTable,
    VisibleFuncPtr,
    FunctionRef,
    LocalAlloca,
    FuncConstGlobal,
    ConstGlobalData,
    Selected,
    PredicatedOff,
    GlobalAddr, // 64-bit GPU virtual address or Tier-2 bindless gpuResourceID loaded from memory
    BufferArray, // Metal array<device T*, N> / array_ref<T> [[buffer(loc)]] spanning loc..loc+N-1
    TaskPayload, // Metal object_data payload shared between !air.object (TASK) and !air.mesh (MESH)
    MeshHandle,  // Metal mesh<...> handle argument in !air.mesh
    MeshGridProps, // Metal mesh_grid_properties argument in !air.object
    PatchControlPoint, // Metal [[patch(...)]] per-control-point / per-patch tessellation input
    AccelStruct, // Metal raytracing::acceleration_structure<...> Stage Table VA slot
    IntersectionFuncTable, // Metal raytracing::intersection_function_table<...> Stage Table VA slot
    IntersectionFuncPtr, // Resolved IFT function handle (table_slot + dynamic index)
    RayQuery, // Metal raytracing::intersector / ray query opaque NIR variable handle
    InterpolantHandle, // Metal pull-model `interpolant<T>` fragment-input handle (ptr addrspace(1))
};

inline const char *ptr_kind_name(PtrKind k) {
    switch (k) {
        case PtrKind::Invalid: return "Invalid";
        case PtrKind::DeviceBuffer: return "DeviceBuffer";
        case PtrKind::ConstantBuffer: return "ConstantBuffer";
        case PtrKind::ThreadgroupBuffer: return "ThreadgroupBuffer";
        case PtrKind::Texture: return "Texture";
        case PtrKind::Sampler: return "Sampler";
        case PtrKind::InlineSampler: return "InlineSampler";
        case PtrKind::ArgumentBuffer: return "ArgumentBuffer";
        case PtrKind::VisibleFuncTable: return "VisibleFuncTable";
        case PtrKind::VisibleFuncPtr: return "VisibleFuncPtr";
        case PtrKind::FunctionRef: return "FunctionRef";
        case PtrKind::LocalAlloca: return "LocalAlloca";
        case PtrKind::FuncConstGlobal: return "FuncConstGlobal";
        case PtrKind::ConstGlobalData: return "ConstGlobalData";
        case PtrKind::Selected: return "Selected";
        case PtrKind::PredicatedOff: return "PredicatedOff";
        case PtrKind::GlobalAddr: return "GlobalAddr";
        case PtrKind::BufferArray: return "BufferArray";
        case PtrKind::TaskPayload: return "TaskPayload";
        case PtrKind::MeshHandle: return "MeshHandle";
        case PtrKind::MeshGridProps: return "MeshGridProps";
        case PtrKind::PatchControlPoint: return "PatchControlPoint";
        case PtrKind::AccelStruct: return "AccelStruct";
        case PtrKind::IntersectionFuncTable: return "IntersectionFuncTable";
        case PtrKind::IntersectionFuncPtr: return "IntersectionFuncPtr";
        case PtrKind::RayQuery: return "RayQuery";
        case PtrKind::InterpolantHandle: return "InterpolantHandle";
    }
    return "Unknown";
}

struct PointerRef {
    PtrKind kind = PtrKind::Invalid;
    uint32_t metal_index = 0;
    uint32_t desc_slot = 0;
    uint32_t array_length = 1;
    uint32_t buffer_size = 0;
    uint32_t pointee_tid = 0;
    uint32_t tex_dim = 2;
    bool tex_array = false;
    bool tex_depth = false;
    bool is_resource_array_ptr = false;
    uint32_t access = 1;
    uint32_t address_space = 1; // Metal address space of the buffer (1 = device, 2 = constant)
    uint32_t fc_index = 0;
    uint32_t shared_base = 0;
    nir_def *dyn_shared_base = nullptr;
    nir_variable *shared_var = nullptr;
    uint32_t shared_elem_bytes = 0;
    nir_variable *local_var = nullptr;
    uint32_t local_elem_tid = 0;
    uint32_t local_elem_stride = 4;
    bool local_is_typed_array = false;
    bool local_is_scalar_or_vec = false;
    bool is_null_tex = false;
    bool is_null_or_dead_const = false;
    nir_def *null_tex_cond = nullptr; // optional i1: true when texture is null
    nir_def *sel_cond = nullptr;      // i1 condition for PtrKind::Selected
    std::shared_ptr<PointerRef> sel_true;
    std::shared_ptr<PointerRef> sel_false;
    std::shared_ptr<std::vector<AirArgBufField>> argbuf_fields;
    std::string argbuf_name;
    uint32_t vft_location = 0;
    nir_def *vft_index = nullptr;
    const AirModule *fn_ref_mod = nullptr;
    const AirFunction *fn_ref = nullptr;
    nir_def *byte_offset = nullptr; // 32-bit byte offset from base
    nir_def *global_va = nullptr;   // 64-bit GPU VA / gpuResourceID for PtrKind::GlobalAddr
    bool is_constant_space = false; // Metal addrspace(2) immutable constant buffer pointer
    bool byte_offset_unsigned = true; // true iff byte_offset is strictly non-negative (safe for u2u64 / global_load)
    bool is_promoted_tp_argbuf = false; // Read-only Tier-2 argbuf 64-bit constant ptr promoted to bindless UBO/SSBO slot
    bool is_promoted_tp_u8_buf = false; // True iff packed as 1D u8_buf 1D buffer texture (single-insn txf_1d)
    bool is_promoted_lsu_ssbo = false;  // True iff promoted as hardware-bounds-checked LSU SSBO (ssbo_load, bypasses saturated TP)
    bool has_folded_dyn_off = false;    // True iff spvDynamicOffsets byte GEP on this promoted ptr is baked into the UBO VA
    bool is_direct_ubo = false;     // True iff lowered to non-bindless hardware direct UBO[desc_slot] (0..13)
    // Hardware Ray Tracing state
    nir_variable *rq_var = nullptr;            // Opaque ray query nir_var_shader_temp (data.ray_query = true)
    nir_variable *rq_motion_time_var = nullptr;// Optional f32 motion time sidecar variable
    nir_variable *rq_curve_param_var = nullptr;// Optional f32 curve parameter sidecar variable
    nir_variable *rq_curve_seg_id_var = nullptr;// Optional u32 parent curve segment_id sidecar variable
    nir_variable *rq_motion_bary_var = nullptr;// Optional vec2 motion triangle barycentrics
    nir_variable *rq_motion_front_face_var = nullptr;// Optional i1 motion triangle front-facing (CW)
    nir_variable *rq_motion_is_tri_var = nullptr;// Optional i1 true when sidecar motion hit is a triangle
    nir_variable *rq_rtmt_used_var = nullptr;  // Optional i1 true when committed hit came from 'RTMT' motion TLAS
    nir_variable *rq_rtmt_htype_var = nullptr; // Optional u32 committed hit type from 'RTMT' child traversal
    nir_variable *rq_rtmt_prim_id_var = nullptr;// Optional u32 committed primitive_id from 'RTMT' child traversal
    nir_variable *rq_rtmt_geom_id_var = nullptr;// Optional u32 committed geometry_id from 'RTMT' child traversal
    nir_variable *rq_rtmt_bary_var = nullptr;  // Optional vec2 committed barycentrics from 'RTMT' child traversal
    nir_variable *rq_rtmt_ff_var = nullptr;    // Optional i1 committed CW front-face from 'RTMT' child traversal
    nir_variable *rq_rtmt_otw_var[4] = {nullptr, nullptr, nullptr, nullptr}; // Optional 4xvec3 'RTMT' object_to_world
    nir_variable *rq_rtmt_wto_var[4] = {nullptr, nullptr, nullptr, nullptr}; // Optional 4xvec3 'RTMT' world_to_object
    nir_variable *rq_winding_ccw_var = nullptr;// Optional i1 front-facing winding override (true = CCW)
    bool rq_has_sidecar_curve_param = false;   // True iff a sidecar curve intersection actually stored into rq_curve_param_var
    bool rq_has_sidecar_motion_hit = false;    // True iff a sidecar motion intersection stored motion hit attributes
    bool rq_has_rtmt_override = false;         // True iff 'RTMT' motion-instance TLAS traversal is active on this RQ
    uint32_t rt_table_slot_count = 0;          // Runtime slot count for IFT/VFT indirect call bounds clamp
    bool rt_is_ift = false;                    // True for IFT dispatch, false for VFT dispatch
};

inline uint64_t mask_for_bits(unsigned bs) {
    if (bs >= 64u) return ~uint64_t(0);
    if (bs == 0u) return 0u;
    return (uint64_t(1) << bs) - 1u;
}

inline int64_t sext_bits(uint64_t v, unsigned bs) {
    v &= mask_for_bits(bs);
    if (bs == 0u || bs >= 64u) return static_cast<int64_t>(v);
    const uint64_t sign_bit = uint64_t(1) << (bs - 1u);
    if (v & sign_bit) v |= ~mask_for_bits(bs);
    return static_cast<int64_t>(v);
}

inline bool eval_const_u64(nir_def *d, uint64_t &out, unsigned chan = 0, int depth = 0) {
    if (!d || depth > 24 || chan >= d->num_components) return false;
    nir_instr *ins = nir_def_instr(d);
    if (!ins) return false;
    const unsigned bs = d->bit_size;
    const uint64_t mask = mask_for_bits(bs);
    if (ins->type == nir_instr_type_load_const) {
        auto *lc = nir_instr_as_load_const(ins);
        out = lc->value[chan].u64 & mask;
        return true;
    }
    if (ins->type == nir_instr_type_alu) {
        auto *alu = nir_instr_as_alu(ins);
        auto eval_src = [&](unsigned si, uint64_t &v) -> bool {
            if (si >= nir_op_infos[alu->op].num_inputs) return false;
            nir_def *sd = alu->src[si].src.ssa;
            if (!sd) return false;
            const unsigned sc = (nir_op_infos[alu->op].input_sizes[si] == 1)
                                    ? alu->src[si].swizzle[0]
                                    : alu->src[si].swizzle[chan];
            return eval_const_u64(sd, v, sc, depth + 1);
        };
        uint64_t a = 0, b = 0;
        switch (alu->op) {
            case nir_op_mov:
                if (!eval_src(0, a)) return false;
                out = a & mask;
                return true;
            case nir_op_vec2:
            case nir_op_vec3:
            case nir_op_vec4:
            case nir_op_vec5:
            case nir_op_vec8:
            case nir_op_vec16:
                if (!eval_src(chan, a)) return false;
                out = a & mask;
                return true;
            case nir_op_i2i1:
                if (!eval_src(0, a)) return false;
                out = (a != 0) ? 1u : 0u;
                return true;
            case nir_op_b2i8:
            case nir_op_b2i16:
            case nir_op_b2i32:
            case nir_op_b2i64:
                if (!eval_src(0, a)) return false;
                out = (a & 1u) ? 1u : 0u;
                return true;
            case nir_op_u2u8:
            case nir_op_u2u16:
            case nir_op_u2u32:
            case nir_op_u2u64:
                if (!eval_src(0, a)) return false;
                out = a & mask;
                return true;
            case nir_op_i2i8:
            case nir_op_i2i16:
            case nir_op_i2i32:
            case nir_op_i2i64: {
                if (!eval_src(0, a)) return false;
                const unsigned sbs = alu->src[0].src.ssa->bit_size;
                out = static_cast<uint64_t>(sext_bits(a, sbs)) & mask;
                return true;
            }
            case nir_op_inot:
                if (!eval_src(0, a)) return false;
                out = (~a) & mask;
                return true;
            case nir_op_ineg:
                if (!eval_src(0, a)) return false;
                out = (uint64_t(0) - a) & mask;
                return true;
            case nir_op_iand: {
                const bool ok0 = eval_src(0, a);
                if (ok0 && (a & mask) == 0) { out = 0; return true; }
                const bool ok1 = eval_src(1, b);
                if (ok1 && (b & mask) == 0) { out = 0; return true; }
                if (ok0 && ok1) { out = (a & b) & mask; return true; }
                return false;
            }
            case nir_op_ior: {
                const bool ok0 = eval_src(0, a);
                if (ok0 && (a & mask) == mask) { out = mask; return true; }
                const bool ok1 = eval_src(1, b);
                if (ok1 && (b & mask) == mask) { out = mask; return true; }
                if (ok0 && ok1) { out = (a | b) & mask; return true; }
                return false;
            }
            case nir_op_ixor:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = (a ^ b) & mask;
                return true;
            case nir_op_iadd:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = (a + b) & mask;
                return true;
            case nir_op_isub:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = (a - b) & mask;
                return true;
            case nir_op_imul:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = (a * b) & mask;
                return true;
            case nir_op_udiv: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const uint64_t ua = a & mask, ub = b & mask;
                if (ub == 0) return false;
                out = (ua / ub) & mask;
                return true;
            }
            case nir_op_umod: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const uint64_t ua = a & mask, ub = b & mask;
                if (ub == 0) return false;
                out = (ua % ub) & mask;
                return true;
            }
            case nir_op_idiv: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const int64_t sa = sext_bits(a, bs), sb = sext_bits(b, bs);
                if (sb == 0 || (sa == INT64_MIN && sb == -1)) return false;
                out = static_cast<uint64_t>(sa / sb) & mask;
                return true;
            }
            case nir_op_irem: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const int64_t sa = sext_bits(a, bs), sb = sext_bits(b, bs);
                if (sb == 0 || (sa == INT64_MIN && sb == -1)) return false;
                out = static_cast<uint64_t>(sa % sb) & mask;
                return true;
            }
            case nir_op_umin:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = std::min(a & mask, b & mask);
                return true;
            case nir_op_umax:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = std::max(a & mask, b & mask);
                return true;
            case nir_op_imin:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = static_cast<uint64_t>(std::min(sext_bits(a, bs), sext_bits(b, bs))) & mask;
                return true;
            case nir_op_imax:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = static_cast<uint64_t>(std::max(sext_bits(a, bs), sext_bits(b, bs))) & mask;
                return true;
            case nir_op_ishl: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const unsigned sh = static_cast<unsigned>(b) & (bs - 1u);
                out = (sh < 64u) ? ((a << sh) & mask) : 0u;
                return true;
            }
            case nir_op_ushr: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const unsigned sh = static_cast<unsigned>(b) & (bs - 1u);
                out = (sh < 64u) ? ((a & mask) >> sh) : 0u;
                return true;
            }
            case nir_op_ishr: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const unsigned sh = static_cast<unsigned>(b) & (bs - 1u);
                const int64_t sa = sext_bits(a, bs);
                out = (sh < 64u) ? (static_cast<uint64_t>(sa >> sh) & mask) : 0u;
                return true;
            }
            case nir_op_ieq:
            case nir_op_ine:
            case nir_op_ult:
            case nir_op_uge:
            case nir_op_ilt:
            case nir_op_ige: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const unsigned sbs = alu->src[0].src.ssa->bit_size;
                const uint64_t sm = mask_for_bits(sbs);
                const uint64_t ua = a & sm, ub = b & sm;
                bool r = false;
                if (alu->op == nir_op_ieq) r = (ua == ub);
                else if (alu->op == nir_op_ine) r = (ua != ub);
                else if (alu->op == nir_op_ult) r = (ua < ub);
                else if (alu->op == nir_op_uge) r = (ua >= ub);
                else if (alu->op == nir_op_ilt) r = (sext_bits(ua, sbs) < sext_bits(ub, sbs));
                else if (alu->op == nir_op_ige) r = (sext_bits(ua, sbs) >= sext_bits(ub, sbs));
                out = r ? 1u : 0u;
                return true;
            }
            case nir_op_bcsel: {
                uint64_t cond = 0;
                if (!eval_src(0, cond)) return false;
                if (!eval_src((cond & 1u) ? 1u : 2u, a)) return false;
                out = a & mask;
                return true;
            }
            default:
                return false;
        }
    }
    return false;
}

inline bool eval_const_bool(nir_def *d, bool &out, int depth = 0) {
    uint64_t v = 0;
    if (!eval_const_u64(d, v, 0, depth)) return false;
    out = (v != 0);
    return true;
}

struct AirVal {
    bool is_ptr = false;
    bool is_agg = false;
    bool is_cmat = false;
    bool cmat_is_signed = false;
    uint32_t type_id = 0;
    nir_def *ssa = nullptr;
    PointerRef ptr;
    std::vector<AirVal> agg;
    nir_def *cmat_lane = nullptr;     // simdgroup matrix: this thread's two elements ...
    nir_variable *cmat_var = nullptr; // ... or the accumulator of a hardware product
    enum glsl_base_type cmat_elem = GLSL_TYPE_FLOAT;
};

struct FragInputHandleInfo {
    uint32_t loc = 0;
    uint32_t vslot = 0;
    uint32_t nc = 1;
    uint32_t bs = 32;
    bool fp = true;
    AirInterpMode interp = AirInterpMode::Smooth;
    std::string stage_io_tag;
};

inline bool starts_with(const std::string &s, const char *prefix) {
    return s.rfind(prefix, 0) == 0;
}

inline bool contains(const std::string &s, const char *sub) {
    return s.find(sub) != std::string::npos;
}

inline enum glsl_sampler_dim tex_dim_to_glsl(uint32_t d) {
    switch (d) {
        case 1: return GLSL_SAMPLER_DIM_1D;
        case 2: return GLSL_SAMPLER_DIM_2D;
        case 3: return GLSL_SAMPLER_DIM_3D;
        case 4: return GLSL_SAMPLER_DIM_CUBE;
        case 5: return GLSL_SAMPLER_DIM_BUF;
        case 6: return GLSL_SAMPLER_DIM_MS;
        default: return GLSL_SAMPLER_DIM_2D;
    }
}

inline uint32_t tex_coord_comps(uint32_t d, bool is_array) {
    uint32_t base = 2;
    switch (d) {
        case 1: case 5: base = 1; break;
        case 2: case 6: base = 2; break;
        case 3: case 4: base = 3; break;
        default: base = 2; break;
    }
    return base + (is_array ? 1u : 0u);
}

inline float fp16_bits_to_float32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            if (sign) v = -v;
            return v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline bool parse_user_locn_tag(const std::string &tag, uint32_t &out_locn) {
    static constexpr const char kPrefix[] = "user(locn";
    constexpr size_t kPreLen = sizeof(kPrefix) - 1;
    if (tag.size() <= kPreLen + 1 || tag.compare(0, kPreLen, kPrefix) != 0 || tag.back() != ')') {
        return false;
    }
    uint64_t v = 0;
    for (size_t i = kPreLen; i + 1 < tag.size(); ++i) {
        const char ch = tag[i];
        if (ch < '0' || ch > '9') return false;
        v = v * 10u + static_cast<uint64_t>(ch - '0');
        if (v > 1024u) return false;
    }
    out_locn = static_cast<uint32_t>(v);
    return true;
}

inline bool parse_air_vec_type_name(const std::string &tn, uint32_t &out_nc, uint32_t &out_bs, bool &out_fp) {
    if (tn.empty()) return false;
    size_t end = tn.size();
    uint32_t nc = 1;
    const char last = tn[end - 1];
    if (last >= '1' && last <= '4') {
        nc = static_cast<uint32_t>(last - '0');
        --end;
    } else if (last >= '5' && last <= '9') {
        return false;
    }
    const std::string base = tn.substr(0, end);
    uint32_t bs = 0;
    bool fp = false;
    if (base == "float") { bs = 32; fp = true; }
    else if (base == "half" || base == "bfloat") { bs = 16; fp = true; }
    else if (base == "uint" || base == "int") { bs = 32; fp = false; }
    else if (base == "ushort" || base == "short") { bs = 16; fp = false; }
    else if (base == "uchar" || base == "char") { bs = 8; fp = false; }
    else return false;
    out_nc = nc;
    out_bs = bs;
    out_fp = fp;
    return true;
}

inline std::string strip_vis_suffix(std::string s) {
    static constexpr char kVis[] = ".MTL_VISIBLE_FN_REF";
    static constexpr size_t kVisLen = sizeof(kVis) - 1u;
    if (s.size() > kVisLen && s.compare(s.size() - kVisLen, kVisLen, kVis) == 0) {
        s.resize(s.size() - kVisLen);
    }
    return s;
}

inline bool ptr_same_storage_base(const PointerRef &a, const PointerRef &b) {
    if (a.kind != b.kind || a.kind == PtrKind::Invalid || a.kind == PtrKind::Selected) return false;
    switch (a.kind) {
        case PtrKind::PredicatedOff:
        case PtrKind::GlobalAddr:
            return true;
        case PtrKind::LocalAlloca:
            if (a.local_var == nullptr && b.local_var == nullptr) {
                return a.metal_index != 0u && a.metal_index == b.metal_index;
            }
            return a.local_var != nullptr && a.local_var == b.local_var &&
                   a.local_elem_tid == b.local_elem_tid &&
                   a.local_is_typed_array == b.local_is_typed_array &&
                   a.local_is_scalar_or_vec == b.local_is_scalar_or_vec;
        case PtrKind::ConstGlobalData:
            return a.local_var != nullptr && a.local_var == b.local_var &&
                   a.metal_index == b.metal_index;
        case PtrKind::ThreadgroupBuffer:
            return a.shared_base == b.shared_base && a.dyn_shared_base == b.dyn_shared_base &&
                   a.shared_var == b.shared_var && a.metal_index == b.metal_index;
        case PtrKind::FuncConstGlobal:
            return a.fc_index == b.fc_index;
        case PtrKind::FunctionRef:
            return a.fn_ref == b.fn_ref && a.fn_ref_mod == b.fn_ref_mod;
        case PtrKind::VisibleFuncTable:
        case PtrKind::VisibleFuncPtr:
            return a.vft_location == b.vft_location;
        case PtrKind::BufferArray:
            return a.metal_index == b.metal_index && a.array_length == b.array_length;
        default:
            return a.metal_index == b.metal_index && a.desc_slot == b.desc_slot &&
                   a.is_direct_ubo == b.is_direct_ubo &&
                   a.is_null_tex == b.is_null_tex &&
                   a.is_resource_array_ptr == b.is_resource_array_ptr &&
                   a.array_length == b.array_length;
    }
}

inline bool collect_ptr_active_bases(const PointerRef &p,
                                     std::vector<PointerRef> &out,
                                     size_t max_bases = 256u,
                                     int /*depth*/ = 0) {
    /* Iterative worklist traversal handles deep Select chains (e.g. >32 chained
     * selects over a small set of real storage bases) without false depth caps
     * or exponential revisiting of shared DAG nodes. */
    std::vector<const PointerRef *> stack;
    std::unordered_set<const PointerRef *> visited;
    stack.push_back(&p);
    while (!stack.empty()) {
        const PointerRef *cur = stack.back();
        stack.pop_back();
        if (!cur || !visited.insert(cur).second) continue;
        if (cur->kind == PtrKind::Invalid || cur->kind == PtrKind::PredicatedOff) continue;
        if (cur->kind == PtrKind::Selected) {
            if (cur->sel_false) stack.push_back(cur->sel_false.get());
            if (cur->sel_true) stack.push_back(cur->sel_true.get());
            continue;
        }
        if (cur->kind == PtrKind::Texture && cur->is_null_tex) continue;
        bool found = false;
        for (const auto &e : out) {
            if (ptr_same_storage_base(e, *cur)) {
                found = true;
                break;
            }
        }
        if (found) continue;
        if (out.size() >= max_bases) return false;
        PointerRef leaf = *cur;
        leaf.byte_offset = nullptr;
        leaf.null_tex_cond = nullptr;
        leaf.sel_cond = nullptr;
        leaf.sel_true.reset();
        leaf.sel_false.reset();
        out.push_back(std::move(leaf));
    }
    return true;
}

class AirToNirLowerer {
public:
    AirToNirLowerer(const GmAirCompilerOptions &compiler_opts,
                    const AirModule &mod,
                    const AirEntryPointMeta &entry,
                    const GmAirLoweringOptions &opts)
        : compiler_opts_(compiler_opts), cur_mod_(&mod), entry_(entry), opts_(opts),
          cur_func_constants_(&opts.func_constants) {}

    GmAirNirOutput run();

private:
    friend struct TensorOpsLowering;
    const GmAirCompilerOptions &compiler_opts_;
    const AirModule *cur_mod_;
    const AirEntryPointMeta &entry_;
    const GmAirLoweringOptions &opts_;
    const std::unordered_map<uint32_t, GmAirFuncConstBinding> *cur_func_constants_ = nullptr;
    bool uses_buffer_va_table_ = false;
    uint32_t imageblock_stride_ = 0;
    uint32_t mesh_prim_pass_base_ = 0;
    uint32_t mesh_prim_pass_cap_ = kGmGfx12MaxMeshPrimitives;
    uint32_t mesh_max_verts_ = 0;
    uint32_t mesh_max_prims_total_ = 0;
    uint32_t mesh_verts_per_prim_ = 3;
    std::vector<nir_load_const_instr *> dyn_tg_base_lcs_;
    std::vector<uint32_t> dyn_tg_locations_; /* [[threadgroup(N)]] of each entry above */
    nir_builder b_{};
    GmAirReflectionMeta meta_;
    std::vector<GmAirTensorSlotInfo> tensor_slots_;
    // Thread array behind each inline tensor object in thread memory.
    std::unordered_map<const nir_variable *, nir_variable *> tensor_thread_data_;
    std::unordered_map<uint32_t, FragInputHandleInfo> frag_input_handles_;
    GmAirStatus status_ = GM_AIR_OK;
    std::string err_;
    uint32_t next_temp_id_ = 0;
    uint32_t cmat8_lds_base_ = UINT32_MAX;
    // Thread arrays of simdgroup matrices and the size of one matrix in AIR.
    std::unordered_map<const nir_variable *, uint32_t> matrix_arrays_;
    mutable std::unordered_map<const AirModule *, bool> matrix_modules_;
    uint32_t inline_depth_ = 0;
    uint32_t dynamic_cf_depth_ = 0;
    bool in_static_init_ = false;
    struct LocalPtrSlot {
        nir_variable *base_id_var = nullptr;
        nir_variable *offset_var = nullptr;
        nir_variable *null_var = nullptr;
        bool has_null_state = false;
        std::vector<PointerRef> bases;
    };

    std::map<std::pair<const AirModule *, uint32_t>, PointerRef> const_global_ptrs_;
    std::map<std::pair<uint64_t, uint64_t>, uint32_t> inline_sampler_slot_by_raw_;
    std::unordered_map<const nir_variable *, std::vector<uint32_t>> const_global_shadow_;
    std::unordered_map<const nir_variable *, std::unordered_map<uint64_t, LocalPtrSlot>> local_alloca_ptrs_;
    std::unordered_map<const nir_variable *, std::vector<uint64_t>> local_alloca_ptr_offsets_;
    std::unordered_set<const AirModule *> initialized_mods_;
    std::unordered_set<uint64_t> recorded_bindings_;
    bool module_has_device_writes_ = true;
    uint32_t cfg_ro_direct_dev_mask_ = 0u; // Direct Metal [[buffer(k)]] as=1 params proven CFG-unreachable from any device write
    bool has_pre_an_ = false;
    struct PromotedArgbufDynInfo {
        uint8_t dyn_buf_idx = 0xFFu;
        uint16_t dyn_byte_off = 0u;
        uint32_t max_bytes = 0u;
        uint8_t ssbo_mode = 0u; // 0 = UBO (ldc), 1 = u16_ssbo SSBO (TP ro_ssbo), 2 = u8_buf 1D texbuf (TP txf_1d), 3 = u16_ssbo SSBO (LSU ssbo_load)
    };
    uint32_t argbuf_ubo_slot_base_ = 200u;
    uint32_t next_direct_ubo_idx_ = 0u;
    uint32_t promoted_argbuf_bindless_count_ = 0u;
    uint64_t compact_slot_used_[4] = {};
    bool compact_slots_enabled_ = false;
    uint32_t compact_sampler_reserve_mask_lo16_ = 0u;
    uint32_t compact_tex_reserve_mask_lo16_ = 0u;
    uint32_t compact_direct_samp_slot_[16] = {
        160u, 161u, 162u, 163u, 164u, 165u, 166u, 167u,
        168u, 169u, 170u, 171u, 172u, 173u, 174u, 175u
    };
    std::unordered_map<uint32_t, PromotedArgbufDynInfo> promotable_argbuf_tp_loads_;
    std::unordered_map<uint32_t, uint32_t> promoted_load_slot_;
    std::unordered_map<uint32_t, bool> promoted_load_has_dyn_;
    std::unordered_map<uint32_t, uint8_t> promoted_load_ssbo_mode_;
    std::unordered_map<uint32_t, uint32_t> folded_argbuf_dyn_geps_; // gep_vid -> rem_idx_vid (0 = pure dyn offset -> +0)
    std::unordered_map<uint64_t, uint32_t> promoted_argbuf_tp_slots_;
    std::unordered_map<uint32_t, size_t> promoted_argbuf_tp_binding_idx_;
    std::unordered_map<nir_def *, nir_def *> promoted_u8_txf_u32_;

    void eliminate_redundant_u8_txf_casts();

    static bool disable_argbuf_tp_promote() {
        static const bool sOff = []() {
            const char *e1 = std::getenv("GM_AIR_DISABLE_ARGBUF_TP_PROMOTE");
            const char *e2 = std::getenv("GM_AIR_DISABLE_ARGBUF_UBO_PROMOTE");
            return (e1 && e1[0] != '\0' && e1[0] != '0') ||
                   (e2 && e2[0] != '\0' && e2[0] != '0');
        }();
        return sOff;
    }

    static bool disable_argbuf_tex_promote() {
        static const bool sOff = []() {
            const char *e = std::getenv("GM_AIR_DISABLE_ARGBUF_TEX_PROMOTE");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    static bool disable_as1_ubo_promote() {
        static const bool sOff = []() {
            const char *e = std::getenv("GM_AIR_DISABLE_AS1_UBO_PROMOTE");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    static bool disable_fs_dyn_as1_ubo() {
        static const bool sOff = []() {
            const char *e = std::getenv("GM_AIR_DISABLE_FS_DYN_AS1_UBO");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    static bool allow_ssbo_dyn_fold() {
        static const bool sOn = []() {
            const char *e = std::getenv("GM_AIR_ALLOW_SSBO_DYN_FOLD");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOn;
    }

    static bool disable_as1_ssbo_promote() {
        static const bool sOff = []() {
            const char *e = std::getenv("GM_AIR_DISABLE_AS1_SSBO_PROMOTE");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    static bool disable_as1_u8_texbuf() {
        static const bool sOff = []() {
            const char *en = std::getenv("GM_AIR_ENABLE_AS1_U8_TEXBUF");
            if (en && en[0] != '\0' && en[0] != '0') return false;
            const char *e = std::getenv("GM_AIR_DISABLE_AS1_U8_TEXBUF");
            if (e && e[0] == '0' && e[1] == '\0') return false;
            // v338 default: route read-only u8 as=1 tables (e.g. SNL blue-noise/Sobol LUTs)
            // through u16_ssbo SSBO (`ro_ssbo`) instead of u8_buf texbuf (`txf_1d`),
            // eliminating 72 `alias.tex` ops and enabling known-bits + CSE 2x fetch merging.
            return true;
        }();
        return sOff;
    }

    static bool disable_devwr_ro_ssbo() {
        static const bool sOff = []() {
            const char *e = std::getenv("GM_AIR_DISABLE_DEVWR_RO_SSBO");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    static uint32_t fs_as1_max_tex_ops() {
        static const uint32_t sLim = []() -> uint32_t {
            const char *e = std::getenv("GM_AIR_AS1_FS_MAX_TEX_OPS");
            if (!e || !e[0]) return 0u;
            const long v = std::strtol(e, nullptr, 10);
            return (v < 0) ? 0u : static_cast<uint32_t>(v);
        }();
        return sLim;
    }

    static bool argbuf_ubo_no_sub32() {
        static const bool sNoSub32 = []() {
            const char *e = std::getenv("GM_AIR_UBO_PROMOTE_NO_SUB32");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sNoSub32;
    }

    static bool log_argbuf_ubo() {
        static const bool sLog = []() {
            const char *e = std::getenv("NM_LOG_ARGBUF_UBO");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sLog;
    }

    static bool log_argbuf_ubo_verbose() {
        static const bool sVerbose = []() {
            const char *e = std::getenv("NM_LOG_ARGBUF_UBO");
            return e && e[0] >= '2';
        }();
        return sVerbose;
    }

    static bool disable_direct_ubo() {
        static const bool sOff = []() {
            const char *e = std::getenv("GM_AIR_DISABLE_DIRECT_UBO");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    bool can_use_direct_ubo() const {
        return false;
    }

    uint32_t alloc_direct_ubo_idx() {
        if (!can_use_direct_ubo() || next_direct_ubo_idx_ >= 0u) {
            return UINT32_MAX;
        }
        const uint32_t idx = next_direct_ubo_idx_++;
        b_.shader->info.num_ubos = std::max(b_.shader->info.num_ubos, static_cast<uint8_t>(idx + 1u));
        return idx;
    }

    static bool disable_compact_slots() {
        static const bool sOff = []() {
            const char *e = std::getenv("GM_AIR_DISABLE_COMPACT_SLOTS");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    bool can_compact_bindless_slots() const {
        return false;
    }

    void reset_compact_slot_allocator(bool enable) {
        compact_slots_enabled_ = enable;
        std::memset(compact_slot_used_, 0, sizeof(compact_slot_used_));
        compact_sampler_reserve_mask_lo16_ = 0u;
        compact_tex_reserve_mask_lo16_ = 0u;
        for (uint32_t s = 0u; s < 16u; ++s) {
            compact_direct_samp_slot_[s] = 160u + s;
        }
        // Always reserve slot 31 (internal buffer VA table) and 192..199 (FB_FETCH range).
        mark_compact_slot_used(31u);
        for (uint32_t s = 192u; s < 200u; ++s) {
            mark_compact_slot_used(s);
        }
    }

    void mark_compact_slot_used(uint32_t slot) {
        if (slot < 256u) {
            compact_slot_used_[slot >> 6u] |= (1ULL << (slot & 63u));
        }
    }

    bool is_compact_slot_used(uint32_t slot) const {
        return (slot < 256u) && ((compact_slot_used_[slot >> 6u] & (1ULL << (slot & 63u))) != 0ULL);
    }

    uint32_t alloc_compact_slot_range(uint32_t lo, uint32_t hi, uint32_t skip_lo16_mask = 0u) {
        for (uint32_t s = lo; s <= hi; ++s) {
            if (s < 16u && (((skip_lo16_mask >> s) & 1u) != 0u)) continue;
            if (!is_compact_slot_used(s)) {
                mark_compact_slot_used(s);
                return s;
            }
        }
        return UINT32_MAX;
    }

    // Priority allocator for compact bindless immediate (tex_idx < 16 && samp_idx < 16 -> zero mova1!).
    // priority: 2 = sampler (highest: shared across many sam ops), 1 = texture, 0 = isam buffer (u8/ssbo).
    uint32_t alloc_compact_cat5_slot(int priority);

    // Non-Cat5 descriptors (UBOs via ubo_load and LSU ssbo_load support 8-bit imm 0..255 with zero mova1):
    // allocate from 16..30 first so 0..15 stays available for Cat5 samplers/textures/isam!
    uint32_t alloc_compact_non_cat5_slot() {
        uint32_t s = alloc_compact_slot_range(16u, 30u);
        if (s != UINT32_MAX) return s;
        s = alloc_compact_slot_range(32u, 159u);
        if (s != UINT32_MAX) return s;
        s = alloc_compact_slot_range(200u, 231u);
        if (s != UINT32_MAX) return s;
        return alloc_compact_slot_range(0u, 15u,
                                        compact_sampler_reserve_mask_lo16_ | compact_tex_reserve_mask_lo16_);
    }

    bool can_promote_argbuf_tp_in_stage() const {
        return false;
    }

    uint32_t get_or_alloc_argbuf_tp_slot(uint32_t argbuf_metal_index,
                                         uint32_t field_byte_off,
                                         uint32_t ptr_addr_space,
                                         uint8_t dyn_buf_idx = 0xFFu,
                                         uint16_t dyn_byte_off = 0u,
                                         uint32_t max_bytes = 0u,
                                         uint8_t ssbo_mode = 0u);

    void analyze_promotable_argbuf_tp_loads(const AirFunction &fn,
                                            const std::unordered_map<uint32_t, AirVal> &vals,
                                            bool is_entry);

    bool ptr_base_matches_result_ptr_type(const PointerRef &base, uint32_t res_ptr_tid) const;

    static bool can_scalar_load_from_ptr(const PointerRef &p, int depth = 0);
    bool unwrap_resource_array_type(uint32_t tid,
                                    uint32_t &out_count,
                                    uint32_t &out_elem_tid,
                                    bool &out_wrapped_struct) const;

    PointerRef make_resource_array_elem(const PointerRef &arr_ptr,
                                        uint32_t elem_idx,
                                        uint32_t pointee_tid,
                                        bool emit_zero_off = true) {
        PointerRef ep = arr_ptr;
        ep.is_resource_array_ptr = false;
        ep.array_length = 1u;
        ep.metal_index = arr_ptr.metal_index + elem_idx;
        ep.desc_slot = arr_ptr.desc_slot + elem_idx;
        if (pointee_tid) ep.pointee_tid = pointee_tid;
        ep.byte_offset = emit_zero_off ? nir_imm_int(&b_, 0) : nullptr;
        return ep;
    }

    PointerRef resolve_resource_array_ptr_load(const PointerRef &arr_ptr, nir_def *off, uint32_t pointee_tid);

    void collect_type_ptr_offsets(uint32_t tid,
                                  uint64_t base_off,
                                  std::vector<uint64_t> &out,
                                  uint32_t depth = 0) const;

    PointerRef combine_selected_ptrs(nir_def *cond,
                                     const PointerRef &t,
                                     const PointerRef &f,
                                     uint32_t ptid);

    PointerRef load_local_ptr_slot(const LocalPtrSlot &lps, uint32_t ptid);

    bool store_local_ptr_slot(LocalPtrSlot &lps, const PointerRef &p, nir_def *cond);

    nir_def *eval_ptr_null_flag_rec(const PointerRef &p) {
        if (p.null_tex_cond) return p.null_tex_cond;
        if (p.kind == PtrKind::Selected && p.sel_cond && p.sel_true && p.sel_false) {
            return nir_bcsel(&b_, p.sel_cond, eval_ptr_null_flag_rec(*p.sel_true), eval_ptr_null_flag_rec(*p.sel_false));
        }
        return nir_imm_bool(&b_, p.is_null_tex || p.kind == PtrKind::Invalid);
    }

    bool resolve_ptr_base_id_rec(const PointerRef &p,
                                 const std::vector<PointerRef> &bases,
                                 nir_def *&out_id);

    PointerRef build_selected_ptr_tree_rec(const std::vector<PointerRef> &bases,
                                           size_t lo, size_t hi,
                                           nir_def *bid,
                                           nir_def *bo,
                                           uint32_t pointee_tid);

    bool eval_static_global_u32(uint32_t gvid, uint32_t &out_val) const;

    bool fail(GmAirStatus st, const std::string &msg) {
        if (status_ == GM_AIR_OK) {
            status_ = st;
            err_ = msg;
        }
        return false;
    }

    nir_def *threadgroup_offset(const PointerRef &ptr, nir_def *off) {
        if (ptr.dyn_shared_base) {
            return nir_iadd(&b_, off, ptr.dyn_shared_base);
        }
        return (ptr.shared_base != 0u)
                   ? nir_iadd_imm(&b_, off, static_cast<int>(ptr.shared_base))
                   : off;
    }

    bool finalize_dynamic_threadgroup_layout();

    bool type_uses_bfloat_rec(uint32_t tid, std::unordered_set<uint32_t> &vis, int depth) const;

    bool type_uses_bfloat(uint32_t tid) const {
        std::unordered_set<uint32_t> vis;
        return type_uses_bfloat_rec(tid, vis, 0);
    }

    bool is_bfloat_type(uint32_t tid) const {
        if (!cur_mod_ || tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Vector) return is_bfloat_type(t.elem_type);
        return t.kind == TypeKind::BFloat16;
    }

    uint32_t nir_bit_size_for_scalar(const AirType &t) const;

    bool is_fp_type(uint32_t tid) const {
        if (tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Vector) return is_fp_type(t.elem_type);
        return t.kind == TypeKind::Half || t.kind == TypeKind::BFloat16 ||
               t.kind == TypeKind::Float || t.kind == TypeKind::Double;
    }

    bool is_wide_vector_type(uint32_t tid) const {
        if (!cur_mod_ || tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind != TypeKind::Vector || t.count <= 16u || t.count > 256u) return false;
        uint32_t enc = 1u, ebs = 32u;
        bool efp = false;
        return get_vec_info(t.elem_type, enc, ebs, efp) && enc == 1u;
    }

    bool get_vec_info(uint32_t tid, uint32_t &ncomp, uint32_t &bit_size, bool &is_fp) const;

    const struct glsl_type *glsl_type_for(uint32_t tid) const;

    nir_alu_type nir_alu_type_for(uint32_t tid) const {
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!get_vec_info(tid, nc, bs, fp)) return nir_type_uint32;
        if (fp) return static_cast<nir_alu_type>(nir_type_float | bs);
        return static_cast<nir_alu_type>(nir_type_uint | bs);
    }

    nir_variable *create_temp_var(const struct glsl_type *gt, const char *prefix) {
        char name[64];
        std::snprintf(name, sizeof(name), "%s_%u", prefix, next_temp_id_++);
        return nir_local_variable_create(b_.impl, gt, name);
    }

    uint32_t stage_desc_set() const {
        return (entry_.stage == AirStage::Fragment && opts_.fs_desc_set_1) ? 1u : 0u;
    }

    nir_def *make_bindless_handle(uint32_t desc_set, uint32_t desc_slot) {
        struct _nir_vulkan_resource_index_indices idx{};
        idx.desc_set = desc_set;
        idx.binding = 0u;
        return _nir_build_vulkan_resource_index(&b_, 1, 32,
                                                nir_imm_int(&b_, static_cast<int>(desc_slot)), idx);
    }

    nir_def *make_bindless_handle_dynamic(uint32_t desc_set, nir_def *desc_slot) {
        nir_def *slot = as_u32(desc_slot);
        if ((desc_set == kGmDescSetTier2Textures || desc_set == kGmDescSetTier2Samplers)) {
            meta_.uses_tier2_heap = true;
            if (compiler_opts_.tier2_desc_heap_count > 0u) {
                slot = nir_umin(&b_, slot,
                                nir_imm_int(&b_, static_cast<int>(compiler_opts_.tier2_desc_heap_count - 1u)));
            }
        }
        struct _nir_vulkan_resource_index_indices idx{};
        idx.desc_set = desc_set;
        idx.binding = 0u;
        return _nir_build_vulkan_resource_index(&b_, 1, 32, slot, idx);
    }

    static bool legacy_v34_mode() {
        static const bool sLegacy = []() {
            const char *e = std::getenv("GM_AIR_LEGACY_V34");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sLegacy;
    }

    static bool is_nonneg_gep_index(nir_def *d, int depth = 0);

    nir_def *effective_global_va(const PointerRef &p);

    bool can_materialize_buffer_va(const PointerRef &p) const {
        if (p.kind == PtrKind::GlobalAddr) return true;
        if (entry_.stage == AirStage::Compute &&
            (p.kind == PtrKind::DeviceBuffer || p.kind == PtrKind::ConstantBuffer ||
             p.kind == PtrKind::ArgumentBuffer) &&
            p.metal_index < 31u) {
            return true;
        }
        return false;
    }

    nir_def *materialize_buffer_va(const PointerRef &p);

    nir_def *make_tex_bindless_handle(const PointerRef &p) {
        if (p.kind == PtrKind::GlobalAddr) {
            return make_bindless_handle_dynamic(2u, nir_u2u32(&b_, effective_global_va(p)));
        }
        return make_bindless_handle(stage_desc_set(), p.desc_slot);
    }

    nir_def *make_sampler_bindless_handle(const PointerRef &p) {
        if (p.kind == PtrKind::GlobalAddr) {
            return make_bindless_handle_dynamic(3u, nir_u2u32(&b_, effective_global_va(p)));
        }
        return make_bindless_handle(stage_desc_set(), p.desc_slot);
    }

    static void parse_tex_dim_from_intrinsic(const std::string &name, uint32_t &dim, bool &is_array);

    static void parse_tex_type_from_opaque_name(const std::string &name, uint32_t &dim,
                                                bool &is_array, bool &is_depth);

    nir_def *as_u32(nir_def *v) {
        if (!v) return nir_imm_int(&b_, 0);
        if (v->bit_size == 32) return v;
        if (v->bit_size == 1) return nir_b2i32(&b_, v);
        return nir_u2u32(&b_, v);
    }

    nir_def *as_i32_sext(nir_def *v) {
        if (!v) return nir_imm_int(&b_, 0);
        if (v->bit_size == 32) return v;
        if (v->bit_size == 1) return nir_bcsel(&b_, v, nir_imm_int(&b_, -1), nir_imm_int(&b_, 0));
        if (v->bit_size < 32) return nir_i2i32(&b_, v);
        return nir_u2u32(&b_, v);
    }

    nir_def *resize_vec(nir_def *v, uint32_t target_comps) {
        if (!v || v->num_components == target_comps) return v;
        nir_def *lanes[16];
        for (uint32_t i = 0; i < target_comps; ++i) {
            if (i < v->num_components) lanes[i] = nir_channel(&b_, v, i);
            else lanes[i] = nir_imm_zero(&b_, 1, v->bit_size);
        }
        return nir_vec(&b_, lanes, target_comps);
    }

    nir_def *cast_sysval_to_type(nir_def *v, uint32_t dst_tid);

    void record_binding(uint32_t kind, const AirArgMeta &arg, uint32_t desc_slot,
                        uint32_t desc_set_override = UINT32_MAX);

    bool bind_single_entry_arg(const AirArgMeta &arg,
                               uint32_t tid,
                               std::unordered_set<uint32_t> &explicit_frag_vars,
                               uint32_t &next_frag_var,
                               uint32_t &next_vert_attr,
                               AirVal &av,
                               bool allow_compact_slot = false);

    // Pre-scan an unbounded addrspace(2) read-only buffer argument (e.g. MoltenVK/DXVK
    // buffer(19) spvDynamicOffsets with buffer_size == 0): if every derived pointer in `fn`
    // is a constant non-negative byte-offset GEP/BitCast/AddrSpaceCast feeding only Loads
    // within 64 KiB (never stored, escaped, or dynamically indexed), infer its tight 16B-aligned
    // byte size so it lowers to UBO `ubo_load` (shared regs instead of GPRs, enabling EARLYPREAMBLE
    // and ldg.k base rematerialization) instead of `ro_ssbo` SSBO loads.
    bool infer_const_addrspace2_buffer_size(const AirFunction &fn,
                                            uint32_t arg_vid,
                                            uint32_t &out_size) const;

    bool bind_entry_args(const AirFunction &fn, std::unordered_map<uint32_t, AirVal> &vals);

    const GmAirTensorSlotInfo *find_tensor_slot(uint32_t metal_index) const {
        for (const auto &slot : tensor_slots_) {
            if (slot.metal_index == metal_index) return &slot;
        }
        return nullptr;
    }

    AirVal make_zero_val(uint32_t tid);

    nir_def *make_scalar_const_float(uint32_t tid, uint64_t raw_bits);

    AirVal materialize_constant(const AirFunction &fn, const AirConstant &c);

    PointerRef materialize_global_ptr(uint32_t val_id, const AirGlobalVar &gv);

    void flatten_const_to_words(const AirConstant &c, std::vector<uint32_t> &words, uint32_t byte_off) const;

    std::unordered_map<uint32_t, AirVal> empty_map_;

    AirVal get_val(const AirFunction &fn,
                   const std::unordered_map<uint32_t, AirVal> &vals,
                   uint32_t val_id);

    nir_def *load_func_constant(uint32_t fc_index, uint32_t dst_tid, nir_def *byte_offset);

    bool compute_gep(const AirFunction &fn,
                     const std::unordered_map<uint32_t, AirVal> &vals,
                     const PointerRef &base,
                     uint32_t src_elem_tid,
                     const std::vector<uint32_t> &idx_val_ids,
                     uint32_t result_ptr_tid,
                     AirVal &out);

    nir_def *load_from_word_array(nir_variable *var, nir_def *byte_off, uint32_t dst_tid);

    void store_to_word_array(nir_variable *var, nir_def *byte_off, nir_def *val, uint32_t val_tid);

    bool resolve_argbuf_ptr_field(const PointerRef &ab_ptr,
                                  uint32_t byte_off,
                                  uint32_t res_ptr_tid,
                                  PointerRef &out_ptr,
                                  bool record_meta);

    nir_def *try_fold_const_global_load(nir_variable *var, nir_def *byte_off, uint32_t res_tid);

    bool lower_load(const PointerRef &ptr, uint32_t res_tid, uint32_t align, AirVal &out,
                    uint32_t load_val_id = 0u,
                    enum gl_access_qualifier extra_access = static_cast<enum gl_access_qualifier>(0));

    static bool ptr_tree_is_dead_or_null(const PointerRef &p, int depth = 0);

    static bool ptr_tree_has_scalar_readable_leaf(const PointerRef &p, int depth = 0);

    static bool ptr_tree_has_writable_leaf(const PointerRef &p, int depth = 0);

    bool lower_store(const PointerRef &ptr, const AirVal &val, uint32_t align,
                     enum gl_access_qualifier extra_access = static_cast<enum gl_access_qualifier>(0));

    bool lower_cast_val(const AirVal &src, uint32_t dst_tid, uint32_t opcode, AirVal &out);

    nir_def *lower_air_convert(const std::string &name, nir_def *src);

    nir_atomic_op map_atomic_op(const std::string &op_str, bool is_signed, bool is_fp) {
        if (op_str == "add") return is_fp ? nir_atomic_op_fadd : nir_atomic_op_iadd;
        if (op_str == "xchg" || op_str == "exchange") return nir_atomic_op_xchg;
        if (op_str == "and") return nir_atomic_op_iand;
        if (op_str == "or")  return nir_atomic_op_ior;
        if (op_str == "xor") return nir_atomic_op_ixor;
        if (op_str == "min") return is_fp ? nir_atomic_op_fmin : (is_signed ? nir_atomic_op_imin : nir_atomic_op_umin);
        if (op_str == "max") return is_fp ? nir_atomic_op_fmax : (is_signed ? nir_atomic_op_imax : nir_atomic_op_umax);
        return nir_atomic_op_iadd;
    }

    bool lower_atomic_rmw(const PointerRef &ptr,
                          nir_atomic_op aop,
                          nir_def *val,
                          bool force_local,
                          nir_def *&out_def,
                          enum gl_access_qualifier extra_access = ACCESS_COHERENT);

    bool lower_atomic_cmpxchg(const PointerRef &ptr,
                              nir_def *cmp,
                              nir_def *nw,
                              bool force_local,
                              nir_def *&out_def,
                              enum gl_access_qualifier extra_access = ACCESS_COHERENT);

    bool lower_texture_call(const std::string &name,
                            const AirInst &inst,
                            const std::vector<AirVal> &args,
                            AirVal &out);

    const AirFunction *cur_fn_ = nullptr;
    std::unordered_map<const AirFunction *, std::unordered_set<uint32_t>> texture_feedback_uses_;
    // CFG shape of the function being lowered (diagnostics only)
    bool cur_fn_is_dag_ = true;
    uint32_t cur_fn_live_bbs_ = 0;
    uint32_t cur_fn_total_bbs_ = 0;

// Explicit single-sample compute imageblocks share the workgroup's local
// memory. Dispatch constants give them a disjoint range after static and
// dynamically-sized threadgroup allocations.
nir_def *imageblock_parameter(unsigned field) {
    uses_buffer_va_table_ = true;
    meta_.uses_stage_table = true;
    nir_def *table=make_bindless_handle(stage_desc_set(), kGmStageTableSlot);
    struct _nir_load_ubo_indices idx{};
    idx.align_mul=4;
    idx.range=kGmStageTableTotalBytes;
    return _nir_build_load_ubo(&b_,1,32,table,nir_imm_int(&b_,static_cast<int>(kGmStageTableImageblockBase + 4u * field)),idx);
}

/* Variable arguments of the call being inlined, for os_log. */
std::vector<AirVal> va_args_;
bool module_logs() const { return cur_mod_->find_function_by_name("air.os_log") != nullptr; }
nir_def *log_pointer(const AirVal &v);
bool lower_os_log(const std::vector<AirVal> &args);

bool lower_imageblock_call(const std::string &name, const AirInst &inst,
                           const std::vector<AirVal> &args, AirVal &out);

    bool configure_mesh_object_tess_tile_stage(mesa_shader_stage &stage);
    void apply_stage_info_post_init(mesa_shader_stage stage);
    bool bind_mesh_tess_tile_arg(const AirArgMeta &arg, uint32_t tid, AirVal &av);
    nir_def *stage_input_word(uint32_t table_offset);
    bool bind_kernel_stage_input(uint32_t attribute, uint32_t tid, AirVal &av);
    bool lower_mesh_object_call(const std::string &name, const AirInst &inst,
                                const std::vector<AirVal> &args, AirVal &out, bool &handled);
    bool lower_tile_imageblock_ext(const std::string &name, const AirInst &inst,
                                   const std::vector<AirVal> &args, AirVal &out, bool &handled);
    bool lower_task_payload_load(const PointerRef &ptr, uint32_t res_tid, uint32_t align, AirVal &out);
    bool lower_task_payload_store(const PointerRef &ptr, const AirVal &val, uint32_t align);
    bool lower_patch_cp_load(const PointerRef &ptr, uint32_t res_tid, AirVal &out);
    bool lower_control_point_call(const AirInst &inst, const std::vector<AirVal> &args, AirVal &out);
    std::vector<uint32_t> control_point_locations_;


    bool lower_intrinsic_call(const std::string &name,
                              const AirInst &inst,
                              const std::vector<AirVal> &args,
                              AirVal &out);
    bool lower_wmma_or_tensor_intrinsic(const std::string &name, const std::string &op, const AirInst &inst, const std::vector<AirVal> &args, AirVal &out, bool &handled);
    bool lower_tensor_ops_call(const std::string &name, const AirInst &inst, const std::vector<AirVal> &args,
                               AirVal &out, bool &handled);
    bool validate_rt_options();
    bool bind_rt_arg(const AirArgMeta &arg, uint32_t tid, AirVal &av);
    bool lower_rt_intrinsic(const std::string &name, const std::string &op, const AirInst &inst,
                            const std::vector<AirVal> &args, AirVal &out, bool &handled);
    bool lower_icb_render_intrinsic(const std::string &name, const std::string &op,
                                    const std::vector<AirVal> &args, AirVal &out, bool &handled);
    bool lower_icb_compute_intrinsic(const std::string &name, const std::string &op,
                                     const AirInst &inst, const std::vector<AirVal> &args,
                                     AirVal &out, bool &handled);
    bool lower_rt_indirect_fn_call(const PointerRef &fp, const AirInst &inst,
                                   const std::vector<AirVal> &cargs, AirVal &out_ret);
    nir_def *load_stage_table_slot_va(uint32_t slot);
    nir_def *load_vft_remap_target_id(uint32_t loc, nir_def *slot_idx);
    nir_def *load_vft_table_private_buf_va(uint32_t table_loc, uint32_t buf_slot);
    bool validate_linked_function_groups();
    nir_def *resolve_rt_sidecar_blas_va(nir_def *slot_va, nir_deref_instr *rq);
    void emit_rt_sidecar_curve_intersect(nir_def *sidecar_va,
                                         nir_def *geom_idx,
                                         nir_def *prim_id,
                                         nir_def *ro,
                                         nir_def *rd,
                                         nir_def *tmin,
                                         nir_def *tmax_cur,
                                         nir_def *&out_hit,
                                         nir_def *&out_t,
                                         nir_def *&out_u,
                                         nir_def *&out_seg_id);
    void emit_rt_sidecar_motion_intersect(nir_def *sidecar_va,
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
                                          nir_def *&out_is_tri);
    struct RtMotionTlasEvalResult {
        nir_def *valid = nullptr;
        nir_def *blas_bda = nullptr;
        nir_def *child_sc_va = nullptr;
        nir_def *options = nullptr;
        nir_def *local_ro = nullptr;
        nir_def *local_rd = nullptr;
        nir_def *otw_cols[4] = {nullptr, nullptr, nullptr, nullptr};
        nir_def *wto_cols[4] = {nullptr, nullptr, nullptr, nullptr};
    };
    void emit_rt_sidecar_motion_tlas_eval(nir_def *rtmt_va,
                                          nir_def *inst_id,
                                          nir_def *world_ro,
                                          nir_def *world_rd,
                                          nir_def *cull_mask,
                                          nir_def *motion_time,
                                          RtMotionTlasEvalResult &out);
    uint32_t rt_indirect_call_counter_ = 0;

    bool emit_stage_outputs(const AirVal &ret_val) {
        return emit_stage_outputs_list(entry_.outputs, ret_val);
    }

    bool emit_stage_outputs_list(const std::vector<AirOutputMeta> &outputs_list, const AirVal &ret_val);

    bool lower_non_term_inst(const AirFunction &fn,
                             const AirInst &inst,
                             std::unordered_map<uint32_t, AirVal> &vals);

    static void remap_val_types(AirVal &v, const AirModule &dst_mod, uint32_t dst_tid);

    bool inline_call_target(const AirModule &target_mod,
                            const AirFunction &target_fn,
                            const std::vector<AirVal> &cargs,
                            uint32_t caller_ret_tid,
                            AirVal &out_ret,
                            const std::unordered_map<uint32_t, GmAirFuncConstBinding> *callee_fcs);

    bool resolve_stitch_callee(const GmAirStitchGraphDef &graph,
                               const std::string &raw_name,
                               const AirModule *&out_mod,
                               const AirFunction *&out_fn,
                               const std::unordered_map<uint32_t, GmAirFuncConstBinding> *&out_fcs,
                               const GmAirStitchGraphDef *&out_sub_graph) const;

    bool inline_stitch_graph(const GmAirStitchGraphDef &graph,
                             const std::vector<AirVal> &inputs,
                             const AirModule *caller_mod,
                             uint32_t caller_ret_tid,
                             AirVal &out_ret,
                             const AirModule **out_ret_mod,
                             uint32_t *out_ret_tid);

    GmAirNirOutput run_standalone_stitch();

    // Unified recursive spill/reload slot for cross-BB values, PHIs, and multi-exit returns
    // (SSA, Pointer, or arbitrarily nested Struct/Array aggregates; multi-exit pointer return & nested aggregate return).
    // Mesa's nir_lower_vars_to_ssa converts all of these temp vars back into pure SSA!
    struct SpillSlot {
        uint32_t type_id = 0;
        bool is_ptr_offset = false;
        bool is_agg = false;
        bool is_cmat = false;
        bool has_ptr_tmpl = false;
        bool has_null_state = false;
        bool cmat_is_signed = false;
        nir_variable *var = nullptr;            // SSA value or Pointer byte_offset
        nir_variable *cmat_var = nullptr;       // set for hardware products; other matrices are a vec2 in var
        enum glsl_base_type cmat_elem = GLSL_TYPE_FLOAT;
        nir_variable *global_va_var = nullptr;  // optional u64 GPU VA for PtrKind::GlobalAddr
        nir_variable *null_tex_var = nullptr;   // optional i1 for Pointer/Texture null state or Selected cond
        nir_variable *base_id_var = nullptr;    // optional u32 base selector for multi-base Pointer PHIs/spills
        PointerRef ptr_tmpl{};                  // local template for pointer fields inside nested aggregates / returns
        std::vector<nir_variable *> tree_vars;  // conditions and addresses below the root of a Selected pointer
        std::vector<PointerRef> multi_bases;    // distinct active storage bases when base_id_var != nullptr
        std::vector<SpillSlot> agg_children;    // recursive child slots for nested Struct/Array aggregates
    };

    bool simd_matrix_elem(uint32_t type_id, enum glsl_base_type &elem) const;
    bool is_simd_matrix_type(uint32_t type_id) const;
    bool simd_matrix_call(const AirFunction &callee, enum glsl_base_type &elem, bool &hardware) const;
    nir_variable *create_cmat_accumulator(enum glsl_base_type elem, enum glsl_cmat_use use, const char *label);
    nir_def *simd_matrix_staging();
    void clear_simd_matrix_staging();
    nir_def *simd_matrix_lane(const AirVal &v);
    nir_variable *simd_matrix_cmat(const AirVal &v, enum glsl_base_type elem, enum glsl_cmat_use use);
    nir_def *simd_matrix_product(const AirVal &a, const AirVal &b, nir_def *sum);
    nir_def *simd_matrix_memory(const std::vector<AirVal> &args, size_t pointer, nir_def *store, unsigned bits);
    bool lower_simd_matrix(const std::string &name, const AirInst &inst, const std::vector<AirVal> &args, AirVal &out);
    bool simd_matrix_array(uint32_t type_id, uint64_t &count, uint32_t &matrix_type) const;
    nir_def *simd_matrix_array_offset(uint32_t stride, nir_def *offset, nir_def *&owned);

    bool create_spill_slot_rec(uint32_t tid, const char *prefix, SpillSlot &out, uint32_t &leaf_budget, int depth);

    bool create_spill_slot(uint32_t tid, const char *prefix, SpillSlot &out) {
        uint32_t budget = 1024u;
        return create_spill_slot_rec(tid, prefix, out, budget, 0);
    }

    struct PrePtrSummary {
        PointerRef tmpl{};
        bool has_tmpl = false;
        std::vector<PointerRef> bases;
        bool maybe_null = false;
    };

    struct CalleePrepassMemo {
        std::unordered_map<uint32_t, PointerRef> ret_ptr_templates;
        std::unordered_map<uint32_t, std::vector<PointerRef>> ret_ptr_multi_bases;
        std::unordered_set<uint32_t> ret_ptr_maybe_null;
        std::unordered_map<uint32_t, std::map<std::vector<uint32_t>, PrePtrSummary>> ret_agg_ptr_fields;
    };

    struct PreAllocaState {
        uint32_t next_synth_id = 1u;
        uint64_t mutations = 0u;
        uint64_t any_mut_gen = 0u;
        uint64_t cycles_seen = 0u;
        uint64_t callee_calls = 0u;
        std::unordered_map<uint64_t, uint64_t> alloca_ver;
        std::unordered_map<uint64_t, std::unordered_map<uint64_t, PrePtrSummary>> slot_summaries;
        std::unordered_map<uint64_t, PrePtrSummary> all_summaries;
        std::unordered_set<uint64_t> has_dyn_store;
        std::unordered_map<std::string, CalleePrepassMemo> callee_memo;
    };

    static void append_u64_sig(std::string &out, uint64_t v) {
        const char *bytes = reinterpret_cast<const char *>(&v);
        out.append(bytes, sizeof(v));
    }

    static void append_ptr_ref_sig(std::string &out, const PointerRef &p, uint32_t depth = 0u);

    static void append_pre_summary_sig(std::string &out, const PrePtrSummary &sum) {
        append_u64_sig(out, (sum.has_tmpl ? 1ULL : 0ULL) | (sum.maybe_null ? 2ULL : 0ULL) |
                                (static_cast<uint64_t>(sum.bases.size()) << 8));
        if (sum.has_tmpl) append_ptr_ref_sig(out, sum.tmpl);
        for (const auto &b : sum.bases) append_ptr_ref_sig(out, b);
    }

    struct PrePtrAnalysis {
        std::unordered_map<uint32_t, PointerRef> ptr_templates;
        std::unordered_map<uint32_t, std::vector<PointerRef>> ptr_multi_bases;
        std::unordered_set<uint32_t> ptr_maybe_null;
        std::unordered_map<uint32_t, std::map<std::vector<uint32_t>, PrePtrSummary>> agg_ptr_fields;
    };

    static uint64_t pre_alloca_key(const PointerRef &p) {
        if (p.local_var != nullptr) {
            return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.local_var));
        }
        return (UINT64_C(1) << 63) | static_cast<uint64_t>(p.metal_index);
    }

    static bool is_synth_local_alloca(const PointerRef &p) {
        return p.kind == PtrKind::LocalAlloca && p.local_var == nullptr;
    }

    static bool is_better_ptr_tmpl(const PointerRef &cand, const PointerRef *cur) {
        if (cand.kind == PtrKind::Invalid) return false;
        if (!cur) return true;
        if (cur->kind == PtrKind::Invalid) return true;
        if (cur->is_null_tex && !cand.is_null_tex) return true;
        if (cur->kind == PtrKind::RayQuery && !cur->rq_var &&
            cand.kind == PtrKind::RayQuery && cand.rq_var) return true;
        if (cur->kind == PtrKind::IntersectionFuncPtr && cur->rt_table_slot_count == 0u &&
            cand.kind == PtrKind::IntersectionFuncPtr && cand.rt_table_slot_count > 0u) return true;
        return false;
    }

    static bool merge_pre_summary(PrePtrSummary &dst, const PrePtrSummary &src, bool &changed, bool filter_synth = false);

    bool compute_agg_path_byte_offset(uint32_t agg_tid,
                                      const std::vector<uint32_t> &path,
                                      uint64_t &out_off) const;

    void collect_agg_ptr_paths(uint32_t tid,
                               std::vector<uint32_t> &cur_path,
                               uint64_t cur_off,
                               std::vector<std::pair<std::vector<uint32_t>, uint64_t>> &out,
                               uint32_t depth = 0) const;

    void seed_pre_agg_from_airval(const AirVal &av,
                                  std::vector<uint32_t> &path,
                                  std::map<std::vector<uint32_t>, PrePtrSummary> &out,
                                  uint32_t depth = 0) const;

    void trace_const_ptr_chain(const AirFunction &fn,
                               uint32_t start_vid,
                               uint32_t fallback_pointee_tid,
                               uint64_t &out_bo,
                               bool &out_is_const,
                               uint32_t &out_root_vid) const;

    bool run_ptr_prepass(const AirFunction &fn,
                         PrePtrAnalysis &an,
                         PreAllocaState &alloca_state,
                         std::unordered_set<const AirFunction *> &visiting,
                         uint32_t depth);

    enum class SccpKind : uint8_t { Top = 0, Const = 1, Bottom = 2 };
    struct SccpVal {
        SccpKind kind = SccpKind::Top;
        uint64_t val = 0;
        uint32_t bit_size = 32;
    };
    struct SccpState {
        std::unordered_map<uint32_t, SccpVal> vals;
        std::vector<uint8_t> bb_exec;
        std::set<std::pair<uint32_t, uint32_t>> exec_edges;
        bool converged = false;
    };

    SccpVal eval_sccp_val(const AirFunction &fn,
                          const std::unordered_map<uint32_t, uint32_t> &def_bb,
                          const SccpState &st,
                          uint32_t vid) const;

    SccpState run_cfg_sccp(const AirFunction &fn,
                           const std::unordered_map<uint32_t, AirVal> &vals,
                           const std::unordered_map<uint32_t, uint32_t> &def_bb) const;

    bool lower_function(const AirFunction &fn,
                        std::unordered_map<uint32_t, AirVal> &vals,
                        bool is_entry,
                        AirVal &out_ret);
};

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
