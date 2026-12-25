// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Modular AIR-to-NIR lowering for Metal 3 Mesh/Object stages, Post-Tessellation
// Vertex (MESA_SHADER_TESS_EVAL), Tile / Imageblock compute shaders, and kernel stage input.
#include "gm_air_to_nir_internal.h"
#ifdef GM_AIR_HAS_MESA
#include "../gm_vertex_fetch.h"
#endif

namespace gm::air {
#ifdef GM_AIR_HAS_MESA
namespace detail {

namespace {

uint32_t mesh_topology_verts(AirMeshTopology topo) {
    switch (topo) {
        case AirMeshTopology::Point: return 1u;
        case AirMeshTopology::Line: return 2u;
        case AirMeshTopology::Triangle: return 3u;
        case AirMeshTopology::Unknown: return 3u;
    }
    return 3u;
}

mesa_prim mesh_topology_to_mesa_prim(AirMeshTopology topo) {
    switch (topo) {
        case AirMeshTopology::Point: return MESA_PRIM_POINTS;
        case AirMeshTopology::Line: return MESA_PRIM_LINES;
        case AirMeshTopology::Triangle: return MESA_PRIM_TRIANGLES;
        case AirMeshTopology::Unknown: return MESA_PRIM_TRIANGLES;
    }
    return MESA_PRIM_TRIANGLES;
}

} // namespace

/* A word of the kernel's stage table; the driver then fills in its stage input part. */
nir_def *AirToNirLowerer::stage_input_word(uint32_t table_offset) {
    uses_buffer_va_table_ = true;
    meta_.uses_stage_input = true;
    struct _nir_load_ubo_indices idx{};
    idx.align_mul = 4u;
    idx.range = table_offset + 4u;
    return _nir_build_load_ubo(&b_, 1, 32, make_bindless_handle(stage_desc_set(), kGmStageTableSlot),
                               nir_imm_int(&b_, static_cast<int>(table_offset)), idx);
}

/* One [[attribute(n)]] of a kernel's [[stage_in]]: fetched from its buffer at the thread's
 * position in the stage-in region, through the index buffer for the indexed steps. */
bool AirToNirLowerer::bind_kernel_stage_input(uint32_t attribute, uint32_t tid, AirVal &av) {
    const GmAirStageInput &input = opts_.stage_input;
    auto refuse = [&](const char *why) {
        return fail(GM_AIR_ERR_INVALID_ARGUMENT,
                    "[[stage_in]] attribute " + std::to_string(attribute) + ": " + why);
    };
    const GmAirStageInput::Attribute *attr = nullptr;
    for (const auto &a : input.attributes)
        if (a.index == attribute) attr = &a;
    if (!attr) return refuse("missing from the stage input descriptor");
    const GmAirStageInput::Layout *layout = nullptr;
    for (const auto &l : input.layouts)
        if (l.buffer_index == attr->buffer_index) layout = &l;
    if (!layout || attr->buffer_index >= 31u) return refuse("no layout for its buffer");
    uint32_t nc = 1, bs = 32;
    bool fp = false;
    get_vec_info(tid, nc, bs, fp);
    const gfx_detail::VertexEncoding enc = gfx_detail::vertex_encoding(attr->format);
    if (enc.components == 0u) return refuse("unsupported format");
    if (enc.integer() == fp) return refuse("the format does not convert to the argument type");

    auto table_word = [&](uint32_t offset) { return stage_input_word(offset); };
    auto buffer_va = [&](uint32_t slot) {
        return nir_pack_64_2x32_split(&b_, table_word(slot * 8u), table_word(slot * 8u + 4u));
    };
    auto buffer_length = [&](uint32_t slot) {
        return table_word(kGmStageTableBufferLengthBase + slot * 4u);
    };

    nir_def *element = nir_imm_int(&b_, 0);
    const GmAirStageInputStep step = layout->step;
    if (step != GM_AIR_STAGE_INPUT_CONSTANT) {
        const uint32_t axis = (step == GM_AIR_STAGE_INPUT_GRID_Y ||
                               step == GM_AIR_STAGE_INPUT_GRID_Y_INDEXED) ? 1u : 0u;
        element = nir_iadd(&b_, nir_channel(&b_, nir_load_global_invocation_id(&b_, 32), axis),
                           table_word(kGmStageTableStageInputOriginBase + axis * 4u));
        if (layout->step_rate > 1u) element = nir_udiv_imm(&b_, element, layout->step_rate);
        if (step == GM_AIR_STAGE_INPUT_GRID_X_INDEXED || step == GM_AIR_STAGE_INPUT_GRID_Y_INDEXED) {
            const uint32_t slot = input.index_buffer_index;
            if (slot >= 31u) return refuse("invalid index buffer");
            const uint32_t bytes = input.index_u32 ? 4u : 2u;
            nir_def *at = nir_imul_imm(&b_, nir_u2u64(&b_, element), bytes);
            nir_def *first = nir_imm_int(&b_, 0);
            nir_if *inside = nir_push_if(&b_, nir_uge(&b_, nir_u2u64(&b_, buffer_length(slot)),
                                                      nir_iadd_imm(&b_, at, bytes)));
            nir_def *index = nir_u2u32(&b_, nir_load_global(&b_, 1, bytes * 8u,
                                                           nir_iadd(&b_, buffer_va(slot), at),
                                                           .align_mul = bytes));
            nir_pop_if(&b_, inside);
            element = nir_if_phi(&b_, index, first);
        }
    }
    nir_def *stride = layout->dynamic_stride
                          ? table_word(kGmStageTableStageInputStrideBase + attr->buffer_index * 4u)
                          : nir_imm_int(&b_, static_cast<int>(layout->stride));
    nir_def *offset = nir_iadd_imm(
        &b_, nir_imul(&b_, nir_u2u64(&b_, element), nir_u2u64(&b_, stride)), attr->offset);
    nir_def *value = gfx_detail::emit_bounded_vertex_fetch(b_, attr->format, buffer_va(attr->buffer_index),
                                                           buffer_length(attr->buffer_index), offset);
    value = nir_trim_vector(&b_, value, std::min(nc, 4u));
    if (bs != 32u)
        value = fp ? nir_f2fN(&b_, value, bs)
                   : enc.kind == gfx_detail::VertexKind::Sint ? nir_i2iN(&b_, value, bs)
                                                               : nir_u2uN(&b_, value, bs);
    av.ssa = value;
    return true;
}

bool AirToNirLowerer::configure_mesh_object_tess_tile_stage(mesa_shader_stage &stage) {
    if (entry_.stage == AirStage::Vertex) {
        if (entry_.is_post_tess_vertex) {
            stage = MESA_SHADER_TESS_EVAL;
            meta_.is_post_tess_vertex = true;
            meta_.patch_type = static_cast<uint32_t>(
                entry_.patch_type == AirPatchType::None ? AirPatchType::Triangle : entry_.patch_type);
            meta_.patch_control_points =
                entry_.patch_control_points ? entry_.patch_control_points
                                            : (entry_.patch_type == AirPatchType::Quad ? 4u : 3u);
            if (meta_.patch_control_points > 32u) {
                return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                            "post-tessellation patch control points exceed 32");
            }
        } else {
            stage = MESA_SHADER_VERTEX;
        }
        return true;
    }
    if (entry_.stage == AirStage::Fragment) {
        stage = MESA_SHADER_FRAGMENT;
        return true;
    }
    if (entry_.stage == AirStage::Object) {
        if (entry_.object_payload_size > kGmGfx12MaxObjectPayloadBytes) {
            return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                        "object payload size exceeds GFX12 16 KiB task payload ring limit");
        }
        stage = MESA_SHADER_TASK;
        meta_.object_payload_size = entry_.object_payload_size;
        return true;
    }
    if (entry_.stage == AirStage::Mesh) {
        const uint32_t max_v = entry_.mesh_max_vertices ? entry_.mesh_max_vertices : 64u;
        const uint32_t max_p = entry_.mesh_max_primitives ? entry_.mesh_max_primitives : 64u;
        if (max_v > kGmGfx12MaxMeshVertices) {
            return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                        "mesh max_vertices=" + std::to_string(max_v) +
                            " exceeds GFX12 NGG hardware cap (256)");
        }
        if (max_p > kGmMetalMaxMeshPrimitives) {
            return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                        "mesh max_primitives=" + std::to_string(max_p) +
                            " exceeds Metal maximum (512)");
        }
        if (max_p > kGmGfx12MaxMeshPrimitives) {
            if (!opts_.allow_mesh_prim_split) {
                return fail(GM_AIR_ERR_BUDGET_EXCEEDED,
                            "mesh max_primitives=" + std::to_string(max_p) +
                                " exceeds GFX12 NGG 256-primitive hardware limit (enable allow_mesh_prim_split)");
            }
            const uint32_t passes = (max_p + kGmGfx12MaxMeshPrimitives - 1u) / kGmGfx12MaxMeshPrimitives;
            if (opts_.mesh_prim_pass_index >= passes) {
                return fail(GM_AIR_ERR_INVALID_ARGUMENT,
                            "mesh_prim_pass_index out of range for split mesh passes");
            }
            meta_.mesh_requires_prim_split = true;
            meta_.mesh_prim_split_passes = passes;
            mesh_prim_pass_base_ = opts_.mesh_prim_pass_index * kGmGfx12MaxMeshPrimitives;
            mesh_prim_pass_cap_ = std::min(kGmGfx12MaxMeshPrimitives, max_p - mesh_prim_pass_base_);
        } else {
            if (opts_.mesh_prim_pass_index != 0u) {
                return fail(GM_AIR_ERR_INVALID_ARGUMENT,
                            "non-zero mesh_prim_pass_index for non-split mesh shader");
            }
            meta_.mesh_requires_prim_split = false;
            meta_.mesh_prim_split_passes = 1u;
            mesh_prim_pass_base_ = 0u;
            mesh_prim_pass_cap_ = max_p;
        }
        mesh_max_verts_ = max_v;
        mesh_max_prims_total_ = max_p;
        mesh_verts_per_prim_ = mesh_topology_verts(entry_.mesh_topology);

        stage = MESA_SHADER_MESH;
        meta_.mesh_max_vertices = max_v;
        meta_.mesh_max_primitives = max_p;
        meta_.mesh_topology = static_cast<uint32_t>(
            entry_.mesh_topology == AirMeshTopology::Unknown ? AirMeshTopology::Triangle
                                                             : entry_.mesh_topology);
        meta_.object_payload_size = entry_.object_payload_size;
        meta_.mesh_has_object_stage = entry_.mesh_has_object_stage;
        return true;
    }
    if (entry_.stage == AirStage::Tile) {
        stage = MESA_SHADER_COMPUTE;
        meta_.is_tile_shader = true;
        return true;
    }
    stage = MESA_SHADER_COMPUTE;
    return true;
}

void AirToNirLowerer::apply_stage_info_post_init(mesa_shader_stage stage) {
    if (stage == MESA_SHADER_MESH) {
        b_.shader->info.mesh.max_vertices_out = static_cast<uint16_t>(mesh_max_verts_);
        b_.shader->info.mesh.max_primitives_out = static_cast<uint16_t>(mesh_prim_pass_cap_);
        b_.shader->info.mesh.primitive_type = mesh_topology_to_mesa_prim(entry_.mesh_topology);
        b_.shader->info.task_payload_size = entry_.object_payload_size;
    } else if (stage == MESA_SHADER_TASK) {
        b_.shader->info.task_payload_size =
            entry_.object_payload_size ? entry_.object_payload_size : 16u;
    } else if (stage == MESA_SHADER_TESS_EVAL) {
        b_.shader->info.tess._primitive_mode =
            (entry_.patch_type == AirPatchType::Quad) ? TESS_PRIMITIVE_QUADS
                                                      : TESS_PRIMITIVE_TRIANGLES;
        b_.shader->info.tess.tcs_vertices_out =
            static_cast<uint8_t>(meta_.patch_control_points ? meta_.patch_control_points : 3u);
        b_.shader->info.tess.spacing = TESS_SPACING_EQUAL;
        b_.shader->info.tess.ccw = true;
    }
}

bool AirToNirLowerer::bind_mesh_tess_tile_arg(const AirArgMeta &arg, uint32_t tid, AirVal &av) {
    switch (arg.kind) {
        case AirArgKind::PatchId: {
            if (b_.shader->info.stage != MESA_SHADER_TESS_EVAL) {
                return fail(GM_AIR_ERR_UNSUPPORTED_STAGE,
                            "patch_id is only valid in post-tessellation vertex stage");
            }
            av.ssa = cast_sysval_to_type(nir_load_primitive_id(&b_), tid);
            return true;
        }
        case AirArgKind::PositionInPatch: {
            if (b_.shader->info.stage != MESA_SHADER_TESS_EVAL) {
                return fail(GM_AIR_ERR_UNSUPPORTED_STAGE,
                            "position_in_patch is only valid in post-tessellation vertex stage");
            }
            uint32_t nc = 3, bs = 32;
            bool fp = true;
            get_vec_info(tid, nc, bs, fp);
            nir_def *tc = nir_load_tess_coord(&b_);
            if (nc < 3u)
                tc = nir_trim_vector(&b_, tc, nc);
            if (bs == 16u)
                tc = nir_f2f16(&b_, tc);
            av.ssa = tc;
            return true;
        }
        case AirArgKind::PatchControlPoint: {
            if (b_.shader->info.stage != MESA_SHADER_TESS_EVAL) {
                return fail(GM_AIR_ERR_UNSUPPORTED_STAGE,
                            "patch control point input requires post-tessellation vertex stage");
            }
            if (!arg.control_point_locations.empty()) {
                /* Read through the accessor function; the argument itself is only its handle. */
                control_point_locations_ = arg.control_point_locations;
                av.ssa = nir_imm_int(&b_, 0);
                return true;
            }
            const uint32_t loc = arg.has_location_index ? arg.location_index : 0u;
            if (tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer) {
                av.is_ptr = true;
                av.ptr.kind = PtrKind::PatchControlPoint;
                av.ptr.metal_index = loc;
                av.ptr.desc_slot = loc;
                av.ptr.pointee_tid = cur_mod_->types[tid].elem_type;
                av.ptr.byte_offset = nir_imm_int(&b_, 0);
                return true;
            }
            // Per-patch scalar/vector value input -> VARYING_SLOT_PATCH0 + loc
            uint32_t nc = 1, bs = 32;
            bool fp = true;
            get_vec_info(tid, nc, bs, fp);
            struct _nir_load_input_indices idx{};
            idx.base = static_cast<int>(loc);
            idx.range = 1;
            idx.component = 0;
            idx.dest_type = fp ? static_cast<nir_alu_type>(nir_type_float | 32u)
                               : static_cast<nir_alu_type>(nir_type_uint | 32u);
            idx.io_semantics.location = VARYING_SLOT_PATCH0 + loc;
            idx.io_semantics.num_slots = 1;
            nir_def *raw = _nir_build_load_input(&b_, nc, 32, nir_imm_int(&b_, 0), idx);
            if (bs == 16u)
                raw = fp ? nir_f2f16(&b_, raw) : nir_u2u16(&b_, raw);
            else if (bs == 8u)
                raw = nir_u2u8(&b_, raw);
            else if (bs == 1u)
                raw = nir_i2b(&b_, raw);
            av.ssa = raw;
            b_.shader->info.patch_inputs_read |= (1u << loc);
            return true;
        }
        case AirArgKind::ObjectPayload: {
            if (b_.shader->info.stage != MESA_SHADER_TASK &&
                b_.shader->info.stage != MESA_SHADER_MESH) {
                return fail(GM_AIR_ERR_UNSUPPORTED_STAGE,
                            "object_data payload is only valid in !air.object or !air.mesh");
            }
            av.is_ptr = true;
            av.ptr.kind = PtrKind::TaskPayload;
            av.ptr.address_space = arg.address_space;
            av.ptr.access = (b_.shader->info.stage == MESA_SHADER_TASK)
                                ? GM_AIR_ACCESS_READ_WRITE
                                : GM_AIR_ACCESS_READ;
            av.ptr.buffer_size = arg.type_size ? arg.type_size : meta_.object_payload_size;
            av.ptr.byte_offset = nir_imm_int(&b_, 0);
            if (tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer &&
                !cur_mod_->types[tid].is_opaque_ptr) {
                av.ptr.pointee_tid = cur_mod_->types[tid].elem_type;
            }
            return true;
        }
        case AirArgKind::MeshGridProperties: {
            if (b_.shader->info.stage != MESA_SHADER_TASK) {
                return fail(GM_AIR_ERR_UNSUPPORTED_STAGE,
                            "mesh_grid_properties is only valid in !air.object");
            }
            av.is_ptr = true;
            av.ptr.kind = PtrKind::MeshGridProps;
            return true;
        }
        case AirArgKind::Mesh: {
            if (b_.shader->info.stage != MESA_SHADER_MESH) {
                return fail(GM_AIR_ERR_UNSUPPORTED_STAGE,
                            "mesh handle argument is only valid in !air.mesh");
            }
            av.is_ptr = true;
            av.ptr.kind = PtrKind::MeshHandle;
            return true;
        }
        case AirArgKind::ThreadPosInTile: {
            av.ssa = cast_sysval_to_type(nir_load_local_invocation_id(&b_), tid);
            return true;
        }
        case AirArgKind::ThreadsPerTile: {
            av.ssa = cast_sysval_to_type(nir_load_workgroup_size(&b_), tid);
            return true;
        }
        case AirArgKind::ThreadIndexInTile: {
            av.ssa = cast_sysval_to_type(nir_load_local_invocation_index(&b_), tid);
            return true;
        }
        default:
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unexpected mesh/tess/tile arg kind");
    }
}

bool AirToNirLowerer::lower_task_payload_load(const PointerRef &ptr,
                                              uint32_t res_tid,
                                              uint32_t align,
                                              AirVal &out) {
    uint32_t nc = 1, bs = 32;
    bool fp = false;
    get_vec_info(res_tid, nc, bs, fp);
    const uint32_t load_bs = (bs == 1u) ? 8u : bs;
    nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
    struct _nir_load_task_payload_indices idx{};
    idx.base = 0;
    idx.align_mul = std::max(align, load_bs / 8u);
    idx.align_offset = 0;
    nir_def *v = _nir_build_load_task_payload(&b_, nc, load_bs, off, idx);
    if (bs == 1u) v = nir_i2b(&b_, v);
    out.ssa = v;
    return true;
}

bool AirToNirLowerer::lower_task_payload_store(const PointerRef &ptr,
                                               const AirVal &val,
                                               uint32_t align) {
    if (b_.shader->info.stage != MESA_SHADER_TASK) {
        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE,
                    "cannot write object_data payload outside !air.object stage");
    }
    if (!val.ssa) {
        return fail(GM_AIR_ERR_UNSUPPORTED_OPCODE, "null SSA value in task payload store");
    }
    nir_def *sv = val.ssa;
    if (sv->bit_size == 1u) sv = nir_b2i8(&b_, sv);
    nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
    struct _nir_store_task_payload_indices idx{};
    idx.base = 0;
    idx.write_mask = BITFIELD_MASK(sv->num_components);
    idx.align_mul = std::max(align, sv->bit_size / 8u);
    idx.align_offset = 0;
    _nir_build_store_task_payload(&b_, sv, off, idx);
    return true;
}

/* patch_control_point<T>::operator[](i): T's members, per control point. */
bool AirToNirLowerer::lower_control_point_call(const AirInst &inst,
                                               const std::vector<AirVal> &args,
                                               AirVal &out) {
    const uint32_t result = inst.type_id;
    if (b_.shader->info.stage != MESA_SHADER_TESS_EVAL || args.empty() || !args[0].ssa ||
        result >= cur_mod_->types.size() || cur_mod_->types[result].kind != TypeKind::Struct ||
        cur_mod_->types[result].fields.size() != control_point_locations_.size()) {
        return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported patch_control_point accessor");
    }
    nir_def *index = nir_u2u32(&b_, args[0].ssa);
    out.is_agg = true;
    for (size_t k = 0; k < control_point_locations_.size(); ++k) {
        const uint32_t member = cur_mod_->types[result].fields[k];
        const uint32_t loc = control_point_locations_[k];
        uint32_t nc = 1, bs = 32;
        bool fp = true;
        if (loc >= 32u || !get_vec_info(member, nc, bs, fp) || nc > 4u || bs > 32u) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "patch_control_point member must be a scalar or vector attribute below 32");
        }
        struct _nir_load_per_vertex_input_indices idx{};
        idx.base = static_cast<int>(loc);
        idx.range = 1;
        idx.dest_type = fp ? nir_type_float32 : nir_type_uint32;
        idx.io_semantics.location = VARYING_SLOT_VAR0 + loc;
        idx.io_semantics.num_slots = 1;
        nir_def *raw = _nir_build_load_per_vertex_input(&b_, nc, 32, index, nir_imm_int(&b_, 0), idx);
        if (bs == 16u)
            raw = fp ? nir_f2f16(&b_, raw) : nir_u2u16(&b_, raw);
        else if (bs == 8u)
            raw = nir_u2u8(&b_, raw);
        else if (bs == 1u)
            raw = nir_i2b(&b_, raw);
        AirVal v;
        v.type_id = member;
        v.ssa = raw;
        out.agg.push_back(std::move(v));
        b_.shader->info.inputs_read |= BITFIELD64_BIT(VARYING_SLOT_VAR0 + loc);
    }
    return true;
}

bool AirToNirLowerer::lower_patch_cp_load(const PointerRef &ptr,
                                          uint32_t res_tid,
                                          AirVal &out) {
    uint32_t nc = 1, bs = 32;
    bool fp = true;
    get_vec_info(res_tid, nc, bs, fp);
    nir_def *byte_off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
    // Compute per-control-point index from the element's byte stride (unwrapping arrays).
    uint32_t stride_tid = ptr.pointee_tid;
    while (stride_tid && stride_tid < cur_mod_->types.size() &&
           cur_mod_->types[stride_tid].kind == TypeKind::Array) {
        stride_tid = cur_mod_->types[stride_tid].elem_type;
    }
    uint32_t stride = (stride_tid && stride_tid < cur_mod_->types.size())
                          ? cur_mod_->type_size_bytes(stride_tid)
                          : 0u;
    if (stride == 0u && res_tid < cur_mod_->types.size())
        stride = cur_mod_->type_size_bytes(res_tid);
    if (stride == 0u) stride = 16u;
    nir_def *cp_idx = (stride & (stride - 1u)) == 0u
                          ? nir_ushr_imm(&b_, byte_off, __builtin_ctz(stride))
                          : nir_udiv_imm(&b_, byte_off, stride);
    const uint32_t loc = ptr.metal_index;
    struct _nir_load_per_vertex_input_indices idx{};
    idx.base = static_cast<int>(loc);
    idx.range = 1;
    idx.component = 0;
    idx.dest_type = fp ? static_cast<nir_alu_type>(nir_type_float | 32u)
                       : static_cast<nir_alu_type>(nir_type_uint | 32u);
    idx.io_semantics.location = VARYING_SLOT_VAR0 + loc;
    idx.io_semantics.num_slots = 1;
    nir_def *raw = _nir_build_load_per_vertex_input(&b_, nc, 32, cp_idx, nir_imm_int(&b_, 0), idx);
    if (bs == 16u)
        raw = fp ? nir_f2f16(&b_, raw) : nir_u2u16(&b_, raw);
    else if (bs == 8u)
        raw = nir_u2u8(&b_, raw);
    else if (bs == 1u)
        raw = nir_i2b(&b_, raw);
    out.ssa = raw;
    b_.shader->info.inputs_read |= BITFIELD64_BIT(VARYING_SLOT_VAR0 + loc);
    return true;
}

bool AirToNirLowerer::lower_mesh_object_call(const std::string &name,
                                             const AirInst &inst,
                                             const std::vector<AirVal> &args,
                                             AirVal &out,
                                             bool &handled) {
    (void)inst;
    (void)out;
    handled = false;

    // 1. Object shader: launch mesh workgroup grid
    if (starts_with(name, "air.set_threadgroups_per_grid") ||
        starts_with(name, "air.mesh_grid_properties.set_threadgroups_per_grid") ||
        starts_with(name, "air.object.set_threadgroups_per_grid")) {
        if (b_.shader->info.stage != MESA_SHADER_TASK) {
            return fail(GM_AIR_ERR_UNSUPPORTED_STAGE,
                        name + " is only valid in !air.object stage");
        }
        // Accept either (grid_props_ptr, vec3_dims) or (vec3_dims) or (grid_props_ptr, x, y, z)
        nir_def *dims = nullptr;
        size_t first_ssa = 0;
        if (!args.empty() && args[0].is_ptr) first_ssa = 1;
        if (first_ssa < args.size() && args[first_ssa].ssa) {
            nir_def *a0 = args[first_ssa].ssa;
            if (a0->num_components == 3u) {
                dims = nir_u2u32(&b_, a0);
            } else if (a0->num_components == 1u && first_ssa + 2 < args.size() &&
                       args[first_ssa + 1].ssa && args[first_ssa + 2].ssa) {
                dims = nir_vec3(&b_, nir_u2u32(&b_, a0),
                                nir_u2u32(&b_, args[first_ssa + 1].ssa),
                                nir_u2u32(&b_, args[first_ssa + 2].ssa));
            } else if (a0->num_components == 1u) {
                dims = nir_vec3(&b_, nir_u2u32(&b_, a0), nir_imm_int(&b_, 1), nir_imm_int(&b_, 1));
            }
        }
        if (!dims) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "invalid grid dimensions for " + name);
        }
        struct _nir_launch_mesh_workgroups_indices li{};
        li.base = 0;
        li.range = b_.shader->info.task_payload_size;
        _nir_build_launch_mesh_workgroups(&b_, dims, li);
        handled = true;
        return true;
    }

    // 2. Mesh shader: set vertex & primitive count (with 512 -> 256 pass slicing)
    if (name == "air.set_mesh_primitive_count" ||
        starts_with(name, "air.set_primitive_count_mesh") ||
        starts_with(name, "air.mesh.set_primitive_count") ||
        starts_with(name, "air.mesh.set_counts")) {
        if (b_.shader->info.stage != MESA_SHADER_MESH) {
            return fail(GM_AIR_ERR_UNSUPPORTED_STAGE, name + " requires !air.mesh stage");
        }
        size_t base_arg = (!args.empty() && args[0].is_ptr) ? 1u : 0u;
        nir_def *vtx_cnt = nullptr;
        nir_def *prim_cnt = nullptr;
        if (base_arg + 1 < args.size() && args[base_arg].ssa && args[base_arg + 1].ssa) {
            // (vtx_count, prim_count)
            vtx_cnt = nir_u2u32(&b_, args[base_arg].ssa);
            prim_cnt = nir_u2u32(&b_, args[base_arg + 1].ssa);
        } else if (base_arg < args.size() && args[base_arg].ssa) {
            // Metal set_primitive_count(prim_count): vertex count defaults to max_vertices
            vtx_cnt = nir_imm_int(&b_, static_cast<int>(mesh_max_verts_));
            prim_cnt = nir_u2u32(&b_, args[base_arg].ssa);
        } else {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "missing count operands for " + name);
        }
        vtx_cnt = nir_umin(&b_, vtx_cnt, nir_imm_int(&b_, static_cast<int>(mesh_max_verts_)));
        if (mesh_prim_pass_base_ > 0u) {
            nir_def *base_c = nir_imm_int(&b_, static_cast<int>(mesh_prim_pass_base_));
            prim_cnt = nir_bcsel(&b_, nir_ult(&b_, base_c, prim_cnt),
                                 nir_isub(&b_, prim_cnt, base_c), nir_imm_int(&b_, 0));
        }
        prim_cnt = nir_umin(&b_, prim_cnt, nir_imm_int(&b_, static_cast<int>(mesh_prim_pass_cap_)));
        struct _nir_set_vertex_and_primitive_count_indices si{};
        si.stream_id = 0;
        _nir_build_set_vertex_and_primitive_count(&b_, vtx_cnt, prim_cnt, nir_imm_int(&b_, 0), si);
        handled = true;
        return true;
    }

    // Metal's 512-primitive meshes run as two passes; each pass keeps only its own primitives.
    auto emit_in_prim_slice = [&](nir_def *pidx_raw, auto &&emit_fn) {
        if (!meta_.mesh_requires_prim_split) {
            emit_fn(pidx_raw);
            return;
        }
        nir_def *base_c = nir_imm_int(&b_, static_cast<int>(mesh_prim_pass_base_));
        nir_def *end_c = nir_imm_int(&b_, static_cast<int>(mesh_prim_pass_base_ + mesh_prim_pass_cap_));
        nir_def *in_slice = nir_iand(&b_, nir_uge(&b_, pidx_raw, base_c), nir_ult(&b_, pidx_raw, end_c));
        nir_if *nif = nir_push_if(&b_, in_slice);
        emit_fn(nir_isub(&b_, pidx_raw, base_c));
        nir_pop_if(&b_, nif);
    };
    auto is_signed_air_type_name = [&](const std::string &tn) -> bool {
        return starts_with(tn, "char") || starts_with(tn, "short") ||
               starts_with(tn, "int") || starts_with(tn, "long");
    };
    // set_{vertex,primitive}_data_mesh name an attribute by its index in the matching metadata list.
    auto mesh_data_slot = [&](const std::vector<AirMeshDataMeta> &list, nir_def *index,
                              uint32_t &slot, bool &is_signed) {
        uint64_t i = 0;
        if (!eval_const_u64(index, i)) return false;
        const uint32_t loc = i < list.size() ? list[i].location
                             : list.empty()  ? static_cast<uint32_t>(i)
                                             : UINT32_MAX;
        if (loc >= 32u) return false;
        slot = VARYING_SLOT_VAR0 + loc;
        if (i < list.size()) {
            if (!list[i].stage_io_tag.empty())
                meta_.output_name_by_slot[slot] = list[i].stage_io_tag;
            if (!list[i].type_name.empty())
                is_signed = is_signed_air_type_name(list[i].type_name);
        }
        return true;
    };
    // Mesh outputs always travel as 32-bit values, like vertex outputs.
    auto widen_mesh_value = [&](nir_def *val, uint32_t type_id, bool is_signed,
                                nir_alu_type &type) {
        const bool fp = type_id < cur_mod_->types.size() ? is_fp_type(type_id) : val->bit_size != 1u;
        if (fp) {
            type = nir_type_float32;
            return val->bit_size == 16u ? nir_f2f32(&b_, val) : val;
        }
        if (val->bit_size == 1u) {
            type = nir_type_uint32;
            return nir_b2i32(&b_, val);
        }
        type = is_signed ? nir_type_int32 : nir_type_uint32;
        if (val->bit_size < 32u)
            return is_signed ? nir_i2i32(&b_, val) : nir_u2u32(&b_, val);
        return val;
    };

    // 3. Mesh shader: set per-vertex output (position or varying attribute)
    if (starts_with(name, "air.mesh.set_vertex") || starts_with(name, "air.set_mesh_vertex") ||
        starts_with(name, "air.set_position_mesh") || starts_with(name, "air.set_vertex_data_mesh")) {
        if (b_.shader->info.stage != MESA_SHADER_MESH) {
            return fail(GM_AIR_ERR_UNSUPPORTED_STAGE, name + " requires !air.mesh stage");
        }
        size_t base_arg = (!args.empty() && args[0].is_ptr) ? 1u : 0u;
        nir_def *vidx = nullptr;
        nir_def *val = nullptr;
        uint32_t slot = VARYING_SLOT_POS;
        bool val_signed = contains(name, ".s.");
        if (starts_with(name, "air.set_vertex_data_mesh")) {
            // Apple AIR: (mesh_ptr, attr_id, vertex_index, value)
            if (base_arg + 2 >= args.size() || !args[base_arg].ssa ||
                !args[base_arg + 1].ssa || !args[base_arg + 2].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid operands for " + name);
            }
            if (!mesh_data_slot(entry_.mesh_vertex_data, args[base_arg].ssa, slot, val_signed))
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unknown vertex attribute in " + name);
            vidx = nir_u2u32(&b_, args[base_arg + 1].ssa);
            val = args[base_arg + 2].ssa;
        } else {
            if (base_arg + 1 >= args.size() || !args[base_arg].ssa || !args[base_arg + 1].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid operands for " + name);
            }
            vidx = nir_u2u32(&b_, args[base_arg].ssa);
            val = args[base_arg + 1].ssa;
            if (contains(name, ".attr") || contains(name, ".varying") ||
                (base_arg + 2 < args.size() && args[base_arg + 2].ssa)) {
                uint64_t attr_i = 0;
                if (base_arg + 2 < args.size() && eval_const_u64(args[base_arg + 2].ssa, attr_i)) {
                    slot = VARYING_SLOT_VAR0 + static_cast<uint32_t>(attr_i);
                } else {
                    slot = VARYING_SLOT_VAR0;
                }
            }
        }
        nir_alu_type val_type = nir_type_float32;
        val = widen_mesh_value(val, args[starts_with(name, "air.set_vertex_data_mesh") ? base_arg + 2 : base_arg + 1].type_id,
                               val_signed, val_type);
        if (slot == VARYING_SLOT_POS && val->num_components != 4u)
            val = resize_vec(val, 4u);
        struct _nir_store_per_vertex_output_indices oi{};
        oi.base = static_cast<int>(slot);
        oi.write_mask = BITFIELD_MASK(val->num_components);
        oi.component = 0;
        oi.src_type = val_type;
        oi.io_semantics.location = slot;
        oi.io_semantics.num_slots = 1;
        _nir_build_store_per_vertex_output(&b_, val, vidx, nir_imm_int(&b_, 0), oi);
        b_.shader->info.outputs_written |= BITFIELD64_BIT(slot);
        handled = true;
        return true;
    }

    // 4. Mesh shader: set primitive triangle/line/point vertex indices (with 512 -> 256 slice guard)
    // set_indices_mesh writes 2 or 4 consecutive entries of the flat index list.
    if (starts_with(name, "air.set_index_mesh") || starts_with(name, "air.set_indices_mesh")) {
        // Apple AIR: (mesh_ptr, flat_index, vertex_index scalar or vector)
        if (b_.shader->info.stage != MESA_SHADER_MESH) {
            return fail(GM_AIR_ERR_UNSUPPORTED_STAGE, name + " requires !air.mesh stage");
        }
        size_t base_arg = (!args.empty() && args[0].is_ptr) ? 1u : 0u;
        if (base_arg + 1 >= args.size() || !args[base_arg].ssa || !args[base_arg + 1].ssa) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid operands for " + name);
        }
        const uint32_t vpp = std::max<uint32_t>(1u, mesh_verts_per_prim_);
        nir_def *indices_u32 = nir_u2u32(&b_, args[base_arg + 1].ssa);
        for (unsigned n = 0; n < indices_u32->num_components; ++n) {
            nir_def *vidx_u32 = nir_channel(&b_, indices_u32, n);
            auto emit_prim_comp = [&](nir_def *local_pidx, uint32_t comp) {
                struct _nir_store_per_primitive_output_indices pi{};
                pi.base = static_cast<int>(VARYING_SLOT_PRIMITIVE_INDICES);
                pi.write_mask = 1u;
                pi.component = comp;
                pi.src_type = nir_type_uint32;
                pi.io_semantics.location = VARYING_SLOT_PRIMITIVE_INDICES;
                pi.io_semantics.num_slots = 1;
                _nir_build_store_per_primitive_output(&b_, vidx_u32, local_pidx, nir_imm_int(&b_, 0), pi);
            };
            uint64_t flat_c = 0;
            if (eval_const_u64(args[base_arg].ssa, flat_c)) {
                flat_c += n;
                nir_def *pidx_raw = nir_imm_int(&b_, static_cast<int>(flat_c / vpp));
                const uint32_t comp = static_cast<uint32_t>(flat_c % vpp);
                emit_in_prim_slice(pidx_raw, [&](nir_def *lp) { emit_prim_comp(lp, comp); });
            } else {
                nir_def *flat_u32 = nir_iadd_imm(&b_, nir_u2u32(&b_, args[base_arg].ssa), n);
                nir_def *pidx_raw = (vpp == 1u) ? flat_u32 : nir_udiv_imm(&b_, flat_u32, vpp);
                nir_def *comp_def = (vpp == 1u) ? nir_imm_int(&b_, 0) : nir_umod_imm(&b_, flat_u32, vpp);
                emit_in_prim_slice(pidx_raw, [&](nir_def *lp) {
                    if (vpp == 1u) {
                        emit_prim_comp(lp, 0u);
                    } else {
                        for (uint32_t c = 0; c < vpp; ++c) {
                            nir_if *cif = nir_push_if(&b_, nir_ieq_imm(&b_, comp_def, static_cast<int>(c)));
                            emit_prim_comp(lp, c);
                            nir_pop_if(&b_, cif);
                        }
                    }
                });
            }
        }
        b_.shader->info.outputs_written |= VARYING_BIT_PRIMITIVE_INDICES;
        b_.shader->info.per_primitive_outputs |= VARYING_BIT_PRIMITIVE_INDICES;
        handled = true;
        return true;
    }

    if (starts_with(name, "air.mesh.set_index") || starts_with(name, "air.set_mesh_index")) {
        if (b_.shader->info.stage != MESA_SHADER_MESH) {
            return fail(GM_AIR_ERR_UNSUPPORTED_STAGE, name + " requires !air.mesh stage");
        }
        size_t base_arg = (!args.empty() && args[0].is_ptr) ? 1u : 0u;
        if (base_arg + 1 >= args.size() || !args[base_arg].ssa || !args[base_arg + 1].ssa) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid operands for " + name);
        }
        nir_def *pidx_raw = nir_u2u32(&b_, args[base_arg].ssa);
        nir_def *indices = nir_u2u32(&b_, args[base_arg + 1].ssa);
        if (indices->num_components != mesh_verts_per_prim_) {
            indices = resize_vec(indices, mesh_verts_per_prim_);
        }
        auto emit_prim_indices = [&](nir_def *local_pidx) {
            struct _nir_store_per_primitive_output_indices pi{};
            pi.base = static_cast<int>(VARYING_SLOT_PRIMITIVE_INDICES);
            pi.write_mask = BITFIELD_MASK(mesh_verts_per_prim_);
            pi.component = 0;
            pi.src_type = nir_type_uint32;
            pi.io_semantics.location = VARYING_SLOT_PRIMITIVE_INDICES;
            pi.io_semantics.num_slots = 1;
            _nir_build_store_per_primitive_output(&b_, indices, local_pidx, nir_imm_int(&b_, 0), pi);
        };
        emit_in_prim_slice(pidx_raw, emit_prim_indices);
        b_.shader->info.outputs_written |= VARYING_BIT_PRIMITIVE_INDICES;
        b_.shader->info.per_primitive_outputs |= VARYING_BIT_PRIMITIVE_INDICES;
        handled = true;
        return true;
    }

    // Mesh shader: builtin outputs, (mesh_ptr, [clip index,] vertex or primitive index, value)
    struct BuiltinMeshOutput {
        const char *name;
        uint32_t slot;
        bool per_primitive;
    };
    static constexpr BuiltinMeshOutput kBuiltins[] = {
        {"air.set_point_size_mesh", VARYING_SLOT_PSIZ, false},
        {"air.set_clip_distance_mesh", VARYING_SLOT_CLIP_DIST0, false},
        {"air.set_primitive_id_mesh", VARYING_SLOT_PRIMITIVE_ID, true},
        {"air.set_render_target_array_index_mesh", VARYING_SLOT_LAYER, true},
        {"air.set_viewport_array_index_mesh", VARYING_SLOT_VIEWPORT, true},
        {"air.set_primitive_culled_mesh", VARYING_SLOT_CULL_PRIMITIVE, true},
    };
    for (const BuiltinMeshOutput &out_desc : kBuiltins) {
        if (!starts_with(name, out_desc.name)) continue;
        if (b_.shader->info.stage != MESA_SHADER_MESH)
            return fail(GM_AIR_ERR_UNSUPPORTED_STAGE, name + " requires !air.mesh stage");
        size_t arg = (!args.empty() && args[0].is_ptr) ? 1u : 0u;
        uint32_t slot = out_desc.slot;
        uint32_t component = 0u;
        if (slot == VARYING_SLOT_CLIP_DIST0) {
            uint64_t clip = 0;
            if (arg >= args.size() || !eval_const_u64(args[arg].ssa, clip) || clip >= 8u)
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid clip distance index for " + name);
            ++arg;
            slot += static_cast<uint32_t>(clip / 4u);
            component = static_cast<uint32_t>(clip % 4u);
            b_.shader->info.clip_distance_array_size =
                std::max<uint8_t>(b_.shader->info.clip_distance_array_size, static_cast<uint8_t>(clip + 1u));
        }
        if (arg + 1 >= args.size() || !args[arg].ssa || !args[arg + 1].ssa)
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid operands for " + name);
        nir_def *index = nir_u2u32(&b_, args[arg].ssa);
        nir_def *val = args[arg + 1].ssa;
        if (out_desc.per_primitive) {
            const bool cull = slot == VARYING_SLOT_CULL_PRIMITIVE;
            if (cull) {
                if (val->bit_size != 1u) val = nir_ine_imm(&b_, val, 0);
            } else {
                val = nir_u2u32(&b_, val);
            }
            emit_in_prim_slice(index, [&](nir_def *local_pidx) {
                struct _nir_store_per_primitive_output_indices pi{};
                pi.base = static_cast<int>(slot);
                pi.write_mask = 1u;
                pi.src_type = cull ? nir_type_bool1 : nir_type_uint32;
                pi.io_semantics.location = slot;
                pi.io_semantics.num_slots = 1;
                _nir_build_store_per_primitive_output(&b_, val, local_pidx, nir_imm_int(&b_, 0), pi);
            });
            b_.shader->info.per_primitive_outputs |= BITFIELD64_BIT(slot);
        } else {
            if (val->bit_size == 16u) val = nir_f2f32(&b_, val);
            struct _nir_store_per_vertex_output_indices oi{};
            oi.base = static_cast<int>(slot);
            oi.write_mask = 1u;
            oi.component = component;
            oi.src_type = nir_type_float32;
            oi.io_semantics.location = slot;
            oi.io_semantics.num_slots = 1;
            _nir_build_store_per_vertex_output(&b_, val, index, nir_imm_int(&b_, 0), oi);
        }
        b_.shader->info.outputs_written |= BITFIELD64_BIT(slot);
        handled = true;
        return true;
    }

    // 5. Mesh shader: set per-primitive output attribute (with 512 -> 256 slice guard)
    if (starts_with(name, "air.mesh.set_primitive") || starts_with(name, "air.set_mesh_primitive") ||
        starts_with(name, "air.set_primitive_data_mesh")) {
        if (b_.shader->info.stage != MESA_SHADER_MESH) {
            return fail(GM_AIR_ERR_UNSUPPORTED_STAGE, name + " requires !air.mesh stage");
        }
        size_t base_arg = (!args.empty() && args[0].is_ptr) ? 1u : 0u;
        nir_def *pidx_raw = nullptr;
        nir_def *val = nullptr;
        uint32_t slot = VARYING_SLOT_VAR0;
        bool val_signed = contains(name, ".s.");
        if (starts_with(name, "air.set_primitive_data_mesh")) {
            if (base_arg + 2 >= args.size() || !args[base_arg].ssa ||
                !args[base_arg + 1].ssa || !args[base_arg + 2].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid operands for " + name);
            }
            if (!mesh_data_slot(entry_.mesh_primitive_data, args[base_arg].ssa, slot, val_signed))
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unknown primitive attribute in " + name);
            pidx_raw = nir_u2u32(&b_, args[base_arg + 1].ssa);
            val = args[base_arg + 2].ssa;
        } else {
            if (base_arg + 1 >= args.size() || !args[base_arg].ssa || !args[base_arg + 1].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid operands for " + name);
            }
            pidx_raw = nir_u2u32(&b_, args[base_arg].ssa);
            val = args[base_arg + 1].ssa;
            if (contains(name, ".prim_id") || contains(name, ".primitive_id")) {
                slot = VARYING_SLOT_PRIMITIVE_ID;
            } else if (contains(name, ".layer")) {
                slot = VARYING_SLOT_LAYER;
            } else if (base_arg + 2 < args.size()) {
                uint64_t attr_i = 0;
                if (eval_const_u64(args[base_arg + 2].ssa, attr_i)) {
                    slot = VARYING_SLOT_VAR0 + static_cast<uint32_t>(attr_i);
                }
            }
        }
        nir_alu_type val_type = nir_type_float32;
        val = widen_mesh_value(val, args[starts_with(name, "air.set_primitive_data_mesh") ? base_arg + 2 : base_arg + 1].type_id,
                               val_signed, val_type);
        auto emit_prim_attr = [&](nir_def *local_pidx) {
            struct _nir_store_per_primitive_output_indices pi{};
            pi.base = static_cast<int>(slot);
            pi.write_mask = BITFIELD_MASK(val->num_components);
            pi.component = 0;
            pi.src_type = (slot == VARYING_SLOT_PRIMITIVE_ID || slot == VARYING_SLOT_LAYER)
                              ? nir_type_uint32
                              : val_type;
            pi.io_semantics.location = slot;
            pi.io_semantics.num_slots = 1;
            _nir_build_store_per_primitive_output(&b_, val, local_pidx, nir_imm_int(&b_, 0), pi);
        };
        emit_in_prim_slice(pidx_raw, emit_prim_attr);
        b_.shader->info.outputs_written |= BITFIELD64_BIT(slot);
        b_.shader->info.per_primitive_outputs |= BITFIELD64_BIT(slot);
        handled = true;
        return true;
    }

    return true;
}

bool AirToNirLowerer::lower_tile_imageblock_ext(const std::string &name,
                                                const AirInst &inst,
                                                const std::vector<AirVal> &args,
                                                AirVal &out,
                                                bool &handled) {
    handled = false;
    if (name == "air.get_imageblock_num_samples") {
        if (!imageblock_stride_) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "imageblock num_samples without imageblock argument");
        }
        out.ssa = nir_imm_intN_t(&b_, 1, nir_bit_size_for_scalar(cur_mod_->types[inst.type_id]));
        handled = true;
        return true;
    }

    auto compute_ib_align = [&](uint32_t elem_bytes, nir_def *extra_off) -> uint32_t {
        uint32_t a = std::max(1u, elem_bytes);
        uint32_t stride_align = imageblock_stride_ & (~imageblock_stride_ + 1u);
        if (stride_align) a = std::min(a, stride_align);
        if (extra_off) {
            uint64_t off_c = 0;
            if (!eval_const_u64(extra_off, off_c)) return 1u;
            if (off_c != 0u) {
                uint32_t off_align = static_cast<uint32_t>(off_c & (~off_c + 1u));
                if (off_align) a = std::min(a, off_align);
            }
        }
        return std::max(1u, a);
    };

    // Tile / compute LDS imageblock typed read:
    //   air.imageblock_read.*(imageblock_ptr, uint2 xy [, uint byte_offset])
    //   air.read_imageblock.*(imageblock_ptr, uint2 xy [, uint byte_offset])
    if (starts_with(name, "air.imageblock_read") || starts_with(name, "air.read_imageblock")) {
        if (!imageblock_stride_) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "imageblock read without imageblock layout");
        }
        size_t xy_idx = (!args.empty() && args[0].is_ptr) ? 1u : 0u;
        if (xy_idx >= args.size() || !args[xy_idx].ssa || args[xy_idx].ssa->num_components != 2u) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid coordinates for " + name);
        }
        nir_def *xy = nir_u2u32(&b_, args[xy_idx].ssa);
        nir_def *w = imageblock_parameter(0);
        nir_def *h = imageblock_parameter(1);
        nir_def *base = imageblock_parameter(2);
        nir_def *x = nir_umin(&b_, nir_channel(&b_, xy, 0), nir_iadd_imm(&b_, w, -1));
        nir_def *y = nir_umin(&b_, nir_channel(&b_, xy, 1), nir_iadd_imm(&b_, h, -1));
        nir_def *addr = nir_iadd(&b_, base, nir_imul_imm(&b_, nir_iadd(&b_, x, nir_imul(&b_, y, w)),
                                                         imageblock_stride_));
        nir_def *extra_off = nullptr;
        if (xy_idx + 1 < args.size() && args[xy_idx + 1].ssa) {
            extra_off = args[xy_idx + 1].ssa;
            addr = nir_iadd(&b_, addr, nir_u2u32(&b_, extra_off));
        }
        uint32_t nc = 4, bs = 32;
        bool fp = true;
        get_vec_info(inst.type_id, nc, bs, fp);
        struct _nir_load_shared_indices load{};
        load.align_mul = compute_ib_align(std::max(1u, bs / 8u), extra_off);
        out.ssa = _nir_build_load_shared(&b_, nc, bs, addr, load);
        handled = true;
        return true;
    }

    // Tile / compute LDS imageblock typed write:
    //   air.imageblock_write.*(imageblock_ptr, val, uint2 xy [, uint byte_offset])
    //   air.write_imageblock.* (non-slice): (imageblock_ptr, val, uint2 xy [, uint byte_offset])
    if ((starts_with(name, "air.imageblock_write") || starts_with(name, "air.write_imageblock.")) &&
        !starts_with(name, "air.write_imageblock_slice_to_texture_2d.")) {
        if (!imageblock_stride_) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "imageblock write without imageblock layout");
        }
        size_t val_idx = (!args.empty() && args[0].is_ptr) ? 1u : 0u;
        if (val_idx + 1 >= args.size() || !args[val_idx].ssa || !args[val_idx + 1].ssa ||
            args[val_idx + 1].ssa->num_components != 2u) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid operands for " + name);
        }
        nir_def *val = args[val_idx].ssa;
        nir_def *xy = nir_u2u32(&b_, args[val_idx + 1].ssa);
        nir_def *w = imageblock_parameter(0);
        nir_def *h = imageblock_parameter(1);
        nir_def *base = imageblock_parameter(2);
        nir_def *x = nir_umin(&b_, nir_channel(&b_, xy, 0), nir_iadd_imm(&b_, w, -1));
        nir_def *y = nir_umin(&b_, nir_channel(&b_, xy, 1), nir_iadd_imm(&b_, h, -1));
        nir_def *addr = nir_iadd(&b_, base, nir_imul_imm(&b_, nir_iadd(&b_, x, nir_imul(&b_, y, w)),
                                                         imageblock_stride_));
        nir_def *extra_off = nullptr;
        if (val_idx + 2 < args.size() && args[val_idx + 2].ssa) {
            extra_off = args[val_idx + 2].ssa;
            addr = nir_iadd(&b_, addr, nir_u2u32(&b_, extra_off));
        }
        struct _nir_store_shared_indices st{};
        st.write_mask = BITFIELD_MASK(val->num_components);
        st.align_mul = compute_ib_align(std::max(1u, val->bit_size / 8u), extra_off);
        _nir_build_store_shared(&b_, val, addr, st);
        handled = true;
        return true;
    }

    // Implicit-layout imageblock load:
    //   air.load.implicit_imageblock.*(i32 color_index, <2 x iN> xy, i32 slice, iM sample)
    if (starts_with(name, "air.load.implicit_imageblock.")) {
        if (!imageblock_stride_) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "implicit imageblock load without imageblock layout");
        }
        auto is_zero_arg = [&](unsigned idx) -> bool {
            uint64_t v = 0;
            return idx < args.size() && args[idx].ssa && eval_const_u64(args[idx].ssa, v) && v == 0u;
        };
        if (args.size() != 4u || !is_zero_arg(0u) || !is_zero_arg(2u) || !is_zero_arg(3u) ||
            !args[1].ssa || args[1].ssa->num_components != 2u) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "unsupported implicit imageblock load arguments: " + name);
        }
        uint32_t nc = 4, bs = 16;
        bool fp = true;
        if (!get_vec_info(inst.type_id, nc, bs, fp) || nc == 0u ||
            nc * std::max(1u, bs / 8u) > imageblock_stride_) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "implicit imageblock load exceeds pixel stride: " + name);
        }
        nir_def *xy = nir_u2u32(&b_, args[1].ssa);
        nir_def *w = imageblock_parameter(0);
        nir_def *h = imageblock_parameter(1);
        nir_def *base = imageblock_parameter(2);
        nir_def *x = nir_umin(&b_, nir_channel(&b_, xy, 0), nir_iadd_imm(&b_, w, -1));
        nir_def *y = nir_umin(&b_, nir_channel(&b_, xy, 1), nir_iadd_imm(&b_, h, -1));
        nir_def *addr = nir_iadd(&b_, base, nir_imul_imm(&b_, nir_iadd(&b_, x, nir_imul(&b_, y, w)),
                                                         imageblock_stride_));
        struct _nir_load_shared_indices load{};
        load.align_mul = compute_ib_align(std::max(1u, bs / 8u), nullptr);
        out.ssa = _nir_build_load_shared(&b_, nc, bs, addr, load);
        handled = true;
        return true;
    }

    // Implicit-layout imageblock store:
    //   air.store.implicit_imageblock.*(val, i32 color_index, <2 x iN> xy, i32 slice, iM sample)
    if (starts_with(name, "air.store.implicit_imageblock.")) {
        if (!imageblock_stride_) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "implicit imageblock store without imageblock layout");
        }
        auto is_zero_arg = [&](unsigned idx) -> bool {
            uint64_t v = 0;
            return idx < args.size() && args[idx].ssa && eval_const_u64(args[idx].ssa, v) && v == 0u;
        };
        if (args.size() != 5u || !args[0].ssa || !is_zero_arg(1u) || !is_zero_arg(3u) ||
            !is_zero_arg(4u) || !args[2].ssa || args[2].ssa->num_components != 2u) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "unsupported implicit imageblock store arguments: " + name);
        }
        nir_def *val = args[0].ssa;
        if (val->num_components == 0u ||
            val->num_components * std::max(1u, val->bit_size / 8u) > imageblock_stride_) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "implicit imageblock store exceeds pixel stride: " + name);
        }
        nir_def *xy = nir_u2u32(&b_, args[2].ssa);
        nir_def *w = imageblock_parameter(0);
        nir_def *h = imageblock_parameter(1);
        nir_def *base = imageblock_parameter(2);
        nir_def *x = nir_umin(&b_, nir_channel(&b_, xy, 0), nir_iadd_imm(&b_, w, -1));
        nir_def *y = nir_umin(&b_, nir_channel(&b_, xy, 1), nir_iadd_imm(&b_, h, -1));
        nir_def *addr = nir_iadd(&b_, base, nir_imul_imm(&b_, nir_iadd(&b_, x, nir_imul(&b_, y, w)),
                                                         imageblock_stride_));
        struct _nir_store_shared_indices st{};
        st.write_mask = BITFIELD_MASK(val->num_components);
        st.align_mul = compute_ib_align(std::max(1u, val->bit_size / 8u), nullptr);
        _nir_build_store_shared(&b_, val, addr, st);
        handled = true;
        return true;
    }

    return true;
}

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
