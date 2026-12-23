// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Modular AIR-to-NIR lowering for Metal 3 Mesh/Object stages, Post-Tessellation
// Vertex (MESA_SHADER_TESS_EVAL), and Tile / Imageblock compute shaders.
#include "gm_air_to_nir_internal.h"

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

bool AirToNirLowerer::lower_patch_cp_load(const PointerRef &ptr,
                                          uint32_t res_tid,
                                          AirVal &out) {
    uint32_t nc = 1, bs = 32;
    bool fp = true;
    get_vec_info(res_tid, nc, bs, fp);
    nir_def *byte_off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
    // Each control point occupies a 16-byte varying slot in TCS off-chip VRAM.
    nir_def *cp_idx = nir_ushr_imm(&b_, byte_off, 4);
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
        if (starts_with(name, "air.set_vertex_data_mesh")) {
            // Apple AIR: (mesh_ptr, attr_id, vertex_index, value)
            if (base_arg + 2 >= args.size() || !args[base_arg].ssa ||
                !args[base_arg + 1].ssa || !args[base_arg + 2].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid operands for " + name);
            }
            uint64_t attr_i = 0;
            if (eval_const_u64(args[base_arg].ssa, attr_i)) {
                slot = VARYING_SLOT_VAR0 + static_cast<uint32_t>(attr_i);
            } else {
                slot = VARYING_SLOT_VAR0;
            }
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
        if (val->bit_size == 16u) val = nir_f2f32(&b_, val);
        if (slot == VARYING_SLOT_POS && val->num_components != 4u)
            val = resize_vec(val, 4u);
        struct _nir_store_per_vertex_output_indices oi{};
        oi.base = static_cast<int>(slot);
        oi.write_mask = BITFIELD_MASK(val->num_components);
        oi.component = 0;
        oi.src_type = nir_type_float32;
        oi.io_semantics.location = slot;
        oi.io_semantics.num_slots = 1;
        _nir_build_store_per_vertex_output(&b_, val, vidx, nir_imm_int(&b_, 0), oi);
        b_.shader->info.outputs_written |= BITFIELD64_BIT(slot);
        handled = true;
        return true;
    }

    // 4. Mesh shader: set primitive triangle/line/point vertex indices (with 512 -> 256 slice guard)
    if (starts_with(name, "air.set_index_mesh")) {
        // Apple AIR: (mesh_ptr, flat_index, vertex_index_scalar)
        if (b_.shader->info.stage != MESA_SHADER_MESH) {
            return fail(GM_AIR_ERR_UNSUPPORTED_STAGE, name + " requires !air.mesh stage");
        }
        size_t base_arg = (!args.empty() && args[0].is_ptr) ? 1u : 0u;
        if (base_arg + 1 >= args.size() || !args[base_arg].ssa || !args[base_arg + 1].ssa) {
            return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid operands for " + name);
        }
        const uint32_t vpp = std::max<uint32_t>(1u, mesh_verts_per_prim_);
        nir_def *vidx_u32 = nir_u2u32(&b_, args[base_arg + 1].ssa);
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
        auto emit_guarded = [&](nir_def *pidx_raw, auto &&emit_fn) {
            if (meta_.mesh_requires_prim_split) {
                nir_def *base_c = nir_imm_int(&b_, static_cast<int>(mesh_prim_pass_base_));
                nir_def *end_c = nir_imm_int(&b_, static_cast<int>(mesh_prim_pass_base_ + mesh_prim_pass_cap_));
                nir_def *in_slice = nir_iand(&b_, nir_uge(&b_, pidx_raw, base_c), nir_ult(&b_, pidx_raw, end_c));
                nir_if *nif = nir_push_if(&b_, in_slice);
                emit_fn(nir_isub(&b_, pidx_raw, base_c));
                nir_pop_if(&b_, nif);
            } else {
                emit_fn(pidx_raw);
            }
        };
        uint64_t flat_c = 0;
        if (eval_const_u64(args[base_arg].ssa, flat_c)) {
            nir_def *pidx_raw = nir_imm_int(&b_, static_cast<int>(flat_c / vpp));
            const uint32_t comp = static_cast<uint32_t>(flat_c % vpp);
            emit_guarded(pidx_raw, [&](nir_def *lp) { emit_prim_comp(lp, comp); });
        } else {
            nir_def *flat_u32 = nir_u2u32(&b_, args[base_arg].ssa);
            nir_def *pidx_raw = (vpp == 1u) ? flat_u32 : nir_udiv_imm(&b_, flat_u32, vpp);
            nir_def *comp_def = (vpp == 1u) ? nir_imm_int(&b_, 0) : nir_umod_imm(&b_, flat_u32, vpp);
            emit_guarded(pidx_raw, [&](nir_def *lp) {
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
        if (meta_.mesh_requires_prim_split) {
            nir_def *base_c = nir_imm_int(&b_, static_cast<int>(mesh_prim_pass_base_));
            nir_def *end_c = nir_imm_int(&b_, static_cast<int>(mesh_prim_pass_base_ + mesh_prim_pass_cap_));
            nir_def *in_slice = nir_iand(&b_, nir_uge(&b_, pidx_raw, base_c), nir_ult(&b_, pidx_raw, end_c));
            nir_if *nif = nir_push_if(&b_, in_slice);
            emit_prim_indices(nir_isub(&b_, pidx_raw, base_c));
            nir_pop_if(&b_, nif);
        } else {
            emit_prim_indices(pidx_raw);
        }
        b_.shader->info.outputs_written |= VARYING_BIT_PRIMITIVE_INDICES;
        b_.shader->info.per_primitive_outputs |= VARYING_BIT_PRIMITIVE_INDICES;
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
        if (starts_with(name, "air.set_primitive_data_mesh")) {
            if (base_arg + 2 >= args.size() || !args[base_arg].ssa ||
                !args[base_arg + 1].ssa || !args[base_arg + 2].ssa) {
                return fail(GM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid operands for " + name);
            }
            uint64_t attr_i = 0;
            if (eval_const_u64(args[base_arg].ssa, attr_i)) {
                slot = VARYING_SLOT_VAR0 + static_cast<uint32_t>(attr_i);
            }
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
        if (val->bit_size == 16u) val = nir_f2f32(&b_, val);
        auto emit_prim_attr = [&](nir_def *local_pidx) {
            struct _nir_store_per_primitive_output_indices pi{};
            pi.base = static_cast<int>(slot);
            pi.write_mask = BITFIELD_MASK(val->num_components);
            pi.component = 0;
            pi.src_type = (slot == VARYING_SLOT_PRIMITIVE_ID || slot == VARYING_SLOT_LAYER)
                              ? nir_type_uint32
                              : nir_type_float32;
            pi.io_semantics.location = slot;
            pi.io_semantics.num_slots = 1;
            _nir_build_store_per_primitive_output(&b_, val, local_pidx, nir_imm_int(&b_, 0), pi);
        };
        if (meta_.mesh_requires_prim_split) {
            nir_def *base_c = nir_imm_int(&b_, static_cast<int>(mesh_prim_pass_base_));
            nir_def *end_c = nir_imm_int(&b_, static_cast<int>(mesh_prim_pass_base_ + mesh_prim_pass_cap_));
            nir_def *in_slice = nir_iand(&b_, nir_uge(&b_, pidx_raw, base_c), nir_ult(&b_, pidx_raw, end_c));
            nir_if *nif = nir_push_if(&b_, in_slice);
            emit_prim_attr(nir_isub(&b_, pidx_raw, base_c));
            nir_pop_if(&b_, nif);
        } else {
            emit_prim_attr(pidx_raw);
        }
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
        if (xy_idx + 1 < args.size() && args[xy_idx + 1].ssa) {
            addr = nir_iadd(&b_, addr, nir_u2u32(&b_, args[xy_idx + 1].ssa));
        }
        uint32_t nc = 4, bs = 32;
        bool fp = true;
        get_vec_info(inst.type_id, nc, bs, fp);
        struct _nir_load_shared_indices load{};
        load.align_mul = std::max(2u, bs / 8u);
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
        if (val_idx + 2 < args.size() && args[val_idx + 2].ssa) {
            addr = nir_iadd(&b_, addr, nir_u2u32(&b_, args[val_idx + 2].ssa));
        }
        struct _nir_store_shared_indices st{};
        st.write_mask = BITFIELD_MASK(val->num_components);
        st.align_mul = std::max(2u, val->bit_size / 8u);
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
        load.align_mul = std::max(2u, bs / 8u);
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
        st.align_mul = std::max(2u, val->bit_size / 8u);
        _nir_build_store_shared(&b_, val, addr, st);
        handled = true;
        return true;
    }

    return true;
}

} // namespace detail
#endif // GM_AIR_HAS_MESA
} // namespace gm::air
