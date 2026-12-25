; SPDX-License-Identifier: BSD-2-Clause-Patent
; NativeMetal-AMD AIR fixtures: Object (!air.object), Mesh (!air.mesh 64 & 512 prims),
; Post-Tessellation Vertex (!air.patch triangle & quad), Tile Imageblock (!air.tile),
; and paired Fragment shader.

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64"
target triple = "air64-apple-macosx15.0.0"

declare void @air.mesh_grid_properties.set_threadgroups_per_grid(ptr addrspace(3), <3 x i32>) local_unnamed_addr
declare void @air.mesh.set_counts(ptr addrspace(3), i32, i32) local_unnamed_addr
declare void @air.mesh.set_vertex.pos(ptr addrspace(3), i32, <4 x float>) local_unnamed_addr
declare void @air.mesh.set_vertex.attr(ptr addrspace(3), i32, <4 x float>, i32) local_unnamed_addr
declare void @air.mesh.set_index(ptr addrspace(3), i32, <3 x i32>) local_unnamed_addr
declare void @air.mesh.set_primitive.prim_id(ptr addrspace(3), i32, i32) local_unnamed_addr

declare i32 @air.get_imageblock_width() local_unnamed_addr
declare i32 @air.get_imageblock_height() local_unnamed_addr
declare i32 @air.get_imageblock_num_samples() local_unnamed_addr
declare ptr addrspace(4) @air.imageblock_data(<2 x i32>, i32, i32) local_unnamed_addr
declare <4 x float> @air.imageblock_read.v4f32(ptr addrspace(4), <2 x i32>) local_unnamed_addr
declare void @air.imageblock_write.v4f32(ptr addrspace(4), <4 x float>, <2 x i32>) local_unnamed_addr
declare <4 x half> @air.load.implicit_imageblock.v4f16(i32, <2 x i16>, i32, i16) local_unnamed_addr
declare void @air.store.implicit_imageblock.v4f16(<4 x half>, i32, <2 x i16>, i32, i16) local_unnamed_addr

%struct.vs_out = type { <4 x float>, <4 x float> }

; 1. Object shader (!air.object -> MESA_SHADER_TASK)
define void @obj_cull_launch(ptr addrspace(1) readonly %in_buf, ptr addrspace(7) %payload, ptr addrspace(3) %grid_props, i32 %tid) local_unnamed_addr {
entry:
  %v = load float, ptr addrspace(1) %in_buf, align 4
  store float %v, ptr addrspace(7) %payload, align 4
  %p1 = getelementptr inbounds float, ptr addrspace(7) %payload, i64 1
  %tid_f = uitofp i32 %tid to float
  store float %tid_f, ptr addrspace(7) %p1, align 4
  call void @air.mesh_grid_properties.set_threadgroups_per_grid(ptr addrspace(3) %grid_props, <3 x i32> <i32 4, i32 1, i32 1>)
  ret void
}

; 2. Mesh shader (!air.mesh -> MESA_SHADER_MESH, 64 verts / 64 prims, reads object payload)
define void @mesh_tri_basic(ptr addrspace(7) readonly %payload, ptr addrspace(3) %mesh_out, i32 %tid) local_unnamed_addr {
entry:
  %scale = load float, ptr addrspace(7) %payload, align 4
  call void @air.mesh.set_counts(ptr addrspace(3) %mesh_out, i32 3, i32 1)
  %x = uitofp i32 %tid to float
  %sx = fmul float %x, %scale
  %p0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %sx, i32 0
  call void @air.mesh.set_vertex.pos(ptr addrspace(3) %mesh_out, i32 %tid, <4 x float> %p0)
  call void @air.mesh.set_vertex.attr(ptr addrspace(3) %mesh_out, i32 %tid, <4 x float> %p0, i32 0)
  call void @air.mesh.set_index(ptr addrspace(3) %mesh_out, i32 0, <3 x i32> <i32 0, i32 1, i32 2>)
  ret void
}

; 3. Metal 512-primitive Mesh shader (!air.mesh -> GFX12 256-primitive split contract)
define void @mesh_tri_512(ptr addrspace(3) %mesh_out, i32 %tid) local_unnamed_addr {
entry:
  call void @air.mesh.set_counts(ptr addrspace(3) %mesh_out, i32 128, i32 512)
  %x = uitofp i32 %tid to float
  %pos = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0
  call void @air.mesh.set_vertex.pos(ptr addrspace(3) %mesh_out, i32 %tid, <4 x float> %pos)
  call void @air.mesh.set_vertex.attr(ptr addrspace(3) %mesh_out, i32 %tid, <4 x float> %pos, i32 0)
  call void @air.mesh.set_index(ptr addrspace(3) %mesh_out, i32 %tid, <3 x i32> <i32 0, i32 1, i32 2>)
  call void @air.mesh.set_primitive.prim_id(ptr addrspace(3) %mesh_out, i32 %tid, i32 %tid)
  ret void
}

; 4. Post-tessellation vertex shader (triangle patch, 3 control points -> MESA_SHADER_TESS_EVAL)
define %struct.vs_out @post_tess_tri_vert(<3 x float> %patch_coord, i32 %patch_id, ptr addrspace(1) readonly %cps, <4 x float> %patch_tint) local_unnamed_addr {
entry:
  %u = extractelement <3 x float> %patch_coord, i32 0
  %v = extractelement <3 x float> %patch_coord, i32 1
  %w = extractelement <3 x float> %patch_coord, i32 2
  %cp0 = load <4 x float>, ptr addrspace(1) %cps, align 16
  %cp1_ptr = getelementptr inbounds <4 x float>, ptr addrspace(1) %cps, i64 1
  %cp1 = load <4 x float>, ptr addrspace(1) %cp1_ptr, align 16
  %cp2_ptr = getelementptr inbounds <4 x float>, ptr addrspace(1) %cps, i64 2
  %cp2 = load <4 x float>, ptr addrspace(1) %cp2_ptr, align 16
  %u4_0 = insertelement <4 x float> undef, float %u, i32 0
  %u4 = shufflevector <4 x float> %u4_0, <4 x float> undef, <4 x i32> zeroinitializer
  %v4_0 = insertelement <4 x float> undef, float %v, i32 0
  %v4 = shufflevector <4 x float> %v4_0, <4 x float> undef, <4 x i32> zeroinitializer
  %w4_0 = insertelement <4 x float> undef, float %w, i32 0
  %w4 = shufflevector <4 x float> %w4_0, <4 x float> undef, <4 x i32> zeroinitializer
  %a = fmul <4 x float> %cp0, %u4
  %b = fmul <4 x float> %cp1, %v4
  %c = fmul <4 x float> %cp2, %w4
  %ab = fadd <4 x float> %a, %b
  %pos = fadd <4 x float> %ab, %c
  %pid_f = uitofp i32 %patch_id to float
  %col = insertelement <4 x float> %patch_tint, float %pid_f, i32 3
  %r0 = insertvalue %struct.vs_out undef, <4 x float> %pos, 0
  %r1 = insertvalue %struct.vs_out %r0, <4 x float> %col, 1
  ret %struct.vs_out %r1
}

; 5. Post-tessellation vertex shader (quad patch, 4 control points -> MESA_SHADER_TESS_EVAL)
define %struct.vs_out @post_tess_quad_vert(<2 x float> %patch_coord, i32 %patch_id) local_unnamed_addr {
entry:
  %u = extractelement <2 x float> %patch_coord, i32 0
  %v = extractelement <2 x float> %patch_coord, i32 1
  %p0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.5, float 1.0>, float %u, i32 0
  %pos = insertelement <4 x float> %p0, float %v, i32 1
  %pf = uitofp i32 %patch_id to float
  %col = insertelement <4 x float> <float 1.0, float 0.5, float 0.25, float 1.0>, float %pf, i32 0
  %r0 = insertvalue %struct.vs_out undef, <4 x float> %pos, 0
  %r1 = insertvalue %struct.vs_out %r0, <4 x float> %col, 1
  ret %struct.vs_out %r1
}

; 6. Metal 3 Tile / Imageblock shader (!air.tile -> MESA_SHADER_COMPUTE on LDS)
define void @tile_imageblock_rw(ptr addrspace(4) %imgblk, <2 x i32> %tpos, ptr addrspace(1) writeonly %out_buf) local_unnamed_addr {
entry:
  %w = call i32 @air.get_imageblock_width()
  %h = call i32 @air.get_imageblock_height()
  %ns = call i32 @air.get_imageblock_num_samples()
  %px = call <4 x float> @air.imageblock_read.v4f32(ptr addrspace(4) %imgblk, <2 x i32> %tpos)
  %scaled = fmul <4 x float> %px, <float 0.5, float 0.5, float 0.5, float 1.0>
  call void @air.imageblock_write.v4f32(ptr addrspace(4) %imgblk, <4 x float> %scaled, <2 x i32> %tpos)
  %ptr = call ptr addrspace(4) @air.imageblock_data(<2 x i32> %tpos, i32 0, i32 0)
  %val = load <4 x float>, ptr addrspace(4) %ptr, align 16
  %sum_wh = add i32 %w, %h
  %sum_all = add i32 %sum_wh, %ns
  %sf = uitofp i32 %sum_all to float
  %v0 = extractelement <4 x float> %val, i32 0
  %out_v = fadd float %v0, %sf
  store float %out_v, ptr addrspace(1) %out_buf, align 4
  ret void
}

; 7. Paired fragment shader for Mesh & TES pipelines
define <4 x float> @mesh_frag_color(<4 x float> %in_col) local_unnamed_addr {
entry:
  ret <4 x float> %in_col
}

; 8. Compute implicit-layout imageblock (!air.kernel, half4, align=8, sz=0)
define void @compute_implicit_imageblock_rw(ptr addrspace(4) %imgblk, <2 x i16> %tpos, ptr addrspace(1) writeonly %out_buf) local_unnamed_addr {
entry:
  %c = call <4 x half> @air.load.implicit_imageblock.v4f16(i32 0, <2 x i16> %tpos, i32 0, i16 0)
  %scaled = fmul <4 x half> %c, <half 2.0, half 2.0, half 2.0, half 2.0>
  call void @air.store.implicit_imageblock.v4f16(<4 x half> %scaled, i32 0, <2 x i16> %tpos, i32 0, i16 0)
  %c0 = extractelement <4 x half> %scaled, i32 0
  %f0 = fpext half %c0 to float
  store float %f0, ptr addrspace(1) %out_buf, align 4
  ret void
}

; 9. Negative: non-zero implicit imageblock slice must fail closed
define void @compute_implicit_imageblock_bad_slice(ptr addrspace(4) %imgblk, <2 x i16> %tpos, ptr addrspace(1) writeonly %out_buf) local_unnamed_addr {
entry:
  %c = call <4 x half> @air.load.implicit_imageblock.v4f16(i32 0, <2 x i16> %tpos, i32 1, i16 0)
  %c0 = extractelement <4 x half> %c, i32 0
  %f0 = fpext half %c0 to float
  store float %f0, ptr addrspace(1) %out_buf, align 4
  ret void
}

; Varyings that match by name only: the fragment inputs are reordered, skip members, and include one
; the vertex shader never writes.
define <{ <4 x float>, <4 x float>, <2 x float>, <4 x float>, <4 x float> }> @link_vs(i32 %vid) local_unnamed_addr {
  %x = uitofp i32 %vid to float
  %v = insertelement <4 x float> <float 0.0, float 1.0, float 2.0, float 3.0>, float %x, i32 0
  %b = insertelement <2 x float> <float 0.0, float 7.0>, float %x, i32 0
  %r0 = insertvalue <{ <4 x float>, <4 x float>, <2 x float>, <4 x float>, <4 x float> }> undef, <4 x float> %v, 0
  %r1 = insertvalue <{ <4 x float>, <4 x float>, <2 x float>, <4 x float>, <4 x float> }> %r0, <4 x float> %v, 1
  %r2 = insertvalue <{ <4 x float>, <4 x float>, <2 x float>, <4 x float>, <4 x float> }> %r1, <2 x float> %b, 2
  %r3 = insertvalue <{ <4 x float>, <4 x float>, <2 x float>, <4 x float>, <4 x float> }> %r2, <4 x float> %v, 3
  %r4 = insertvalue <{ <4 x float>, <4 x float>, <2 x float>, <4 x float>, <4 x float> }> %r3, <4 x float> %v, 4
  ret <{ <4 x float>, <4 x float>, <2 x float>, <4 x float>, <4 x float> }> %r4
}

define <4 x float> @link_fs_reordered(i32 %pid, <4 x float> %c, <4 x float> %missing, <4 x float> %a) local_unnamed_addr {
  %p = uitofp i32 %pid to float
  %p4 = insertelement <4 x float> zeroinitializer, float %p, i32 0
  %s0 = fadd <4 x float> %c, %p4
  %s1 = fadd <4 x float> %s0, %missing
  %s2 = fmul <4 x float> %s1, %a
  ret <4 x float> %s2
}

define <4 x float> @link_fs_unused(<4 x float> %pos, <4 x float> %a, <2 x float> %b, <4 x float> %c) local_unnamed_addr {
  ret <4 x float> %c
}

; Mesh shader as Apple's compiler emits it: vertex and primitive data are both index 0, told apart by
; list and by user(locnN).
define void @mesh_per_prim(ptr addrspace(7) %out, i32 %tid) local_unnamed_addr {
  %x = uitofp i32 %tid to float
  %v = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0
  call void @air.set_position_mesh(ptr addrspace(7) %out, i32 %tid, <4 x float> %v)
  call void @air.set_vertex_data_mesh.v4f32(ptr addrspace(7) %out, i32 0, i32 %tid, <4 x float> %v)
  call void @air.set_indices_mesh.v2i8(ptr addrspace(7) %out, i32 0, <2 x i8> <i8 0, i8 1>)
  call void @air.set_index_mesh(ptr addrspace(7) %out, i32 2, i8 2)
  call void @air.set_primitive_data_mesh.v4f32(ptr addrspace(7) %out, i32 0, i32 %tid, <4 x float> %v)
  call void @air.set_primitive_count_mesh(ptr addrspace(7) %out, i32 1)
  ret void
}

define <4 x float> @frag_per_prim(<4 x float> %v, <4 x float> %p) local_unnamed_addr {
  %s = fadd <4 x float> %v, %p
  ret <4 x float> %s
}

define void @mesh_builtins(ptr addrspace(7) %out, i32 %tid) local_unnamed_addr {
  %cull = icmp eq i32 %tid, 3
  call void @air.set_position_mesh(ptr addrspace(7) %out, i32 %tid, <4 x float> zeroinitializer)
  call void @air.set_point_size_mesh(ptr addrspace(7) %out, i32 %tid, float 2.0)
  call void @air.set_clip_distance_mesh(ptr addrspace(7) %out, i32 0, i32 %tid, float 1.0)
  call void @air.set_clip_distance_mesh(ptr addrspace(7) %out, i32 1, i32 %tid, float 2.0)
  call void @air.set_index_mesh(ptr addrspace(7) %out, i32 %tid, i8 0)
  call void @air.set_primitive_id_mesh(ptr addrspace(7) %out, i32 %tid, i32 %tid)
  call void @air.set_render_target_array_index_mesh.i32(ptr addrspace(7) %out, i32 %tid, i32 1)
  call void @air.set_viewport_array_index_mesh.i32(ptr addrspace(7) %out, i32 %tid, i32 0)
  call void @air.set_primitive_culled_mesh(ptr addrspace(7) %out, i32 %tid, i1 %cull)
  call void @air.set_primitive_data_mesh.i32(ptr addrspace(7) %out, i32 0, i32 %tid, i32 %tid)
  call void @air.set_primitive_count_mesh(ptr addrspace(7) %out, i32 8)
  ret void
}

define <4 x float> @frag_builtins(i32 %k, i32 %pid) local_unnamed_addr {
  %s = add i32 %k, %pid
  %f = uitofp i32 %s to float
  %r = insertelement <4 x float> zeroinitializer, float %f, i32 0
  ret <4 x float> %r
}

declare void @air.set_position_mesh(ptr addrspace(7), i32, <4 x float>)
declare void @air.set_vertex_data_mesh.v4f32(ptr addrspace(7), i32, i32, <4 x float>)
declare void @air.set_primitive_data_mesh.v4f32(ptr addrspace(7), i32, i32, <4 x float>)
declare void @air.set_primitive_data_mesh.i32(ptr addrspace(7), i32, i32, i32)
declare void @air.set_index_mesh(ptr addrspace(7), i32, i8)
declare void @air.set_indices_mesh.v2i8(ptr addrspace(7), i32, <2 x i8>)
declare void @air.set_primitive_count_mesh(ptr addrspace(7), i32)
declare void @air.set_point_size_mesh(ptr addrspace(7), i32, float)
declare void @air.set_clip_distance_mesh(ptr addrspace(7), i32, i32, float)
declare void @air.set_primitive_id_mesh(ptr addrspace(7), i32, i32)
declare void @air.set_render_target_array_index_mesh.i32(ptr addrspace(7), i32, i32)
declare void @air.set_viewport_array_index_mesh.i32(ptr addrspace(7), i32, i32)
declare void @air.set_primitive_culled_mesh(ptr addrspace(7), i32, i1)
declare void @air.set_vertex_data_mesh.v2i16(ptr addrspace(7), i32, i32, <2 x i16>)
declare i8 @air.imageblock_read.i8(ptr addrspace(4), <2 x i32>)
declare float @air.imageblock_read.f32.off(ptr addrspace(4), <2 x i32>, i32)

define void @mesh_signed_short_out(ptr addrspace(7) %out, i32 %tid) local_unnamed_addr {
  %s16 = trunc i32 %tid to i16
  %v0 = insertelement <2 x i16> undef, i16 %s16, i32 0
  %v1 = insertelement <2 x i16> %v0, i16 -3, i32 1
  call void @air.set_position_mesh(ptr addrspace(7) %out, i32 %tid, <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>)
  call void @air.set_vertex_data_mesh.v2i16(ptr addrspace(7) %out, i32 0, i32 %tid, <2 x i16> %v1)
  call void @air.set_index_mesh(ptr addrspace(7) %out, i32 0, i8 0)
  call void @air.set_index_mesh(ptr addrspace(7) %out, i32 1, i8 1)
  call void @air.set_index_mesh(ptr addrspace(7) %out, i32 2, i8 2)
  call void @air.set_primitive_count_mesh(ptr addrspace(7) %out, i32 1)
  ret void
}

define <4 x float> @frag_inline_buf(<4 x float> %v, ptr addrspace(1) %buf) local_unnamed_addr {
  %c = load float, ptr addrspace(1) %buf, align 4
  %r = insertelement <4 x float> %v, float %c, i32 0
  ret <4 x float> %r
}

define <4 x float> @post_tess_stride_i8_cp(<3 x float> %bc, i32 %pid, ptr %cp2, ptr %cp8) local_unnamed_addr {
  %p2 = getelementptr <2 x float>, ptr %cp2, i32 %pid
  %v2 = load <2 x float>, ptr %p2, align 8
  %p8 = getelementptr i8, ptr %cp8, i32 %pid
  %v8 = load i8, ptr %p8, align 1
  %f8 = uitofp i8 %v8 to float
  %x = extractelement <2 x float> %v2, i32 0
  %y = extractelement <2 x float> %v2, i32 1
  %r0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0
  %r1 = insertelement <4 x float> %r0, float %y, i32 1
  %r2 = insertelement <4 x float> %r1, float %f8, i32 2
  ret <4 x float> %r2
}

define void @tile_imageblock_align_edge(ptr addrspace(4) %ib, <2 x i32> %xy, ptr addrspace(1) %out, i32 %dyn_off) local_unnamed_addr {
  %b = call i8 @air.imageblock_read.i8(ptr addrspace(4) %ib, <2 x i32> %xy)
  %f = call float @air.imageblock_read.f32.off(ptr addrspace(4) %ib, <2 x i32> %xy, i32 %dyn_off)
  %bf = uitofp i8 %b to float
  %s = fadd float %bf, %f
  store float %s, ptr addrspace(1) %out, align 4
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!80, !90}
!air.object = !{!10}
!air.mesh = !{!20, !30, !230, !250, !270}
!air.vertex = !{!40, !50, !200, !290}
!air.tile = !{!60, !300}
!air.fragment = !{!70, !210, !220, !240, !260, !280}

!0 = !{i32 2, i32 7, i32 0}
!1 = !{!"Metal", i32 3, i32 2, i32 0}

; Object entry
!10 = !{ptr @obj_cull_launch, !11, !12, !16}
!11 = !{}
!12 = !{!13, !14, !15, !17}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float*"}
!14 = !{i32 1, !"air.object_data", i32 64, !"air.address_space", i32 7}
!15 = !{i32 2, !"air.mesh_grid_properties"}
!16 = !{!"air.reqd_workgroup_size", i32 32, i32 1, i32 1}
!17 = !{i32 3, !"air.thread_index_in_threadgroup"}

; Basic 64-prim mesh entry
!20 = !{ptr @mesh_tri_basic, !21, !22, !25, !26}
!21 = !{}
!22 = !{!23, !24, !27}
!23 = !{i32 0, !"air.object_data", i32 64, !"air.address_space", i32 7}
!24 = !{i32 1, !"air.mesh", !"air.arg_type_name", !"mesh<vtx, prim, 64, 64, topology::triangle>"}
!25 = !{!"air.mesh_properties", !"air.max_vertices", i32 64, !"air.max_primitives", i32 64, !"air.topology", !"triangle", !"air.has_object_stage"}
!26 = !{!"air.reqd_workgroup_size", i32 32, i32 1, i32 1}
!27 = !{i32 2, !"air.thread_index_in_threadgroup"}

; 512-prim mesh entry (tests 512 -> 256 split contract)
!30 = !{ptr @mesh_tri_512, !31, !32, !34, !35}
!31 = !{}
!32 = !{!33, !36}
!33 = !{i32 0, !"air.mesh", !"air.arg_type_name", !"mesh<vtx, prim, 128, 512, topology::triangle>"}
!34 = !{!"air.mesh_properties", !"air.max_vertices", i32 128, !"air.max_primitives", i32 512, !"air.topology", !"triangle"}
!35 = !{!"air.reqd_workgroup_size", i32 64, i32 1, i32 1}
!36 = !{i32 1, !"air.thread_index_in_threadgroup"}

; Post-tessellation triangle vertex entry
!40 = !{ptr @post_tess_tri_vert, !41, !44, !49}
!41 = !{!42, !43}
!42 = !{!"air.position", !"air.arg_type_name", !"float4"}
!43 = !{!"air.vertex_output", !"user(locn0)", !"air.arg_type_name", !"float4"}
!44 = !{!45, !46, !47, !48}
!45 = !{i32 0, !"air.position_in_patch", !"air.arg_type_name", !"float3"}
!46 = !{i32 1, !"air.patch_id", !"air.arg_type_name", !"uint"}
!47 = !{i32 2, !"air.patch_control_point", i32 0, !"air.arg_type_name", !"float4*"}
!48 = !{i32 3, !"air.patch_control_point", i32 0, !"air.arg_type_name", !"float4"}
!49 = !{!"air.patch", !"triangle", i32 3}

; Post-tessellation quad vertex entry
!50 = !{ptr @post_tess_quad_vert, !41, !51, !54}
!51 = !{!52, !53}
!52 = !{i32 0, !"air.position_in_patch", !"air.arg_type_name", !"float2"}
!53 = !{i32 1, !"air.patch_id", !"air.arg_type_name", !"uint"}
!54 = !{!"air.patch", !"quad", i32 4}

; Tile imageblock entry
!60 = !{ptr @tile_imageblock_rw, !61, !62, !66}
!61 = !{}
!62 = !{!63, !64, !65}
!63 = !{i32 0, !"air.imageblock", !"air.imageblock_data_size", i32 16, !"air.address_space", i32 4, !"air.arg_type_name", !"imageblock<float4, layout_implicit>"}
!64 = !{i32 1, !"air.thread_position_in_tile", !"air.arg_type_name", !"uint2"}
!65 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float*"}
!66 = !{!"air.reqd_workgroup_size", i32 16, i32 16, i32 1}

; Paired fragment entry
!70 = !{ptr @mesh_frag_color, !71, !73}
!71 = !{!72}
!72 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!73 = !{!74}
!74 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.perspective", !"air.arg_type_name", !"float4"}

; Compute implicit-layout imageblock entries (sz omitted -> inferred from arg_type_align_size=8)
!80 = !{ptr @compute_implicit_imageblock_rw, !81, !82, !86}
!81 = !{}
!82 = !{!83, !84, !85}
!83 = !{i32 0, !"air.imageblock", !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"imageblock<ColorData, layout_implicit>"}
!84 = !{i32 1, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2"}
!85 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float*"}
!86 = !{!"air.reqd_workgroup_size", i32 16, i32 16, i32 1}

!90 = !{ptr @compute_implicit_imageblock_bad_slice, !81, !82, !86}

!200 = !{ptr @link_vs, !201, !207}
!201 = !{!42, !202, !203, !204, !205}
!202 = !{!"air.vertex_output", !"generated(1aDv4_f)", !"air.arg_type_name", !"float4"}
!203 = !{!"air.vertex_output", !"generated(1bDv2_f)", !"air.arg_type_name", !"float2"}
!204 = !{!"air.vertex_output", !"generated(1cDv4_f)", !"air.arg_type_name", !"float4"}
!205 = !{!"air.vertex_output", !"user(locn1)", !"air.arg_type_name", !"float4"}
!207 = !{!208}
!208 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint"}

!210 = !{ptr @link_fs_reordered, !71, !211}
!211 = !{!212, !213, !214, !215}
!212 = !{i32 0, !"air.primitive_id", !"air.arg_type_name", !"uint"}
!213 = !{i32 1, !"air.fragment_input", !"generated(1cDv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4"}
!214 = !{i32 2, !"air.fragment_input", !"generated(7missingDv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4"}
!215 = !{i32 3, !"air.fragment_input", !"generated(1aDv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4"}

!220 = !{ptr @link_fs_unused, !71, !221}
!221 = !{!222, !223, !224, !225}
!222 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}
!223 = !{i32 1, !"air.fragment_input", !"generated(1aDv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_unused"}
!224 = !{i32 2, !"air.fragment_input", !"generated(1bDv2_f)", !"air.flat", !"air.arg_type_name", !"float2", !"air.arg_unused"}
!225 = !{i32 3, !"air.fragment_input", !"generated(1cDv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4"}

!230 = !{ptr @mesh_per_prim, !11, !231}
!231 = !{!232, !238}
!232 = !{i32 0, !"air.mesh", !233, !"air.arg_type_name", !"mesh<VertOut, PrimOut, 4, 2, triangle>"}
!233 = !{!"air.mesh_type_info", !234, !236, i32 4, i32 2, !"air.triangle"}
!234 = !{!42, !235}
!235 = !{!"air.mesh_vertex_data", i32 0, !"user(locn0)", !"air.arg_type_name", !"float4"}
!236 = !{!237}
!237 = !{!"air.mesh_primitive_data", i32 0, !"user(locn1)", !"air.arg_type_name", !"float4"}
!238 = !{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint"}
!240 = !{ptr @frag_per_prim, !71, !241}
!241 = !{!242, !243}
!242 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4"}
!243 = !{i32 1, !"air.fragment_input", !"user(locn1)", !"air.flat", !"air.arg_type_name", !"float4"}

!250 = !{ptr @mesh_builtins, !11, !251}
!251 = !{!252, !238}
!252 = !{i32 0, !"air.mesh", !253, !"air.arg_type_name", !"mesh<V, P, 8, 8, point>"}
!253 = !{!"air.mesh_type_info", !254, !255, i32 8, i32 8, !"air.point"}
!254 = !{!42}
!255 = !{!256}
!256 = !{!"air.mesh_primitive_data", i32 0, !"generated(1kj)", !"air.arg_type_name", !"uint"}
!260 = !{ptr @frag_builtins, !71, !261}
!261 = !{!262, !263}
!262 = !{i32 0, !"air.fragment_input", !"generated(1kj)", !"air.flat", !"air.arg_type_name", !"uint"}
!263 = !{i32 1, !"air.primitive_id", !"air.arg_type_name", !"uint"}

!270 = !{ptr @mesh_signed_short_out, !11, !271}
!271 = !{!272, !238}
!272 = !{i32 0, !"air.mesh", !273, !"air.arg_type_name", !"mesh<VS, PS, 4, 2, triangle>"}
!273 = !{!"air.mesh_type_info", !274, !11, i32 4, i32 2, !"air.triangle"}
!274 = !{!42, !275}
!275 = !{!"air.mesh_vertex_data", i32 0, !"user(locn0)", !"air.arg_type_name", !"short2"}

!280 = !{ptr @frag_inline_buf, !71, !281}
!281 = !{!282, !283}
!282 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4"}
!283 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float*"}

!290 = !{ptr @post_tess_stride_i8_cp, !291, !292, !49}
!291 = !{!42}
!292 = !{!45, !46, !293, !294}
!293 = !{i32 2, !"air.patch_control_point", i32 0, !"air.arg_type_name", !"float2*"}
!294 = !{i32 3, !"air.patch_control_point", i32 1, !"air.arg_type_name", !"uchar*"}

!300 = !{ptr @tile_imageblock_align_edge, !61, !301, !66}
!301 = !{!63, !64, !65, !302}
!302 = !{i32 3, !"air.thread_index_in_tile", !"air.arg_type_name", !"uint"}
