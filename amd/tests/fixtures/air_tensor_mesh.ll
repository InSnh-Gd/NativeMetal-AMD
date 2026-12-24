; SPDX-License-Identifier: BSD-2-Clause-Patent
; Tensors read, written and multiplied by an object function and by a mesh function.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64"
target triple = "air64_v28-apple-macosx26.0.0"

%mm = type { i32, i32, i32, i8, i8, i8, i32 }
@desc = internal constant %mm { i32 4, i32 8, i32 16, i8 0, i8 0, i8 0, i32 0 }

declare void @air.mesh_grid_properties.set_threadgroups_per_grid(ptr addrspace(3), <3 x i32>)
declare void @air.mesh.set_counts(ptr addrspace(3), i32, i32)
declare void @air.mesh.set_vertex.pos(ptr addrspace(3), i32, <4 x float>)
declare void @air.mesh.set_index(ptr addrspace(3), i32, <3 x i32>)
declare ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1), i16, ptr, i8)
declare void @__tensorops_impl_matmul2d_op_run_single_thread_dv_f16_dv_f16_dv_f16(ptr, ptr, i32, ptr, i32, ptr, i32)

; Multiplies %a and %b into %c on every thread, then sends column 0 of %a on in the payload.
define void @obj_tensor(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c, ptr addrspace(7) %payload, ptr addrspace(3) %grid, i32 %tid) {
entry:
  %ha = alloca ptr addrspace(1), align 8
  %hb = alloca ptr addrspace(1), align 8
  %hc = alloca ptr addrspace(1), align 8
  %at = alloca [2 x i32], align 4
  store ptr addrspace(1) %a, ptr %ha, align 8
  store ptr addrspace(1) %b, ptr %hb, align 8
  store ptr addrspace(1) %c, ptr %hc, align 8
  call void @__tensorops_impl_matmul2d_op_run_single_thread_dv_f16_dv_f16_dv_f16(ptr @desc, ptr %ha, i32 0, ptr %hb, i32 0, ptr %hc, i32 0)
  %x = getelementptr inbounds [2 x i32], ptr %at, i64 0, i64 0
  store i32 0, ptr %x, align 4
  %y = getelementptr inbounds [2 x i32], ptr %at, i64 0, i64 1
  store i32 %tid, ptr %y, align 4
  %p = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) %a, i16 2, ptr %at, i8 1)
  %v = load half, ptr addrspace(1) %p, align 2
  %f = fpext half %v to float
  %i = zext i32 %tid to i64
  %q = getelementptr inbounds float, ptr addrspace(7) %payload, i64 %i
  store float %f, ptr addrspace(7) %q, align 4
  call void @air.mesh_grid_properties.set_threadgroups_per_grid(ptr addrspace(3) %grid, <3 x i32> <i32 1, i32 1, i32 1>)
  ret void
}

; Positions come from %a and from the payload; every thread also writes one element of %w.
define void @mesh_tensor(ptr addrspace(7) readonly %payload, ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c, ptr addrspace(1) %w, ptr addrspace(3) %out, i32 %tid) {
entry:
  %ha = alloca ptr addrspace(1), align 8
  %hb = alloca ptr addrspace(1), align 8
  %hc = alloca ptr addrspace(1), align 8
  %at = alloca [2 x i32], align 4
  store ptr addrspace(1) %a, ptr %ha, align 8
  store ptr addrspace(1) %b, ptr %hb, align 8
  store ptr addrspace(1) %c, ptr %hc, align 8
  call void @__tensorops_impl_matmul2d_op_run_single_thread_dv_f16_dv_f16_dv_f16(ptr @desc, ptr %ha, i32 0, ptr %hb, i32 0, ptr %hc, i32 0)
  call void @air.mesh.set_counts(ptr addrspace(3) %out, i32 32, i32 1)
  %x = getelementptr inbounds [2 x i32], ptr %at, i64 0, i64 0
  store i32 1, ptr %x, align 4
  %y = getelementptr inbounds [2 x i32], ptr %at, i64 0, i64 1
  store i32 %tid, ptr %y, align 4
  %p = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) %a, i16 2, ptr %at, i8 1)
  %v = load half, ptr addrspace(1) %p, align 2
  %f = fpext half %v to float
  %i = zext i32 %tid to i64
  %q = getelementptr inbounds float, ptr addrspace(7) %payload, i64 %i
  %s = load float, ptr addrspace(7) %q, align 4
  %p0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %f, i32 0
  %p1 = insertelement <4 x float> %p0, float %s, i32 1
  call void @air.mesh.set_vertex.pos(ptr addrspace(3) %out, i32 %tid, <4 x float> %p1)
  call void @air.mesh.set_index(ptr addrspace(3) %out, i32 0, <3 x i32> <i32 0, i32 1, i32 2>)
  store i32 %tid, ptr %x, align 4
  store i32 0, ptr %y, align 4
  %o = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) %w, i16 2, ptr %at, i8 0)
  %d = fadd float %f, %s
  store float %d, ptr addrspace(1) %o, align 4
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.object = !{!10}
!air.mesh = !{!20}
!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 4, i32 0, i32 0}
!2 = !{}
!3 = !{!"air.reqd_workgroup_size", i32 32, i32 1, i32 1}

!10 = !{ptr @obj_tensor, !2, !11, !3}
!11 = !{!12, !13, !14, !15, !16, !17}
!12 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>"}
!13 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>"}
!14 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>"}
!15 = !{i32 3, !"air.object_data", i32 128, !"air.address_space", i32 7}
!16 = !{i32 4, !"air.mesh_grid_properties"}
!17 = !{i32 5, !"air.thread_index_in_threadgroup"}

!20 = !{ptr @mesh_tensor, !2, !21, !29, !3}
!21 = !{!22, !23, !24, !25, !26, !27, !28}
!22 = !{i32 0, !"air.object_data", i32 128, !"air.address_space", i32 7}
!23 = !{i32 1, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>"}
!24 = !{i32 2, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>"}
!25 = !{i32 3, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>"}
!26 = !{i32 4, !"air.tensor", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>"}
!27 = !{i32 5, !"air.mesh", !"air.arg_type_name", !"mesh<vtx, void, 64, 64, topology::triangle>"}
!28 = !{i32 6, !"air.thread_index_in_threadgroup"}
!29 = !{!"air.mesh_properties", !"air.max_vertices", i32 64, !"air.max_primitives", i32 64, !"air.topology", !"triangle", !"air.has_object_stage"}
