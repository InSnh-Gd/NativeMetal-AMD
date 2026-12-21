; SPDX-License-Identifier: BSD-2-Clause-Patent
target triple = "air64-apple-macosx26.0.0"

%op = type { i32, i32, i32, i8, i8, i8, i32 }
%view = type { { { { [2 x i32] } } }, ptr addrspace(1) }
@shape = internal constant %op { i32 128, i32 64, i32 0, i8 0, i8 0, i8 0, i32 0 }

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare i32 @air.get_simdgroup_size.i32()
declare void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32(ptr, ptr, i32, ptr, i32, ptr, i32, i32)

define void @rectangular(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c, <2 x i32> %group) {
  %desc = alloca %op
  %x = extractelement <2 x i32> %group, i32 0
  %y = extractelement <2 x i32> %group, i32 1
  %col = shl i32 %x, 6
  %row = shl i32 %y, 7
  %av = alloca %view
  %ax = getelementptr %view, ptr %av, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0
  store i32 0, ptr %ax
  %ay = getelementptr %view, ptr %av, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1
  store i32 %row, ptr %ay
  %ap = getelementptr %view, ptr %av, i32 0, i32 1
  store ptr addrspace(1) %a, ptr %ap
  %bv = alloca %view
  %bx = getelementptr %view, ptr %bv, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0
  store i32 %col, ptr %bx
  %by = getelementptr %view, ptr %bv, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1
  store i32 0, ptr %by
  %bp = getelementptr %view, ptr %bv, i32 0, i32 1
  store ptr addrspace(1) %b, ptr %bp
  %cv = alloca %view
  %cx = getelementptr %view, ptr %cv, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0
  store i32 %col, ptr %cx
  %cy = getelementptr %view, ptr %cv, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1
  store i32 %row, ptr %cy
  %cp = getelementptr %view, ptr %cv, i32 0, i32 1
  store ptr addrspace(1) %c, ptr %cp
  %width = call i32 @air.get_simdgroup_size.i32()
  %threads = shl i32 %width, 2
  call void @llvm.memcpy.p0.p0.i64(ptr %desc, ptr @shape, i64 20, i1 false)
  call void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32(ptr %desc, ptr %av, i32 1, ptr %bv, i32 1, ptr %cv, i32 1, i32 %threads)
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @rectangular, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>"}
!4 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>"}
!5 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>"}
!6 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint2"}
