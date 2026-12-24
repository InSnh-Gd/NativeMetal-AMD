; SPDX-License-Identifier: BSD-2-Clause-Patent
; Tensor forms of later language versions, cooperative operands and convolutions, one kernel each.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%mm = type { i32, i32, i32, i8, i8, i8, i32 }
%conv = type { <4 x i32>, <4 x i32>, <2 x i32>, i32, i32, <2 x i32>, <2 x i32>, i32, i8, i32 }

@d_cin_f32 = internal constant %mm { i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0 }
@d_cin_f32x4 = internal constant %mm { i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0 }
@d_cin_h4 = internal constant %mm { i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0 }
@d_cin_left = internal constant %mm { i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0 }
@d_cin_right = internal constant %mm { i32 32, i32 40, i32 32, i8 0, i8 0, i8 0, i32 1 }
@d_cin_i8 = internal constant %mm { i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0 }
@d_v2_h = internal constant %mm { i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0 }
@d_v2_e4m3 = internal constant %mm { i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0 }
@d_v2_e5m2 = internal constant %mm { i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0 }
@d_cv_f32 = internal constant %conv { <4 x i32> <i32 3, i32 5, i32 4, i32 2>, <4 x i32> <i32 2, i32 9, i32 7, i32 2>, <2 x i32> <i32 3, i32 2>, i32 0, i32 0, <2 x i32> <i32 2, i32 1>, <2 x i32> <i32 1, i32 2>, i32 1, i8 0, i32 0 }
@d_cv_dyn = internal constant %conv { <4 x i32> <i32 -1, i32 -1, i32 -1, i32 -1>, <4 x i32> <i32 -1, i32 -1, i32 -1, i32 -1>, <2 x i32> <i32 3, i32 3>, i32 0, i32 0, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>, i32 1, i8 0, i32 0 }
@d_cv_i8 = internal constant %conv { <4 x i32> <i32 4, i32 4, i32 4, i32 1>, <4 x i32> <i32 3, i32 6, i32 6, i32 1>, <2 x i32> <i32 3, i32 3>, i32 0, i32 0, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>, i32 1, i8 0, i32 1 }
@d_cv_coop = internal constant %conv { <4 x i32> <i32 4, i32 5, i32 5, i32 1>, <4 x i32> <i32 3, i32 5, i32 5, i32 1>, <2 x i32> <i32 3, i32 3>, i32 0, i32 0, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>, i32 1, i8 0, i32 1 }
@d_cv_tile_f32 = internal constant %conv { <4 x i32> <i32 20, i32 37, i32 2, i32 2>, <4 x i32> <i32 6, i32 75, i32 3, i32 2>, <2 x i32> <i32 3, i32 2>, i32 0, i32 0, <2 x i32> <i32 2, i32 1>, <2 x i32> <i32 1, i32 2>, i32 1, i8 0, i32 0 }
@d_cv_tile_f16 = internal constant %conv { <4 x i32> <i32 16, i32 24, i32 3, i32 1>, <4 x i32> <i32 32, i32 24, i32 3, i32 1>, <2 x i32> <i32 3, i32 3>, i32 0, i32 0, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>, i32 1, i8 0, i32 1 }
@d_cv_tile_i8 = internal constant %conv { <4 x i32> <i32 20, i32 16, i32 2, i32 1>, <4 x i32> <i32 5, i32 18, i32 3, i32 1>, <2 x i32> <i32 3, i32 2>, i32 0, i32 0, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>, i32 1, i8 0, i32 1 }
@d_cv_tile_mix = internal constant %conv { <4 x i32> <i32 36, i32 40, i32 1, i32 1>, <4 x i32> <i32 18, i32 40, i32 2, i32 1>, <2 x i32> <i32 2, i32 2>, i32 0, i32 0, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>, i32 1, i8 0, i32 0 }
@d_cv_tile_coop = internal constant %conv { <4 x i32> <i32 32, i32 32, i32 3, i32 1>, <4 x i32> <i32 16, i32 32, i32 3, i32 1>, <2 x i32> <i32 3, i32 3>, i32 0, i32 0, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>, i32 1, i8 0, i32 1 }

define void @cin_f32(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 1
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  %n0 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 0, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  %s0 = alloca i8, i64 %n0, align 4
  %n1 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 1, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  %s1 = alloca i8, i64 %n1, align 4
  %n2 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 2, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  %s2 = alloca i8, i64 %n2, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 0, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f32(i32 0, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, ptr %h0, i32 0, i32 2, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 1, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s1, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f32(i32 1, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s1, ptr %h1, i32 0, i32 2, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  %p0 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 0, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, i16 -1, i32 268435488, i32 268435488, i32 268435488)
  %p1 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 1, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s1, i16 -1, i32 268435488, i32 268435488, i32 268435488)
  %p2 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i16 -1, i32 268435488, i32 268435488, i32 268435488)
  call void @__tensorops_impl_matmul2d_op_run_cooperative_f32_f32_f32(ptr @d_cin_f32, ptr %p0, ptr %p1, ptr %p2, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32 2, i32 40, i32 24, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, ptr %h2, i32 0, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  ret void
}

define void @cin_f32x4(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 4
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  %n0 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 0, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  %s0 = alloca i8, i64 %n0, align 4
  %n1 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 1, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  %s1 = alloca i8, i64 %n1, align 4
  %n2 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 2, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  %s2 = alloca i8, i64 %n2, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 0, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, ptr %s0, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f32(i32 0, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, ptr %s0, ptr %h0, i32 0, i32 2, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 1, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, ptr %s1, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f32(i32 1, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, ptr %s1, ptr %h1, i32 0, i32 2, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, ptr %s2, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  %p0 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 0, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, ptr %s0, i16 -1, i32 268435488, i32 268435488, i32 268435488)
  %p1 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 1, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, ptr %s1, i16 -1, i32 268435488, i32 268435488, i32 268435488)
  %p2 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, ptr %s2, i16 -1, i32 268435488, i32 268435488, i32 268435488)
  call void @__tensorops_impl_matmul2d_op_run_cooperative_f32_f32_f32(ptr @d_cin_f32x4, ptr %p0, ptr %p1, ptr %p2, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32 2, i32 64, i32 64, i32 48, i8 0, i8 1, i8 0, i32 0, ptr %s2, ptr %h2, i32 0, i32 268435488, i32 268435488, i32 268435488, i32 %th)
  ret void
}

define void @cin_h4(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 4
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  %n0 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 0, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, i32 268435472, i32 268435472, i32 268435488, i32 %th)
  %s0 = alloca i8, i64 %n0, align 4
  %n1 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 1, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, i32 268435472, i32 268435472, i32 268435488, i32 %th)
  %s1 = alloca i8, i64 %n1, align 4
  %n2 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 2, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, i32 268435472, i32 268435472, i32 268435488, i32 %th)
  %s2 = alloca i8, i64 %n2, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 0, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, i32 268435472, i32 268435472, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f16(i32 0, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, ptr %h0, i32 0, i32 2, i32 268435472, i32 268435472, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 1, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s1, i32 268435472, i32 268435472, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f16(i32 1, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s1, ptr %h1, i32 0, i32 2, i32 268435472, i32 268435472, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i32 268435472, i32 268435472, i32 268435488, i32 %th)
  %p0 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 0, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, i16 -1, i32 268435472, i32 268435472, i32 268435488)
  %p1 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 1, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s1, i16 -1, i32 268435472, i32 268435472, i32 268435488)
  %p2 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i16 -1, i32 268435472, i32 268435472, i32 268435488)
  call void @__tensorops_impl_matmul2d_op_run_cooperative_f16_f16_f32(ptr @d_cin_h4, ptr %p0, ptr %p1, ptr %p2, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32 2, i32 64, i32 48, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, ptr %h2, i32 0, i32 268435472, i32 268435472, i32 268435488, i32 %th)
  ret void
}

define void @cin_left(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 2
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  %n0 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 0, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, i32 268435472, i32 268435488, i32 268435488, i32 %th)
  %s0 = alloca i8, i64 %n0, align 4
  %n2 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, i32 268435472, i32 268435488, i32 268435488, i32 %th)
  %s2 = alloca i8, i64 %n2, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 0, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, i32 268435472, i32 268435488, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f16(i32 0, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, ptr %h0, i32 0, i32 2, i32 268435472, i32 268435488, i32 268435488, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i32 268435472, i32 268435488, i32 268435488, i32 %th)
  %p0 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 0, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, i16 -1, i32 268435472, i32 268435488, i32 268435488)
  %p2 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i16 -1, i32 268435472, i32 268435488, i32 268435488)
  call void @__tensorops_impl_matmul2d_op_run_cooperative_f16_dv_f32_f32(ptr @d_cin_left, ptr %p0, ptr %h1, i32 0, ptr %p2, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, ptr %h2, i32 0, i32 268435472, i32 268435488, i32 268435488, i32 %th)
  ret void
}

define void @cin_right(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 1
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  %n1 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 1, i32 32, i32 40, i32 32, i8 0, i8 0, i8 0, i32 1, i32 -1879048176, i32 268435472, i32 268435472, i32 %th)
  %s1 = alloca i8, i64 %n1, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 1, i32 32, i32 40, i32 32, i8 0, i8 0, i8 0, i32 1, ptr %s1, i32 -1879048176, i32 268435472, i32 268435472, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f16(i32 1, i32 32, i32 40, i32 32, i8 0, i8 0, i8 0, i32 1, ptr %s1, ptr %h1, i32 0, i32 2, i32 -1879048176, i32 268435472, i32 268435472, i32 %th)
  %p1 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 1, i32 32, i32 40, i32 32, i8 0, i8 0, i8 0, i32 1, ptr %s1, i16 -1, i32 -1879048176, i32 268435472, i32 268435472)
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_f16_dv_f16(ptr @d_cin_right, ptr %h0, i32 0, ptr %p1, ptr %h2, i32 0, i32 %th)
  ret void
}

define void @cin_i8(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 2
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  %n0 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 0, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, i32 536870920, i32 8, i32 536870944, i32 %th)
  %s0 = alloca i8, i64 %n0, align 4
  %n1 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 1, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, i32 536870920, i32 8, i32 536870944, i32 %th)
  %s1 = alloca i8, i64 %n1, align 4
  %n2 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, i32 536870920, i32 8, i32 536870944, i32 %th)
  %s2 = alloca i8, i64 %n2, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 0, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, i32 536870920, i32 8, i32 536870944, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_i8(i32 0, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, ptr %h0, i32 0, i32 2, i32 536870920, i32 8, i32 536870944, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 1, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s1, i32 536870920, i32 8, i32 536870944, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_ui8(i32 1, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s1, ptr %h1, i32 0, i32 2, i32 536870920, i32 8, i32 536870944, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i32 536870920, i32 8, i32 536870944, i32 %th)
  %p0 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 0, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s0, i16 -1, i32 536870920, i32 8, i32 536870944)
  %p1 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 1, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s1, i16 -1, i32 536870920, i32 8, i32 536870944)
  %p2 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i16 -1, i32 536870920, i32 8, i32 536870944)
  call void @__tensorops_impl_matmul2d_op_run_cooperative_i8_ui8_i32(ptr @d_cin_i8, ptr %p0, ptr %p1, ptr %p2, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_i32(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, ptr %h2, i32 0, i32 536870920, i32 8, i32 536870944, i32 %th)
  ret void
}

define void @v2_h(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 1
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32_v2(ptr @d_v2_h, ptr %h0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, ptr %h1, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, ptr %h2, i32 0, i32 -1, i32 -1, i32 %th)
  ret void
}

define void @v2_e4m3(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 1
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  %n2 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, i32 268435464, i32 268435464, i32 268435488, i32 %th)
  %s2 = alloca i8, i64 %n2, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i32 268435464, i32 268435464, i32 268435488, i32 %th)
  %p2 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i16 -1, i32 268435464, i32 268435464, i32 268435488)
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_fp8e4m3_dv_fp8e4m3_f32_v2(ptr @d_v2_e4m3, ptr %h0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, ptr %h1, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, ptr %p2, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, ptr %h2, i32 0, i32 268435464, i32 268435464, i32 268435488, i32 %th)
  ret void
}

define void @v2_e5m2(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 2
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  %n2 = call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, i32 -1879048184, i32 -1879048184, i32 268435488, i32 %th)
  %s2 = alloca i8, i64 %n2, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i32 -1879048184, i32 -1879048184, i32 268435488, i32 %th)
  %p2 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, i16 -1, i32 -1879048184, i32 -1879048184, i32 268435488)
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_fp8e5m2_dv_fp8e5m2_f32_v2(ptr @d_v2_e5m2, ptr %h0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, ptr %h1, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, ptr %p2, i32 %th)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32 2, i32 32, i32 32, i32 32, i8 0, i8 0, i8 0, i32 0, ptr %s2, ptr %h2, i32 0, i32 -1879048184, i32 -1879048184, i32 268435488, i32 %th)
  ret void
}

define void @later(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2, ptr addrspace(1) %a3, ptr addrspace(1) %a4) {
entry:
  %e = alloca [2 x i32], align 4
  %st = alloca [2 x i32], align 4
  %x = alloca [2 x i32], align 4
  %y = alloca [2 x i32], align 4
  %v = alloca [64 x i8], align 8
  store [2 x i32] [i32 4, i32 3], ptr %e, align 4
  store [2 x i32] [i32 1, i32 5], ptr %st, align 4
  store [2 x i32] [i32 2, i32 1], ptr %x, align 4
  call void @air.init_strided_private_tensor.i32.global(ptr %v, i16 2, ptr addrspace(1) %a3, ptr %e, ptr %st, i8 0, ptr addrspace(1) null, i32 0, i8 -1)
  %q0 = call i32 @air.get_extent_private_tensor.i32(ptr %v, i16 2, i16 0, i16 0)
  %o0 = getelementptr i32, ptr addrspace(1) %a4, i64 0
  store i32 %q0, ptr addrspace(1) %o0, align 4
  %q1 = call ptr addrspace(1) @air.get_data_pointer_typed_private_tensor.s.i32.global(ptr %v, i16 2, ptr %x, i8 0)
  %w1 = load i32, ptr addrspace(1) %q1, align 4
  %o1 = getelementptr i32, ptr addrspace(1) %a4, i64 1
  store i32 %w1, ptr addrspace(1) %o1, align 4
  %q2 = call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) %a0, i16 2, i16 1, i16 0)
  %o2 = getelementptr i32, ptr addrspace(1) %a4, i64 2
  store i32 %q2, ptr addrspace(1) %o2, align 4
  %q3 = call i32 @air.get_tensor_extent.i32(ptr addrspace(1) %a0, i32 0)
  %o3 = getelementptr i32, ptr addrspace(1) %a4, i64 3
  store i32 %q3, ptr addrspace(1) %o3, align 4
  %q4 = call i64 @air.get_tensor_stride.i64(ptr addrspace(1) %a0, i32 1)
  %w4 = trunc i64 %q4 to i32
  %o4 = getelementptr i32, ptr addrspace(1) %a4, i64 4
  store i32 %w4, ptr addrspace(1) %o4, align 4
  %q5 = call float @air.read_tensor.f32(ptr addrspace(1) %a0, i16 2, ptr %x)
  %o5 = getelementptr i32, ptr addrspace(1) %a4, i64 5
  store float %q5, ptr addrspace(1) %o5, align 4
  %q6 = call i8 @air.read_tensor.i4(ptr addrspace(1) %a1, i16 2, ptr %x)
  %w6 = sext i8 %q6 to i32
  %o6 = getelementptr i32, ptr addrspace(1) %a4, i64 6
  store i32 %w6, ptr addrspace(1) %o6, align 4
  store [2 x i32] [i32 3, i32 1], ptr %y, align 4
  %q7 = call i8 @air.read_tensor.u4(ptr addrspace(1) %a2, i16 2, ptr %y)
  %w7 = zext i8 %q7 to i32
  %o7 = getelementptr i32, ptr addrspace(1) %a4, i64 7
  store i32 %w7, ptr addrspace(1) %o7, align 4
  store [2 x i32] [i32 9, i32 9], ptr %x, align 4
  %q8 = call float @air.read_tensor.f32(ptr addrspace(1) %a0, i16 2, ptr %x)
  %o8 = getelementptr i32, ptr addrspace(1) %a4, i64 8
  store float %q8, ptr addrspace(1) %o8, align 4
  call void @air.write_tensor.f32(ptr addrspace(1) %a0, i16 2, ptr %x, float 7.0)
  call void @air.write_tensor.f32(ptr addrspace(1) %a0, i16 2, ptr %y, float 6.0)
  call void @air.write_tensor.i4(ptr addrspace(1) %a1, i16 2, ptr %y, i8 -3)
  ret void
}

define void @cv_f32(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 1
  %off = alloca [2 x i32], align 8
  %d = alloca %conv, align 16
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %d, ptr align 16 @d_cv_f32, i64 80, i1 false)
  store [2 x i32] [i32 -1, i32 -1], ptr %off, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_convolution2d_op_run_dv_f32_dv_f32_dv_f32(ptr %d, ptr %h0, i32 0, ptr %h1, i32 0, ptr %h2, i32 0, i32 %th, ptr %off)
  ret void
}

define void @cv_dyn(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2, <3 x i32> %a3) {
entry:
  %th = extractelement <3 x i32> %a3, i64 0
  %off = alloca [2 x i32], align 8
  %d = alloca %conv, align 16
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %d, ptr align 16 @d_cv_dyn, i64 80, i1 false)
  store [2 x i32] [i32 -1, i32 -1], ptr %off, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f16(ptr %d, ptr %h0, i32 0, ptr %h1, i32 0, ptr %h2, i32 0, i32 %th, ptr %off)
  ret void
}

define void @cv_i8(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %th = add i32 0, 1
  %off = alloca [2 x i32], align 8
  %d = alloca %conv, align 16
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %d, ptr align 16 @d_cv_i8, i64 80, i1 false)
  store [2 x i32] [i32 0, i32 0], ptr %off, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_convolution2d_op_run_dv_i8_dv_ui8_dv_i32(ptr %d, ptr %h0, i32 0, ptr %h1, i32 0, ptr %h2, i32 0, i32 %th, ptr %off)
  ret void
}

define void @cv_coop(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 1
  %off = alloca [2 x i32], align 8
  %d = alloca %conv, align 16
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  %n = call i64 @__tensorops_impl_conv2d_cooperative_destination_data_size(ptr @d_cv_coop, i32 268435488, i32 -1879048176, i32 -1879048176, i32 %th)
  %sto = alloca i8, i64 %n, align 4
  %xy = alloca [4 x i32], align 4
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %d, ptr align 16 @d_cv_coop, i64 80, i1 false)
  store [2 x i32] [i32 -1, i32 -1], ptr %off, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_conv2d_cooperative_destination_tensor_init(ptr %sto, ptr %d, i32 268435488, i32 -1879048176, i32 -1879048176, i32 %th)
  call void @__tensorops_impl_convolution2d_op_cooperative_destination_tensor_load_dv_f32(ptr %d, ptr %sto, ptr %h2, i32 0, i32 4, i32 268435488, i32 -1879048176, i32 -1879048176, i32 %th)
  %p = call ptr @__tensorops_impl_conv2d_cooperative_destination_tensor_elements(ptr %sto, i16 -1, i32 268435488, i32 %th)
  call void @__tensorops_impl_convolution2d_op_run_cooperative_dv_bf_dv_bf_f32(ptr %d, ptr %h0, i32 0, ptr %h1, i32 0, ptr %p, i32 %th, ptr %off)
  %cnt = call i16 @__tensorops_impl_conv2d_cooperative_destination_tensor_num_elements(ptr %d, ptr %sto, i32 268435488, i32 -1879048176, i32 -1879048176, i32 %th)
  br label %loop
loop:
  %i = phi i16 [ 0, %entry ], [ %i1, %next ]
  %more = icmp ult i16 %i, %cnt
  br i1 %more, label %body, label %done
body:
  %ok = call i1 @__tensorops_impl_conv2d_cooperative_destination_tensor_is_valid_element(ptr %d, ptr %sto, i16 %i, i32 268435488, i32 268435488, i32 -1879048176, i32 -1879048176, i32 %th)
  br i1 %ok, label %edit, label %next
edit:
  call void @__tensorops_impl_conv2d_cooperative_destination_tensor_get_coordinate(ptr %d, ptr %sto, i16 %i, i32 268435488, ptr %xy, i32 536870944, i32 268435488, i32 -1879048176, i32 -1879048176, i32 %th)
  %el = call ptr @__tensorops_impl_conv2d_cooperative_destination_tensor_elements(ptr %sto, i16 %i, i32 268435488, i32 %th)
  %x = load i32, ptr %xy, align 4
  %yp = getelementptr [4 x i32], ptr %xy, i64 0, i64 1
  %yv = load i32, ptr %yp, align 4
  %t = mul i32 %yv, 100
  %u = add i32 %t, %x
  %f = sitofp i32 %u to float
  %old = load float, ptr %el, align 4
  %new = fadd float %old, %f
  store float %new, ptr %el, align 4
  br label %next
next:
  %i1 = add i16 %i, 1
  br label %loop
done:
  call void @__tensorops_impl_convolution2d_op_cooperative_destination_tensor_store_dv_f32(ptr %d, ptr %sto, ptr %h2, i32 0, i32 268435488, i32 -1879048176, i32 -1879048176, i32 %th)
  ret void
}

define void @cv_tile_f32(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 2
  %off = alloca [2 x i32], align 8
  %d = alloca %conv, align 16
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %d, ptr align 16 @d_cv_tile_f32, i64 80, i1 false)
  store [2 x i32] [i32 -3, i32 -1], ptr %off, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_convolution2d_op_run_dv_f32_dv_f32_dv_f32(ptr %d, ptr %h0, i32 0, ptr %h1, i32 0, ptr %h2, i32 0, i32 %th, ptr %off)
  ret void
}

define void @cv_tile_f16(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2, <3 x i32> %a3) {
entry:
  %th = extractelement <3 x i32> %a3, i64 0
  %off = alloca [2 x i32], align 8
  %d = alloca %conv, align 16
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %d, ptr align 16 @d_cv_tile_f16, i64 80, i1 false)
  store [2 x i32] [i32 -1, i32 -1], ptr %off, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f32(ptr %d, ptr %h0, i32 0, ptr %h1, i32 0, ptr %h2, i32 0, i32 %th, ptr %off)
  ret void
}

define void @cv_tile_i8(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 1
  %off = alloca [2 x i32], align 8
  %d = alloca %conv, align 16
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %d, ptr align 16 @d_cv_tile_i8, i64 80, i1 false)
  store [2 x i32] [i32 -1, i32 0], ptr %off, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_convolution2d_op_run_dv_i8_dv_ui8_dv_i32(ptr %d, ptr %h0, i32 0, ptr %h1, i32 0, ptr %h2, i32 0, i32 %th, ptr %off)
  ret void
}

define void @cv_tile_mix(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 1
  %off = alloca [2 x i32], align 8
  %d = alloca %conv, align 16
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %d, ptr align 16 @d_cv_tile_mix, i64 80, i1 false)
  store [2 x i32] [i32 0, i32 0], ptr %off, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_bf_dv_f16(ptr %d, ptr %h0, i32 0, ptr %h1, i32 0, ptr %h2, i32 0, i32 %th, ptr %off)
  ret void
}

define void @cv_tile_coop(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2) {
entry:
  %s = call i32 @air.get_simdgroup_size.i32()
  %th = mul i32 %s, 2
  %off = alloca [2 x i32], align 8
  %d = alloca %conv, align 16
  %h0 = alloca ptr addrspace(1), align 8
  %h1 = alloca ptr addrspace(1), align 8
  %h2 = alloca ptr addrspace(1), align 8
  %n = call i64 @__tensorops_impl_conv2d_cooperative_destination_data_size(ptr @d_cv_tile_coop, i32 268435488, i32 268435472, i32 268435472, i32 %th)
  %sto = alloca i8, i64 %n, align 4
  %xy = alloca [4 x i32], align 4
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %d, ptr align 16 @d_cv_tile_coop, i64 80, i1 false)
  store [2 x i32] [i32 -1, i32 -1], ptr %off, align 4
  store ptr addrspace(1) %a0, ptr %h0, align 8
  store ptr addrspace(1) %a1, ptr %h1, align 8
  store ptr addrspace(1) %a2, ptr %h2, align 8
  call void @__tensorops_impl_conv2d_cooperative_destination_tensor_init(ptr %sto, ptr %d, i32 268435488, i32 268435472, i32 268435472, i32 %th)
  call void @__tensorops_impl_convolution2d_op_cooperative_destination_tensor_load_dv_f32(ptr %d, ptr %sto, ptr %h2, i32 0, i32 4, i32 268435488, i32 268435472, i32 268435472, i32 %th)
  %p = call ptr @__tensorops_impl_conv2d_cooperative_destination_tensor_elements(ptr %sto, i16 -1, i32 268435488, i32 %th)
  call void @__tensorops_impl_convolution2d_op_run_cooperative_dv_f16_dv_f16_f32(ptr %d, ptr %h0, i32 0, ptr %h1, i32 0, ptr %p, i32 %th, ptr %off)
  %cnt = call i16 @__tensorops_impl_conv2d_cooperative_destination_tensor_num_elements(ptr %d, ptr %sto, i32 268435488, i32 268435472, i32 268435472, i32 %th)
  br label %loop
loop:
  %i = phi i16 [ 0, %entry ], [ %i1, %next ]
  %more = icmp ult i16 %i, %cnt
  br i1 %more, label %body, label %done
body:
  %ok = call i1 @__tensorops_impl_conv2d_cooperative_destination_tensor_is_valid_element(ptr %d, ptr %sto, i16 %i, i32 268435488, i32 268435488, i32 268435472, i32 268435472, i32 %th)
  br i1 %ok, label %edit, label %next
edit:
  call void @__tensorops_impl_conv2d_cooperative_destination_tensor_get_coordinate(ptr %d, ptr %sto, i16 %i, i32 268435488, ptr %xy, i32 536870944, i32 268435488, i32 268435472, i32 268435472, i32 %th)
  %el = call ptr @__tensorops_impl_conv2d_cooperative_destination_tensor_elements(ptr %sto, i16 %i, i32 268435488, i32 %th)
  %x = load i32, ptr %xy, align 4
  %yp = getelementptr [4 x i32], ptr %xy, i64 0, i64 1
  %yv = load i32, ptr %yp, align 4
  %t = mul i32 %yv, 100
  %u = add i32 %t, %x
  %f = sitofp i32 %u to float
  %old = load float, ptr %el, align 4
  %new = fadd float %old, %f
  store float %new, ptr %el, align 4
  br label %next
next:
  %i1 = add i16 %i, 1
  br label %loop
done:
  call void @__tensorops_impl_convolution2d_op_cooperative_destination_tensor_store_dv_f32(ptr %d, ptr %sto, ptr %h2, i32 0, i32 268435488, i32 268435472, i32 268435472, i32 %th)
  ret void
}

declare float @air.read_tensor.f32(ptr addrspace(1), i16, ptr)
declare i1 @__tensorops_impl_conv2d_cooperative_destination_tensor_is_valid_element(ptr, ptr, i16, i32, i32, i32, i32, i32)
declare i16 @__tensorops_impl_conv2d_cooperative_destination_tensor_num_elements(ptr, ptr, i32, i32, i32, i32)
declare i32 @air.get_extent_global_tensor.i32(ptr addrspace(1), i16, i16, i16)
declare i32 @air.get_extent_private_tensor.i32(ptr, i16, i16, i16)
declare i32 @air.get_simdgroup_size.i32()
declare i32 @air.get_tensor_extent.i32(ptr addrspace(1), i32)
declare i64 @__tensorops_impl_conv2d_cooperative_destination_data_size(ptr, i32, i32, i32, i32)
declare i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32, i32, i32, i32, i8, i8, i8, i32, i32, i32, i32, i32)
declare i64 @air.get_tensor_stride.i64(ptr addrspace(1), i32)
declare i8 @air.read_tensor.i4(ptr addrspace(1), i16, ptr)
declare i8 @air.read_tensor.u4(ptr addrspace(1), i16, ptr)
declare ptr @__tensorops_impl_conv2d_cooperative_destination_tensor_elements(ptr, i16, i32, i32)
declare ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32, i32, i32, i32, i8, i8, i8, i32, ptr, i16, i32, i32, i32)
declare ptr addrspace(1) @air.get_data_pointer_typed_private_tensor.s.i32.global(ptr, i16, ptr, i8)
declare void @__tensorops_impl_conv2d_cooperative_destination_tensor_get_coordinate(ptr, ptr, i16, i32, ptr, i32, i32, i32, i32, i32)
declare void @__tensorops_impl_conv2d_cooperative_destination_tensor_init(ptr, ptr, i32, i32, i32, i32)
declare void @__tensorops_impl_convolution2d_op_cooperative_destination_tensor_load_dv_f32(ptr, ptr, ptr, i32, i32, i32, i32, i32, i32)
declare void @__tensorops_impl_convolution2d_op_cooperative_destination_tensor_store_dv_f32(ptr, ptr, ptr, i32, i32, i32, i32, i32)
declare void @__tensorops_impl_convolution2d_op_run_cooperative_dv_bf_dv_bf_f32(ptr, ptr, i32, ptr, i32, ptr, i32, ptr)
declare void @__tensorops_impl_convolution2d_op_run_cooperative_dv_f16_dv_f16_f32(ptr, ptr, i32, ptr, i32, ptr, i32, ptr)
declare void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_bf_dv_f16(ptr, ptr, i32, ptr, i32, ptr, i32, i32, ptr)
declare void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f16(ptr, ptr, i32, ptr, i32, ptr, i32, i32, ptr)
declare void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f32(ptr, ptr, i32, ptr, i32, ptr, i32, i32, ptr)
declare void @__tensorops_impl_convolution2d_op_run_dv_f32_dv_f32_dv_f32(ptr, ptr, i32, ptr, i32, ptr, i32, i32, ptr)
declare void @__tensorops_impl_convolution2d_op_run_dv_i8_dv_ui8_dv_i32(ptr, ptr, i32, ptr, i32, ptr, i32, i32, ptr)
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32, i32, i32, i32, i8, i8, i8, i32, ptr, i32, i32, i32, i32)
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f16(i32, i32, i32, i32, i8, i8, i8, i32, ptr, ptr, i32, i32, i32, i32, i32, i32)
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f32(i32, i32, i32, i32, i8, i8, i8, i32, ptr, ptr, i32, i32, i32, i32, i32, i32)
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_i8(i32, i32, i32, i32, i8, i8, i8, i32, ptr, ptr, i32, i32, i32, i32, i32, i32)
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_ui8(i32, i32, i32, i32, i8, i8, i8, i32, ptr, ptr, i32, i32, i32, i32, i32, i32)
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32, i32, i32, i32, i8, i8, i8, i32, ptr, ptr, i32, i32, i32, i32, i32)
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_i32(i32, i32, i32, i32, i8, i8, i8, i32, ptr, ptr, i32, i32, i32, i32, i32)
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_f16_dv_f16(ptr, ptr, i32, ptr, ptr, i32, i32)
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_fp8e4m3_dv_fp8e4m3_f32_v2(ptr, ptr, i32, i32, i32, i32, i32, i32, ptr, i32, i32, i32, i32, i32, i32, ptr, i32)
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_fp8e5m2_dv_fp8e5m2_f32_v2(ptr, ptr, i32, i32, i32, i32, i32, i32, ptr, i32, i32, i32, i32, i32, i32, ptr, i32)
declare void @__tensorops_impl_matmul2d_op_run_cooperative_f16_dv_f32_f32(ptr, ptr, ptr, i32, ptr, i32)
declare void @__tensorops_impl_matmul2d_op_run_cooperative_f16_f16_f32(ptr, ptr, ptr, ptr, i32)
declare void @__tensorops_impl_matmul2d_op_run_cooperative_f32_f32_f32(ptr, ptr, ptr, ptr, i32)
declare void @__tensorops_impl_matmul2d_op_run_cooperative_i8_ui8_i32(ptr, ptr, ptr, ptr, i32)
declare void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32_v2(ptr, ptr, i32, i32, i32, i32, i32, i32, ptr, i32, i32, i32, i32, i32, i32, ptr, i32, i32, i32, i32)
declare void @air.init_strided_private_tensor.i32.global(ptr, i16, ptr addrspace(1), ptr, ptr, i8, ptr addrspace(1), i32, i8)
declare void @air.write_tensor.f32(ptr addrspace(1), i16, ptr, float)
declare void @air.write_tensor.i4(ptr addrspace(1), i16, ptr, i8)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

!air.kernel = !{!14, !19, !24, !29, !34, !39, !44, !49, !54, !61, !66, !72, !77, !82, !87, !93, !98, !103, !108}
!air.version = !{!1}
!air.language_version = !{!2}

!1 = !{i32 2, i32 8, i32 0}
!2 = !{!"Metal", i32 4, i32 0, i32 0}
!9 = !{}
!10 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a0"}
!11 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a1"}
!12 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a2"}
!13 = !{!10, !11, !12}
!14 = !{ptr @cin_f32, !9, !13}
!15 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a0"}
!16 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a1"}
!17 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a2"}
!18 = !{!15, !16, !17}
!19 = !{ptr @cin_f32x4, !9, !18}
!20 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"a0"}
!21 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"a1"}
!22 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a2"}
!23 = !{!20, !21, !22}
!24 = !{ptr @cin_h4, !9, !23}
!25 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"a0"}
!26 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a1"}
!27 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a2"}
!28 = !{!25, !26, !27}
!29 = !{ptr @cin_left, !9, !28}
!30 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 2>>", !"air.arg_name", !"a0"}
!31 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"a1"}
!32 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"a2"}
!33 = !{!30, !31, !32}
!34 = !{ptr @cin_right, !9, !33}
!35 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<char, dextents<int, 2>>", !"air.arg_name", !"a0"}
!36 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<uchar, dextents<int, 2>>", !"air.arg_name", !"a1"}
!37 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<int, dextents<int, 2>>", !"air.arg_name", !"a2"}
!38 = !{!35, !36, !37}
!39 = !{ptr @cin_i8, !9, !38}
!40 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"a0"}
!41 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"a1"}
!42 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a2"}
!43 = !{!40, !41, !42}
!44 = !{ptr @v2_h, !9, !43}
!45 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::metal_fp8_e4m3_format, dextents<int, 2>>", !"air.arg_name", !"a0"}
!46 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::metal_fp8_e4m3_format, dextents<int, 2>>", !"air.arg_name", !"a1"}
!47 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a2"}
!48 = !{!45, !46, !47}
!49 = !{ptr @v2_e4m3, !9, !48}
!50 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::metal_fp8_e5m2_format, dextents<int, 2>>", !"air.arg_name", !"a0"}
!51 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::metal_fp8_e5m2_format, dextents<int, 2>>", !"air.arg_name", !"a1"}
!52 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a2"}
!53 = !{!50, !51, !52}
!54 = !{ptr @v2_e5m2, !9, !53}
!55 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a0"}
!56 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::int4b_format, dextents<int, 2>>", !"air.arg_name", !"a1"}
!57 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::uint4b_format, dextents<int, 2>>", !"air.arg_name", !"a2"}
!58 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"a3"}
!59 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a4"}
!60 = !{!55, !56, !57, !58, !59}
!61 = !{ptr @later, !9, !60}
!62 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 4>>", !"air.arg_name", !"a0"}
!63 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 4>>", !"air.arg_name", !"a1"}
!64 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 4>>", !"air.arg_name", !"a2"}
!65 = !{!62, !63, !64}
!66 = !{ptr @cv_f32, !9, !65}
!67 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>", !"air.arg_name", !"a0"}
!68 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>", !"air.arg_name", !"a1"}
!69 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>", !"air.arg_name", !"a2"}
!70 = !{i32 3, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"a3"}
!71 = !{!67, !68, !69, !70}
!72 = !{ptr @cv_dyn, !9, !71}
!73 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<char, dextents<int, 4>>", !"air.arg_name", !"a0"}
!74 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<uchar, dextents<int, 4>>", !"air.arg_name", !"a1"}
!75 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<int, dextents<int, 4>>", !"air.arg_name", !"a2"}
!76 = !{!73, !74, !75}
!77 = !{ptr @cv_i8, !9, !76}
!78 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 4>>", !"air.arg_name", !"a0"}
!79 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 4>>", !"air.arg_name", !"a1"}
!80 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 4>>", !"air.arg_name", !"a2"}
!81 = !{!78, !79, !80}
!82 = !{ptr @cv_coop, !9, !81}
!83 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 4>>", !"air.arg_name", !"a0"}
!84 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 4>>", !"air.arg_name", !"a1"}
!85 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 4>>", !"air.arg_name", !"a2"}
!86 = !{!83, !84, !85}
!87 = !{ptr @cv_tile_f32, !9, !86}
!88 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>", !"air.arg_name", !"a0"}
!89 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>", !"air.arg_name", !"a1"}
!90 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 4>>", !"air.arg_name", !"a2"}
!91 = !{i32 3, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"a3"}
!92 = !{!88, !89, !90, !91}
!93 = !{ptr @cv_tile_f16, !9, !92}
!94 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<char, dextents<int, 4>>", !"air.arg_name", !"a0"}
!95 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<uchar, dextents<int, 4>>", !"air.arg_name", !"a1"}
!96 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<int, dextents<int, 4>>", !"air.arg_name", !"a2"}
!97 = !{!94, !95, !96}
!98 = !{ptr @cv_tile_i8, !9, !97}
!99 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>", !"air.arg_name", !"a0"}
!100 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 4>>", !"air.arg_name", !"a1"}
!101 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>", !"air.arg_name", !"a2"}
!102 = !{!99, !100, !101}
!103 = !{ptr @cv_tile_mix, !9, !102}
!104 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>", !"air.arg_name", !"a0"}
!105 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>", !"air.arg_name", !"a1"}
!106 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 4>>", !"air.arg_name", !"a2"}
!107 = !{!104, !105, !106}
!108 = !{ptr @cv_tile_coop, !9, !107}
