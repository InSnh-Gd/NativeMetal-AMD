; SPDX-License-Identifier: BSD-2-Clause-Patent
; Milestone 3 AIR compute kernels: bfloat16 arithmetic/casts/intrinsics,
; bounds-safe 8x8 simdgroup_matrix WMMA (f16/bf16/i8), and Metal 4
; air.tensor + air.tensor_ops.matmul2d (f16/bf16/fp8/i8).

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64"
target triple = "air64-apple-macosx15.0.0"

declare bfloat @air.fma.bf16(bfloat, bfloat, bfloat) local_unnamed_addr
declare bfloat @air.fabs.bf16(bfloat) local_unnamed_addr

declare <8 x float> @air.simdgroup_matrix_8x8_init_filled.f32(float) local_unnamed_addr
declare <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1), <2 x i32>, i64, i1) local_unnamed_addr
declare <8 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.f32(<8 x half>, <8 x half>, <8 x float>) local_unnamed_addr
declare void @air.simdgroup_matrix_8x8_store.f32(<8 x float>, ptr addrspace(1), <2 x i32>, i64, i1) local_unnamed_addr

declare <8 x bfloat> @air.simdgroup_matrix_8x8_load.bf16(ptr addrspace(1), <2 x i32>, i64, i1) local_unnamed_addr
declare <8 x float> @air.simdgroup_matrix_8x8_multiply.f32(<8 x bfloat>, <8 x bfloat>) local_unnamed_addr

declare <8 x i8> @air.simdgroup_matrix_8x8_load.s8(ptr addrspace(1), <2 x i32>, i64, i1) local_unnamed_addr
declare <8 x i32> @air.simdgroup_matrix_8x8_multiply_accumulate.s32(<8 x i8>, <8 x i8>, <8 x i32>) local_unnamed_addr
declare <8 x i32> @air.simdgroup_matrix_8x8_init_filled.s32(i32) local_unnamed_addr
declare void @air.simdgroup_matrix_8x8_store.s32(<8 x i32>, ptr addrspace(1), <2 x i32>, i64, i1) local_unnamed_addr

declare i32 @air.tensor.get_rank(ptr addrspace(1)) local_unnamed_addr
declare i64 @air.tensor.get_extent(ptr addrspace(1), i32) local_unnamed_addr
declare float @air.tensor.read.f32(ptr addrspace(1), <2 x i32>) local_unnamed_addr
declare void @air.tensor.write.f32(ptr addrspace(1), <2 x i32>, float) local_unnamed_addr

declare void @air.tensor_ops.matmul2d.f16_f16_f32(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.bf16_bf16_f32(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.fp8_e4m3_f32(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.i8_i8_i32(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.f16_f16_f16(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.bf16_bf16_bf16(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.f16_f16_f32.nt(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.f16_f16_f32.tn(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.f16_f16_f32.tt.accum(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.fp8_e5m2_f32(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.u8_i8_i32(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.i4_i4_i32(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.tensor_ops.matmul2d.f32_f32_f32(ptr addrspace(1), ptr addrspace(1), ptr addrspace(1)) local_unnamed_addr
declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr

; Kernel 1: Full bfloat16 arithmetic, casts, bitcast, fcmp, and math intrinsics
define void @bf16_math_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %out_bf, ptr addrspace(1) writeonly %out_f32, i32 %tid) local_unnamed_addr {
entry:
  %idx = zext i32 %tid to i64
  %pa = getelementptr inbounds bfloat, ptr addrspace(1) %a, i64 %idx
  %pb = getelementptr inbounds bfloat, ptr addrspace(1) %b, i64 %idx
  %va = load bfloat, ptr addrspace(1) %pa, align 2
  %vb = load bfloat, ptr addrspace(1) %pb, align 2
  %sum = fadd bfloat %va, %vb
  %diff = fsub bfloat %sum, %vb
  %prod = fmul bfloat %diff, %vb
  %neg = fneg bfloat %prod
  %abs = call bfloat @air.fabs.bf16(bfloat %neg)
  %fma = call bfloat @air.fma.bf16(bfloat %abs, bfloat %va, bfloat %vb)
  %gt = fcmp ogt bfloat %fma, %va
  %sel = select i1 %gt, bfloat %fma, bfloat %va
  %as_f32 = fpext bfloat %sel to float
  %back_bf = fptrunc float %as_f32 to bfloat
  %as_i32 = fptosi bfloat %back_bf to i32
  %from_i32 = sitofp i32 %as_i32 to bfloat
  %bits = bitcast bfloat %from_i32 to i16
  %bits_bf = bitcast i16 %bits to bfloat
  %final_bf = fadd bfloat %back_bf, %bits_bf
  %po_bf = getelementptr inbounds bfloat, ptr addrspace(1) %out_bf, i64 %idx
  store bfloat %final_bf, ptr addrspace(1) %po_bf, align 2
  %po_f = getelementptr inbounds float, ptr addrspace(1) %out_f32, i64 %idx
  store float %as_f32, ptr addrspace(1) %po_f, align 4
  ret void
}

; Kernel 2: Bounds-safe 8x8 simdgroup_matrix FP16 -> FP32 GEMM
define void @simd_matrix_8x8_f16_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  %acc = call <8 x float> @air.simdgroup_matrix_8x8_init_filled.f32(float 0.0)
  %ma = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %a, <2 x i32> zeroinitializer, i64 8, i1 false)
  %mb = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %b, <2 x i32> zeroinitializer, i64 8, i1 false)
  %md = call <8 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.f32(<8 x half> %ma, <8 x half> %mb, <8 x float> %acc)
  call void @air.simdgroup_matrix_8x8_store.f32(<8 x float> %md, ptr addrspace(1) %c, <2 x i32> zeroinitializer, i64 8, i1 false)
  ret void
}

; Kernel 3: Bounds-safe 8x8 simdgroup_matrix BF16 -> FP32 GEMM
define void @simd_matrix_8x8_bf16_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  %ma = call <8 x bfloat> @air.simdgroup_matrix_8x8_load.bf16(ptr addrspace(1) %a, <2 x i32> zeroinitializer, i64 8, i1 false)
  %mb = call <8 x bfloat> @air.simdgroup_matrix_8x8_load.bf16(ptr addrspace(1) %b, <2 x i32> zeroinitializer, i64 8, i1 false)
  %md = call <8 x float> @air.simdgroup_matrix_8x8_multiply.f32(<8 x bfloat> %ma, <8 x bfloat> %mb)
  call void @air.simdgroup_matrix_8x8_store.f32(<8 x float> %md, ptr addrspace(1) %c, <2 x i32> zeroinitializer, i64 8, i1 false)
  ret void
}

; Kernel 4: Bounds-safe 8x8 simdgroup_matrix INT8 -> INT32 GEMM
define void @simd_matrix_8x8_i8_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  %acc = call <8 x i32> @air.simdgroup_matrix_8x8_init_filled.s32(i32 0)
  %ma = call <8 x i8> @air.simdgroup_matrix_8x8_load.s8(ptr addrspace(1) %a, <2 x i32> zeroinitializer, i64 8, i1 false)
  %mb = call <8 x i8> @air.simdgroup_matrix_8x8_load.s8(ptr addrspace(1) %b, <2 x i32> zeroinitializer, i64 8, i1 false)
  %md = call <8 x i32> @air.simdgroup_matrix_8x8_multiply_accumulate.s32(<8 x i8> %ma, <8 x i8> %mb, <8 x i32> %acc)
  call void @air.simdgroup_matrix_8x8_store.s32(<8 x i32> %md, ptr addrspace(1) %c, <2 x i32> zeroinitializer, i64 8, i1 false)
  ret void
}

; Kernel 5: Metal 4 air.tensor descriptor read/write + rank/extent
define void @mtl4_tensor_rw_kernel(ptr addrspace(1) readonly %src_t, ptr addrspace(1) writeonly %dst_t, <2 x i32> %gid) local_unnamed_addr {
entry:
  %rk = call i32 @air.tensor.get_rank(ptr addrspace(1) %src_t)
  %ext0 = call i64 @air.tensor.get_extent(ptr addrspace(1) %src_t, i32 0)
  %v = call float @air.tensor.read.f32(ptr addrspace(1) %src_t, <2 x i32> %gid)
  %rkf = sitofp i32 %rk to float
  %e32 = trunc i64 %ext0 to i32
  %ef = sitofp i32 %e32 to float
  %s0 = fadd float %v, %rkf
  %s1 = fadd float %s0, %ef
  call void @air.tensor.write.f32(ptr addrspace(1) %dst_t, <2 x i32> %gid, float %s1)
  ret void
}

; Kernel 6..9: Metal 4 air.tensor_ops.matmul2d (f16, bf16, fp8, i8)
define void @mtl4_tensor_matmul2d_f16_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.f16_f16_f32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_bf16_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.bf16_bf16_f32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_fp8_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.fp8_e4m3_f32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_i8_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.i8_i8_i32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_f16_out16_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.f16_f16_f16(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_bf16_out16_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.bf16_bf16_bf16(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_f16_nt_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.f16_f16_f32.nt(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_f16_tn_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.f16_f16_f32.tn(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_f16_tt_accum_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.f16_f16_f32.tt.accum(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_fp8_e5m2_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.fp8_e5m2_f32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_u8_i8_i32_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.u8_i8_i32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_bad_i4_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.i4_i4_i32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

define void @mtl4_tensor_matmul2d_bad_f32_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  call void @air.tensor_ops.matmul2d.f32_f32_f32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  ret void
}

; Kernel 19 (AI-005): Nested matmul2d with pre/post device writes, barriers, and conditional branch
define void @mtl4_nested_mpp_side_effects_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) %c, ptr addrspace(1) %marker, ptr addrspace(1) readonly %flag_buf) local_unnamed_addr {
entry:
  store float 1.0, ptr addrspace(1) %marker, align 4
  call void @air.wg.barrier(i32 3, i32 4, i32 2)
  %flag = load i32, ptr addrspace(1) %flag_buf, align 4
  %cond = icmp ne i32 %flag, 0
  br i1 %cond, label %do_mm, label %after_mm
do_mm:
  call void @air.tensor_ops.matmul2d.f16_f16_f32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c)
  call void @air.wg.barrier(i32 3, i32 4, i32 2)
  br label %after_mm
after_mm:
  %m1 = getelementptr inbounds float, ptr addrspace(1) %marker, i64 1
  store float 2.0, ptr addrspace(1) %m1, align 4
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10, !20, !30, !40, !50, !60, !70, !80, !90, !100, !110, !120, !130, !140, !150, !160, !170, !180, !190}

!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 4, i32 0, i32 0}
!2 = !{}
!3 = !{!"air.reqd_workgroup_size", i32 64, i32 1, i32 1}
!4 = !{!"air.reqd_workgroup_size", i32 32, i32 1, i32 1}

!10 = !{ptr @bf16_math_kernel, !2, !11, !3}
!11 = !{!12, !13, !14, !15, !16}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"a"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"b"}
!14 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"out_bf"}
!15 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out_f32"}
!16 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

!20 = !{ptr @simd_matrix_8x8_f16_kernel, !2, !21, !4}
!21 = !{!22, !23, !24}
!22 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}
!23 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"half", !"air.arg_name", !"b"}
!24 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}

!30 = !{ptr @simd_matrix_8x8_bf16_kernel, !2, !21, !4}
!40 = !{ptr @simd_matrix_8x8_i8_kernel, !2, !21, !4}

!50 = !{ptr @mtl4_tensor_rw_kernel, !2, !51, !3}
!51 = !{!52, !53, !54}
!52 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_name", !"src_t"}
!53 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_name", !"dst_t"}
!54 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}

!60 = !{ptr @mtl4_tensor_matmul2d_f16_kernel, !2, !61, !4}
!61 = !{!62, !63, !64}
!62 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_name", !"a"}
!63 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_name", !"b"}
!64 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.write", !"air.arg_name", !"c"}

!70 = !{ptr @mtl4_tensor_matmul2d_bf16_kernel, !2, !61, !4}
!80 = !{ptr @mtl4_tensor_matmul2d_fp8_kernel, !2, !61, !4}
!90 = !{ptr @mtl4_tensor_matmul2d_i8_kernel, !2, !61, !4}
!100 = !{ptr @mtl4_tensor_matmul2d_f16_out16_kernel, !2, !61, !4}
!110 = !{ptr @mtl4_tensor_matmul2d_bf16_out16_kernel, !2, !61, !4}
!120 = !{ptr @mtl4_tensor_matmul2d_f16_nt_kernel, !2, !61, !4}
!130 = !{ptr @mtl4_tensor_matmul2d_f16_tn_kernel, !2, !61, !4}
!140 = !{ptr @mtl4_tensor_matmul2d_f16_tt_accum_kernel, !2, !61, !4}
!150 = !{ptr @mtl4_tensor_matmul2d_fp8_e5m2_kernel, !2, !61, !4}
!160 = !{ptr @mtl4_tensor_matmul2d_u8_i8_i32_kernel, !2, !61, !4}
!170 = !{ptr @mtl4_tensor_matmul2d_bad_i4_kernel, !2, !61, !4}
!180 = !{ptr @mtl4_tensor_matmul2d_bad_f32_kernel, !2, !61, !4}
!190 = !{ptr @mtl4_nested_mpp_side_effects_kernel, !2, !191, !4}
!191 = !{!62, !63, !64, !192, !193}
!192 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"marker"}
!193 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"flag_buf"}
