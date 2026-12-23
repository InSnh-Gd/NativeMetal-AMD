; SPDX-License-Identifier: BSD-2-Clause-Patent
; Milestone 3 AIR compute kernels: bfloat16 arithmetic/casts/intrinsics,
; bounds-safe 8x8 simdgroup_matrix WMMA (f16/bf16/i8), and Metal 4
; air.tensor + air.tensor_ops.matmul2d (f16/bf16/fp8/i8).

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64"
target triple = "air64-apple-macosx15.0.0"

declare bfloat @air.fma.bf16(bfloat, bfloat, bfloat) local_unnamed_addr
declare bfloat @air.fabs.bf16(bfloat) local_unnamed_addr

declare <8 x float> @air.simdgroup_matrix_8x8_init_filled.f32(float) local_unnamed_addr
declare <8 x float> @air.simdgroup_matrix_8x8_load.f32(ptr addrspace(1), <2 x i32>, i64, i1) local_unnamed_addr
declare <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1), <2 x i32>, i64, i1) local_unnamed_addr
declare <8 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.f32(<8 x half>, <8 x half>, <8 x float>) local_unnamed_addr
declare void @air.simdgroup_matrix_8x8_store.f32(<8 x float>, ptr addrspace(1), <2 x i32>, i64, i1) local_unnamed_addr

declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32(<64 x half>, <64 x half>, <64 x float>) local_unnamed_addr
declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr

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

@gemm_As = internal addrspace(3) global [256 x float] undef, align 16
@gemm_Bs = internal addrspace(3) global [256 x float] undef, align 16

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

; Kernel 20: Tiled FP32 GEMM with fixed k=0..15 LDS inner loop (tests nir_opt_loop_unroll + ds_read_b128)
define void @gemm_fp32_tiled_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c, <2 x i32> %tid, <2 x i32> %gid) local_unnamed_addr {
entry:
  %tx = extractelement <2 x i32> %tid, i64 0
  %ty = extractelement <2 x i32> %tid, i64 1
  %gx = extractelement <2 x i32> %gid, i64 0
  %gy = extractelement <2 x i32> %gid, i64 1
  %row_off = shl i32 %ty, 4
  %lds_idx = add i32 %row_off, %tx
  %g_idx_32 = add i32 %gy, %gx
  %g_idx = zext i32 %g_idx_32 to i64
  %pa = getelementptr inbounds float, ptr addrspace(1) %a, i64 %g_idx
  %pb = getelementptr inbounds float, ptr addrspace(1) %b, i64 %g_idx
  %va = load float, ptr addrspace(1) %pa, align 4
  %vb = load float, ptr addrspace(1) %pb, align 4
  %lds_idx64 = zext i32 %lds_idx to i64
  %sa = getelementptr inbounds [256 x float], ptr addrspace(3) @gemm_As, i64 0, i64 %lds_idx64
  %sb = getelementptr inbounds [256 x float], ptr addrspace(3) @gemm_Bs, i64 0, i64 %lds_idx64
  br label %store_bb

store_bb:
  store float %va, ptr addrspace(3) %sa, align 4
  store float %vb, ptr addrspace(3) %sb, align 4
  call void @air.wg.barrier(i32 1, i32 4, i32 2)
  br label %loop

loop:
  %k = phi i32 [ 0, %store_bb ], [ %k_next, %loop ]
  %acc = phi float [ 0.0, %store_bb ], [ %acc_next, %loop ]
  %a_idx = add i32 %row_off, %k
  %a_idx64 = zext i32 %a_idx to i64
  %pa_s = getelementptr inbounds [256 x float], ptr addrspace(3) @gemm_As, i64 0, i64 %a_idx64
  %la = load float, ptr addrspace(3) %pa_s, align 4
  %k16 = shl i32 %k, 4
  %b_idx = add i32 %k16, %tx
  %b_idx64 = zext i32 %b_idx to i64
  %pb_s = getelementptr inbounds [256 x float], ptr addrspace(3) @gemm_Bs, i64 0, i64 %b_idx64
  %lb = load float, ptr addrspace(3) %pb_s, align 4
  %prod = fmul float %la, %lb
  %acc_next = fadd float %acc, %prod
  %k_next = add nuw nsw i32 %k, 1
  %cmp = icmp ult i32 %k_next, 16
  br i1 %cmp, label %loop, label %exit

exit:
  %pc = getelementptr inbounds float, ptr addrspace(1) %c, i64 %g_idx
  store float %acc_next, ptr addrspace(1) %pc, align 4
  ret void
}

; Kernel 21: Loop-accumulated FP16->FP32 WMMA GEMM with 4 live simdgroup_float8x8 accumulators across loop PHIs
define void @gemm_fp16_sg_loop_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c, ptr addrspace(2) readonly %n_ptr) local_unnamed_addr {
entry:
  %n = load i32, ptr addrspace(2) %n_ptr, align 4
  %z00 = call <8 x float> @air.simdgroup_matrix_8x8_init_filled.f32(float 0.0)
  %z01 = call <8 x float> @air.simdgroup_matrix_8x8_init_filled.f32(float 0.0)
  %z10 = call <8 x float> @air.simdgroup_matrix_8x8_init_filled.f32(float 0.0)
  %z11 = call <8 x float> @air.simdgroup_matrix_8x8_init_filled.f32(float 0.0)
  %enter = icmp sgt i32 %n, 0
  br i1 %enter, label %loop, label %exit

loop:
  %k = phi i32 [ 0, %entry ], [ %k_next, %loop ]
  %a00 = phi <8 x float> [ %z00, %entry ], [ %n00, %loop ]
  %a01 = phi <8 x float> [ %z01, %entry ], [ %n01, %loop ]
  %a10 = phi <8 x float> [ %z10, %entry ], [ %n10, %loop ]
  %a11 = phi <8 x float> [ zeroinitializer, %entry ], [ %n11, %loop ]
  %orig_a0 = insertelement <2 x i32> zeroinitializer, i32 %k, i64 0
  %orig_a1 = insertelement <2 x i32> %orig_a0, i32 8, i64 1
  %orig_b0 = insertelement <2 x i32> zeroinitializer, i32 %k, i64 1
  %orig_b1 = insertelement <2 x i32> %orig_b0, i32 8, i64 0
  %stride64 = zext i32 %n to i64
  %ma0 = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %a, <2 x i32> %orig_a0, i64 %stride64, i1 false)
  %ma1 = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %a, <2 x i32> %orig_a1, i64 %stride64, i1 false)
  %mb0 = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %b, <2 x i32> %orig_b0, i64 %stride64, i1 false)
  %mb1 = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %b, <2 x i32> %orig_b1, i64 %stride64, i1 false)
  %n00 = call <8 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.f32(<8 x half> %ma0, <8 x half> %mb0, <8 x float> %a00)
  %n01 = call <8 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.f32(<8 x half> %ma0, <8 x half> %mb1, <8 x float> %a01)
  %n10 = call <8 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.f32(<8 x half> %ma1, <8 x half> %mb0, <8 x float> %a10)
  %n11 = call <8 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.f32(<8 x half> %ma1, <8 x half> %mb1, <8 x float> %a11)
  %k_next = add i32 %k, 8
  %cont = icmp slt i32 %k_next, %n
  br i1 %cont, label %loop, label %exit

exit:
  %f00 = phi <8 x float> [ %z00, %entry ], [ %n00, %loop ]
  %f01 = phi <8 x float> [ %z01, %entry ], [ %n01, %loop ]
  %f10 = phi <8 x float> [ %z10, %entry ], [ %n10, %loop ]
  %f11 = phi <8 x float> [ %z11, %entry ], [ %n11, %loop ]
  %stride_out = zext i32 %n to i64
  call void @air.simdgroup_matrix_8x8_store.f32(<8 x float> %f00, ptr addrspace(1) %c, <2 x i32> zeroinitializer, i64 %stride_out, i1 false)
  call void @air.simdgroup_matrix_8x8_store.f32(<8 x float> %f01, ptr addrspace(1) %c, <2 x i32> <i32 8, i32 0>, i64 %stride_out, i1 false)
  call void @air.simdgroup_matrix_8x8_store.f32(<8 x float> %f10, ptr addrspace(1) %c, <2 x i32> <i32 0, i32 8>, i64 %stride_out, i1 false)
  call void @air.simdgroup_matrix_8x8_store.f32(<8 x float> %f11, ptr addrspace(1) %c, <2 x i32> <i32 8, i32 8>, i64 %stride_out, i1 false)
  ret void
}

; Kernel 22: Negative fail-closed test (non-zero non-cmat incoming value into cmat PHI)
define void @simd_matrix_8x8_bad_phi_kernel(ptr addrspace(1) writeonly %c, ptr addrspace(2) readonly %flag_ptr) local_unnamed_addr {
entry:
  %flag = load i32, ptr addrspace(2) %flag_ptr, align 4
  %cond = icmp ne i32 %flag, 0
  br i1 %cond, label %then, label %else
then:
  %m = call <8 x float> @air.simdgroup_matrix_8x8_init_filled.f32(float 0.0)
  br label %merge
else:
  br label %merge
merge:
  %p = phi <8 x float> [ %m, %then ], [ <float 1.0, float 1.0, float 1.0, float 1.0, float 1.0, float 1.0, float 1.0, float 1.0>, %else ]
  call void @air.simdgroup_matrix_8x8_store.f32(<8 x float> %p, ptr addrspace(1) %c, <2 x i32> zeroinitializer, i64 8, i1 false)
  ret void
}

; Kernel 23: Real macOS 26.7 Apple AIR 3-<2 x i64> signature (bounds, strides={col,row}, origin)
; Tests both non-transposed load (<64,8>, <1,64>, <0,0>) and transposed store (<8,64>, <64,1>, <0,0>).
define void @simd_matrix_8x8_apple_abi_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %c) local_unnamed_addr {
entry:
  %ma = call <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %a, <2 x i64> <i64 64, i64 8>, <2 x i64> <i64 1, i64 64>, <2 x i64> zeroinitializer)
  %mb = call <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %b, <2 x i64> <i64 64, i64 8>, <2 x i64> <i64 1, i64 64>, <2 x i64> zeroinitializer)
  %mc = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32(<64 x half> %ma, <64 x half> %mb, <64 x float> zeroinitializer)
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %mc, ptr addrspace(1) %c, <2 x i64> <i64 8, i64 64>, <2 x i64> <i64 64, i64 1>, <2 x i64> zeroinitializer)
  ret void
}

; Kernel 24: simdgroup_store followed by simdgroup_load (verifies post-store staging zero-clear)
define void @simd_matrix_8x8_store_then_load_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) %c) local_unnamed_addr {
entry:
  %ma0 = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %a, <2 x i32> zeroinitializer, i64 8, i1 false)
  %mb0 = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %b, <2 x i32> zeroinitializer, i64 8, i1 false)
  %z0 = call <8 x float> @air.simdgroup_matrix_8x8_init_filled.f32(float 0.0)
  %mc0 = call <8 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.f32(<8 x half> %ma0, <8 x half> %mb0, <8 x float> %z0)
  call void @air.simdgroup_matrix_8x8_store.f32(<8 x float> %mc0, ptr addrspace(1) %c, <2 x i32> zeroinitializer, i64 8, i1 false)
  %ma1 = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %a, <2 x i32> zeroinitializer, i64 8, i1 false)
  %mb1 = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %b, <2 x i32> zeroinitializer, i64 8, i1 false)
  %mc1 = call <8 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.f32(<8 x half> %ma1, <8 x half> %mb1, <8 x float> %mc0)
  call void @air.simdgroup_matrix_8x8_store.f32(<8 x float> %mc1, ptr addrspace(1) %c, <2 x i32> zeroinitializer, i64 8, i1 false)
  ret void
}

; Kernel 25: cmat + promoted pure static threadgroup array in same shader (P0 #1 regression)
@cmat_tg_scratch = internal unnamed_addr addrspace(3) global [32 x float] undef, align 4
define void @cmat_with_promoted_tg_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) %c, i32 %tid) local_unnamed_addr {
entry:
  %idx64 = zext i32 %tid to i64
  %tg_p = getelementptr inbounds [32 x float], ptr addrspace(3) @cmat_tg_scratch, i64 0, i64 %idx64
  store float 1.0, ptr addrspace(3) %tg_p, align 4
  call void @air.wg.barrier(i32 1, i32 4, i32 2)
  %tg_v = load float, ptr addrspace(3) %tg_p, align 4
  %ma = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %a, <2 x i32> zeroinitializer, i64 8, i1 false)
  %mb = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %b, <2 x i32> zeroinitializer, i64 8, i1 false)
  %z = call <8 x float> @air.simdgroup_matrix_8x8_init_filled.f32(float %tg_v)
  %mc = call <8 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.f32(<8 x half> %ma, <8 x half> %mb, <8 x float> %z)
  call void @air.simdgroup_matrix_8x8_store.f32(<8 x float> %mc, ptr addrspace(1) %c, <2 x i32> zeroinitializer, i64 8, i1 false)
  ret void
}

; Kernel 26: Mixed f32 + f16 simdgroup_load in same shader (P0 #3 regression)
define void @simd_matrix_8x8_mixed_f32_f16_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) %c) local_unnamed_addr {
entry:
  %ma = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %a, <2 x i32> zeroinitializer, i64 8, i1 false)
  %mb = call <8 x half> @air.simdgroup_matrix_8x8_load.f16(ptr addrspace(1) %b, <2 x i32> zeroinitializer, i64 8, i1 false)
  %mc_in = call <8 x float> @air.simdgroup_matrix_8x8_load.f32(ptr addrspace(1) %c, <2 x i32> zeroinitializer, i64 8, i1 false)
  %mc = call <8 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.f32(<8 x half> %ma, <8 x half> %mb, <8 x float> %mc_in)
  call void @air.simdgroup_matrix_8x8_store.f32(<8 x float> %mc, ptr addrspace(1) %c, <2 x i32> zeroinitializer, i64 8, i1 false)
  ret void
}

; Kernel 27: Unaligned gep i8 + type-punned <2 x half> load on [64 x float] TG arrays (P1 #5 regression)
@tg_unaligned_arr = internal unnamed_addr addrspace(3) global [64 x float] undef, align 4
@tg_punned_arr = internal unnamed_addr addrspace(3) global [64 x float] undef, align 4
define void @tg_unaligned_gep_and_punned_load_kernel(ptr addrspace(1) writeonly %out, i32 %tid) local_unnamed_addr {
entry:
  %idx64 = zext i32 %tid to i64
  %p_unaligned = getelementptr inbounds i8, ptr addrspace(3) @tg_unaligned_arr, i64 %idx64
  store float 2.0, ptr addrspace(3) %p_unaligned, align 1
  %p_pun = getelementptr inbounds [64 x float], ptr addrspace(3) @tg_punned_arr, i64 0, i64 %idx64
  store float 3.0, ptr addrspace(3) %p_pun, align 4
  call void @air.wg.barrier(i32 1, i32 4, i32 2)
  %v0 = load float, ptr addrspace(3) %p_unaligned, align 1
  %v1 = load <2 x half>, ptr addrspace(3) %p_pun, align 4
  %h0 = extractelement <2 x half> %v1, i64 0
  %f1 = fpext half %h0 to float
  %sum = fadd float %v0, %f1
  %po = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idx64
  store float %sum, ptr addrspace(1) %po, align 4
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10, !20, !30, !40, !50, !60, !70, !80, !90, !100, !110, !120, !130, !140, !150, !160, !170, !180, !190, !200, !210, !220, !230, !240, !250, !260, !270}

!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 4, i32 0, i32 0}
!2 = !{}
!3 = !{!"air.reqd_workgroup_size", i32 64, i32 1, i32 1}
!4 = !{!"air.reqd_workgroup_size", i32 32, i32 1, i32 1}
!5 = !{!"air.reqd_workgroup_size", i32 16, i32 16, i32 1}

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

!200 = !{ptr @gemm_fp32_tiled_kernel, !2, !201, !5}
!201 = !{!202, !203, !204, !205, !206}
!202 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!203 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}
!204 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}
!205 = !{i32 3, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint2", !"air.arg_name", !"tid"}
!206 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}

!210 = !{ptr @gemm_fp16_sg_loop_kernel, !2, !211, !4}
!211 = !{!22, !23, !24, !212}
!212 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"uint", !"air.arg_name", !"n_ptr"}

!220 = !{ptr @simd_matrix_8x8_bad_phi_kernel, !2, !221, !4}
!221 = !{!222, !223}
!222 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}
!223 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"uint", !"air.arg_name", !"flag_ptr"}

!230 = !{ptr @simd_matrix_8x8_apple_abi_kernel, !2, !21, !4}
!240 = !{ptr @simd_matrix_8x8_store_then_load_kernel, !2, !21, !4}
!250 = !{ptr @cmat_with_promoted_tg_kernel, !2, !251, !4}
!251 = !{!22, !23, !24, !252}
!252 = !{i32 3, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!260 = !{ptr @simd_matrix_8x8_mixed_f32_f16_kernel, !2, !21, !4}
!270 = !{ptr @tg_unaligned_gep_and_punned_load_kernel, !2, !271, !3}
!271 = !{!272, !273}
!272 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!273 = !{i32 1, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
