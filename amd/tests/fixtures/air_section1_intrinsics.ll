; SPDX-License-Identifier: BSD-2-Clause-Patent
; Synthetic AIR regression fixture for Section-1 intrinsic lowering:
; air.mul_hi.{u,s}.i32, air.fast_asinh.f32, air.fast_acosh.{f32,f16}, air.fast_atanh.f32,
; llvm.{usub,uadd,sadd,ssub}.sat.i32, air.quad_shuffle_rotate_{down,up}.f32,
; and air.atomic.global.cmpxchg.weak.i32 (expected-pointer form).

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024"
target triple = "air64-apple-macosx15.0.0"

declare i32 @air.mul_hi.u.i32(i32, i32) local_unnamed_addr
declare i32 @air.mul_hi.s.i32(i32, i32) local_unnamed_addr
declare float @air.fast_asinh.f32(float) local_unnamed_addr
declare float @air.fast_acosh.f32(float) local_unnamed_addr
declare half @air.fast_acosh.f16(half) local_unnamed_addr
declare float @air.fast_atanh.f32(float) local_unnamed_addr
declare i32 @llvm.usub.sat.i32(i32, i32) local_unnamed_addr
declare i32 @llvm.uadd.sat.i32(i32, i32) local_unnamed_addr
declare i32 @llvm.sadd.sat.i32(i32, i32) local_unnamed_addr
declare i32 @llvm.ssub.sat.i32(i32, i32) local_unnamed_addr
declare float @air.quad_shuffle_rotate_down.f32(float, i32) local_unnamed_addr
declare float @air.quad_shuffle_rotate_up.f32(float, i32) local_unnamed_addr
declare i32 @air.atomic.global.cmpxchg.weak.i32(ptr addrspace(1), ptr, i32, i32, i32, i32, i1) local_unnamed_addr

define void @section1_intrinsics_kernel(ptr addrspace(1) readonly %in, ptr addrspace(1) writeonly %out, i32 %tid, i32 %lane) local_unnamed_addr {
entry:
  %tid64 = zext i32 %tid to i64
  %pin0 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 0
  %pin1 = getelementptr inbounds i32, ptr addrspace(1) %in, i64 1
  %a = load i32, ptr addrspace(1) %pin0, align 4
  %b = load i32, ptr addrspace(1) %pin1, align 4

  %hi_u = call i32 @air.mul_hi.u.i32(i32 %a, i32 %b)
  %hi_s = call i32 @air.mul_hi.s.i32(i32 %a, i32 %b)

  %af = sitofp i32 %a to float
  %lane_f = uitofp i32 %lane to float
  %lane_input = fadd float %af, %lane_f
  %asinh_v = call float @air.fast_asinh.f32(float %lane_input)
  %acosh_v = call float @air.fast_acosh.f32(float %lane_input)
  %lane_h = fptrunc float %lane_input to half
  %acosh_h = call half @air.fast_acosh.f16(half %lane_h)
  %acosh_hf = fpext half %acosh_h to float
  %atanh_v = call float @air.fast_atanh.f32(float %lane_input)
  %usub_s = call i32 @llvm.usub.sat.i32(i32 %a, i32 %b)
  %uadd_s = call i32 @llvm.uadd.sat.i32(i32 %a, i32 %b)
  %sadd_s = call i32 @llvm.sadd.sat.i32(i32 %a, i32 %b)
  %ssub_s = call i32 @llvm.ssub.sat.i32(i32 %a, i32 %b)
  %hyp0 = fadd float %asinh_v, %acosh_v
  %hyp1 = fadd float %hyp0, %acosh_hf
  %hyp2 = fadd float %hyp1, %atanh_v
  %rot_down = call float @air.quad_shuffle_rotate_down.f32(float %hyp2, i32 %a)
  %rot_up = call float @air.quad_shuffle_rotate_up.f32(float %rot_down, i32 1)

  %pout = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %tid64
  %expected = alloca i32, align 4
  store i32 %a, ptr %expected, align 4
  %old = call i32 @air.atomic.global.cmpxchg.weak.i32(ptr addrspace(1) %pout, ptr %expected, i32 %b, i32 0, i32 0, i32 2, i1 true)
  %updated = load i32, ptr %expected, align 4

  %sat0 = xor i32 %usub_s, %uadd_s
  %sat1 = xor i32 %sadd_s, %ssub_s
  %sat_all = xor i32 %sat0, %sat1
  %x0 = xor i32 %hi_u, %hi_s
  %x1 = xor i32 %x0, %old
  %x2 = xor i32 %x1, %updated
  %x3 = xor i32 %x2, %sat_all
  %fbits = bitcast float %rot_up to i32
  %result = xor i32 %x3, %fbits
  store i32 %result, ptr addrspace(1) %pout, align 4
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10}

!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 3, i32 2, i32 0}

; section1_intrinsics_kernel metadata
!10 = !{ptr @section1_intrinsics_kernel, !11, !12, !15}
!11 = !{}
!12 = !{!13, !14, !16, !17}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!15 = !{!"air.reqd_workgroup_size", i32 64, i32 1, i32 1}
!16 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!17 = !{i32 3, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lane"}
