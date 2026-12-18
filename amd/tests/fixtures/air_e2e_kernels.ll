; SPDX-License-Identifier: BSD-2-Clause-Patent
; Real LLVM/AIR compute kernels compiled via llvm-as and wrapped in an MTLB
; archive for end-to-end AIR -> NIR -> ACO GFX1200/GFX1201 verification.

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024"
target triple = "air64-apple-macosx15.0.0"

declare i32 @air.simd_ballot(i1) local_unnamed_addr

; Kernel 1: Wave64-eligible vector add (device const float*, device const float*, device float*)
define void @vec_add_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %dst, i32 %tid) local_unnamed_addr {
entry:
  %idx = zext i32 %tid to i64
  %pa = getelementptr inbounds float, ptr addrspace(1) %a, i64 %idx
  %pb = getelementptr inbounds float, ptr addrspace(1) %b, i64 %idx
  %pd = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %idx
  %va = load float, ptr addrspace(1) %pa, align 4
  %vb = load float, ptr addrspace(1) %pb, align 4
  %sum = fadd float %va, %vb
  store float %sum, ptr addrspace(1) %pd, align 4
  ret void
}

; Kernel 2: Reducible loop accumulation kernel (proves live S2 native nir_loop + zero cfg_pc
; and K$ coherence distinction between constant addrspace(2) and device addrspace(1))
define void @loop_accum_kernel(ptr addrspace(1) readonly %src, ptr addrspace(1) writeonly %dst, ptr addrspace(2) readonly %params, i32 %tid) local_unnamed_addr {
entry:
  %count = load i32, ptr addrspace(2) %params, align 4
  %enter = icmp ugt i32 %count, 0
  br i1 %enter, label %loop.body, label %loop.exit

loop.body:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop.body ]
  %acc = phi float [ 0.0, %entry ], [ %acc.next, %loop.body ]
  %off = add i32 %tid, %i
  %off64 = zext i32 %off to i64
  %ps = getelementptr inbounds float, ptr addrspace(1) %src, i64 %off64
  %val = load float, ptr addrspace(1) %ps, align 4
  %scaled = fmul float %val, 2.0
  %acc.next = fadd float %acc, %scaled
  %i.next = add nuw i32 %i, 1
  %cont = icmp ult i32 %i.next, %count
  br i1 %cont, label %loop.body, label %loop.exit

loop.exit:
  %res = phi float [ 0.0, %entry ], [ %acc.next, %loop.body ]
  %tid64 = zext i32 %tid to i64
  %pd = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %tid64
  store float %res, ptr addrspace(1) %pd, align 4
  ret void
}

; Kernel 3: Metal simdgroup kernel using air.simd_ballot (must lock GFX12 Wave32!)
define void @simd_ballot_kernel(ptr addrspace(1) readonly %src, ptr addrspace(1) writeonly %dst, i32 %tid, i32 %lane) local_unnamed_addr {
entry:
  %idx = zext i32 %tid to i64
  %ps = getelementptr inbounds float, ptr addrspace(1) %src, i64 %idx
  %v = load float, ptr addrspace(1) %ps, align 4
  %gt0 = fcmp ogt float %v, 0.0
  %lane_ok = icmp ult i32 %lane, 16
  %pred = and i1 %gt0, %lane_ok
  %mask = call i32 @air.simd_ballot(i1 %pred)
  %pd = getelementptr inbounds i32, ptr addrspace(1) %dst, i64 %idx
  store i32 %mask, ptr addrspace(1) %pd, align 4
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10, !20, !30}

!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 3, i32 2, i32 0}

; vec_add_kernel metadata
!10 = !{ptr @vec_add_kernel, !11, !12, !17}
!11 = !{}
!12 = !{!13, !14, !15, !16}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}
!15 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"dst"}
!16 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!17 = !{!"air.reqd_workgroup_size", i32 64, i32 1, i32 1}

; loop_accum_kernel metadata
!20 = !{ptr @loop_accum_kernel, !11, !22, !17}
!22 = !{!23, !24, !25, !26}
!23 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"src"}
!24 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"dst"}
!25 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"uint", !"air.arg_name", !"params"}
!26 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

; simd_ballot_kernel metadata
!30 = !{ptr @simd_ballot_kernel, !11, !32, !37}
!32 = !{!33, !34, !35, !36}
!33 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"src"}
!34 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}
!35 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!36 = !{i32 3, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lane"}
!37 = !{!"air.reqd_workgroup_size", i32 32, i32 1, i32 1}
