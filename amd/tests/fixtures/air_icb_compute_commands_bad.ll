; SPDX-License-Identifier: BSD-2-Clause-Patent
; Fail-closed AIR fixture for Metal 3 GPU compute-ICB command encoding
; intrinsics with missing/malformed operands.

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024"
target triple = "air64-apple-macosx15.0.0"

declare void @air.reset_compute_command(ptr addrspace(1))
declare void @air.set_kernel_buffer_compute_command(ptr addrspace(1), i32)
declare void @air.set_stage_in_region_compute_command(ptr addrspace(1), i32, i32, i32)

define void @icb_missing_reset_operands(ptr addrspace(1) %icb) local_unnamed_addr {
entry:
  call void @air.reset_compute_command(ptr addrspace(1) %icb)
  ret void
}

define void @icb_missing_kbuf_operands(ptr addrspace(1) %icb, i32 %slot) local_unnamed_addr {
entry:
  call void @air.set_kernel_buffer_compute_command(ptr addrspace(1) %icb, i32 %slot)
  ret void
}

define void @icb_bad_stage_operands(ptr addrspace(1) %icb, i32 %slot) local_unnamed_addr {
entry:
  call void @air.set_stage_in_region_compute_command(ptr addrspace(1) %icb, i32 %slot, i32 1, i32 2)
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10, !20, !30}

!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 3, i32 2, i32 0}
!2 = !{}
!3 = !{}
!4 = !{}
!5 = !{}
!6 = !{}
!7 = !{}
!8 = !{}

!10 = !{ptr @icb_missing_reset_operands, !2, !12, !11}
!11 = !{!"air.reqd_workgroup_size", i32 64, i32 1, i32 1}
!12 = !{!13}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"icb"}

!20 = !{ptr @icb_missing_kbuf_operands, !2, !22, !11}
!22 = !{!23, !24}
!23 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"icb"}
!24 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"slot"}

!30 = !{ptr @icb_bad_stage_operands, !2, !32, !11}
!32 = !{!33, !34}
!33 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"icb"}
!34 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"slot"}
