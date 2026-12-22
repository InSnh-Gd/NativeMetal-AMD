; SPDX-License-Identifier: BSD-2-Clause-Patent
; Synthetic AIR fixture for Metal 3 GPU compute-ICB command encoding intrinsics
; (lower_icb_compute_intrinsic): valid command sequence plus 64-bit bound-check
; operands.

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024"
target triple = "air64-apple-macosx15.0.0"

declare void @air.reset_compute_command(ptr addrspace(1), i32)
declare void @air.copy_compute_command(ptr addrspace(1), i32, ptr addrspace(1), i32)
declare void @air.set_pipeline_state_compute_command(ptr addrspace(1), i32, ptr addrspace(1))
declare void @air.set_kernel_buffer_compute_command(ptr addrspace(1), i32, ptr addrspace(1), i64, i32)
declare void @air.set_barrier_compute_command(ptr addrspace(1), i32)
declare void @air.clear_barrier_compute_command(ptr addrspace(1), i32)
declare void @air.set_threadgroup_memory_length_compute_command(ptr addrspace(1), i32, i64, i32)
declare void @air.set_stage_in_region_compute_command(ptr addrspace(1), i32, <3 x i32>, <3 x i32>)
declare void @air.concurrent_dispatch_threadgroups_compute_command(ptr addrspace(1), i32, <3 x i32>, <3 x i32>)
declare void @air.concurrent_dispatch_threads_compute_command(ptr addrspace(1), i32, <3 x i32>, <3 x i32>)

define void @icb_compute_commands_kernel(ptr addrspace(1) %icb, ptr addrspace(1) %icb2,
                                         ptr addrspace(1) %pso, ptr addrspace(1) %buf,
                                         i32 %tid) local_unnamed_addr {
entry:
  %slot = and i32 %tid, 3
  %slot2 = add i32 %slot, 1
  %idx = and i32 %tid, 31
  %g0 = insertelement <3 x i32> zeroinitializer, i32 2, i32 0
  %g1 = insertelement <3 x i32> %g0, i32 1, i32 1
  %grid = insertelement <3 x i32> %g1, i32 1, i32 2
  %t0 = insertelement <3 x i32> zeroinitializer, i32 32, i32 0
  %t1 = insertelement <3 x i32> %t0, i32 1, i32 1
  %tg = insertelement <3 x i32> %t1, i32 1, i32 2
  call void @air.reset_compute_command(ptr addrspace(1) %icb, i32 %slot)
  call void @air.copy_compute_command(ptr addrspace(1) %icb, i32 %slot, ptr addrspace(1) %icb2, i32 %slot2)
  call void @air.set_pipeline_state_compute_command(ptr addrspace(1) %icb, i32 %slot, ptr addrspace(1) %pso)
  call void @air.set_kernel_buffer_compute_command(ptr addrspace(1) %icb, i32 %slot, ptr addrspace(1) %buf, i64 128, i32 %idx)
  call void @air.set_barrier_compute_command(ptr addrspace(1) %icb, i32 %slot)
  call void @air.clear_barrier_compute_command(ptr addrspace(1) %icb, i32 %slot)
  call void @air.set_threadgroup_memory_length_compute_command(ptr addrspace(1) %icb, i32 %slot, i64 128, i32 0)
  call void @air.set_threadgroup_memory_length_compute_command(ptr addrspace(1) %icb, i32 %slot, i64 4294967296, i32 1)
  call void @air.set_stage_in_region_compute_command(ptr addrspace(1) %icb, i32 %slot, <3 x i32> zeroinitializer, <3 x i32> %tg)
  call void @air.concurrent_dispatch_threadgroups_compute_command(ptr addrspace(1) %icb, i32 %slot, <3 x i32> %grid, <3 x i32> %tg)
  call void @air.concurrent_dispatch_threads_compute_command(ptr addrspace(1) %icb, i32 %slot, <3 x i32> %tg, <3 x i32> %tg)
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10}

!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 3, i32 2, i32 0}
!2 = !{}
!10 = !{ptr @icb_compute_commands_kernel, !2, !12, !18}
!12 = !{!13, !14, !15, !16, !17}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"icb"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"icb2"}
!15 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"pso"}
!16 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"buf"}
!17 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!18 = !{!"air.reqd_workgroup_size", i32 64, i32 1, i32 1}
