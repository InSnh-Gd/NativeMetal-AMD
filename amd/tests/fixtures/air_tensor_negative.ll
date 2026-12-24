; SPDX-License-Identifier: BSD-2-Clause-Patent
; Negative fixtures for native AIR tensor element pointer lowering.

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64"
target triple = "air64_v28-apple-macosx26.7.0"

%view = type { { { { [2 x i32] } } }, ptr addrspace(1) }

declare ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1), i16, ptr, i8) local_unnamed_addr
declare i32 @air.tensor.get_rank(ptr addrspace(1)) local_unnamed_addr

define void @local_wrapper_desc(ptr addrspace(1) %t, <2 x i32> %gid) local_unnamed_addr {
entry:
  %wrapper = alloca %view, align 8
  %coords = alloca [2 x i32], align 4
  %tp = getelementptr %view, ptr %wrapper, i32 0, i32 1
  store ptr addrspace(1) %t, ptr %tp, align 8
  %gx = extractelement <2 x i32> %gid, i64 0
  %gy = extractelement <2 x i32> %gid, i64 1
  %c0 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 0
  store i32 %gx, ptr %c0, align 4
  %c1 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 1
  store i32 %gy, ptr %c1, align 4
  %wp = addrspacecast ptr %wrapper to ptr addrspace(1)
  %p = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) %wp, i16 2, ptr %coords, i8 0)
  ret void
}

define void @wrapped_and_direct(ptr addrspace(1) %t, <2 x i32> %gid) local_unnamed_addr {
entry:
  %wrapper = alloca %view, align 8
  %ap = getelementptr %view, ptr %wrapper, i32 0, i32 1
  store ptr addrspace(1) %t, ptr %ap, align 8
  %coords = alloca [2 x i32], align 4
  %gx = extractelement <2 x i32> %gid, i64 0
  %gy = extractelement <2 x i32> %gid, i64 1
  %c0 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 0
  store i32 %gx, ptr %c0, align 4
  %c1 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 1
  store i32 %gy, ptr %c1, align 4
  %p = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) %t, i16 2, ptr %coords, i8 0)
  ret void
}

define void @buffer_as_descriptor(ptr addrspace(1) %buf, <2 x i32> %gid) local_unnamed_addr {
entry:
  %coords = alloca [2 x i32], align 4
  %gx = extractelement <2 x i32> %gid, i64 0
  %gy = extractelement <2 x i32> %gid, i64 1
  %c0 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 0
  store i32 %gx, ptr %c0, align 4
  %c1 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 1
  store i32 %gy, ptr %c1, align 4
  %p = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) %buf, i16 2, ptr %coords, i8 0)
  ret void
}

define void @dynamic_rank(ptr addrspace(1) %t, <2 x i32> %gid) local_unnamed_addr {
entry:
  %rmem = alloca i16, align 2
  store i16 2, ptr %rmem, align 2
  %rank = load i16, ptr %rmem, align 2
  %coords = alloca [2 x i32], align 4
  %gx = extractelement <2 x i32> %gid, i64 0
  %gy = extractelement <2 x i32> %gid, i64 1
  %c0 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 0
  store i32 %gx, ptr %c0, align 4
  %c1 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 1
  store i32 %gy, ptr %c1, align 4
  %p = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) %t, i16 %rank, ptr %coords, i8 0)
  ret void
}

define void @rank_mismatch(ptr addrspace(1) %t, <2 x i32> %gid) local_unnamed_addr {
entry:
  %coords = alloca [2 x i32], align 4
  %gx = extractelement <2 x i32> %gid, i64 0
  %gy = extractelement <2 x i32> %gid, i64 1
  %c0 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 0
  store i32 %gx, ptr %c0, align 4
  %c1 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 1
  store i32 %gy, ptr %c1, align 4
  %p = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) %t, i16 3, ptr %coords, i8 0)
  ret void
}

define void @local_wrapper_rank(ptr addrspace(1) %t, <2 x i32> %gid) local_unnamed_addr {
entry:
  %wrapper = alloca %view, align 8
  %tp = getelementptr %view, ptr %wrapper, i32 0, i32 1
  store ptr addrspace(1) %t, ptr %tp, align 8
  %wp = addrspacecast ptr %wrapper to ptr addrspace(1)
  %r = call i32 @air.tensor.get_rank(ptr addrspace(1) %wp)
  ret void
}

define void @bad_address_space(ptr addrspace(1) %t, <2 x i32> %gid) local_unnamed_addr {
entry:
  %coords = alloca [2 x i32], align 4
  %gx = extractelement <2 x i32> %gid, i64 0
  %gy = extractelement <2 x i32> %gid, i64 1
  %c0 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 0
  store i32 %gx, ptr %c0, align 4
  %c1 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 1
  store i32 %gy, ptr %c1, align 4
  %p = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) %t, i16 2, ptr %coords, i8 0)
  ret void
}

define void @packed_tensor(ptr addrspace(1) %t, <2 x i32> %gid) local_unnamed_addr {
entry:
  %coords = alloca [2 x i32], align 4
  %gx = extractelement <2 x i32> %gid, i64 0
  %gy = extractelement <2 x i32> %gid, i64 1
  %c0 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 0
  store i32 %gx, ptr %c0, align 4
  %c1 = getelementptr inbounds [2 x i32], ptr %coords, i64 0, i64 1
  store i32 %gy, ptr %c1, align 4
  %p = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) %t, i16 2, ptr %coords, i8 0)
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10, !20, !30, !40, !50, !60, !70, !80}

!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 4, i32 0, i32 0}
!2 = !{}
!10 = !{ptr @local_wrapper_desc, !2, !11}
!11 = !{!12, !13}
!12 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"t"}
!13 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!20 = !{ptr @wrapped_and_direct, !2, !21}
!21 = !{!22, !23}
!22 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"t"}
!23 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!30 = !{ptr @buffer_as_descriptor, !2, !31}
!31 = !{!32, !33}
!32 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"buf"}
!33 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!40 = !{ptr @dynamic_rank, !2, !41}
!41 = !{!42, !43}
!42 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"t"}
!43 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!50 = !{ptr @rank_mismatch, !2, !51}
!51 = !{!52, !53}
!52 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"t"}
!53 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!60 = !{ptr @local_wrapper_rank, !2, !61}
!61 = !{!62, !63}
!62 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"t"}
!63 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!70 = !{ptr @bad_address_space, !2, !71}
!71 = !{!72, !73}
!72 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 2, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"t"}
!73 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!80 = !{ptr @packed_tensor, !2, !81}
!81 = !{!82, !83}
!82 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<int4, dextents<int, 2>>", !"air.arg_name", !"t"}
!83 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
