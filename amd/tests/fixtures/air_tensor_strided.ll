; SPDX-License-Identifier: BSD-2-Clause-Patent
; ModuleID = 'tensor_1d_4d_slice.bc'
source_filename = "tensor_1d_4d_slice"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

; Function Attrs: mustprogress nounwind willreturn
define void @tensor_1d_4d_slice(ptr addrspace(1) %t1.0, ptr addrspace(1) %t2.0, ptr addrspace(1) %t4.0, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %out, <2 x i32> noundef %gid) local_unnamed_addr #0 {
entry:
  %idxs.i30 = alloca [4 x i32], align 4
  %idxs.i28 = alloca [2 x i32], align 4
  %idxs.i = alloca [1 x i32], align 4
  %0 = extractelement <2 x i32> %gid, i64 0
  %1 = extractelement <2 x i32> %gid, i64 1
  %2 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 4, ptr nonnull %2)
  %3 = getelementptr inbounds [1 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 %0, ptr %3, align 4, !tbaa !22
  %4 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %t1.0, i16 1, ptr nonnull readonly captures(none) %2, i8 0) #3
  %5 = bitcast ptr addrspace(1) %4 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 4, ptr nonnull %2)
  %6 = load float, ptr addrspace(1) %5, align 4, !tbaa !26
  %7 = bitcast ptr %idxs.i28 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7)
  %8 = getelementptr inbounds [2 x i32], ptr %idxs.i28, i64 0, i64 0
  store i32 %0, ptr %8, align 4, !tbaa !22
  %9 = getelementptr inbounds [2 x i32], ptr %idxs.i28, i64 0, i64 1
  store i32 %1, ptr %9, align 4, !tbaa !22
  %10 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %t2.0, i16 2, ptr nonnull readonly captures(none) %7, i8 0) #3
  %11 = bitcast ptr addrspace(1) %10 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7)
  %12 = load float, ptr addrspace(1) %11, align 4, !tbaa !26
  %add = fadd fast float %12, %6
  %13 = bitcast ptr %idxs.i30 to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %13)
  %14 = getelementptr inbounds [4 x i32], ptr %idxs.i30, i64 0, i64 0
  store i32 %0, ptr %14, align 4, !tbaa !22
  %15 = getelementptr inbounds [4 x i32], ptr %idxs.i30, i64 0, i64 1
  store i32 %1, ptr %15, align 4, !tbaa !22
  %16 = getelementptr inbounds [4 x i32], ptr %idxs.i30, i64 0, i64 2
  store i32 0, ptr %16, align 4, !tbaa !22
  %17 = getelementptr inbounds [4 x i32], ptr %idxs.i30, i64 0, i64 3
  store i32 0, ptr %17, align 4, !tbaa !22
  %18 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %t4.0, i16 4, ptr nonnull readonly captures(none) %13, i8 1) #3
  %19 = bitcast ptr addrspace(1) %18 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %13)
  %20 = load half, ptr addrspace(1) %19, align 2, !tbaa !28
  %conv = fpext half %20 to float
  %add8 = fadd fast float %add, %conv
  %mul = shl i32 %1, 4
  %add9 = add i32 %mul, %0
  %idxprom = zext i32 %add9 to i64
  %arrayidx = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idxprom
  store float %add8, ptr addrspace(1) %arrayidx, align 4, !tbaa !26, !alias.scope !30, !noalias !33
  ret void
}

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), i8) local_unnamed_addr #1

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr captures(none)) #2

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr captures(none)) #2

attributes #0 = { mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { mustprogress nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #3 = { nounwind willreturn memory(argmem: readwrite) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7}
!llvm.ident = !{!8}
!air.version = !{!9}
!air.language_version = !{!10}
!air.compile_options = !{!11, !12, !13}
!air.kernel = !{!14}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"frame-pointer", i32 2}
!2 = !{i32 7, !"air.max_device_buffers", i32 31}
!3 = !{i32 7, !"air.max_constant_buffers", i32 31}
!4 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!5 = !{i32 7, !"air.max_textures", i32 128}
!6 = !{i32 7, !"air.max_read_write_textures", i32 8}
!7 = !{i32 7, !"air.max_samplers", i32 16}
!8 = !{!"Apple metal version 32023.886 (metalfe-32023.886.1)"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
!11 = !{!"air.compile.denorms_disable"}
!12 = !{!"air.compile.fast_math_enable"}
!13 = !{!"air.compile.framebuffer_fetch_enable"}
!14 = !{ptr @tensor_1d_4d_slice, !15, !16}
!15 = !{}
!16 = !{!17, !18, !19, !20, !21}
!17 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 1>>", !"air.arg_name", !"t1"}
!18 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"t2"}
!19 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>", !"air.arg_name", !"t4"}
!20 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!21 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!22 = !{!23, !23, i64 0}
!23 = !{!"int", !24, i64 0}
!24 = !{!"omnipotent char", !25, i64 0}
!25 = !{!"Simple C++ TBAA"}
!26 = !{!27, !27, i64 0}
!27 = !{!"float", !24, i64 0}
!28 = !{!29, !29, i64 0}
!29 = !{!"half", !24, i64 0}
!30 = !{!31}
!31 = distinct !{!31, !32, !"air-alias-scope-arg(3)"}
!32 = distinct !{!32, !"air-alias-scopes(tensor_1d_4d_slice)"}
!33 = !{!34, !35, !36}
!34 = distinct !{!34, !32, !"air-alias-scope-arg(0)"}
!35 = distinct !{!35, !32, !"air-alias-scope-arg(1)"}
!36 = distinct !{!36, !32, !"air-alias-scope-arg(2)"}
