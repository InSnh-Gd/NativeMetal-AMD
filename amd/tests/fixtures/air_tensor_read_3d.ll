; SPDX-License-Identifier: BSD-2-Clause-Patent
; ModuleID = 'read_3d.bc'
source_filename = "read_3d"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

; Function Attrs: mustprogress nounwind willreturn
define void @read_3d(ptr addrspace(1) %src.0, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %out, <3 x i32> noundef %gid) local_unnamed_addr #0 {
entry:
  %idxs.i = alloca [3 x i32], align 4
  %0 = extractelement <3 x i32> %gid, i64 0
  %cmp = icmp ult i32 %0, 4
  %1 = extractelement <3 x i32> %gid, i64 1
  %cmp1 = icmp ult i32 %1, 3
  %or.cond = and i1 %cmp, %cmp1
  %2 = extractelement <3 x i32> %gid, i64 2
  %cmp3 = icmp ult i32 %2, 2
  %or.cond8 = and i1 %cmp3, %or.cond
  br i1 %or.cond8, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %3 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 12, ptr nonnull %3)
  %4 = getelementptr inbounds [3 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 %0, ptr %4, align 4, !tbaa !20
  %5 = getelementptr inbounds [3 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 %1, ptr %5, align 4, !tbaa !20
  %6 = getelementptr inbounds [3 x i32], ptr %idxs.i, i64 0, i64 2
  store i32 %2, ptr %6, align 4, !tbaa !20
  %7 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %src.0, i16 3, ptr nonnull readonly captures(none) %3, i8 0) #3
  %8 = bitcast ptr addrspace(1) %7 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 12, ptr nonnull %3)
  %9 = load float, ptr addrspace(1) %8, align 4, !tbaa !24
  %mul = mul nuw nsw i32 %2, 3
  %add = add nuw nsw i32 %mul, %1
  %mul4 = shl nuw nsw i32 %add, 2
  %add5 = add nuw nsw i32 %mul4, %0
  %idxprom = zext i32 %add5 to i64
  %arrayidx = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idxprom
  store float %9, ptr addrspace(1) %arrayidx, align 4, !tbaa !24, !alias.scope !26, !noalias !29
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  ret void
}

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), i8) local_unnamed_addr #1

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr captures(none)) #2

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr captures(none)) #2

attributes #0 = { mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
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
!14 = !{ptr @read_3d, !15, !16}
!15 = !{}
!16 = !{!17, !18, !19}
!17 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 3>>", !"air.arg_name", !"src"}
!18 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!19 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"gid"}
!20 = !{!21, !21, i64 0}
!21 = !{!"int", !22, i64 0}
!22 = !{!"omnipotent char", !23, i64 0}
!23 = !{!"Simple C++ TBAA"}
!24 = !{!25, !25, i64 0}
!25 = !{!"float", !22, i64 0}
!26 = !{!27}
!27 = distinct !{!27, !28, !"air-alias-scope-arg(1)"}
!28 = distinct !{!28, !"air-alias-scopes(read_3d)"}
!29 = !{!30}
!30 = distinct !{!30, !28, !"air-alias-scope-arg(0)"}
