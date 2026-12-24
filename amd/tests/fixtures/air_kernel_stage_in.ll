; Apple metal output: a kernel with [[stage_in]] attributes, [[grid_origin]] and [[grid_size]].
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(argmem: write)
define void @stagein_region(<3 x half> %in.0, <2 x i32> %in.1, i32 %in.2, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %out, <3 x i32> noundef %origin, <3 x i32> noundef %size, <3 x i32> noundef %p, <3 x i32> noundef %threads) local_unnamed_addr #0 {
entry:
  %0 = shufflevector <3 x i32> %p, <3 x i32> poison, <4 x i32> <i32 0, i32 poison, i32 poison, i32 poison>
  %1 = shufflevector <3 x i32> %origin, <3 x i32> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
  %2 = extractelement <3 x i32> %p, i64 1
  %3 = extractelement <3 x i32> %threads, i64 0
  %mul = mul i32 %3, %2
  %4 = extractelement <3 x i32> %p, i64 0
  %add = add i32 %mul, %4
  %mul1 = mul i32 %add, 3
  %mul3 = fmul fast <3 x half> %in.0, splat (half 0xH63D0)
  %5 = tail call <3 x i32> @air.convert.u.v3i32.f.v3f16(<3 x half> %mul3) #2
  %vecinit = shufflevector <3 x i32> %5, <3 x i32> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 poison>
  %vecinit5 = insertelement <4 x i32> %vecinit, i32 %in.2, i64 3
  %idxprom = zext i32 %mul1 to i64
  %arrayidx = getelementptr inbounds <4 x i32>, ptr addrspace(1) %out, i64 %idxprom
  store <4 x i32> %vecinit5, ptr addrspace(1) %arrayidx, align 16, !tbaa !25, !alias.scope !28
  %vecinit8 = shufflevector <2 x i32> %in.1, <2 x i32> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
  %vecinit10 = shufflevector <4 x i32> %vecinit8, <4 x i32> %1, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %add11 = add i32 %mul1, 1
  %idxprom12 = zext i32 %add11 to i64
  %arrayidx13 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %out, i64 %idxprom12
  store <4 x i32> %vecinit10, ptr addrspace(1) %arrayidx13, align 16, !tbaa !25, !alias.scope !28
  %vecinit15 = shufflevector <3 x i32> %size, <3 x i32> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 poison>
  %vecinit16 = shufflevector <4 x i32> %vecinit15, <4 x i32> %0, <4 x i32> <i32 0, i32 1, i32 2, i32 4>
  %add17 = add i32 %mul1, 2
  %idxprom18 = zext i32 %add17 to i64
  %arrayidx19 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %out, i64 %idxprom18
  store <4 x i32> %vecinit16, ptr addrspace(1) %arrayidx19, align 16, !tbaa !25, !alias.scope !28
  ret void
}

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare <3 x i32> @air.convert.u.v3i32.f.v3f16(<3 x half>) local_unnamed_addr #1

attributes #0 = { mustprogress nofree nosync nounwind willreturn memory(argmem: write) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #2 = { nounwind willreturn memory(none) }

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
!14 = !{ptr @stagein_region, !15, !16}
!15 = !{}
!16 = !{!17, !18, !19, !20, !21, !22, !23, !24}
!17 = !{i32 0, !"air.stage_in", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"half3", !"air.arg_name", !"c"}
!18 = !{i32 1, !"air.stage_in", !"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"int2", !"air.arg_name", !"i"}
!19 = !{i32 2, !"air.stage_in", !"air.location_index", i32 4, i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"v"}
!20 = !{i32 3, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"out"}
!21 = !{i32 4, !"air.stage_in_grid_origin", !"air.arg_type_name", !"uint3", !"air.arg_name", !"origin"}
!22 = !{i32 5, !"air.stage_in_grid_size", !"air.arg_type_name", !"uint3", !"air.arg_name", !"size"}
!23 = !{i32 6, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"p"}
!24 = !{i32 7, !"air.threads_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads"}
!25 = !{!26, !26, i64 0}
!26 = !{!"omnipotent char", !27, i64 0}
!27 = !{!"Simple C++ TBAA"}
!28 = !{!29}
!29 = distinct !{!29, !30, !"air-alias-scope-arg(3)"}
!30 = distinct !{!30, !"air-alias-scopes(stagein_region)"}
