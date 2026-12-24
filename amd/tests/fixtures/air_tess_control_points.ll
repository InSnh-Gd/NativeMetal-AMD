; Apple metal output: post-tessellation vertex function with patch_control_point<T> and a per-patch [[stage_in]] member.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

define <{ <4 x float>, <4 x float> }> @tes(ptr %in.0, <4 x float> %in.1, <3 x float> noundef %b, i32 noundef %pid, i32 noundef %iid) local_unnamed_addr #0 {
entry:
  %splat.splat = shufflevector <3 x float> %b, <3 x float> undef, <2 x i32> zeroinitializer
  %0 = tail call { <2 x float>, <4 x float> } @_Z4CPIn.MTL_CONTROL_POINT_FN(i32 0, ptr %in.0) #2
  %1 = extractvalue { <2 x float>, <4 x float> } %0, 0
  %mul = fmul fast <2 x float> %1, %splat.splat
  %splat.splat3 = shufflevector <3 x float> %b, <3 x float> undef, <2 x i32> <i32 1, i32 1>
  %2 = tail call { <2 x float>, <4 x float> } @_Z4CPIn.MTL_CONTROL_POINT_FN(i32 1, ptr %in.0) #2
  %3 = extractvalue { <2 x float>, <4 x float> } %2, 0
  %mul8 = fmul fast <2 x float> %3, %splat.splat3
  %add = fadd fast <2 x float> %mul8, %mul
  %splat.splat10 = shufflevector <3 x float> %b, <3 x float> undef, <2 x i32> <i32 2, i32 2>
  %mix = add i32 %pid, %iid
  %rem = urem i32 %mix, 3
  %4 = tail call { <2 x float>, <4 x float> } @_Z4CPIn.MTL_CONTROL_POINT_FN(i32 %rem, ptr %in.0) #2
  %5 = extractvalue { <2 x float>, <4 x float> } %4, 0
  %mul17 = fmul fast <2 x float> %5, %splat.splat10
  %add18 = fadd fast <2 x float> %add, %mul17
  %vecinit = shufflevector <2 x float> %add18, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
  %vecinit20 = shufflevector <4 x float> %vecinit, <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  %6 = extractvalue { <2 x float>, <4 x float> } %2, 1
  %add25 = fadd fast <4 x float> %6, %in.1
  %7 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %vecinit20, 0
  %8 = insertvalue <{ <4 x float>, <4 x float> }> %7, <4 x float> %add25, 1
  ret <{ <4 x float>, <4 x float> }> %8
}

declare { <2 x float>, <4 x float> } @_Z4CPIn.MTL_CONTROL_POINT_FN(i32, ptr) local_unnamed_addr #1 section "air.externally_defined"

attributes #0 = { convergent mustprogress nofree nounwind willreturn memory(read) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { convergent mustprogress nofree nounwind willreturn memory(read) }
attributes #2 = { convergent nounwind willreturn memory(read) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7}
!llvm.ident = !{!8}
!air.version = !{!9}
!air.language_version = !{!10}
!air.compile_options = !{!11, !12, !13}
!air.vertex = !{!14}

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
!14 = !{ptr @tes, !15, !18, !26}
!15 = !{!16, !17}
!16 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!17 = !{!"air.vertex_output", !"generated(3colDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
!18 = !{!19, !23, !24, !25, !27}
!27 = !{i32 4, !"air.instance_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"iid"}
!19 = !{i32 0, !"air.patch_control_point_input", !20, !21, !22}
!20 = !{!"air.patch_control_point_function", ptr @_Z4CPIn.MTL_CONTROL_POINT_FN}
!21 = !{!"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float2", !"air.arg_name", !"xy"}
!22 = !{!"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"c"}
!23 = !{i32 1, !"air.patch_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"tint"}
!24 = !{i32 2, !"air.position_in_patch", !"air.arg_type_name", !"float3", !"air.arg_name", !"b"}
!25 = !{i32 3, !"air.patch_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"pid"}
!26 = !{!"air.patch", !"triangle", !"air.patch_control_point", i32 3}
