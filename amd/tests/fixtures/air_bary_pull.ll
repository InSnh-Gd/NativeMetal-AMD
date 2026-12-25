; SPDX-License-Identifier: BSD-2-Clause-Patent
; Focused AIR fixture for shader barycentrics ([[barycentric_coord]]) and
; pull-model interpolation (interpolant<T> + air.interpolate_*).

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024"
target triple = "air64-apple-macosx15.0.0"

%struct._interpolant_t = type opaque
%struct.vs_out = type { <4 x float>, <4 x float> }
%struct.half_vs_out = type { <4 x float>, half, <4 x half> }

declare <4 x float> @air.interpolate_center_perspective.v4f32(%struct._interpolant_t addrspace(1)*) local_unnamed_addr
declare <4 x float> @air.interpolate_center_no_perspective.v4f32(%struct._interpolant_t addrspace(1)*) local_unnamed_addr
declare <4 x float> @air.interpolate_centroid_perspective.v4f32(%struct._interpolant_t addrspace(1)*) local_unnamed_addr
declare <4 x float> @air.interpolate_sample_perspective.v4f32(%struct._interpolant_t addrspace(1)*, i32) local_unnamed_addr
declare <4 x float> @air.interpolate_offset_perspective.v4f32(%struct._interpolant_t addrspace(1)*, <2 x float>) local_unnamed_addr
declare <4 x half> @air.interpolate_center_perspective.v4f16(%struct._interpolant_t addrspace(1)*) local_unnamed_addr

define %struct.vs_out @bary_pull_vs(i32 %vid) local_unnamed_addr {
entry:
  %is1 = icmp eq i32 %vid, 1
  %is2 = icmp eq i32 %vid, 2
  %x = select i1 %is1, float 3.0, float -1.0
  %y = select i1 %is2, float 3.0, float -1.0
  %p0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0
  %pos = insertelement <4 x float> %p0, float %y, i32 1
  %vf = uitofp i32 %vid to float
  %a0 = insertelement <4 x float> undef, float %vf, i32 0
  %a1 = insertelement <4 x float> %a0, float %vf, i32 1
  %a2 = insertelement <4 x float> %a1, float %vf, i32 2
  %attr = insertelement <4 x float> %a2, float %vf, i32 3
  %s0 = insertvalue %struct.vs_out undef, <4 x float> %pos, 0
  %s1 = insertvalue %struct.vs_out %s0, <4 x float> %attr, 1
  ret %struct.vs_out %s1
}

define <4 x float> @bary_persp_fs(<3 x float> %w) local_unnamed_addr {
entry:
  %r = shufflevector <3 x float> %w, <3 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 undef>
  ret <4 x float> %r
}

define <4 x float> @bary_linear_fs(<3 x float> %w) local_unnamed_addr {
entry:
  %r = shufflevector <3 x float> %w, <3 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 undef>
  ret <4 x float> %r
}

define <4 x float> @pull_center_fs(%struct._interpolant_t addrspace(1)* %h) local_unnamed_addr {
entry:
  %r = call <4 x float> @air.interpolate_center_perspective.v4f32(%struct._interpolant_t addrspace(1)* %h)
  ret <4 x float> %r
}

define <4 x float> @pull_linear_fs(%struct._interpolant_t addrspace(1)* %h) local_unnamed_addr {
entry:
  %r = call <4 x float> @air.interpolate_center_no_perspective.v4f32(%struct._interpolant_t addrspace(1)* %h)
  ret <4 x float> %r
}

define <4 x float> @pull_centroid_fs(%struct._interpolant_t addrspace(1)* %h) local_unnamed_addr {
entry:
  %r = call <4 x float> @air.interpolate_centroid_perspective.v4f32(%struct._interpolant_t addrspace(1)* %h)
  ret <4 x float> %r
}

define <4 x float> @pull_sample_id_fs(%struct._interpolant_t addrspace(1)* %h, i32 %sample) local_unnamed_addr {
entry:
  %r = call <4 x float> @air.interpolate_sample_perspective.v4f32(%struct._interpolant_t addrspace(1)* %h, i32 %sample)
  ret <4 x float> %r
}

define <4 x float> @pull_offset_fs(%struct._interpolant_t addrspace(1)* %h, ptr addrspace(2) readonly %off) local_unnamed_addr {
entry:
  %v = load <2 x float>, ptr addrspace(2) %off, align 8
  %r = call <4 x float> @air.interpolate_offset_perspective.v4f32(%struct._interpolant_t addrspace(1)* %h, <2 x float> %v)
  ret <4 x float> %r
}

define <4 x float> @pull_sample_arbitrary_fs(%struct._interpolant_t addrspace(1)* %h, ptr addrspace(2) readonly %sample_ptr) local_unnamed_addr {
entry:
  %s = load i32, ptr addrspace(2) %sample_ptr, align 4
  %r = call <4 x float> @air.interpolate_sample_perspective.v4f32(%struct._interpolant_t addrspace(1)* %h, i32 %s)
  ret <4 x float> %r
}

define <4 x float> @pull_flat_fs(%struct._interpolant_t addrspace(1)* %h) local_unnamed_addr {
entry:
  %r = call <4 x float> @air.interpolate_center_perspective.v4f32(%struct._interpolant_t addrspace(1)* %h)
  ret <4 x float> %r
}

define <4 x float> @pull_mismatch_fs(%struct._interpolant_t addrspace(1)* %h) local_unnamed_addr {
entry:
  %r = call <4 x float> @air.interpolate_center_perspective.v4f32(%struct._interpolant_t addrspace(1)* %h)
  ret <4 x float> %r
}

define <4 x half> @pull_half_fs(%struct._interpolant_t addrspace(1)* %h) local_unnamed_addr {
entry:
  %r = call <4 x half> @air.interpolate_center_perspective.v4f16(%struct._interpolant_t addrspace(1)* %h)
  ret <4 x half> %r
}

define <4 x float> @pull_select_fs(%struct._interpolant_t addrspace(1)* %h0, %struct._interpolant_t addrspace(1)* %h1, ptr addrspace(2) readonly %which) local_unnamed_addr {
entry:
  %v = load i32, ptr addrspace(2) %which, align 4
  %c = icmp eq i32 %v, 0
  %h = select i1 %c, %struct._interpolant_t addrspace(1)* %h0, %struct._interpolant_t addrspace(1)* %h1
  %r = call <4 x float> @air.interpolate_center_perspective.v4f32(%struct._interpolant_t addrspace(1)* %h)
  ret <4 x float> %r
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.vertex = !{!10, !150}
; Half-precision interpolated varying producer + consumers (must widen symmetrically to 32-bit).
define %struct.half_vs_out @half_interp_vs(i32 %vid) local_unnamed_addr {
entry:
  %is1 = icmp eq i32 %vid, 1
  %is2 = icmp eq i32 %vid, 2
  %x = select i1 %is1, float 3.0, float -1.0
  %y = select i1 %is2, float 3.0, float -1.0
  %p0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0
  %pos = insertelement <4 x float> %p0, float %y, i32 1
  %vf = uitofp i32 %vid to half
  %hv0 = insertelement <4 x half> undef, half %vf, i32 0
  %hv1 = insertelement <4 x half> %hv0, half 0xH3800, i32 1
  %hv2 = insertelement <4 x half> %hv1, half 0xH3C00, i32 2
  %hv3 = insertelement <4 x half> %hv2, half %vf, i32 3
  %s0 = insertvalue %struct.half_vs_out undef, <4 x float> %pos, 0
  %s1 = insertvalue %struct.half_vs_out %s0, half %vf, 1
  %s2 = insertvalue %struct.half_vs_out %s1, <4 x half> %hv3, 2
  ret %struct.half_vs_out %s2
}

define <4 x float> @half_nopersp_fs(half %v0, <4 x half> %v1) local_unnamed_addr {
entry:
  %f0 = fpext half %v0 to float
  %h1 = extractelement <4 x half> %v1, i32 1
  %f1 = fpext half %h1 to float
  %r0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %f0, i32 0
  %r1 = insertelement <4 x float> %r0, float %f1, i32 1
  ret <4 x float> %r1
}

define <4 x float> @half_persp_fs(half %v0) local_unnamed_addr {
entry:
  %f0 = fpext half %v0 to float
  %r0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %f0, i32 0
  ret <4 x float> %r0
}

; A framebuffer read: the color the pipeline's attachment already holds.
define <4 x float> @fb_fetch_fs(<4 x float> %prev) local_unnamed_addr {
entry:
  ret <4 x float> %prev
}

!air.fragment = !{!20, !30, !40, !50, !60, !70, !80, !90, !100, !110, !120, !130, !140, !160, !170}

!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 3, i32 2, i32 0}

; Vertex
!10 = !{ptr @bary_pull_vs, !11, !14}
!11 = !{!12, !13}
!12 = !{!"air.position", !"air.arg_type_name", !"float4"}
!13 = !{!"air.vertex_output", !"user(locn0)", !"air.arg_type_name", !"float4", !"air.arg_name", !"attr"}
!14 = !{!15}
!15 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}

; Barycentric coord (perspective)
!20 = !{ptr @bary_persp_fs, !21, !23}
!21 = !{!22}
!22 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!23 = !{!24}
!24 = !{i32 0, !"air.barycentric_coord", !"air.center", !"air.perspective", !"air.arg_type_name", !"float3", !"air.arg_name", !"weights"}

; Barycentric coord (no_perspective)
!30 = !{ptr @bary_linear_fs, !21, !32}
!32 = !{!33}
!33 = !{i32 0, !"air.barycentric_coord", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float3", !"air.arg_name", !"weights"}

; Pull-model center perspective
!40 = !{ptr @pull_center_fs, !21, !42}
!42 = !{!43}
!43 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.interpolation_function", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"attr"}

; Pull-model center no_perspective
!50 = !{ptr @pull_linear_fs, !21, !52}
!52 = !{!53}
!53 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.interpolation_function", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"attr"}

; Pull-model centroid
!60 = !{ptr @pull_centroid_fs, !21, !42}

; Pull-model sample at current sample_id
!70 = !{ptr @pull_sample_id_fs, !21, !72}
!72 = !{!43, !73}
!73 = !{i32 1, !"air.sample_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"sample"}

; Pull-model offset from constant buffer
!80 = !{ptr @pull_offset_fs, !21, !82}
!82 = !{!43, !83}
!83 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"offset"}

; Pull-model half4
!90 = !{ptr @pull_half_fs, !91, !93}
!91 = !{!92}
!92 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"half4"}
!93 = !{!94}
!94 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.interpolation_function", !"air.perspective", !"air.arg_type_name", !"half4", !"air.arg_name", !"hp"}

; Runtime select of two interpolant handles (must fail closed)
!100 = !{ptr @pull_select_fs, !21, !102}
!102 = !{!103, !104, !105}
!103 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.interpolation_function", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"h0"}
!104 = !{i32 1, !"air.fragment_input", !"user(locn1)", !"air.interpolation_function", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"h1"}
!105 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"which"}

; Pull-model sample at arbitrary buffer index (MSAA>1 must fail closed before ACO)
!110 = !{ptr @pull_sample_arbitrary_fs, !21, !112}
!112 = !{!43, !113}
!113 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"sample"}

; Flat-qualified pull-model handle (must fail closed at bind)
!120 = !{ptr @pull_flat_fs, !21, !122}
!122 = !{!123}
!123 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.interpolation_function", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"h"}

; Suffix/handle interpolation mismatch (must fail closed at intrinsic)
!130 = !{ptr @pull_mismatch_fs, !21, !132}
!132 = !{!133}
!133 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.interpolation_function", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"h"}

; Framebuffer fetch
!140 = !{ptr @fb_fetch_fs, !21, !142}
!142 = !{!143}
!143 = !{i32 0, !"air.render_target", i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"prev"}

; Half-precision interpolated varying vertex + fragment shaders
!150 = !{ptr @half_interp_vs, !151, !14}
!151 = !{!12, !152, !153}
!152 = !{!"air.vertex_output", !"user(locn0)", !"air.arg_type_name", !"half", !"air.arg_name", !"v0"}
!153 = !{!"air.vertex_output", !"user(locn1)", !"air.arg_type_name", !"half4", !"air.arg_name", !"v1"}

!160 = !{ptr @half_nopersp_fs, !21, !162}
!162 = !{!163, !164}
!163 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"half", !"air.arg_name", !"v0"}
!164 = !{i32 1, !"air.fragment_input", !"user(locn1)", !"air.center", !"air.perspective", !"air.arg_type_name", !"half4", !"air.arg_name", !"v1"}

!170 = !{ptr @half_persp_fs, !21, !172}
!172 = !{!173}
!173 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.center", !"air.perspective", !"air.arg_type_name", !"half", !"air.arg_name", !"v0"}
