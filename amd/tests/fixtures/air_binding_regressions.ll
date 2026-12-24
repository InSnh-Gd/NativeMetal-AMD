; SPDX-License-Identifier: BSD-2-Clause-Patent
; Binding and texture-query cases that real shaders hit: writable argument buffers,
; null tests of buffer pointers in graphics stages, LOD queries and 1D level counts.

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024"
target triple = "air64-apple-macosx15.0.0"

%struct._texture_2d_t = type opaque
%struct._texture_1d_t = type opaque
%struct._sampler_t = type opaque
%struct._texture_cube_t = type opaque
%struct.Args = type { i32 addrspace(1)* }

declare float @air.calculate_clamped_lod_texture_2d(%struct._texture_2d_t addrspace(1)*, %struct._sampler_t addrspace(2)*, <2 x float>, i32)
declare float @air.calculate_unclamped_lod_texture_2d(%struct._texture_2d_t addrspace(1)*, %struct._sampler_t addrspace(2)*, <2 x float>, i32)
declare { <4 x float>, i8 } @air.read_texture_cube_array.v4f32(%struct._texture_cube_t addrspace(1)*, <2 x i32>, i32, i32, i32, i32)
declare i32 @air.get_array_size_texture_cube_array(%struct._texture_cube_t addrspace(1)*, i32)
declare i32 @air.get_num_mip_levels_texture_1d(%struct._texture_1d_t addrspace(1)*)

define void @argbuf_write_kernel(%struct.Args addrspace(1)* %args, i64 addrspace(1)* %src, i32 addrspace(1)* %out) {
entry:
  %v = load i64, i64 addrspace(1)* %src, align 8
  %p = bitcast %struct.Args addrspace(1)* %args to i64 addrspace(1)*
  store i64 %v, i64 addrspace(1)* %p, align 8
  %back = load i64, i64 addrspace(1)* %p, align 8
  %lo = trunc i64 %back to i32
  store i32 %lo, i32 addrspace(1)* %out, align 4
  ret void
}

define <4 x float> @null_buffer_fs(float addrspace(1)* %buf) {
entry:
  %n = icmp eq float addrspace(1)* %buf, null
  %c = select i1 %n, float 1.0, float 0.0
  %r = insertelement <4 x float> undef, float %c, i32 0
  ret <4 x float> %r
}

define <4 x float> @lod_query_fs(<2 x float> %uv, %struct._texture_2d_t addrspace(1)* %t, %struct._sampler_t addrspace(2)* %s) {
entry:
  %c = call float @air.calculate_clamped_lod_texture_2d(%struct._texture_2d_t addrspace(1)* %t, %struct._sampler_t addrspace(2)* %s, <2 x float> %uv, i32 0)
  %u = call float @air.calculate_unclamped_lod_texture_2d(%struct._texture_2d_t addrspace(1)* %t, %struct._sampler_t addrspace(2)* %s, <2 x float> %uv, i32 0)
  %r0 = insertelement <4 x float> undef, float %c, i32 0
  %r = insertelement <4 x float> %r0, float %u, i32 1
  ret <4 x float> %r
}

define void @mips_1d_kernel(%struct._texture_1d_t addrspace(1)* %t, i32 addrspace(1)* %out) {
entry:
  %n = call i32 @air.get_num_mip_levels_texture_1d(%struct._texture_1d_t addrspace(1)* %t)
  store i32 %n, i32 addrspace(1)* %out, align 4
  ret void
}

define void @cube_read_kernel(%struct._texture_cube_t addrspace(1)* %t, <4 x float> addrspace(1)* %out) {
entry:
  %r = call { <4 x float>, i8 } @air.read_texture_cube_array.v4f32(%struct._texture_cube_t addrspace(1)* %t, <2 x i32> <i32 2, i32 1>, i32 2, i32 1, i32 0, i32 0)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %n = call i32 @air.get_array_size_texture_cube_array(%struct._texture_cube_t addrspace(1)* %t, i32 0)
  %f = uitofp i32 %n to float
  %w = insertelement <4 x float> %v, float %f, i32 3
  store <4 x float> %w, <4 x float> addrspace(1)* %out, align 16
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10, !40, !50}
!air.fragment = !{!20, !30}

!0 = !{i32 2, i32 7, i32 0}
!1 = !{!"Metal", i32 3, i32 2, i32 0}
!2 = !{}
!3 = !{!4}
!4 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}

!10 = !{ptr @argbuf_write_kernel, !2, !11}
!11 = !{!12, !15, !16}
!12 = !{i32 0, !"air.indirect_buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.struct_type_info", !13, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Args", !"air.arg_name", !"args"}
!13 = !{i32 0, i32 8, i32 0, !"uint", !"p", !"air.indirect_argument", !14}
!14 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"p"}
!15 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"ulong", !"air.arg_name", !"src"}
!16 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}

!20 = !{ptr @null_buffer_fs, !3, !21}
!21 = !{!22}
!22 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"buf"}

!30 = !{ptr @lod_query_fs, !3, !31}
!31 = !{!32, !33, !34}
!32 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!33 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}
!34 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"s"}

!40 = !{ptr @mips_1d_kernel, !2, !41}
!41 = !{!42, !43}
!42 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture1d<float, sample>", !"air.arg_name", !"t"}
!43 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}

!50 = !{ptr @cube_read_kernel, !2, !51}
!51 = !{!52, !53}
!52 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texturecube_array<float, sample>", !"air.arg_name", !"t"}
!53 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
