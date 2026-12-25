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
declare i32 @air.load.device_coherent.i32.p1i32(i32 addrspace(1)*)
declare void @air.store.device_coherent.i32.p1i32(i32, i32 addrspace(1)*)
declare i32 @air.atomic.global.add.u.i32(i32 addrspace(1)*, i32, i32, i32, i1)
declare void @air.write_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)*, <2 x i32>, <4 x float>, i32, i32)
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)*, %struct._sampler_t addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32)
declare { <4 x float>, i8 } @air.read_texture_1d.v4f32(%struct._texture_1d_t addrspace(1)*, %struct._sampler_t addrspace(2)*, i32, i32, i32, i32)
declare <4 x half> @air.unpack.unorm.4x8.v4f16(i32)
declare i8 addrspace(4)* @air.imageblock_data(<2 x i32>, i32, i32)
declare void @air.write_imageblock_slice_to_texture_2d.i16.v4i32(%struct._texture_2d_t addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i1, i32)
declare i32 @air.get_num_samples.i32()
declare float @air.round.f32(float)
declare half @air.round.f16(half)
declare half @air.asin.f16(half)
declare half @air.acos.f16(half)
declare float @air.pow.f32(float, float)
declare void @llvm.assume(i1)
declare i1 @air.is_uniform.i32(i32)
declare i32 @air.quad_shuffle_up.i32(i32, i16)
declare i32 @air.quad_shuffle_down.i32(i32, i16)
declare i64 @air.quad_ballot(i1)
declare i1 @air.quad_any(i1)
declare i1 @air.quad_all(i1)
declare i1 @air.quad_is_first()
declare i32 @air.quad_broadcast_first.i32(i32)
declare i32 @air.quad_prefix_inclusive_sum.i32(i32)
declare float @air.quad_prefix_exclusive_product.f32(float)
declare i32 @air.mad_sat.s.i32(i32, i32, i32)
declare i16 @air.mad_sat.u.i16(i16, i16, i16)
declare i32 @air.mad_hi.s.i32(i32, i32, i32)
declare i16 @air.mad_hi.u.i16(i16, i16, i16)
declare i32 @air.hadd.s.i32(i32, i32)
declare i32 @air.rhadd.u.i32(i32, i32)
declare float @air.fract.f32(float)
declare half @air.fract.f16(half)
declare i16 @air.extract_bits.s.i16(i16, i32, i32)
declare i32 @air.extract_bits.u.i32(i32, i32, i32)
declare i16 @air.insert_bits.i16(i16, i16, i32, i32)
declare i8 @air.insert_bits.i8(i8, i8, i32, i32)
declare half @air.tanh.f16(half)
declare half @air.sinh.f16(half)
declare half @air.asinh.f16(half)
declare half @air.atanh.f16(half)
declare <2 x float> @air.get_sample_position.v2f32(i32)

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

define void @coh_atomic_kernel(i32 addrspace(1)* %buf, i32 %tid) {
entry:
  %p = getelementptr inbounds i32, i32 addrspace(1)* %buf, i32 %tid
  %v = call i32 @air.load.device_coherent.i32.p1i32(i32 addrspace(1)* %p)
  %old = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* %p, i32 %v, i32 4, i32 2, i1 true)
  call void @air.store.device_coherent.i32.p1i32(i32 %old, i32 addrspace(1)* %p)
  ret void
}

define void @tex_coherence_1d_kernel(%struct._texture_2d_t addrspace(1)* %rw2d, %struct._texture_1d_t addrspace(1)* %t1d, %struct._sampler_t addrspace(2)* %smp, i8 addrspace(4)* %ib, i32 addrspace(1)* %in, <4 x float> addrspace(1)* %out, i32 %tid) {
entry:
  %c2 = insertelement <2 x i32> <i32 0, i32 1>, i32 %tid, i32 0
  call void @air.write_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* %rw2d, <2 x i32> %c2, <4 x float> <float 1.0, float 2.0, float 3.0, float 4.0>, i32 0, i32 3)
  %sp = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* %rw2d, %struct._sampler_t addrspace(2)* %smp, <2 x i32> %c2, <2 x i32> zeroinitializer, i32 0, i32 3)
  %spv = extractvalue { <4 x float>, i8 } %sp, 0
  %res = extractvalue { <4 x float>, i8 } %sp, 1
  %r1d = call { <4 x float>, i8 } @air.read_texture_1d.v4f32(%struct._texture_1d_t addrspace(1)* %t1d, %struct._sampler_t addrspace(2)* %smp, i32 %tid, i32 3, i32 0, i32 1)
  %v1d = extractvalue { <4 x float>, i8 } %r1d, 0
  %packed = load i32, i32 addrspace(1)* %in, align 4
  %uh = call <4 x half> @air.unpack.unorm.4x8.v4f16(i32 %packed)
  %uf = fpext <4 x half> %uh to <4 x float>
  %cell = call i8 addrspace(4)* @air.imageblock_data(<2 x i32> <i32 0, i32 0>, i32 0, i32 0)
  call void @air.write_imageblock_slice_to_texture_2d.i16.v4i32(%struct._texture_2d_t addrspace(1)* %rw2d, i8 addrspace(4)* %cell, i1 false, <2 x i16> zeroinitializer, <2 x i16> zeroinitializer, <2 x i16> zeroinitializer, i16 0, i1 false, i32 3)
  %resf = uitofp i8 %res to float
  %sum0 = fadd <4 x float> %spv, %v1d
  %sum1 = fadd <4 x float> %sum0, %uf
  %final = insertelement <4 x float> %sum1, float %resf, i32 3
  store <4 x float> %final, <4 x float> addrspace(1)* %out, align 16
  ret void
}

define <4 x i32> @fs_semantics_parity(<4 x i32> %fb, i32 %layer, i32 %vp, i32 %prim) {
entry:
  %ns = call i32 @air.get_num_samples.i32()
  %s0 = add i32 %layer, %vp
  %s1 = add i32 %s0, %prim
  %s2 = add i32 %s1, %ns
  %v0 = insertelement <4 x i32> %fb, i32 %s2, i32 0
  ret <4 x i32> %v0
}

define void @math_edge_cases_kernel(float addrspace(1)* %in_f, half addrspace(1)* %in_h, float addrspace(1)* %out, i32 %tid) {
entry:
  %pf = getelementptr inbounds float, float addrspace(1)* %in_f, i32 %tid
  %ph = getelementptr inbounds half, half addrspace(1)* %in_h, i32 %tid
  %x = load float, float addrspace(1)* %pf, align 4
  %h = load half, half addrspace(1)* %ph, align 2
  %rf = call float @air.round.f32(float %x)
  %rh = call half @air.round.f16(half %h)
  %as = call half @air.asin.f16(half %h)
  %ac = call half @air.acos.f16(half %h)
  %pw = call float @air.pow.f32(float %x, float %rf)
  %sum_h0 = fadd half %rh, %as
  %sum_h1 = fadd half %sum_h0, %ac
  %sum_f = fpext half %sum_h1 to float
  %res = fadd float %pw, %sum_f
  %po = getelementptr inbounds float, float addrspace(1)* %out, i32 %tid
  store float %res, float addrspace(1)* %po, align 4
  ret void
}

define void @quad_and_int_ops_kernel(i32 addrspace(1)* %in_i, float addrspace(1)* %in_f, half addrspace(1)* %in_h, float addrspace(1)* %out, i32 %tid) {
entry:
  %pi = getelementptr inbounds i32, i32 addrspace(1)* %in_i, i32 %tid
  %pf = getelementptr inbounds float, float addrspace(1)* %in_f, i32 %tid
  %ph = getelementptr inbounds half, half addrspace(1)* %in_h, i32 %tid
  %iv = load i32, i32 addrspace(1)* %pi, align 4
  %fv = load float, float addrspace(1)* %pf, align 4
  %hv = load half, half addrspace(1)* %ph, align 2
  %qu = call i32 @air.quad_shuffle_up.i32(i32 %iv, i16 1)
  %qd = call i32 @air.quad_shuffle_down.i32(i32 %qu, i16 2)
  %cond = icmp ne i32 %qd, 0
  %qb = call i64 @air.quad_ballot(i1 %cond)
  %qa = call i1 @air.quad_any(i1 %cond)
  %ql = call i1 @air.quad_all(i1 %cond)
  %qf = call i1 @air.quad_is_first()
  %qbf = call i32 @air.quad_broadcast_first.i32(i32 %qd)
  %qis = call i32 @air.quad_prefix_inclusive_sum.i32(i32 %qbf)
  %qep = call float @air.quad_prefix_exclusive_product.f32(float %fv)
  %ms32 = call i32 @air.mad_sat.s.i32(i32 %qis, i32 %iv, i32 %tid)
  %iv16 = trunc i32 %iv to i16
  %ms16 = call i16 @air.mad_sat.u.i16(i16 %iv16, i16 3, i16 5)
  %mh32 = call i32 @air.mad_hi.s.i32(i32 %ms32, i32 %iv, i32 %tid)
  %mh16 = call i16 @air.mad_hi.u.i16(i16 %ms16, i16 %iv16, i16 1)
  %ha = call i32 @air.hadd.s.i32(i32 %mh32, i32 %iv)
  %rha = call i32 @air.rhadd.u.i32(i32 %ha, i32 %tid)
  %eb16 = call i16 @air.extract_bits.s.i16(i16 %mh16, i32 %tid, i32 8)
  %eb32 = call i32 @air.extract_bits.u.i32(i32 %rha, i32 %tid, i32 16)
  %ib16 = call i16 @air.insert_bits.i16(i16 %eb16, i16 %iv16, i32 4, i32 8)
  %iv8 = trunc i32 %iv to i8
  %ib8 = call i8 @air.insert_bits.i8(i8 %iv8, i8 5, i32 2, i32 4)
  %fr32 = call float @air.fract.f32(float %fv)
  %fr16 = call half @air.fract.f16(half %hv)
  %th16 = call half @air.tanh.f16(half %hv)
  %sh16 = call half @air.sinh.f16(half %hv)
  %ash16 = call half @air.asinh.f16(half %hv)
  %ath16 = call half @air.atanh.f16(half %hv)
  %h0 = fadd half %fr16, %th16
  %h1 = fadd half %sh16, %ash16
  %h2 = fadd half %h0, %h1
  %h3 = fadd half %h2, %ath16
  %hf = fpext half %h3 to float
  %qb32 = trunc i64 %qb to i32
  %fl0 = select i1 %qa, i32 1, i32 0
  %fl1 = select i1 %ql, i32 2, i32 0
  %fl2 = select i1 %qf, i32 4, i32 0
  %ib16e = sext i16 %ib16 to i32
  %ib8e = zext i8 %ib8 to i32
  %isum0 = add i32 %eb32, %qb32
  %isum1 = add i32 %isum0, %fl0
  %isum2 = add i32 %isum1, %fl1
  %isum3 = add i32 %isum2, %fl2
  %isum4 = add i32 %isum3, %ib16e
  %isum5 = add i32 %isum4, %ib8e
  %iflt = sitofp i32 %isum5 to float
  %fsum0 = fadd float %qep, %fr32
  %fsum1 = fadd float %fsum0, %hf
  %fsum2 = fadd float %fsum1, %iflt
  %po = getelementptr inbounds float, float addrspace(1)* %out, i32 %tid
  store float %fsum2, float addrspace(1)* %po, align 4
  ret void
}

define void @is_uniform_assume_only_kernel(i32 addrspace(1)* %in, i32 addrspace(1)* %out, i32 %tid) {
entry:
  %v = load i32, i32 addrspace(1)* %in, align 4
  %u = call i1 @air.is_uniform.i32(i32 %v)
  call void @llvm.assume(i1 %u)
  %r = add i32 %v, %tid
  %po = getelementptr inbounds i32, i32 addrspace(1)* %out, i32 %tid
  store i32 %r, i32 addrspace(1)* %po, align 4
  ret void
}

define <4 x i16> @fs_sample_pos_and_signed_short(i32 %sid) {
entry:
  %sp = call <2 x float> @air.get_sample_position.v2f32(i32 %sid)
  %x = extractelement <2 x float> %sp, i32 0
  %y = extractelement <2 x float> %sp, i32 1
  %xi = fptosi float %x to i16
  %yi = fptosi float %y to i16
  %r0 = insertelement <4 x i16> <i16 -1, i16 -2, i16 -3, i16 -4>, i16 %xi, i32 0
  %r1 = insertelement <4 x i16> %r0, i16 %yi, i32 1
  ret <4 x i16> %r1
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10, !40, !50, !60, !70, !90, !100, !110}
!air.fragment = !{!20, !30, !80, !120}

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

!60 = !{ptr @coh_atomic_kernel, !2, !61}
!61 = !{!62, !63}
!62 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"buf"}
!63 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

!70 = !{ptr @tex_coherence_1d_kernel, !2, !71}
!71 = !{!72, !73, !74, !75, !76, !77, !78}
!72 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<float, read_write>", !"air.arg_name", !"rw2d"}
!73 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"texture1d<float, read>", !"air.arg_name", !"t1d"}
!74 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"smp"}
!75 = !{i32 3, !"air.imageblock", !"air.imageblock_data_size", i32 16, !"air.address_space", i32 4, !"air.arg_type_name", !"imageblock<uint4, layout_explicit>", !"air.arg_name", !"ib"}
!76 = !{i32 4, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!77 = !{i32 5, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!78 = !{i32 6, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

!80 = !{ptr @fs_semantics_parity, !81, !82}
!81 = !{!87}
!82 = !{!83, !84, !85, !86}
!83 = !{i32 0, !"air.render_target", i32 0, !"air.arg_type_name", !"int4", !"air.arg_name", !"fb"}
!84 = !{i32 1, !"air.render_target_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"layer"}
!85 = !{i32 2, !"air.viewport_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"vp"}
!86 = !{i32 3, !"air.primitive_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"prim"}
!87 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"int4"}
!90 = !{ptr @math_edge_cases_kernel, !2, !91}
!91 = !{!92, !93, !94, !95}
!92 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"in_f"}
!93 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"half", !"air.arg_name", !"in_h"}
!94 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!95 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!100 = !{ptr @quad_and_int_ops_kernel, !2, !101}
!101 = !{!102, !103, !104, !105, !106}
!102 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"int", !"air.arg_name", !"in_i"}
!103 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"in_f"}
!104 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"half", !"air.arg_name", !"in_h"}
!105 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!106 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!110 = !{ptr @is_uniform_assume_only_kernel, !2, !111}
!111 = !{!112, !113, !114}
!112 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!113 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!114 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!120 = !{ptr @fs_sample_pos_and_signed_short, !121, !122}
!121 = !{!123}
!122 = !{!124}
!123 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"short4"}
!124 = !{i32 0, !"air.sample_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"sid"}
