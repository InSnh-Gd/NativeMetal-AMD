; SPDX-License-Identifier: BSD-2-Clause-Patent
; Real LLVM/AIR compute kernels compiled via llvm-as and wrapped in an MTLB
; archive for end-to-end AIR -> NIR -> ACO GFX1200/GFX1201 verification.

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024"
target triple = "air64-apple-macosx15.0.0"

declare i32 @air.simd_ballot(i1) local_unnamed_addr
declare i32 @air.simd_shuffle_and_fill_up.u.i32(i32, i32, i16, i16) local_unnamed_addr
declare i32 @air.simd_shuffle_and_fill_down.u.i32(i32, i32, i16, i16) local_unnamed_addr
declare <4 x half> @air.simd_shuffle_and_fill_up.v4f16(<4 x half>, <4 x half>, i16, i16) local_unnamed_addr
declare <4 x half> @air.simd_shuffle_and_fill_down.v4f16(<4 x half>, <4 x half>, i16, i16) local_unnamed_addr
declare float @air.simd_shuffle_and_fill_up.f32(float, float, i16) local_unnamed_addr
declare float @air.simd_shuffle_and_fill_down.f32(float, float, i16) local_unnamed_addr
declare i16 @air.get_simdgroup_size.i16() local_unnamed_addr
declare <4 x bfloat> @air.convert.f.v4bf16.f.v4f32(<4 x float>) local_unnamed_addr
declare <4 x float> @air.convert.f.v4f32.f.v4bf16(<4 x bfloat>) local_unnamed_addr
declare i32 @air.convert.s.i32.f.bf16(bfloat) local_unnamed_addr
declare i32 @air.convert.u.i32.f.bf16(bfloat) local_unnamed_addr
declare half @air.convert.f.f16.f.bf16(bfloat) local_unnamed_addr
declare bfloat @air.convert.f.bf16.f.f32(float) local_unnamed_addr
declare bfloat @air.convert.f.bf16.s.i32(i32) local_unnamed_addr
declare bfloat @air.convert.f.bf16.u.i16(i16) local_unnamed_addr
declare bfloat @air.convert.f.bf16.f.f16(half) local_unnamed_addr

; Kernel 1: Wave64-eligible vector add (device const float*, device const float*, device float*)
define void @vec_add_kernel(ptr addrspace(1) readonly %a, ptr addrspace(1) readonly %b, ptr addrspace(1) writeonly %dst, i32 %tid) local_unnamed_addr {
entry:
  %idx = zext i32 %tid to i64
  %pa = getelementptr inbounds float, ptr addrspace(1) %a, i64 %idx
  %pb = getelementptr inbounds float, ptr addrspace(1) %b, i64 %idx
  %pd = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %idx
  %va = load float, ptr addrspace(1) %pa, align 4
  %vb = load float, ptr addrspace(1) %pb, align 4
  %sum = fadd float %va, %vb
  store float %sum, ptr addrspace(1) %pd, align 4
  ret void
}

; Kernel 2: Reducible loop accumulation kernel (verifies native nir_loop + zero cfg_pc
; and K$ coherence distinction between constant addrspace(2) and device addrspace(1))
define void @loop_accum_kernel(ptr addrspace(1) readonly %src, ptr addrspace(1) writeonly %dst, ptr addrspace(2) readonly %params, i32 %tid) local_unnamed_addr {
entry:
  %count = load i32, ptr addrspace(2) %params, align 4
  %enter = icmp ugt i32 %count, 0
  br i1 %enter, label %loop.body, label %loop.exit

loop.body:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop.body ]
  %acc = phi float [ 0.0, %entry ], [ %acc.next, %loop.body ]
  %off = add i32 %tid, %i
  %off64 = zext i32 %off to i64
  %ps = getelementptr inbounds float, ptr addrspace(1) %src, i64 %off64
  %val = load float, ptr addrspace(1) %ps, align 4
  %scaled = fmul float %val, 2.0
  %acc.next = fadd float %acc, %scaled
  %i.next = add nuw i32 %i, 1
  %cont = icmp ult i32 %i.next, %count
  br i1 %cont, label %loop.body, label %loop.exit

loop.exit:
  %res = phi float [ 0.0, %entry ], [ %acc.next, %loop.body ]
  %tid64 = zext i32 %tid to i64
  %pd = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %tid64
  store float %res, ptr addrspace(1) %pd, align 4
  ret void
}

; Kernel 3: Metal simdgroup kernel using air.simd_ballot (must lock GFX12 Wave32!)
define void @simd_ballot_kernel(ptr addrspace(1) readonly %src, ptr addrspace(1) writeonly %dst, i32 %tid, i32 %lane) local_unnamed_addr {
entry:
  %idx = zext i32 %tid to i64
  %ps = getelementptr inbounds float, ptr addrspace(1) %src, i64 %idx
  %v = load float, ptr addrspace(1) %ps, align 4
  %gt0 = fcmp ogt float %v, 0.0
  %lane_ok = icmp ult i32 %lane, 16
  %pred = and i1 %gt0, %lane_ok
  %mask = call i32 @air.simd_ballot(i1 %pred)
  %pd = getelementptr inbounds i32, ptr addrspace(1) %dst, i64 %idx
  store i32 %mask, ptr addrspace(1) %pd, align 4
  ret void
}

; Kernel 4: Metal 3.2 simd_shuffle_and_fill_{up,down} default width (3 args)
define void @simd_fill_default_width_kernel(ptr addrspace(1) readonly %data, ptr addrspace(1) readonly %fill, ptr addrspace(1) writeonly %out, i32 %tid) local_unnamed_addr {
entry:
  %idx = zext i32 %tid to i64
  %pd = getelementptr inbounds float, ptr addrspace(1) %data, i64 %idx
  %pf = getelementptr inbounds float, ptr addrspace(1) %fill, i64 %idx
  %d = load float, ptr addrspace(1) %pd, align 4
  %f = load float, ptr addrspace(1) %pf, align 4
  %up = call float @air.simd_shuffle_and_fill_up.f32(float %d, float %f, i16 1)
  %dn = call float @air.simd_shuffle_and_fill_down.f32(float %d, float %f, i16 5)
  %base = shl i64 %idx, 1
  %o0 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %base
  store float %up, ptr addrspace(1) %o0, align 4
  %i1 = add i64 %base, 1
  %o1 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %i1
  store float %dn, ptr addrspace(1) %o1, align 4
  ret void
}

; Kernel 5: Metal 3.2 simd_shuffle_and_fill_{up,down} scalar and v4f16 explicit widths
define void @simd_fill_u32_kernel(ptr addrspace(1) readonly %data, ptr addrspace(1) readonly %fill, ptr addrspace(1) writeonly %out, i32 %tid) local_unnamed_addr {
entry:
  %idx = zext i32 %tid to i64
  %pd = getelementptr inbounds i32, ptr addrspace(1) %data, i64 %idx
  %pf = getelementptr inbounds i32, ptr addrspace(1) %fill, i64 %idx
  %d = load i32, ptr addrspace(1) %pd, align 4
  %f = load i32, ptr addrspace(1) %pf, align 4
  %sg = call i16 @air.get_simdgroup_size.i16()
  %up1 = call i32 @air.simd_shuffle_and_fill_up.u.i32(i32 %d, i32 %f, i16 1, i16 %sg)
  %up3 = call i32 @air.simd_shuffle_and_fill_up.u.i32(i32 %d, i32 %f, i16 3, i16 %sg)
  %dn1 = call i32 @air.simd_shuffle_and_fill_down.u.i32(i32 %d, i32 %f, i16 1, i16 %sg)
  %dn5 = call i32 @air.simd_shuffle_and_fill_down.u.i32(i32 %d, i32 %f, i16 5, i16 %sg)
  %up2m8 = call i32 @air.simd_shuffle_and_fill_up.u.i32(i32 %d, i32 %f, i16 2, i16 8)
  %dn3m8 = call i32 @air.simd_shuffle_and_fill_down.u.i32(i32 %d, i32 %f, i16 3, i16 8)
  %base = mul i64 %idx, 6
  %o0 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %base
  store i32 %up1, ptr addrspace(1) %o0, align 4
  %i1 = add i64 %base, 1
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i1
  store i32 %up3, ptr addrspace(1) %o1, align 4
  %i2 = add i64 %base, 2
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i2
  store i32 %dn1, ptr addrspace(1) %o2, align 4
  %i3 = add i64 %base, 3
  %o3 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i3
  store i32 %dn5, ptr addrspace(1) %o3, align 4
  %i4 = add i64 %base, 4
  %o4 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i4
  store i32 %up2m8, ptr addrspace(1) %o4, align 4
  %i5 = add i64 %base, 5
  %o5 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i5
  store i32 %dn3m8, ptr addrspace(1) %o5, align 4
  ret void
}

define void @simd_fill_v4f16_kernel(ptr addrspace(1) readonly %data, ptr addrspace(1) readonly %fill, ptr addrspace(1) writeonly %out, i32 %tid) local_unnamed_addr {
entry:
  %idx = zext i32 %tid to i64
  %pd = getelementptr inbounds <4 x half>, ptr addrspace(1) %data, i64 %idx
  %pf = getelementptr inbounds <4 x half>, ptr addrspace(1) %fill, i64 %idx
  %d = load <4 x half>, ptr addrspace(1) %pd, align 8
  %f = load <4 x half>, ptr addrspace(1) %pf, align 8
  %sg = call i16 @air.get_simdgroup_size.i16()
  %dn = call <4 x half> @air.simd_shuffle_and_fill_down.v4f16(<4 x half> %d, <4 x half> %f, i16 3, i16 %sg)
  %up = call <4 x half> @air.simd_shuffle_and_fill_up.v4f16(<4 x half> %d, <4 x half> %f, i16 2, i16 8)
  %base = shl i64 %idx, 1
  %o0 = getelementptr inbounds <4 x half>, ptr addrspace(1) %out, i64 %base
  store <4 x half> %dn, ptr addrspace(1) %o0, align 8
  %i1 = add i64 %base, 1
  %o1 = getelementptr inbounds <4 x half>, ptr addrspace(1) %out, i64 %i1
  store <4 x half> %up, ptr addrspace(1) %o1, align 8
  ret void
}

; Kernel 7: bfloat16 air.convert variants (scalar int/uint/float/half and vector)
define void @bf16_convert_kernel(ptr addrspace(1) readonly %in, ptr addrspace(1) writeonly %out, i32 %tid) local_unnamed_addr {
entry:
  %idx = zext i32 %tid to i64
  %pi = getelementptr inbounds <4 x float>, ptr addrspace(1) %in, i64 %idx
  %v = load <4 x float>, ptr addrspace(1) %pi, align 16
  %b4 = call <4 x bfloat> @air.convert.f.v4bf16.f.v4f32(<4 x float> %v)
  %fback = call <4 x float> @air.convert.f.v4f32.f.v4bf16(<4 x bfloat> %b4)
  %b0 = extractelement <4 x bfloat> %b4, i32 0
  %f0 = extractelement <4 x float> %v, i32 0
  %s = call i32 @air.convert.s.i32.f.bf16(bfloat %b0)
  %u = call i32 @air.convert.u.i32.f.bf16(bfloat %b0)
  %h = call half @air.convert.f.f16.f.bf16(bfloat %b0)
  %t = trunc i32 %s to i16
  %b1 = call bfloat @air.convert.f.bf16.f.f32(float %f0)
  %b2 = call bfloat @air.convert.f.bf16.s.i32(i32 %s)
  %b3 = call bfloat @air.convert.f.bf16.u.i16(i16 %t)
  %b4h = call bfloat @air.convert.f.bf16.f.f16(half %h)
  %po = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %idx
  store <4 x float> %fback, ptr addrspace(1) %po, align 16
  ret void
}

; Color-only and sparse AIR calls share the same result type. The second field
; holds a failure flag, with a clear low bit denoting resident texels.
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare { <4 x half>, i8 } @air.sample_texture_2d.v4f16(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

define void @texture_feedback(ptr addrspace(1) %t, ptr addrspace(1) %h, ptr addrspace(2) %s, ptr addrspace(1) %out, <2 x i32> %p) {
entry:
  %rs = call ptr addrspace(2) @air.get_read_sampler()
  %a = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %rs, <2 x i32> %p, <2 x i32> zeroinitializer, i32 0, i32 0)
  %v = extractvalue { <4 x float>, i8 } %a, 0
  %b = extractvalue { <4 x float>, i8 } %a, 1
  %x = extractelement <2 x i32> %p, i32 0
  %is_lod = icmp eq i32 %x, 0
  %coord = uitofp <2 x i32> %p to <2 x float>
  %h0 = call { <4 x half>, i8 } @air.sample_texture_2d.v4f16(ptr addrspace(1) %h, ptr addrspace(2) %s, <2 x float> %coord, i1 true, <2 x i32> zeroinitializer, i1 %is_lod, float 1.0, float 0.0, i32 0)
  %hv = extractvalue { <4 x half>, i8 } %h0, 0
  %hb = extractvalue { <4 x half>, i8 } %h0, 1
  %h1 = call { <4 x half>, i8 } @air.sample_texture_2d.v4f16(ptr addrspace(1) %h, ptr addrspace(2) %s, <2 x float> %coord, i1 true, <2 x i32> zeroinitializer, i1 true, float 2.0, float 0.0, i32 0)
  %dense = extractvalue { <4 x half>, i8 } %h1, 0
  store <4 x float> %v, ptr addrspace(1) %out, align 16
  %p1 = getelementptr i8, ptr addrspace(1) %out, i32 16
  store <4 x half> %hv, ptr addrspace(1) %p1, align 8
  %p2 = getelementptr i8, ptr addrspace(1) %out, i32 24
  store <4 x half> %dense, ptr addrspace(1) %p2, align 8
  %p3 = getelementptr i8, ptr addrspace(1) %out, i32 32
  store i8 %b, ptr addrspace(1) %p3, align 1
  %p4 = getelementptr i8, ptr addrspace(1) %out, i32 33
  store i8 %hb, ptr addrspace(1) %p4, align 1
  ret void
}

; Wide-vector (<64 x float>) regression kernel: load, insertelement, shufflevector,
; cross-branch PHI, loop spill across basic blocks, extractelement, and store.
define void @wide_vec64_phi_spill_kernel(ptr addrspace(1) readonly %in, ptr addrspace(1) writeonly %out, i32 %tid) local_unnamed_addr {
entry:
  %base = load <64 x float>, ptr addrspace(1) %in, align 4
  %even = and i32 %tid, 1
  %cond = icmp eq i32 %even, 0
  br i1 %cond, label %then_bb, label %else_bb

then_bb:
  %ins_a = insertelement <64 x float> %base, float 2.0, i32 7
  br label %merge_bb

else_bb:
  %shuf_b = shufflevector <64 x float> %base, <64 x float> zeroinitializer, <64 x i32> <i32 63, i32 62, i32 61, i32 60, i32 59, i32 58, i32 57, i32 56, i32 55, i32 54, i32 53, i32 52, i32 51, i32 50, i32 49, i32 48, i32 47, i32 46, i32 45, i32 44, i32 43, i32 42, i32 41, i32 40, i32 39, i32 38, i32 37, i32 36, i32 35, i32 34, i32 33, i32 32, i32 31, i32 30, i32 29, i32 28, i32 27, i32 26, i32 25, i32 24, i32 23, i32 22, i32 21, i32 20, i32 19, i32 18, i32 17, i32 16, i32 15, i32 14, i32 13, i32 12, i32 11, i32 10, i32 9, i32 8, i32 7, i32 6, i32 5, i32 4, i32 3, i32 2, i32 1, i32 0>
  br label %merge_bb

merge_bb:
  %merged = phi <64 x float> [ %ins_a, %then_bb ], [ %shuf_b, %else_bb ]
  br label %loop_hdr

loop_hdr:
  %i = phi i32 [ 0, %merge_bb ], [ %i_next, %loop_body ]
  %acc = phi float [ 0.0, %merge_bb ], [ %acc_next, %loop_body ]
  %go = icmp ult i32 %i, 4
  br i1 %go, label %loop_body, label %exit_bb

loop_body:
  %ev = extractelement <64 x float> %merged, i32 %i
  %acc_next = fadd float %acc, %ev
  %i_next = add i32 %i, 1
  br label %loop_hdr

exit_bb:
  %v0 = extractelement <64 x float> %merged, i32 0
  %v7 = extractelement <64 x float> %merged, i32 7
  %s0 = fadd float %acc, %v0
  %s1 = fadd float %s0, %v7
  %p = getelementptr inbounds float, ptr addrspace(1) %out, i32 %tid
  store float %s1, ptr addrspace(1) %p, align 4
  ret void
}

declare void @llvm.agx3.yield(i16)

define void @agx3_yield_kernel(ptr addrspace(1) readonly %in, ptr addrspace(1) writeonly %out, i32 %tid) local_unnamed_addr {
entry:
  tail call void @llvm.agx3.yield(i16 0)
  %backoff = trunc i32 %tid to i16
  tail call void @llvm.agx3.yield(i16 %backoff)
  %pi = getelementptr inbounds float, ptr addrspace(1) %in, i32 %tid
  %v = load float, ptr addrspace(1) %pi, align 4
  %po = getelementptr inbounds float, ptr addrspace(1) %out, i32 %tid
  store float %v, ptr addrspace(1) %po, align 4
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10, !20, !30, !40, !50, !60, !70, !80, !90, !100}

!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 3, i32 2, i32 0}

; vec_add_kernel metadata
!10 = !{ptr @vec_add_kernel, !11, !12, !17}
!11 = !{}
!12 = !{!13, !14, !15, !16}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}
!15 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"dst"}
!16 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!17 = !{!"air.reqd_workgroup_size", i32 64, i32 1, i32 1}

; loop_accum_kernel metadata
!20 = !{ptr @loop_accum_kernel, !11, !22, !17}
!22 = !{!23, !24, !25, !26}
!23 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"src"}
!24 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"dst"}
!25 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"uint", !"air.arg_name", !"params"}
!26 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

; simd_ballot_kernel metadata
!30 = !{ptr @simd_ballot_kernel, !11, !32, !37}
!32 = !{!33, !34, !35, !36}
!33 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"src"}
!34 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}
!35 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!36 = !{i32 3, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lane"}
!37 = !{!"air.reqd_workgroup_size", i32 32, i32 1, i32 1}

!40 = !{ptr @texture_feedback, !11, !41, !17}
!41 = !{!42, !43, !44, !45, !46}
!42 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}
!43 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<half, sample>", !"air.arg_name", !"h"}
!44 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"s"}
!45 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"out"}
!46 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"p"}

; simd_fill_u32_kernel metadata
!50 = !{ptr @simd_fill_u32_kernel, !11, !51, !17}
!51 = !{!52, !53, !54, !55}
!52 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"data"}
!53 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"fill"}
!54 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!55 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

; simd_fill_v4f16_kernel metadata
!60 = !{ptr @simd_fill_v4f16_kernel, !11, !61, !17}
!61 = !{!62, !63, !64, !65}
!62 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"half4", !"air.arg_name", !"data"}
!63 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"half4", !"air.arg_name", !"fill"}
!64 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"half4", !"air.arg_name", !"out"}
!65 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

; simd_fill_default_width_kernel metadata
!70 = !{ptr @simd_fill_default_width_kernel, !11, !71, !17}
!71 = !{!72, !73, !74, !75}
!72 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"data"}
!73 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"fill"}
!74 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!75 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

; bf16_convert_kernel metadata
!80 = !{ptr @bf16_convert_kernel, !11, !81, !17}
!81 = !{!82, !83, !84}
!82 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"in"}
!83 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!84 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

; wide_vec64_phi_spill_kernel metadata
!90 = !{ptr @wide_vec64_phi_spill_kernel, !11, !91, !17}
!91 = !{!92, !93, !94}
!92 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!93 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!94 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

; agx3_yield_kernel metadata
!100 = !{ptr @agx3_yield_kernel, !11, !91, !17}
