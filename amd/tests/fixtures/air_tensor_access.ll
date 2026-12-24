; SPDX-License-Identifier: BSD-2-Clause-Patent
; ModuleID = '../lk.bc'
source_filename = "llvm-link"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

%"struct.metal::array" = type { [2 x i32] }
%struct.Args = type { %"struct.metal::tensor", %"struct.metal::tensor" }
%"struct.metal::tensor" = type { ptr addrspace(1) }

; Function Attrs: mustprogress nounwind willreturn
define void @i4acc(ptr addrspace(1) %q.0, ptr addrspace(1) %u.0, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %o, <2 x i32> noundef %p) local_unnamed_addr #0 {
entry:
  %idxs.i84 = alloca [2 x i32], align 4
  %idxs.i82 = alloca [2 x i32], align 4
  %idxs.i80 = alloca [2 x i32], align 4
  %idxs.i = alloca [2 x i32], align 4
  %0 = extractelement <2 x i32> %p, i64 0
  %mul = shl i32 %0, 1
  %1 = extractelement <2 x i32> %p, i64 1
  %2 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %2)
  %3 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 %mul, ptr %3, align 4, !tbaa !51
  %4 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 %1, ptr %4, align 4, !tbaa !51
  %5 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %q.0, i16 2, ptr nonnull readonly captures(none) %2, i8 20) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %2)
  %6 = load i8, ptr addrspace(1) %5, align 1, !tbaa !55
  %7 = bitcast ptr %idxs.i80 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7)
  %add.i = add nsw i32 %mul, 2
  %8 = getelementptr inbounds [2 x i32], ptr %idxs.i80, i64 0, i64 0
  store i32 %add.i, ptr %8, align 4, !tbaa !51
  %add3.i = add nsw i32 %1, 1
  %9 = getelementptr inbounds [2 x i32], ptr %idxs.i80, i64 0, i64 1
  store i32 %add3.i, ptr %9, align 4, !tbaa !51
  %10 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %q.0, i16 2, ptr nonnull readonly captures(none) %7, i8 20) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7)
  %11 = load i8, ptr addrspace(1) %10, align 1, !tbaa !55
  %12 = bitcast ptr %idxs.i82 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %12)
  %13 = getelementptr inbounds [2 x i32], ptr %idxs.i82, i64 0, i64 0
  store i32 %mul, ptr %13, align 4, !tbaa !51
  %14 = getelementptr inbounds [2 x i32], ptr %idxs.i82, i64 0, i64 1
  store i32 %1, ptr %14, align 4, !tbaa !51
  %15 = call <4 x i8> @air.load_aligned_global_tensor.s.i32.global.v4i8(ptr addrspace(1) readonly captures(none) %q.0, i16 2, ptr nonnull readonly captures(none) %12, ptr readonly captures(none) null, i16 1) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %12)
  %16 = bitcast ptr %idxs.i84 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %16)
  %17 = getelementptr inbounds [2 x i32], ptr %idxs.i84, i64 0, i64 0
  store i32 %mul, ptr %17, align 4, !tbaa !51
  %18 = getelementptr inbounds [2 x i32], ptr %idxs.i84, i64 0, i64 1
  store i32 %1, ptr %18, align 4, !tbaa !51
  %19 = call <1 x i8> @air.load_aligned_global_tensor.s.i32.global.v1i8(ptr addrspace(1) readonly captures(none) %u.0, i16 2, ptr nonnull readonly captures(none) %16, ptr readonly captures(none) null, i16 1) #10
  %20 = extractelement <1 x i8> %19, i64 0
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %16)
  %mul8 = shl nsw i32 %1, 4
  %add = add i32 %mul8, %0
  %mul9 = mul i32 %add, 6
  %idx.ext = zext i32 %mul9 to i64
  %add.ptr = getelementptr inbounds i32, ptr addrspace(1) %o, i64 %idx.ext
  %conv = zext i8 %6 to i32
  store i32 %conv, ptr addrspace(1) %add.ptr, align 4, !tbaa !51, !alias.scope !56, !noalias !59
  %conv10 = zext i8 %11 to i32
  %arrayidx11 = getelementptr inbounds i32, ptr addrspace(1) %add.ptr, i64 1
  store i32 %conv10, ptr addrspace(1) %arrayidx11, align 4, !tbaa !51, !alias.scope !56, !noalias !59
  %arrayidx12 = getelementptr inbounds i32, ptr addrspace(1) %add.ptr, i64 2
  %21 = bitcast ptr addrspace(1) %arrayidx12 to ptr addrspace(1)
  store <4 x i8> %15, ptr addrspace(1) %21, align 4, !tbaa !51, !alias.scope !56, !noalias !59
  %conv14 = zext i8 %20 to i32
  %arrayidx15 = getelementptr inbounds i32, ptr addrspace(1) %add.ptr, i64 3
  store i32 %conv14, ptr addrspace(1) %arrayidx15, align 4, !tbaa !51, !alias.scope !56, !noalias !59
  %22 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %q.0, i16 2, i16 0) #9, !alias.scope !62, !noalias !63
  %arrayidx17 = getelementptr inbounds i32, ptr addrspace(1) %add.ptr, i64 4
  store i32 %22, ptr addrspace(1) %arrayidx17, align 4, !tbaa !51, !alias.scope !56, !noalias !59
  %23 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %q.0, i16 2, i16 0) #9, !alias.scope !62, !noalias !63
  %sub.i68 = add i32 %23, -2
  %arrayidx19 = getelementptr inbounds i32, ptr addrspace(1) %add.ptr, i64 5
  store i32 %sub.i68, ptr addrspace(1) %arrayidx19, align 4, !tbaa !51, !alias.scope !56, !noalias !59
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr captures(none)) #1

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), i8) local_unnamed_addr #2

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr captures(none)) #1

; Function Attrs: mustprogress nounwind willreturn
declare <4 x i8> @air.load_aligned_global_tensor.s.i32.global.v4i8(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), ptr readonly captures(none), i16) local_unnamed_addr #3

; Function Attrs: mustprogress nounwind willreturn
declare <1 x i8> @air.load_aligned_global_tensor.s.i32.global.v1i8(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), ptr readonly captures(none), i16) local_unnamed_addr #3

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none), i16, i16) local_unnamed_addr #2

; Function Attrs: mustprogress nounwind willreturn
define void @i4wr(ptr addrspace(1) %q.0, ptr addrspace(1) %u.0, <2 x i32> noundef %p) local_unnamed_addr #0 {
entry:
  %idxs.i33 = alloca [2 x i32], align 4
  %idxs.i32 = alloca [2 x i32], align 4
  %idxs.i = alloca [2 x i32], align 4
  %0 = extractelement <2 x i32> %p, i64 0
  %mul = shl i32 %0, 2
  %1 = extractelement <2 x i32> %p, i64 1
  %mul3 = mul i32 %0, 12
  %add = add nsw i32 %mul3, %1
  %conv = trunc i32 %add to i8
  %2 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %2)
  %3 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 %mul, ptr %3, align 4, !tbaa !51
  %4 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 %1, ptr %4, align 4, !tbaa !51
  %5 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %q.0, i16 2, ptr nonnull readonly captures(none) %2, i8 20) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %2)
  store i8 %conv, ptr addrspace(1) %5, align 1, !tbaa !55
  %mul4 = mul nsw i32 %1, 7
  %add5 = add nsw i32 %mul, %mul4
  %conv6 = trunc i32 %add5 to i8
  %add7 = or i32 %mul, 2
  %6 = bitcast ptr %idxs.i32 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6)
  %7 = getelementptr inbounds [2 x i32], ptr %idxs.i32, i64 0, i64 0
  store i32 %add7, ptr %7, align 4, !tbaa !51
  %8 = getelementptr inbounds [2 x i32], ptr %idxs.i32, i64 0, i64 1
  store i32 %1, ptr %8, align 4, !tbaa !51
  %9 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %q.0, i16 2, ptr nonnull readonly captures(none) %6, i8 20) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6)
  store i8 %conv6, ptr addrspace(1) %9, align 1, !tbaa !55
  %conv9 = trunc i32 %mul to i8
  %conv10 = trunc i32 %1 to i8
  %10 = bitcast ptr %idxs.i33 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %10)
  %11 = getelementptr inbounds [2 x i32], ptr %idxs.i33, i64 0, i64 0
  store i32 %mul, ptr %11, align 4, !tbaa !51
  %12 = getelementptr inbounds [2 x i32], ptr %idxs.i33, i64 0, i64 1
  store i32 %1, ptr %12, align 4, !tbaa !51
  %13 = insertelement <2 x i8> undef, i8 %conv9, i64 0
  %14 = insertelement <2 x i8> %13, i8 %conv10, i64 1
  call void @air.store_aligned_global_tensor.s.i32.global.v2i8(ptr addrspace(1) readonly captures(none) %u.0, i16 2, ptr nonnull readonly captures(none) %10, ptr readonly captures(none) null, <2 x i8> %14, i16 1) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %10)
  ret void
}

; Function Attrs: mustprogress nounwind willreturn
declare void @air.store_aligned_global_tensor.s.i32.global.v2i8(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), ptr readonly captures(none), <2 x i8>, i16) local_unnamed_addr #3

; Function Attrs: mustprogress nounwind willreturn
define void @i4inl(ptr addrspace(1) noundef "air-buffer-no-alias" %d, ptr addrspace(1) readnone captures(none) %b.0, ptr addrspace(1) %o.0, ptr addrspace(3) noundef "air-buffer-no-alias" %g, i32 noundef %i) local_unnamed_addr #4 {
entry:
  %idxs.i72 = alloca [2 x i32], align 4
  %idxs.i71 = alloca [2 x i32], align 4
  %idxs.i = alloca [2 x i32], align 4
  %ref.tmp.i61 = alloca %"struct.metal::array", align 4
  %ref.tmp6.i62 = alloca %"struct.metal::array", align 4
  %ref.tmp.i56 = alloca %"struct.metal::array", align 4
  %ref.tmp6.i = alloca %"struct.metal::array", align 4
  %0 = tail call fastcc i64 @_ZN5metal6tensorIU9MTLdeviceNS_12int4b_formatENS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() #11
  %t = alloca i8, i64 %0, align 8
  %1 = tail call fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupNS_13uint4b_formatENS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() #11
  %h = alloca i8, i64 %1, align 8
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %t)
  %2 = bitcast ptr %t to ptr
  %3 = bitcast ptr %ref.tmp.i56 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %3) #11
  %arrayinit.begin.i57 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i56, i64 0, i32 0, i64 0
  store i32 64, ptr %arrayinit.begin.i57, align 4, !tbaa !51
  %arrayinit.element.i58 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i56, i64 0, i32 0, i64 1
  store i32 16, ptr %arrayinit.element.i58, align 4, !tbaa !51
  %4 = bitcast ptr %ref.tmp6.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4) #11
  %arrayinit.begin8.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 0
  store i32 1, ptr %arrayinit.begin8.i, align 4, !tbaa !51
  %arrayinit.element10.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 1
  store i32 64, ptr %arrayinit.element10.i, align 4, !tbaa !51
  call void @air.init_strided_private_tensor.i32.global(ptr nonnull writeonly captures(none) %2, i16 2, ptr addrspace(1) readnone %d, ptr nonnull readonly captures(none) %3, ptr nonnull readonly captures(none) %4, i8 20) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %3) #11
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %h)
  %5 = bitcast ptr %h to ptr
  %6 = bitcast ptr %ref.tmp.i61 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #11
  %arrayinit.begin.i63 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i61, i64 0, i32 0, i64 0
  store i32 64, ptr %arrayinit.begin.i63, align 4, !tbaa !51
  %arrayinit.element.i65 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i61, i64 0, i32 0, i64 1
  store i32 16, ptr %arrayinit.element.i65, align 4, !tbaa !51
  %7 = bitcast ptr %ref.tmp6.i62 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #11
  %arrayinit.begin8.i67 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i62, i64 0, i32 0, i64 0
  store i32 1, ptr %arrayinit.begin8.i67, align 4, !tbaa !51
  %arrayinit.element10.i69 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i62, i64 0, i32 0, i64 1
  store i32 64, ptr %arrayinit.element10.i69, align 4, !tbaa !51
  call void @air.init_strided_private_tensor.i32.local(ptr nonnull writeonly captures(none) %5, i16 2, ptr addrspace(3) readnone %g, ptr nonnull readonly captures(none) %6, ptr nonnull readonly captures(none) %7, i8 21) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #11
  %mul = shl nsw i32 %i, 1
  %8 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %8)
  %9 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 %mul, ptr %9, align 4, !tbaa !51
  %10 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 1, ptr %10, align 4, !tbaa !51
  %11 = call ptr addrspace(1) @air.get_data_pointer_typed_private_tensor.s.i32.global(ptr nonnull readonly captures(none) %2, i16 2, ptr nonnull readonly captures(none) %8, i8 20) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8)
  %12 = load i8, ptr addrspace(1) %11, align 1, !tbaa !55
  %13 = bitcast ptr %idxs.i71 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %13)
  %14 = getelementptr inbounds [2 x i32], ptr %idxs.i71, i64 0, i64 0
  store i32 %mul, ptr %14, align 4, !tbaa !51
  %15 = getelementptr inbounds [2 x i32], ptr %idxs.i71, i64 0, i64 1
  store i32 2, ptr %15, align 4, !tbaa !51
  %16 = call ptr addrspace(3) @air.get_data_pointer_typed_private_tensor.s.i32.local(ptr nonnull readonly captures(none) %5, i16 2, ptr nonnull readonly captures(none) %13, i8 21) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %13)
  %17 = load i8, ptr addrspace(3) %16, align 1, !tbaa !55
  %18 = call i32 @air.get_extent_private_tensor.i32(ptr nonnull readonly captures(none) %2, i16 2, i16 0) #9
  %19 = tail call fast float @air.convert.f.f32.u.i8(i8 %12) #12
  %conv = zext i8 %17 to i32
  %20 = tail call fast float @air.convert.f.f32.s.i32(i32 %conv) #12
  %add = fadd fast float %20, %19
  %21 = tail call fast float @air.convert.f.f32.s.i32(i32 %18) #12
  %add7 = fadd fast float %add, %21
  %22 = bitcast ptr %idxs.i72 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %22)
  %23 = getelementptr inbounds [2 x i32], ptr %idxs.i72, i64 0, i64 0
  store i32 %i, ptr %23, align 4, !tbaa !51
  %24 = getelementptr inbounds [2 x i32], ptr %idxs.i72, i64 0, i64 1
  store i32 0, ptr %24, align 4, !tbaa !51
  %25 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %o.0, i16 2, ptr nonnull readonly captures(none) %22, i8 0) #9
  %26 = bitcast ptr addrspace(1) %25 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %22)
  store float %add7, ptr addrspace(1) %26, align 4, !tbaa !64
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %h) #11
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %t) #11
  ret void
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal6tensorIU9MTLdeviceNS_12int4b_formatENS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() unnamed_addr #5 {
entry:
  %call = tail call fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEvE4rankEv() #13
  %conv = trunc i64 %call to i16
  %0 = tail call i16 @air.get_descriptor_size_tensor(i16 %conv, i16 4) #12
  %conv1 = zext i16 %0 to i64
  ret i64 %conv1
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupNS_13uint4b_formatENS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() unnamed_addr #5 {
entry:
  %call = tail call fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEvE4rankEv() #13
  %conv = trunc i64 %call to i16
  %0 = tail call i16 @air.get_descriptor_size_tensor(i16 %conv, i16 4) #12
  %conv1 = zext i16 %0 to i64
  ret i64 %conv1
}

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare void @air.init_strided_private_tensor.i32.global(ptr writeonly captures(none), i16, ptr addrspace(1) readnone, ptr readonly captures(none), ptr readonly captures(none), i8) local_unnamed_addr #2

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare void @air.init_strided_private_tensor.i32.local(ptr writeonly captures(none), i16, ptr addrspace(3) readnone, ptr readonly captures(none), ptr readonly captures(none), i8) local_unnamed_addr #2

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare ptr addrspace(1) @air.get_data_pointer_typed_private_tensor.s.i32.global(ptr readonly captures(none), i16, ptr readonly captures(none), i8) local_unnamed_addr #2

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare ptr addrspace(3) @air.get_data_pointer_typed_private_tensor.s.i32.local(ptr readonly captures(none), i16, ptr readonly captures(none), i8) local_unnamed_addr #2

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare i32 @air.get_extent_private_tensor.i32(ptr readonly captures(none), i16, i16) local_unnamed_addr #2

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare float @air.convert.f.f32.u.i8(i8) local_unnamed_addr #6

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare float @air.convert.f.f32.s.i32(i32) local_unnamed_addr #6

; Function Attrs: mustprogress nounwind
define internal fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEvE4rankEv() unnamed_addr #7 align 2 {
entry:
  ret i64 2
}

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare i16 @air.get_descriptor_size_tensor(i16, i16) local_unnamed_addr #6

; Function Attrs: mustprogress nounwind willreturn
define <{ <4 x float>, float }> @vert(i32 noundef %i, ptr addrspace(1) %a.0) local_unnamed_addr #4 {
entry:
  %idxs.i19 = alloca [2 x i32], align 4
  %idxs.i = alloca [2 x i32], align 4
  %0 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %0)
  %1 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 0, ptr %1, align 4, !tbaa !51
  %2 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 %i, ptr %2, align 4, !tbaa !51
  %3 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %a.0, i16 2, ptr nonnull readonly captures(none) %0, i8 1) #9
  %4 = bitcast ptr addrspace(1) %3 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %0)
  %5 = load half, ptr addrspace(1) %4, align 2, !tbaa !66
  %6 = bitcast ptr %idxs.i19 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6)
  %7 = getelementptr inbounds [2 x i32], ptr %idxs.i19, i64 0, i64 0
  store i32 1, ptr %7, align 4, !tbaa !51
  %8 = getelementptr inbounds [2 x i32], ptr %idxs.i19, i64 0, i64 1
  store i32 %i, ptr %8, align 4, !tbaa !51
  %9 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %a.0, i16 2, ptr nonnull readonly captures(none) %6, i8 1) #9
  %10 = bitcast ptr addrspace(1) %9 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6)
  %11 = load half, ptr addrspace(1) %10, align 2, !tbaa !66
  %12 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %a.0, i16 2, i16 0) #9, !alias.scope !68
  %conv2 = fpext half %11 to float
  %conv = fpext half %5 to float
  %13 = insertelement <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, float %conv, i64 0
  %vecinit5 = insertelement <4 x float> %13, float %conv2, i64 1
  %14 = tail call fast float @air.convert.f.f32.s.i32(i32 %12) #12
  %15 = insertvalue <{ <4 x float>, float }> undef, <4 x float> %vecinit5, 0
  %16 = insertvalue <{ <4 x float>, float }> %15, float %14, 1
  ret <{ <4 x float>, float }> %16
}

; Function Attrs: mustprogress nounwind willreturn
define <4 x float> @frag(<4 x float> noundef %p, ptr addrspace(1) %a.0, ptr addrspace(1) %w.0, ptr addrspace(2) noundef readonly align 4 captures(none) dereferenceable(4) "air-buffer-no-alias" %k) local_unnamed_addr #8 {
entry:
  %idxs.i41 = alloca [2 x i32], align 4
  %idxs.i40 = alloca [2 x i32], align 4
  %idxs.i = alloca [2 x i32], align 4
  %0 = shufflevector <4 x float> %p, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %1 = tail call <2 x i32> @air.convert.s.v2i32.f.v2f32(<2 x float> %0) #12
  %2 = extractelement <2 x i32> %1, i64 0
  %3 = extractelement <2 x i32> %1, i64 1
  %4 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4)
  %add.i = add nsw i32 %2, 1
  %5 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 %add.i, ptr %5, align 4, !tbaa !51
  %6 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 %3, ptr %6, align 4, !tbaa !51
  %7 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %a.0, i16 2, ptr nonnull readonly captures(none) %4, i8 1) #9
  %8 = bitcast ptr addrspace(1) %7 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4)
  %9 = load half, ptr addrspace(1) %8, align 2, !tbaa !66
  %conv = fpext half %9 to float
  %10 = bitcast ptr %idxs.i40 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %10)
  %11 = getelementptr inbounds [2 x i32], ptr %idxs.i40, i64 0, i64 0
  store i32 %2, ptr %11, align 4, !tbaa !51
  %12 = getelementptr inbounds [2 x i32], ptr %idxs.i40, i64 0, i64 1
  store i32 %3, ptr %12, align 4, !tbaa !51
  %13 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %w.0, i16 2, ptr nonnull readonly captures(none) %10, i8 0) #9
  %14 = bitcast ptr addrspace(1) %13 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %10)
  store float %conv, ptr addrspace(1) %14, align 4, !tbaa !64
  %15 = bitcast ptr %idxs.i41 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %15)
  %16 = getelementptr inbounds [2 x i32], ptr %idxs.i41, i64 0, i64 0
  store i32 %2, ptr %16, align 4, !tbaa !51
  %17 = getelementptr inbounds [2 x i32], ptr %idxs.i41, i64 0, i64 1
  store i32 %3, ptr %17, align 4, !tbaa !51
  %18 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %a.0, i16 2, ptr nonnull readonly captures(none) %15, i8 1) #9
  %19 = bitcast ptr addrspace(1) %18 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %15)
  %20 = load half, ptr addrspace(1) %19, align 2, !tbaa !66
  %21 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %a.0, i16 2, i16 0) #9, !alias.scope !71, !noalias !74
  %sub.i = add i32 %21, -1
  %conv6 = fpext half %20 to float
  %vecinit = insertelement <4 x float> undef, float %conv6, i64 0
  %22 = tail call fast float @air.convert.f.f32.s.i32(i32 %sub.i) #12
  %vecinit8 = insertelement <4 x float> %vecinit, float %22, i64 1
  %23 = tail call i32 @air.get_stride_global_tensor.i32(ptr addrspace(1) readonly captures(none) %a.0, i16 2, i16 1) #9, !alias.scope !71, !noalias !74
  %24 = tail call fast float @air.convert.f.f32.s.i32(i32 %23) #12
  %vecinit10 = insertelement <4 x float> %vecinit8, float %24, i64 2
  %25 = load float, ptr addrspace(2) %k, align 4, !tbaa !64, !alias.scope !77, !noalias !78
  %vecinit11 = insertelement <4 x float> %vecinit10, float %25, i64 3
  ret <4 x float> %vecinit11
}

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare <2 x i32> @air.convert.s.v2i32.f.v2f32(<2 x float>) local_unnamed_addr #6

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare i32 @air.get_stride_global_tensor.i32(ptr addrspace(1) readonly captures(none), i16, i16) local_unnamed_addr #2

; Function Attrs: mustprogress nounwind willreturn
define <4 x float> @frag_ab(<4 x float> noundef %p, ptr addrspace(2) noundef readonly align 8 captures(none) dereferenceable(16) "air-buffer-no-alias" %s) local_unnamed_addr #8 {
entry:
  %idxs.i22 = alloca [2 x i32], align 4
  %idxs.i21 = alloca [2 x i32], align 4
  %idxs.i = alloca [2 x i32], align 4
  %0 = bitcast ptr addrspace(2) %s to ptr addrspace(2)
  %1 = load i64, ptr addrspace(2) %0, align 8, !alias.scope !79
  %2 = inttoptr i64 %1 to ptr addrspace(1)
  %w2 = getelementptr inbounds %struct.Args, ptr addrspace(2) %s, i64 0, i32 1
  %3 = bitcast ptr addrspace(2) %w2 to ptr addrspace(2)
  %4 = load i64, ptr addrspace(2) %3, align 8, !alias.scope !79
  %5 = inttoptr i64 %4 to ptr addrspace(1)
  %6 = shufflevector <4 x float> %p, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %7 = tail call <2 x i32> @air.convert.s.v2i32.f.v2f32(<2 x float> %6) #12
  %8 = extractelement <2 x i32> %7, i64 0
  %9 = extractelement <2 x i32> %7, i64 1
  %10 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %10)
  %11 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 %8, ptr %11, align 4, !tbaa !51
  %12 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 %9, ptr %12, align 4, !tbaa !51
  %13 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %2, i16 2, ptr nonnull readonly captures(none) %10, i8 1) #9
  %14 = bitcast ptr addrspace(1) %13 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %10)
  %15 = load half, ptr addrspace(1) %14, align 2, !tbaa !66
  %conv = fpext half %15 to float
  %16 = bitcast ptr %idxs.i21 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %16)
  %17 = getelementptr inbounds [2 x i32], ptr %idxs.i21, i64 0, i64 0
  store i32 %8, ptr %17, align 4, !tbaa !51
  %18 = getelementptr inbounds [2 x i32], ptr %idxs.i21, i64 0, i64 1
  store i32 %9, ptr %18, align 4, !tbaa !51
  %19 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %5, i16 2, ptr nonnull readonly captures(none) %16, i8 0) #9
  %20 = bitcast ptr addrspace(1) %19 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %16)
  store float %conv, ptr addrspace(1) %20, align 4, !tbaa !64
  %21 = bitcast ptr %idxs.i22 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %21)
  %22 = getelementptr inbounds [2 x i32], ptr %idxs.i22, i64 0, i64 0
  store i32 %9, ptr %22, align 4, !tbaa !51
  %23 = getelementptr inbounds [2 x i32], ptr %idxs.i22, i64 0, i64 1
  store i32 %8, ptr %23, align 4, !tbaa !51
  %24 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %2, i16 2, ptr nonnull readonly captures(none) %21, i8 1) #9
  %25 = bitcast ptr addrspace(1) %24 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %21)
  %26 = load half, ptr addrspace(1) %25, align 2, !tbaa !66
  %conv5 = fpext half %26 to float
  %splat.splatinsert = insertelement <4 x float> poison, float %conv5, i64 0
  %splat.splat = shufflevector <4 x float> %splat.splatinsert, <4 x float> poison, <4 x i32> zeroinitializer
  ret <4 x float> %splat.splat
}

attributes #0 = { mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { mustprogress nounwind willreturn memory(argmem: readwrite) }
attributes #3 = { mustprogress nounwind willreturn }
attributes #4 = { mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #5 = { mustprogress nofree nosync speculatable willreturn memory(none) "deferred-static-alloca-size" }
attributes #6 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #7 = { mustprogress nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #8 = { mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #9 = { nounwind willreturn memory(argmem: readwrite) }
attributes #10 = { nounwind willreturn }
attributes #11 = { nounwind }
attributes #12 = { nounwind willreturn memory(none) }
attributes #13 = { nobuiltin "no-builtins" }

!llvm.ident = !{!0, !0, !0, !0, !0, !0}
!air.version = !{!1, !1, !1, !1, !1, !1}
!air.language_version = !{!2, !2, !2, !2, !2, !2}
!air.compile_options = !{!3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5}
!air.kernel = !{!6, !13, !16}
!llvm.module.flags = !{!23, !24, !25, !26, !27, !28, !29, !30}
!air.vertex = !{!31}
!air.fragment = !{!38, !45}

!0 = !{!"Apple metal version 32023.886 (metalfe-32023.886.1)"}
!1 = !{i32 2, i32 8, i32 0}
!2 = !{!"Metal", i32 4, i32 0, i32 0}
!3 = !{!"air.compile.denorms_disable"}
!4 = !{!"air.compile.fast_math_enable"}
!5 = !{!"air.compile.framebuffer_fetch_enable"}
!6 = !{ptr @i4acc, !7, !8}
!7 = !{}
!8 = !{!9, !10, !11, !12}
!9 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::int4b_format, dextents<int, 2>>", !"air.arg_name", !"q"}
!10 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::uint4b_format, dextents<int, 2>>", !"air.arg_name", !"u"}
!11 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"o"}
!12 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"p"}
!13 = !{ptr @i4wr, !7, !14}
!14 = !{!9, !10, !15}
!15 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"p"}
!16 = !{ptr @i4inl, !7, !17}
!17 = !{!18, !19, !20, !21, !22}
!18 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"d"}
!19 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"b", !"air.arg_unused"}
!20 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"o"}
!21 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"g"}
!22 = !{i32 4, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!23 = !{i32 1, !"wchar_size", i32 4}
!24 = !{i32 7, !"frame-pointer", i32 2}
!25 = !{i32 7, !"air.max_device_buffers", i32 31}
!26 = !{i32 7, !"air.max_constant_buffers", i32 31}
!27 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!28 = !{i32 7, !"air.max_textures", i32 128}
!29 = !{i32 7, !"air.max_read_write_textures", i32 8}
!30 = !{i32 7, !"air.max_samplers", i32 16}
!31 = !{ptr @vert, !32, !35}
!32 = !{!33, !34}
!33 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"p"}
!34 = !{!"air.vertex_output", !"generated(1vf)", !"air.arg_type_name", !"float", !"air.arg_name", !"v"}
!35 = !{!36, !37}
!36 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!37 = !{i32 1, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"a"}
!38 = !{ptr @frag, !39, !41}
!39 = !{!40}
!40 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!41 = !{!42, !37, !43, !44}
!42 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"p"}
!43 = !{i32 2, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"w"}
!44 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"k"}
!45 = !{ptr @frag_ab, !39, !46}
!46 = !{!42, !47}
!47 = !{i32 1, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !48, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Args", !"air.arg_name", !"s"}
!48 = !{i32 0, i32 8, i32 0, !"tensor<half, dextents<int, 2>>", !"a", !"air.indirect_argument", !49, i32 8, i32 8, i32 0, !"tensor<float, dextents<int, 2>>", !"w", !"air.indirect_argument", !50}
!49 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"a"}
!50 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"w"}
!51 = !{!52, !52, i64 0}
!52 = !{!"int", !53, i64 0}
!53 = !{!"omnipotent char", !54, i64 0}
!54 = !{!"Simple C++ TBAA"}
!55 = !{!53, !53, i64 0}
!56 = !{!57}
!57 = distinct !{!57, !58, !"air-alias-scope-arg(2)"}
!58 = distinct !{!58, !"air-alias-scopes(i4acc)"}
!59 = !{!60, !61}
!60 = distinct !{!60, !58, !"air-alias-scope-arg(0)"}
!61 = distinct !{!61, !58, !"air-alias-scope-arg(1)"}
!62 = !{!60}
!63 = !{!61, !57}
!64 = !{!65, !65, i64 0}
!65 = !{!"float", !53, i64 0}
!66 = !{!67, !67, i64 0}
!67 = !{!"half", !53, i64 0}
!68 = !{!69}
!69 = distinct !{!69, !70, !"air-alias-scope-arg(1)"}
!70 = distinct !{!70, !"air-alias-scopes(vert)"}
!71 = !{!72}
!72 = distinct !{!72, !73, !"air-alias-scope-arg(1)"}
!73 = distinct !{!73, !"air-alias-scopes(frag)"}
!74 = !{!75, !76}
!75 = distinct !{!75, !73, !"air-alias-scope-arg(2)"}
!76 = distinct !{!76, !73, !"air-alias-scope-arg(3)"}
!77 = !{!76}
!78 = !{!72, !75}
!79 = !{!80}
!80 = distinct !{!80, !81, !"air-alias-scope-arg(1)"}
!81 = distinct !{!81, !"air-alias-scopes(frag_ab)"}
