; Apple metal output for simdgroup matrices: every element type, mixed inputs, arrays, strides, thread_elements().
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

%"struct.metal::simdgroup_matrix.0" = type { %"struct.metal::_simdgroup_matrix.1" }
%"struct.metal::_simdgroup_matrix.1" = type { <64 x half> }
%"struct.metal::simdgroup_matrix" = type { %"struct.metal::_simdgroup_matrix" }
%"struct.metal::_simdgroup_matrix" = type { <64 x float> }

; Function Attrs: convergent nounwind
define void @array_f16(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d, ptr addrspace(2) noundef readonly align 4 captures(none) dereferenceable(4) "air-buffer-no-alias" %n) local_unnamed_addr #0 {
entry:
  %m = alloca [4 x %"struct.metal::simdgroup_matrix.0"], align 128
  %0 = bitcast ptr %m to ptr
  call void @llvm.lifetime.start.p0(i64 512, ptr nonnull %0) #7
  %1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_diag.v64f32.f32(float 0.000000e+00) #8
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body
  %2 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) readonly captures(none) %b, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %3 = load i32, ptr addrspace(2) %n, align 4, !tbaa !55, !alias.scope !59, !noalias !62
  %cmp338.not = icmp eq i32 %3, 0
  br i1 %cmp338.not, label %for.cond.cleanup4, label %for.body5

for.body:                                         ; preds = %for.body, %entry
  %i.037 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %idxprom = zext i32 %i.037 to i64
  %mul = shl nuw nsw i32 %i.037, 6
  %idx.ext = zext i32 %mul to i64
  %add.ptr = getelementptr inbounds half, ptr addrspace(1) %a, i64 %idx.ext
  %4 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) readonly captures(none) %add.ptr, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %t.i.i27 = getelementptr inbounds [4 x %"struct.metal::simdgroup_matrix.0"], ptr %m, i64 0, i64 %idxprom, i32 0, i32 0
  store <64 x half> %4, ptr %t.i.i27, align 128, !tbaa !66
  %inc = add nuw nsw i32 %i.037, 1
  %exitcond.not = icmp eq i32 %inc, 4
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !67

for.cond.cleanup4:                                ; preds = %for.body5, %for.cond.cleanup
  %s.sroa.0.0.lcssa = phi <64 x float> [ %1, %for.cond.cleanup ], [ %5, %for.body5 ]
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %s.sroa.0.0.lcssa, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  call void @llvm.lifetime.end.p0(i64 512, ptr nonnull %0) #7
  ret void

for.body5:                                        ; preds = %for.body5, %for.cond.cleanup
  %i1.040 = phi i32 [ %inc11, %for.body5 ], [ 0, %for.cond.cleanup ]
  %s.sroa.0.039 = phi <64 x float> [ %5, %for.body5 ], [ %1, %for.cond.cleanup ]
  %and = and i32 %i1.040, 3
  %idxprom6 = zext i32 %and to i64
  %agg.tmp.sroa.0.0..sroa_idx = getelementptr inbounds [4 x %"struct.metal::simdgroup_matrix.0"], ptr %m, i64 0, i64 %idxprom6, i32 0, i32 0
  %agg.tmp.sroa.0.0.copyload = load <64 x half>, ptr %agg.tmp.sroa.0.0..sroa_idx, align 128
  %5 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %agg.tmp.sroa.0.0.copyload, <64 x half> %2, <64 x float> %s.sroa.0.039) #8
  %inc11 = add nuw i32 %i1.040, 1
  %exitcond41.not = icmp eq i32 %inc11, %3
  br i1 %exitcond41.not, label %for.cond.cleanup4, label %for.body5, !llvm.loop !69
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr captures(none)) #1

; Function Attrs: convergent mustprogress nounwind willreturn
declare <64 x float> @air.simdgroup_matrix_8x8_init_diag.v64f32.f32(float) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(read)
declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) readonly captures(none), <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #3

; Function Attrs: convergent mustprogress nounwind willreturn memory(write)
declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, ptr addrspace(1) writeonly captures(none), <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #4

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr captures(none)) #1

; Function Attrs: convergent mustprogress nounwind willreturn
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half>, <64 x half>, <64 x float>) local_unnamed_addr #2

; Function Attrs: convergent nounwind
define void @array_f32(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d, ptr addrspace(2) noundef readonly align 4 captures(none) dereferenceable(4) "air-buffer-no-alias" %n) local_unnamed_addr #0 {
entry:
  %m = alloca [4 x %"struct.metal::simdgroup_matrix"], align 256
  %0 = bitcast ptr %m to ptr
  call void @llvm.lifetime.start.p0(i64 1024, ptr nonnull %0) #7
  %1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_diag.v64f32.f32(float 0.000000e+00) #8
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body
  %2 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %b, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %3 = load i32, ptr addrspace(2) %n, align 4, !tbaa !55, !alias.scope !70, !noalias !73
  %cmp366.not = icmp eq i32 %3, 0
  br i1 %cmp366.not, label %for.cond.cleanup4, label %for.body5

for.body:                                         ; preds = %for.body, %entry
  %i.065 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %idxprom = zext i32 %i.065 to i64
  %mul = shl nuw nsw i32 %i.065, 6
  %idx.ext = zext i32 %mul to i64
  %add.ptr = getelementptr inbounds float, ptr addrspace(1) %a, i64 %idx.ext
  %4 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %add.ptr, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %t.i.i = getelementptr inbounds [4 x %"struct.metal::simdgroup_matrix"], ptr %m, i64 0, i64 %idxprom, i32 0, i32 0
  store <64 x float> %4, ptr %t.i.i, align 256, !tbaa !66
  %inc = add nuw nsw i32 %i.065, 1
  %exitcond.not = icmp eq i32 %inc, 4
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !77

for.cond.cleanup4:                                ; preds = %for.body5, %for.cond.cleanup
  %s.sroa.0.0.lcssa = phi <64 x float> [ %1, %for.cond.cleanup ], [ %6, %for.body5 ]
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %s.sroa.0.0.lcssa, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  call void @llvm.lifetime.end.p0(i64 1024, ptr nonnull %0) #7
  ret void

for.body5:                                        ; preds = %for.body5, %for.cond.cleanup
  %i1.068 = phi i32 [ %add, %for.body5 ], [ 0, %for.cond.cleanup ]
  %s.sroa.0.067 = phi <64 x float> [ %6, %for.body5 ], [ %1, %for.cond.cleanup ]
  %and = and i32 %i1.068, 3
  %idxprom6 = zext i32 %and to i64
  %agg.tmp.sroa.0.0..sroa_idx = getelementptr inbounds [4 x %"struct.metal::simdgroup_matrix"], ptr %m, i64 0, i64 %idxprom6, i32 0, i32 0
  %agg.tmp.sroa.0.0.copyload = load <64 x float>, ptr %agg.tmp.sroa.0.0..sroa_idx, align 256
  %5 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %agg.tmp.sroa.0.0.copyload, <64 x float> %2, <64 x float> zeroinitializer) #8
  %mul9 = mul i32 %i1.068, 3
  %and10 = and i32 %mul9, 3
  %idxprom11 = zext i32 %and10 to i64
  %ref.tmp.sroa.0.0..sroa_idx = getelementptr inbounds [4 x %"struct.metal::simdgroup_matrix"], ptr %m, i64 0, i64 %idxprom11, i32 0, i32 0
  store <64 x float> %5, ptr %ref.tmp.sroa.0.0..sroa_idx, align 256
  %add = add nuw i32 %i1.068, 1
  %and14 = and i32 %add, 3
  %idxprom15 = zext i32 %and14 to i64
  %agg.tmp13.sroa.0.0..sroa_idx = getelementptr inbounds [4 x %"struct.metal::simdgroup_matrix"], ptr %m, i64 0, i64 %idxprom15, i32 0, i32 0
  %agg.tmp13.sroa.0.0.copyload = load <64 x float>, ptr %agg.tmp13.sroa.0.0..sroa_idx, align 256
  %6 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %agg.tmp13.sroa.0.0.copyload, <64 x float> %2, <64 x float> %s.sroa.0.067) #8
  %exitcond69.not = icmp eq i32 %add, %3
  br i1 %exitcond69.not, label %for.cond.cleanup4, label %for.body5, !llvm.loop !78
}

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(read)
declare <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none), <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #3

; Function Attrs: convergent mustprogress nounwind willreturn
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float>, <64 x float>, <64 x float>) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nounwind willreturn
define void @chain_f16(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d) local_unnamed_addr #5 {
entry:
  %0 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) readonly captures(none) %a, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %1 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) readonly captures(none) %b, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %2 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f16.v64f16.v64f16(<64 x half> %0, <64 x half> %1, <64 x half> zeroinitializer) #8
  %3 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f16.v64f16.v64f16(<64 x half> %2, <64 x half> %1, <64 x half> zeroinitializer) #8
  tail call void @air.simdgroup_matrix_8x8_store.v64f16.p1f16(<64 x half> %3, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
declare <64 x half> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f16.v64f16.v64f16(<64 x half>, <64 x half>, <64 x half>) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nounwind willreturn memory(write)
declare void @air.simdgroup_matrix_8x8_store.v64f16.p1f16(<64 x half>, ptr addrspace(1) writeonly captures(none), <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #4

; Function Attrs: convergent mustprogress nounwind willreturn
define void @chain_f32(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d) local_unnamed_addr #6 {
entry:
  %0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %a, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %b, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %2 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %0, <64 x float> %1, <64 x float> zeroinitializer) #8
  %3 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %2, <64 x float> %1, <64 x float> zeroinitializer) #8
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %3, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
define void @elements_f32(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d, i16 noundef %lane) local_unnamed_addr #6 {
entry:
  %0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %a, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %vecext = extractelement <64 x float> %0, i64 0
  %conv = zext i16 %lane to i32
  %mul = shl nuw nsw i32 %conv, 1
  %add = add nuw nsw i32 %mul, 64
  %1 = zext i32 %add to i64
  %arrayidx = getelementptr inbounds float, ptr addrspace(1) %d, i64 %1
  store float %vecext, ptr addrspace(1) %arrayidx, align 4, !tbaa !79, !alias.scope !81, !noalias !84
  %vecext2 = extractelement <64 x float> %0, i64 1
  %add5 = add nuw nsw i32 %mul, 65
  %2 = zext i32 %add5 to i64
  %arrayidx7 = getelementptr inbounds float, ptr addrspace(1) %d, i64 %2
  store float %vecext2, ptr addrspace(1) %arrayidx7, align 4, !tbaa !79, !alias.scope !81, !noalias !84
  %fneg = fneg fast float %vecext2
  %vecins = insertelement <64 x float> %0, float %fneg, i64 1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %vecins, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
define void @shuffle_f32(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d, ptr addrspace(2) noundef readonly align 4 captures(none) dereferenceable(4) "air-buffer-no-alias" %n) local_unnamed_addr #6 {
entry:
  %m = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %a, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %n_val = load i32, ptr addrspace(2) %n, align 4
  %scale = sitofp i32 %n_val to float
  %ins = insertelement <64 x float> poison, float %scale, i64 0
  %splat = shufflevector <64 x float> %ins, <64 x float> poison, <64 x i32> zeroinitializer
  %scaled = fmul fast <64 x float> %splat, %m
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %scaled, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  %pair = load <2 x float>, ptr addrspace(1) %b, align 8
  %wide = shufflevector <2 x float> %pair, <2 x float> poison, <64 x i32> <i32 0, i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>
  %merged = shufflevector <64 x float> %wide, <64 x float> %m, <64 x i32> <i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>
  %d1 = getelementptr inbounds float, ptr addrspace(1) %d, i64 64
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %merged, ptr addrspace(1) writeonly captures(none) %d1, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
define void @forms_f32(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d, ptr addrspace(2) noundef readonly align 4 captures(none) dereferenceable(4) "air-buffer-no-alias" %n) local_unnamed_addr #6 {
entry:
  %0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_diag.v64f32.f32(float 2.000000e+00) #8
  %1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 5.000000e-01) #8
  %2 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %a, <2 x i64> <i64 8, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 1, i64 3>) #9
  %3 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %b, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 2, i64 3>) #9
  %4 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %2, <64 x float> %0, <64 x float> zeroinitializer) #8
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %4, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  %5 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %3, <64 x float> %1, <64 x float> zeroinitializer) #8
  %add.ptr = getelementptr inbounds float, ptr addrspace(1) %d, i64 64
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %5, ptr addrspace(1) writeonly captures(none) %add.ptr, <2 x i64> splat (i64 8), <2 x i64> <i64 8, i64 1>, <2 x i64> zeroinitializer) #10
  %6 = load i32, ptr addrspace(2) %n, align 4, !tbaa !55, !alias.scope !86, !noalias !89
  %cmp = icmp ugt i32 %6, 2
  %spec.select = select i1 %cmp, <64 x float> %3, <64 x float> %2
  %7 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %0, <64 x float> %spec.select, <64 x float> zeroinitializer) #8
  %add.ptr12 = getelementptr inbounds float, ptr addrspace(1) %d, i64 128
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %7, ptr addrspace(1) writeonly captures(none) %add.ptr12, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nounwind willreturn
define void @mac_f32(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %c, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d) local_unnamed_addr #6 {
entry:
  %0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %a, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %b, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %2 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %c, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %3 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %0, <64 x float> %1, <64 x float> %2) #8
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %3, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
define void @mac_mixed(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %c, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d) local_unnamed_addr #6 {
entry:
  %0 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) readonly captures(none) %a, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %b, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %2 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %c, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %3 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f32.v64f32(<64 x half> %0, <64 x float> %1, <64 x float> %2) #8
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %3, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f32.v64f32(<64 x half>, <64 x float>, <64 x float>) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nounwind willreturn
define void @mul_bf16(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d) local_unnamed_addr #5 {
entry:
  %0 = tail call fast <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p1bf16(ptr addrspace(1) readonly captures(none) %a, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %1 = tail call fast <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p1bf16(ptr addrspace(1) readonly captures(none) %b, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %2 = tail call fast <64 x bfloat> @air.simdgroup_matrix_8x8_multiply_accumulate.v64bf16.v64bf16.v64bf16.v64bf16(<64 x bfloat> %0, <64 x bfloat> %1, <64 x bfloat> zeroinitializer) #8
  tail call void @air.simdgroup_matrix_8x8_store.v64bf16.p1bf16(<64 x bfloat> %2, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(read)
declare <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p1bf16(ptr addrspace(1) readonly captures(none), <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #3

; Function Attrs: convergent mustprogress nounwind willreturn
declare <64 x bfloat> @air.simdgroup_matrix_8x8_multiply_accumulate.v64bf16.v64bf16.v64bf16.v64bf16(<64 x bfloat>, <64 x bfloat>, <64 x bfloat>) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nounwind willreturn memory(write)
declare void @air.simdgroup_matrix_8x8_store.v64bf16.p1bf16(<64 x bfloat>, ptr addrspace(1) writeonly captures(none), <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #4

; Function Attrs: convergent mustprogress nounwind willreturn
define void @mul_f16(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d) local_unnamed_addr #5 {
entry:
  %0 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) readonly captures(none) %a, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %1 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) readonly captures(none) %b, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %2 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f16.v64f16.v64f16(<64 x half> %0, <64 x half> %1, <64 x half> zeroinitializer) #8
  tail call void @air.simdgroup_matrix_8x8_store.v64f16.p1f16(<64 x half> %2, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
define void @mul_f32(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d) local_unnamed_addr #6 {
entry:
  %0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %a, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %b, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %2 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %0, <64 x float> %1, <64 x float> zeroinitializer) #8
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %2, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
define void @swap_f32(ptr addrspace(1) noundef captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef captures(none) "air-buffer-no-alias" %d) local_unnamed_addr #6 {
entry:
  %0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %a, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %0, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  tail call void @air.simdgroup.barrier(i32 1, i32 4) #8
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %1, ptr addrspace(1) writeonly captures(none) %a, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.simdgroup.barrier(i32, i32) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nounwind willreturn
define void @tg_f32(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %b, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %d, ptr addrspace(3) noundef captures(none) "air-buffer-no-alias" %t, i16 noundef %i) local_unnamed_addr #6 {
entry:
  %cmp = icmp ult i16 %i, 32
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %conv = zext i16 %i to i32
  %mul = shl nuw nsw i32 %conv, 1
  %0 = zext i32 %mul to i64
  %arrayidx = getelementptr inbounds float, ptr addrspace(1) %a, i64 %0
  %1 = load float, ptr addrspace(1) %arrayidx, align 4, !tbaa !79, !alias.scope !93, !noalias !96
  %arrayidx5 = getelementptr inbounds float, ptr addrspace(3) %t, i64 %0
  store float %1, ptr addrspace(3) %arrayidx5, align 4, !tbaa !79, !alias.scope !100, !noalias !101
  %add = or i32 %mul, 1
  %2 = zext i32 %add to i64
  %arrayidx9 = getelementptr inbounds float, ptr addrspace(1) %a, i64 %2
  %3 = load float, ptr addrspace(1) %arrayidx9, align 4, !tbaa !79, !alias.scope !93, !noalias !96
  %arrayidx14 = getelementptr inbounds float, ptr addrspace(3) %t, i64 %2
  store float %3, ptr addrspace(3) %arrayidx14, align 4, !tbaa !79, !alias.scope !100, !noalias !101
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  tail call void @air.wg.barrier(i32 2, i32 1) #8
  %4 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(ptr addrspace(3) readonly captures(none) %t, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %5 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p1f32(ptr addrspace(1) readonly captures(none) %b, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #9
  %6 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %4, <64 x float> %5, <64 x float> zeroinitializer) #8
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %6, ptr addrspace(1) writeonly captures(none) %d, <2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #10
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(read)
declare <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(ptr addrspace(3) readonly captures(none), <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #3

attributes #0 = { convergent nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="2048" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { convergent mustprogress nounwind willreturn }
attributes #3 = { convergent mustprogress nofree nounwind willreturn memory(read) }
attributes #4 = { convergent mustprogress nounwind willreturn memory(write) }
attributes #5 = { convergent mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="1024" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #6 = { convergent mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="2048" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #7 = { nounwind }
attributes #8 = { convergent nounwind willreturn }
attributes #9 = { convergent nounwind willreturn memory(read) }
attributes #10 = { convergent nounwind willreturn memory(write) }

!llvm.ident = !{!0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0}
!air.version = !{!1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1}
!air.language_version = !{!2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2}
!air.compile_options = !{!3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5}
!air.kernel = !{!6, !13, !17, !20, !22, !26, !27, !31, !33, !38, !39, !40, !43, !102}
!llvm.module.flags = !{!47, !48, !49, !50, !51, !52, !53, !54}

!0 = !{!"Apple metal version 32023.886 (metalfe-32023.886.1)"}
!1 = !{i32 2, i32 8, i32 0}
!2 = !{!"Metal", i32 4, i32 0, i32 0}
!3 = !{!"air.compile.denorms_disable"}
!4 = !{!"air.compile.fast_math_enable"}
!5 = !{!"air.compile.framebuffer_fetch_enable"}
!6 = !{ptr @array_f16, !7, !8}
!7 = !{}
!8 = !{!9, !10, !11, !12}
!9 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}
!10 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"b"}
!11 = !{i32 2, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"d"}
!12 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"n"}
!13 = !{ptr @array_f32, !7, !14}
!14 = !{!15, !16, !11, !12}
!15 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!16 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}
!17 = !{ptr @chain_f16, !7, !18}
!18 = !{!9, !10, !19}
!19 = !{i32 2, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"d"}
!20 = !{ptr @chain_f32, !7, !21}
!21 = !{!15, !16, !11}
!22 = !{ptr @elements_f32, !7, !23}
!23 = !{!15, !24, !25}
!24 = !{i32 1, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"d"}
!25 = !{i32 2, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"ushort", !"air.arg_name", !"lane"}
!26 = !{ptr @forms_f32, !7, !14}
!27 = !{ptr @mac_f32, !7, !28}
!28 = !{!15, !16, !29, !30}
!29 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}
!30 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"d"}
!31 = !{ptr @mac_mixed, !7, !32}
!32 = !{!9, !16, !29, !30}
!33 = !{ptr @mul_bf16, !7, !34}
!34 = !{!35, !36, !37}
!35 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"a"}
!36 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"b"}
!37 = !{i32 2, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"d"}
!38 = !{ptr @mul_f16, !7, !18}
!39 = !{ptr @mul_f32, !7, !21}
!40 = !{ptr @swap_f32, !7, !41}
!41 = !{!42, !24}
!42 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!43 = !{ptr @tg_f32, !7, !44}
!44 = !{!15, !16, !11, !45, !46}
!45 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"t"}
!46 = !{i32 4, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"ushort", !"air.arg_name", !"i"}
!47 = !{i32 1, !"wchar_size", i32 4}
!48 = !{i32 7, !"frame-pointer", i32 2}
!49 = !{i32 7, !"air.max_device_buffers", i32 31}
!50 = !{i32 7, !"air.max_constant_buffers", i32 31}
!51 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!52 = !{i32 7, !"air.max_textures", i32 128}
!53 = !{i32 7, !"air.max_read_write_textures", i32 8}
!54 = !{i32 7, !"air.max_samplers", i32 16}
!55 = !{!56, !56, i64 0}
!56 = !{!"int", !57, i64 0}
!57 = !{!"omnipotent char", !58, i64 0}
!58 = !{!"Simple C++ TBAA"}
!59 = !{!60}
!60 = distinct !{!60, !61, !"air-alias-scope-arg(3)"}
!61 = distinct !{!61, !"air-alias-scopes(array_f16)"}
!62 = !{!63, !64, !65}
!63 = distinct !{!63, !61, !"air-alias-scope-arg(0)"}
!64 = distinct !{!64, !61, !"air-alias-scope-arg(1)"}
!65 = distinct !{!65, !61, !"air-alias-scope-arg(2)"}
!66 = !{!57, !57, i64 0}
!67 = distinct !{!67, !68}
!68 = !{!"llvm.loop.mustprogress"}
!69 = distinct !{!69, !68}
!70 = !{!71}
!71 = distinct !{!71, !72, !"air-alias-scope-arg(3)"}
!72 = distinct !{!72, !"air-alias-scopes(array_f32)"}
!73 = !{!74, !75, !76}
!74 = distinct !{!74, !72, !"air-alias-scope-arg(0)"}
!75 = distinct !{!75, !72, !"air-alias-scope-arg(1)"}
!76 = distinct !{!76, !72, !"air-alias-scope-arg(2)"}
!77 = distinct !{!77, !68}
!78 = distinct !{!78, !68}
!79 = !{!80, !80, i64 0}
!80 = !{!"float", !57, i64 0}
!81 = !{!82}
!82 = distinct !{!82, !83, !"air-alias-scope-arg(1)"}
!83 = distinct !{!83, !"air-alias-scopes(elements_f32)"}
!84 = !{!85}
!85 = distinct !{!85, !83, !"air-alias-scope-arg(0)"}
!86 = !{!87}
!87 = distinct !{!87, !88, !"air-alias-scope-arg(3)"}
!88 = distinct !{!88, !"air-alias-scopes(forms_f32)"}
!89 = !{!90, !91, !92}
!90 = distinct !{!90, !88, !"air-alias-scope-arg(0)"}
!91 = distinct !{!91, !88, !"air-alias-scope-arg(1)"}
!92 = distinct !{!92, !88, !"air-alias-scope-arg(2)"}
!93 = !{!94}
!94 = distinct !{!94, !95, !"air-alias-scope-arg(0)"}
!95 = distinct !{!95, !"air-alias-scopes(tg_f32)"}
!96 = !{!97, !98, !99}
!97 = distinct !{!97, !95, !"air-alias-scope-arg(1)"}
!98 = distinct !{!98, !95, !"air-alias-scope-arg(2)"}
!99 = distinct !{!99, !95, !"air-alias-scope-arg(3)"}
!100 = !{!99}
!101 = !{!94, !97, !98}
!102 = !{ptr @shuffle_f32, !7, !14}
