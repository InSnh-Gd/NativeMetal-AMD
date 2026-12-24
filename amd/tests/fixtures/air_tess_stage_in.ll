; Apple metal output: post-tessellation vertex functions with patch_control_point<T>,
; per-patch [[stage_in]] members and every post-tessellation system value, plus a fragment function.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

%struct.Raw = type { [2 x float], [4 x float] }

define <{ <4 x float>, <4 x float> }> @tri_in(ptr %in.0, <4 x float> %in.1, <3 x float> noundef %t, i32 noundef %iid) local_unnamed_addr #0 {
entry:
  %0 = tail call { <2 x float>, <4 x float> } @_Z2CP.MTL_CONTROL_POINT_FN(i32 0, ptr %in.0) #6
  %1 = extractvalue { <2 x float>, <4 x float> } %0, 0
  %2 = tail call { <2 x float>, <4 x float> } @_Z2CP.MTL_CONTROL_POINT_FN(i32 1, ptr %in.0) #6
  %3 = extractvalue { <2 x float>, <4 x float> } %2, 0
  %4 = tail call { <2 x float>, <4 x float> } @_Z2CP.MTL_CONTROL_POINT_FN(i32 2, ptr %in.0) #6
  %5 = extractvalue { <2 x float>, <4 x float> } %4, 0
  %6 = extractvalue { <2 x float>, <4 x float> } %0, 1
  %7 = extractvalue { <2 x float>, <4 x float> } %2, 1
  %8 = extractvalue { <2 x float>, <4 x float> } %4, 1
  %splat.splat.i = shufflevector <3 x float> %t, <3 x float> undef, <2 x i32> zeroinitializer
  %mul.i = fmul fast <2 x float> %1, %splat.splat.i
  %splat.splat2.i = shufflevector <3 x float> %t, <3 x float> undef, <2 x i32> <i32 1, i32 1>
  %mul3.i = fmul fast <2 x float> %3, %splat.splat2.i
  %add.i = fadd fast <2 x float> %mul3.i, %mul.i
  %splat.splat5.i = shufflevector <3 x float> %t, <3 x float> undef, <2 x i32> <i32 2, i32 2>
  %mul6.i = fmul fast <2 x float> %5, %splat.splat5.i
  %add7.i = fadd fast <2 x float> %add.i, %mul6.i
  %9 = tail call fast float @air.convert.f.f32.u.i32(i32 %iid) #7
  %splat.splatinsert8.i = insertelement <2 x float> poison, float %9, i64 0
  %splat.splat9.i = shufflevector <2 x float> %splat.splatinsert8.i, <2 x float> poison, <2 x i32> zeroinitializer
  %mul10.i = fmul fast <2 x float> %splat.splat9.i, <float 0.000000e+00, float 0xBFC99999A0000000>
  %add11.i = fadd fast <2 x float> %add7.i, %mul10.i
  %vecinit.i = shufflevector <2 x float> %add11.i, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
  %vecinit13.i = shufflevector <4 x float> %vecinit.i, <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  %splat.splat15.i = shufflevector <3 x float> %t, <3 x float> undef, <4 x i32> zeroinitializer
  %mul16.i = fmul fast <4 x float> %6, %splat.splat15.i
  %splat.splat18.i = shufflevector <3 x float> %t, <3 x float> undef, <4 x i32> <i32 1, i32 1, i32 1, i32 1>
  %mul19.i = fmul fast <4 x float> %7, %splat.splat18.i
  %add20.i = fadd fast <4 x float> %mul19.i, %mul16.i
  %splat.splat22.i = shufflevector <3 x float> %t, <3 x float> undef, <4 x i32> <i32 2, i32 2, i32 2, i32 2>
  %mul23.i = fmul fast <4 x float> %8, %splat.splat22.i
  %add24.i = fadd fast <4 x float> %add20.i, %mul23.i
  %mul25.i = fmul fast <4 x float> %add24.i, %in.1
  %10 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %vecinit13.i, 0
  %11 = insertvalue <{ <4 x float>, <4 x float> }> %10, <4 x float> %mul25.i, 1
  ret <{ <4 x float>, <4 x float> }> %11
}

declare { <2 x float>, <4 x float> } @_Z2CP.MTL_CONTROL_POINT_FN(i32, ptr) local_unnamed_addr #1 section "air.externally_defined"

declare float @air.convert.f.f32.u.i32(i32) local_unnamed_addr #2

define <{ <4 x float>, <4 x float> }> @quad_in(ptr %in.0, <4 x float> %in.1, <2 x float> noundef %uv, i32 noundef %iid) local_unnamed_addr #0 {
entry:
  %0 = tail call { <2 x float>, <4 x float> } @_Z2CP.MTL_CONTROL_POINT_FN(i32 0, ptr %in.0) #6
  %1 = extractvalue { <2 x float>, <4 x float> } %0, 0
  %2 = tail call { <2 x float>, <4 x float> } @_Z2CP.MTL_CONTROL_POINT_FN(i32 1, ptr %in.0) #6
  %3 = extractvalue { <2 x float>, <4 x float> } %2, 0
  %4 = tail call { <2 x float>, <4 x float> } @_Z2CP.MTL_CONTROL_POINT_FN(i32 2, ptr %in.0) #6
  %5 = extractvalue { <2 x float>, <4 x float> } %4, 0
  %6 = tail call { <2 x float>, <4 x float> } @_Z2CP.MTL_CONTROL_POINT_FN(i32 3, ptr %in.0) #6
  %7 = extractvalue { <2 x float>, <4 x float> } %6, 0
  %8 = extractvalue { <2 x float>, <4 x float> } %0, 1
  %9 = extractvalue { <2 x float>, <4 x float> } %2, 1
  %10 = extractvalue { <2 x float>, <4 x float> } %4, 1
  %11 = extractvalue { <2 x float>, <4 x float> } %6, 1
  %splat.splat.i = shufflevector <2 x float> %uv, <2 x float> poison, <2 x i32> zeroinitializer
  %12 = tail call fast <2 x float> @air.mix.v2f32(<2 x float> %1, <2 x float> %3, <2 x float> %splat.splat.i) #7
  %13 = tail call fast <2 x float> @air.mix.v2f32(<2 x float> %5, <2 x float> %7, <2 x float> %splat.splat.i) #7
  %splat.splat5.i = shufflevector <2 x float> %uv, <2 x float> undef, <2 x i32> <i32 1, i32 1>
  %14 = tail call fast <2 x float> @air.mix.v2f32(<2 x float> %12, <2 x float> %13, <2 x float> %splat.splat5.i) #7
  %15 = tail call fast float @air.convert.f.f32.u.i32(i32 %iid) #7
  %splat.splatinsert7.i = insertelement <2 x float> poison, float %15, i64 0
  %splat.splat8.i = shufflevector <2 x float> %splat.splatinsert7.i, <2 x float> poison, <2 x i32> zeroinitializer
  %mul.i = fmul fast <2 x float> %splat.splat8.i, <float 0.000000e+00, float 0xBFC99999A0000000>
  %add.i = fadd fast <2 x float> %mul.i, %14
  %vecinit.i = shufflevector <2 x float> %add.i, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
  %vecinit10.i = shufflevector <4 x float> %vecinit.i, <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  %splat.splat12.i = shufflevector <2 x float> %uv, <2 x float> undef, <4 x i32> zeroinitializer
  %16 = tail call fast <4 x float> @air.mix.v4f32(<4 x float> %8, <4 x float> %9, <4 x float> %splat.splat12.i) #7
  %17 = tail call fast <4 x float> @air.mix.v4f32(<4 x float> %10, <4 x float> %11, <4 x float> %splat.splat12.i) #7
  %splat.splat18.i = shufflevector <2 x float> %uv, <2 x float> undef, <4 x i32> <i32 1, i32 1, i32 1, i32 1>
  %18 = tail call fast <4 x float> @air.mix.v4f32(<4 x float> %16, <4 x float> %17, <4 x float> %splat.splat18.i) #7
  %mul20.i = fmul fast <4 x float> %18, %in.1
  %19 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %vecinit10.i, 0
  %20 = insertvalue <{ <4 x float>, <4 x float> }> %19, <4 x float> %mul20.i, 1
  ret <{ <4 x float>, <4 x float> }> %20
}

declare <2 x float> @air.mix.v2f32(<2 x float>, <2 x float>, <2 x float>) local_unnamed_addr #2

declare <4 x float> @air.mix.v4f32(<4 x float>, <4 x float>, <4 x float>) local_unnamed_addr #2

define <{ <4 x float>, <4 x float> }> @tri_ref(<3 x float> noundef %t, i32 noundef %pid, i32 noundef %iid, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %v, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %tint, ptr addrspace(2) noundef readonly align 8 captures(none) dereferenceable(8) "air-buffer-no-alias" %k) local_unnamed_addr #3 {
entry:
  %mul = mul i32 %pid, 3
  %idx.ext = zext i32 %mul to i64
  %add.ptr = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext
  %0 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %add.ptr, i64 0, i32 0, i64 0
  %1 = load float, ptr addrspace(1) %0, align 4, !alias.scope !57, !noalias !60
  %2 = insertelement <2 x float> undef, float %1, i64 0
  %3 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext, i32 0, i64 1
  %4 = load float, ptr addrspace(1) %3, align 4, !alias.scope !57, !noalias !60
  %5 = insertelement <2 x float> %2, float %4, i64 1
  %arrayidx1 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %add.ptr, i64 1
  %6 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx1, i64 0, i32 0, i64 0
  %7 = load float, ptr addrspace(1) %6, align 4, !alias.scope !57, !noalias !60
  %8 = insertelement <2 x float> undef, float %7, i64 0
  %9 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx1, i64 0, i32 0, i64 1
  %10 = load float, ptr addrspace(1) %9, align 4, !alias.scope !57, !noalias !60
  %11 = insertelement <2 x float> %8, float %10, i64 1
  %arrayidx3 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %add.ptr, i64 2
  %12 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx3, i64 0, i32 0, i64 0
  %13 = load float, ptr addrspace(1) %12, align 4, !alias.scope !57, !noalias !60
  %14 = insertelement <2 x float> undef, float %13, i64 0
  %15 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx3, i64 0, i32 0, i64 1
  %16 = load float, ptr addrspace(1) %15, align 4, !alias.scope !57, !noalias !60
  %17 = insertelement <2 x float> %14, float %16, i64 1
  %18 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext, i32 1, i64 0
  %19 = load float, ptr addrspace(1) %18, align 4, !alias.scope !57, !noalias !60
  %20 = insertelement <4 x float> undef, float %19, i64 0
  %21 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext, i32 1, i64 1
  %22 = load float, ptr addrspace(1) %21, align 4, !alias.scope !57, !noalias !60
  %23 = insertelement <4 x float> %20, float %22, i64 1
  %24 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext, i32 1, i64 2
  %25 = load float, ptr addrspace(1) %24, align 4, !alias.scope !57, !noalias !60
  %26 = insertelement <4 x float> %23, float %25, i64 2
  %27 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext, i32 1, i64 3
  %28 = load float, ptr addrspace(1) %27, align 4, !alias.scope !57, !noalias !60
  %29 = insertelement <4 x float> %26, float %28, i64 3
  %c7 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx1, i64 0, i32 1
  %30 = getelementptr inbounds [4 x float], ptr addrspace(1) %c7, i64 0, i64 0
  %31 = load float, ptr addrspace(1) %30, align 4, !alias.scope !57, !noalias !60
  %32 = insertelement <4 x float> undef, float %31, i64 0
  %33 = getelementptr inbounds [4 x float], ptr addrspace(1) %c7, i64 0, i64 1
  %34 = load float, ptr addrspace(1) %33, align 4, !alias.scope !57, !noalias !60
  %35 = insertelement <4 x float> %32, float %34, i64 1
  %36 = getelementptr inbounds [4 x float], ptr addrspace(1) %c7, i64 0, i64 2
  %37 = load float, ptr addrspace(1) %36, align 4, !alias.scope !57, !noalias !60
  %38 = insertelement <4 x float> %35, float %37, i64 2
  %39 = getelementptr inbounds [4 x float], ptr addrspace(1) %c7, i64 0, i64 3
  %40 = load float, ptr addrspace(1) %39, align 4, !alias.scope !57, !noalias !60
  %41 = insertelement <4 x float> %38, float %40, i64 3
  %c9 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx3, i64 0, i32 1
  %42 = getelementptr inbounds [4 x float], ptr addrspace(1) %c9, i64 0, i64 0
  %43 = load float, ptr addrspace(1) %42, align 4, !alias.scope !57, !noalias !60
  %44 = insertelement <4 x float> undef, float %43, i64 0
  %45 = getelementptr inbounds [4 x float], ptr addrspace(1) %c9, i64 0, i64 1
  %46 = load float, ptr addrspace(1) %45, align 4, !alias.scope !57, !noalias !60
  %47 = insertelement <4 x float> %44, float %46, i64 1
  %48 = getelementptr inbounds [4 x float], ptr addrspace(1) %c9, i64 0, i64 2
  %49 = load float, ptr addrspace(1) %48, align 4, !alias.scope !57, !noalias !60
  %50 = insertelement <4 x float> %47, float %49, i64 2
  %51 = getelementptr inbounds [4 x float], ptr addrspace(1) %c9, i64 0, i64 3
  %52 = load float, ptr addrspace(1) %51, align 4, !alias.scope !57, !noalias !60
  %53 = insertelement <4 x float> %50, float %52, i64 3
  %54 = load <2 x i32>, ptr addrspace(2) %k, align 8, !alias.scope !63, !noalias !64
  %55 = extractelement <2 x i32> %54, i64 0
  %tobool.not = icmp eq i32 %55, 0
  %cond = select i1 %tobool.not, i32 %pid, i32 %iid
  %idxprom = zext i32 %cond to i64
  %arrayidx10 = getelementptr inbounds <4 x float>, ptr addrspace(1) %tint, i64 %idxprom
  %56 = load <4 x float>, ptr addrspace(1) %arrayidx10, align 16, !tbaa !65, !alias.scope !68, !noalias !69
  %57 = extractelement <2 x i32> %54, i64 1
  %sub = sub i32 %iid, %57
  %splat.splat.i = shufflevector <3 x float> %t, <3 x float> undef, <2 x i32> zeroinitializer
  %mul.i = fmul fast <2 x float> %5, %splat.splat.i
  %splat.splat2.i = shufflevector <3 x float> %t, <3 x float> undef, <2 x i32> <i32 1, i32 1>
  %mul3.i = fmul fast <2 x float> %11, %splat.splat2.i
  %add.i = fadd fast <2 x float> %mul3.i, %mul.i
  %splat.splat5.i = shufflevector <3 x float> %t, <3 x float> undef, <2 x i32> <i32 2, i32 2>
  %mul6.i = fmul fast <2 x float> %17, %splat.splat5.i
  %add7.i = fadd fast <2 x float> %add.i, %mul6.i
  %58 = tail call fast float @air.convert.f.f32.u.i32(i32 %sub) #7
  %splat.splatinsert8.i = insertelement <2 x float> poison, float %58, i64 0
  %splat.splat9.i = shufflevector <2 x float> %splat.splatinsert8.i, <2 x float> poison, <2 x i32> zeroinitializer
  %mul10.i = fmul fast <2 x float> %splat.splat9.i, <float 0.000000e+00, float 0xBFC99999A0000000>
  %add11.i = fadd fast <2 x float> %add7.i, %mul10.i
  %vecinit.i = shufflevector <2 x float> %add11.i, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
  %vecinit13.i = shufflevector <4 x float> %vecinit.i, <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  %splat.splat15.i = shufflevector <3 x float> %t, <3 x float> undef, <4 x i32> zeroinitializer
  %mul16.i = fmul fast <4 x float> %29, %splat.splat15.i
  %splat.splat18.i = shufflevector <3 x float> %t, <3 x float> undef, <4 x i32> <i32 1, i32 1, i32 1, i32 1>
  %mul19.i = fmul fast <4 x float> %41, %splat.splat18.i
  %add20.i = fadd fast <4 x float> %mul19.i, %mul16.i
  %splat.splat22.i = shufflevector <3 x float> %t, <3 x float> undef, <4 x i32> <i32 2, i32 2, i32 2, i32 2>
  %mul23.i = fmul fast <4 x float> %53, %splat.splat22.i
  %add24.i = fadd fast <4 x float> %add20.i, %mul23.i
  %mul25.i = fmul fast <4 x float> %add24.i, %56
  %59 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %vecinit13.i, 0
  %60 = insertvalue <{ <4 x float>, <4 x float> }> %59, <4 x float> %mul25.i, 1
  ret <{ <4 x float>, <4 x float> }> %60
}

define <{ <4 x float>, <4 x float> }> @quad_ref(<2 x float> noundef %uv, i32 noundef %pid, i32 noundef %iid, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %v, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %tint, ptr addrspace(2) noundef readonly align 8 captures(none) dereferenceable(8) "air-buffer-no-alias" %k) local_unnamed_addr #3 {
entry:
  %mul = shl i32 %pid, 2
  %idx.ext = zext i32 %mul to i64
  %add.ptr = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext
  %0 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %add.ptr, i64 0, i32 0, i64 0
  %1 = load float, ptr addrspace(1) %0, align 4, !alias.scope !70, !noalias !73
  %2 = insertelement <2 x float> undef, float %1, i64 0
  %3 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext, i32 0, i64 1
  %4 = load float, ptr addrspace(1) %3, align 4, !alias.scope !70, !noalias !73
  %5 = insertelement <2 x float> %2, float %4, i64 1
  %arrayidx1 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %add.ptr, i64 1
  %6 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx1, i64 0, i32 0, i64 0
  %7 = load float, ptr addrspace(1) %6, align 4, !alias.scope !70, !noalias !73
  %8 = insertelement <2 x float> undef, float %7, i64 0
  %9 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx1, i64 0, i32 0, i64 1
  %10 = load float, ptr addrspace(1) %9, align 4, !alias.scope !70, !noalias !73
  %11 = insertelement <2 x float> %8, float %10, i64 1
  %arrayidx3 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %add.ptr, i64 2
  %12 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx3, i64 0, i32 0, i64 0
  %13 = load float, ptr addrspace(1) %12, align 4, !alias.scope !70, !noalias !73
  %14 = insertelement <2 x float> undef, float %13, i64 0
  %15 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx3, i64 0, i32 0, i64 1
  %16 = load float, ptr addrspace(1) %15, align 4, !alias.scope !70, !noalias !73
  %17 = insertelement <2 x float> %14, float %16, i64 1
  %arrayidx5 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %add.ptr, i64 3
  %18 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx5, i64 0, i32 0, i64 0
  %19 = load float, ptr addrspace(1) %18, align 4, !alias.scope !70, !noalias !73
  %20 = insertelement <2 x float> undef, float %19, i64 0
  %21 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx5, i64 0, i32 0, i64 1
  %22 = load float, ptr addrspace(1) %21, align 4, !alias.scope !70, !noalias !73
  %23 = insertelement <2 x float> %20, float %22, i64 1
  %24 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext, i32 1, i64 0
  %25 = load float, ptr addrspace(1) %24, align 4, !alias.scope !70, !noalias !73
  %26 = insertelement <4 x float> undef, float %25, i64 0
  %27 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext, i32 1, i64 1
  %28 = load float, ptr addrspace(1) %27, align 4, !alias.scope !70, !noalias !73
  %29 = insertelement <4 x float> %26, float %28, i64 1
  %30 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext, i32 1, i64 2
  %31 = load float, ptr addrspace(1) %30, align 4, !alias.scope !70, !noalias !73
  %32 = insertelement <4 x float> %29, float %31, i64 2
  %33 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %v, i64 %idx.ext, i32 1, i64 3
  %34 = load float, ptr addrspace(1) %33, align 4, !alias.scope !70, !noalias !73
  %35 = insertelement <4 x float> %32, float %34, i64 3
  %c9 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx1, i64 0, i32 1
  %36 = getelementptr inbounds [4 x float], ptr addrspace(1) %c9, i64 0, i64 0
  %37 = load float, ptr addrspace(1) %36, align 4, !alias.scope !70, !noalias !73
  %38 = insertelement <4 x float> undef, float %37, i64 0
  %39 = getelementptr inbounds [4 x float], ptr addrspace(1) %c9, i64 0, i64 1
  %40 = load float, ptr addrspace(1) %39, align 4, !alias.scope !70, !noalias !73
  %41 = insertelement <4 x float> %38, float %40, i64 1
  %42 = getelementptr inbounds [4 x float], ptr addrspace(1) %c9, i64 0, i64 2
  %43 = load float, ptr addrspace(1) %42, align 4, !alias.scope !70, !noalias !73
  %44 = insertelement <4 x float> %41, float %43, i64 2
  %45 = getelementptr inbounds [4 x float], ptr addrspace(1) %c9, i64 0, i64 3
  %46 = load float, ptr addrspace(1) %45, align 4, !alias.scope !70, !noalias !73
  %47 = insertelement <4 x float> %44, float %46, i64 3
  %c11 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx3, i64 0, i32 1
  %48 = getelementptr inbounds [4 x float], ptr addrspace(1) %c11, i64 0, i64 0
  %49 = load float, ptr addrspace(1) %48, align 4, !alias.scope !70, !noalias !73
  %50 = insertelement <4 x float> undef, float %49, i64 0
  %51 = getelementptr inbounds [4 x float], ptr addrspace(1) %c11, i64 0, i64 1
  %52 = load float, ptr addrspace(1) %51, align 4, !alias.scope !70, !noalias !73
  %53 = insertelement <4 x float> %50, float %52, i64 1
  %54 = getelementptr inbounds [4 x float], ptr addrspace(1) %c11, i64 0, i64 2
  %55 = load float, ptr addrspace(1) %54, align 4, !alias.scope !70, !noalias !73
  %56 = insertelement <4 x float> %53, float %55, i64 2
  %57 = getelementptr inbounds [4 x float], ptr addrspace(1) %c11, i64 0, i64 3
  %58 = load float, ptr addrspace(1) %57, align 4, !alias.scope !70, !noalias !73
  %59 = insertelement <4 x float> %56, float %58, i64 3
  %c13 = getelementptr inbounds %struct.Raw, ptr addrspace(1) %arrayidx5, i64 0, i32 1
  %60 = getelementptr inbounds [4 x float], ptr addrspace(1) %c13, i64 0, i64 0
  %61 = load float, ptr addrspace(1) %60, align 4, !alias.scope !70, !noalias !73
  %62 = insertelement <4 x float> undef, float %61, i64 0
  %63 = getelementptr inbounds [4 x float], ptr addrspace(1) %c13, i64 0, i64 1
  %64 = load float, ptr addrspace(1) %63, align 4, !alias.scope !70, !noalias !73
  %65 = insertelement <4 x float> %62, float %64, i64 1
  %66 = getelementptr inbounds [4 x float], ptr addrspace(1) %c13, i64 0, i64 2
  %67 = load float, ptr addrspace(1) %66, align 4, !alias.scope !70, !noalias !73
  %68 = insertelement <4 x float> %65, float %67, i64 2
  %69 = getelementptr inbounds [4 x float], ptr addrspace(1) %c13, i64 0, i64 3
  %70 = load float, ptr addrspace(1) %69, align 4, !alias.scope !70, !noalias !73
  %71 = insertelement <4 x float> %68, float %70, i64 3
  %72 = load <2 x i32>, ptr addrspace(2) %k, align 8, !alias.scope !76, !noalias !77
  %73 = extractelement <2 x i32> %72, i64 0
  %tobool.not = icmp eq i32 %73, 0
  %cond = select i1 %tobool.not, i32 %pid, i32 %iid
  %idxprom = zext i32 %cond to i64
  %arrayidx14 = getelementptr inbounds <4 x float>, ptr addrspace(1) %tint, i64 %idxprom
  %74 = load <4 x float>, ptr addrspace(1) %arrayidx14, align 16, !tbaa !65, !alias.scope !78, !noalias !79
  %75 = extractelement <2 x i32> %72, i64 1
  %sub = sub i32 %iid, %75
  %splat.splat.i = shufflevector <2 x float> %uv, <2 x float> poison, <2 x i32> zeroinitializer
  %76 = tail call fast <2 x float> @air.mix.v2f32(<2 x float> %5, <2 x float> %11, <2 x float> %splat.splat.i) #7
  %77 = tail call fast <2 x float> @air.mix.v2f32(<2 x float> %17, <2 x float> %23, <2 x float> %splat.splat.i) #7
  %splat.splat5.i = shufflevector <2 x float> %uv, <2 x float> undef, <2 x i32> <i32 1, i32 1>
  %78 = tail call fast <2 x float> @air.mix.v2f32(<2 x float> %76, <2 x float> %77, <2 x float> %splat.splat5.i) #7
  %79 = tail call fast float @air.convert.f.f32.u.i32(i32 %sub) #7
  %splat.splatinsert7.i = insertelement <2 x float> poison, float %79, i64 0
  %splat.splat8.i = shufflevector <2 x float> %splat.splatinsert7.i, <2 x float> poison, <2 x i32> zeroinitializer
  %mul.i = fmul fast <2 x float> %splat.splat8.i, <float 0.000000e+00, float 0xBFC99999A0000000>
  %add.i = fadd fast <2 x float> %mul.i, %78
  %vecinit.i = shufflevector <2 x float> %add.i, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
  %vecinit10.i = shufflevector <4 x float> %vecinit.i, <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  %splat.splat12.i = shufflevector <2 x float> %uv, <2 x float> undef, <4 x i32> zeroinitializer
  %80 = tail call fast <4 x float> @air.mix.v4f32(<4 x float> %35, <4 x float> %47, <4 x float> %splat.splat12.i) #7
  %81 = tail call fast <4 x float> @air.mix.v4f32(<4 x float> %59, <4 x float> %71, <4 x float> %splat.splat12.i) #7
  %splat.splat18.i = shufflevector <2 x float> %uv, <2 x float> undef, <4 x i32> <i32 1, i32 1, i32 1, i32 1>
  %82 = tail call fast <4 x float> @air.mix.v4f32(<4 x float> %80, <4 x float> %81, <4 x float> %splat.splat18.i) #7
  %mul20.i = fmul fast <4 x float> %82, %74
  %83 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %vecinit10.i, 0
  %84 = insertvalue <{ <4 x float>, <4 x float> }> %83, <4 x float> %mul20.i, 1
  ret <{ <4 x float>, <4 x float> }> %84
}

define <{ <4 x float>, <4 x float> }> @sys_tes(<3 x float> noundef %t, i32 noundef %pid, i32 noundef %iid, i32 noundef %base, i16 noundef %amp) local_unnamed_addr #4 {
entry:
  %0 = shufflevector <3 x float> %t, <3 x float> poison, <2 x i32> <i32 0, i32 1>
  %1 = tail call fast float @air.convert.f.f32.u.i32(i32 %pid) #7
  %vecinit = insertelement <2 x float> undef, float %1, i64 0
  %2 = tail call fast float @air.convert.f.f32.u.i16(i16 %amp) #7
  %vecinit1 = insertelement <2 x float> %vecinit, float %2, i64 1
  %add = fadd fast <2 x float> %vecinit1, %0
  %vecinit2 = shufflevector <2 x float> %add, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
  %vecinit4 = shufflevector <4 x float> %vecinit2, <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  %3 = tail call fast float @air.convert.f.f32.u.i32(i32 %iid) #7
  %4 = tail call fast float @air.convert.f.f32.u.i32(i32 %base) #7
  %5 = insertelement <4 x float> <float poison, float poison, float poison, float 1.000000e+00>, float %3, i64 0
  %6 = insertelement <4 x float> %5, float %4, i64 1
  %vecinit8 = insertelement <4 x float> %6, float %1, i64 2
  %7 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %vecinit4, 0
  %8 = insertvalue <{ <4 x float>, <4 x float> }> %7, <4 x float> %vecinit8, 1
  ret <{ <4 x float>, <4 x float> }> %8
}

declare float @air.convert.f.f32.u.i16(i16) local_unnamed_addr #2

define <4 x float> @fs(<4 x float> %in.0, <4 x float> returned %in.1) local_unnamed_addr #5 {
entry:
  ret <4 x float> %in.1
}

attributes #0 = { convergent mustprogress nofree nounwind willreturn memory(read) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { convergent mustprogress nofree nounwind willreturn memory(read) }
attributes #2 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #3 = { mustprogress nofree nosync nounwind willreturn memory(argmem: read) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #4 = { mustprogress nofree nosync nounwind willreturn memory(none) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #5 = { mustprogress nofree norecurse nosync nounwind willreturn memory(none) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #6 = { convergent nounwind willreturn memory(read) }
attributes #7 = { nounwind willreturn memory(none) }

!llvm.ident = !{!0, !0, !0, !0, !0, !0}
!air.version = !{!1, !1, !1, !1, !1, !1}
!air.language_version = !{!2, !2, !2, !2, !2, !2}
!air.compile_options = !{!3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5}
!air.vertex = !{!6, !19, !23, !33, !37}
!llvm.module.flags = !{!43, !44, !45, !46, !47, !48, !49, !50}
!air.fragment = !{!51}

!0 = !{!"Apple metal version 32023.886 (metalfe-32023.886.1)"}
!1 = !{i32 2, i32 8, i32 0}
!2 = !{!"Metal", i32 4, i32 0, i32 0}
!3 = !{!"air.compile.denorms_disable"}
!4 = !{!"air.compile.fast_math_enable"}
!5 = !{!"air.compile.framebuffer_fetch_enable"}
!6 = !{ptr @tri_in, !7, !10, !18}
!7 = !{!8, !9}
!8 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!9 = !{!"air.vertex_output", !"generated(3colDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
!10 = !{!11, !15, !16, !17}
!11 = !{i32 0, !"air.patch_control_point_input", !12, !13, !14}
!12 = !{!"air.patch_control_point_function", ptr @_Z2CP.MTL_CONTROL_POINT_FN}
!13 = !{!"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float2", !"air.arg_name", !"p"}
!14 = !{!"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"c"}
!15 = !{i32 1, !"air.patch_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"tint"}
!16 = !{i32 2, !"air.position_in_patch", !"air.arg_type_name", !"float3", !"air.arg_name", !"t"}
!17 = !{i32 3, !"air.instance_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"iid"}
!18 = !{!"air.patch", !"triangle", !"air.patch_control_point", i32 3}
!19 = !{ptr @quad_in, !7, !20, !22}
!20 = !{!11, !15, !21, !17}
!21 = !{i32 2, !"air.position_in_patch", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!22 = !{!"air.patch", !"quad", !"air.patch_control_point", i32 4}
!23 = !{ptr @tri_ref, !7, !24, !32}
!24 = !{!25, !26, !27, !28, !30, !31}
!25 = !{i32 0, !"air.position_in_patch", !"air.arg_type_name", !"float3", !"air.arg_name", !"t"}
!26 = !{i32 1, !"air.patch_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"pid"}
!27 = !{i32 2, !"air.instance_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"iid"}
!28 = !{i32 3, !"air.buffer", !"air.location_index", i32 10, i32 1, !"air.read", !"air.address_space", i32 1, !"air.struct_type_info", !29, !"air.arg_type_size", i32 24, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"Raw", !"air.arg_name", !"v"}
!29 = !{i32 0, i32 8, i32 0, !"packed_float2", !"p", i32 8, i32 16, i32 0, !"packed_float4", !"c"}
!30 = !{i32 4, !"air.buffer", !"air.location_index", i32 11, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"tint"}
!31 = !{i32 5, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 12, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"uint2", !"air.arg_name", !"k"}
!32 = !{!"air.patch", !"triangle", !"air.patch_control_point", i32 0}
!33 = !{ptr @quad_ref, !7, !34, !36}
!34 = !{!35, !26, !27, !28, !30, !31}
!35 = !{i32 0, !"air.position_in_patch", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!36 = !{!"air.patch", !"quad", !"air.patch_control_point", i32 0}
!37 = !{ptr @sys_tes, !38, !40, !32}
!38 = !{!8, !39}
!39 = !{!"air.vertex_output", !"generated(3colDv4_f)", !"air.shared", !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
!40 = !{!25, !26, !27, !41, !42}
!41 = !{i32 3, !"air.base_instance", !"air.arg_type_name", !"uint", !"air.arg_name", !"base"}
!42 = !{i32 4, !"air.amplification_id", !"air.arg_type_name", !"ushort", !"air.arg_name", !"amp"}
!43 = !{i32 1, !"wchar_size", i32 4}
!44 = !{i32 7, !"frame-pointer", i32 2}
!45 = !{i32 7, !"air.max_device_buffers", i32 31}
!46 = !{i32 7, !"air.max_constant_buffers", i32 31}
!47 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!48 = !{i32 7, !"air.max_textures", i32 128}
!49 = !{i32 7, !"air.max_read_write_textures", i32 8}
!50 = !{i32 7, !"air.max_samplers", i32 16}
!51 = !{ptr @fs, !52, !54}
!52 = !{!53}
!53 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!54 = !{!55, !56}
!55 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos", !"air.arg_unused"}
!56 = !{i32 1, !"air.fragment_input", !"generated(3colDv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
!57 = !{!58}
!58 = distinct !{!58, !59, !"air-alias-scope-arg(3)"}
!59 = distinct !{!59, !"air-alias-scopes(tri_ref)"}
!60 = !{!61, !62}
!61 = distinct !{!61, !59, !"air-alias-scope-arg(4)"}
!62 = distinct !{!62, !59, !"air-alias-scope-arg(5)"}
!63 = !{!62}
!64 = !{!58, !61}
!65 = !{!66, !66, i64 0}
!66 = !{!"omnipotent char", !67, i64 0}
!67 = !{!"Simple C++ TBAA"}
!68 = !{!61}
!69 = !{!58, !62}
!70 = !{!71}
!71 = distinct !{!71, !72, !"air-alias-scope-arg(3)"}
!72 = distinct !{!72, !"air-alias-scopes(quad_ref)"}
!73 = !{!74, !75}
!74 = distinct !{!74, !72, !"air-alias-scope-arg(4)"}
!75 = distinct !{!75, !72, !"air-alias-scope-arg(5)"}
!76 = !{!75}
!77 = !{!71, !74}
!78 = !{!74}
!79 = !{!71, !75}
