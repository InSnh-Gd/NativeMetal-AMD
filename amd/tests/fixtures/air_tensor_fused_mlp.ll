; SPDX-License-Identifier: BSD-2-Clause-Patent
; ModuleID = 'm.bc'
source_filename = "llvm-link"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

%"struct.mpp::tensor_ops::matmul2d_descriptor" = type { i32, i32, i32, i8, i8, i8, i32 }
%"struct.metal::array" = type { [2 x i32] }
%"struct.metal::tensor" = type { ptr addrspace(1) }
%"struct.metal::tensor.16" = type { %"struct.metal::__tensor_base.17", ptr addrspace(1) }
%"struct.metal::__tensor_base.17" = type { %"struct.metal::__tensor_offsets.18" }
%"struct.metal::__tensor_offsets.18" = type { %"struct.metal::array" }

@_ZZ18fused_mlp_backwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKhNS0_IU9MTLdevicefS3_S4_JEEEDv2_jjE6accBuf = internal addrspace(3) global [2048 x float] undef, align 4
@_ZZ18fused_mlp_backwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKhNS0_IU9MTLdevicefS3_S4_JEEEDv2_jjE5gTile = internal addrspace(3) global [2048 x bfloat] undef, align 2
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64ELb0ELb1EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 64, i32 64, i8 0, i8 1, i8 0, i32 0 }
@_ZZ17fused_mlp_forwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKfNS0_IU9MTLdevicefS3_S4_JEEEPU9MTLdevicehDv2_jjE4ping = internal addrspace(3) global [2048 x bfloat] undef, align 2
@_ZZ17fused_mlp_forwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKfNS0_IU9MTLdevicefS3_S4_JEEEPU9MTLdevicehDv2_jjE6accBuf = internal addrspace(3) global [2048 x float] undef, align 4
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 64, i32 64, i8 0, i8 0, i8 0, i32 0 }

; Function Attrs: convergent nounwind
define void @fused_mlp_backward(ptr addrspace(1) %dYIn.0, ptr addrspace(1) %w0.0, ptr addrspace(1) %w1.0, ptr addrspace(1) %w2.0, ptr addrspace(1) %w3.0, ptr addrspace(1) %w4.0, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %reluMask, ptr addrspace(1) %dXOut.0, <2 x i32> noundef %gid, i32 noundef %tid) local_unnamed_addr #0 {
entry:
  %idxs.i193 = alloca [2 x i32], align 4
  %desc.i191 = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %desc.i189 = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %desc.i187 = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %desc.i185 = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %idxs.i = alloca [2 x i32], align 4
  %ref.tmp.i177 = alloca %"struct.metal::array", align 4
  %ref.tmp6.i178 = alloca %"struct.metal::array", align 4
  %ref.tmp.i174 = alloca %"struct.metal::array", align 4
  %ref.tmp6.i = alloca %"struct.metal::array", align 4
  %w0 = alloca %"struct.metal::tensor", align 8
  %w1 = alloca %"struct.metal::tensor", align 8
  %w2 = alloca %"struct.metal::tensor", align 8
  %w3 = alloca %"struct.metal::tensor", align 8
  %w4 = alloca %"struct.metal::tensor", align 8
  %0 = tail call fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupDF16bNS_7extentsIiJLm64ELm32EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() #10
  %gT = alloca i8, i64 %0, align 8
  %1 = tail call fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupfNS_7extentsIiJLm64ELm32EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() #10
  %accT = alloca i8, i64 %1, align 8
  %_t2 = getelementptr inbounds %"struct.metal::tensor", ptr %w0, i64 0, i32 0
  store ptr addrspace(1) %w0.0, ptr %_t2, align 8, !tbaa !35
  %_t4 = getelementptr inbounds %"struct.metal::tensor", ptr %w1, i64 0, i32 0
  store ptr addrspace(1) %w1.0, ptr %_t4, align 8, !tbaa !35
  %_t6 = getelementptr inbounds %"struct.metal::tensor", ptr %w2, i64 0, i32 0
  store ptr addrspace(1) %w2.0, ptr %_t6, align 8, !tbaa !35
  %_t8 = getelementptr inbounds %"struct.metal::tensor", ptr %w3, i64 0, i32 0
  store ptr addrspace(1) %w3.0, ptr %_t8, align 8, !tbaa !35
  %_t10 = getelementptr inbounds %"struct.metal::tensor", ptr %w4, i64 0, i32 0
  store ptr addrspace(1) %w4.0, ptr %_t10, align 8, !tbaa !35
  %2 = extractelement <2 x i32> %gid, i64 1
  %mul = shl i32 %2, 5
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %gT)
  %3 = bitcast ptr %gT to ptr
  %4 = bitcast ptr %ref.tmp.i174 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4) #10
  %arrayinit.begin.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i174, i64 0, i32 0, i64 0
  store i32 64, ptr %arrayinit.begin.i, align 4, !tbaa !40
  %arrayinit.element.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i174, i64 0, i32 0, i64 1
  store i32 32, ptr %arrayinit.element.i, align 4, !tbaa !40
  %5 = bitcast ptr %ref.tmp6.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #10
  %arrayinit.begin8.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 0
  store i32 1, ptr %arrayinit.begin8.i, align 4, !tbaa !40
  %arrayinit.element10.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 1
  store i32 64, ptr %arrayinit.element10.i, align 4, !tbaa !40
  call void @air.init_strided_private_tensor.i32.local(ptr nonnull writeonly captures(none) %3, i16 2, ptr addrspace(3) readnone @_ZZ18fused_mlp_backwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKhNS0_IU9MTLdevicefS3_S4_JEEEDv2_jjE5gTile, ptr nonnull readonly captures(none) %4, ptr nonnull readonly captures(none) %5, i8 2) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4) #10
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %accT)
  %6 = bitcast ptr %accT to ptr
  %7 = bitcast ptr %ref.tmp.i177 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #10
  %arrayinit.begin.i179 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i177, i64 0, i32 0, i64 0
  store i32 64, ptr %arrayinit.begin.i179, align 4, !tbaa !40
  %arrayinit.element.i180 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i177, i64 0, i32 0, i64 1
  store i32 32, ptr %arrayinit.element.i180, align 4, !tbaa !40
  %8 = bitcast ptr %ref.tmp6.i178 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %8) #10
  %arrayinit.begin8.i181 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i178, i64 0, i32 0, i64 0
  store i32 1, ptr %arrayinit.begin8.i181, align 4, !tbaa !40
  %arrayinit.element10.i183 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i178, i64 0, i32 0, i64 1
  store i32 64, ptr %arrayinit.element10.i183, align 4, !tbaa !40
  call void @air.init_strided_private_tensor.i32.local(ptr nonnull writeonly captures(none) %6, i16 2, ptr addrspace(3) readnone @_ZZ18fused_mlp_backwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKhNS0_IU9MTLdevicefS3_S4_JEEEDv2_jjE6accBuf, ptr nonnull readonly captures(none) %7, ptr nonnull readonly captures(none) %8, i8 0) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #10
  %9 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %dXOut.0, i16 2, i16 1) #11, !alias.scope !42, !noalias !45
  %cmp221 = icmp ult i32 %tid, 2048
  br i1 %cmp221, label %for.body.lr.ph, label %entry.for.cond.cleanup_crit_edge

entry.for.cond.cleanup_crit_edge:                 ; preds = %entry
  %.pre230 = and i32 %tid, 63
  br label %for.cond.cleanup

for.body.lr.ph:                                   ; preds = %entry
  %10 = bitcast ptr %idxs.i to ptr
  %11 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  %12 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  %13 = and i32 %tid, 63
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry.for.cond.cleanup_crit_edge
  %.pre-phi231 = phi i32 [ %.pre230, %entry.for.cond.cleanup_crit_edge ], [ %13, %for.body ]
  tail call void @air.wg.barrier(i32 2, i32 1) #12
  %14 = bitcast ptr %desc.i189 to ptr
  %15 = bitcast ptr %w1 to ptr
  %16 = bitcast ptr %desc.i187 to ptr
  %17 = bitcast ptr %w2 to ptr
  %18 = bitcast ptr %desc.i185 to ptr
  %19 = bitcast ptr %w3 to ptr
  %20 = bitcast ptr %desc.i to ptr
  %21 = bitcast ptr %w4 to ptr
  %22 = bitcast ptr %desc.i191 to ptr
  %23 = bitcast ptr %w0 to ptr
  %24 = bitcast ptr %idxs.i193 to ptr
  %25 = getelementptr inbounds [2 x i32], ptr %idxs.i193, i64 0, i64 0
  %26 = getelementptr inbounds [2 x i32], ptr %idxs.i193, i64 0, i64 1
  br label %for.cond21.preheader

for.body:                                         ; preds = %for.body, %for.body.lr.ph
  %idx.0222 = phi i32 [ %tid, %for.body.lr.ph ], [ %add15, %for.body ]
  %div173 = lshr i32 %idx.0222, 6
  %add = add i32 %div173, %mul
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %10)
  store i32 %13, ptr %11, align 4, !tbaa !40
  store i32 %add, ptr %12, align 4, !tbaa !40
  %27 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %dYIn.0, i16 2, ptr nonnull readonly captures(none) %10, i8 2) #11
  %28 = bitcast ptr addrspace(1) %27 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %10)
  %29 = load bfloat, ptr addrspace(1) %28, align 2, !tbaa !53
  %idxprom = zext i32 %idx.0222 to i64
  %arrayidx = getelementptr inbounds [2048 x bfloat], ptr addrspace(3) @_ZZ18fused_mlp_backwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKhNS0_IU9MTLdevicefS3_S4_JEEEDv2_jjE5gTile, i64 0, i64 %idxprom
  store bfloat %29, ptr addrspace(3) %arrayidx, align 2, !tbaa !53
  %add15 = add nuw nsw i32 %idx.0222, 128
  %cmp = icmp ult i32 %idx.0222, 1920
  br i1 %cmp, label %for.body, label %for.cond.cleanup, !llvm.loop !55

for.cond21.preheader:                             ; preds = %for.cond.cleanup59, %for.cond.cleanup
  %l.0228 = phi i32 [ 4, %for.cond.cleanup ], [ %dec, %for.cond.cleanup59 ]
  br i1 %cmp221, label %for.body24.lr.ph, label %for.cond.cleanup23

for.body24.lr.ph:                                 ; preds = %for.cond21.preheader
  %mul29 = mul i32 %l.0228, %9
  %add30 = add i32 %mul29, %mul
  %add31232 = shl i32 %add30, 6
  br label %for.body24

for.cond.cleanup18:                               ; preds = %for.cond.cleanup59
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %accT) #10
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %gT) #10
  ret void

for.cond.cleanup23:                               ; preds = %if.end, %for.cond21.preheader
  call void @air.wg.barrier(i32 2, i32 1) #12
  switch i32 %l.0228, label %if.else51 [
    i32 4, label %if.then42
    i32 3, label %if.then44
    i32 2, label %if.then47
    i32 1, label %if.then50
  ]

for.body24:                                       ; preds = %if.end, %for.body24.lr.ph
  %idx20.0224 = phi i32 [ %tid, %for.body24.lr.ph ], [ %add39, %if.end ]
  %div26172233 = add i32 %idx20.0224, %add31232
  %mul32 = and i32 %div26172233, -64
  %add33 = or i32 %mul32, %.pre-phi231
  %idxprom34 = zext i32 %add33 to i64
  %arrayidx35 = getelementptr inbounds i8, ptr addrspace(1) %reluMask, i64 %idxprom34
  %30 = load i8, ptr addrspace(1) %arrayidx35, align 1, !tbaa !57, !alias.scope !58, !noalias !59
  %tobool.not = icmp eq i8 %30, 0
  br i1 %tobool.not, label %if.then, label %if.end

if.then:                                          ; preds = %for.body24
  %idxprom36 = zext i32 %idx20.0224 to i64
  %arrayidx37 = getelementptr inbounds [2048 x bfloat], ptr addrspace(3) @_ZZ18fused_mlp_backwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKhNS0_IU9MTLdevicefS3_S4_JEEEDv2_jjE5gTile, i64 0, i64 %idxprom36
  store bfloat 0xR0000, ptr addrspace(3) %arrayidx37, align 2, !tbaa !53
  br label %if.end

if.end:                                           ; preds = %if.then, %for.body24
  %add39 = add nuw nsw i32 %idx20.0224, 128
  %cmp22 = icmp ult i32 %idx20.0224, 1920
  br i1 %cmp22, label %for.body24, label %for.cond.cleanup23, !llvm.loop !60

if.then42:                                        ; preds = %for.cond.cleanup23
  %31 = tail call i32 @air.get_simdgroup_size.i32() #13
  %mul.i.i.i = shl i32 %31, 2
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %20) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %20, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64ELb0ELb1EEE, i64 20, i1 false) #10, !tbaa.struct !61
  call void @__tensorops_impl_matmul2d_op_run_tg_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %gT, i32 noundef 2, ptr noundef nonnull %21, i32 noundef 0, ptr noundef nonnull %accT, i32 noundef 2, i32 noundef %mul.i.i.i) #14
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %20) #10
  br label %if.end55

if.then44:                                        ; preds = %for.cond.cleanup23
  %32 = tail call i32 @air.get_simdgroup_size.i32() #13
  %mul.i.i.i186 = shl i32 %32, 2
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %18) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %18, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64ELb0ELb1EEE, i64 20, i1 false) #10, !tbaa.struct !61
  call void @__tensorops_impl_matmul2d_op_run_tg_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i185, ptr noundef nonnull %gT, i32 noundef 2, ptr noundef nonnull %19, i32 noundef 0, ptr noundef nonnull %accT, i32 noundef 2, i32 noundef %mul.i.i.i186) #14
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %18) #10
  br label %if.end55

if.then47:                                        ; preds = %for.cond.cleanup23
  %33 = tail call i32 @air.get_simdgroup_size.i32() #13
  %mul.i.i.i188 = shl i32 %33, 2
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %16) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %16, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64ELb0ELb1EEE, i64 20, i1 false) #10, !tbaa.struct !61
  call void @__tensorops_impl_matmul2d_op_run_tg_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i187, ptr noundef nonnull %gT, i32 noundef 2, ptr noundef nonnull %17, i32 noundef 0, ptr noundef nonnull %accT, i32 noundef 2, i32 noundef %mul.i.i.i188) #14
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %16) #10
  br label %if.end55

if.then50:                                        ; preds = %for.cond.cleanup23
  %34 = tail call i32 @air.get_simdgroup_size.i32() #13
  %mul.i.i.i190 = shl i32 %34, 2
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %14) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %14, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64ELb0ELb1EEE, i64 20, i1 false) #10, !tbaa.struct !61
  call void @__tensorops_impl_matmul2d_op_run_tg_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i189, ptr noundef nonnull %gT, i32 noundef 2, ptr noundef nonnull %15, i32 noundef 0, ptr noundef nonnull %accT, i32 noundef 2, i32 noundef %mul.i.i.i190) #14
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %14) #10
  br label %if.end55

if.else51:                                        ; preds = %for.cond.cleanup23
  %35 = tail call i32 @air.get_simdgroup_size.i32() #13
  %mul.i.i.i192 = shl i32 %35, 2
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %22) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %22, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64ELb0ELb1EEE, i64 20, i1 false) #10, !tbaa.struct !61
  call void @__tensorops_impl_matmul2d_op_run_tg_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i191, ptr noundef nonnull %gT, i32 noundef 2, ptr noundef nonnull %23, i32 noundef 0, ptr noundef nonnull %accT, i32 noundef 2, i32 noundef %mul.i.i.i192) #14
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %22) #10
  br label %if.end55

if.end55:                                         ; preds = %if.else51, %if.then50, %if.then47, %if.then44, %if.then42
  call void @air.wg.barrier(i32 2, i32 1) #12
  br i1 %cmp221, label %for.body60.lr.ph, label %for.cond.cleanup59

for.body60.lr.ph:                                 ; preds = %if.end55
  %cmp65.not = icmp eq i32 %l.0228, 0
  br label %for.body60

for.cond.cleanup59:                               ; preds = %if.end76, %if.end55
  call void @air.wg.barrier(i32 2, i32 1) #12
  %dec = add nsw i32 %l.0228, -1
  %cmp17.not = icmp eq i32 %l.0228, 0
  br i1 %cmp17.not, label %for.cond.cleanup18, label %for.cond21.preheader, !llvm.loop !66

for.body60:                                       ; preds = %if.end76, %for.body60.lr.ph
  %idx56.0226 = phi i32 [ %tid, %for.body60.lr.ph ], [ %add78, %if.end76 ]
  br i1 %cmp65.not, label %if.else71, label %if.then66

if.then66:                                        ; preds = %for.body60
  %idxprom67 = zext i32 %idx56.0226 to i64
  %arrayidx68 = getelementptr inbounds [2048 x float], ptr addrspace(3) @_ZZ18fused_mlp_backwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKhNS0_IU9MTLdevicefS3_S4_JEEEDv2_jjE6accBuf, i64 0, i64 %idxprom67
  %36 = load float, ptr addrspace(3) %arrayidx68, align 4, !tbaa !67
  %conv = fptrunc float %36 to bfloat
  %arrayidx70 = getelementptr inbounds [2048 x bfloat], ptr addrspace(3) @_ZZ18fused_mlp_backwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKhNS0_IU9MTLdevicefS3_S4_JEEEDv2_jjE5gTile, i64 0, i64 %idxprom67
  store bfloat %conv, ptr addrspace(3) %arrayidx70, align 2, !tbaa !53
  br label %if.end76

if.else71:                                        ; preds = %for.body60
  %div62171 = lshr i32 %idx56.0226, 6
  %idxprom72 = zext i32 %idx56.0226 to i64
  %arrayidx73 = getelementptr inbounds [2048 x float], ptr addrspace(3) @_ZZ18fused_mlp_backwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKhNS0_IU9MTLdevicefS3_S4_JEEEDv2_jjE6accBuf, i64 0, i64 %idxprom72
  %37 = load float, ptr addrspace(3) %arrayidx73, align 4, !tbaa !67
  %add74 = add i32 %div62171, %mul
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %24)
  store i32 %.pre-phi231, ptr %25, align 4, !tbaa !40
  store i32 %add74, ptr %26, align 4, !tbaa !40
  %38 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %dXOut.0, i16 2, ptr nonnull readonly captures(none) %24, i8 0) #11
  %39 = bitcast ptr addrspace(1) %38 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %24)
  store float %37, ptr addrspace(1) %39, align 4, !tbaa !67
  br label %if.end76

if.end76:                                         ; preds = %if.else71, %if.then66
  %add78 = add nuw nsw i32 %idx56.0226, 128
  %cmp58 = icmp ult i32 %idx56.0226, 1920
  br i1 %cmp58, label %for.body60, label %for.cond.cleanup59, !llvm.loop !69
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupDF16bNS_7extentsIiJLm64ELm32EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm64ELm32EEEEvE4rankEv() #15
  %conv = trunc i64 %call to i16
  %0 = tail call i16 @air.get_descriptor_size_tensor(i16 %conv, i16 4) #13
  %conv1 = zext i16 %0 to i64
  ret i64 %conv1
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupfNS_7extentsIiJLm64ELm32EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm64ELm32EEEEvE4rankEv() #15
  %conv = trunc i64 %call to i16
  %0 = tail call i16 @air.get_descriptor_size_tensor(i16 %conv, i16 4) #13
  %conv1 = zext i16 %0 to i64
  ret i64 %conv1
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr captures(none)) #2

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare void @air.init_strided_private_tensor.i32.local(ptr writeonly captures(none), i16, ptr addrspace(3) readnone, ptr readonly captures(none), ptr readonly captures(none), i8) local_unnamed_addr #3

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr captures(none)) #2

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none), i16, i16) local_unnamed_addr #3

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #4

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), i8) local_unnamed_addr #3

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare i32 @air.get_simdgroup_size.i32() local_unnamed_addr #5

; Function Attrs: nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #6

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_tg_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"

; Function Attrs: mustprogress nounwind
define internal fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm64ELm32EEEEvE4rankEv() unnamed_addr #8 align 2 {
entry:
  ret i64 2
}

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare i16 @air.get_descriptor_size_tensor(i16, i16) local_unnamed_addr #5

; Function Attrs: convergent nounwind
define void @fused_mlp_forward(ptr addrspace(1) %xIn.0, ptr addrspace(1) %w0.0, ptr addrspace(1) %w1.0, ptr addrspace(1) %w2.0, ptr addrspace(1) %w3.0, ptr addrspace(1) %w4.0, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %biases, ptr addrspace(1) %yOut.0, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %reluMask, <2 x i32> noundef %gid, i32 noundef %tid) local_unnamed_addr #0 {
entry:
  %idxs.i = alloca [2 x i32], align 4
  %desc.i159 = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %desc.i157 = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %desc.i155 = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %desc.i153 = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %ref.tmp.i145 = alloca %"struct.metal::array", align 4
  %ref.tmp6.i146 = alloca %"struct.metal::array", align 4
  %ref.tmp.i142 = alloca %"struct.metal::array", align 4
  %ref.tmp6.i = alloca %"struct.metal::array", align 4
  %w0 = alloca %"struct.metal::tensor", align 8
  %w1 = alloca %"struct.metal::tensor", align 8
  %w2 = alloca %"struct.metal::tensor", align 8
  %w3 = alloca %"struct.metal::tensor", align 8
  %w4 = alloca %"struct.metal::tensor", align 8
  %0 = tail call fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupDF16bNS_7extentsIiJLm64ELm32EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS.1() #10
  %pingT = alloca i8, i64 %0, align 8
  %1 = tail call fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupfNS_7extentsIiJLm64ELm32EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS.2() #10
  %accT = alloca i8, i64 %1, align 8
  %xs = alloca %"struct.metal::tensor.16", align 8
  %_t2 = getelementptr inbounds %"struct.metal::tensor", ptr %w0, i64 0, i32 0
  store ptr addrspace(1) %w0.0, ptr %_t2, align 8, !tbaa !35
  %_t4 = getelementptr inbounds %"struct.metal::tensor", ptr %w1, i64 0, i32 0
  store ptr addrspace(1) %w1.0, ptr %_t4, align 8, !tbaa !35
  %_t6 = getelementptr inbounds %"struct.metal::tensor", ptr %w2, i64 0, i32 0
  store ptr addrspace(1) %w2.0, ptr %_t6, align 8, !tbaa !35
  %_t8 = getelementptr inbounds %"struct.metal::tensor", ptr %w3, i64 0, i32 0
  store ptr addrspace(1) %w3.0, ptr %_t8, align 8, !tbaa !35
  %_t10 = getelementptr inbounds %"struct.metal::tensor", ptr %w4, i64 0, i32 0
  store ptr addrspace(1) %w4.0, ptr %_t10, align 8, !tbaa !35
  %2 = extractelement <2 x i32> %gid, i64 1
  %mul = shl i32 %2, 5
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %pingT)
  %3 = bitcast ptr %pingT to ptr
  %4 = bitcast ptr %ref.tmp.i142 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4) #10
  %arrayinit.begin.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i142, i64 0, i32 0, i64 0
  store i32 64, ptr %arrayinit.begin.i, align 4, !tbaa !40
  %arrayinit.element.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i142, i64 0, i32 0, i64 1
  store i32 32, ptr %arrayinit.element.i, align 4, !tbaa !40
  %5 = bitcast ptr %ref.tmp6.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #10
  %arrayinit.begin8.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 0
  store i32 1, ptr %arrayinit.begin8.i, align 4, !tbaa !40
  %arrayinit.element10.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 1
  store i32 64, ptr %arrayinit.element10.i, align 4, !tbaa !40
  call void @air.init_strided_private_tensor.i32.local(ptr nonnull writeonly captures(none) %3, i16 2, ptr addrspace(3) readnone @_ZZ17fused_mlp_forwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKfNS0_IU9MTLdevicefS3_S4_JEEEPU9MTLdevicehDv2_jjE4ping, ptr nonnull readonly captures(none) %4, ptr nonnull readonly captures(none) %5, i8 2) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4) #10
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %accT)
  %6 = bitcast ptr %accT to ptr
  %7 = bitcast ptr %ref.tmp.i145 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #10
  %arrayinit.begin.i147 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i145, i64 0, i32 0, i64 0
  store i32 64, ptr %arrayinit.begin.i147, align 4, !tbaa !40
  %arrayinit.element.i148 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i145, i64 0, i32 0, i64 1
  store i32 32, ptr %arrayinit.element.i148, align 4, !tbaa !40
  %8 = bitcast ptr %ref.tmp6.i146 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %8) #10
  %arrayinit.begin8.i149 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i146, i64 0, i32 0, i64 0
  store i32 1, ptr %arrayinit.begin8.i149, align 4, !tbaa !40
  %arrayinit.element10.i151 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i146, i64 0, i32 0, i64 1
  store i32 64, ptr %arrayinit.element10.i151, align 4, !tbaa !40
  call void @air.init_strided_private_tensor.i32.local(ptr nonnull writeonly captures(none) %6, i16 2, ptr addrspace(3) readnone @_ZZ17fused_mlp_forwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKfNS0_IU9MTLdevicefS3_S4_JEEEPU9MTLdevicehDv2_jjE6accBuf, ptr nonnull readonly captures(none) %7, ptr nonnull readonly captures(none) %8, i8 0) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #10
  %9 = bitcast ptr %desc.i157 to ptr
  %10 = bitcast ptr %w3 to ptr
  %11 = bitcast ptr %desc.i155 to ptr
  %12 = bitcast ptr %w2 to ptr
  %13 = bitcast ptr %desc.i153 to ptr
  %14 = bitcast ptr %w1 to ptr
  %15 = bitcast ptr %xs to ptr
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.16", ptr %xs, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.16", ptr %xs, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  %16 = getelementptr inbounds %"struct.metal::tensor.16", ptr %xs, i64 0, i32 1
  %17 = bitcast ptr %desc.i to ptr
  %18 = bitcast ptr %w0 to ptr
  %19 = bitcast ptr %desc.i159 to ptr
  %20 = bitcast ptr %w4 to ptr
  %cmp28190 = icmp ult i32 %tid, 2048
  %21 = bitcast ptr %idxs.i to ptr
  %22 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  %23 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  %24 = and i32 %tid, 63
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.cond.cleanup29
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %accT) #10
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %pingT) #10
  ret void

for.body:                                         ; preds = %for.cond.cleanup29, %entry
  %l.0192 = phi i32 [ 0, %entry ], [ %inc.pre-phi, %for.cond.cleanup29 ]
  switch i32 %l.0192, label %if.else23 [
    i32 0, label %if.then
    i32 1, label %if.then16
    i32 2, label %if.then19
    i32 3, label %if.then22
  ]

if.then:                                          ; preds = %for.body
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %15) #10
  store i32 0, ptr %.fca.0.0.0.0.gep, align 8
  store i32 %mul, ptr %.fca.0.0.0.1.gep, align 4
  store ptr addrspace(1) %xIn.0, ptr %16, align 8
  %25 = tail call i32 @air.get_simdgroup_size.i32() #13
  %mul.i.i.i = shl i32 %25, 2
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %17) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %17, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64EEE, i64 20, i1 false) #10, !tbaa.struct !61
  call void @__tensorops_impl_matmul2d_op_run_dv_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %15, i32 noundef 1, ptr noundef nonnull %18, i32 noundef 0, ptr noundef nonnull %accT, i32 noundef 2, i32 noundef %mul.i.i.i) #14
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %17) #10
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %15) #10
  br label %if.end26

if.then16:                                        ; preds = %for.body
  %26 = tail call i32 @air.get_simdgroup_size.i32() #13
  %mul.i.i.i154 = shl i32 %26, 2
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %13) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %13, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64EEE, i64 20, i1 false) #10, !tbaa.struct !61
  call void @__tensorops_impl_matmul2d_op_run_tg_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i153, ptr noundef nonnull %pingT, i32 noundef 2, ptr noundef nonnull %14, i32 noundef 0, ptr noundef nonnull %accT, i32 noundef 2, i32 noundef %mul.i.i.i154) #14
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %13) #10
  br label %if.end26

if.then19:                                        ; preds = %for.body
  %27 = tail call i32 @air.get_simdgroup_size.i32() #13
  %mul.i.i.i156 = shl i32 %27, 2
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %11) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %11, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64EEE, i64 20, i1 false) #10, !tbaa.struct !61
  call void @__tensorops_impl_matmul2d_op_run_tg_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i155, ptr noundef nonnull %pingT, i32 noundef 2, ptr noundef nonnull %12, i32 noundef 0, ptr noundef nonnull %accT, i32 noundef 2, i32 noundef %mul.i.i.i156) #14
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %11) #10
  br label %if.end26

if.then22:                                        ; preds = %for.body
  %28 = tail call i32 @air.get_simdgroup_size.i32() #13
  %mul.i.i.i158 = shl i32 %28, 2
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64EEE, i64 20, i1 false) #10, !tbaa.struct !61
  call void @__tensorops_impl_matmul2d_op_run_tg_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i157, ptr noundef nonnull %pingT, i32 noundef 2, ptr noundef nonnull %10, i32 noundef 0, ptr noundef nonnull %accT, i32 noundef 2, i32 noundef %mul.i.i.i158) #14
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #10
  br label %if.end26

if.else23:                                        ; preds = %for.body
  %29 = tail call i32 @air.get_simdgroup_size.i32() #13
  %mul.i.i.i160 = shl i32 %29, 2
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %19) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %19, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi64ELi64EEE, i64 20, i1 false) #10, !tbaa.struct !61
  call void @__tensorops_impl_matmul2d_op_run_tg_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i159, ptr noundef nonnull %pingT, i32 noundef 2, ptr noundef nonnull %20, i32 noundef 0, ptr noundef nonnull %accT, i32 noundef 2, i32 noundef %mul.i.i.i160) #14
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %19) #10
  br label %if.end26

if.end26:                                         ; preds = %if.else23, %if.then22, %if.then19, %if.then16, %if.then
  call void @air.wg.barrier(i32 2, i32 1) #12
  br i1 %cmp28190, label %for.body30.lr.ph, label %for.cond.cleanup29

for.body30.lr.ph:                                 ; preds = %if.end26
  %mul31 = shl i32 %l.0192, 6
  %cmp46 = icmp ult i32 %l.0192, 4
  %add = or i32 %mul31, %24
  %idxprom32 = zext i32 %add to i64
  %arrayidx33 = getelementptr inbounds float, ptr addrspace(1) %biases, i64 %idxprom32
  br label %for.body30

for.cond.cleanup29:                               ; preds = %if.end54, %if.end26
  %inc.pre-phi = add nuw nsw i32 %l.0192, 1
  call void @air.wg.barrier(i32 2, i32 1) #12
  %exitcond.not = icmp eq i32 %inc.pre-phi, 5
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !70

for.body30:                                       ; preds = %if.end54, %for.body30.lr.ph
  %idx.0191 = phi i32 [ %tid, %for.body30.lr.ph ], [ %add55, %if.end54 ]
  %div141 = lshr i32 %idx.0191, 6
  %idxprom = zext i32 %idx.0191 to i64
  %arrayidx = getelementptr inbounds [2048 x float], ptr addrspace(3) @_ZZ17fused_mlp_forwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKfNS0_IU9MTLdevicefS3_S4_JEEEPU9MTLdevicehDv2_jjE6accBuf, i64 0, i64 %idxprom
  %30 = load float, ptr addrspace(3) %arrayidx, align 4, !tbaa !67
  %31 = load float, ptr addrspace(1) %arrayidx33, align 4, !tbaa !67, !alias.scope !71, !noalias !74
  %add34 = fadd fast float %31, %30
  %cmp35 = fcmp fast ogt float %add34, 0.000000e+00
  %conv = zext i1 %cmp35 to i8
  %32 = call fast float @llvm.maxnum.f32(float %add34, float 0.000000e+00)
  %33 = call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %yOut.0, i16 2, i16 1) #11, !alias.scope !83, !noalias !84
  %mul38 = mul i32 %33, %l.0192
  %add39 = add i32 %div141, %mul
  %add40 = add i32 %mul38, %add39
  %mul41 = shl i32 %add40, 6
  %add42 = or i32 %mul41, %24
  %idxprom43 = zext i32 %add42 to i64
  %arrayidx44 = getelementptr inbounds i8, ptr addrspace(1) %reluMask, i64 %idxprom43
  store i8 %conv, ptr addrspace(1) %arrayidx44, align 1, !tbaa !57, !alias.scope !85, !noalias !86
  br i1 %cmp46, label %if.then47, label %if.else51

if.then47:                                        ; preds = %for.body30
  %conv48 = fptrunc float %32 to bfloat
  %arrayidx50 = getelementptr inbounds [2048 x bfloat], ptr addrspace(3) @_ZZ17fused_mlp_forwardN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEES5_S5_S5_S5_S5_PU9MTLdeviceKfNS0_IU9MTLdevicefS3_S4_JEEEPU9MTLdevicehDv2_jjE4ping, i64 0, i64 %idxprom
  store bfloat %conv48, ptr addrspace(3) %arrayidx50, align 2, !tbaa !53
  br label %if.end54

if.else51:                                        ; preds = %for.body30
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %21)
  store i32 %24, ptr %22, align 4, !tbaa !40
  store i32 %add39, ptr %23, align 4, !tbaa !40
  %34 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %yOut.0, i16 2, ptr nonnull readonly captures(none) %21, i8 0) #11
  %35 = bitcast ptr addrspace(1) %34 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %21)
  store float %32, ptr addrspace(1) %35, align 4, !tbaa !67
  br label %if.end54

if.end54:                                         ; preds = %if.else51, %if.then47
  %add55 = add nuw nsw i32 %idx.0191, 128
  %cmp28 = icmp ult i32 %idx.0191, 1920
  br i1 %cmp28, label %for.body30, label %for.cond.cleanup29, !llvm.loop !87
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupDF16bNS_7extentsIiJLm64ELm32EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS.1() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm64ELm32EEEEvE4rankEv.3() #15
  %conv = trunc i64 %call to i16
  %0 = tail call i16 @air.get_descriptor_size_tensor(i16 %conv, i16 4) #13
  %conv1 = zext i16 %0 to i64
  ret i64 %conv1
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupfNS_7extentsIiJLm64ELm32EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS.2() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm64ELm32EEEEvE4rankEv.3() #15
  %conv = trunc i64 %call to i16
  %0 = tail call i16 @air.get_descriptor_size_tensor(i16 %conv, i16 4) #13
  %conv1 = zext i16 %0 to i64
  ret i64 %conv1
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_b16_dv_b16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.maxnum.f32(float, float) #9

; Function Attrs: mustprogress nounwind
define internal fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm64ELm32EEEEvE4rankEv.3() unnamed_addr #8 align 2 {
entry:
  ret i64 2
}

attributes #0 = { convergent nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { mustprogress nofree nosync speculatable willreturn memory(none) "deferred-static-alloca-size" }
attributes #2 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #3 = { mustprogress nounwind willreturn memory(argmem: readwrite) }
attributes #4 = { convergent mustprogress nounwind willreturn }
attributes #5 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #6 = { nocallback nofree nounwind willreturn memory(argmem: readwrite) }
attributes #7 = { convergent "approx-func-fp-math"="true" "frame-pointer"="all" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #8 = { mustprogress nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #9 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #10 = { nounwind }
attributes #11 = { nounwind willreturn memory(argmem: readwrite) }
attributes #12 = { convergent nounwind willreturn }
attributes #13 = { nounwind willreturn memory(none) }
attributes #14 = { convergent nobuiltin nounwind "no-builtins" }
attributes #15 = { nobuiltin "no-builtins" }

!llvm.ident = !{!0, !0}
!air.version = !{!1, !1}
!air.language_version = !{!2, !2}
!air.compile_options = !{!3, !4, !5, !3, !4, !5}
!air.kernel = !{!6, !19}
!llvm.module.flags = !{!27, !28, !29, !30, !31, !32, !33, !34}

!0 = !{!"Apple metal version 32023.886 (metalfe-32023.886.1)"}
!1 = !{i32 2, i32 8, i32 0}
!2 = !{!"Metal", i32 4, i32 0, i32 0}
!3 = !{!"air.compile.denorms_disable"}
!4 = !{!"air.compile.fast_math_enable"}
!5 = !{!"air.compile.framebuffer_fetch_enable"}
!6 = !{ptr @fused_mlp_backward, !7, !8}
!7 = !{}
!8 = !{!9, !10, !11, !12, !13, !14, !15, !16, !17, !18}
!9 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 2>>", !"air.arg_name", !"dYIn"}
!10 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 2>>", !"air.arg_name", !"w0"}
!11 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 2>>", !"air.arg_name", !"w1"}
!12 = !{i32 3, !"air.tensor", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 2>>", !"air.arg_name", !"w2"}
!13 = !{i32 4, !"air.tensor", !"air.location_index", i32 4, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 2>>", !"air.arg_name", !"w3"}
!14 = !{i32 5, !"air.tensor", !"air.location_index", i32 5, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 2>>", !"air.arg_name", !"w4"}
!15 = !{i32 6, !"air.buffer", !"air.location_index", i32 6, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"reluMask"}
!16 = !{i32 7, !"air.tensor", !"air.location_index", i32 7, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"dXOut"}
!17 = !{i32 8, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!18 = !{i32 9, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!19 = !{ptr @fused_mlp_forward, !7, !20}
!20 = !{!21, !10, !11, !12, !13, !14, !22, !23, !24, !25, !26}
!21 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 2>>", !"air.arg_name", !"xIn"}
!22 = !{i32 6, !"air.buffer", !"air.location_index", i32 6, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"biases"}
!23 = !{i32 7, !"air.tensor", !"air.location_index", i32 7, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"yOut"}
!24 = !{i32 8, !"air.buffer", !"air.location_index", i32 8, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"reluMask"}
!25 = !{i32 9, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!26 = !{i32 10, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!27 = !{i32 1, !"wchar_size", i32 4}
!28 = !{i32 7, !"frame-pointer", i32 2}
!29 = !{i32 7, !"air.max_device_buffers", i32 31}
!30 = !{i32 7, !"air.max_constant_buffers", i32 31}
!31 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!32 = !{i32 7, !"air.max_textures", i32 128}
!33 = !{i32 7, !"air.max_read_write_textures", i32 8}
!34 = !{i32 7, !"air.max_samplers", i32 16}
!35 = !{!36, !37, i64 0}
!36 = !{!"_ZTSN5metal6tensorIU9MTLdeviceDF16bNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEE", !37, i64 0}
!37 = !{!"__metal_tensor_t", !38, i64 0}
!38 = !{!"omnipotent char", !39, i64 0}
!39 = !{!"Simple C++ TBAA"}
!40 = !{!41, !41, i64 0}
!41 = !{!"int", !38, i64 0}
!42 = !{!43}
!43 = distinct !{!43, !44, !"air-alias-scope-arg(7)"}
!44 = distinct !{!44, !"air-alias-scopes(fused_mlp_backward)"}
!45 = !{!46, !47, !48, !49, !50, !51, !52}
!46 = distinct !{!46, !44, !"air-alias-scope-arg(0)"}
!47 = distinct !{!47, !44, !"air-alias-scope-arg(1)"}
!48 = distinct !{!48, !44, !"air-alias-scope-arg(2)"}
!49 = distinct !{!49, !44, !"air-alias-scope-arg(3)"}
!50 = distinct !{!50, !44, !"air-alias-scope-arg(4)"}
!51 = distinct !{!51, !44, !"air-alias-scope-arg(5)"}
!52 = distinct !{!52, !44, !"air-alias-scope-arg(6)"}
!53 = !{!54, !54, i64 0}
!54 = !{!"bfloat", !38, i64 0}
!55 = distinct !{!55, !56}
!56 = !{!"llvm.loop.mustprogress"}
!57 = !{!38, !38, i64 0}
!58 = !{!52}
!59 = !{!46, !47, !48, !49, !50, !51, !43}
!60 = distinct !{!60, !56}
!61 = !{i64 0, i64 4, !40, i64 4, i64 4, !40, i64 8, i64 4, !40, i64 12, i64 1, !62, i64 13, i64 1, !62, i64 14, i64 1, !62, i64 16, i64 4, !64}
!62 = !{!63, !63, i64 0}
!63 = !{!"bool", !38, i64 0}
!64 = !{!65, !65, i64 0}
!65 = !{!"_ZTSN3mpp10tensor_ops19matmul2d_descriptor4modeE", !38, i64 0}
!66 = distinct !{!66, !56}
!67 = !{!68, !68, i64 0}
!68 = !{!"float", !38, i64 0}
!69 = distinct !{!69, !56}
!70 = distinct !{!70, !56}
!71 = !{!72}
!72 = distinct !{!72, !73, !"air-alias-scope-arg(6)"}
!73 = distinct !{!73, !"air-alias-scopes(fused_mlp_forward)"}
!74 = !{!75, !76, !77, !78, !79, !80, !81, !82}
!75 = distinct !{!75, !73, !"air-alias-scope-arg(0)"}
!76 = distinct !{!76, !73, !"air-alias-scope-arg(1)"}
!77 = distinct !{!77, !73, !"air-alias-scope-arg(2)"}
!78 = distinct !{!78, !73, !"air-alias-scope-arg(3)"}
!79 = distinct !{!79, !73, !"air-alias-scope-arg(4)"}
!80 = distinct !{!80, !73, !"air-alias-scope-arg(5)"}
!81 = distinct !{!81, !73, !"air-alias-scope-arg(7)"}
!82 = distinct !{!82, !73, !"air-alias-scope-arg(8)"}
!83 = !{!81}
!84 = !{!75, !76, !77, !78, !79, !80, !72, !82}
!85 = !{!82}
!86 = !{!75, !76, !77, !78, !79, !80, !72, !81}
!87 = distinct !{!87, !56}
