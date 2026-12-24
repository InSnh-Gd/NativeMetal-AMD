; SPDX-License-Identifier: BSD-2-Clause-Patent
; ModuleID = 'l.bc'
source_filename = "llvm-link"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

%"struct.mpp::tensor_ops::matmul2d_descriptor" = type { i32, i32, i32, i8, i8, i8, i32 }
%"struct.metal::tensor.0" = type { ptr addrspace(1) }
%"class.metal::cooperative_tensor.101" = type {}
%"struct.metal::array" = type { [2 x i32] }
%"struct.metal::tensor.5" = type { %"struct.metal::__tensor_base.6", ptr addrspace(1) }
%"struct.metal::__tensor_base.6" = type { %"struct.metal::__tensor_offsets.7" }
%"struct.metal::__tensor_offsets.7" = type { %"struct.metal::array" }
%struct.Args = type { %"struct.metal::tensor.0", ptr addrspace(1), %"struct.metal::tensor.0" }

@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi16ELi32EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 16, i32 32, i8 0, i8 0, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi48ELi32ELi2147483647EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0 }
@_ZZ14inline_stridedPU9MTLdevicefS0_N5metal6tensorIU9MTLdeviceDhNS1_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS1_13tensor_handleEJEEEPU14MTLthreadgroupDhjE5local = internal addrspace(3) global [64 x float] undef, align 4
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647ELb0ELb0ELb0ELNS1_4modeE1EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 1 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647ELb0ELb1ELb0ELNS1_4modeE1EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 32, i32 2147483647, i8 0, i8 1, i8 0, i32 1 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi64ELi32ELi2147483647EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 64, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi16ELi16ELi2147483647EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 16, i32 16, i32 2147483647, i8 0, i8 0, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi16ELi32ELi2147483647ELb0ELb1EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 16, i32 32, i32 2147483647, i8 0, i8 1, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi16ELi2147483647ELb0ELb0ELb0ELNS1_4modeE1EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 16, i32 2147483647, i8 0, i8 0, i8 0, i32 1 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647EEE.1 = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi8ELi16ELi16EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 8, i32 16, i32 16, i8 0, i8 0, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi4ELi8ELi16ELb0ELb1ELb0ELNS1_4modeE1EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 4, i32 8, i32 16, i8 0, i8 1, i8 0, i32 1 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647ELb1ELb0ELb0ELNS1_4modeE1EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 32, i32 2147483647, i8 1, i8 0, i8 0, i32 1 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi48ELi32ELi32ELb1ELb1EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 48, i32 32, i32 32, i8 1, i8 1, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi16ELi32ELi2147483647ELb0ELb1EEE.2 = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 16, i32 32, i32 2147483647, i8 0, i8 1, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi96ELi80ELi2147483647EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 96, i32 80, i32 2147483647, i8 0, i8 0, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi16ELi16ELi2147483647EEE.3 = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 16, i32 16, i32 2147483647, i8 0, i8 0, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi4ELi1ELi16EEE = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 4, i32 1, i32 16, i8 0, i8 0, i8 0, i32 0 }
@_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647EEE.4 = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0 }
@_ZZ8productsRU11MTLconstantK4ArgsN5metal6tensorIU9MTLdeviceDhNS2_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS2_13tensor_handleEJEEENS3_IU9MTLdeviceNS2_12int4b_formatES6_S7_JEEENS3_IU9MTLdevicefS6_S7_JEEEPSC_Dv2_jjE7scratch = internal addrspace(3) global [1024 x float] undef, align 4

; Function Attrs: convergent nounwind
define void @coop_chain(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %w.0, ptr addrspace(1) %c.0) local_unnamed_addr #0 {
entry:
  %desc.i17 = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %t.i = alloca %"struct.metal::tensor.0", align 8
  %a = alloca %"struct.metal::tensor.0", align 8
  %b = alloca %"struct.metal::tensor.0", align 8
  %w = alloca %"struct.metal::tensor.0", align 8
  %0 = tail call fastcc i64 @_ZN5metal18cooperative_tensorIDhNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi32ELi2147483647EEELNS5_36__matmul2d_cooperative_operand_indexE2ENS_20execution_simdgroupsILm1EEEDhDhDhiJEEEEE.MTL_SIZEAS() #17
  %h = alloca i8, i64 %0, align 2
  %1 = tail call fastcc i64 @_ZN5metal18cooperative_tensorIDhNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi16ELi32EEELNS5_36__matmul2d_cooperative_operand_indexE0ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() #17
  %l = alloca i8, i64 %1, align 2
  %2 = tail call fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi16ELi32EEELNS5_36__matmul2d_cooperative_operand_indexE2ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() #17
  %o = alloca i8, i64 %2, align 4
  %_t = getelementptr inbounds %"struct.metal::tensor.0", ptr %a, i64 0, i32 0
  store ptr addrspace(1) %a.0, ptr %_t, align 8, !tbaa !111
  %_t2 = getelementptr inbounds %"struct.metal::tensor.0", ptr %b, i64 0, i32 0
  store ptr addrspace(1) %b.0, ptr %_t2, align 8, !tbaa !111
  %_t4 = getelementptr inbounds %"struct.metal::tensor.0", ptr %w, i64 0, i32 0
  store ptr addrspace(1) %w.0, ptr %_t4, align 8, !tbaa !111
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %h)
  %3 = tail call i32 @air.get_simdgroup_size.i32() #18
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %h, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435472, i32 noundef %3) #19
  %4 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %4) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %4, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647EEE, i64 20, i1 false) #17, !tbaa.struct !116
  %5 = bitcast ptr %a to ptr
  %6 = bitcast ptr %b to ptr
  %call.i8.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %h, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435472) #19
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f16(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %5, i32 noundef 0, ptr noundef nonnull %6, i32 noundef 0, ptr noundef %call.i8.i, i32 noundef %3) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %4) #17
  %call.i26.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %h, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435472) #19
  %call2.i = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_compatible_as_input(i32 noundef 0, i32 32, i32 16, i32 32, i8 0, i8 0, i8 0, i32 0, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef %call.i26.i, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 32) #19
  br i1 %call2.i, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %7 = bitcast ptr %h to ptr
  %8 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %l)
  call fastcc void @_ZN3mpp10tensor_ops17__mutmul2d_detail35__get_left_input_cooperative_tensorIDhN5metal7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS1_16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi2147483647EEELNS1_36__matmul2d_cooperative_operand_indexE2ENS3_20execution_simdgroupsILm1EEEDhDhDhiJEEEXtlS7_Li32ELi16ELi32EEESA_DhDhfiJEEENS6_IXT2_ELS8_0ET3_T4_T5_T6_T7_JDpT8_EE20cooperative_tensor_tERKNS3_18cooperative_tensorIT_T0_T1_EE(ptr nonnull sret(%"class.metal::cooperative_tensor.101") align 2 %8, ptr noundef nonnull align 2 %7) #19
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %o)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 32, i32 16, i32 32, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %o, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  %9 = bitcast ptr %desc.i17 to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi16ELi32EEE, i64 20, i1 false) #17, !tbaa.struct !116
  %call.i9.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 0, i32 32, i32 16, i32 32, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %l, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %10 = bitcast ptr %w to ptr
  %call.i.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 16, i32 32, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %o, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  call void @__tensorops_impl_matmul2d_op_run_cooperative_f16_dv_f16_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i17, ptr noundef %call.i9.i, ptr noundef nonnull %10, i32 noundef 0, ptr noundef %call.i.i, i32 noundef %3) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  %11 = bitcast ptr %t.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %11)
  %coerce.dive.i = getelementptr inbounds %"struct.metal::tensor.0", ptr %t.i, i64 0, i32 0
  store ptr addrspace(1) %c.0, ptr %coerce.dive.i, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32 noundef 2, i32 32, i32 16, i32 32, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %o, ptr noundef nonnull %11, i32 noundef 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %11)
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %o) #17
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %l) #17
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %h) #17
  ret void
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal18cooperative_tensorIDhNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi32ELi2147483647EEELNS5_36__matmul2d_cooperative_operand_indexE2ENS_20execution_simdgroupsILm1EEEDhDhDhiJEEEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi2147483647EEELNS1_36__matmul2d_cooperative_operand_indexE2EN5metal20execution_simdgroupsILm1EEEDhDhDhiJEE19thread_storage_sizeEv() #20
  ret i64 %call
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal18cooperative_tensorIDhNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi16ELi32EEELNS5_36__matmul2d_cooperative_operand_indexE0ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi16ELi32EEELNS1_36__matmul2d_cooperative_operand_indexE0EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() #20
  ret i64 %call
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi16ELi32EEELNS5_36__matmul2d_cooperative_operand_indexE2ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi16ELi32EEELNS1_36__matmul2d_cooperative_operand_indexE2EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() #20
  ret i64 %call
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr captures(none)) #2

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare i32 @air.get_simdgroup_size.i32() local_unnamed_addr #3

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef, i32, i32, i32, i8, i8, i8, i32, ptr noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #5

; Function Attrs: convergent
declare ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef, i32, i32, i32, i8, i8, i8, i32, ptr noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f16(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr captures(none)) #2

; Function Attrs: convergent
declare zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_compatible_as_input(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i32, i32, i32, i8, i8, i8, i32, ptr noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define internal fastcc void @_ZN3mpp10tensor_ops17__mutmul2d_detail35__get_left_input_cooperative_tensorIDhN5metal7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS1_16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi2147483647EEELNS1_36__matmul2d_cooperative_operand_indexE2ENS3_20execution_simdgroupsILm1EEEDhDhDhiJEEEXtlS7_Li32ELi16ELi32EEESA_DhDhfiJEEENS6_IXT2_ELS8_0ET3_T4_T5_T6_T7_JDpT8_EE20cooperative_tensor_tERKNS3_18cooperative_tensorIT_T0_T1_EE(ptr noalias sret(%"class.metal::cooperative_tensor.101") align 2 %agg.result, ptr noundef nonnull align 2 %src) unnamed_addr #0 {
entry:
  %0 = bitcast ptr %agg.result to ptr
  %1 = tail call i32 @air.get_simdgroup_size.i32() #18
  tail call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 0, i32 32, i32 16, i32 32, i8 0, i8 0, i8 0, i32 0, ptr noundef %0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %1) #19
  %call.i28 = tail call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 0, i32 32, i32 16, i32 32, i8 0, i8 0, i8 0, i32 0, ptr noundef %0, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %2 = bitcast ptr %src to ptr
  %call.i29 = tail call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %2, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435472) #19
  tail call void @__tensorops_impl_matmul2d_op_cooperative_tensor_copy(i32 noundef 0, i32 32, i32 16, i32 32, i8 0, i8 0, i8 0, i32 0, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef %call.i28, ptr noundef %call.i29, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 32) #19
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_cooperative_f16_dv_f16_f32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32 noundef, i32, i32, i32, i8, i8, i8, i32, ptr noundef, ptr noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_copy(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i32, i32, i32, i8, i8, i8, i32, ptr noundef, ptr noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define internal fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi16ELi32EEELNS1_36__matmul2d_cooperative_operand_indexE2EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() unnamed_addr #0 align 2 {
entry:
  %0 = tail call i32 @air.get_simdgroup_size.i32() #18
  %call2 = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 32, i32 16, i32 32, i8 0, i8 0, i8 0, i32 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %0) #19
  ret i64 %call2
}

; Function Attrs: convergent
declare i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define internal fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi16ELi32EEELNS1_36__matmul2d_cooperative_operand_indexE0EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() unnamed_addr #0 align 2 {
entry:
  %0 = tail call i32 @air.get_simdgroup_size.i32() #18
  %call2 = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 0, i32 32, i32 16, i32 32, i8 0, i8 0, i8 0, i32 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %0) #19
  ret i64 %call2
}

; Function Attrs: convergent nounwind
define internal fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi2147483647EEELNS1_36__matmul2d_cooperative_operand_indexE2EN5metal20execution_simdgroupsILm1EEEDhDhDhiJEE19thread_storage_sizeEv() unnamed_addr #0 align 2 {
entry:
  %0 = tail call i32 @air.get_simdgroup_size.i32() #18
  %call2 = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435472, i32 noundef %0) #19
  ret i64 %call2
}

; Function Attrs: convergent nounwind
define void @coop_cols(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, ptr addrspace(1) %cols.0, ptr addrspace(1) %rows.0) local_unnamed_addr #0 {
entry:
  %coords.i72 = alloca [1 x i32], align 4
  %coords.i = alloca [1 x i32], align 4
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %t.i66 = alloca %"struct.metal::tensor.0", align 8
  %t.i64 = alloca %"struct.metal::tensor.0", align 8
  %t.i = alloca %"struct.metal::tensor.0", align 8
  %a = alloca %"struct.metal::tensor.0", align 8
  %b = alloca %"struct.metal::tensor.0", align 8
  %0 = tail call fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi48ELi32ELi2147483647EEELNS5_36__matmul2d_cooperative_operand_indexE2ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() #17
  %ct = alloca i8, i64 %0, align 4
  %1 = tail call fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail26__reduction_operand_layoutIXtlNS4_19matmul2d_descriptorELi48ELi32ELi2147483647EEELi1ENS_20execution_simdgroupsILm1EEENS_6tensorIU9MTLdeviceDhNS1_IiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEESE_fiJEEEEE.MTL_SIZEAS() #17
  %cr = alloca i8, i64 %1, align 4
  %2 = tail call fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail26__reduction_operand_layoutIXtlNS4_19matmul2d_descriptorELi48ELi32ELi2147483647EEELi0ENS_20execution_simdgroupsILm1EEENS_6tensorIU9MTLdeviceDhNS1_IiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEESE_fiJEEEEE.MTL_SIZEAS() #17
  %rr = alloca i8, i64 %2, align 4
  %_t = getelementptr inbounds %"struct.metal::tensor.0", ptr %a, i64 0, i32 0
  store ptr addrspace(1) %a.0, ptr %_t, align 8, !tbaa !111
  %_t2 = getelementptr inbounds %"struct.metal::tensor.0", ptr %b, i64 0, i32 0
  store ptr addrspace(1) %b.0, ptr %_t2, align 8, !tbaa !111
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %ct)
  %3 = tail call i32 @air.get_simdgroup_size.i32() #18
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  %4 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %4) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %4, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi48ELi32ELi2147483647EEE, i64 20, i1 false) #17, !tbaa.struct !116
  %5 = bitcast ptr %a to ptr
  %6 = bitcast ptr %b to ptr
  %call.i8.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %5, i32 noundef 0, ptr noundef nonnull %6, i32 noundef 0, ptr noundef %call.i8.i, i32 noundef %3) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %4) #17
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %cr)
  call void @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_init(ptr noundef nonnull %cr, i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, i32 noundef 1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %rr)
  call void @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_init(ptr noundef nonnull %rr, i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, i32 noundef 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  %call.i25.i.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %call1.i.i.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_get_element_pointer(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %cr, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  call void @__tensorops_impl_matmul2d_op_cooperative_destination_reduce_columns_f32(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef %call.i25.i.i, ptr noundef %call1.i.i.i, float noundef 1.000000e+00, i32 noundef 0, i32 noundef 268435472, i32 noundef 268435472) #19
  %call.i25.i.i68 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %call1.i.i.i69 = call ptr @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_get_element_pointer(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %rr, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  call void @__tensorops_impl_matmul2d_op_cooperative_destination_reduce_rows_f32(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef %call.i25.i.i68, ptr noundef %call1.i.i.i69, float noundef 0x7FF0000000000000, i32 noundef 2, i32 noundef 268435472, i32 noundef 268435472) #19
  %7 = bitcast ptr %coords.i to ptr
  %arraydecay.i = getelementptr inbounds [1 x i32], ptr %coords.i, i64 0, i64 0
  br label %for.cond

for.cond:                                         ; preds = %for.inc, %entry
  %i.0 = phi i16 [ 0, %entry ], [ %inc, %for.inc ]
  %call2.i = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_num_elements(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %rr, i32 noundef 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef %3) #19
  %cmp = icmp ult i16 %i.0, %call2.i
  br i1 %cmp, label %for.body, label %for.cond15.preheader

for.cond15.preheader:                             ; preds = %for.cond
  %8 = bitcast ptr %coords.i72 to ptr
  %arraydecay.i73 = getelementptr inbounds [1 x i32], ptr %coords.i72, i64 0, i64 0
  br label %for.cond15

for.body:                                         ; preds = %for.cond
  %call3.i = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_is_valid_element(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %rr, i32 noundef 0, i16 noundef zeroext %i.0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  br i1 %call3.i, label %if.then, label %for.inc

if.then:                                          ; preds = %for.body
  call void @llvm.lifetime.start.p0(i64 4, ptr nonnull %7) #17
  call void @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_get_coordinate(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, i32 noundef 0, ptr noundef nonnull %rr, i16 noundef zeroext %i.0, ptr noundef nonnull %7, i32 noundef 536870944, i32 noundef %3, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %9 = load i32, ptr %arraydecay.i, align 4, !tbaa !117
  call void @llvm.lifetime.end.p0(i64 4, ptr nonnull %7) #17
  %10 = call fast float @air.convert.f.f32.s.i32(i32 %9) #18
  %call1.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_get_element_pointer(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %rr, i16 noundef zeroext %i.0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %11 = bitcast ptr %call1.i to ptr
  %12 = load float, ptr %11, align 4, !tbaa !123
  %add = fadd fast float %12, %10
  store float %add, ptr %11, align 4, !tbaa !123
  br label %for.inc

for.inc:                                          ; preds = %if.then, %for.body
  %inc = add nuw i16 %i.0, 1
  br label %for.cond, !llvm.loop !125

for.cond15:                                       ; preds = %for.inc30, %for.cond15.preheader
  %i14.0 = phi i16 [ %inc31, %for.inc30 ], [ 0, %for.cond15.preheader ]
  %call2.i70 = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_num_elements(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %cr, i32 noundef 1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef %3) #19
  %cmp19 = icmp ult i16 %i14.0, %call2.i70
  br i1 %cmp19, label %for.body21, label %for.cond.cleanup20

for.cond.cleanup20:                               ; preds = %for.cond15
  %13 = bitcast ptr %t.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %13)
  %coerce.dive.i = getelementptr inbounds %"struct.metal::tensor.0", ptr %t.i, i64 0, i32 0
  store ptr addrspace(1) %cols.0, ptr %coerce.dive.i, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_store_dv_f32(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %cr, ptr noundef nonnull %13, i32 noundef 0, i32 noundef 1, i32 noundef %3, i32 noundef 268435472, i32 noundef 268435472) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %13)
  %14 = bitcast ptr %t.i64 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %14)
  %coerce.dive.i65 = getelementptr inbounds %"struct.metal::tensor.0", ptr %t.i64, i64 0, i32 0
  store ptr addrspace(1) %rows.0, ptr %coerce.dive.i65, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_store_dv_f32(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %rr, ptr noundef nonnull %14, i32 noundef 0, i32 noundef 0, i32 noundef %3, i32 noundef 268435472, i32 noundef 268435472) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %14)
  %15 = bitcast ptr %t.i66 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %15)
  %coerce.dive.i67 = getelementptr inbounds %"struct.metal::tensor.0", ptr %t.i66, i64 0, i32 0
  store ptr addrspace(1) %c.0, ptr %coerce.dive.i67, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32 noundef 2, i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, ptr noundef nonnull %15, i32 noundef 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %15)
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %rr) #17
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %cr) #17
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %ct) #17
  ret void

for.body21:                                       ; preds = %for.cond15
  %call3.i71 = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_is_valid_element(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %cr, i32 noundef 1, i16 noundef zeroext %i14.0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  br i1 %call3.i71, label %if.then23, label %for.inc30

if.then23:                                        ; preds = %for.body21
  call void @llvm.lifetime.start.p0(i64 4, ptr nonnull %8) #17
  call void @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_get_coordinate(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, i32 noundef 1, ptr noundef nonnull %cr, i16 noundef zeroext %i14.0, ptr noundef nonnull %8, i32 noundef 536870944, i32 noundef %3, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %16 = load i32, ptr %arraydecay.i73, align 4, !tbaa !117
  call void @llvm.lifetime.end.p0(i64 4, ptr nonnull %8) #17
  %17 = call fast float @air.convert.f.f32.s.i32(i32 %16) #18
  %call1.i75 = call ptr @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_get_element_pointer(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %cr, i16 noundef zeroext %i14.0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %18 = bitcast ptr %call1.i75 to ptr
  %19 = load float, ptr %18, align 4, !tbaa !123
  %add28 = fadd fast float %19, %17
  store float %add28, ptr %18, align 4, !tbaa !123
  br label %for.inc30

for.inc30:                                        ; preds = %if.then23, %for.body21
  %inc31 = add nuw i16 %i14.0, 1
  br label %for.cond15, !llvm.loop !127
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi48ELi32ELi2147483647EEELNS5_36__matmul2d_cooperative_operand_indexE2ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi48ELi32ELi2147483647EEELNS1_36__matmul2d_cooperative_operand_indexE2EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() #20
  ret i64 %call
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail26__reduction_operand_layoutIXtlNS4_19matmul2d_descriptorELi48ELi32ELi2147483647EEELi1ENS_20execution_simdgroupsILm1EEENS_6tensorIU9MTLdeviceDhNS1_IiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEESE_fiJEEEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail26__reduction_operand_layoutIXtlNS0_19matmul2d_descriptorELi48ELi32ELi2147483647EEELi1EN5metal20execution_simdgroupsILm1EEENS4_6tensorIU9MTLdeviceDhNS4_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS4_13tensor_handleEJEEESC_fiJEE19thread_storage_sizeEv() #20
  ret i64 %call
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail26__reduction_operand_layoutIXtlNS4_19matmul2d_descriptorELi48ELi32ELi2147483647EEELi0ENS_20execution_simdgroupsILm1EEENS_6tensorIU9MTLdeviceDhNS1_IiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEESE_fiJEEEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail26__reduction_operand_layoutIXtlNS0_19matmul2d_descriptorELi48ELi32ELi2147483647EEELi0EN5metal20execution_simdgroupsILm1EEENS4_6tensorIU9MTLdeviceDhNS4_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS4_13tensor_handleEJEEESC_fiJEE19thread_storage_sizeEv() #20
  ret i64 %call
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_init(ptr noundef, i32, i32, i32, i8, i8, i8, i32, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare ptr @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_get_element_pointer(i32, i32, i32, i8, i8, i8, i32, ptr noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_cooperative_destination_reduce_columns_f32(i32, i32, i32, i8, i8, i8, i32, ptr noundef, ptr noundef, float noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_cooperative_destination_reduce_rows_f32(i32, i32, i32, i8, i8, i8, i32, ptr noundef, ptr noundef, float noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_num_elements(i32, i32, i32, i8, i8, i8, i32, ptr noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_is_valid_element(i32, i32, i32, i8, i8, i8, i32, ptr noundef, i32 noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_get_coordinate(i32, i32, i32, i8, i8, i8, i32, i32 noundef, ptr noundef, i16 noundef zeroext, ptr noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare float @air.convert.f.f32.s.i32(i32) local_unnamed_addr #3

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_tensor_store_dv_f32(i32, i32, i32, i8, i8, i8, i32, ptr noundef, ptr noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define internal fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail26__reduction_operand_layoutIXtlNS0_19matmul2d_descriptorELi48ELi32ELi2147483647EEELi0EN5metal20execution_simdgroupsILm1EEENS4_6tensorIU9MTLdeviceDhNS4_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS4_13tensor_handleEJEEESC_fiJEE19thread_storage_sizeEv() unnamed_addr #0 align 2 {
entry:
  %0 = tail call i32 @air.get_simdgroup_size.i32() #18
  %call3 = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_data_size(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, i32 noundef 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %0) #19
  ret i64 %call3
}

; Function Attrs: convergent
declare i64 @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_data_size(i32, i32, i32, i8, i8, i8, i32, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define internal fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail26__reduction_operand_layoutIXtlNS0_19matmul2d_descriptorELi48ELi32ELi2147483647EEELi1EN5metal20execution_simdgroupsILm1EEENS4_6tensorIU9MTLdeviceDhNS4_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS4_13tensor_handleEJEEESC_fiJEE19thread_storage_sizeEv() unnamed_addr #0 align 2 {
entry:
  %0 = tail call i32 @air.get_simdgroup_size.i32() #18
  %call3 = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_reduction_destination_data_size(i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, i32 noundef 1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %0) #19
  ret i64 %call3
}

; Function Attrs: convergent nounwind
define internal fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi48ELi32ELi2147483647EEELNS1_36__matmul2d_cooperative_operand_indexE2EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() unnamed_addr #0 align 2 {
entry:
  %0 = tail call i32 @air.get_simdgroup_size.i32() #18
  %call2 = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 48, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %0) #19
  ret i64 %call2
}

; Function Attrs: convergent nounwind
define void @coop_inputs(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0) local_unnamed_addr #0 {
entry:
  %coords.i79 = alloca [2 x i32], align 4
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %coords.i = alloca [2 x i32], align 4
  %t.i74 = alloca %"struct.metal::tensor.0", align 8
  %t.i54 = alloca %"struct.metal::tensor.0", align 8
  %t.i = alloca %"struct.metal::tensor.0", align 8
  %0 = tail call fastcc i64 @_ZN5metal18cooperative_tensorIDhNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS5_36__matmul2d_cooperative_operand_indexE0ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() #17
  %l = alloca i8, i64 %0, align 2
  %1 = tail call fastcc i64 @_ZN5metal18cooperative_tensorIDhNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS5_36__matmul2d_cooperative_operand_indexE1ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() #17
  %r = alloca i8, i64 %1, align 2
  %2 = tail call fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS5_36__matmul2d_cooperative_operand_indexE2ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() #17
  %ct = alloca i8, i64 %2, align 4
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %l)
  %3 = tail call i32 @air.get_simdgroup_size.i32() #18
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 0, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %l, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  %4 = bitcast ptr %t.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4)
  %coerce.dive.i = getelementptr inbounds %"struct.metal::tensor.0", ptr %t.i, i64 0, i32 0
  store ptr addrspace(1) %a.0, ptr %coerce.dive.i, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f16(i32 noundef 0, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %l, ptr noundef nonnull %4, i32 noundef 0, i32 noundef 2, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4)
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %r)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 1, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %r, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  %5 = bitcast ptr %t.i54 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5)
  %coerce.dive.i55 = getelementptr inbounds %"struct.metal::tensor.0", ptr %t.i54, i64 0, i32 0
  store ptr addrspace(1) %b.0, ptr %coerce.dive.i55, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f16(i32 noundef 1, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %r, ptr noundef nonnull %5, i32 noundef 0, i32 noundef 2, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5)
  %6 = bitcast ptr %coords.i to ptr
  %arraydecay.i = getelementptr inbounds [2 x i32], ptr %coords.i, i64 0, i64 0
  %arrayidx2.i = getelementptr inbounds [2 x i32], ptr %coords.i, i64 0, i64 1
  br label %for.cond

for.cond:                                         ; preds = %for.inc, %entry
  %i.0 = phi i16 [ 0, %entry ], [ %inc, %for.inc ]
  %call2.i = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 0, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %l, i32 noundef 268435472, i32 noundef 268435472, i32 noundef %3) #19
  %cmp = icmp ult i16 %i.0, %call2.i
  br i1 %cmp, label %for.body, label %for.cond14.preheader

for.cond14.preheader:                             ; preds = %for.cond
  %7 = bitcast ptr %coords.i79 to ptr
  %arraydecay.i80 = getelementptr inbounds [2 x i32], ptr %coords.i79, i64 0, i64 0
  %arrayidx2.i81 = getelementptr inbounds [2 x i32], ptr %coords.i79, i64 0, i64 1
  br label %for.cond14

for.body:                                         ; preds = %for.cond
  %call2.i76 = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 0, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %l, i16 noundef zeroext %i.0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  br i1 %call2.i76, label %if.then, label %for.inc

if.then:                                          ; preds = %for.body
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #17
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 0, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %l, i16 noundef zeroext %i.0, ptr noundef nonnull %6, i32 noundef 536870944, i32 noundef %3, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %8 = load i32, ptr %arraydecay.i, align 4, !tbaa !117
  %9 = load i32, ptr %arrayidx2.i, align 4, !tbaa !117
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #17
  %cmp11 = icmp eq i32 %8, %9
  %10 = call fast half @air.convert.f.f16.u.i1(i1 %cmp11) #18
  %call.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 0, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %l, i16 noundef zeroext %i.0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %11 = bitcast ptr %call.i to ptr
  %12 = load half, ptr %11, align 2, !tbaa !128
  %add = fadd fast half %12, %10
  store half %add, ptr %11, align 2, !tbaa !128
  br label %for.inc

for.inc:                                          ; preds = %if.then, %for.body
  %inc = add nuw i16 %i.0, 1
  br label %for.cond, !llvm.loop !130

for.cond14:                                       ; preds = %for.inc31, %for.cond14.preheader
  %i13.0 = phi i16 [ %inc32, %for.inc31 ], [ 0, %for.cond14.preheader ]
  %call2.i77 = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 1, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %r, i32 noundef 268435472, i32 noundef 268435472, i32 noundef %3) #19
  %cmp18 = icmp ult i16 %i13.0, %call2.i77
  br i1 %cmp18, label %for.body20, label %for.cond.cleanup19

for.cond.cleanup19:                               ; preds = %for.cond14
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %ct)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %ct, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  %13 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %13) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %13, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEE, i64 20, i1 false) #17, !tbaa.struct !116
  %call.i10.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 0, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %l, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %call.i.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 1, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %r, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %call.i11.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %ct, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  call void @__tensorops_impl_matmul2d_op_run_cooperative_f16_f16_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef %call.i10.i, ptr noundef %call.i.i, ptr noundef %call.i11.i, i32 noundef %3) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %13) #17
  %14 = bitcast ptr %t.i74 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %14)
  %coerce.dive.i75 = getelementptr inbounds %"struct.metal::tensor.0", ptr %t.i74, i64 0, i32 0
  store ptr addrspace(1) %c.0, ptr %coerce.dive.i75, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32 noundef 2, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %ct, ptr noundef nonnull %14, i32 noundef 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %14)
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %ct) #17
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %r) #17
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %l) #17
  ret void

for.body20:                                       ; preds = %for.cond14
  %call2.i78 = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 1, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %r, i16 noundef zeroext %i13.0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %3) #19
  br i1 %call2.i78, label %if.then22, label %for.inc31

if.then22:                                        ; preds = %for.body20
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #17
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 1, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %r, i16 noundef zeroext %i13.0, ptr noundef nonnull %7, i32 noundef 536870944, i32 noundef %3, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %15 = load i32, ptr %arraydecay.i80, align 4, !tbaa !117
  %16 = load i32, ptr %arrayidx2.i81, align 4, !tbaa !117
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #17
  %mul = shl nsw i32 %16, 1
  %cmp27 = icmp eq i32 %15, %mul
  %17 = call fast half @air.convert.f.f16.u.i1(i1 %cmp27) #18
  %call.i84 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 1, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, ptr noundef nonnull %r, i16 noundef zeroext %i13.0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488) #19
  %18 = bitcast ptr %call.i84 to ptr
  %19 = load half, ptr %18, align 2, !tbaa !128
  %add29 = fadd fast half %19, %17
  store half %add29, ptr %18, align 2, !tbaa !128
  br label %for.inc31

for.inc31:                                        ; preds = %if.then22, %for.body20
  %inc32 = add nuw i16 %i13.0, 1
  br label %for.cond14, !llvm.loop !131
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal18cooperative_tensorIDhNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS5_36__matmul2d_cooperative_operand_indexE0ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS1_36__matmul2d_cooperative_operand_indexE0EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() #20
  ret i64 %call
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal18cooperative_tensorIDhNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS5_36__matmul2d_cooperative_operand_indexE1ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS1_36__matmul2d_cooperative_operand_indexE1EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() #20
  ret i64 %call
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS5_36__matmul2d_cooperative_operand_indexE2ENS_20execution_simdgroupsILm1EEEDhDhfiJEEEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS1_36__matmul2d_cooperative_operand_indexE2EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() #20
  ret i64 %call
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_f16(i32 noundef, i32, i32, i32, i8, i8, i8, i32, ptr noundef, ptr noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef, i32, i32, i32, i8, i8, i8, i32, ptr noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef, i32, i32, i32, i8, i8, i8, i32, ptr noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef, i32, i32, i32, i8, i8, i8, i32, ptr noundef, i16 noundef zeroext, ptr noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare half @air.convert.f.f16.u.i1(i1) local_unnamed_addr #3

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_cooperative_f16_f16_f32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, ptr noundef, ptr noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define internal fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS1_36__matmul2d_cooperative_operand_indexE2EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() unnamed_addr #0 align 2 {
entry:
  %0 = tail call i32 @air.get_simdgroup_size.i32() #18
  %call2 = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %0) #19
  ret i64 %call2
}

; Function Attrs: convergent nounwind
define internal fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS1_36__matmul2d_cooperative_operand_indexE1EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() unnamed_addr #0 align 2 {
entry:
  %0 = tail call i32 @air.get_simdgroup_size.i32() #18
  %call2 = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 1, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %0) #19
  ret i64 %call2
}

; Function Attrs: convergent nounwind
define internal fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi32ELb0ELb1EEELNS1_36__matmul2d_cooperative_operand_indexE0EN5metal20execution_simdgroupsILm1EEEDhDhfiJEE19thread_storage_sizeEv() unnamed_addr #0 align 2 {
entry:
  %0 = tail call i32 @air.get_simdgroup_size.i32() #18
  %call2 = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 0, i32 32, i32 32, i32 32, i8 0, i8 1, i8 0, i32 0, i32 noundef 268435472, i32 noundef 268435472, i32 noundef 268435488, i32 noundef %0) #19
  ret i64 %call2
}

; Function Attrs: convergent mustprogress nounwind willreturn
define void @inline_strided(ptr addrspace(1) noundef "air-buffer-no-alias" %p, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %q, ptr addrspace(1) %a.0, ptr addrspace(3) noundef readnone captures(none) "air-buffer-no-alias" %t, i32 noundef %i) local_unnamed_addr #6 {
entry:
  %idxs.i204 = alloca [2 x i32], align 4
  %idxs.i203 = alloca [2 x i32], align 4
  %idxs.i202 = alloca [2 x i32], align 4
  %ref.tmp.i194 = alloca %"struct.metal::array", align 4
  %ref.tmp6.i195 = alloca %"struct.metal::array", align 4
  %idxs.i193 = alloca [2 x i32], align 4
  %idxs.i192 = alloca [2 x i32], align 4
  %idxs.i191 = alloca [2 x i32], align 4
  %idxs.i190 = alloca [2 x i32], align 4
  %idxs.i189 = alloca [2 x i32], align 4
  %idxs.i = alloca [2 x i32], align 4
  %ref.tmp.i183 = alloca %"struct.metal::array", align 4
  %ref.tmp6.i = alloca %"struct.metal::array", align 4
  %ref.tmp.i145 = alloca %"struct.metal::array", align 4
  %ref.tmp.i86 = alloca %"struct.metal::array", align 4
  %0 = tail call fastcc i64 @_ZN5metal6tensorIU9MTLdevicefNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() #17
  %s = alloca i8, i64 %0, align 8
  %big = alloca i8, i64 %0, align 8
  %1 = tail call fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupfNS_7extentsIiJLm8ELm8EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() #17
  %lt = alloca i8, i64 %1, align 8
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %s)
  %2 = bitcast ptr %s to ptr
  %3 = bitcast ptr addrspace(1) %p to ptr addrspace(1)
  %4 = bitcast ptr %ref.tmp.i183 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4) #17
  %arrayinit.begin.i184 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i183, i64 0, i32 0, i64 0
  store i32 3, ptr %arrayinit.begin.i184, align 4, !tbaa !117
  %arrayinit.element.i185 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i183, i64 0, i32 0, i64 1
  store i32 4, ptr %arrayinit.element.i185, align 4, !tbaa !117
  %5 = bitcast ptr %ref.tmp6.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #17
  %arrayinit.begin8.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 0
  store i32 2, ptr %arrayinit.begin8.i, align 4, !tbaa !117
  %arrayinit.element10.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 1
  store i32 7, ptr %arrayinit.element10.i, align 4, !tbaa !117
  call void @air.init_strided_private_tensor.i32.global(ptr nonnull writeonly captures(none) %2, i16 2, ptr addrspace(1) readnone %3, ptr nonnull readonly captures(none) %4, ptr nonnull readonly captures(none) %5, i8 0) #21
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #17
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4) #17
  %cmp = icmp ult i32 %i, 12
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %rem.lhs.trunc = trunc i32 %i to i8
  %rem271 = urem i8 %rem.lhs.trunc, 3
  %rem.zext = zext i8 %rem271 to i32
  %div272 = udiv i8 %rem.lhs.trunc, 3
  %div.zext = zext i8 %div272 to i32
  %6 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6)
  %7 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 %rem.zext, ptr %7, align 4, !tbaa !117
  %8 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 %div.zext, ptr %8, align 4, !tbaa !117
  %9 = call ptr addrspace(1) @air.get_data_pointer_typed_private_tensor.s.i32.global(ptr nonnull readonly captures(none) %2, i16 2, ptr nonnull readonly captures(none) %6, i8 0) #21
  %10 = bitcast ptr addrspace(1) %9 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6)
  %11 = load float, ptr addrspace(1) %10, align 4, !tbaa !123
  %12 = call i32 @air.get_stride_private_tensor.i32(ptr nonnull readonly captures(none) %2, i16 2, i16 0) #21
  %mul = mul nsw i32 %12, 100
  %13 = tail call fast float @air.convert.f.f32.s.i32(i32 %mul) #18
  %add = fadd fast float %13, %11
  %14 = call i32 @air.get_stride_private_tensor.i32(ptr nonnull readonly captures(none) %2, i16 2, i16 1) #21
  %mul4 = mul nsw i32 %14, 1000
  %15 = tail call fast float @air.convert.f.f32.s.i32(i32 %mul4) #18
  %add5 = fadd fast float %add, %15
  %idxprom = zext i32 %i to i64
  %arrayidx = getelementptr inbounds float, ptr addrspace(1) %q, i64 %idxprom
  store float %add5, ptr addrspace(1) %arrayidx, align 4, !tbaa !123, !alias.scope !132, !noalias !135
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %big)
  %16 = bitcast ptr %ref.tmp.i86 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %16) #17, !noalias !138
  %arrayinit.begin.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i86, i64 0, i32 0, i64 0
  store i32 1, ptr %arrayinit.begin.i, align 4, !tbaa !117, !noalias !138
  %arrayinit.element.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i86, i64 0, i32 0, i64 1
  store i32 2, ptr %arrayinit.element.i, align 4, !tbaa !117, !noalias !138
  %17 = bitcast ptr %ref.tmp.i145 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %17) #17
  %18 = call i32 @air.get_extent_private_tensor.i32(ptr nonnull readonly captures(none) %2, i16 2, i16 0) #21
  %19 = call i32 @air.get_extent_private_tensor.i32(ptr nonnull readonly captures(none) %2, i16 2, i16 1) #21
  %sub.i187 = add i32 %18, -1
  %sub5.i = add i32 %19, -2
  %.fca.0.gep.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i145, i64 0, i32 0, i64 0
  store i32 %sub.i187, ptr %.fca.0.gep.i, align 4
  %.fca.1.gep.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i145, i64 0, i32 0, i64 1
  store i32 %sub5.i, ptr %.fca.1.gep.i, align 4
  %20 = bitcast ptr %big to ptr
  call void @air.slice_private_tensor_private_tensor.s.i32(ptr nonnull writeonly captures(none) %20, ptr nonnull readonly captures(none) %2, i16 2, ptr nonnull readonly captures(none) %16, ptr nonnull readonly captures(none) %17) #21
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %17) #17
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %16) #17, !noalias !138
  %cmp6 = icmp eq i32 %i, 0
  br i1 %cmp6, label %if.end.i100, label %if.end19

if.end.i100:                                      ; preds = %if.end
  %21 = call i32 @air.get_extent_private_tensor.i32(ptr nonnull readonly captures(none) %20, i16 2, i16 0) #21
  %22 = tail call fast float @air.convert.f.f32.s.i32(i32 %21) #18
  %arrayidx9 = getelementptr inbounds float, ptr addrspace(1) %q, i64 12
  store float %22, ptr addrspace(1) %arrayidx9, align 4, !tbaa !123, !alias.scope !132, !noalias !135
  %23 = call i32 @air.get_extent_private_tensor.i32(ptr nonnull readonly captures(none) %20, i16 2, i16 1) #21
  %24 = tail call fast float @air.convert.f.f32.s.i32(i32 %23) #18
  %arrayidx11 = getelementptr inbounds float, ptr addrspace(1) %q, i64 13
  store float %24, ptr addrspace(1) %arrayidx11, align 4, !tbaa !123, !alias.scope !132, !noalias !135
  %25 = bitcast ptr %idxs.i189 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %25)
  %26 = getelementptr inbounds [2 x i32], ptr %idxs.i189, i64 0, i64 0
  store i32 3, ptr %26, align 4, !tbaa !117
  %27 = getelementptr inbounds [2 x i32], ptr %idxs.i189, i64 0, i64 1
  store i32 0, ptr %27, align 4, !tbaa !117
  %28 = call ptr addrspace(1) @air.get_data_pointer_typed_private_tensor.s.i32.global(ptr nonnull readonly captures(none) %2, i16 2, ptr nonnull readonly captures(none) %25, i8 0) #21
  %29 = bitcast ptr addrspace(1) %28 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %25)
  %30 = load float, ptr addrspace(1) %29, align 4, !tbaa !123
  %arrayidx13 = getelementptr inbounds float, ptr addrspace(1) %q, i64 14
  store float %30, ptr addrspace(1) %arrayidx13, align 4, !tbaa !123, !alias.scope !132, !noalias !135
  %31 = bitcast ptr %idxs.i190 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %31)
  %32 = getelementptr inbounds [2 x i32], ptr %idxs.i190, i64 0, i64 0
  store i32 0, ptr %32, align 4, !tbaa !117
  %33 = getelementptr inbounds [2 x i32], ptr %idxs.i190, i64 0, i64 1
  store i32 2, ptr %33, align 4, !tbaa !117
  %34 = call ptr addrspace(1) @air.get_data_pointer_typed_private_tensor.s.i32.global(ptr nonnull readonly captures(none) %20, i16 2, ptr nonnull readonly captures(none) %31, i8 0) #21
  %35 = bitcast ptr addrspace(1) %34 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %31)
  %36 = load float, ptr addrspace(1) %35, align 4, !tbaa !123
  %arrayidx15 = getelementptr inbounds float, ptr addrspace(1) %q, i64 15
  store float %36, ptr addrspace(1) %arrayidx15, align 4, !tbaa !123, !alias.scope !132, !noalias !135
  %37 = bitcast ptr %idxs.i191 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %37)
  %38 = getelementptr inbounds [2 x i32], ptr %idxs.i191, i64 0, i64 0
  store i32 -1, ptr %38, align 4, !tbaa !117
  %39 = getelementptr inbounds [2 x i32], ptr %idxs.i191, i64 0, i64 1
  store i32 0, ptr %39, align 4, !tbaa !117
  %40 = call ptr addrspace(1) @air.get_data_pointer_typed_private_tensor.s.i32.global(ptr nonnull readonly captures(none) %2, i16 2, ptr nonnull readonly captures(none) %37, i8 0) #21
  %41 = bitcast ptr addrspace(1) %40 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %37)
  store float 9.900000e+01, ptr addrspace(1) %41, align 4, !tbaa !123
  %42 = bitcast ptr %idxs.i192 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %42)
  %43 = getelementptr inbounds [2 x i32], ptr %idxs.i192, i64 0, i64 0
  store i32 2, ptr %43, align 4, !tbaa !117
  %44 = getelementptr inbounds [2 x i32], ptr %idxs.i192, i64 0, i64 1
  store i32 4, ptr %44, align 4, !tbaa !117
  %45 = call ptr addrspace(1) @air.get_data_pointer_typed_private_tensor.s.i32.global(ptr nonnull readonly captures(none) %2, i16 2, ptr nonnull readonly captures(none) %42, i8 0) #21
  %46 = bitcast ptr addrspace(1) %45 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %42)
  store float 9.900000e+01, ptr addrspace(1) %46, align 4, !tbaa !123
  %47 = bitcast ptr %idxs.i193 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %47)
  %48 = getelementptr inbounds [2 x i32], ptr %idxs.i193, i64 0, i64 0
  store i32 2, ptr %48, align 4, !tbaa !117
  %49 = getelementptr inbounds [2 x i32], ptr %idxs.i193, i64 0, i64 1
  store i32 3, ptr %49, align 4, !tbaa !117
  %50 = call ptr addrspace(1) @air.get_data_pointer_typed_private_tensor.s.i32.global(ptr nonnull readonly captures(none) %2, i16 2, ptr nonnull readonly captures(none) %47, i8 0) #21
  %51 = bitcast ptr addrspace(1) %50 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %47)
  store float 4.200000e+01, ptr addrspace(1) %51, align 4, !tbaa !123
  br label %if.end19

if.end19:                                         ; preds = %if.end.i100, %if.end
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %lt)
  %52 = bitcast ptr %lt to ptr
  %53 = bitcast ptr %ref.tmp.i194 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %53) #17
  %arrayinit.begin.i196 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i194, i64 0, i32 0, i64 0
  store i32 8, ptr %arrayinit.begin.i196, align 4, !tbaa !117
  %arrayinit.element.i197 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i194, i64 0, i32 0, i64 1
  store i32 8, ptr %arrayinit.element.i197, align 4, !tbaa !117
  %54 = bitcast ptr %ref.tmp6.i195 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %54) #17
  %arrayinit.begin8.i198 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i195, i64 0, i32 0, i64 0
  store i32 1, ptr %arrayinit.begin8.i198, align 4, !tbaa !117
  %arrayinit.element10.i200 = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i195, i64 0, i32 0, i64 1
  store i32 8, ptr %arrayinit.element10.i200, align 4, !tbaa !117
  call void @air.init_strided_private_tensor.i32.local(ptr nonnull writeonly captures(none) %52, i16 2, ptr addrspace(3) readnone @_ZZ14inline_stridedPU9MTLdevicefS0_N5metal6tensorIU9MTLdeviceDhNS1_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS1_13tensor_handleEJEEEPU14MTLthreadgroupDhjE5local, ptr nonnull readonly captures(none) %53, ptr nonnull readonly captures(none) %54, i8 0) #21
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %54) #17
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %53) #17
  %55 = tail call fast float @air.convert.f.f32.u.i32(i32 %i) #18
  %rem21 = and i32 %i, 7
  %div22182 = lshr i32 %i, 3
  %56 = bitcast ptr %idxs.i202 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %56)
  %57 = getelementptr inbounds [2 x i32], ptr %idxs.i202, i64 0, i64 0
  store i32 %rem21, ptr %57, align 4, !tbaa !117
  %58 = getelementptr inbounds [2 x i32], ptr %idxs.i202, i64 0, i64 1
  store i32 %div22182, ptr %58, align 4, !tbaa !117
  %59 = call ptr addrspace(3) @air.get_data_pointer_typed_private_tensor.s.i32.local(ptr nonnull readonly captures(none) %52, i16 2, ptr nonnull readonly captures(none) %56, i8 0) #21
  %60 = bitcast ptr addrspace(3) %59 to ptr addrspace(3)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %56)
  store float %55, ptr addrspace(3) %60, align 4, !tbaa !123
  tail call void @air.wg.barrier(i32 2, i32 1) #22
  %cmp24 = icmp ult i32 %i, 32
  br i1 %cmp24, label %if.then25, label %if.end32

if.then25:                                        ; preds = %if.end19
  %61 = bitcast ptr %idxs.i203 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %61)
  %62 = getelementptr inbounds [2 x i32], ptr %idxs.i203, i64 0, i64 0
  store i32 %div22182, ptr %62, align 4, !tbaa !117
  %63 = getelementptr inbounds [2 x i32], ptr %idxs.i203, i64 0, i64 1
  store i32 %rem21, ptr %63, align 4, !tbaa !117
  %64 = call ptr addrspace(3) @air.get_data_pointer_typed_private_tensor.s.i32.local(ptr nonnull readonly captures(none) %52, i16 2, ptr nonnull readonly captures(none) %61, i8 0) #21
  %65 = bitcast ptr addrspace(3) %64 to ptr addrspace(3)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %61)
  %66 = load float, ptr addrspace(3) %65, align 4, !tbaa !123
  %add29 = add nuw nsw i32 %i, 16
  %idxprom30 = zext i32 %add29 to i64
  %arrayidx31 = getelementptr inbounds float, ptr addrspace(1) %q, i64 %idxprom30
  store float %66, ptr addrspace(1) %arrayidx31, align 4, !tbaa !123, !alias.scope !132, !noalias !135
  br label %if.end32

if.end32:                                         ; preds = %if.then25, %if.end19
  br i1 %cmp6, label %if.end.i133, label %if.end40

if.end.i133:                                      ; preds = %if.end32
  %67 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %a.0, i16 2, i16 0) #21, !alias.scope !141, !noalias !142
  %mul36 = mul nsw i32 %67, 1000
  %68 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %a.0, i16 2, i16 1) #21, !alias.scope !141, !noalias !142
  %add38 = add nsw i32 %mul36, %68
  %69 = tail call fast float @air.convert.f.f32.s.i32(i32 %add38) #18
  %arrayidx39 = getelementptr inbounds float, ptr addrspace(1) %q, i64 48
  store float %69, ptr addrspace(1) %arrayidx39, align 4, !tbaa !123, !alias.scope !132, !noalias !135
  br label %if.end40

if.end40:                                         ; preds = %if.end.i133, %if.end32
  %70 = tail call fast half @air.convert.f.f16.u.i32(i32 %i) #18
  %71 = bitcast ptr %idxs.i204 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %71)
  %72 = getelementptr inbounds [2 x i32], ptr %idxs.i204, i64 0, i64 0
  store i32 %i, ptr %72, align 4, !tbaa !117
  %73 = getelementptr inbounds [2 x i32], ptr %idxs.i204, i64 0, i64 1
  store i32 1, ptr %73, align 4, !tbaa !117
  %74 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %a.0, i16 2, ptr nonnull readonly captures(none) %71, i8 1) #21
  %75 = bitcast ptr addrspace(1) %74 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %71)
  store half %70, ptr addrspace(1) %75, align 2, !tbaa !128
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %lt) #17
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %big) #17
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %s) #17
  ret void
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal6tensorIU9MTLdevicefNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEvE4rankEv() #23
  %conv = trunc i64 %call to i16
  %0 = tail call i16 @air.get_descriptor_size_tensor(i16 %conv, i16 4) #18
  %conv1 = zext i16 %0 to i64
  ret i64 %conv1
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupfNS_7extentsIiJLm8ELm8EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm8ELm8EEEEvE4rankEv() #23
  %conv = trunc i64 %call to i16
  %0 = tail call i16 @air.get_descriptor_size_tensor(i16 %conv, i16 4) #18
  %conv1 = zext i16 %0 to i64
  ret i64 %conv1
}

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare void @air.init_strided_private_tensor.i32.global(ptr writeonly captures(none), i16, ptr addrspace(1) readnone, ptr readonly captures(none), ptr readonly captures(none), i8) local_unnamed_addr #7

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare ptr addrspace(1) @air.get_data_pointer_typed_private_tensor.s.i32.global(ptr readonly captures(none), i16, ptr readonly captures(none), i8) local_unnamed_addr #7

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare i32 @air.get_stride_private_tensor.i32(ptr readonly captures(none), i16, i16) local_unnamed_addr #7

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare i32 @air.get_extent_private_tensor.i32(ptr readonly captures(none), i16, i16) local_unnamed_addr #7

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare void @air.slice_private_tensor_private_tensor.s.i32(ptr writeonly captures(none), ptr readonly captures(none), i16, ptr readonly captures(none), ptr readonly captures(none)) local_unnamed_addr #7

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare void @air.init_strided_private_tensor.i32.local(ptr writeonly captures(none), i16, ptr addrspace(3) readnone, ptr readonly captures(none), ptr readonly captures(none), i8) local_unnamed_addr #7

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare float @air.convert.f.f32.u.i32(i32) local_unnamed_addr #3

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare ptr addrspace(3) @air.get_data_pointer_typed_private_tensor.s.i32.local(ptr readonly captures(none), i16, ptr readonly captures(none), i8) local_unnamed_addr #7

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #8

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none), i16, i16) local_unnamed_addr #7

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare half @air.convert.f.f16.u.i32(i32) local_unnamed_addr #3

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), i8) local_unnamed_addr #7

; Function Attrs: mustprogress nounwind
define internal fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm8ELm8EEEEvE4rankEv() unnamed_addr #9 align 2 {
entry:
  ret i64 2
}

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare i16 @air.get_descriptor_size_tensor(i16, i16) local_unnamed_addr #3

; Function Attrs: mustprogress nounwind
define internal fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEvE4rankEv() unnamed_addr #9 align 2 {
entry:
  ret i64 2
}

; Function Attrs: convergent nounwind
define void @mm_bi8(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul5 = shl i32 %1, 5
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul11 = shl i32 %4, 5
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %mul.i.i.i = shl i32 %8, 1
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647ELb0ELb0ELb0ELNS1_4modeE1EEE, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_b16_dv_i8_dv_b16(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %mul.i.i.i) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_b16_dv_i8_dv_b16(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define void @mm_f32(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul5 = shl i32 %1, 5
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul8 = shl i32 %4, 5
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul8, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul8, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %mul.i.i.i = shl i32 %8, 1
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647ELb0ELb1ELb0ELNS1_4modeE1EEE, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_f32_dv_f32_dv_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %mul.i.i.i) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_f32_dv_f32_dv_f32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define void @mm_h4(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul5 = shl i32 %1, 6
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul11 = shl i32 %4, 5
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %mul.i.i.i = shl i32 %8, 2
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi64ELi32ELi2147483647EEE, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %mul.i.i.i) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define void @mm_hb(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul5 = shl i32 %1, 4
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul11 = shl i32 %4, 4
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi16ELi16ELi2147483647EEE, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_b16_dv_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %8) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_b16_dv_f32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define void @mm_hu4(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul5 = shl i32 %1, 4
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul8 = shl i32 %4, 5
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul8, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul8, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi16ELi32ELi2147483647ELb0ELb1EEE, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_ui4_dv_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %8) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_ui4_dv_f32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define void @mm_i8(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul5 = shl i32 %1, 5
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul11 = shl i32 %4, 4
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi16ELi2147483647ELb0ELb0ELb0ELNS1_4modeE1EEE, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_i8_dv_i8_dv_i32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %8) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_i8_dv_i8_dv_i32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define void @mm_i8i4(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul5 = shl i32 %1, 5
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul11 = shl i32 %4, 5
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647EEE.1, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_i8_dv_i4_dv_i32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %8) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_i8_dv_i4_dv_i32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define void @mm_small(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul5 = shl i32 %1, 3
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul11 = shl i32 %4, 4
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi8ELi16ELi16EEE, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %8) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent nounwind
define void @mm_st(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul5 = shl i32 %1, 2
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul8 = shl i32 %4, 3
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul8, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul8, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %8) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %8, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi4ELi8ELi16ELb0ELb1ELb0ELNS1_4modeE1EEE, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_single_thread_dv_f16_dv_f16_dv_f16(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %8) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_single_thread_dv_f16_dv_f16_dv_f16(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define void @mm_tl(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul = shl i32 %1, 5
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul11 = shl i32 %4, 5
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647ELb1ELb0ELb0ELNS1_4modeE1EEE, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f16(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %8) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f16(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define void @mm_tltr(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul = mul i32 %1, 48
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul8 = shl i32 %4, 5
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul8, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul8, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %mul.i.i.i = shl i32 %8, 1
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi48ELi32ELi32ELb1ELb1EEE, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_b16_dv_b16_dv_b16(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %mul.i.i.i) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_b16_dv_b16_dv_b16(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define void @mm_u8(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul5 = shl i32 %1, 4
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul8 = shl i32 %4, 5
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul8, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul8, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %mul.i.i.i = shl i32 %8, 1
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi16ELi32ELi2147483647ELb0ELb1EEE.2, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_ui8_dv_ui8_dv_i32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %mul.i.i.i) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_ui8_dv_ui8_dv_i32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent nounwind
define void @mm_wide(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) %c.0, <2 x i32> noundef %g) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %l = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %o = alloca %"struct.metal::tensor.5", align 8
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %0) #17
  %1 = extractelement <2 x i32> %g, i64 1
  %mul5 = mul i32 %1, 96
  %.fca.0.0.0.0.gep22 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep22, align 8
  %.fca.0.0.0.1.gep24 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep24, align 4
  %2 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %a.0, ptr %2, align 8
  %3 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #17
  %4 = extractelement <2 x i32> %g, i64 0
  %mul11 = mul i32 %4, 80
  %.fca.0.0.0.0.gep18 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep18, align 8
  %.fca.0.0.0.1.gep20 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep20, align 4
  %5 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %5, align 8
  %6 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul11, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul5, ptr %.fca.0.0.0.1.gep, align 4
  %7 = getelementptr inbounds %"struct.metal::tensor.5", ptr %o, i64 0, i32 1
  store ptr addrspace(1) %c.0, ptr %7, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi96ELi80ELi2147483647EEE, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 1, ptr noundef nonnull %3, i32 noundef 1, ptr noundef nonnull %6, i32 noundef 1, i32 noundef %8) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %0) #17
  ret void
}

; Function Attrs: mustprogress nounwind willreturn
define void @argbuf(ptr addrspace(2) noundef align 8 dereferenceable(24) "air-buffer-no-alias" %s, <2 x i32> noundef %g) local_unnamed_addr #11 {
entry:
  %idxs.i21 = alloca [2 x i32], align 4
  %idxs.i = alloca [2 x i32], align 4
  %0 = extractelement <2 x i32> %g, i64 1
  %1 = extractelement <2 x i32> %g, i64 0
  %2 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %2)
  %3 = getelementptr inbounds %struct.Args, ptr addrspace(2) %s, i64 0, i32 0, i32 0
  %4 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 %0, ptr %4, align 4, !tbaa !117
  %5 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 %1, ptr %5, align 4, !tbaa !117
  %6 = load ptr addrspace(1), ptr addrspace(2) %3, align 8, !tbaa !143, !alias.scope !145
  %7 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %6, i16 2, ptr nonnull readonly captures(none) %2, i8 0) #21
  %8 = bitcast ptr addrspace(1) %7 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %2)
  %9 = load float, ptr addrspace(1) %8, align 4, !tbaa !123
  %p = getelementptr inbounds %struct.Args, ptr addrspace(2) %s, i64 0, i32 1
  %10 = load ptr addrspace(1), ptr addrspace(2) %p, align 8, !tbaa !148, !alias.scope !145
  %idxprom = zext i32 %1 to i64
  %arrayidx = getelementptr inbounds float, ptr addrspace(1) %10, i64 %idxprom
  %11 = load float, ptr addrspace(1) %arrayidx, align 4, !tbaa !123
  %12 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %6, i16 2, i16 0) #21
  %add = fadd fast float %11, %9
  %13 = tail call fast float @air.convert.f.f32.s.i32(i32 %12) #18
  %add3 = fadd fast float %add, %13
  %conv = fptrunc float %add3 to half
  %14 = bitcast ptr %idxs.i21 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %14)
  %15 = getelementptr inbounds %struct.Args, ptr addrspace(2) %s, i64 0, i32 2, i32 0
  %16 = getelementptr inbounds [2 x i32], ptr %idxs.i21, i64 0, i64 0
  store i32 %1, ptr %16, align 4, !tbaa !117
  %17 = getelementptr inbounds [2 x i32], ptr %idxs.i21, i64 0, i64 1
  store i32 %0, ptr %17, align 4, !tbaa !117
  %18 = load ptr addrspace(1), ptr addrspace(2) %15, align 8, !tbaa !111, !alias.scope !145
  %19 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %18, i16 2, ptr nonnull readonly captures(none) %14, i8 1) #21
  %20 = bitcast ptr addrspace(1) %19 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %14)
  store half %conv, ptr addrspace(1) %20, align 2, !tbaa !128
  ret void
}

; Function Attrs: convergent nounwind
define void @argbuf_mm(ptr addrspace(2) noundef readonly align 8 captures(none) dereferenceable(24) "air-buffer-no-alias" %s, ptr addrspace(1) %w.0, i32 noundef %i) local_unnamed_addr #0 {
entry:
  %idxs.i = alloca [2 x i32], align 4
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %w = alloca %"struct.metal::tensor.0", align 8
  %l = alloca %"struct.metal::tensor.0", align 8
  %o = alloca %"struct.metal::tensor.0", align 8
  %_t = getelementptr inbounds %"struct.metal::tensor.0", ptr %w, i64 0, i32 0
  store ptr addrspace(1) %w.0, ptr %_t, align 8, !tbaa !111
  %0 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %0) #17
  %b = getelementptr inbounds %struct.Args, ptr addrspace(2) %s, i64 0, i32 2
  %1 = bitcast ptr addrspace(2) %b to ptr addrspace(2)
  %2 = bitcast ptr %l to ptr
  %3 = load i64, ptr addrspace(2) %1, align 8, !alias.scope !151, !noalias !154
  store i64 %3, ptr %2, align 8
  %4 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4) #17
  %5 = bitcast ptr addrspace(2) %s to ptr addrspace(2)
  %6 = bitcast ptr %o to ptr
  %7 = load i64, ptr addrspace(2) %5, align 8, !alias.scope !151, !noalias !154
  store i64 %7, ptr %6, align 8
  %8 = tail call i32 @air.get_simdgroup_size.i32() #18
  %9 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %9) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %9, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi16ELi16ELi2147483647EEE.3, i64 20, i1 false) #17, !tbaa.struct !116
  %10 = bitcast ptr %w to ptr
  call void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %0, i32 noundef 0, ptr noundef nonnull %10, i32 noundef 0, ptr noundef nonnull %4, i32 noundef 0, i32 noundef %8) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %9) #17
  call void @air.simdgroup.barrier(i32 1, i32 4) #22
  %and = and i32 %i, 15
  %shr = lshr i32 %i, 4
  %11 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %11)
  %12 = getelementptr inbounds %"struct.metal::tensor.0", ptr %o, i64 0, i32 0
  %13 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 %and, ptr %13, align 4, !tbaa !117
  %14 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 %shr, ptr %14, align 4, !tbaa !117
  %15 = load ptr addrspace(1), ptr %12, align 8, !tbaa !143
  %16 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %15, i16 2, ptr nonnull readonly captures(none) %11, i8 0) #21
  %17 = bitcast ptr addrspace(1) %16 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %11)
  %18 = load float, ptr addrspace(1) %17, align 4, !tbaa !123
  %p = getelementptr inbounds %struct.Args, ptr addrspace(2) %s, i64 0, i32 1
  %19 = load ptr addrspace(1), ptr addrspace(2) %p, align 8, !tbaa !148, !alias.scope !151, !noalias !154
  %idxprom = zext i32 %i to i64
  %arrayidx = getelementptr inbounds float, ptr addrspace(1) %19, i64 %idxprom
  store float %18, ptr addrspace(1) %arrayidx, align 4, !tbaa !123
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4) #17
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %0) #17
  ret void
}

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.simdgroup.barrier(i32, i32) local_unnamed_addr #8

; Function Attrs: nounwind
define void @views(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %q, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %f, ptr addrspace(1) %n.0, i32 noundef %i) local_unnamed_addr #12 {
entry:
  %idxs.i301 = alloca [2 x i32], align 4
  %idxs.i296 = alloca [2 x i32], align 4
  %idxs.i295 = alloca [2 x i32], align 4
  %idxs.i293 = alloca [2 x i32], align 4
  %idxs.i291 = alloca [2 x i32], align 4
  %idxs.i289 = alloca [3 x i32], align 4
  %idxs.i288 = alloca [2 x i16], align 2
  %idxs.i287 = alloca [3 x i32], align 4
  %idxs.i286 = alloca [3 x i32], align 4
  %idxs.i278 = alloca [3 x i32], align 4
  %idxs.i271 = alloca [3 x i32], align 4
  %idxs.i = alloca [3 x i32], align 4
  %cmp = icmp eq i32 %i, 0
  br i1 %cmp, label %for.body, label %if.end

for.cond.cleanup:                                 ; preds = %for.body
  %0 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %a.0, i16 3, i16 0) #21, !alias.scope !156, !noalias !159
  %sub.i143 = add i32 %0, -1
  %arrayidx13 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 6
  store i32 %sub.i143, ptr addrspace(1) %arrayidx13, align 4, !tbaa !117, !alias.scope !164, !noalias !165
  %1 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %a.0, i16 3, i16 1) #21, !alias.scope !156, !noalias !159
  %sub.i130 = add i32 %1, -2
  %arrayidx15 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 7
  store i32 %sub.i130, ptr addrspace(1) %arrayidx15, align 4, !tbaa !117, !alias.scope !164, !noalias !165
  %2 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %a.0, i16 3, i16 2) #21, !alias.scope !156, !noalias !159
  %sub.i118 = add i32 %2, -1
  %arrayidx17 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 8
  store i32 %sub.i118, ptr addrspace(1) %arrayidx17, align 4, !tbaa !117, !alias.scope !164, !noalias !165
  %arrayidx19 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 9
  store i32 2, ptr addrspace(1) %arrayidx19, align 4, !tbaa !117, !alias.scope !164, !noalias !165
  %3 = tail call i32 @air.get_stride_global_tensor.i32(ptr addrspace(1) readonly captures(none) %a.0, i16 3, i16 2) #21, !alias.scope !156, !noalias !159
  %arrayidx21 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 10
  store i32 %3, ptr addrspace(1) %arrayidx21, align 4, !tbaa !117, !alias.scope !164, !noalias !165
  %4 = tail call i1 @air.is_null_global_tensor(ptr addrspace(1) readonly captures(none) %a.0) #24, !alias.scope !156, !noalias !159
  %conv23 = zext i1 %4 to i32
  %arrayidx24 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 11
  store i32 %conv23, ptr addrspace(1) %arrayidx24, align 4, !tbaa !117, !alias.scope !164, !noalias !165
  %5 = tail call i16 @air.get_extent_global_tensor.i16(ptr addrspace(1) readonly captures(none) %n.0, i16 2, i16 0) #21, !alias.scope !166, !noalias !167
  %conv26 = sext i16 %5 to i32
  %arrayidx27 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 12
  store i32 %conv26, ptr addrspace(1) %arrayidx27, align 4, !tbaa !117, !alias.scope !164, !noalias !165
  %6 = tail call i16 @air.get_stride_global_tensor.i16(ptr addrspace(1) readonly captures(none) %n.0, i16 2, i16 1) #21, !alias.scope !166, !noalias !167
  %conv29 = sext i16 %6 to i32
  %arrayidx30 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 13
  store i32 %conv29, ptr addrspace(1) %arrayidx30, align 4, !tbaa !117, !alias.scope !164, !noalias !165
  %7 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 12, ptr nonnull %7)
  %8 = getelementptr inbounds [3 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 1, ptr %8, align 4, !tbaa !117
  %9 = getelementptr inbounds [3 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 2, ptr %9, align 4, !tbaa !117
  %10 = getelementptr inbounds [3 x i32], ptr %idxs.i, i64 0, i64 2
  store i32 1, ptr %10, align 4, !tbaa !117
  %11 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %a.0, i16 3, ptr nonnull readonly captures(none) %7, i8 0) #21
  %12 = bitcast ptr addrspace(1) %11 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 12, ptr nonnull %7)
  %13 = load float, ptr addrspace(1) %12, align 4, !tbaa !123
  store float %13, ptr addrspace(1) %f, align 4, !tbaa !123, !alias.scope !168, !noalias !169
  %14 = bitcast ptr %idxs.i271 to ptr
  call void @llvm.lifetime.start.p0(i64 12, ptr nonnull %14)
  %15 = getelementptr inbounds [3 x i32], ptr %idxs.i271, i64 0, i64 0
  store i32 1, ptr %15, align 4, !tbaa !117
  %16 = getelementptr inbounds [3 x i32], ptr %idxs.i271, i64 0, i64 1
  store i32 2, ptr %16, align 4, !tbaa !117
  %17 = getelementptr inbounds [3 x i32], ptr %idxs.i271, i64 0, i64 2
  store i32 1, ptr %17, align 4, !tbaa !117
  %18 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %a.0, i16 3, ptr nonnull readonly captures(none) %14, i8 0) #21
  %19 = bitcast ptr addrspace(1) %18 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 12, ptr nonnull %14)
  %20 = load float, ptr addrspace(1) %19, align 4, !tbaa !123
  %arrayidx34 = getelementptr inbounds float, ptr addrspace(1) %f, i64 1
  store float %20, ptr addrspace(1) %arrayidx34, align 4, !tbaa !123, !alias.scope !168, !noalias !169
  %21 = bitcast ptr %idxs.i278 to ptr
  call void @llvm.lifetime.start.p0(i64 12, ptr nonnull %21)
  %22 = getelementptr inbounds [3 x i32], ptr %idxs.i278, i64 0, i64 0
  store i32 3, ptr %22, align 4, !tbaa !117
  %23 = getelementptr inbounds [3 x i32], ptr %idxs.i278, i64 0, i64 1
  store i32 3, ptr %23, align 4, !tbaa !117
  %24 = getelementptr inbounds [3 x i32], ptr %idxs.i278, i64 0, i64 2
  store i32 1, ptr %24, align 4, !tbaa !117
  %25 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %a.0, i16 3, ptr nonnull readonly captures(none) %21, i8 0) #21
  %26 = bitcast ptr addrspace(1) %25 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 12, ptr nonnull %21)
  %27 = load float, ptr addrspace(1) %26, align 4, !tbaa !123
  %arrayidx36 = getelementptr inbounds float, ptr addrspace(1) %f, i64 2
  store float %27, ptr addrspace(1) %arrayidx36, align 4, !tbaa !123, !alias.scope !168, !noalias !169
  %28 = bitcast ptr %idxs.i286 to ptr
  call void @llvm.lifetime.start.p0(i64 12, ptr nonnull %28)
  %29 = getelementptr inbounds [3 x i32], ptr %idxs.i286, i64 0, i64 0
  store i32 99, ptr %29, align 4, !tbaa !117
  %30 = getelementptr inbounds [3 x i32], ptr %idxs.i286, i64 0, i64 1
  store i32 0, ptr %30, align 4, !tbaa !117
  %31 = getelementptr inbounds [3 x i32], ptr %idxs.i286, i64 0, i64 2
  store i32 0, ptr %31, align 4, !tbaa !117
  %32 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %a.0, i16 3, ptr nonnull readonly captures(none) %28, i8 0) #21
  %33 = bitcast ptr addrspace(1) %32 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 12, ptr nonnull %28)
  %34 = load float, ptr addrspace(1) %33, align 4, !tbaa !123
  %arrayidx38 = getelementptr inbounds float, ptr addrspace(1) %f, i64 3
  store float %34, ptr addrspace(1) %arrayidx38, align 4, !tbaa !123, !alias.scope !168, !noalias !169
  %35 = bitcast ptr %idxs.i287 to ptr
  call void @llvm.lifetime.start.p0(i64 12, ptr nonnull %35)
  %36 = getelementptr inbounds [3 x i32], ptr %idxs.i287, i64 0, i64 0
  store i32 -1, ptr %36, align 4, !tbaa !117
  %37 = getelementptr inbounds [3 x i32], ptr %idxs.i287, i64 0, i64 1
  store i32 0, ptr %37, align 4, !tbaa !117
  %38 = getelementptr inbounds [3 x i32], ptr %idxs.i287, i64 0, i64 2
  store i32 0, ptr %38, align 4, !tbaa !117
  %39 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %a.0, i16 3, ptr nonnull readonly captures(none) %35, i8 0) #21
  %40 = bitcast ptr addrspace(1) %39 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 12, ptr nonnull %35)
  %41 = load float, ptr addrspace(1) %40, align 4, !tbaa !123
  %arrayidx40 = getelementptr inbounds float, ptr addrspace(1) %f, i64 4
  store float %41, ptr addrspace(1) %arrayidx40, align 4, !tbaa !123, !alias.scope !168, !noalias !169
  %42 = bitcast ptr %idxs.i288 to ptr
  call void @llvm.lifetime.start.p0(i64 4, ptr nonnull %42)
  %43 = getelementptr inbounds [2 x i16], ptr %idxs.i288, i64 0, i64 0
  store i16 2, ptr %43, align 2, !tbaa !170
  %44 = getelementptr inbounds [2 x i16], ptr %idxs.i288, i64 0, i64 1
  store i16 1, ptr %44, align 2, !tbaa !170
  %45 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i16.global(ptr addrspace(1) readonly captures(none) %n.0, i16 2, ptr nonnull readonly captures(none) %42, i8 0) #21
  %46 = bitcast ptr addrspace(1) %45 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 4, ptr nonnull %42)
  %47 = load float, ptr addrspace(1) %46, align 4, !tbaa !123
  %arrayidx42 = getelementptr inbounds float, ptr addrspace(1) %f, i64 5
  store float %47, ptr addrspace(1) %arrayidx42, align 4, !tbaa !123, !alias.scope !168, !noalias !169
  %48 = bitcast ptr %idxs.i289 to ptr
  call void @llvm.lifetime.start.p0(i64 12, ptr nonnull %48)
  %49 = getelementptr inbounds [3 x i32], ptr %idxs.i289, i64 0, i64 0
  store i32 1, ptr %49, align 4, !tbaa !117
  %50 = getelementptr inbounds [3 x i32], ptr %idxs.i289, i64 0, i64 1
  store i32 1, ptr %50, align 4, !tbaa !117
  %51 = getelementptr inbounds [3 x i32], ptr %idxs.i289, i64 0, i64 2
  store i32 0, ptr %51, align 4, !tbaa !117
  %52 = call fast <3 x float> @air.load_aligned_global_tensor.s.i32.global.v3f32(ptr addrspace(1) readonly captures(none) %a.0, i16 3, ptr nonnull readonly captures(none) %48, ptr readonly captures(none) null, i16 16) #25
  call void @llvm.lifetime.end.p0(i64 12, ptr nonnull %48)
  %53 = extractelement <3 x float> %52, i64 0
  %arrayidx44 = getelementptr inbounds float, ptr addrspace(1) %f, i64 6
  store float %53, ptr addrspace(1) %arrayidx44, align 4, !tbaa !123, !alias.scope !168, !noalias !169
  %54 = extractelement <3 x float> %52, i64 1
  %arrayidx45 = getelementptr inbounds float, ptr addrspace(1) %f, i64 7
  store float %54, ptr addrspace(1) %arrayidx45, align 4, !tbaa !123, !alias.scope !168, !noalias !169
  %55 = extractelement <3 x float> %52, i64 2
  %arrayidx46 = getelementptr inbounds float, ptr addrspace(1) %f, i64 8
  store float %55, ptr addrspace(1) %arrayidx46, align 4, !tbaa !123, !alias.scope !168, !noalias !169
  %56 = bitcast ptr %idxs.i291 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %56)
  %57 = getelementptr inbounds [2 x i32], ptr %idxs.i291, i64 0, i64 0
  store i32 1, ptr %57, align 4, !tbaa !117
  %58 = getelementptr inbounds [2 x i32], ptr %idxs.i291, i64 0, i64 1
  store i32 1, ptr %58, align 4, !tbaa !117
  call void @air.store_aligned_global_tensor.s.i32.global.v2f16(ptr addrspace(1) readonly captures(none) %b.0, i16 2, ptr nonnull readonly captures(none) %56, ptr readonly captures(none) null, <2 x half> <half 0xH4700, half 0xH4800>, i16 4) #25
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %56)
  %59 = bitcast ptr %idxs.i293 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %59)
  %60 = getelementptr inbounds [2 x i32], ptr %idxs.i293, i64 0, i64 0
  store i32 3, ptr %60, align 4, !tbaa !117
  %61 = getelementptr inbounds [2 x i32], ptr %idxs.i293, i64 0, i64 1
  store i32 0, ptr %61, align 4, !tbaa !117
  call void @air.store_aligned_global_tensor.s.i32.global.v4f16(ptr addrspace(1) readonly captures(none) %b.0, i16 2, ptr nonnull readonly captures(none) %59, ptr readonly captures(none) null, <4 x half> <half 0xH3C00, half 0xH4000, half 0xH4200, half 0xH4400>, i16 8) #25
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %59)
  %62 = bitcast ptr %idxs.i295 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %62)
  %63 = getelementptr inbounds [2 x i32], ptr %idxs.i295, i64 0, i64 0
  store i32 -1, ptr %63, align 4, !tbaa !117
  %64 = getelementptr inbounds [2 x i32], ptr %idxs.i295, i64 0, i64 1
  store i32 0, ptr %64, align 4, !tbaa !117
  %65 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %b.0, i16 2, ptr nonnull readonly captures(none) %62, i8 1) #21
  %66 = bitcast ptr addrspace(1) %65 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %62)
  store half 0xH52E0, ptr addrspace(1) %66, align 2, !tbaa !128
  %67 = bitcast ptr %idxs.i296 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %67)
  %68 = getelementptr inbounds [2 x i32], ptr %idxs.i296, i64 0, i64 0
  store i32 0, ptr %68, align 4, !tbaa !117
  %69 = getelementptr inbounds [2 x i32], ptr %idxs.i296, i64 0, i64 1
  store i32 9, ptr %69, align 4, !tbaa !117
  %70 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %b.0, i16 2, ptr nonnull readonly captures(none) %67, i8 1) #21
  %71 = bitcast ptr addrspace(1) %70 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %67)
  store half 0xH52E0, ptr addrspace(1) %71, align 2, !tbaa !128
  %72 = bitcast ptr %idxs.i301 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %72)
  %73 = getelementptr inbounds [2 x i32], ptr %idxs.i301, i64 0, i64 0
  store i32 3, ptr %73, align 4, !tbaa !117
  %74 = getelementptr inbounds [2 x i32], ptr %idxs.i301, i64 0, i64 1
  store i32 2, ptr %74, align 4, !tbaa !117
  %75 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %b.0, i16 2, ptr nonnull readonly captures(none) %72, i8 1) #21
  %76 = bitcast ptr addrspace(1) %75 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %72)
  store half 0xH4880, ptr addrspace(1) %76, align 2, !tbaa !128
  br label %if.end

for.body:                                         ; preds = %for.body, %entry
  %d.0456 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %conv = zext i32 %d.0456 to i64
  %conv6.i = trunc i32 %d.0456 to i16
  %77 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %a.0, i16 3, i16 %conv6.i) #21, !alias.scope !156, !noalias !159
  %arrayidx = getelementptr inbounds i32, ptr addrspace(1) %q, i64 %conv
  store i32 %77, ptr addrspace(1) %arrayidx, align 4, !tbaa !117, !alias.scope !164, !noalias !165
  %78 = tail call i32 @air.get_stride_global_tensor.i32(ptr addrspace(1) readonly captures(none) %a.0, i16 3, i16 %conv6.i) #21, !alias.scope !156, !noalias !159
  %add = add nuw nsw i32 %d.0456, 3
  %idxprom8 = zext i32 %add to i64
  %arrayidx9 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 %idxprom8
  store i32 %78, ptr addrspace(1) %arrayidx9, align 4, !tbaa !117, !alias.scope !164, !noalias !165
  %inc = add nuw nsw i32 %d.0456, 1
  %exitcond.not = icmp eq i32 %inc, 3
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !172

if.end:                                           ; preds = %for.cond.cleanup, %entry
  ret void
}

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare i32 @air.get_stride_global_tensor.i32(ptr addrspace(1) readonly captures(none), i16, i16) local_unnamed_addr #7

; Function Attrs: mustprogress nofree nounwind willreturn memory(argmem: read)
declare i1 @air.is_null_global_tensor(ptr addrspace(1) readonly captures(none)) local_unnamed_addr #13

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare i16 @air.get_extent_global_tensor.i16(ptr addrspace(1) readonly captures(none), i16, i16) local_unnamed_addr #7

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare i16 @air.get_stride_global_tensor.i16(ptr addrspace(1) readonly captures(none), i16, i16) local_unnamed_addr #7

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i16.global(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), i8) local_unnamed_addr #7

; Function Attrs: mustprogress nounwind willreturn
declare <3 x float> @air.load_aligned_global_tensor.s.i32.global.v3f32(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), ptr readonly captures(none), i16) local_unnamed_addr #14

; Function Attrs: mustprogress nounwind willreturn
declare void @air.store_aligned_global_tensor.s.i32.global.v2f16(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), ptr readonly captures(none), <2 x half>, i16) local_unnamed_addr #14

; Function Attrs: mustprogress nounwind willreturn
declare void @air.store_aligned_global_tensor.s.i32.global.v4f16(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), ptr readonly captures(none), <4 x half>, i16) local_unnamed_addr #14

; Function Attrs: convergent nounwind
define <4 x half> @frag_mm(ptr addrspace(1) %a.0, ptr addrspace(1) %b.0) local_unnamed_addr #10 {
entry:
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %ref.tmp.i26 = alloca %"struct.metal::array", align 4
  %ref.tmp6.i = alloca %"struct.metal::array", align 4
  %a = alloca %"struct.metal::tensor.0", align 8
  %b = alloca %"struct.metal::tensor.0", align 8
  %o = alloca i64, align 8
  %0 = tail call fastcc i64 @_ZN5metal6tensorIDhNS_7extentsIiJLm1ELm4EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() #17
  %ot = alloca i8, i64 %0, align 8
  %_t = getelementptr inbounds %"struct.metal::tensor.0", ptr %a, i64 0, i32 0
  store ptr addrspace(1) %a.0, ptr %_t, align 8, !tbaa !111
  %_t2 = getelementptr inbounds %"struct.metal::tensor.0", ptr %b, i64 0, i32 0
  store ptr addrspace(1) %b.0, ptr %_t2, align 8, !tbaa !111
  %1 = bitcast ptr %o to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #17
  store i64 0, ptr %o, align 8
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %ot)
  %2 = bitcast ptr %o to ptr
  %tmpcast = bitcast ptr %o to ptr
  %3 = bitcast ptr %ot to ptr
  %4 = bitcast ptr %ref.tmp.i26 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4) #17
  %arrayinit.begin.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i26, i64 0, i32 0, i64 0
  store i32 1, ptr %arrayinit.begin.i, align 4, !tbaa !117
  %arrayinit.element.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i26, i64 0, i32 0, i64 1
  store i32 4, ptr %arrayinit.element.i, align 4, !tbaa !117
  %5 = bitcast ptr %ref.tmp6.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #17
  %arrayinit.begin8.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 0
  store i32 1, ptr %arrayinit.begin8.i, align 4, !tbaa !117
  %arrayinit.element10.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 1
  store i32 1, ptr %arrayinit.element10.i, align 4, !tbaa !117
  call void @air.init_strided_private_tensor.i32.private(ptr nonnull writeonly captures(none) %3, i16 2, ptr nonnull readnone %1, ptr nonnull readonly captures(none) %4, ptr nonnull readonly captures(none) %5, i8 1) #21
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #17
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4) #17
  %6 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %6) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %6, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi4ELi1ELi16EEE, i64 20, i1 false) #17, !tbaa.struct !116
  %7 = bitcast ptr %a to ptr
  %8 = bitcast ptr %b to ptr
  call void @__tensorops_impl_matmul2d_op_run_single_thread_dv_f16_dv_f16_th_f16(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %7, i32 noundef 0, ptr noundef nonnull %8, i32 noundef 0, ptr noundef nonnull %ot, i32 noundef 2) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %6) #17
  %9 = load half, ptr %2, align 8, !tbaa !128
  %vecinit = insertelement <4 x half> undef, half %9, i64 0
  %arrayidx3 = getelementptr inbounds [4 x half], ptr %tmpcast, i64 0, i64 1
  %10 = load half, ptr %arrayidx3, align 2, !tbaa !128
  %vecinit4 = insertelement <4 x half> %vecinit, half %10, i64 1
  %arrayidx5 = getelementptr inbounds [4 x half], ptr %tmpcast, i64 0, i64 2
  %11 = load half, ptr %arrayidx5, align 4, !tbaa !128
  %vecinit6 = insertelement <4 x half> %vecinit4, half %11, i64 2
  %arrayidx7 = getelementptr inbounds [4 x half], ptr %tmpcast, i64 0, i64 3
  %12 = load half, ptr %arrayidx7, align 2, !tbaa !128
  %vecinit8 = insertelement <4 x half> %vecinit6, half %12, i64 3
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %ot) #17
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #17
  ret <4 x half> %vecinit8
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal6tensorIDhNS_7extentsIiJLm1ELm4EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm1ELm4EEEEvE4rankEv() #23
  %conv = trunc i64 %call to i16
  %0 = tail call i16 @air.get_descriptor_size_tensor(i16 %conv, i16 4) #18
  %conv1 = zext i16 %0 to i64
  ret i64 %conv1
}

; Function Attrs: mustprogress nounwind willreturn memory(argmem: readwrite)
declare void @air.init_strided_private_tensor.i32.private(ptr writeonly captures(none), i16, ptr readnone, ptr readonly captures(none), ptr readonly captures(none), i8) local_unnamed_addr #7

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_single_thread_dv_f16_dv_f16_th_f16(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: mustprogress nounwind
define internal fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm1ELm4EEEEvE4rankEv() unnamed_addr #9 align 2 {
entry:
  ret i64 2
}

; Function Attrs: mustprogress nounwind willreturn
define void @packed_get(ptr addrspace(1) %q.0, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %o) local_unnamed_addr #15 {
entry:
  %idxs.i = alloca [2 x i32], align 4
  %0 = bitcast ptr %idxs.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %0)
  %1 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  store i32 2, ptr %1, align 4, !tbaa !117
  %2 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  store i32 3, ptr %2, align 4, !tbaa !117
  %3 = call <2 x i8> @air.load_aligned_global_tensor.s.i32.global.v2i8(ptr addrspace(1) readonly captures(none) %q.0, i16 2, ptr nonnull readonly captures(none) %0, ptr readonly captures(none) null, i16 2) #25
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %0)
  %4 = tail call <2 x i32> @air.convert.s.v2i32.u.v2i8(<2 x i8> %3) #18
  store <2 x i32> %4, ptr addrspace(1) %o, align 8, !tbaa !173, !alias.scope !174, !noalias !177
  %5 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %q.0, i16 2, i16 1) #21, !alias.scope !177, !noalias !174
  %splat.splatinsert = insertelement <2 x i32> poison, i32 %5, i64 0
  %splat.splat = shufflevector <2 x i32> %splat.splatinsert, <2 x i32> poison, <2 x i32> zeroinitializer
  %arrayidx2 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %o, i64 1
  store <2 x i32> %splat.splat, ptr addrspace(1) %arrayidx2, align 8, !tbaa !173, !alias.scope !174, !noalias !177
  ret void
}

; Function Attrs: mustprogress nounwind willreturn
declare <2 x i8> @air.load_aligned_global_tensor.s.i32.global.v2i8(ptr addrspace(1) readonly captures(none), i16, ptr readonly captures(none), ptr readonly captures(none), i16) local_unnamed_addr #14

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare <2 x i32> @air.convert.s.v2i32.u.v2i8(<2 x i8>) local_unnamed_addr #3

; Function Attrs: mustprogress nounwind willreturn
define void @packed_query(ptr addrspace(1) %q.0, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %o, i32 noundef %i) local_unnamed_addr #16 {
entry:
  %cmp = icmp eq i32 %i, 0
  br i1 %cmp, label %if.end.i20, label %if.end

if.end.i20:                                       ; preds = %entry
  %0 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %q.0, i16 2, i16 0) #21, !alias.scope !179, !noalias !182
  store i32 %0, ptr addrspace(1) %o, align 4, !tbaa !117, !alias.scope !182, !noalias !179
  %1 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %q.0, i16 2, i16 1) #21, !alias.scope !179, !noalias !182
  %arrayidx2 = getelementptr inbounds i32, ptr addrspace(1) %o, i64 1
  store i32 %1, ptr addrspace(1) %arrayidx2, align 4, !tbaa !117, !alias.scope !182, !noalias !179
  %2 = tail call i32 @air.get_stride_global_tensor.i32(ptr addrspace(1) readonly captures(none) %q.0, i16 2, i16 0) #21, !alias.scope !179, !noalias !182
  %arrayidx4 = getelementptr inbounds i32, ptr addrspace(1) %o, i64 2
  store i32 %2, ptr addrspace(1) %arrayidx4, align 4, !tbaa !117, !alias.scope !182, !noalias !179
  %3 = tail call i32 @air.get_stride_global_tensor.i32(ptr addrspace(1) readonly captures(none) %q.0, i16 2, i16 1) #21, !alias.scope !179, !noalias !182
  %arrayidx6 = getelementptr inbounds i32, ptr addrspace(1) %o, i64 3
  store i32 %3, ptr addrspace(1) %arrayidx6, align 4, !tbaa !117, !alias.scope !182, !noalias !179
  br label %if.end

if.end:                                           ; preds = %if.end.i20, %entry
  ret void
}

; Function Attrs: convergent nounwind
define void @products(ptr addrspace(2) noundef readonly align 8 captures(none) dereferenceable(24) "air-buffer-no-alias" %s, ptr addrspace(1) %b.0, ptr addrspace(1) %q.0, ptr addrspace(1) %d.0, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %sum, <2 x i32> noundef %g, i32 noundef %i) local_unnamed_addr #10 {
entry:
  %coords.i = alloca [2 x i32], align 4
  %idxs.i246 = alloca [2 x i32], align 4
  %idxs.i = alloca [2 x i32], align 4
  %desc.i244 = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %desc.i = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %ref.tmp.i233 = alloca %"struct.metal::array", align 4
  %ref.tmp6.i = alloca %"struct.metal::array", align 4
  %t.i = alloca %"struct.metal::tensor.5", align 8
  %l = alloca %"struct.metal::tensor.5", align 8
  %0 = tail call fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupfNS_7extentsIiJLm32ELm32EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() #17
  %t = alloca i8, i64 %0, align 8
  %right = alloca %"struct.metal::tensor.5", align 8
  %r = alloca %"struct.metal::tensor.5", align 8
  %1 = tail call fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi32ELi2147483647EEELNS5_36__matmul2d_cooperative_operand_indexE2ENS_20execution_simdgroupsILm2EEEDhNS_12int4b_formatEfiJEEEEE.MTL_SIZEAS() #17
  %ct = alloca i8, i64 %1, align 4
  %2 = bitcast ptr addrspace(2) %s to ptr addrspace(2)
  %3 = load i64, ptr addrspace(2) %2, align 8, !alias.scope !184, !noalias !187
  %4 = inttoptr i64 %3 to ptr addrspace(1)
  %c = getelementptr inbounds %struct.Args, ptr addrspace(2) %s, i64 0, i32 2
  %5 = bitcast ptr addrspace(2) %c to ptr addrspace(2)
  %6 = load i64, ptr addrspace(2) %5, align 8, !alias.scope !184, !noalias !187
  %7 = inttoptr i64 %6 to ptr addrspace(1)
  %8 = bitcast ptr %l to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %8) #17
  %9 = extractelement <2 x i32> %g, i64 1
  %mul = shl i32 %9, 5
  %.fca.0.0.0.0.gep81 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 0, ptr %.fca.0.0.0.0.gep81, align 8
  %.fca.0.0.0.1.gep83 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul, ptr %.fca.0.0.0.1.gep83, align 4
  %10 = getelementptr inbounds %"struct.metal::tensor.5", ptr %l, i64 0, i32 1
  store ptr addrspace(1) %4, ptr %10, align 8
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %t)
  %11 = bitcast ptr %t to ptr
  %12 = bitcast ptr %ref.tmp.i233 to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %12) #17
  %arrayinit.begin.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i233, i64 0, i32 0, i64 0
  store i32 32, ptr %arrayinit.begin.i, align 4, !tbaa !117
  %arrayinit.element.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp.i233, i64 0, i32 0, i64 1
  store i32 32, ptr %arrayinit.element.i, align 4, !tbaa !117
  %13 = bitcast ptr %ref.tmp6.i to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %13) #17
  %arrayinit.begin8.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 0
  store i32 1, ptr %arrayinit.begin8.i, align 4, !tbaa !117
  %arrayinit.element10.i = getelementptr inbounds %"struct.metal::array", ptr %ref.tmp6.i, i64 0, i32 0, i64 1
  store i32 32, ptr %arrayinit.element10.i, align 4, !tbaa !117
  call void @air.init_strided_private_tensor.i32.local(ptr nonnull writeonly captures(none) %11, i16 2, ptr addrspace(3) readnone @_ZZ8productsRU11MTLconstantK4ArgsN5metal6tensorIU9MTLdeviceDhNS2_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS2_13tensor_handleEJEEENS3_IU9MTLdeviceNS2_12int4b_formatES6_S7_JEEENS3_IU9MTLdevicefS6_S7_JEEEPSC_Dv2_jjE7scratch, ptr nonnull readonly captures(none) %12, ptr nonnull readonly captures(none) %13, i8 0) #21
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %13) #17
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %12) #17
  %14 = bitcast ptr %right to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %14) #17
  %15 = extractelement <2 x i32> %g, i64 0
  %mul5 = shl i32 %15, 5
  %.fca.0.0.0.0.gep77 = getelementptr inbounds %"struct.metal::tensor.5", ptr %right, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul5, ptr %.fca.0.0.0.0.gep77, align 8
  %.fca.0.0.0.1.gep79 = getelementptr inbounds %"struct.metal::tensor.5", ptr %right, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep79, align 4
  %16 = getelementptr inbounds %"struct.metal::tensor.5", ptr %right, i64 0, i32 1
  store ptr addrspace(1) %b.0, ptr %16, align 8
  %17 = tail call i32 @air.get_simdgroup_size.i32() #18
  %mul.i.i.i = shl i32 %17, 1
  %18 = bitcast ptr %desc.i to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %18) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %18, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647EEE.4, i64 20, i1 false) #17, !tbaa.struct !116
  call void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i, ptr noundef nonnull %8, i32 noundef 1, ptr noundef nonnull %14, i32 noundef 1, ptr noundef nonnull %t, i32 noundef 2, i32 noundef %mul.i.i.i) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %18) #17
  call void @air.wg.barrier(i32 2, i32 1) #22
  %cmp311 = icmp ult i32 %i, 1024
  br i1 %cmp311, label %for.body.lr.ph, label %for.cond.cleanup

for.body.lr.ph:                                   ; preds = %entry
  %19 = bitcast ptr %idxs.i to ptr
  %20 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 0
  %21 = getelementptr inbounds [2 x i32], ptr %idxs.i, i64 0, i64 1
  %scale = getelementptr inbounds %struct.Args, ptr addrspace(2) %s, i64 0, i32 1
  %22 = load ptr addrspace(1), ptr addrspace(2) %scale, align 8, !tbaa !192, !alias.scope !184, !noalias !187
  %23 = bitcast ptr %idxs.i246 to ptr
  %24 = getelementptr inbounds [2 x i32], ptr %idxs.i246, i64 0, i64 0
  %25 = getelementptr inbounds [2 x i32], ptr %idxs.i246, i64 0, i64 1
  %26 = and i32 %i, 31
  %add11 = or i32 %26, %mul5
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %27 = bitcast ptr %r to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %27) #17
  %.fca.0.0.0.0.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul5, ptr %.fca.0.0.0.0.gep, align 8
  %.fca.0.0.0.1.gep = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 0, ptr %.fca.0.0.0.1.gep, align 4
  %28 = getelementptr inbounds %"struct.metal::tensor.5", ptr %r, i64 0, i32 1
  store ptr addrspace(1) %q.0, ptr %28, align 8
  call void @llvm.lifetime.start.p0(i64 -1, ptr nonnull %ct)
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, i32 noundef 268435472, i32 noundef 536870916, i32 noundef 268435488, i32 noundef %mul.i.i.i) #19
  %29 = bitcast ptr %desc.i244 to ptr
  call void @llvm.lifetime.start.p0(i64 20, ptr nonnull %29) #17
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 4 dereferenceable(20) %29, ptr noundef nonnull align 16 dereferenceable(20) @_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi32ELi32ELi2147483647EEE.4, i64 20, i1 false) #17, !tbaa.struct !116
  %call.i8.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, i16 noundef zeroext -1, i32 noundef 268435472, i32 noundef 536870916, i32 noundef 268435488) #19
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_i4_f32(ptr noundef nonnull align 4 dereferenceable(20) %desc.i244, ptr noundef nonnull %8, i32 noundef 1, ptr noundef nonnull %27, i32 noundef 1, ptr noundef %call.i8.i, i32 noundef %mul.i.i.i) #19
  call void @llvm.lifetime.end.p0(i64 20, ptr nonnull %29) #17
  %30 = bitcast ptr %coords.i to ptr
  %arraydecay.i = getelementptr inbounds [2 x i32], ptr %coords.i, i64 0, i64 0
  %arrayidx2.i = getelementptr inbounds [2 x i32], ptr %coords.i, i64 0, i64 1
  br label %for.cond19

for.body:                                         ; preds = %for.body, %for.body.lr.ph
  %e.0312 = phi i32 [ %i, %for.body.lr.ph ], [ %add15, %for.body ]
  %div232 = lshr i32 %e.0312, 5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %19)
  store i32 %26, ptr %20, align 4, !tbaa !117
  store i32 %div232, ptr %21, align 4, !tbaa !117
  %31 = call ptr addrspace(3) @air.get_data_pointer_typed_private_tensor.s.i32.local(ptr nonnull readonly captures(none) %11, i16 2, ptr nonnull readonly captures(none) %19, i8 0) #21
  %32 = bitcast ptr addrspace(3) %31 to ptr addrspace(3)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %19)
  %33 = load float, ptr addrspace(3) %32, align 4, !tbaa !123
  %34 = load float, ptr addrspace(1) %22, align 4, !tbaa !123
  %mul8 = fmul fast float %34, %33
  %35 = call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %4, i16 2, i16 1) #21
  %36 = call fast float @air.convert.f.f32.s.i32(i32 %35) #18
  %add = fadd fast float %36, %mul8
  %add13 = add nsw i32 %div232, %mul
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %23)
  store i32 %add11, ptr %24, align 4, !tbaa !117
  store i32 %add13, ptr %25, align 4, !tbaa !117
  %37 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) readonly captures(none) %7, i16 2, ptr nonnull readonly captures(none) %23, i8 0) #21
  %38 = bitcast ptr addrspace(1) %37 to ptr addrspace(1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %23)
  store float %add, ptr addrspace(1) %38, align 4, !tbaa !123
  %add15 = add nuw nsw i32 %e.0312, 64
  %cmp = icmp ult i32 %e.0312, 960
  br i1 %cmp, label %for.body, label %for.cond.cleanup, !llvm.loop !194

for.cond19:                                       ; preds = %for.inc35, %for.cond.cleanup
  %e18.0 = phi i16 [ 0, %for.cond.cleanup ], [ %inc, %for.inc35 ]
  %call2.i = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, i32 noundef 268435472, i32 noundef 536870916, i32 noundef %mul.i.i.i) #19
  %cmp22 = icmp ult i16 %e18.0, %call2.i
  br i1 %cmp22, label %for.body24, label %for.cond.cleanup23

for.cond.cleanup23:                               ; preds = %for.cond19
  %39 = bitcast ptr %t.i to ptr
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %39)
  %t.coerce0.fca.0.0.0.0.gep.i = getelementptr inbounds %"struct.metal::tensor.5", ptr %t.i, i64 0, i32 0, i32 0, i32 0, i32 0, i64 0
  store i32 %mul5, ptr %t.coerce0.fca.0.0.0.0.gep.i, align 8
  %t.coerce0.fca.0.0.0.1.gep.i = getelementptr inbounds %"struct.metal::tensor.5", ptr %t.i, i64 0, i32 0, i32 0, i32 0, i32 0, i64 1
  store i32 %mul, ptr %t.coerce0.fca.0.0.0.1.gep.i, align 4
  %40 = getelementptr inbounds %"struct.metal::tensor.5", ptr %t.i, i64 0, i32 1
  store ptr addrspace(1) %d.0, ptr %40, align 8
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, ptr noundef nonnull %39, i32 noundef 1, i32 noundef 268435472, i32 noundef 536870916, i32 noundef 268435488, i32 noundef %mul.i.i.i) #19
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %39)
  %41 = or i32 %15, %i
  %42 = or i32 %41, %9
  %43 = icmp eq i32 %42, 0
  br i1 %43, label %if.end.i177, label %if.end51

for.body24:                                       ; preds = %for.cond19
  %call2.i254 = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, i16 noundef zeroext %e18.0, i32 noundef 268435472, i32 noundef 536870916, i32 noundef 268435488, i32 noundef %mul.i.i.i) #19
  br i1 %call2.i254, label %if.then, label %for.inc35

if.then:                                          ; preds = %for.body24
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %30) #17
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, i16 noundef zeroext %e18.0, ptr noundef nonnull %30, i32 noundef 536870944, i32 noundef %mul.i.i.i, i32 noundef 268435472, i32 noundef 536870916, i32 noundef 268435488) #19
  %44 = load i32, ptr %arraydecay.i, align 4, !tbaa !117
  %45 = load i32, ptr %arrayidx2.i, align 4, !tbaa !117
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %30) #17
  %call.i = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, i16 noundef zeroext %e18.0, i32 noundef 268435472, i32 noundef 536870916, i32 noundef 268435488) #19
  %46 = bitcast ptr %call.i to ptr
  %47 = load float, ptr %46, align 4, !tbaa !123
  %48 = call fast float @air.fast_fmax.f32(float %47, float 0.000000e+00) #18
  %49 = call fast float @air.convert.f.f32.s.i32(i32 %44) #18
  %add30 = fadd fast float %49, %48
  %mul32 = shl nsw i32 %45, 1
  %50 = call fast float @air.convert.f.f32.s.i32(i32 %mul32) #18
  %add33 = fadd fast float %add30, %50
  %call.i256 = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, ptr noundef nonnull %ct, i16 noundef zeroext %e18.0, i32 noundef 268435472, i32 noundef 536870916, i32 noundef 268435488) #19
  %51 = bitcast ptr %call.i256 to ptr
  store float %add33, ptr %51, align 4, !tbaa !123
  br label %for.inc35

for.inc35:                                        ; preds = %if.then, %for.body24
  %inc = add nuw i16 %e18.0, 1
  br label %for.cond19, !llvm.loop !195

if.end.i177:                                      ; preds = %for.cond.cleanup23
  %52 = call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %q.0, i16 2, i16 0) #21, !alias.scope !196, !noalias !197
  %53 = call fast float @air.convert.f.f32.s.i32(i32 %52) #18
  store float %53, ptr addrspace(1) %sum, align 4, !tbaa !123, !alias.scope !198, !noalias !199
  %54 = call i32 @air.get_stride_global_tensor.i32(ptr addrspace(1) readonly captures(none) %q.0, i16 2, i16 1) #21, !alias.scope !196, !noalias !197
  %55 = call fast float @air.convert.f.f32.s.i32(i32 %54) #18
  %arrayidx48 = getelementptr inbounds float, ptr addrspace(1) %sum, i64 1
  store float %55, ptr addrspace(1) %arrayidx48, align 4, !tbaa !123, !alias.scope !198, !noalias !199
  %56 = load ptr addrspace(1), ptr %10, align 8, !tbaa !200
  %57 = call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) readonly captures(none) %56, i16 2, i16 1) #21
  %58 = load i32, ptr %.fca.0.0.0.1.gep83, align 4, !tbaa !117
  %sub.i191 = sub i32 %57, %58
  %59 = call fast float @air.convert.f.f32.s.i32(i32 %sub.i191) #18
  %arrayidx50 = getelementptr inbounds float, ptr addrspace(1) %sum, i64 2
  store float %59, ptr addrspace(1) %arrayidx50, align 4, !tbaa !123, !alias.scope !198, !noalias !199
  br label %if.end51

if.end51:                                         ; preds = %if.end.i177, %for.cond.cleanup23
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %ct) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %27) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %14) #17
  call void @llvm.lifetime.end.p0(i64 -1, ptr nonnull %t) #17
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %8) #17
  ret void
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal6tensorIU14MTLthreadgroupfNS_7extentsIiJLm32ELm32EEEENS_13tensor_inlineEJEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm32ELm32EEEEvE4rankEv() #23
  %conv = trunc i64 %call to i16
  %0 = tail call i16 @air.get_descriptor_size_tensor(i16 %conv, i16 4) #18
  %conv1 = zext i16 %0 to i64
  ret i64 %conv1
}

; Function Attrs: mustprogress nofree nosync speculatable willreturn memory(none)
define internal fastcc i64 @_ZN5metal18cooperative_tensorIfNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEEN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS4_19matmul2d_descriptorELi32ELi32ELi2147483647EEELNS5_36__matmul2d_cooperative_operand_indexE2ENS_20execution_simdgroupsILm2EEEDhNS_12int4b_formatEfiJEEEEE.MTL_SIZEAS() unnamed_addr #1 {
entry:
  %call = tail call fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi2147483647EEELNS1_36__matmul2d_cooperative_operand_indexE2EN5metal20execution_simdgroupsILm2EEEDhNS5_12int4b_formatEfiJEE19thread_storage_sizeEv() #20
  ret i64 %call
}

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_tg_f32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: convergent
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_i4_f32(ptr noundef nonnull align 4 dereferenceable(20), ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef) local_unnamed_addr #4 section "air.externally_defined"

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare float @air.fast_fmax.f32(float, float) local_unnamed_addr #3

; Function Attrs: convergent nounwind
define internal fastcc i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail16__operand_layoutIXtlNS0_19matmul2d_descriptorELi32ELi32ELi2147483647EEELNS1_36__matmul2d_cooperative_operand_indexE2EN5metal20execution_simdgroupsILm2EEEDhNS5_12int4b_formatEfiJEE19thread_storage_sizeEv() unnamed_addr #0 align 2 {
entry:
  %0 = tail call i32 @air.get_simdgroup_size.i32() #18
  %mul.i.i = shl i32 %0, 1
  %call2 = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 32, i32 32, i32 2147483647, i8 0, i8 0, i8 0, i32 0, i32 noundef 268435472, i32 noundef 536870916, i32 noundef 268435488, i32 noundef %mul.i.i) #19
  ret i64 %call2
}

; Function Attrs: mustprogress nounwind
define internal fastcc i64 @_ZN5metal15__tensor_detail21__tensor_safe_extentsINS_7extentsIiJLm32ELm32EEEEvE4rankEv() unnamed_addr #9 align 2 {
entry:
  ret i64 2
}

attributes #0 = { convergent nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { mustprogress nofree nosync speculatable willreturn memory(none) "deferred-static-alloca-size" }
attributes #2 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #3 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #4 = { convergent "approx-func-fp-math"="true" "frame-pointer"="all" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #5 = { nocallback nofree nounwind willreturn memory(argmem: readwrite) }
attributes #6 = { convergent mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #7 = { mustprogress nounwind willreturn memory(argmem: readwrite) }
attributes #8 = { convergent mustprogress nounwind willreturn }
attributes #9 = { mustprogress nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #10 = { convergent nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #11 = { mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="64" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #12 = { nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #13 = { mustprogress nofree nounwind willreturn memory(argmem: read) }
attributes #14 = { mustprogress nounwind willreturn }
attributes #15 = { mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="16" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #16 = { mustprogress nounwind willreturn "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #17 = { nounwind }
attributes #18 = { nounwind willreturn memory(none) }
attributes #19 = { convergent nobuiltin nounwind "no-builtins" }
attributes #20 = { convergent nobuiltin "no-builtins" }
attributes #21 = { nounwind willreturn memory(argmem: readwrite) }
attributes #22 = { convergent nounwind willreturn }
attributes #23 = { nobuiltin "no-builtins" }
attributes #24 = { nounwind willreturn memory(argmem: read) }
attributes #25 = { nounwind willreturn }

!llvm.ident = !{!0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0}
!air.version = !{!1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1, !1}
!air.language_version = !{!2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2, !2}
!air.compile_options = !{!3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5, !3, !4, !5}
!air.kernel = !{!6, !13, !18, !20, !27, !33, !37, !39, !42, !45, !49, !52, !53, !56, !57, !59, !63, !64, !71, !75, !82, !86, !89}
!llvm.module.flags = !{!99, !100, !101, !102, !103, !104, !105, !106}
!air.fragment = !{!107}

!0 = !{!"Apple metal version 32023.886 (metalfe-32023.886.1)"}
!1 = !{i32 2, i32 8, i32 0}
!2 = !{!"Metal", i32 4, i32 0, i32 0}
!3 = !{!"air.compile.denorms_disable"}
!4 = !{!"air.compile.fast_math_enable"}
!5 = !{!"air.compile.framebuffer_fetch_enable"}
!6 = !{ptr @coop_chain, !7, !8}
!7 = !{}
!8 = !{!9, !10, !11, !12}
!9 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"a"}
!10 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"b"}
!11 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"w"}
!12 = !{i32 3, !"air.tensor", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"c"}
!13 = !{ptr @coop_cols, !7, !14}
!14 = !{!9, !10, !15, !16, !17}
!15 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"c"}
!16 = !{i32 3, !"air.tensor", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 1>>", !"air.arg_name", !"cols"}
!17 = !{i32 4, !"air.tensor", !"air.location_index", i32 4, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 1>>", !"air.arg_name", !"rows"}
!18 = !{ptr @coop_inputs, !7, !19}
!19 = !{!9, !10, !15}
!20 = !{ptr @inline_strided, !7, !21}
!21 = !{!22, !23, !24, !25, !26}
!22 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"p"}
!23 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"q"}
!24 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"a"}
!25 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"t", !"air.arg_unused"}
!26 = !{i32 4, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!27 = !{ptr @mm_bi8, !7, !28}
!28 = !{!29, !30, !31, !32}
!29 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 2>>", !"air.arg_name", !"a"}
!30 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<char, dextents<int, 2>>", !"air.arg_name", !"b"}
!31 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 2>>", !"air.arg_name", !"c"}
!32 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"g"}
!33 = !{ptr @mm_f32, !7, !34}
!34 = !{!35, !36, !15, !32}
!35 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"a"}
!36 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"b"}
!37 = !{ptr @mm_h4, !7, !38}
!38 = !{!9, !10, !15, !32}
!39 = !{ptr @mm_hb, !7, !40}
!40 = !{!9, !41, !15, !32}
!41 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<bfloat, dextents<int, 2>>", !"air.arg_name", !"b"}
!42 = !{ptr @mm_hu4, !7, !43}
!43 = !{!9, !44, !15, !32}
!44 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::uint4b_format, dextents<int, 2>>", !"air.arg_name", !"b"}
!45 = !{ptr @mm_i8, !7, !46}
!46 = !{!47, !30, !48, !32}
!47 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<char, dextents<int, 2>>", !"air.arg_name", !"a"}
!48 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<int, dextents<int, 2>>", !"air.arg_name", !"c"}
!49 = !{ptr @mm_i8i4, !7, !50}
!50 = !{!47, !51, !48, !32}
!51 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::int4b_format, dextents<int, 2>>", !"air.arg_name", !"b"}
!52 = !{ptr @mm_small, !7, !38}
!53 = !{ptr @mm_st, !7, !54}
!54 = !{!9, !10, !55, !32}
!55 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"c"}
!56 = !{ptr @mm_tl, !7, !54}
!57 = !{ptr @mm_tltr, !7, !58}
!58 = !{!29, !41, !31, !32}
!59 = !{ptr @mm_u8, !7, !60}
!60 = !{!61, !62, !48, !32}
!61 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<uchar, dextents<int, 2>>", !"air.arg_name", !"a"}
!62 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<uchar, dextents<int, 2>>", !"air.arg_name", !"b"}
!63 = !{ptr @mm_wide, !7, !38}
!64 = !{ptr @argbuf, !7, !65}
!65 = !{!66, !70}
!66 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 24, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !67, !"air.arg_type_size", i32 24, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Args", !"air.arg_name", !"s"}
!67 = !{i32 0, i32 8, i32 0, !"tensor<float, dextents<int, 2>>", !"a", !"air.indirect_argument", !35, i32 8, i32 8, i32 0, !"float", !"p", !"air.indirect_argument", !68, i32 16, i32 8, i32 0, !"tensor<half, dextents<int, 2>>", !"b", !"air.indirect_argument", !69}
!68 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"p"}
!69 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"b"}
!70 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"g"}
!71 = !{ptr @argbuf_mm, !7, !72}
!72 = !{!66, !73, !74}
!73 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 2>>", !"air.arg_name", !"w"}
!74 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!75 = !{ptr @views, !7, !76}
!76 = !{!77, !10, !78, !79, !80, !81}
!77 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 3>>", !"air.arg_name", !"a"}
!78 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"q"}
!79 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"f"}
!80 = !{i32 4, !"air.tensor", !"air.location_index", i32 4, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<short, 2>>", !"air.arg_name", !"n"}
!81 = !{i32 5, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!82 = !{ptr @packed_get, !7, !83}
!83 = !{!84, !85}
!84 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::int4b_format, dextents<int, 2>>", !"air.arg_name", !"q"}
!85 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"int2", !"air.arg_name", !"o"}
!86 = !{ptr @packed_query, !7, !87}
!87 = !{!84, !88, !74}
!88 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"o"}
!89 = !{ptr @products, !7, !90}
!90 = !{!91, !10, !94, !95, !96, !97, !98}
!91 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 24, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !92, !"air.arg_type_size", i32 24, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Args", !"air.arg_name", !"s"}
!92 = !{i32 0, i32 8, i32 0, !"tensor<half, dextents<int, 2>>", !"a", !"air.indirect_argument", !9, i32 8, i32 8, i32 0, !"float", !"scale", !"air.indirect_argument", !93, i32 16, i32 8, i32 0, !"tensor<float, dextents<int, 2>>", !"c", !"air.indirect_argument", !15}
!93 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"scale"}
!94 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<metal::int4b_format, dextents<int, 2>>", !"air.arg_name", !"q"}
!95 = !{i32 3, !"air.tensor", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>", !"air.arg_name", !"d"}
!96 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"sum"}
!97 = !{i32 5, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"g"}
!98 = !{i32 6, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!99 = !{i32 1, !"wchar_size", i32 4}
!100 = !{i32 7, !"frame-pointer", i32 2}
!101 = !{i32 7, !"air.max_device_buffers", i32 31}
!102 = !{i32 7, !"air.max_constant_buffers", i32 31}
!103 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!104 = !{i32 7, !"air.max_textures", i32 128}
!105 = !{i32 7, !"air.max_read_write_textures", i32 8}
!106 = !{i32 7, !"air.max_samplers", i32 16}
!107 = !{ptr @frag_mm, !108, !110}
!108 = !{!109}
!109 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"half4"}
!110 = !{!9, !10}
!111 = !{!112, !113, i64 0}
!112 = !{!"_ZTSN5metal6tensorIU9MTLdeviceDhNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEE", !113, i64 0}
!113 = !{!"__metal_tensor_t", !114, i64 0}
!114 = !{!"omnipotent char", !115, i64 0}
!115 = !{!"Simple C++ TBAA"}
!116 = !{i64 0, i64 4, !117, i64 4, i64 4, !117, i64 8, i64 4, !117, i64 12, i64 1, !119, i64 13, i64 1, !119, i64 14, i64 1, !119, i64 16, i64 4, !121}
!117 = !{!118, !118, i64 0}
!118 = !{!"int", !114, i64 0}
!119 = !{!120, !120, i64 0}
!120 = !{!"bool", !114, i64 0}
!121 = !{!122, !122, i64 0}
!122 = !{!"_ZTSN3mpp10tensor_ops19matmul2d_descriptor4modeE", !114, i64 0}
!123 = !{!124, !124, i64 0}
!124 = !{!"float", !114, i64 0}
!125 = distinct !{!125, !126}
!126 = !{!"llvm.loop.mustprogress"}
!127 = distinct !{!127, !126}
!128 = !{!129, !129, i64 0}
!129 = !{!"half", !114, i64 0}
!130 = distinct !{!130, !126}
!131 = distinct !{!131, !126}
!132 = !{!133}
!133 = distinct !{!133, !134, !"air-alias-scope-arg(1)"}
!134 = distinct !{!134, !"air-alias-scopes(inline_strided)"}
!135 = !{!136, !137}
!136 = distinct !{!136, !134, !"air-alias-scope-arg(0)"}
!137 = distinct !{!137, !134, !"air-alias-scope-arg(2)"}
!138 = !{!139}
!139 = distinct !{!139, !140, !"_ZNK5metal6tensorIU9MTLdevicefNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_inlineEJEE5sliceIJiiEEENS_9enable_ifIXaafraa16is_convertible_vIT_iEeqsZT_clL_ZNS_13__tensor_baseIS5_vE8get_rankEvEEES5_E4typeEDpS8_: %agg.result"}
!140 = distinct !{!140, !"_ZNK5metal6tensorIU9MTLdevicefNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_inlineEJEE5sliceIJiiEEENS_9enable_ifIXaafraa16is_convertible_vIT_iEeqsZT_clL_ZNS_13__tensor_baseIS5_vE8get_rankEvEEES5_E4typeEDpS8_"}
!141 = !{!137}
!142 = !{!136, !133}
!143 = !{!144, !113, i64 0}
!144 = !{!"_ZTSN5metal6tensorIU9MTLdevicefNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJEEE", !113, i64 0}
!145 = !{!146}
!146 = distinct !{!146, !147, !"air-alias-scope-arg(0)"}
!147 = distinct !{!147, !"air-alias-scopes(argbuf)"}
!148 = !{!149, !150, i64 8}
!149 = !{!"_ZTS4Args", !144, i64 0, !150, i64 8, !112, i64 16}
!150 = !{!"any pointer", !114, i64 0}
!151 = !{!152}
!152 = distinct !{!152, !153, !"air-alias-scope-arg(0)"}
!153 = distinct !{!153, !"air-alias-scopes(argbuf_mm)"}
!154 = !{!155}
!155 = distinct !{!155, !153, !"air-alias-scope-arg(1)"}
!156 = !{!157}
!157 = distinct !{!157, !158, !"air-alias-scope-arg(0)"}
!158 = distinct !{!158, !"air-alias-scopes(views)"}
!159 = !{!160, !161, !162, !163}
!160 = distinct !{!160, !158, !"air-alias-scope-arg(1)"}
!161 = distinct !{!161, !158, !"air-alias-scope-arg(2)"}
!162 = distinct !{!162, !158, !"air-alias-scope-arg(3)"}
!163 = distinct !{!163, !158, !"air-alias-scope-arg(4)"}
!164 = !{!161}
!165 = !{!157, !160, !162, !163}
!166 = !{!163}
!167 = !{!157, !160, !161, !162}
!168 = !{!162}
!169 = !{!157, !160, !161, !163}
!170 = !{!171, !171, i64 0}
!171 = !{!"short", !114, i64 0}
!172 = distinct !{!172, !126}
!173 = !{!114, !114, i64 0}
!174 = !{!175}
!175 = distinct !{!175, !176, !"air-alias-scope-arg(1)"}
!176 = distinct !{!176, !"air-alias-scopes(packed_get)"}
!177 = !{!178}
!178 = distinct !{!178, !176, !"air-alias-scope-arg(0)"}
!179 = !{!180}
!180 = distinct !{!180, !181, !"air-alias-scope-arg(0)"}
!181 = distinct !{!181, !"air-alias-scopes(packed_query)"}
!182 = !{!183}
!183 = distinct !{!183, !181, !"air-alias-scope-arg(1)"}
!184 = !{!185}
!185 = distinct !{!185, !186, !"air-alias-scope-arg(0)"}
!186 = distinct !{!186, !"air-alias-scopes(products)"}
!187 = !{!188, !189, !190, !191}
!188 = distinct !{!188, !186, !"air-alias-scope-arg(1)"}
!189 = distinct !{!189, !186, !"air-alias-scope-arg(2)"}
!190 = distinct !{!190, !186, !"air-alias-scope-arg(3)"}
!191 = distinct !{!191, !186, !"air-alias-scope-arg(4)"}
!192 = !{!193, !150, i64 8}
!193 = !{!"_ZTS4Args", !112, i64 0, !150, i64 8, !144, i64 16}
!194 = distinct !{!194, !126}
!195 = distinct !{!195, !126}
!196 = !{!189}
!197 = !{!185, !188, !190, !191}
!198 = !{!191}
!199 = !{!185, !188, !189, !190}
!200 = !{!201, !113, i64 8}
!201 = !{!"_ZTSN5metal6tensorIU9MTLdeviceDhNS_7extentsIiJLm18446744073709551615ELm18446744073709551615EEEENS_13tensor_handleEJNS_13tensor_offsetEEEE", !113, i64 8}
