; Apple metal output with logging enabled: os_log_default, a named os_log and every argument form.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

%"struct.metal::os_log" = type { ptr addrspace(2), ptr addrspace(2) }

@llvm.global_ctors = appending global [0 x { i32, ptr, ptr }] zeroinitializer
@.str = private unnamed_addr addrspace(2) constant [16 x i8] c"com.example.sub\00", align 1
@.str.1 = private unnamed_addr addrspace(2) constant [4 x i8] c"cat\00", align 1
@_ZL5named = internal addrspace(2) global %"struct.metal::os_log" { ptr addrspace(2) @.str, ptr addrspace(2) @.str.1 }, align 8
@.str.5 = private unnamed_addr addrspace(2) constant [20 x i8] c"half %.2f byte %hhu\00", align 1
@.str.4 = private unnamed_addr addrspace(2) constant [14 x i8] c"vector %v4hlf\00", align 1
@.str.3 = private unnamed_addr addrspace(2) constant [15 x i8] c"args %d %f %lu\00", align 1
@_ZN5metal14os_log_defaultE = internal local_unnamed_addr addrspace(2) global %"struct.metal::os_log" { ptr addrspace(2) null, ptr addrspace(2) inttoptr (i64 -1 to ptr addrspace(2)) }, align 8
@.str.2 = private unnamed_addr addrspace(2) constant [9 x i8] c"plain %u\00", align 1

; Function Attrs: convergent mustprogress nounwind
define void @log_kernel(ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %out, i32 noundef %tid) local_unnamed_addr #0 {
entry:
  tail call void (ptr addrspace(2), ptr addrspace(2), i64, ...) @_ZNU11MTLconstantK5metal6os_log3logEPU11MTLconstantKcz(ptr addrspace(2) noundef @_ZN5metal14os_log_defaultE, ptr addrspace(2) noundef @.str.2, i64 noundef 4, i32 noundef %tid) #6
  %sub = add nsw i32 %tid, -1
  %0 = tail call fast float @air.convert.f.f32.u.i32(i32 %tid) #7
  %mul = fmul fast float %0, 5.000000e-01
  %conv = fpext float %mul to double
  %conv1 = zext i32 %tid to i64
  %shl = shl i64 %conv1, 33
  tail call void (ptr addrspace(2), ptr addrspace(2), i64, ...) @_ZNU11MTLconstantK5metal6os_log9log_errorEPU11MTLconstantKcz(ptr addrspace(2) noundef @_ZL5named, ptr addrspace(2) noundef @.str.3, i64 noundef 24, i32 noundef %sub, double noundef %conv, i64 noundef %shl) #6
  %splat.splatinsert = insertelement <4 x float> poison, float %0, i64 0
  %splat.splat = shufflevector <4 x float> %splat.splatinsert, <4 x float> poison, <4 x i32> zeroinitializer
  tail call void (ptr addrspace(2), ptr addrspace(2), i64, ...) @_ZNU11MTLconstantK5metal6os_log9log_debugEPU11MTLconstantKcz(ptr addrspace(2) noundef @_ZL5named, ptr addrspace(2) noundef @.str.4, i64 noundef 16, <4 x float> noundef %splat.splat) #6
  %cmp = icmp eq i32 %tid, 1
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  tail call void (ptr addrspace(2), ptr addrspace(2), i64, ...) @_ZNU11MTLconstantK5metal6os_log9log_faultEPU11MTLconstantKcz(ptr addrspace(2) noundef @_ZL5named, ptr addrspace(2) noundef @.str.5, i64 noundef 12, double noundef 5.000000e-01, i32 noundef 200) #6
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  %arrayidx = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %conv1
  store i32 %tid, ptr addrspace(1) %arrayidx, align 4, !tbaa !19, !alias.scope !23
  ret void
}

; Function Attrs: alwaysinline mustprogress nounwind
define internal void @_ZNU11MTLconstantK5metal6os_log9log_faultEPU11MTLconstantKcz(ptr addrspace(2) noundef %this, ptr addrspace(2) noundef %format, i64 noundef %0, ...) unnamed_addr #1 align 2 {
entry:
  %args = alloca ptr, align 8
  %1 = bitcast ptr %args to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #8
  call void @llvm.va_start.p0(ptr nonnull %1)
  %subsystem_str.i = getelementptr inbounds %"struct.metal::os_log", ptr addrspace(2) %this, i64 0, i32 0
  %2 = load ptr addrspace(2), ptr addrspace(2) %subsystem_str.i, align 8, !tbaa !26
  %category_str.i = getelementptr inbounds %"struct.metal::os_log", ptr addrspace(2) %this, i64 0, i32 1
  %3 = load ptr addrspace(2), ptr addrspace(2) %category_str.i, align 8, !tbaa !29
  %4 = load ptr, ptr %args, align 8, !tbaa !30
  call void @air.os_log(ptr addrspace(2) %2, ptr addrspace(2) %3, i32 17, ptr addrspace(2) %format, ptr %4, i64 %0) #9
  call void @llvm.va_end.p0(ptr nonnull %1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #8
  ret void
}

; Function Attrs: mustprogress nounwind willreturn
declare void @air.os_log(ptr addrspace(2), ptr addrspace(2), i32, ptr addrspace(2), ptr, i64) local_unnamed_addr #2

; Function Attrs: alwaysinline mustprogress nounwind
define internal void @_ZNU11MTLconstantK5metal6os_log9log_debugEPU11MTLconstantKcz(ptr addrspace(2) noundef %this, ptr addrspace(2) noundef %format, i64 noundef %0, ...) unnamed_addr #1 align 2 {
entry:
  %args = alloca ptr, align 8
  %1 = bitcast ptr %args to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #8
  call void @llvm.va_start.p0(ptr nonnull %1)
  %subsystem_str.i = getelementptr inbounds %"struct.metal::os_log", ptr addrspace(2) %this, i64 0, i32 0
  %2 = load ptr addrspace(2), ptr addrspace(2) %subsystem_str.i, align 8, !tbaa !26
  %category_str.i = getelementptr inbounds %"struct.metal::os_log", ptr addrspace(2) %this, i64 0, i32 1
  %3 = load ptr addrspace(2), ptr addrspace(2) %category_str.i, align 8, !tbaa !29
  %4 = load ptr, ptr %args, align 8, !tbaa !30
  call void @air.os_log(ptr addrspace(2) %2, ptr addrspace(2) %3, i32 2, ptr addrspace(2) %format, ptr %4, i64 %0) #9
  call void @llvm.va_end.p0(ptr nonnull %1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #8
  ret void
}

; Function Attrs: alwaysinline mustprogress nounwind
define internal void @_ZNU11MTLconstantK5metal6os_log9log_errorEPU11MTLconstantKcz(ptr addrspace(2) noundef %this, ptr addrspace(2) noundef %format, i64 noundef %0, ...) unnamed_addr #1 align 2 {
entry:
  %args = alloca ptr, align 8
  %1 = bitcast ptr %args to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #8
  call void @llvm.va_start.p0(ptr nonnull %1)
  %subsystem_str.i = getelementptr inbounds %"struct.metal::os_log", ptr addrspace(2) %this, i64 0, i32 0
  %2 = load ptr addrspace(2), ptr addrspace(2) %subsystem_str.i, align 8, !tbaa !26
  %category_str.i = getelementptr inbounds %"struct.metal::os_log", ptr addrspace(2) %this, i64 0, i32 1
  %3 = load ptr addrspace(2), ptr addrspace(2) %category_str.i, align 8, !tbaa !29
  %4 = load ptr, ptr %args, align 8, !tbaa !30
  call void @air.os_log(ptr addrspace(2) %2, ptr addrspace(2) %3, i32 16, ptr addrspace(2) %format, ptr %4, i64 %0) #9
  call void @llvm.va_end.p0(ptr nonnull %1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #8
  ret void
}

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare float @air.convert.f.f32.u.i32(i32) local_unnamed_addr #3

; Function Attrs: alwaysinline mustprogress nounwind
define internal void @_ZNU11MTLconstantK5metal6os_log3logEPU11MTLconstantKcz(ptr addrspace(2) noundef %this, ptr addrspace(2) noundef %format, i64 noundef %0, ...) unnamed_addr #1 align 2 {
entry:
  %args = alloca ptr, align 8
  %1 = bitcast ptr %args to ptr
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #8
  call void @llvm.va_start.p0(ptr nonnull %1)
  %subsystem_str.i = getelementptr inbounds %"struct.metal::os_log", ptr addrspace(2) %this, i64 0, i32 0
  %2 = load ptr addrspace(2), ptr addrspace(2) %subsystem_str.i, align 8, !tbaa !26
  %category_str.i = getelementptr inbounds %"struct.metal::os_log", ptr addrspace(2) %this, i64 0, i32 1
  %3 = load ptr addrspace(2), ptr addrspace(2) %category_str.i, align 8, !tbaa !29
  %4 = load ptr, ptr %args, align 8, !tbaa !30
  call void @air.os_log(ptr addrspace(2) %2, ptr addrspace(2) %3, i32 0, ptr addrspace(2) %format, ptr %4, i64 %0) #9
  call void @llvm.va_end.p0(ptr nonnull %1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #8
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr captures(none)) #4

; Function Attrs: nocallback nofree nosync nounwind willreturn
declare void @llvm.va_end.p0(ptr) #5

; Function Attrs: nocallback nofree nosync nounwind willreturn
declare void @llvm.va_start.p0(ptr) #5

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr captures(none)) #4

attributes #0 = { convergent mustprogress nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { alwaysinline mustprogress nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #2 = { mustprogress nounwind willreturn }
attributes #3 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #4 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #5 = { nocallback nofree nosync nounwind willreturn }
attributes #6 = { nobuiltin "no-builtins" }
attributes #7 = { nounwind willreturn memory(none) }
attributes #8 = { nounwind }
attributes #9 = { nounwind willreturn }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7}
!llvm.ident = !{!8}
!air.version = !{!9}
!air.language_version = !{!10}
!air.compile_options = !{!11, !12, !13}
!air.kernel = !{!14}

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
!14 = !{ptr @log_kernel, !15, !16}
!15 = !{}
!16 = !{!17, !18}
!17 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!18 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!19 = !{!20, !20, i64 0}
!20 = !{!"int", !21, i64 0}
!21 = !{!"omnipotent char", !22, i64 0}
!22 = !{!"Simple C++ TBAA"}
!23 = !{!24}
!24 = distinct !{!24, !25, !"air-alias-scope-arg(0)"}
!25 = distinct !{!25, !"air-alias-scopes(log_kernel)"}
!26 = !{!27, !28, i64 0}
!27 = !{!"_ZTSN5metal6os_logE", !28, i64 0, !28, i64 8}
!28 = !{!"any pointer", !21, i64 0}
!29 = !{!27, !28, i64 8}
!30 = !{!28, !28, i64 0}
