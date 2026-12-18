; SPDX-License-Identifier: BSD-2-Clause-Patent
; NativeMetal-AMD AIR Hardware Ray Tracing fixtures:
;   1. Single-level Triangle Ray Query (HW LDS stack vs SW stack)
;   2. Bounding-box / Procedural AABB Ray Query (candidate + generate_intersection)
;   3. Curve & Motion Ray Query (motion time + curve parameter + one-shot intersector)
;   4. Multi-level MLAS Ray Query (instance_id_at_level + instance_level)
;   5. IFT Dispatch (small inline switch <= 4 vs large ACO indirect call > 4)
;   6. VFT Dispatch (small inline switch <= 4 vs large ACO indirect call > 4)

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64"
target triple = "air64-apple-macosx15.0.0"

; Ray query & intersector intrinsics
declare ptr @air.ray_query_create() local_unnamed_addr
declare ptr @air.ray_query_create.bounding_box() local_unnamed_addr
declare ptr @air.ray_query_create.curve.motion() local_unnamed_addr
declare ptr @air.ray_query_create.multi_level() local_unnamed_addr
declare void @air.ray_initialize(ptr, ptr addrspace(1), i32, i32, <3 x float>, float, <3 x float>, float) local_unnamed_addr
declare i1 @air.ray_proceed(ptr) local_unnamed_addr
declare void @air.ray_confirm_intersection(ptr) local_unnamed_addr
declare void @air.ray_generate_intersection(ptr, float) local_unnamed_addr
declare void @air.ray_terminate(ptr) local_unnamed_addr
declare void @air.ray_set_motion_time(ptr, float) local_unnamed_addr
declare float @air.ray_get_motion_time(ptr) local_unnamed_addr

; Ray query payload queries
declare i32 @air.intersect_get_type(ptr) local_unnamed_addr
declare float @air.intersect_get_distance(ptr) local_unnamed_addr
declare <2 x float> @air.intersect_get_barycentric_coord(ptr) local_unnamed_addr
declare i1 @air.intersect_get_front_facing(ptr) local_unnamed_addr
declare i32 @air.intersect_get_primitive_id(ptr) local_unnamed_addr
declare i32 @air.intersect_get_geometry_id(ptr) local_unnamed_addr
declare i32 @air.intersect_get_instance_id(ptr) local_unnamed_addr
declare i32 @air.intersect_get_user_instance_id(ptr) local_unnamed_addr
declare i32 @air.intersect_get_instance_id_at_level(ptr, i32) local_unnamed_addr
declare i32 @air.intersect_get_instance_level(ptr) local_unnamed_addr
declare i1 @air.intersect_get_candidate_aabb_opaque(ptr) local_unnamed_addr
declare <3 x float> @air.intersect_get_object_ray_origin(ptr) local_unnamed_addr
declare <3 x float> @air.intersect_get_object_ray_direction(ptr) local_unnamed_addr
declare float @air.intersect_get_curve_parameter(ptr) local_unnamed_addr
declare <4 x float> @air.intersector_intersect_motion_curve(ptr addrspace(1), i32, i32, <3 x float>, float, <3 x float>, float, float) local_unnamed_addr

; Acceleration structure & IFT/VFT intrinsics
declare i1 @air.acceleration_structure_is_null(ptr addrspace(1)) local_unnamed_addr
declare i32 @air.acceleration_structure_get_bvh_offset(ptr addrspace(1)) local_unnamed_addr
declare ptr @air.intersection_function_table_get_function_pointer(ptr addrspace(1), i32) local_unnamed_addr
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32) local_unnamed_addr

; Helper callable functions for small-table inline IFT / VFT dispatch
define float @ift_hit_a(float %t_in) local_unnamed_addr {
entry:
  %r = fmul float %t_in, 0.5
  ret float %r
}

define float @ift_hit_b(float %t_in) local_unnamed_addr {
entry:
  %r = fadd float %t_in, 1.0
  ret float %r
}

define float @vft_shade_a(float %x) local_unnamed_addr {
entry:
  %r = fmul float %x, 2.0
  ret float %r
}

define float @vft_shade_b(float %x) local_unnamed_addr {
entry:
  %r = fadd float %x, 3.0
  ret float %r
}

; 1. Single-level Triangle Ray Query (GFX12 BVH8 + HW LDS stack)
define void @rt_triangle_query(ptr addrspace(1) %accel, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %is_null = call i1 @air.acceleration_structure_is_null(ptr addrspace(1) %accel)
  %bvh_off = call i32 @air.acceleration_structure_get_bvh_offset(ptr addrspace(1) %accel)
  %rq = call ptr @air.ray_query_create()
  %tx = uitofp i32 %tid to float
  %orig0 = insertelement <3 x float> <float 0.0, float 1.0, float -5.0>, float %tx, i32 0
  call void @air.ray_initialize(ptr %rq, ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> %orig0, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float 1.0>, float 1000.0)
  br label %loop.hdr

loop.hdr:
  %cont = call i1 @air.ray_proceed(ptr %rq)
  br i1 %cont, label %loop.body, label %loop.exit

loop.body:
  call void @air.ray_confirm_intersection(ptr %rq)
  br label %loop.hdr

loop.exit:
  %htype = call i32 @air.intersect_get_type(ptr %rq)
  %dist = call float @air.intersect_get_distance(ptr %rq)
  %bary = call <2 x float> @air.intersect_get_barycentric_coord(ptr %rq)
  %ff = call i1 @air.intersect_get_front_facing(ptr %rq)
  %pid = call i32 @air.intersect_get_primitive_id(ptr %rq)
  %gid = call i32 @air.intersect_get_geometry_id(ptr %rq)
  %iid = call i32 @air.intersect_get_instance_id(ptr %rq)
  %uid = call i32 @air.intersect_get_user_instance_id(ptr %rq)
  %bx = extractelement <2 x float> %bary, i32 0
  %sum_ids0 = add i32 %htype, %pid
  %sum_ids1 = add i32 %sum_ids0, %gid
  %sum_ids2 = add i32 %sum_ids1, %iid
  %sum_ids3 = add i32 %sum_ids2, %uid
  %sum_ids4 = add i32 %sum_ids3, %bvh_off
  %ff_i = zext i1 %ff to i32
  %null_i = zext i1 %is_null to i32
  %sum_ids5 = add i32 %sum_ids4, %ff_i
  %sum_ids6 = add i32 %sum_ids5, %null_i
  %ids_f = uitofp i32 %sum_ids6 to float
  %res0 = fadd float %dist, %bx
  %res1 = fadd float %res0, %ids_f
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %res1, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 2. Procedural AABB / Bounding-box Ray Query
define void @rt_bbox_custom_query(ptr addrspace(1) %accel, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %rq = call ptr @air.ray_query_create.bounding_box()
  %tx = uitofp i32 %tid to float
  %orig0 = insertelement <3 x float> <float 0.0, float 0.0, float -2.0>, float %tx, i32 0
  call void @air.ray_initialize(ptr %rq, ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> %orig0, float 0.015625, <3 x float> <float 0.0, float 0.0, float 1.0>, float 500.0)
  br label %loop.hdr

loop.hdr:
  %cont = call i1 @air.ray_proceed(ptr %rq)
  br i1 %cont, label %loop.body, label %loop.exit

loop.body:
  %is_op = call i1 @air.intersect_get_candidate_aabb_opaque(ptr %rq)
  %obj_o = call <3 x float> @air.intersect_get_object_ray_origin(ptr %rq)
  %obj_d = call <3 x float> @air.intersect_get_object_ray_direction(ptr %rq)
  %oz = extractelement <3 x float> %obj_o, i32 2
  %dz = extractelement <3 x float> %obj_d, i32 2
  %cand_t = fadd float %oz, %dz
  %t_use = select i1 %is_op, float %cand_t, float 2.5
  call void @air.ray_generate_intersection(ptr %rq, float %t_use)
  br label %loop.hdr

loop.exit:
  %dist = call float @air.intersect_get_distance(ptr %rq)
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %dist, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 3. Curve & Motion Ray Query (explicit curve parameter + motion time + one-shot helper)
define void @rt_curve_motion_query(ptr addrspace(1) %accel, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %rq = call ptr @air.ray_query_create.curve.motion()
  call void @air.ray_set_motion_time(ptr %rq, float 0.375)
  %mt = call float @air.ray_get_motion_time(ptr %rq)
  %hit4 = call <4 x float> @air.intersector_intersect_motion_curve(ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> <float 0.0, float 0.0, float -3.0>, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float 1.0>, float 100.0, float %mt)
  call void @air.ray_initialize(ptr %rq, ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> <float 0.0, float 0.0, float -3.0>, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float 1.0>, float 100.0)
  %c_ok = call i1 @air.ray_proceed(ptr %rq)
  br i1 %c_ok, label %do.hit, label %done

do.hit:
  call void @air.ray_generate_intersection(ptr %rq, float 1.5)
  call void @air.ray_terminate(ptr %rq)
  br label %done

done:
  %u = call float @air.intersect_get_curve_parameter(ptr %rq)
  %h1 = extractelement <4 x float> %hit4, i32 1
  %res = fadd float %h1, %u
  %res2 = fadd float %res, %mt
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %res2, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 4. Multi-level MLAS Ray Query (up to 3 levels, software stack, zero bvh_stack_rtn_amd)
define void @rt_mlas_multi_level_query(ptr addrspace(1) %accel, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %rq = call ptr @air.ray_query_create.multi_level()
  call void @air.ray_initialize(ptr %rq, ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> <float 0.0, float 0.0, float -10.0>, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float 1.0>, float 1000.0)
  br label %loop.hdr

loop.hdr:
  %cont = call i1 @air.ray_proceed(ptr %rq)
  br i1 %cont, label %loop.body, label %loop.exit

loop.body:
  call void @air.ray_confirm_intersection(ptr %rq)
  br label %loop.hdr

loop.exit:
  %lvl = call i32 @air.intersect_get_instance_level(ptr %rq)
  %id0 = call i32 @air.intersect_get_instance_id_at_level(ptr %rq, i32 0)
  %id1 = call i32 @air.intersect_get_instance_id_at_level(ptr %rq, i32 1)
  %dist = call float @air.intersect_get_distance(ptr %rq)
  %s0 = add i32 %lvl, %id0
  %s1 = add i32 %s0, %id1
  %sf = uitofp i32 %s1 to float
  %out_v = fadd float %dist, %sf
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %out_v, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 5. Intersection Function Table (IFT) Dispatch (tests small inline vs large ACO indirect call)
define void @rt_ift_dispatch(ptr addrspace(1) %accel, ptr addrspace(1) %ift, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %rq = call ptr @air.ray_query_create.bounding_box()
  call void @air.ray_initialize(ptr %rq, ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> <float 0.0, float 0.0, float -4.0>, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float 1.0>, float 200.0)
  %slot = and i32 %tid, 15
  %fn_ptr = call ptr @air.intersection_function_table_get_function_pointer(ptr addrspace(1) %ift, i32 %slot)
  %t_arg = uitofp i32 %tid to float
  %custom_t = call float %fn_ptr(float %t_arg)
  %cont = call i1 @air.ray_proceed(ptr %rq)
  br i1 %cont, label %hit, label %done

hit:
  call void @air.ray_generate_intersection(ptr %rq, float %custom_t)
  br label %done

done:
  %dist = call float @air.intersect_get_distance(ptr %rq)
  %out_v = fadd float %dist, %custom_t
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %out_v, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 6. Visible Function Table (VFT) Dispatch (tests small inline vs large ACO indirect call)
define void @rt_vft_dispatch(ptr addrspace(1) %vft, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %slot = and i32 %tid, 31
  %fn_ptr = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %vft, i32 %slot)
  %x = uitofp i32 %tid to float
  %y = call float %fn_ptr(float %x)
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %y, ptr addrspace(1) %out_ptr, align 4
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10, !20, !30, !40, !50, !60}

!0 = !{i32 2, i32 7, i32 0}
!1 = !{!"Metal", i32 3, i32 2, i32 0}

; 1. rt_triangle_query
!10 = !{ptr @rt_triangle_query, !11, !12, !16}
!11 = !{}
!12 = !{!13, !14, !15}
!13 = !{i32 0, !"air.acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"instance_acceleration_structure"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float*"}
!15 = !{i32 2, !"air.thread_index_in_threadgroup"}
!16 = !{!"air.reqd_workgroup_size", i32 64, i32 1, i32 1}

; 2. rt_bbox_custom_query
!20 = !{ptr @rt_bbox_custom_query, !11, !12, !16}

; 3. rt_curve_motion_query
!30 = !{ptr @rt_curve_motion_query, !11, !12, !16}

; 4. rt_mlas_multi_level_query
!40 = !{ptr @rt_mlas_multi_level_query, !11, !12, !16, !41}
!41 = !{!"air.multi_level_instancing", i32 3}

; 5. rt_ift_dispatch
!50 = !{ptr @rt_ift_dispatch, !11, !51, !16}
!51 = !{!52, !53, !54, !55}
!52 = !{i32 0, !"air.acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"instance_acceleration_structure"}
!53 = !{i32 1, !"air.intersection_function_table", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"intersection_function_table<triangle_data, instancing>"}
!54 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float*"}
!55 = !{i32 3, !"air.thread_index_in_threadgroup"}

; 6. rt_vft_dispatch
!60 = !{ptr @rt_vft_dispatch, !11, !61, !16}
!61 = !{!62, !63, !64}
!62 = !{i32 0, !"air.visible_function_table", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"visible_function_table<float(float)>"}
!63 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float*"}
!64 = !{i32 2, !"air.thread_index_in_threadgroup"}
