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
declare ptr @air.ray_query_create.curve() local_unnamed_addr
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
declare <4 x float> @air.intersector_intersect(ptr addrspace(1), i32, i32, <3 x float>, float, <3 x float>, float, ptr addrspace(1)) local_unnamed_addr
declare <4 x float> @air.intersector_intersect_curve_ift(ptr addrspace(1), i32, i32, <3 x float>, float, <3 x float>, float, ptr addrspace(1)) local_unnamed_addr
declare <4 x float> @air.intersector_intersect_motion(ptr addrspace(1), i32, i32, <3 x float>, float, <3 x float>, float, float)
declare <4 x float> @air.intersector_intersect_motion_ift(ptr addrspace(1), i32, i32, <3 x float>, float, <3 x float>, float, float, ptr addrspace(1)) local_unnamed_addr

; Acceleration structure & IFT/VFT intrinsics
declare i1 @air.acceleration_structure_is_null(ptr addrspace(1)) local_unnamed_addr
declare i32 @air.acceleration_structure_get_bvh_offset(ptr addrspace(1)) local_unnamed_addr
declare ptr @air.intersection_function_table_get_function_pointer(ptr addrspace(1), i32) local_unnamed_addr
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32) local_unnamed_addr
declare ptr addrspace(1) @air.get_null_intersection_function_table() local_unnamed_addr
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, ptr addrspace(1) readonly, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1) local_unnamed_addr
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } @air.intersect.instancing.curve_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, ptr addrspace(1) readonly, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1) local_unnamed_addr
declare { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } @air.intersect.multi_level_instancing.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, ptr addrspace(1) readonly, ptr, i64, i8, ptr, ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1) local_unnamed_addr
declare { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } @air.intersect.triangle_data.primitive_motion(<3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, float, ptr addrspace(1) readonly, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1) local_unnamed_addr
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.instancing.primitive_motion(<3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, float, ptr addrspace(1) readonly, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1) local_unnamed_addr
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.intersect.instancing.triangle_data.world_space_data.primitive_motion.instance_motion(<3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, float, ptr addrspace(1) readonly, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1) local_unnamed_addr
declare { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } @air.intersect.multi_level_instancing.triangle_data.instance_motion(<3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, float, ptr addrspace(1) readonly, ptr, i64, i8, ptr, ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1) local_unnamed_addr
declare ptr @air.allocate_intersection_query() local_unnamed_addr
declare void @air.reset_intersection_query(ptr, <3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1) local_unnamed_addr
declare i1 @air.next_intersection_query(ptr) local_unnamed_addr
declare float @air.get_committed_distance_intersection_query(ptr readonly) local_unnamed_addr
declare void @air.deallocate_intersection_query(ptr) local_unnamed_addr
declare ptr @air.allocate_intersection_query.instancing.triangle_data() local_unnamed_addr
declare void @air.reset_intersection_query.instancing.triangle_data(ptr, <3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1) local_unnamed_addr
declare i1 @air.next_intersection_query.instancing.triangle_data(ptr) local_unnamed_addr
declare void @air.abort_intersection_query.instancing.triangle_data(ptr) local_unnamed_addr
declare void @air.commit_triangle_intersection_intersection_query.instancing.triangle_data(ptr) local_unnamed_addr
declare void @air.commit_bounding_box_intersection_intersection_query.instancing.triangle_data(ptr, float) local_unnamed_addr
declare void @air.deallocate_intersection_query.instancing.triangle_data(ptr) local_unnamed_addr
declare i32 @air.get_candidate_intersection_type_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare float @air.get_candidate_triangle_distance_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare <2 x float> @air.get_candidate_triangle_barycentric_coord_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare i1 @air.is_candidate_triangle_front_facing_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare <3 x float> @air.get_candidate_ray_origin_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare <3 x float> @air.get_candidate_ray_direction_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_candidate_object_to_world_transform_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_candidate_world_to_object_transform_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare i32 @air.get_committed_intersection_type_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare float @air.get_committed_distance_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare i32 @air.get_committed_instance_id_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare i32 @air.get_committed_user_instance_id_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare i32 @air.get_committed_primitive_id_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare i32 @air.get_committed_geometry_id_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare <2 x float> @air.get_committed_triangle_barycentric_coord_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare i1 @air.is_committed_triangle_front_facing_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_committed_object_to_world_transform_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_committed_world_to_object_transform_intersection_query.instancing.triangle_data(ptr readonly) local_unnamed_addr
declare ptr @air.allocate_intersection_query.multi_level_instancing.triangle_data(i8) local_unnamed_addr
declare void @air.reset_intersection_query.multi_level_instancing.triangle_data(ptr, <3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1) local_unnamed_addr
declare i1 @air.next_intersection_query.multi_level_instancing.triangle_data(ptr, i8) local_unnamed_addr
declare i32 @air.get_committed_instance_count_intersection_query.multi_level_instancing.triangle_data(ptr readonly) local_unnamed_addr
declare i32 @air.get_committed_instance_id_at_level_intersection_query.multi_level_instancing.triangle_data(ptr readonly, i32) local_unnamed_addr
declare float @air.get_committed_distance_intersection_query.multi_level_instancing.triangle_data(ptr readonly) local_unnamed_addr
declare void @air.deallocate_intersection_query.multi_level_instancing.triangle_data(ptr) local_unnamed_addr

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

; 7. Single-target constant-slot VFT (must NOT constant-fold when remap table is enabled)
define void @rt_vft_dispatch_const0(ptr addrspace(1) %vft, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %fn_ptr = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %vft, i32 0)
  %x = uitofp i32 %tid to float
  %y = call float %fn_ptr(float %x)
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %y, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 8. Out-of-range VFT location_index (31 >= kGmStageTableSlot) for fail-closed check
define void @rt_vft_bad_slot(ptr addrspace(1) %vft, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %fn_ptr = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %vft, i32 %tid)
  %x = uitofp i32 %tid to float
  %y = call float %fn_ptr(float %x)
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %y, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 9. Fragment shader VFT dispatch with remap table
define <4 x float> @rt_vft_frag(ptr addrspace(1) %vft, ptr addrspace(1) readonly %slot_buf) local_unnamed_addr {
entry:
  %slot = load i32, ptr addrspace(1) %slot_buf, align 4
  %fn_ptr = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %vft, i32 %slot)
  %y = call float %fn_ptr(float 4.0)
  %r0 = insertelement <4 x float> undef, float %y, i32 0
  %r1 = insertelement <4 x float> %r0, float 0.0, i32 1
  %r2 = insertelement <4 x float> %r1, float 0.0, i32 2
  %r3 = insertelement <4 x float> %r2, float 1.0, i32 3
  ret <4 x float> %r3
}

; 10. Render-stage shadow ray query (mirrors test-metal3-raytracing.m shadow_vs / shadow_fs)
define <4 x float> @shadow_vs(i32 %vid) local_unnamed_addr {
entry:
  %c1 = icmp eq i32 %vid, 1
  %c2 = icmp eq i32 %vid, 2
  %px1 = select i1 %c1, float 3.0, float -1.0
  %px = select i1 %c2, float -1.0, float %px1
  %py = select i1 %c2, float 3.0, float -1.0
  %p0 = insertelement <4 x float> undef, float %px, i32 0
  %p1 = insertelement <4 x float> %p0, float %py, i32 1
  %p2 = insertelement <4 x float> %p1, float 0.0, i32 2
  %p3 = insertelement <4 x float> %p2, float 1.0, i32 3
  ret <4 x float> %p3
}

define <4 x float> @shadow_fs(<4 x float> %pos, ptr addrspace(1) %accel) local_unnamed_addr {
entry:
  %px = extractelement <4 x float> %pos, i32 0
  %left = fcmp olt float %px, 16.0
  %ox = select i1 %left, float 0.25, float 3.0
  %orig = insertelement <3 x float> <float 0.0, float 0.25, float 0.0>, float %ox, i32 0
  %rq = call ptr @air.ray_query_create()
  call void @air.ray_initialize(ptr %rq, ptr addrspace(1) %accel, i32 4, i32 255, <3 x float> %orig, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float -1.0>, float 100.0)
  br label %loop.hdr

loop.hdr:
  %cont = call i1 @air.ray_proceed(ptr %rq)
  br i1 %cont, label %loop.body, label %loop.exit

loop.body:
  call void @air.ray_confirm_intersection(ptr %rq)
  br label %loop.hdr

loop.exit:
  %htype = call i32 @air.intersect_get_type(ptr %rq)
  %occ = icmp ne i32 %htype, 0
  %res = select i1 %occ, <4 x float> <float 0.25, float 0.25, float 0.75, float 1.0>, <4 x float> <float 0.875, float 0.875, float 0.125, float 1.0>
  ret <4 x float> %res
}

; 11. RT03 Slice C: IFT remap BO (AABB custom sphere + triangle any-hit + 0xFFFFFFFE opaque + 0xFFFFFFFF empty/OOB)
define { i1, float } @ift_aabb_sphere(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) local_unnamed_addr {
entry:
  %ox = extractelement <3 x float> %origin, i32 0
  %oy = extractelement <3 x float> %origin, i32 1
  %oz = extractelement <3 x float> %origin, i32 2
  %dx = extractelement <3 x float> %dir, i32 0
  %dy = extractelement <3 x float> %dir, i32 1
  %dz = extractelement <3 x float> %dir, i32 2
  %a0 = fmul float %dx, %dx
  %a1 = fmul float %dy, %dy
  %a2 = fmul float %dz, %dz
  %a01 = fadd float %a0, %a1
  %a = fadd float %a01, %a2
  %b0 = fmul float %ox, %dx
  %b1 = fmul float %oy, %dy
  %b2 = fmul float %oz, %dz
  %b01 = fadd float %b0, %b1
  %b_half = fadd float %b01, %b2
  %c0 = fmul float %ox, %ox
  %c1 = fmul float %oy, %oy
  %c2 = fmul float %oz, %oz
  %c01 = fadd float %c0, %c1
  %c_dot = fadd float %c01, %c2
  %c = fsub float %c_dot, 0.25
  %ac = fmul float %a, %c
  %b2_half = fmul float %b_half, %b_half
  %disc = fsub float %b2_half, %ac
  %ok_d = fcmp oge float %disc, 0.0
  %neg_b = fsub float 0.0, %b_half
  %t = fdiv float %neg_b, %a
  %ge_min = fcmp oge float %t, %tmin
  %le_max = fcmp ole float %t, %tmax
  %in_rng = and i1 %ge_min, %le_max
  %accept = and i1 %ok_d, %in_rng
  %t_out = select i1 %accept, float %t, float 0.0
  %s0 = insertvalue { i1, float } undef, i1 %accept, 0
  %s1 = insertvalue { i1, float } %s0, float %t_out, 1
  ret { i1, float } %s1
}

define i1 @ift_tri_anyhit(<2 x float> %bary) local_unnamed_addr {
entry:
  %bx = extractelement <2 x float> %bary, i32 0
  %acc = fcmp oge float %bx, 0.25
  ret i1 %acc
}

define void @rt_ift_intersector_remap(ptr addrspace(1) %accel, ptr addrspace(1) %ift, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %hit4 = call <4 x float> @air.intersector_intersect(ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> <float 0.0, float 0.0, float 0.0>, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float -1.0>, float 100.0, ptr addrspace(1) %ift)
  %d = extractelement <4 x float> %hit4, i32 1
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %d, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_ift_remap_bad_slot(ptr addrspace(1) %accel, ptr addrspace(1) %ift, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %hit4 = call <4 x float> @air.intersector_intersect(ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> <float 0.0, float 0.0, float 0.0>, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float -1.0>, float 100.0, ptr addrspace(1) %ift)
  %d = extractelement <4 x float> %hit4, i32 1
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %d, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 12. RT04: Curve sidecar + curve_parameter IFT & Motion sidecar (consumes motion_time)
define i1 @ift_curve_filter(float %u) local_unnamed_addr {
entry:
  %ok = fcmp oge float %u, 0.5
  ret i1 %ok
}

define void @rt_curve_sidecar_ift(ptr addrspace(1) %accel, ptr addrspace(1) %ift, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %hit4 = call <4 x float> @air.intersector_intersect_curve_ift(ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> <float 0.0, float 0.0, float -3.0>, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float 1.0>, float 100.0, ptr addrspace(1) %ift)
  %d = extractelement <4 x float> %hit4, i32 1
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %d, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_motion_sidecar_query(ptr addrspace(1) %accel, ptr addrspace(1) readonly %time_buf, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %t_ptr = getelementptr inbounds float, ptr addrspace(1) %time_buf, i32 %tid
  %mt = load float, ptr addrspace(1) %t_ptr, align 4
  %hit4 = call <4 x float> @air.intersector_intersect_motion(ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> <float 0.0, float 0.0, float -3.0>, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float 1.0>, float 100.0, float %mt)
  %d = extractelement <4 x float> %hit4, i32 1
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %d, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_motion_sidecar_ift(ptr addrspace(1) %accel, ptr addrspace(1) %ift, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %hit4 = call <4 x float> @air.intersector_intersect_motion_ift(ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> <float 0.0, float 0.0, float -3.0>, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float 1.0>, float 100.0, float 0.5, ptr addrspace(1) %ift)
  %d = extractelement <4 x float> %hit4, i32 1
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %d, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_curve_twophase_param(ptr addrspace(1) %accel, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %rq = call ptr @air.ray_query_create.curve()
  call void @air.ray_initialize(ptr %rq, ptr addrspace(1) %accel, i32 0, i32 255, <3 x float> <float 0.0, float 0.0, float -3.0>, float 0.0009765625, <3 x float> <float 0.0, float 0.0, float 1.0>, float 100.0)
  %cont = call i1 @air.ray_proceed(ptr %rq)
  %u = call float @air.intersect_get_curve_parameter(ptr %rq)
  %res = select i1 %cont, float %u, float 0.0
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %res, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 13. Real macOS 26 AIR multi_level_instancing (max_levels<3/4>) & >4 fail-closed
define void @rt_air_intersect_mlas3(ptr addrspace(1) %tlas, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %inst_ids = alloca [2 x i32], align 4
  %user_ids = alloca [2 x i32], align 4
  %ift = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %p_inst = getelementptr inbounds [2 x i32], ptr %inst_ids, i64 0, i64 0
  %p_user = getelementptr inbounds [2 x i32], ptr %user_ids, i64 0, i64 0
  %res = call { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } @air.intersect.multi_level_instancing.triangle_data(<3 x float> <float 0.0, float 0.0, float -5.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 100.0, ptr addrspace(1) readonly %tlas, i32 255, ptr addrspace(1) readonly %ift, ptr null, i64 0, i8 3, ptr nonnull %p_inst, ptr nonnull %p_user, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } %res, 1
  %lvl8 = extractvalue { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } %res, 5
  %lvlf = uitofp i8 %lvl8 to float
  %id0 = load i32, ptr %p_inst, align 4
  %id0f = uitofp i32 %id0 to float
  %uid1_ptr = getelementptr inbounds [2 x i32], ptr %user_ids, i64 0, i64 1
  %uid1 = load i32, ptr %uid1_ptr, align 4
  %uid1f = uitofp i32 %uid1 to float
  %s0 = fadd float %dist, %lvlf
  %s1 = fadd float %id0f, %uid1f
  %tot = fadd float %s0, %s1
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %tot, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_air_intersect_mlas4(ptr addrspace(1) %tlas, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %inst_ids = alloca [3 x i32], align 4
  %user_ids = alloca [3 x i32], align 4
  %ift = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %p_inst = getelementptr inbounds [3 x i32], ptr %inst_ids, i64 0, i64 0
  %p_user = getelementptr inbounds [3 x i32], ptr %user_ids, i64 0, i64 0
  %res = call { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } @air.intersect.multi_level_instancing.triangle_data(<3 x float> <float 0.0, float 0.0, float -5.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 100.0, ptr addrspace(1) readonly %tlas, i32 255, ptr addrspace(1) readonly %ift, ptr null, i64 0, i8 4, ptr nonnull %p_inst, ptr nonnull %p_user, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } %res, 1
  %lvl8 = extractvalue { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } %res, 5
  %lvlf = uitofp i8 %lvl8 to float
  %uid2_ptr = getelementptr inbounds [3 x i32], ptr %user_ids, i64 0, i64 2
  %uid2 = load i32, ptr %uid2_ptr, align 4
  %uid2f = uitofp i32 %uid2 to float
  %s0 = fadd float %dist, %lvlf
  %tot = fadd float %s0, %uid2f
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %tot, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_air_intersect_mlas5_bad(ptr addrspace(1) %tlas, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %inst_ids = alloca [4 x i32], align 4
  %user_ids = alloca [4 x i32], align 4
  %ift = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %res = call { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } @air.intersect.multi_level_instancing.triangle_data(<3 x float> <float 0.0, float 0.0, float -5.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 100.0, ptr addrspace(1) readonly %tlas, i32 255, ptr addrspace(1) readonly %ift, ptr null, i64 0, i8 5, ptr nonnull %inst_ids, ptr nonnull %user_ids, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } %res, 1
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %dist, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 14. Real macOS 26 AIR intersection_query<instancing, triangle_data>, untagged, and MLAS<3/4>
define void @rt_iq_instancing_tri(ptr addrspace(1) %tlas, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %q = call ptr @air.allocate_intersection_query.instancing.triangle_data()
  call void @air.reset_intersection_query.instancing.triangle_data(ptr %q, <3 x float> <float 0.0, float 0.0, float -5.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 100.0, ptr addrspace(1) readonly %tlas, i32 255, i32 1, i32 2, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  br label %loop.hdr

loop.hdr:
  %cont = call i1 @air.next_intersection_query.instancing.triangle_data(ptr %q)
  br i1 %cont, label %loop.body, label %loop.exit

loop.body:
  %ctype = call i32 @air.get_candidate_intersection_type_intersection_query.instancing.triangle_data(ptr readonly %q)
  %is_tri = icmp eq i32 %ctype, 1
  br i1 %is_tri, label %do.tri, label %do.bbox

do.tri:
  %ct = call float @air.get_candidate_triangle_distance_intersection_query.instancing.triangle_data(ptr readonly %q)
  %cb = call <2 x float> @air.get_candidate_triangle_barycentric_coord_intersection_query.instancing.triangle_data(ptr readonly %q)
  %cff = call i1 @air.is_candidate_triangle_front_facing_intersection_query.instancing.triangle_data(ptr readonly %q)
  %ok_t = fcmp ogt float %ct, 0.0
  %ok_tri = select i1 %cff, i1 %ok_t, i1 false
  br i1 %ok_tri, label %commit.tri, label %loop.hdr

commit.tri:
  call void @air.commit_triangle_intersection_intersection_query.instancing.triangle_data(ptr %q)
  br label %loop.hdr

do.bbox:
  %ro = call <3 x float> @air.get_candidate_ray_origin_intersection_query.instancing.triangle_data(ptr readonly %q)
  %rd = call <3 x float> @air.get_candidate_ray_direction_intersection_query.instancing.triangle_data(ptr readonly %q)
  %cotw = call { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_candidate_object_to_world_transform_intersection_query.instancing.triangle_data(ptr readonly %q)
  %cwto = call { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_candidate_world_to_object_transform_intersection_query.instancing.triangle_data(ptr readonly %q)
  %c0 = extractvalue { <3 x float>, <3 x float>, <3 x float>, <3 x float> } %cotw, 0
  %w0 = extractvalue { <3 x float>, <3 x float>, <3 x float>, <3 x float> } %cwto, 0
  %rox = extractelement <3 x float> %ro, i32 0
  %rdz = extractelement <3 x float> %rd, i32 2
  %c0x = extractelement <3 x float> %c0, i32 0
  %w0x = extractelement <3 x float> %w0, i32 0
  %bt0 = fadd float %rox, %rdz
  %bt1 = fadd float %c0x, %w0x
  %bt = fadd float %bt0, %bt1
  call void @air.commit_bounding_box_intersection_intersection_query.instancing.triangle_data(ptr %q, float %bt)
  call void @air.abort_intersection_query.instancing.triangle_data(ptr %q)
  br label %loop.hdr

loop.exit:
  %htype = call i32 @air.get_committed_intersection_type_intersection_query.instancing.triangle_data(ptr readonly %q)
  %dist = call float @air.get_committed_distance_intersection_query.instancing.triangle_data(ptr readonly %q)
  %iid = call i32 @air.get_committed_instance_id_intersection_query.instancing.triangle_data(ptr readonly %q)
  %uid = call i32 @air.get_committed_user_instance_id_intersection_query.instancing.triangle_data(ptr readonly %q)
  %pid = call i32 @air.get_committed_primitive_id_intersection_query.instancing.triangle_data(ptr readonly %q)
  %gid = call i32 @air.get_committed_geometry_id_intersection_query.instancing.triangle_data(ptr readonly %q)
  %bary = call <2 x float> @air.get_committed_triangle_barycentric_coord_intersection_query.instancing.triangle_data(ptr readonly %q)
  %ff = call i1 @air.is_committed_triangle_front_facing_intersection_query.instancing.triangle_data(ptr readonly %q)
  %otw = call { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_committed_object_to_world_transform_intersection_query.instancing.triangle_data(ptr readonly %q)
  %wto = call { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_committed_world_to_object_transform_intersection_query.instancing.triangle_data(ptr readonly %q)
  %otw3 = extractvalue { <3 x float>, <3 x float>, <3 x float>, <3 x float> } %otw, 3
  %wto3 = extractvalue { <3 x float>, <3 x float>, <3 x float>, <3 x float> } %wto, 3
  %tx = extractelement <3 x float> %otw3, i32 0
  %wx = extractelement <3 x float> %wto3, i32 0
  %bu = extractelement <2 x float> %bary, i32 0
  %sum_i = add i32 %htype, %iid
  %sum_i2 = add i32 %uid, %pid
  %sum_i3 = add i32 %sum_i, %sum_i2
  %sum_i4 = add i32 %sum_i3, %gid
  %fi = uitofp i32 %sum_i4 to float
  %fff = select i1 %ff, float 1.0, float 0.0
  %r0 = fadd float %dist, %fi
  %r1 = fadd float %tx, %wx
  %r2 = fadd float %bu, %fff
  %r3 = fadd float %r0, %r1
  %tot = fadd float %r3, %r2
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %tot, ptr addrspace(1) %out_ptr, align 4
  call void @air.deallocate_intersection_query.instancing.triangle_data(ptr %q)
  ret void
}

define void @rt_iq_notags_default(ptr addrspace(1) %blas, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %q = call ptr @air.allocate_intersection_query()
  call void @air.reset_intersection_query(ptr %q, <3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 10.0, ptr addrspace(1) readonly %blas, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false)
  %cont = call i1 @air.next_intersection_query(ptr %q)
  %d = call float @air.get_committed_distance_intersection_query(ptr readonly %q)
  %res = select i1 %cont, float %d, float 0.0
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %res, ptr addrspace(1) %out_ptr, align 4
  call void @air.deallocate_intersection_query(ptr %q)
  ret void
}

define void @rt_iq_mlas3(ptr addrspace(1) %tlas, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %q = call ptr @air.allocate_intersection_query.multi_level_instancing.triangle_data(i8 3)
  call void @air.reset_intersection_query.multi_level_instancing.triangle_data(ptr %q, <3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 100.0, ptr addrspace(1) readonly %tlas, i32 255, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %cont = call i1 @air.next_intersection_query.multi_level_instancing.triangle_data(ptr %q, i8 3)
  %cnt = call i32 @air.get_committed_instance_count_intersection_query.multi_level_instancing.triangle_data(ptr readonly %q)
  %id1 = call i32 @air.get_committed_instance_id_at_level_intersection_query.multi_level_instancing.triangle_data(ptr readonly %q, i32 1)
  %d = call float @air.get_committed_distance_intersection_query.multi_level_instancing.triangle_data(ptr readonly %q)
  %sum = add i32 %cnt, %id1
  %sf = uitofp i32 %sum to float
  %tot = fadd float %d, %sf
  %res = select i1 %cont, float %tot, float %d
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %res, ptr addrspace(1) %out_ptr, align 4
  call void @air.deallocate_intersection_query.multi_level_instancing.triangle_data(ptr %q)
  ret void
}

define void @rt_iq_mlas4(ptr addrspace(1) %tlas, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %q = call ptr @air.allocate_intersection_query.multi_level_instancing.triangle_data(i8 4)
  call void @air.reset_intersection_query.multi_level_instancing.triangle_data(ptr %q, <3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 100.0, ptr addrspace(1) readonly %tlas, i32 255, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %cont = call i1 @air.next_intersection_query.multi_level_instancing.triangle_data(ptr %q, i8 4)
  %cnt = call i32 @air.get_committed_instance_count_intersection_query.multi_level_instancing.triangle_data(ptr readonly %q)
  %id2 = call i32 @air.get_committed_instance_id_at_level_intersection_query.multi_level_instancing.triangle_data(ptr readonly %q, i32 2)
  %d = call float @air.get_committed_distance_intersection_query.multi_level_instancing.triangle_data(ptr readonly %q)
  %sum = add i32 %cnt, %id2
  %sf = uitofp i32 %sum to float
  %tot = fadd float %d, %sf
  %res = select i1 %cont, float %tot, float %d
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %res, ptr addrspace(1) %out_ptr, align 4
  call void @air.deallocate_intersection_query.multi_level_instancing.triangle_data(ptr %q)
  ret void
}

define void @rt_iq_mlas5_bad(ptr addrspace(1) %tlas, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %q = call ptr @air.allocate_intersection_query.multi_level_instancing.triangle_data(i8 5)
  call void @air.deallocate_intersection_query.multi_level_instancing.triangle_data(ptr %q)
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float 0.0, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 15. Real macOS 26 AIR @air.intersect.instancing.triangle_data (AABB IFT) & curve_data (sidecar + IFT)
define <{ i1, float }> @ift_aabb_packed_sphere(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) local_unnamed_addr {
entry:
  %oz = extractelement <3 x float> %origin, i32 2
  %dz = extractelement <3 x float> %dir, i32 2
  %neg_oz = fsub float 0.0, %oz
  %t_raw = fdiv float %neg_oz, %dz
  %t = fsub float %t_raw, 0.5
  %ge_min = fcmp oge float %t, %tmin
  %le_max = fcmp ole float %t, %tmax
  %acc = and i1 %ge_min, %le_max
  %t_sel = select i1 %acc, float %t, float 0.0
  %s0 = insertvalue <{ i1, float }> undef, i1 %acc, 0
  %s1 = insertvalue <{ i1, float }> %s0, float %t_sel, 1
  ret <{ i1, float }> %s1
}

define { float, i8 } @ift_aabb_swapped(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) local_unnamed_addr {
entry:
  %mid = fadd float %tmin, %tmax
  %t = fmul float %mid, 0.5
  %s0 = insertvalue { float, i8 } undef, float %t, 0
  %s1 = insertvalue { float, i8 } %s0, i8 1, 1
  ret { float, i8 } %s1
}

define i64 @ift_aabb_packed_i64(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) local_unnamed_addr {
entry:
  %t = fadd float %tmin, 2.5
  %t_bits = bitcast float %t to i32
  %hi = zext i32 %t_bits to i64
  %hi_sh = shl i64 %hi, 32
  %packed = or i64 %hi_sh, 1
  ret i64 %packed
}

define <2 x i32> @ift_aabb_v2i32(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) local_unnamed_addr {
entry:
  %t = fadd float %tmin, 3.25
  %t_bits = bitcast float %t to i32
  %v0 = insertelement <2 x i32> undef, i32 1, i32 0
  %v1 = insertelement <2 x i32> %v0, i32 %t_bits, i32 1
  ret <2 x i32> %v1
}

define float @ift_aabb_bad_f32(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) local_unnamed_addr {
entry:
  %t = fadd float %tmin, 1.0
  ret float %t
}

define void @rt_air_intersect_ift_aabb(ptr addrspace(1) %scene, ptr addrspace(1) %ift, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %res = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float> <float 0.0, float 0.0, float -3.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 100.0, ptr addrspace(1) readonly %scene, i32 255, ptr addrspace(1) readonly %ift, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ht = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } %res, 0
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } %res, 1
  %is_bbox = icmp eq i32 %ht, 2
  %out_v = select i1 %is_bbox, float %dist, float -1.0
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %out_v, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_air_intersect_curve_null(ptr addrspace(1) %scene, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %null_ift = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %res = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } @air.intersect.instancing.curve_data(<3 x float> <float 0.0, float 0.0, float -3.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 100.0, ptr addrspace(1) readonly %scene, i32 255, ptr addrspace(1) readonly %null_ift, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ht = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } %res, 0
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } %res, 1
  %u = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } %res, 7
  %is_curve = icmp eq i32 %ht, 3
  %sum = fadd float %dist, %u
  %out_v = select i1 %is_curve, float %sum, float -1.0
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %out_v, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_air_intersect_curve_ift(ptr addrspace(1) %scene, ptr addrspace(1) %ift, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %res = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } @air.intersect.instancing.curve_data(<3 x float> <float 0.0, float 0.0, float -3.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 100.0, ptr addrspace(1) readonly %scene, i32 255, ptr addrspace(1) readonly %ift, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ht = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } %res, 0
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } %res, 1
  %u = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } %res, 7
  %is_curve = icmp eq i32 %ht, 3
  %sum = fadd float %dist, %u
  %out_v = select i1 %is_curve, float %sum, float -1.0
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %out_v, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_var_wg_curve(ptr addrspace(1) %scene, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %null_ift = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %res = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } @air.intersect.instancing.curve_data(<3 x float> <float 0.0, float 0.0, float -3.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 100.0, ptr addrspace(1) readonly %scene, i32 255, ptr addrspace(1) readonly %null_ift, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ht = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } %res, 0
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } %res, 1
  %prim = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } %res, 2
  %inst = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } %res, 5
  %u = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, float } %res, 7
  %is_curve = icmp eq i32 %ht, 3
  %ids = add i32 %prim, %inst
  %ids_f = uitofp i32 %ids to float
  %sum0 = fadd float %dist, %u
  %sum = fadd float %sum0, %ids_f
  %out_v = select i1 %is_curve, float %sum, float -1.0
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %out_v, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; 16. Real Apple AIR @air.intersect.*motion* (non-instancing prim, AABB+IFT, world_space_data)
define void @rt_air_intersect_motion_prim(ptr addrspace(1) %scene, ptr addrspace(1) readonly %time_buf, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %tptr = getelementptr inbounds float, ptr addrspace(1) %time_buf, i32 %tid
  %rtime = load float, ptr addrspace(1) %tptr, align 4
  %null_ift = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %res = call { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } @air.intersect.triangle_data.primitive_motion(<3 x float> <float 0.0, float 0.0, float -5.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 20.0, ptr addrspace(1) readonly %scene, float %rtime, ptr addrspace(1) readonly %null_ift, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, i32 -1, i32 0, i1 false)
  %ht = extractvalue { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } %res, 0
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } %res, 1
  %bary = extractvalue { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } %res, 5
  %ff = extractvalue { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } %res, 6
  %bx = extractelement <2 x float> %bary, i32 0
  %by = extractelement <2 x float> %bary, i32 1
  %ff_f = select i1 %ff, float 1.0, float 0.0
  %s0 = fadd float %dist, %bx
  %s1 = fadd float %s0, %by
  %s2 = fadd float %s1, %ff_f
  %is_tri = icmp eq i32 %ht, 1
  %out_v = select i1 %is_tri, float %s2, float -1.0
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %out_v, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_air_intersect_motion_aabb_ift(ptr addrspace(1) %scene, ptr addrspace(1) %ift, ptr addrspace(1) readonly %time_buf, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %tptr = getelementptr inbounds float, ptr addrspace(1) %time_buf, i32 %tid
  %rtime = load float, ptr addrspace(1) %tptr, align 4
  %res = call { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.instancing.primitive_motion(<3 x float> <float 2.0, float 0.0, float -5.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 20.0, ptr addrspace(1) readonly %scene, i32 255, float %rtime, ptr addrspace(1) readonly %ift, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ht = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32 } %res, 0
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32 } %res, 1
  %is_bbox = icmp eq i32 %ht, 2
  %out_v = select i1 %is_bbox, float %dist, float -1.0
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %out_v, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_air_intersect_motion_world(ptr addrspace(1) %scene, ptr addrspace(1) readonly %time_buf, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %tptr = getelementptr inbounds float, ptr addrspace(1) %time_buf, i32 %tid
  %rtime = load float, ptr addrspace(1) %tptr, align 4
  %null_ift = call ptr addrspace(1) @air.get_null_intersection_function_table()
  ; Matches macOS 26.7 metalfe trace_motion_both layout: fields 9..12 = world_to_object, fields 13..16 = object_to_world.
  %res = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.intersect.instancing.triangle_data.world_space_data.primitive_motion.instance_motion(<3 x float> <float 2.0, float 1.0, float -5.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 20.0, ptr addrspace(1) readonly %scene, i32 255, float %rtime, ptr addrspace(1) readonly %null_ift, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ht = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %res, 0
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %res, 1
  %otw3 = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %res, 16
  %tx = extractelement <3 x float> %otw3, i32 0
  %sum = fadd float %dist, %tx
  %is_tri = icmp eq i32 %ht, 1
  %out_v = select i1 %is_tri, float %sum, float -1.0
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %out_v, ptr addrspace(1) %out_ptr, align 4
  ret void
}

define void @rt_air_intersect_motion_mlas2(ptr addrspace(1) %scene, ptr addrspace(1) readonly %time_buf, ptr addrspace(1) writeonly %out_buf, i32 %tid) local_unnamed_addr {
entry:
  %tptr = getelementptr inbounds float, ptr addrspace(1) %time_buf, i32 %tid
  %rtime = load float, ptr addrspace(1) %tptr, align 4
  %inst_ids = alloca [2 x i32], align 4
  %user_ids = alloca [2 x i32], align 4
  %null_ift = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %res = call { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } @air.intersect.multi_level_instancing.triangle_data.instance_motion(<3 x float> <float 14.0, float 42.0, float -5.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0009765625, float 20.0, ptr addrspace(1) readonly %scene, i32 255, float %rtime, ptr addrspace(1) readonly %null_ift, ptr null, i64 0, i8 2, ptr %inst_ids, ptr %user_ids, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ht = extractvalue { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } %res, 0
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), i8, <2 x float>, i1 } %res, 1
  %is_tri = icmp eq i32 %ht, 1
  %out_v = select i1 %is_tri, float %dist, float -1.0
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %out_v, ptr addrspace(1) %out_ptr, align 4
  ret void
}

; Metadata-less Apple macOS 26.7 metalfe intersection function shapes (NO !air.intersection entry)
define <{ i1, float }> @ift_nometa_aabb_sphere(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) local_unnamed_addr {
entry:
  %mid = fmul float %tmax, 0.5
  %ok = fcmp oge float %mid, %tmin
  %r0 = insertvalue <{ i1, float }> undef, i1 %ok, 0
  %r1 = insertvalue <{ i1, float }> %r0, float %mid, 1
  ret <{ i1, float }> %r1
}

define i1 @ift_nometa_curve_filter(float %u) local_unnamed_addr {
entry:
  %ok = fcmp oge float %u, 0.5
  ret i1 %ok
}

define i32 @ift_nometa_bad(i32 %x) local_unnamed_addr {
entry:
  %r = add i32 %x, 1
  ret i32 %r
}

; Apple Clang 21 direct string tags in !air.intersection + 3-field Cycles bbox return <{ i1, i1, float }>
define <{ i1, i1, float }> @ift_clang21_direct_bbox(<3 x float> %worig, <3 x float> %wdir, float %tmin, float %tmax) local_unnamed_addr {
entry:
  %mid = fmul float %tmax, 0.25
  %ok = fcmp oge float %mid, %tmin
  %r0 = insertvalue <{ i1, i1, float }> undef, i1 %ok, 0
  %r1 = insertvalue <{ i1, i1, float }> %r0, i1 true, 1
  %r2 = insertvalue <{ i1, i1, float }> %r1, float %mid, 2
  ret <{ i1, i1, float }> %r2
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10, !20, !30, !40, !50, !60, !70, !80, !120, !130, !160, !170, !190, !200, !210, !215, !220, !230, !240, !250, !255, !260, !270, !280, !290, !295, !296, !297, !298, !294}
!air.vertex = !{!100}
!air.fragment = !{!90, !110}
!air.intersection = !{!140, !150, !180, !300, !310, !320, !330, !340, !350}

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

; 7. rt_vft_dispatch_const0
!70 = !{ptr @rt_vft_dispatch_const0, !11, !61, !16}

; 8. rt_vft_bad_slot (location_index 31 >= kGmStageTableSlot)
!80 = !{ptr @rt_vft_bad_slot, !11, !81, !16}
!81 = !{!82, !63, !64}
!82 = !{i32 0, !"air.visible_function_table", !"air.location_index", i32 31, i32 1, !"air.arg_type_name", !"visible_function_table<float(float)>"}

; 9. rt_vft_frag
!90 = !{ptr @rt_vft_frag, !91, !93}
!91 = !{!92}
!92 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!93 = !{!62, !94}
!94 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint*"}

; 10. shadow_vs / shadow_fs
!100 = !{ptr @shadow_vs, !101, !103}
!101 = !{!102}
!102 = !{!"air.position", !"air.arg_type_name", !"float4"}
!103 = !{!104}
!104 = !{i32 0, !"air.vertex_id"}

!110 = !{ptr @shadow_fs, !91, !111}
!111 = !{!112, !113}
!112 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4"}
!113 = !{i32 1, !"air.acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"instance_acceleration_structure"}

; 11. RT03 Slice C: IFT remap intersector + intersection functions
!120 = !{ptr @rt_ift_intersector_remap, !11, !51, !16}

!130 = !{ptr @rt_ift_remap_bad_slot, !11, !131, !16}
!131 = !{!52, !132, !54, !55}
!132 = !{i32 1, !"air.intersection_function_table", !"air.location_index", i32 31, i32 1, !"air.arg_type_name", !"intersection_function_table<triangle_data, instancing>"}

!140 = !{ptr @ift_aabb_sphere, !141, !142, !143}
!141 = !{}
!142 = !{!144, !145, !146, !147}
!143 = !{!"air.intersection_tags", !"bounding_box", !"instancing"}
!144 = !{i32 0, !"air.origin", !"air.arg_type_name", !"float3"}
!145 = !{i32 1, !"air.direction", !"air.arg_type_name", !"float3"}
!146 = !{i32 2, !"air.min_distance", !"air.arg_type_name", !"float"}
!147 = !{i32 3, !"air.max_distance", !"air.arg_type_name", !"float"}

!150 = !{ptr @ift_tri_anyhit, !151, !152, !153}
!151 = !{}
!152 = !{!154}
!153 = !{!"air.intersection_tags", !"triangle", !"triangle_data", !"instancing"}
!154 = !{i32 0, !"air.barycentric_coord", !"air.arg_type_name", !"float2"}

; 12. RT04: Curve sidecar + IFT and Motion sidecar metadata
!160 = !{ptr @rt_curve_sidecar_ift, !11, !51, !16}

!170 = !{ptr @rt_motion_sidecar_query, !11, !171, !16}
!171 = !{!52, !172, !54, !55}
!172 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float*"}

!180 = !{ptr @ift_curve_filter, !151, !181, !182}
!181 = !{!183}
!182 = !{!"air.intersection_tags", !"curve", !"curve_data", !"instancing"}
!183 = !{i32 0, !"air.curve_parameter", !"air.arg_type_name", !"float"}
!190 = !{ptr @rt_motion_sidecar_ift, !11, !51, !16}
!200 = !{ptr @rt_curve_twophase_param, !11, !12, !16}
!210 = !{ptr @rt_air_intersect_mlas3, !11, !12, !16}
!215 = !{ptr @rt_air_intersect_mlas4, !11, !12, !16}
!220 = !{ptr @rt_air_intersect_mlas5_bad, !11, !12, !16}
!230 = !{ptr @rt_iq_instancing_tri, !11, !12, !16}
!240 = !{ptr @rt_iq_notags_default, !11, !12, !16}
!250 = !{ptr @rt_iq_mlas3, !11, !12, !16}
!255 = !{ptr @rt_iq_mlas4, !11, !12, !16}
!260 = !{ptr @rt_iq_mlas5_bad, !11, !12, !16}
!270 = !{ptr @rt_air_intersect_ift_aabb, !11, !51, !16}
!280 = !{ptr @rt_air_intersect_curve_null, !11, !12, !16}
!290 = !{ptr @rt_air_intersect_curve_ift, !11, !51, !16}
; No air.reqd_workgroup_size -> workgroup_size_variable=true (real Metal compute default)
!295 = !{ptr @rt_var_wg_curve, !11, !12}
!296 = !{ptr @rt_air_intersect_motion_prim, !11, !171, !16}
!297 = !{ptr @rt_air_intersect_motion_aabb_ift, !11, !299, !16}
!298 = !{ptr @rt_air_intersect_motion_world, !11, !171, !16}
!294 = !{ptr @rt_air_intersect_motion_mlas2, !11, !171, !16}
!299 = !{!52, !53, !304, !305, !306}
!304 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float*"}
!305 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float*"}
!306 = !{i32 4, !"air.thread_index_in_threadgroup"}
!300 = !{ptr @ift_aabb_packed_sphere, !301, !142, !143}
!301 = !{!302, !303}
!302 = !{!"air.accept_intersection", !"air.arg_type_name", !"bool"}
!303 = !{!"air.distance", !"air.arg_type_name", !"float"}
!310 = !{ptr @ift_aabb_swapped, !311, !142, !143}
!311 = !{!303, !302}
!320 = !{ptr @ift_aabb_packed_i64, !141, !142, !143}
!330 = !{ptr @ift_aabb_v2i32, !141, !142, !143}
!340 = !{ptr @ift_aabb_bad_f32, !141, !142, !143}
!350 = !{ptr @ift_clang21_direct_bbox, !141, !351, !"air.bounding_box", !"air.instancing"}
!351 = !{!352, !353, !146, !147}
!352 = !{i32 0, !"air.world_space_origin", !"air.arg_type_name", !"float3"}
!353 = !{i32 1, !"air.world_space_direction", !"air.arg_type_name", !"float3"}
