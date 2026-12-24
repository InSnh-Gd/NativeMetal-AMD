// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
//
// Raster order groups on GFX12: the ordered section of a pixel shader.
#include "gm_mesa_gfx_internal.h"

#include "compiler/nir/nir_builder.h"

namespace gm::gfx_detail {

namespace {

/* Everything another overlapping fragment could have changed, or could see. Reads that may be
 * reordered are of constant memory. */
bool
touches_shared_memory(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_global:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_image_load:
      return (nir_intrinsic_access(intr) & ACCESS_CAN_REORDER) == 0;
   default:
      return nir_intrinsic_writes_external_memory(intr);
   }
}

nir_instr *
find_in_node(nir_cf_node *node)
{
   nir_block *last = nir_cf_node_as_block(nir_cf_node_next(node));
   for (nir_block *block = nir_cf_node_cf_tree_first(node); block && block != last;
        block = nir_block_cf_tree_next(block)) {
      nir_foreach_instr (instr, block) {
         if (touches_shared_memory(instr))
            return instr;
      }
   }
   return nullptr;
}

} // namespace

void
insert_raster_order_section(nir_shader *fs_nir, bool sample_shading)
{
   if (!fs_nir->info.fs.pixel_interlock_ordered)
      return;
   if (sample_shading) {
      fs_nir->info.fs.pixel_interlock_ordered = false;
      fs_nir->info.fs.sample_interlock_ordered = true;
   }

   /* The barriers order the accesses; it is the coherent flag that makes a load skip the first level
    * cache, which may still hold what this compute unit read before the wait. */
   nir_foreach_function_impl (each, fs_nir) {
      nir_foreach_block (block, each) {
         nir_foreach_instr (instr, block) {
            if (!touches_shared_memory(instr))
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (nir_intrinsic_has_access(intr))
               nir_intrinsic_set_access(intr, static_cast<enum gl_access_qualifier>(
                                                  nir_intrinsic_access(intr) | ACCESS_COHERENT));
         }
      }
   }

   /* The wait must be reached exactly once by every fragment, so it goes outside control flow: before
    * the first access, or before the branch or loop that holds it. */
   nir_function_impl *impl = nir_shader_get_entrypoint(fs_nir);
   nir_cursor begin = nir_after_impl(impl);
   foreach_list_typed (nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_block) {
         bool found = false;
         nir_foreach_instr (instr, nir_cf_node_as_block(node)) {
            if (touches_shared_memory(instr)) {
               begin = nir_before_instr(instr);
               found = true;
               break;
            }
         }
         if (found)
            break;
      } else if (find_in_node(node)) {
         begin = nir_before_cf_node(node);
         break;
      }
   }

   const nir_variable_mode modes =
       static_cast<nir_variable_mode>(nir_var_image | nir_var_mem_ssbo | nir_var_mem_global);
   /* The section ends at the last export. The release makes this fragment's writes visible first. */
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_scoped_memory_barrier(&b, SCOPE_DEVICE, NIR_MEMORY_RELEASE, modes);
   nir_end_invocation_interlock(&b);

   b.cursor = begin;
   nir_begin_invocation_interlock(&b);
   nir_scoped_memory_barrier(&b, SCOPE_DEVICE, NIR_MEMORY_ACQUIRE, modes);
   nir_progress(true, impl, nir_metadata_control_flow);
}

} // namespace gm::gfx_detail
