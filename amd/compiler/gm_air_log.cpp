// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "gm_air_log.h"

#include "gm_air_module.h"

namespace gm::air {

const AirGlobalVar *air_constant_base(const AirModule &mod, uint32_t value_id) {
    for (int depth = 0; depth < 8; ++depth) {
        if (const AirGlobalVar *gv = mod.lookup_global(value_id)) return gv;
        const AirConstant *c = mod.lookup_constant(nullptr, value_id);
        if (!c || c->elems.empty()) return nullptr;
        if (c->kind == ValueKind::ConstExprGep) {
            for (size_t i = 1; i < c->elems.size(); ++i) {
                const AirConstant *index = mod.lookup_constant(nullptr, c->elems[i]);
                if (!index || (index->kind != ValueKind::ConstNull && index->int_val != 0u)) return nullptr;
            }
        } else if (c->kind != ValueKind::ConstExprCast) {
            return nullptr;
        }
        value_id = c->elems[0];
    }
    return nullptr;
}

bool air_string_constant(const AirModule &mod, const AirGlobalVar &gv, std::string &text) {
    if (gv.init_val_id == 0u || gv.value_type_id >= mod.types.size()) return false;
    const AirType &t = mod.types[gv.value_type_id];
    if (t.kind != TypeKind::Array || mod.type_size_bytes(t.elem_type) != 1u) return false;
    const AirConstant *c = mod.lookup_constant(nullptr, gv.init_val_id - 1u);
    if (!c || (c->kind != ValueKind::ConstDataSeq && c->kind != ValueKind::ConstNull)) return false;
    text.clear();
    for (uint64_t v : c->data) {
        if ((v & 0xFFu) == 0u) break;
        text.push_back(static_cast<char>(v));
    }
    return true;
}

std::vector<std::string> air_log_strings(const AirModule &mod) {
    std::vector<std::string> out;
    if (!mod.find_function_by_name("air.os_log")) return out;
    std::string text;
    for (const AirGlobalVar &gv : mod.globals)
        if (air_string_constant(mod, gv, text)) out.push_back(text);
    return out;
}

} // namespace gm::air
