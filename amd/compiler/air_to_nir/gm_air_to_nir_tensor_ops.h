// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// Metal tensor views (device descriptors, sliced handles and shader-allocated inline tensors) and the
// matmul2d operations built on them.
#ifndef GM_AIR_TO_NIR_TENSOR_OPS_H
#define GM_AIR_TO_NIR_TENSOR_OPS_H

#ifdef GM_AIR_HAS_MESA
#include "gm_air_to_nir_internal.h"

#include <functional>

namespace gm::air::detail {

// Element codes: 0..8 are the ones Apple's frontend passes to the typed tensor intrinsics.
enum class TensorElem : uint8_t { F32, F16, BF16, I8, U8, I16, U16, I32, U32, I4, U4, FP8E4M3, FP8E5M2, None };

unsigned tensor_elem_bits(TensorElem e);
TensorElem elem_from_token(const std::string &text); // operand types in operation names
TensorElem elem_from_datatype(uint64_t code);        // __tensor_ops_datatype of the framework headers

enum class TensorSpace : uint8_t { Device, Threadgroup, Thread };
bool space_from_token(const std::string &text, TensorSpace &space);

struct TensorView {
    TensorSpace space = TensorSpace::Device;
    TensorElem elem = TensorElem::None;
    uint32_t rank = 0;
    nir_def *elem_bytes = nullptr; // 64-bit, 0 for packed 4-bit; constant when the element type is known
    nir_def *odd = nullptr;        // 64-bit 0 or 1: elements in front of a packed view in its first byte
    nir_def *base = nullptr;       // 64-bit address, or 32-bit byte offset into shared/private memory
    nir_def *valid = nullptr;      // false: null, wrong rank or wrong element size
    nir_variable *thread_var = nullptr;
    nir_def *extent[kGmAirTensorDescMaxRank] = {}; // 64-bit elements, Metal order (innermost first)
    nir_def *stride[kGmAirTensorDescMaxRank] = {}; // 64-bit bytes, Metal order
    nir_def *origin[kGmAirTensorDescMaxRank] = {}; // optional 32-bit offsets of a sliced handle
};

// How an M x N (or operand) tile is divided between the threads of an execution scope.
// Every thread owns 8 elements of each of its 16x16 blocks, in the register layout of the
// Wave32 matrix instructions, so results never move between threads.
struct MatmulTile {
    uint32_t rows = 0, cols = 0;
    uint32_t simdgroups = 0; // 0: one thread owns the whole tile
    uint32_t split_rows = 1, split_cols = 1;
    uint32_t block_rows = 1, block_cols = 1; // blocks held by one simdgroup
    bool left_layout = false;

    static MatmulTile make(uint32_t rows, uint32_t cols, uint32_t threads, bool left_layout);
    uint32_t capacity() const {
        return simdgroups ? block_rows * block_cols * 8u : rows * cols;
    }
};

struct MatmulDesc {
    uint32_t m = 0, n = 0, k = 0; // k == 0: read from the operands
    bool transpose_left = false, transpose_right = false, accumulate = false;
};

// mpp::tensor_ops::convolution2d_descriptor. Sizes are innermost first; -1 follows the tensors.
struct ConvDesc {
    int32_t dest[4] = {}, source[4] = {}, kernel[2] = {}, stride[2] = {}, dilation[2] = {};
    bool accumulate = false;

    bool parse(const std::vector<uint32_t> &words);
    uint32_t elements() const; // of the result; 0 when dynamic or too large
};

// Folds __tensorops_impl_*_data_size, the storage size of a cooperative tensor.
bool fold_cooperative_size(const std::string &callee, const std::function<bool(size_t, uint64_t &)> &operand,
                           uint64_t &result);

struct TensorOpsLowering {
    AirToNirLowerer &l;
    nir_builder &b;
    const std::string &name;
    const AirInst &inst;
    const std::vector<AirVal> &args;
    AirVal &out;

    bool lower(bool &handled);

    // Folds the size operand of a shader-allocated tensor.
    static bool fold_alloca_count(AirToNirLowerer &l, const AirFunction &fn, uint32_t value_id,
                                  uint64_t &result, int depth = 0);

    struct Operand {
        TensorElem elem = TensorElem::None;
        TensorView view;
        bool raw = false; // cooperative tensor storage of this thread
        nir_variable *raw_var = nullptr;
        nir_def *raw_off = nullptr;
        MatmulTile raw_tile;
        bool swap = false; // logical (row, column) is Metal (innermost, outer)
    };

private:
    struct Line;

    bool unsupported(const std::string &why);
    bool constant(size_t index, uint64_t &value);
    bool null_operand(size_t index) const;
    uint32_t int_type(unsigned bits) const;
    bool read_indices(size_t index, uint32_t rank, unsigned bytes, bool is_signed, nir_def **values);
    bool index_format(const std::string &text, unsigned &bytes, bool &is_signed) const;

    nir_def *load_private(nir_variable *var, nir_def *byte_off, unsigned bits);
    void store_private(nir_variable *var, nir_def *byte_off, nir_def *value);
    bool private_object(const PointerRef &p, nir_variable *&var, nir_def *&off);

    bool global_view(const PointerRef &p, uint32_t rank, TensorElem elem, TensorView &view);
    bool private_view(const PointerRef &p, uint32_t rank, TensorElem elem, TensorSpace space,
                      unsigned index_bytes, TensorView &view);
    bool write_private(const PointerRef &p, uint32_t rank, nir_def *code, unsigned index_bytes,
                       nir_def *address, nir_def *present, nir_def *const *extents,
                       nir_def *const *strides);
    nir_def *axis_offset(const TensorView &view, unsigned dim, nir_def *at);
    PointerRef element_pointer(const TensorView &view, nir_def *const *coords, uint32_t pointee);

    bool lower_view_intrinsic(bool &handled);
    bool lower_init();
    bool lower_slice();
    bool lower_query(bool is_extent);
    bool lower_data_pointer();
    bool lower_vector_access(bool is_store);
    bool lower_element_access(bool is_store);

    bool lower_convolution(bool &handled);
    bool lower_convolution_run(std::string signature, bool cooperative, const ConvDesc &d);
    bool lower_convolution_transfer(const std::string &op, bool is_load, const ConvDesc &d);
    static bool fold_convolution_size(AirToNirLowerer &l, const AirFunction &fn, const AirInst &call,
                                      const std::string &callee, int depth, uint64_t &result);
    static bool constant_object(AirToNirLowerer &l, const AirFunction &fn, uint32_t value_id, uint32_t min_bytes,
                                uint32_t max_bytes, std::vector<uint32_t> &words);
    bool convolution_threads(size_t index, uint32_t &threads);
    nir_def *scope_thread(uint32_t threads);

    bool lower_matmul(bool &handled);
    bool lower_run(std::string signature, bool single_thread, bool cooperative, bool scales);
    bool lower_cooperative(const std::string &op);
    bool lower_cooperative_copy();
    bool lower_reduction_tensor(const std::string &op);
    bool lower_reduce(const std::string &op);
    bool trace_descriptor(uint32_t value_id, MatmulDesc &desc);
    bool inline_descriptor(size_t first, MatmulDesc &desc);
    uint32_t offset_index_bytes(uint32_t value_id) const;
    bool operand_view(size_t index, uint32_t kind, TensorSpace space, TensorElem elem, uint32_t rank,
                      TensorView &view);
    bool thread_count(size_t index, uint32_t &threads);

    void slot_position(const MatmulTile &tile, nir_def *slot, nir_def *&row, nir_def *&col);
    nir_def *inside(const TensorView &view, nir_def *const *coords);
    nir_def *load_raw(const TensorView &view, nir_def *const *coords, nir_def *guard);
    void store_raw(const TensorView &view, nir_def *const *coords, nir_def *guard, nir_def *value);
    nir_def *extent32(const TensorView &view, unsigned dim);
    nir_def *to_f32(nir_def *raw, TensorElem e);
    nir_def *to_i32(nir_def *raw, TensorElem e);
    nir_def *from_wide(nir_def *value, TensorElem e);
    nir_def *to_matrix_element(nir_def *raw, TensorElem e, enum glsl_base_type type);
    nir_def *stride_elements(const TensorView &view, unsigned dim);
    static void operand_coords(const Operand &o, nir_def *row, nir_def *col, nir_def **coords);
    nir_def *operand_element(const Operand &o, nir_def *row, nir_def *col, nir_def *guard);
    void emit_scalar(const MatmulDesc &d, const Operand &a, const Operand &c, const Operand &o,
                     const MatmulTile &tile, nir_def *k_end);
    void emit_wmma(const MatmulDesc &d, const Operand &a, const Operand &c, const Operand &o,
                   const MatmulTile &tile, nir_def *k_end, const enum glsl_base_type *elem, unsigned sign);
    void emit_shared(const MatmulDesc &d, const Operand &a, const Operand &c, const Operand &o,
                     const MatmulTile &tile, nir_def *k_end);
    nir_def *raw_element(const Operand &o, bool left, const Line &line, nir_def *k, nir_def *&held);
    bool share_operand(Operand &o, uint32_t threads);
    void share_barrier();
    void load_block(const Operand &o, bool left, nir_def *row, nir_def *col, nir_def *k_end,
                    nir_def *raw_block, enum glsl_base_type elem, nir_variable *var);
};

} // namespace gm::air::detail
#endif
#endif
