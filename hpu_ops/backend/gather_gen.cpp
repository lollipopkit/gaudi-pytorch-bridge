/**
 * Copyright (c) 2021-2025 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "generated/backend/gather.h"
#include <algorithm>
#include <numeric>

namespace habana {

OutputMetaDataVector GatherMeta(const at::Stack& stack) {
  auto self = stack.at(0).toTensor();
  auto index = stack.at(2).toTensor();
  auto dim_ = stack.at(1).toInt();
  auto dim = at::maybe_wrap_dim(dim_, self.dim(), /*wrap_scalar=*/true);
  std::vector<int64_t> shape = self.sizes().vec();
  // gather shape check
  auto self_dims = std::max<int64_t>(1, self.dim());
  auto index_dims = std::max<int64_t>(1, index.dim());
  HABANA_ASSERT(
      self_dims == index_dims,
      "Index tensor must have the same number of dimensions as input tensor");
  for (int64_t i = 0; i < self_dims; ++i) {
    if (i != dim) {
      auto index_size = index.dim() == 0 ? 1 : index.size(i);
      auto self_size = self.dim() == 0 ? 1 : self.size(i);
      HABANA_ASSERT(
          index_size <= self_size,
          "Size does not match at dimension ",
          i,
          " expected index ",
          index.sizes(),
          " to be smaller than self ",
          self.sizes(),
          " apart from dimension ",
          dim_);
    }
  }
  if (self.dim() == index.dim()) {
    shape = index.sizes().vec();
  } else if (self.dim() == 0) {
    shape = index.sizes().vec();
  } else if (!shape.empty()) {
    // for index_select and other index ops
    shape[static_cast<size_t>(dim)] = index.numel();
  }
  OutputMetaDataVector metaVec(1);
  auto& meta = metaVec.front();
  meta.shape = shape;
  meta.dtype = self.scalar_type();
  return metaVec;
}

SharedMetaDataVector GatherSharedMeta(
    const at::Stack& stack,
    habana_helpers::HabanaExecutionMode /*unused*/) {
  auto self = stack_tensor(stack, 0);
  auto selfDtype = self.scalar_type();
  auto index = stack_tensor(stack, 2);
  auto rank = self.dim();
  if (common::IsInt64Supported() && selfDtype == c10::ScalarType::Long) {
    if (rank == 0) {
      return {};
    }
    auto lowered_rank = rank <= 4 ? rank + 1 : rank;
    SharedMetaDataVector meta;
    meta.reserve(1);
    auto& gatherElementsMeta = meta.emplace_back("gather_elements_fwd");
    gatherElementsMeta.inputs_data = {
        {lowered_rank, c10::ScalarType::Int},
        {lowered_rank, c10::ScalarType::Int}};
    gatherElementsMeta.outputs_data = {{lowered_rank, c10::ScalarType::Int}};
    return meta;
  }
  SharedMetaDataVector meta;
  meta.reserve(1);
  auto& gatherElementsMeta = meta.emplace_back("gather_elements_fwd");
  gatherElementsMeta.inputs_data = {
      {rank, selfDtype}, {rank, index.scalar_type()}};
  gatherElementsMeta.outputs_data = {{rank, selfDtype}};
  return meta;
}

FillParamsT FillGatherParams(const at::Stack& stack) {
  auto self = stack.at(0).toTensor();
  const auto dim_ = stack.at(1).toInt();
  const auto dim = get_dim_in_tpc_order(dim_, self.dim());
  at::Tensor indices = stack.at(2).toTensor();
  if (self.dim() != indices.dim()) {
    PARAMS_STUB(ns_GatherKernel::Params);
    params->axis = dim;
    return paramsT;
  }
  PARAMS_STUB(ns_GatherElementsKernel::Params);
  params->axis = dim;
  return paramsT;
}

void GatherElementsOperator::AddNode(
    synapse_helpers::graph& graph,
    const at::Stack& stack) {
  const auto self = stack.at(0).toTensor();
  const auto index = stack.at(2).toTensor();
  auto meta = GatherMeta(stack)[0];

  // Handle 0-D self before emitting any index cast node so no dangling
  // cast_i64_to_i32 node is left in the graph.
  if (common::IsInt64Supported() &&
      self.scalar_type() == c10::ScalarType::Long && self.dim() == 0) {
    if (meta.shape.empty()) {
      syn_out(0) = OpBackend::BuildIdentity(
          this, graph, syn_in(0), meta.shape, meta.dtype, 0);
    } else if (index.numel() == 0) {
      synSliceParamsV2 empty_slice{};
      std::fill_n(empty_slice.steps, HABANA_DIM_MAX, 1);
      empty_slice.axes[0] = 0;
      empty_slice.starts[0] = 0;
      empty_slice.ends[0] = 0;
      auto sliced = OpBackend::BuildNode(
          this,
          graph,
          {"slice",
           {syn_in(0)},
           {{meta.shape, meta.dtype, 0}},
           &empty_slice,
           sizeof(empty_slice)});
      syn_out(0) = std::move(sliced[0]);
    } else {
      syn_out(0) = OpBackend::BuildBroadcast(
          this, graph, syn_in(0), meta.shape, meta.dtype, 0);
    }
    return;
  }

  synTensor index_val;
  std::unique_ptr<synapse_helpers::tensor> index_casted;
  if (common::IsInt64Supported() &&
      index.scalar_type() == c10::ScalarType::Long) {
    index_casted = std::make_unique<synapse_helpers::tensor>(BuildCast(
        this,
        graph,
        syn_in(1),
        index.sizes(),
        index.scalar_type(),
        torch::kInt));
    index_val = index_casted->get();
  } else {
    index_val = syn_in(1);
  }

  // Synapse lacks a native gather_elements_fwd_i64 TPC kernel (synStatus 26).
  // Lower bit-exactly to gather_elements_fwd_i32 via int64 <-> int32x2
  // reinterpret_cast so all 64 bits (including values > 2^31) are preserved.
  if (common::IsInt64Supported() &&
      self.scalar_type() == c10::ScalarType::Long) {
    const auto rank = self.dim();

    const auto dim_ = stack.at(1).toInt();
    const auto dim = at::maybe_wrap_dim(dim_, rank, /*wrap_scalar=*/true);

    std::vector<int64_t> self_i32_flat_shape = self.sizes().vec();
    self_i32_flat_shape.back() *= 2;
    auto self_i32_flat = OpBackend::BuildNode(
        this,
        graph,
        {"reinterpret_cast",
         {syn_in(0)},
         {{self_i32_flat_shape, c10::ScalarType::Int}}});

    std::vector<int64_t> out_i32_flat_shape = meta.shape;
    out_i32_flat_shape.back() *= 2;

    if (rank <= 4) {
      std::vector<int64_t> self_i32_shape = self.sizes().vec();
      self_i32_shape.push_back(2);
      auto self_i32 = OpBackend::BuildReshape(
          this,
          graph,
          self_i32_flat[0].get(),
          self_i32_shape,
          c10::ScalarType::Int);

      std::vector<int64_t> idx_unsq_shape = meta.shape;
      idx_unsq_shape.push_back(1);
      auto idx_unsq = OpBackend::BuildReshape(
          this, graph, index_val, idx_unsq_shape, c10::ScalarType::Int);

      std::vector<int64_t> idx_bcast_shape = meta.shape;
      idx_bcast_shape.push_back(2);
      auto idx_bcast = OpBackend::BuildBroadcast(
          this, graph, idx_unsq.get(), idx_bcast_shape, c10::ScalarType::Int);

      ns_GatherElementsKernel::Params params{};
      params.axis = get_dim_in_tpc_order(dim, rank + 1);
      auto gathered_i32 = BuildOp(
          graph,
          "gather_elements_fwd_i32",
          {self_i32.get(), idx_bcast.get()},
          {{idx_bcast_shape, c10::ScalarType::Int}},
          &params,
          sizeof(params));

      auto gathered_flat = OpBackend::BuildReshape(
          this,
          graph,
          gathered_i32[0].get(),
          out_i32_flat_shape,
          c10::ScalarType::Int);
      auto out_i64 = OpBackend::BuildNode(
          this,
          graph,
          {"reinterpret_cast",
           {gathered_flat.get()},
           {{meta.shape, meta.dtype, 0}}});
      syn_out(0) = std::move(out_i64[0]);
      return;
    }

    // Rank 5: adding a trailing 2-dim would exceed Synapse's 5D tensor limit.
    // Slice low/high 32-bit words along the doubled innermost dim, gather both
    // in 5D int32, then interleave back to int64.
    HABANA_ASSERT(rank == 5, "Unsupported rank for int64 gather: ", rank);
    HABANA_ASSERT(
        !graph.is_dynamic_graph(),
        "5D int64 gather is not supported in dynamic shape graphs");
    synSliceParamsV2 slice_lo{};
    synSliceParamsV2 slice_hi{};
    std::fill_n(slice_lo.steps, HABANA_DIM_MAX, 1);
    std::fill_n(slice_hi.steps, HABANA_DIM_MAX, 1);
    for (int64_t i = 0; i < rank; ++i) {
      const auto dim_size = self_i32_flat_shape[static_cast<size_t>(rank - 1 - i)];
      slice_lo.axes[i] = static_cast<unsigned>(i);
      slice_lo.starts[i] = 0;
      slice_lo.ends[i] = static_cast<uint64_t>(dim_size);
      slice_lo.steps[i] = (i == 0) ? 2 : 1;

      slice_hi.axes[i] = static_cast<unsigned>(i);
      slice_hi.starts[i] = (i == 0 && dim_size > 1) ? 1 : 0;
      slice_hi.ends[i] = static_cast<uint64_t>(dim_size);
      slice_hi.steps[i] = (i == 0) ? 2 : 1;
    }

    auto self_lo = OpBackend::BuildNode(
        this,
        graph,
        {"slice",
         {self_i32_flat[0].get()},
         {{self.sizes().vec(), c10::ScalarType::Int}},
         &slice_lo,
         sizeof(slice_lo)});
    auto self_hi = OpBackend::BuildNode(
        this,
        graph,
        {"slice",
         {self_i32_flat[0].get()},
         {{self.sizes().vec(), c10::ScalarType::Int}},
         &slice_hi,
         sizeof(slice_hi)});

    ns_GatherElementsKernel::Params params{};
    params.axis = get_dim_in_tpc_order(dim, rank);
    auto out_lo = BuildOp(
        graph,
        "gather_elements_fwd_i32",
        {self_lo[0].get(), index_val},
        {{meta.shape, c10::ScalarType::Int}},
        &params,
        sizeof(params));
    auto out_hi = BuildOp(
        graph,
        "gather_elements_fwd_i32",
        {self_hi[0].get(), index_val},
        {{meta.shape, c10::ScalarType::Int}},
        &params,
        sizeof(params));

    const int64_t total_elems = std::accumulate(
        meta.shape.begin(), meta.shape.end(), int64_t{1}, std::multiplies<>());
    auto lo_2d = OpBackend::BuildReshape(
        this, graph, out_lo[0].get(), {total_elems, 1}, c10::ScalarType::Int);
    auto hi_2d = OpBackend::BuildReshape(
        this, graph, out_hi[0].get(), {total_elems, 1}, c10::ScalarType::Int);

    synConcatenateParams concat_params{};
    concat_params.axis = 0; // innermost dim in TPC order
    auto interleaved = OpBackend::BuildNode(
        this,
        graph,
        {"concat",
         {lo_2d.get(), hi_2d.get()},
         {{{total_elems, 2}, c10::ScalarType::Int}},
         &concat_params,
         sizeof(concat_params)});

    auto out_i32_flat = OpBackend::BuildReshape(
        this,
        graph,
        interleaved[0].get(),
        out_i32_flat_shape,
        c10::ScalarType::Int);
    auto out_i64 = OpBackend::BuildNode(
        this,
        graph,
        {"reinterpret_cast",
         {out_i32_flat.get()},
         {{meta.shape, meta.dtype, 0}}});
    syn_out(0) = std::move(out_i64[0]);
    return;
  }

  const auto& gather_params = FillGatherParams(stack);
  using namespace std::literals;
  auto gatherOp = BuildOp(
      graph,
      get_guid_with_precision("gather_elements_fwd"sv, ScalarType()),
      {syn_in(0), index_val},
      {{meta.shape, meta.dtype, 0}},
      gather_params.ptr(),
      gather_params.size());
  syn_out(0) = std::move(gatherOp[0]);
}

} // namespace habana
