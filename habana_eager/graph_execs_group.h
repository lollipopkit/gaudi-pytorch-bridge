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

#pragma once

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "backend/kernel/hpu_habana_launch_op_pt.h"
#include "backend/synapse_helpers/layout_utils.h"
#include "habana_eager/graph_dynamic.h"
#include "habana_eager/graph_exec.h"
#include "jit_fork/ir/ir.h"

namespace habana::graph {

using InputSymbolIndexMap = std::unordered_map<std::string, int64_t>;

class PrebuiltGuardMismatchError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct PrebuiltInputExpectation {
  enum class Kind : uint8_t {
    Tensor,
    None,
    Bool,
    Int,
    Double,
    String,
  };
  Kind kind = Kind::None;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  c10::ScalarType dtype = c10::ScalarType::Undefined;
  c10::DeviceType device_type = c10::DeviceType::CPU;
  c10::DeviceIndex device_index = -1;
  int64_t storage_offset = 0;
  bool bool_val = false;
  int64_t int_val = 0;
  double double_val = 0.0;
  std::string str_val;
};

struct PrebuiltOutputExpectation {
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  c10::ScalarType dtype = c10::ScalarType::Undefined;
  c10::DeviceType device_type = c10::DeviceType::CPU;
  c10::DeviceIndex device_index = -1;
};

struct PrebuiltRuntimeSig {
  std::vector<PrebuiltInputExpectation> inputs;
  std::vector<PrebuiltOutputExpectation> outputs;
};

class PrebuiltGraphExec {
 public:
  PrebuiltGraphExec(
      size_t graph_index,
      std::shared_ptr<habana::RecipeHolder> recipe_holder,
      uint64_t recipe_hash,
      std::string graph_name,
      size_t expected_num_inputs,
      size_t expected_perm_hash,
      std::vector<size_t> outputs_order,
      InputViewBaseSizes input_view_base_sizes,
      H2dScalesIndicesNames h2d_scales_idx_names,
      AdjacentCastFp8Indices adjacent_cast_fp8_indices,
      std::optional<PrebuiltRuntimeSig> runtime_sig = std::nullopt);

  bool has_runtime_sig() const {
    return m_runtime_sig.has_value();
  }

  torch::jit::Stack launch(
      const std::shared_ptr<PrebuiltGraphExec>& self_keepalive,
      torch::jit::Stack& inputs,
      std::vector<at::Tensor>& outputs);

  static void LaunchPrebuiltTask(
      std::shared_ptr<PrebuiltGraphExec> self,
      std::shared_ptr<habana::RecipeHolder> recipe_holder,
      torch::jit::Stack&& inputs,
      std::vector<at::Tensor>&& outputs,
      c10::hpu::HPUStream stream);

 private:
  torch::jit::Stack LaunchPrebuilt(
      std::shared_ptr<habana::RecipeHolder> recipe_holder,
      torch::jit::Stack stack,
      c10::hpu::HPUStream stream,
      std::optional<std::vector<at::Tensor>> maybe_outputs);

  size_t m_graph_index;
  // Weak reference owned by RecipeCacheLRU so HPUDeviceContextImpl::Finish()
  // destroys RecipeHolders before device & GC thread teardown.
  std::weak_ptr<habana::RecipeHolder> m_recipe_holder_weak;
  uint64_t m_recipe_hash;
  std::string m_graph_name;
  size_t m_expected_num_inputs;
  size_t m_expected_perm_hash;
  std::vector<size_t> m_outputs_order;
  InputViewBaseSizes m_input_view_base_sizes;
  H2dScalesIndicesNames m_h2d_scales_idx_names;
  AdjacentCastFp8Indices m_adjacent_cast_fp8_indices;
  std::optional<PrebuiltRuntimeSig> m_runtime_sig;
  bool m_is_pipeline_supported = false;
};

struct GraphExecsGroup {
  GraphExecsGroup(
      size_t recipe_id,
      std::shared_ptr<habana_torch::jit::Graph> graph,
      const std::string& parent_graph_name,
      torch::jit::Stack& example_inputs,
      const std::vector<bool>& is_reusable,
      bool dynamic,
      bool inference,
      bool has_preallocated_outputs,
      bool has_randoms,
      InputSymbolIndexMap in_symbol_idx_map,
      std::vector<habana_helpers::RangeInfo>& range_infos,
      std::vector<int64_t>& const_indexes,
      bool m_has_dynamic_marked_tensors);

  GraphExecsGroup(
      size_t recipe_id,
      std::shared_ptr<habana::RecipeHolder> recipe_holder,
      uint64_t recipe_hash,
      const std::string& parent_graph_name,
      size_t expected_num_inputs,
      size_t expected_storage_offsets_key,
      size_t expected_perm_hash,
      std::vector<size_t> outputs_order,
      InputViewBaseSizes input_view_base_sizes,
      H2dScalesIndicesNames h2d_scales_idx_names,
      AdjacentCastFp8Indices adjacent_cast_fp8_indices,
      std::optional<PrebuiltRuntimeSig> runtime_sig = std::nullopt);

  torch::jit::Stack launch(
      torch::jit::Stack& inputs,
      std::vector<at::Tensor>& outputs);

  CompiledRecipeMetadata GetCompiledMetadata() const;
  void FreezeRecipeMetadata();

  void ResetSeed();

  GraphExecsGroup() = delete;
  GraphExecsGroup(const GraphExecsGroup&) = delete;
  GraphExecsGroup(GraphExecsGroup&&) = default;
  GraphExecsGroup& operator=(const GraphExecsGroup&) = delete;

 private:
  size_t m_graph_group_index;
  std::shared_ptr<habana_torch::jit::Graph> m_original_graph;
  std::string m_parent_graph_name;
  std::string m_graphs_group_name;
  bool m_dynamic;
  bool m_inference;

  bool m_has_preallocated_outputs = false;
  const bool m_has_randoms;
  InputSymbolIndexMap m_in_symbol_idx_map;
  std::vector<habana_helpers::RangeInfo> m_range_infos;
  std::vector<int64_t> m_const_indexes;
  bool m_has_dynamic_marked_tensors = false;

  std::vector<bool> m_is_reusable;

  std::unordered_map<std::size_t, GraphExec> m_graph_exec_storage;
  std::shared_ptr<PrebuiltGraphExec> m_prebuilt_exec;
  size_t m_primary_key = 0;
  bool m_metadata_frozen = false;

  static std::size_t generate_key(torch::jit::Stack& stack);

  void CopyGraphAndEmplace(size_t key);

  size_t generate_graph_index();

  void RunGraphGroupPasses();
};

} // namespace habana::graph
