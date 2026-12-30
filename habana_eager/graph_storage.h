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

#include <vector>

#include "habana_eager/graph_execs_group.h"
#include "jit_fork/ir/ir.h"

namespace habana::graph {

struct CacheEnvInfo {
  std::string cache_path;
  bool disk_cache_enabled = false;
  bool is_dynamic_quantization = false;
  std::string cache_id_suffix;
  std::string libs_env_hash;
};

class GraphStorage {
 public:
  static GraphStorage& get();

  CacheEnvInfo get_cache_env_info() const;

  size_t add_new_recipe(
      std::shared_ptr<habana_torch::jit::Graph> graph,
      const std::string& parent_graph_name,
      torch::jit::Stack& example_inputs,
      const std::vector<bool>& is_reusable,
      bool dynamic,
      bool inference,
      bool has_preallocated_outputs,
      bool has_randoms,
      InputSymbolIndexMap& in_symbol_idx_map,
      std::vector<habana_helpers::RangeInfo>& range_infos,
      std::vector<int64_t>& const_indexes,
      bool has_dynamic_marked_tensors);
  std::optional<size_t> add_prebuilt_recipe(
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
  CompiledRecipeMetadata get_recipe_metadata(size_t recipe_id);
  void freeze_recipe_metadata(size_t recipe_id);
  void flush_recipe_disk_cache();
  torch::jit::Stack launch_recipe(
      size_t recipe_id,
      torch::jit::Stack& inputs,
      std::vector<at::Tensor>& outputs,
      const std::string& parent_graph_name);
  void reset_seeds();

 private:
  GraphStorage() {};
  GraphStorage(const GraphStorage&) = delete;
  GraphStorage& operator=(const GraphStorage&) = delete;
  GraphStorage(GraphStorage&&) = delete;
  GraphStorage& operator=(GraphStorage&&) = delete;

  std::vector<GraphExecsGroup> m_storage_vec;
};

} // namespace habana::graph
