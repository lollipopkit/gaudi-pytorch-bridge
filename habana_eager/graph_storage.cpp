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
#include <string>

#include "backend/habana_device/hpu_cached_devices.h"
#include "backend/jit_graph_cache.h"
#include "backend/kernel/hpu_recipe_cache.h"
#include "habana_eager/eager_context.h"
#include "habana_eager/graph_storage.h"
#include "habana_helpers/logging.h"
#include "habana_serialization/cache_version.h"

namespace habana::graph {

GraphStorage& GraphStorage::get() {
  static GraphStorage storage;
  return storage;
}

size_t GraphStorage::add_new_recipe(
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
    bool has_dynamic_marked_tensors) {
  PT_EAGER_TRACE;
  size_t output_recipe_group_id{m_storage_vec.size()};
  m_storage_vec.emplace_back(
      output_recipe_group_id,
      graph,
      parent_graph_name,
      example_inputs,
      is_reusable,
      dynamic,
      inference,
      has_preallocated_outputs,
      has_randoms,
      in_symbol_idx_map,
      range_infos,
      const_indexes,
      has_dynamic_marked_tensors);
  PT_EAGER_DEBUG(
      "Recipe group added to storage. recipe_group_id: ",
      output_recipe_group_id);
  return output_recipe_group_id;
}

std::optional<size_t> GraphStorage::add_prebuilt_recipe(
    uint64_t recipe_hash,
    const std::string& parent_graph_name,
    size_t expected_num_inputs,
    size_t expected_storage_offsets_key,
    size_t expected_perm_hash,
    std::vector<size_t> outputs_order,
    InputViewBaseSizes input_view_base_sizes,
    H2dScalesIndicesNames h2d_scales_idx_names,
    AdjacentCastFp8Indices adjacent_cast_fp8_indices,
    std::optional<PrebuiltRuntimeSig> runtime_sig) {
  PT_EAGER_TRACE;
  if (!HPUDeviceContext::is_device_acquired()) {
    return std::nullopt;
  }
  auto recipe_holder = HPUDeviceContext::recipe_cache().get_by_hash(
      static_cast<size_t>(recipe_hash));
  if (!recipe_holder || !recipe_holder->rvs_ || !recipe_holder->rl_) {
    return std::nullopt;
  }
  const auto& rvs = *recipe_holder->rvs_;
  if (rvs.dynamic_graph) {
    return std::nullopt;
  }
  if (outputs_order.size() != rvs.num_outputs ||
      rvs.num_outputs != rvs.get_aten_output_num()) {
    PT_EAGER_WARN(
        "Prebuilt recipe output count mismatch for hash ",
        recipe_hash,
        ": manifest=",
        outputs_order.size(),
        ", rvs.num_outputs=",
        rvs.num_outputs,
        ", rvs.aten_outputs=",
        rvs.get_aten_output_num());
    return std::nullopt;
  }
  // Verify outputs_order is a valid permutation of [0, N).
  std::vector<bool> seen_out(outputs_order.size(), false);
  for (size_t idx : outputs_order) {
    if (idx >= outputs_order.size() || seen_out[idx]) {
      PT_EAGER_WARN(
          "Prebuilt recipe invalid outputs_order permutation for hash ",
          recipe_hash);
      return std::nullopt;
    }
    seen_out[idx] = true;
  }
  // Validate all input indices in manifest metadata against expected_num_inputs.
  for (const auto& [idx, base_sizes] : input_view_base_sizes) {
    (void)base_sizes;
    if (idx < 0 || static_cast<size_t>(idx) >= expected_num_inputs) {
      return std::nullopt;
    }
  }
  for (const auto& [idxs, op_name] : h2d_scales_idx_names) {
    (void)op_name;
    for (size_t idx : idxs) {
      if (idx >= expected_num_inputs) {
        return std::nullopt;
      }
    }
  }
  for (const auto& [parent_id, child_id] : adjacent_cast_fp8_indices) {
    if (parent_id >= expected_num_inputs || child_id >= expected_num_inputs) {
      return std::nullopt;
    }
  }

  if (runtime_sig.has_value()) {
    if (runtime_sig->inputs.size() != expected_num_inputs) {
      return std::nullopt;
    }
    if (!runtime_sig->outputs.empty() &&
        runtime_sig->outputs.size() != outputs_order.size()) {
      return std::nullopt;
    }
    const auto active_hpu_idx =
        static_cast<c10::DeviceIndex>(HPUDeviceContext::get_device().id());
    size_t sig_offsets_key = 0;
    for (auto& exp : runtime_sig->inputs) {
      if (exp.kind == PrebuiltInputExpectation::Kind::Tensor) {
        if (exp.device_type == c10::DeviceType::HPU && exp.device_index < 0) {
          exp.device_index = active_hpu_idx;
        }
        sig_offsets_key = at::hash_combine(
            sig_offsets_key, static_cast<size_t>(exp.storage_offset));
      }
    }
    for (auto& oexp : runtime_sig->outputs) {
      if (oexp.device_type == c10::DeviceType::HPU && oexp.device_index < 0) {
        oexp.device_index = active_hpu_idx;
      }
    }
    if (sig_offsets_key != expected_storage_offsets_key) {
      return std::nullopt;
    }
  }

  const size_t output_recipe_group_id = m_storage_vec.size();
  m_storage_vec.emplace_back(
      output_recipe_group_id,
      std::move(recipe_holder),
      recipe_hash,
      parent_graph_name,
      expected_num_inputs,
      expected_storage_offsets_key,
      expected_perm_hash,
      std::move(outputs_order),
      std::move(input_view_base_sizes),
      std::move(h2d_scales_idx_names),
      std::move(adjacent_cast_fp8_indices),
      std::move(runtime_sig));
  return output_recipe_group_id;
}

void GraphStorage::freeze_recipe_metadata(size_t recipe_id) {
  if (recipe_id < m_storage_vec.size()) {
    m_storage_vec.at(recipe_id).FreezeRecipeMetadata();
  }
}

CompiledRecipeMetadata GraphStorage::get_recipe_metadata(size_t recipe_id) {
  if (!HPUDeviceContext::is_device_acquired()) {
    return {};
  }
  HPUDeviceContext::lowering_thread().waitWorkComplete();
  HPUDeviceContext::compile_thread_pool().waitWorkComplete();
  if (recipe_id >= m_storage_vec.size()) {
    return {};
  }
  return m_storage_vec.at(recipe_id).GetCompiledMetadata();
}

void GraphStorage::flush_recipe_disk_cache() {
  if (!HPUDeviceContext::is_device_acquired()) {
    return;
  }
  HPUDeviceContext::lowering_thread().waitWorkComplete();
  HPUDeviceContext::compile_thread_pool().waitWorkComplete();
  HPUDeviceContext::flush_disk_cache();
}

CacheEnvInfo GraphStorage::get_cache_env_info() const {
  CacheEnvInfo info;
  if (!HPUDeviceContext::is_device_acquired()) {
    return info;
  }
  auto& rc = HPUDeviceContext::recipe_cache();
  info.cache_path = rc.get_cache_path();
  info.disk_cache_enabled = rc.is_disk_cache_enabled();
  info.is_dynamic_quantization = HPUDeviceContext::get_is_dynamic_quantization();
  info.cache_id_suffix = rc.get_cache_id_suffix();
  if (info.cache_id_suffix.empty()) {
    info.libs_env_hash = CacheVersion::libs_env_hash();
  }
  return info;
}

torch::jit::Stack GraphStorage::launch_recipe(
    size_t recipe_id,
    torch::jit::Stack& inputs,
    std::vector<at::Tensor>& outputs,
    const std::string& parent_graph_name) {
  PT_EAGER_TRACE;
  auto lowering_queue_length =
      HPUDeviceContext::lowering_thread().get_active_task_count();
  // The following code ensures consistency in graph names when capturing events
  // for profiler.cpp. In graph_exec.cpp, graph names are formatted like
  // graph_0009_fused_0_jit_0100000.
  // However, since the recipe id is not available here, we maintain uniformity
  // by considering the name up to "_jit", resulting in a format like
  // graph_0009_fused_0_jit.
  std::string normalized_name;
  const std::string* event_name = &parent_graph_name;
  if (auto pos = parent_graph_name.find("_fx"); pos != std::string::npos) {
    normalized_name = parent_graph_name;
    normalized_name.replace(pos + 1, 2, "jit");
    event_name = &normalized_name;
  }
  LOP::emit_event_fast(
      true,
      "LaunchRecipeTask()",
      *event_name,
      LOP::PipelineStageID::PIPELINE_STAGE_LOWERING_ID,
      lowering_queue_length);
  PT_EAGER_DEBUG("Launching from recipe_group_id: ", recipe_id);
  HABANA_ASSERT(recipe_id < m_storage_vec.size());
  GraphExecsGroup& gexec = m_storage_vec.at(recipe_id);
  return gexec.launch(inputs, outputs);
}

void GraphStorage::reset_seeds() {
  PT_EAGER_TRACE;
  for (auto& g : m_storage_vec) {
    g.ResetSeed();
  }
}

} // namespace habana::graph
