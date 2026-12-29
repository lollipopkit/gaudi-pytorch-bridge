/**
 * Copyright (c) 2021-2026 Intel Corporation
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
// clang-format off
#include <unordered_set>
#include "backend/backend_meta.h"
#include "backend/habana_device/HPUStream.h"
#include "backend/habana_device/hpu_cached_devices.h"
#include "backend/jit_graph_cache.h"
#include "backend/kernel/hpu_habana_launch_op_pt.h"
#include "backend/kernel/hpu_recipe_cache.h"
#include "backend/synapse_helpers/env_flags.h"
#include "habana_eager/eager_context.h"
#include "habana_eager/eager_exec.h"
#include "habana_eager/graph_execs_group.h"
#include "habana_eager/eager_tensor.h"
#include "habana_eager/graph_dynamic.h"
#include "habana_eager/graph_exec_passes.h"
#include "habana_eager/graph_storage.h"
#include "habana_eager/graph_weight_permute.h"
#include "habana_helpers/logging.h"
#include "habana_helpers/thread_pool/thread_pool.h"

#include "habana_eager/eager_view.h"
// clang-format on

namespace habana::graph {

std::size_t GraphExecsGroup::generate_key(torch::jit::Stack& stack) {
  std::size_t rval = 0;

  for (const auto& input : stack) {
    if (!input.isTensor()) {
      continue;
    }
    torch::Tensor input_tensor{input.toTensor()};
    const auto offset = static_cast<size_t>(input_tensor.storage_offset());

    // NOLINTNEXTLINE(readability-suspicious-call-argument)
    rval = at::hash_combine(rval, offset);
  }

  return rval;
}

void GraphExecsGroup::RunGraphGroupPasses() {
  pass::SanitizeGraphInput(m_original_graph);
}

size_t GraphExecsGroup::generate_graph_index() {
  static const size_t graph_index_prefix = 1'000'000;
  return graph_index_prefix + (m_graph_group_index * 1000) +
      m_graph_exec_storage.size();
}

void GraphExecsGroup::CopyGraphAndEmplace(size_t key) {
  auto graph_copy = m_original_graph->copy();

  m_graph_exec_storage.emplace(
      std::piecewise_construct,
      std::forward_as_tuple(key),
      std::forward_as_tuple(
          generate_graph_index(),
          graph_copy,
          m_parent_graph_name,
          m_dynamic,
          m_inference,
          m_has_preallocated_outputs,
          m_has_randoms,
          m_in_symbol_idx_map,
          m_range_infos,
          m_const_indexes,
          m_has_dynamic_marked_tensors,
          m_is_reusable));
}

PrebuiltGraphExec::PrebuiltGraphExec(
    size_t graph_index,
    std::shared_ptr<habana::RecipeHolder> recipe_holder,
    uint64_t recipe_hash,
    std::string graph_name,
    size_t expected_num_inputs,
    size_t expected_perm_hash,
    std::vector<size_t> outputs_order,
    InputViewBaseSizes input_view_base_sizes,
    H2dScalesIndicesNames h2d_scales_idx_names,
    AdjacentCastFp8Indices adjacent_cast_fp8_indices)
    : m_graph_index(graph_index),
      m_recipe_holder_weak(recipe_holder),
      m_recipe_hash(recipe_hash),
      m_graph_name(std::move(graph_name)),
      m_expected_num_inputs(expected_num_inputs),
      m_expected_perm_hash(expected_perm_hash),
      m_outputs_order(std::move(outputs_order)),
      m_input_view_base_sizes(std::move(input_view_base_sizes)),
      m_h2d_scales_idx_names(std::move(h2d_scales_idx_names)),
      m_adjacent_cast_fp8_indices(std::move(adjacent_cast_fp8_indices)) {
  if (auto pos = m_graph_name.find("_fx"); pos != std::string::npos) {
    m_graph_name.replace(pos + 1, 2, "jit");
  }
  m_graph_name += "_" + std::to_string(graph_index);
  m_is_pipeline_supported = GET_ENV_FLAG_NEW(PT_HPU_EAGER_PIPELINE_ENABLE);
}

void PrebuiltGraphExec::LaunchPrebuiltTask(
    std::shared_ptr<PrebuiltGraphExec> self,
    std::shared_ptr<habana::RecipeHolder> recipe_holder,
    torch::jit::Stack&& inputs,
    std::vector<at::Tensor>&& outputs,
    c10::hpu::HPUStream stream) {
  PT_EAGER_TRACE;
  auto lowering_queue_length =
      HPUDeviceContext::lowering_thread().get_active_task_count();
  LOP::emit_event_fast(
      true,
      "GraphLoweringTask()",
      self->m_graph_name,
      LOP::PipelineStageID::PIPELINE_STAGE_LOWERING_ID,
      lowering_queue_length);
  std::optional<std::vector<at::Tensor>> maybe_outputs;
  if (!outputs.empty()) {
    maybe_outputs = std::move(outputs);
  }
  self->LaunchPrebuilt(
      std::move(recipe_holder),
      std::move(inputs),
      stream,
      std::move(maybe_outputs));
}

torch::jit::Stack PrebuiltGraphExec::launch(
    const std::shared_ptr<PrebuiltGraphExec>& self_keepalive,
    torch::jit::Stack& stack,
    std::vector<at::Tensor>& outputs) {
  PT_EAGER_TRACE_WITH_NAME(m_graph_name);
  if (stack.size() != m_expected_num_inputs) {
    throw PrebuiltGuardMismatchError("PrebuiltGraphExec input count mismatch");
  }
  if (outputs.size() != m_outputs_order.size()) {
    throw PrebuiltGuardMismatchError("PrebuiltGraphExec output count mismatch");
  }

  auto recipe_holder = m_recipe_holder_weak.lock();
  if (!recipe_holder) {
    recipe_holder = HPUDeviceContext::recipe_cache().get_by_hash(
        static_cast<size_t>(m_recipe_hash));
    if (!recipe_holder || !recipe_holder->rvs_ || !recipe_holder->rl_) {
      throw PrebuiltGuardMismatchError(
          "PrebuiltGraphExec recipe evicted from cache");
    }
    m_recipe_holder_weak = recipe_holder;
  }

  torch::jit::Stack backend_inputs =
      habana::eager::convert_ivalues_to_backend_tensors(stack);

  // Guard runtime invariants before dispatching to lowering thread:
  // 1) No const-section HPU inputs (which require ConstantInformation sync).
  // 2) No unexpected input storage aliasing (compile-time rejected duplicates).
  // 3) Matching base tensor sizes for any lowered input views.
  std::unordered_set<const void*> seen_storages;
  seen_storages.reserve(backend_inputs.size());
  for (const auto& iv : backend_inputs) {
    if (!iv.isTensor()) {
      continue;
    }
    const auto& t = iv.toTensor();
    if (t.device().type() != c10::DeviceType::HPU) {
      continue;
    }
    if (habana::is_tensor_const_with_valid_const_id(t)) {
      throw PrebuiltGuardMismatchError(
          "PrebuiltGraphExec encountered const-marked HPU input");
    }
    const void* storage_ptr = t.storage().data_ptr().get();
    if (storage_ptr != nullptr && !seen_storages.insert(storage_ptr).second) {
      throw PrebuiltGuardMismatchError(
          "PrebuiltGraphExec encountered aliased HPU input storage");
    }
  }

  for (const auto& [input_idx, expected_base_sizes] : m_input_view_base_sizes) {
    if (input_idx < 0 ||
        static_cast<size_t>(input_idx) >= backend_inputs.size() ||
        !backend_inputs.at(input_idx).isTensor()) {
      throw PrebuiltGuardMismatchError(
          "PrebuiltGraphExec input view index invalid");
    }
    const auto actual_base_sizes =
        habana::get_base_tensor_size(backend_inputs.at(input_idx).toTensor());
    if (actual_base_sizes != expected_base_sizes) {
      throw PrebuiltGuardMismatchError(
          "PrebuiltGraphExec input view base_tensor_size mismatch");
    }
  }

  // Catch any already-materialized HPU memory permutation mismatch on the main
  // thread before scheduling onto the lowering thread so Python can fall back
  // cleanly instead of hitting the lowering-thread guard.
  if (habana::ComputePermutationHashCode(
          torch::jit::last(backend_inputs, backend_inputs.size())) !=
      m_expected_perm_hash) {
    throw PrebuiltGuardMismatchError(
        "PrebuiltGraphExec HPU memory permutation mismatch");
  }

  std::vector<at::Tensor> backend_outputs;
  backend_outputs.reserve(outputs.size());
  for (auto& tensor : outputs) {
    backend_outputs.push_back(
        habana::eager::HbEagerTensorPool::get_backend_tensor(tensor));
  }

  const auto current_stream = c10::hpu::getCurrentHPUStream();
  if (m_is_pipeline_supported) {
    habana::eager::ScheduleWorkAndUpdateLoweringThreadHandle(
        PrebuiltGraphExec::LaunchPrebuiltTask,
        self_keepalive,
        std::move(recipe_holder),
        std::move(backend_inputs),
        std::move(backend_outputs),
        current_stream);
    return {};
  }

  habana::eager::JoinPendingPipelineThreads();
  std::optional<std::vector<at::Tensor>> maybe_backend_outputs;
  if (!backend_outputs.empty()) {
    maybe_backend_outputs = std::move(backend_outputs);
  }
  torch::jit::Stack ret_stack = LaunchPrebuilt(
      std::move(recipe_holder),
      std::move(backend_inputs),
      current_stream,
      std::move(maybe_backend_outputs));
  return habana::eager::convert_ivalues_to_backend_tensors(ret_stack);
}

torch::jit::Stack PrebuiltGraphExec::LaunchPrebuilt(
    std::shared_ptr<habana::RecipeHolder> recipe_holder,
    torch::jit::Stack stack,
    c10::hpu::HPUStream stream,
    std::optional<std::vector<at::Tensor>> maybe_outputs) {
  PT_EAGER_TRACE;
  if (!m_h2d_scales_idx_names.empty()) {
    GraphExec::PatchScaleH2dTensorsImpl(
        m_h2d_scales_idx_names, m_adjacent_cast_fp8_indices, stack);
  }
  if (maybe_outputs.has_value() && !maybe_outputs.value().empty()) {
    std::vector<at::Tensor>& outputs = maybe_outputs.value();
    std::vector<at::Tensor> reordered_outputs;
    HABANA_ASSERT(m_outputs_order.size() == outputs.size());
    reordered_outputs.reserve(outputs.size());
    for (size_t i = 0; i < outputs.size(); i++) {
      reordered_outputs.push_back(outputs[m_outputs_order[i]]);
    }
    maybe_outputs = std::move(reordered_outputs);
  }

  for (const auto& [input_idx, expected_base_sizes] : m_input_view_base_sizes) {
    HABANA_ASSERT(
        input_idx >= 0 && static_cast<size_t>(input_idx) < stack.size() &&
        stack.at(input_idx).isTensor());
    torch::Tensor input_tensor{stack.at(input_idx).toTensor()};
    auto base_sizes_to_set = habana::get_base_tensor_size(input_tensor);
    HABANA_ASSERT(
        base_sizes_to_set == expected_base_sizes,
        "PrebuiltGraphExec base_tensor_size changed before launch");
    auto* impl = input_tensor.unsafeGetTensorImpl();
    impl->set_storage_offset(0);
    impl->set_sizes_contiguous(base_sizes_to_set);
  }

  const size_t runtime_perm_hash = habana::ComputePermutationHashCode(
      torch::jit::last(stack, stack.size()));
  if (runtime_perm_hash != m_expected_perm_hash) {
    if (!m_is_pipeline_supported) {
      throw PrebuiltGuardMismatchError(
          "PrebuiltGraphExec HPU memory permutation mismatch");
    }
    HABANA_ASSERT(
        false,
        "PrebuiltGraphExec HPU memory permutation mismatch: got ",
        runtime_perm_hash,
        ", expected ",
        m_expected_perm_hash);
  }

  try {
    if (m_is_pipeline_supported) {
      auto habana_launch_op = std::make_unique<habana::HabanaLaunchOpPT>(
          std::move(recipe_holder),
          m_recipe_hash,
          m_graph_name,
          m_graph_index,
          stream,
          true);
      habana_launch_op->set_input_stack(std::move(stack));
      auto& launch_input_stack = habana_launch_op->get_input_stack();
      HabanaLaunchOpPipeline::LoweringTaskPrebuilt(
          std::move(habana_launch_op),
          launch_input_stack,
          std::move(maybe_outputs));
      LOP::emit_event_fast(
          false,
          "GraphLoweringTask()",
          m_graph_name,
          LOP::PipelineStageID::PIPELINE_STAGE_LOWERING_ID,
          HPUDeviceContext::lowering_thread().get_active_task_count(),
          m_recipe_hash,
          0);
      LOP::emit_event_fast(
          false,
          "LaunchRecipeTask()",
          m_graph_name,
          LOP::PipelineStageID::PIPELINE_STAGE_LOWERING_ID,
          HPUDeviceContext::lowering_thread().get_active_task_count(),
          m_recipe_hash,
          0);
      return {};
    } else {
      habana::HabanaLaunchOpPT habana_launch_op(
          std::move(recipe_holder),
          m_recipe_hash,
          m_graph_name,
          m_graph_index,
          stream,
          false);
      habana_launch_op.set_input_stack(std::move(stack));
      habana_launch_op.run_prebuilt(
          habana_launch_op.get_input_stack(), std::move(maybe_outputs));
      return habana_launch_op.get_input_stack();
    }
  } catch (const PrebuiltGuardMismatchError&) {
    throw;
  } catch (const std::exception& e) {
    PT_EAGER_FATAL(
        "HabanaLaunchOpPT Prebuilt Run returned exception....\n", e.what());
  }
}

GraphExecsGroup::GraphExecsGroup(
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
    AdjacentCastFp8Indices adjacent_cast_fp8_indices)
    : m_graph_group_index(recipe_id),
      m_parent_graph_name(parent_graph_name),
      m_graphs_group_name("graphs_group_" + std::to_string(recipe_id)),
      m_dynamic(false),
      m_inference(true),
      m_has_preallocated_outputs(!outputs_order.empty()),
      m_has_randoms(false),
      m_prebuilt_exec(std::make_shared<PrebuiltGraphExec>(
          generate_graph_index(),
          std::move(recipe_holder),
          recipe_hash,
          parent_graph_name,
          expected_num_inputs,
          expected_perm_hash,
          std::move(outputs_order),
          std::move(input_view_base_sizes),
          std::move(h2d_scales_idx_names),
          std::move(adjacent_cast_fp8_indices))),
      m_primary_key(expected_storage_offsets_key) {}

GraphExecsGroup::GraphExecsGroup(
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
    bool has_dynamic_marked_tensors)
    : m_graph_group_index(recipe_id),
      m_original_graph(graph),
      m_parent_graph_name(parent_graph_name),
      m_dynamic(dynamic),
      m_inference(inference),
      m_has_preallocated_outputs(has_preallocated_outputs),
      m_has_randoms(has_randoms),
      m_in_symbol_idx_map(in_symbol_idx_map),
      m_range_infos(range_infos),
      m_const_indexes(const_indexes),
      m_has_dynamic_marked_tensors(has_dynamic_marked_tensors),
      m_is_reusable(is_reusable) {
  PT_EAGER_TRACE;

  m_graphs_group_name = "graphs_group_" + std::to_string(recipe_id);

  RunGraphGroupPasses();

  auto key = generate_key(example_inputs);
  m_primary_key = key;
  CopyGraphAndEmplace(key);
}

torch::jit::Stack GraphExecsGroup::launch(
    torch::jit::Stack& stack,
    std::vector<at::Tensor>& outputs) {
  PT_EAGER_TRACE_WITH_NAME(m_graphs_group_name);

  if (m_prebuilt_exec) {
    const auto key = generate_key(stack);
    if (key != m_primary_key) {
      throw PrebuiltGuardMismatchError(
          "PrebuiltGraphExec storage offset key mismatch");
    }
    return m_prebuilt_exec->launch(m_prebuilt_exec, stack, outputs);
  }

  const auto key = generate_key(stack);

  if (m_graph_exec_storage.count(key) == 0) {
    PT_EAGER_DEBUG(
        "Not found proper subversion of " + m_graphs_group_name +
        ", create new flavor");

    CopyGraphAndEmplace(key);
  }

  return m_graph_exec_storage.at(key).launch(stack, outputs);
}

CompiledRecipeMetadata GraphExecsGroup::GetCompiledMetadata() const {
  if (m_prebuilt_exec || m_graph_exec_storage.size() != 1) {
    return {};
  }
  auto it = m_graph_exec_storage.find(m_primary_key);
  if (it == m_graph_exec_storage.end()) {
    return {};
  }
  return it->second.GetCompiledMetadata(m_primary_key);
}

void GraphExecsGroup::ResetSeed() {
  for (auto& pair : m_graph_exec_storage) {
    pair.second.ResetSeed();
  }
}

} // namespace habana::graph
