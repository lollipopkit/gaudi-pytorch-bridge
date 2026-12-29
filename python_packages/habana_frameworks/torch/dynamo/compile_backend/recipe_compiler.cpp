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

#include <pybind11/stl.h>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/extension.h>
#include <string>
#include "backend/habana_device/HPUAllocator.h"
#include "backend/helpers/tensor_utils.h"
#include "habana_eager/graph_storage.h"

#include "habana_helpers/logging.h"
namespace {

using InputSymbolIndexMap = std::unordered_map<std::string, int64_t>;
struct EmptyBatchData {
  std::vector<int64_t> size;
  py::object dtype;
  std::optional<std::vector<int64_t>> stride;
  EmptyBatchData(
      std::vector<int64_t> size,
      py::object dtype,
      std::optional<std::vector<int64_t>> stride)
      : size(std::move(size)), dtype(dtype), stride(std::move(stride)) {}
};

struct EmptyBatchSpec {
  struct Entry {
    std::vector<int64_t> size;
    at::ScalarType dtype;
    std::optional<std::vector<int64_t>> stride;
  };
  std::vector<Entry> entries;
  std::string launch_name;

  EmptyBatchSpec(
      const std::vector<EmptyBatchData>& batch,
      std::string graph_name)
      : launch_name(std::move(graph_name)) {
    if (auto pos = launch_name.find("_fx"); pos != std::string::npos) {
      launch_name.replace(pos + 1, 2, "jit");
    }
    entries.reserve(batch.size());
    for (const auto& el : batch) {
      HABANA_ASSERT(
          THPDtype_Check(el.dtype.ptr()),
          "Expected torch.dtype in EmptyBatchData");
      at::ScalarType dtype_c =
          reinterpret_cast<THPDtype*>(el.dtype.ptr())->scalar_type;
      auto dtype = dtype_or_default(dtype_c);
      HABANA_ASSERT(habana_helpers::is_supported_type(dtype));
      entries.push_back({el.size, dtype, el.stride});
    }
  }
};

torch::jit::Stack unpack_inputs_fast(const py::tuple& inputs) {
  const Py_ssize_t n_inputs = PyTuple_GET_SIZE(inputs.ptr());
  torch::jit::Stack stack;
  stack.reserve(static_cast<size_t>(n_inputs));
  for (Py_ssize_t i = 0; i < n_inputs; ++i) {
    PyObject* item = PyTuple_GET_ITEM(inputs.ptr(), i);
    if (THPVariable_Check(item)) {
      stack.emplace_back(THPVariable_Unpack(item));
    } else {
      stack.push_back(
          torch::jit::toTypeInferredIValue(py::reinterpret_borrow<py::object>(item)));
    }
  }
  return stack;
}

py::object wrap_tensor_outputs_fast(std::vector<at::Tensor>& outputs) {
  if (outputs.empty()) {
    return py::none();
  }
  if (outputs.size() == 1) {
    PyObject* obj = THPVariable_Wrap(std::move(outputs[0]));
    if (!obj) {
      throw py::error_already_set();
    }
    return py::reinterpret_steal<py::object>(obj);
  }
  py::tuple out_tuple(outputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    PyObject* obj = THPVariable_Wrap(std::move(outputs[i]));
    if (!obj) {
      throw py::error_already_set();
    }
    PyTuple_SET_ITEM(out_tuple.ptr(), static_cast<Py_ssize_t>(i), obj);
  }
  return out_tuple;
}

std::vector<at::Tensor> batch_empty(const std::vector<EmptyBatchData>& batch) {
  auto* allocator = habana::getHABANADeviceAllocator();
  constexpr c10::DispatchKeySet hpu_ks(c10::DispatchKey::HPU);

  std::vector<at::Tensor> result;
  result.reserve(batch.size());
  for (const auto& el : batch) {
    HABANA_ASSERT(
        THPDtype_Check(el.dtype.ptr()),
        "Expected torch.dtype in EmptyBatchData");
    at::ScalarType dtype_c =
        reinterpret_cast<THPDtype*>(el.dtype.ptr())->scalar_type;
    auto dtype = dtype_or_default(dtype_c);
    HABANA_ASSERT(habana_helpers::is_supported_type(dtype));

    if (!el.stride.has_value()) {
      result.emplace_back(
          at::detail::empty_generic(el.size, allocator, hpu_ks, dtype, {}));
    } else {
      result.emplace_back(
          at::detail::empty_strided_generic(
              el.size, el.stride.value(), allocator, hpu_ks, dtype));
    }
  }
  return result;
}

std::size_t calculate_symval_hashcode(
    const py::tuple& inputs,
    InputSymbolIndexMap& symbol_idx_map) {
  size_t hash_code = 0;
  std::for_each(
      symbol_idx_map.begin(),
      symbol_idx_map.end(),
      [&](const std::pair<std::string, int64_t>& p) {
        int64_t scalar_index = p.second;
        HABANA_ASSERT(
            scalar_index >= 0 ||
                static_cast<size_t>(scalar_index) < inputs.size(),
            "Symbol index received is out of bounds!!",
            scalar_index);
        const auto& obj = inputs[scalar_index];
        HABANA_ASSERT(
            py::isinstance<py::float_>(obj) || py::isinstance<py::int_>(obj),
            "Expected scalar but got non-scalar object!!",
            scalar_index);
        double value;
        if (py::isinstance<py::float_>(obj)) {
          value = obj.cast<double>(); // Cast directly to double if it's a float
        } else {
          value = static_cast<double>(
              obj.cast<int64_t>()); // Cast to double if it's an int
        }

        auto symbol_hash = c10::get_hash(p.first);
        hash_code = c10::hash_combine(hash_code, symbol_hash);
        auto value_hash = c10::get_hash(value);
        hash_code = c10::hash_combine(hash_code, value_hash);
      });
  return hash_code;
}
}; // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "graph_compile",
      [](py::object graph_obj,
         const std::string& parent_graph_name,
         const py::tuple& inputs,
         const py::tuple& is_reusable,
         bool dynamic,
         bool inference,
         bool has_preallocated_outputs,
         bool has_randoms,
         InputSymbolIndexMap& in_symbol_idx_map,
         std::vector<habana_helpers::RangeInfo>& range_infos,
         std::vector<int64_t>& const_indexes,
         bool has_dynamic_marked_tensors) {
        torch::jit::Stack stack;
        stack.reserve(inputs.size());
        for (const auto& obj : inputs) {
          stack.push_back(torch::jit::toTypeInferredIValue(obj));
        }
        std::vector<bool> is_reusable_vec;
        is_reusable_vec.reserve(is_reusable.size());
        for (const auto& obj : is_reusable) {
          is_reusable_vec.push_back(obj.cast<bool>());
        }

        if (graph_obj.is_none()) {
          throw std::invalid_argument("Graph object is None");
        }
        std::shared_ptr<habana_torch::jit::Graph> graph;
        try {
          // get raw_ptr
          auto* raw_ptr = graph_obj.cast<habana_torch::jit::Graph*>();
          if (raw_ptr) {
            graph = std::shared_ptr<habana_torch::jit::Graph>(
                raw_ptr, [](habana_torch::jit::Graph*) {});
          } else {
            throw std::invalid_argument("All cast methods failed");
          }
        } catch (const py::cast_error& e3) {
          throw std::invalid_argument(
              "Unable to convert graph object to expected type");
        }

        if (!graph) {
          HABANA_ASSERT(0, "Received null graph pointer in graph_compile");
          throw std::invalid_argument(
              "Graph conversion resulted in null pointer");
        }

        auto& graph_storage{habana::graph::GraphStorage::get()};
        return graph_storage.add_new_recipe(
            graph,
            parent_graph_name,
            stack,
            is_reusable_vec,
            dynamic,
            inference,
            has_preallocated_outputs,
            has_randoms,
            in_symbol_idx_map,
            range_infos,
            const_indexes,
            has_dynamic_marked_tensors);
      },
      py::return_value_policy::copy,
      py::arg("graph"),
      py::arg("parent_graph_name"),
      py::arg("inputs"),
      py::arg("is_reusable"),
      py::arg("dynamic"),
      py::arg("inference"),
      py::arg("has_preallocated_outputs"),
      py::arg("has_randoms"),
      py::arg("in_symbol_idx_map"),
      py::arg("range_infos"),
      py::arg("const_indexes"),
      py::arg("has_dynamic_marked_tensors"));
  m.def(
      "graph_launch",
      [](size_t recipe_id,
         const py::tuple& inputs,
         std::vector<at::Tensor>& outputs,
         const std::string& parent_graph_name) {
        auto stack = unpack_inputs_fast(inputs);

        auto& graph_storage{habana::graph::GraphStorage::get()};
        stack = graph_storage.launch_recipe(
            recipe_id, stack, outputs, parent_graph_name);

        if (outputs.empty()) {
          return torch::jit::createPyObjectForStack(std::move(stack));
        }
        return wrap_tensor_outputs_fast(outputs);
      },
      py::return_value_policy::copy,
      py::arg("recipe_id"),
      py::arg("inputs"),
      py::arg("outputs"),
      py::arg("parent_graph_name"));
  m.def(
      "graph_launch_fast",
      [](size_t recipe_id,
         const py::tuple& inputs,
         const EmptyBatchSpec& out_spec) {
        auto stack = unpack_inputs_fast(inputs);

        std::vector<at::Tensor> outputs;
        if (!out_spec.entries.empty()) {
          auto* allocator = habana::getHABANADeviceAllocator();
          constexpr c10::DispatchKeySet hpu_ks(c10::DispatchKey::HPU);
          outputs.reserve(out_spec.entries.size());
          for (const auto& el : out_spec.entries) {
            if (!el.stride.has_value()) {
              outputs.emplace_back(at::detail::empty_generic(
                  el.size, allocator, hpu_ks, el.dtype, {}));
            } else {
              outputs.emplace_back(at::detail::empty_strided_generic(
                  el.size, el.stride.value(), allocator, hpu_ks, el.dtype));
            }
          }
        }

        auto& graph_storage{habana::graph::GraphStorage::get()};
        stack = graph_storage.launch_recipe(
            recipe_id, stack, outputs, out_spec.launch_name);

        if (outputs.empty()) {
          return torch::jit::createPyObjectForStack(std::move(stack));
        }
        return wrap_tensor_outputs_fast(outputs);
      });
  m.def("reset_seeds", []() {
    auto& graph_storage{habana::graph::GraphStorage::get()};
    graph_storage.reset_seeds();
  });
  py::class_<EmptyBatchData>(m, "EmptyBatchData")
      .def(
          py::init<
              std::vector<int64_t>,
              py::object,
              std::optional<std::vector<int64_t>>>())
      .def_readwrite("size", &EmptyBatchData::size);
  py::class_<EmptyBatchSpec>(m, "EmptyBatchSpec")
      .def(py::init<const std::vector<EmptyBatchData>&, std::string>());
  m.def("batch_empty", &batch_empty, "Create empty tensors");
  py::class_<habana_helpers::RangeInfo>(m, "RangeInfo")
      .def(
          py::init<
              std::vector<int64_t>,
              std::vector<int64_t>,
              std::string,
              std::string,
              int>())
      .def_readwrite("min_shape", &habana_helpers::RangeInfo::min_shape)
      .def_readwrite("max_shape", &habana_helpers::RangeInfo::max_shape)
      .def_readwrite("expr", &habana_helpers::RangeInfo::expr)
      .def_readwrite("expr_strides", &habana_helpers::RangeInfo::expr_strides)
      .def_readwrite("index", &habana_helpers::RangeInfo::index);
  m.def(
      "calculate_symval_hashcode",
      &calculate_symval_hashcode,
      "Calculate hash key of graph input tensor shapes and strides");
  py::register_exception<habana::graph::PrebuiltGuardMismatchError>(
      m, "PrebuiltGuardMismatchError");
  m.def("get_cache_env_info", []() {
    auto info = habana::graph::GraphStorage::get().get_cache_env_info();
    py::dict d;
    d["cache_path"] = info.cache_path;
    d["disk_cache_enabled"] = info.disk_cache_enabled;
    d["is_dynamic_quantization"] = info.is_dynamic_quantization;
    d["cache_id_suffix"] = info.cache_id_suffix;
    d["libs_env_hash"] = info.libs_env_hash;
    return d;
  });
  m.def("get_recipe_metadata", [](size_t recipe_id) -> py::object {
    auto meta = habana::graph::GraphStorage::get().get_recipe_metadata(recipe_id);
    if (!meta.valid) {
      return py::none();
    }
    py::dict d;
    d["recipe_hash"] = meta.recipe_hash;
    d["num_inputs"] = meta.num_inputs;
    d["storage_offsets_key"] = meta.storage_offsets_key;
    d["perm_hash"] = meta.perm_hash;
    d["outputs_order"] = meta.outputs_order;
    d["input_view_base_sizes"] = meta.input_view_base_sizes;
    d["h2d_scales_idx_names"] = meta.h2d_scales_idx_names;
    d["adjacent_cast_fp8_indices"] = meta.adjacent_cast_fp8_indices;
    return d;
  });
  m.def(
      "add_prebuilt_recipe",
      [](uint64_t recipe_hash,
         const std::string& parent_graph_name,
         size_t expected_num_inputs,
         size_t expected_storage_offsets_key,
         size_t expected_perm_hash,
         std::vector<size_t> outputs_order,
         habana::graph::InputViewBaseSizes input_view_base_sizes,
         habana::graph::H2dScalesIndicesNames h2d_scales_idx_names,
         habana::AdjacentCastFp8Indices adjacent_cast_fp8_indices) -> py::object {
        auto id = habana::graph::GraphStorage::get().add_prebuilt_recipe(
            recipe_hash,
            parent_graph_name,
            expected_num_inputs,
            expected_storage_offsets_key,
            expected_perm_hash,
            std::move(outputs_order),
            std::move(input_view_base_sizes),
            std::move(h2d_scales_idx_names),
            std::move(adjacent_cast_fp8_indices));
        if (!id.has_value()) {
          return py::none();
        }
        return py::int_(*id);
      },
      py::arg("recipe_hash"),
      py::arg("parent_graph_name"),
      py::arg("expected_num_inputs"),
      py::arg("expected_storage_offsets_key"),
      py::arg("expected_perm_hash"),
      py::arg("outputs_order"),
      py::arg("input_view_base_sizes"),
      py::arg("h2d_scales_idx_names"),
      py::arg("adjacent_cast_fp8_indices"));
  m.def("flush_recipe_disk_cache", []() {
    habana::graph::GraphStorage::get().flush_recipe_disk_cache();
  });
}
