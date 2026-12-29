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
#include "cache_version.h"

#include <dlfcn.h>
#include "habana_helpers/logging.h"

#include <c10/util/hash.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <torch/csrc/api/include/torch/version.h>
#include <unistd.h>
#define XXH_INLINE_ALL
#include <xxhash.h>
#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#include "backend/synapse_helpers/env_flags.h" // NOLINT(misc-include-cleaner)
#include "backend/synapse_helpers/env_flags_impl.h"

namespace {

// return first non-zero MAC address from the filesystem
// zero MAC means a loopback or invalid interface
// if no valid MAC is found, returns "00:00:00:00:00:00"
std::string getMACFromFilesystemNonZero() {
  // standard path for network interfaces in Linux
  const std::string basePath = "/sys/class/net/";
  std::string invalidMAC = "00:00:00:00:00:00";

  for (const auto& entry : std::filesystem::directory_iterator(basePath)) {
    std::string iface = entry.path().filename();

    // MAC address file for the given interface
    std::ifstream macFile(basePath + iface + "/address");
    if (macFile.is_open()) {
      std::string mac;
      std::getline(macFile, mac);

      // Skip if MAC is all zeros
      if (mac != invalidMAC) {
        return mac;
      }
    }
  }

  return invalidMAC;
}

std::string find_loaded_lib_path(
    std::initializer_list<std::string_view> sonames) {
  std::string map_file_name{"/proc/" + std::to_string(getpid()) + "/maps"};
  std::ifstream proc_map_stream{map_file_name};
  std::string line;
  while (std::getline(proc_map_stream, line)) {
    size_t name_start{line.rfind('/')};
    size_t path_start{line.find('/')};
    if (name_start == std::string::npos || path_start == std::string::npos) {
      continue;
    }

    std::string_view soname{line.c_str() + name_start + 1};
    std::string_view sopath{line.c_str() + path_start};
    for (auto target : sonames) {
      if (soname == target) {
        return std::string{sopath};
      }
    }
  }
  return "";
}

std::string get_synapse_lib_path() {
  // in docker the name is libSynapse.so.1
  std::string path = find_loaded_lib_path({"libSynapse.so", "libSynapse.so.1"});
  HABANA_ASSERT(!path.empty(), "Synapse lib not loaded");
  return path;
}

std::string habana_device_path() {
  std::string lib_path = find_loaded_lib_path(
      {"libhabana_pytorch_backend.so",
       "libhabana_pytorch_backend.upstream.so"});
  if (!lib_path.empty()) {
    return lib_path;
  }
  Dl_info dl_info{};
  if (dladdr(reinterpret_cast<void*>(&habana_device_path), &dl_info) != 0 &&
      dl_info.dli_fname != nullptr) {
    lib_path = dl_info.dli_fname;
  }
  HABANA_ASSERT(
      lib_path.find("libhabana_pytorch_backend.so") != std::string::npos ||
          lib_path.find("libhabana_pytorch_backend.upstream.so") !=
              std::string::npos,
      "Failed to locate libhabana_pytorch_backend.so, got: ",
      lib_path);
  return lib_path;
}

size_t hash64_file_content(const std::string& path_to_file) {
  int fh = open(path_to_file.c_str(), O_RDONLY);
  if (fh == -1) {
    PT_HABHELPER_WARN("Failed to open file: ", path_to_file);
    return 0;
  }

  size_t hashRes{0};
  struct stat sb;
  if (fstat(fh, &sb) == -1) {
    PT_HABHELPER_WARN("Failed to get stat of file: ", path_to_file);
  } else if (sb.st_size > 0) {
    const auto file_size = static_cast<size_t>(sb.st_size);
    char* fileAddr =
        (char*)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fh, 0);
    if (fileAddr == MAP_FAILED) {
      PT_HABHELPER_WARN("Failed in mapping file: ", path_to_file);
    } else {
      hashRes = static_cast<size_t>(XXH3_64bits(fileAddr, file_size));
      munmap(fileAddr, file_size);
      PT_HABHELPER_DEBUG(
          "Calculated hash for file ",
          path_to_file,
          ", hash: ",
          reinterpret_cast<void*>(hashRes));
    }
  }
  close(fh);
  return hashRes;
}

bool check_env_fo_hashing(const std::string& env_var) {
  static const std::vector<std::string_view> hashed_env_vars{
      // Synapse graph compiler & bridge flags impacting recipe lowering/code-gen.
      "ENABLE_RAGGED_SOFTMAX_OPT",
      "RAGGED_SOFTMAX_OPT_AMP_VAL",
      "TPC_ENGINES_ENABLED_MASK",
      "DISABLE_SYNAPSE_QUANTIZATION",
      "SYNAPSE_DATA_TYPE_SELECTION",
      "PROFILE_PRECISION",
      "PRECISION_TO_RAISE",
      "NUM_OF_LAYERS_TO_RAISE",
      "DISABLE_REMOVE_CLIPS",
      "ENABLE_SPARSITY_WEIGHTS",
      "ENABLE_STAGED_SUBMISSION",
      "INT16_LIMITED_BITS",
      "MME_STRATEGY_ALIGNED_ADDRESSES_ENABLED",
      "ELIMINATE_FIRST_TRANSPOSE",
      "ELIMINATE_LAST_TRANSPOSE",
      "DISABLE_TENSORS_PINNING",
      "ENABLE_TPC_FUSER",
      "HABANA_SCAL_BIN_PATH",
      "HABANA_USE_PERSISTENT_TENSOR",
      "PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE",
      "PT_HPU_ENABLE_SYNAPSE_OUTPUT_PERMUTE",
      "PT_HPU_ENABLE_H2D_SCALES",
      "PT_HPU_H2D_TRIVIAL_SCALES_MODE",
      "PT_HPU_MAX_COMPOUND_OP_SIZE",
      "PT_HPU_MARK_NON_RECIPROCAL_CASTS",
      "PT_HPU_KEEP_INPUT_MUTATIONS",
      "PT_HPU_ENABLE_CONST_MARKING",
      "PT_HPU_INFERENCE_MODE",
      "PT_HPU_ENABLE_REFINE_DYNAMIC_SHAPES",
      "PT_HPU_OPTIM_DYNAMIC_OUTPUT_SIF",
      "PT_HPU_ENABLE_DYNAMIC_OUTPUT_PREALLOCATE",
      "PT_HPU_EAGER_PIPELINE_ENABLE",
      "PT_HPU_ENABLE_EAGER_FALLBACK",
      "PT_HPU_USE_JIT_FORK"};
  const size_t eq_pos = env_var.find('=');
  if (eq_pos == std::string::npos) {
    return false;
  }
  const std::string_view key(env_var.data(), eq_pos);
  return std::any_of(
      hashed_env_vars.begin(),
      hashed_env_vars.end(),
      [key](std::string_view v) { return key == v; });
}

} // namespace

std::string CacheVersion::libs_env_hash() {
  auto path_to_syn_helpers = habana_device_path();
  size_t hash{0};

  // Include PyTorch version (SW-62210) so cache entries invalidate across PT upgrades.
  const std::string pt_ver = std::to_string(TORCH_VERSION_MAJOR) + "." +
      std::to_string(TORCH_VERSION_MINOR) + "." +
      std::to_string(TORCH_VERSION_PATCH);
  hash = at::hash_combine(hash, c10::hash<std::string>()(pt_ver));
  hash = at::hash_combine(hash, hash64_file_content(path_to_syn_helpers));
  if (auto pt2_plugin_path = find_loaded_lib_path(
          {"libhabana_pytorch2_plugin.so",
           "libhabana_pytorch2_plugin.upstream.so"});
      !pt2_plugin_path.empty()) {
    hash = at::hash_combine(hash, hash64_file_content(pt2_plugin_path));
  }
  hash = at::hash_combine(hash, hash64_file_content(get_synapse_lib_path()));

  if (IS_ENV_FLAG_DEFINED_NEW(GC_KERNEL_PATH)) { // NOLINT(misc-include-cleaner)
    std::string gc_kernel_path =
        GET_ENV_FLAG_NEW(GC_KERNEL_PATH); // NOLINT(misc-include-cleaner)
    size_t start = 0;
    while (start <= gc_kernel_path.size()) {
      size_t delim = gc_kernel_path.find(':', start);
      std::string path = (delim == std::string::npos)
          ? gc_kernel_path.substr(start)
          : gc_kernel_path.substr(start, delim - start);
      if (!path.empty()) {
        hash = at::hash_combine(hash, hash64_file_content(path));
      }
      if (delim == std::string::npos) {
        break;
      }
      start = delim + 1;
    }
  }
  PT_HABHELPER_DEBUG(
      "Combined hash for all important libs: ", reinterpret_cast<void*>(hash));

  std::vector<std::string> matched_envs;
  char** s = environ;
  for (; *s != nullptr; s++) {
    std::string env_var(*s);
    if (check_env_fo_hashing(env_var)) {
      matched_envs.push_back(std::move(env_var));
    }
  }
  // Sort before hashing so process environment ordering cannot cause cache misses.
  std::sort(matched_envs.begin(), matched_envs.end());
  for (const auto& env_var : matched_envs) {
    PT_HABHELPER_DEBUG("Combining hash for: ", env_var);
    hash = at::hash_combine(hash, c10::hash<std::string>()(env_var));
  }
  PT_HABHELPER_DEBUG(
      "Combined hash for all important libs and envs: ",
      reinterpret_cast<void*>(hash));
  std::stringstream stream;
  stream << std::hex << hash;
  return stream.str();
}

std::string CacheVersion::combined_pid_mac_addr() {
  auto pid = std::to_string(getpid());
  auto mac_addr = getMACFromFilesystemNonZero();

  // Remove all colons
  mac_addr.erase(
      std::remove(mac_addr.begin(), mac_addr.end(), ':'), mac_addr.end());

  return pid + "_" + mac_addr;
}
