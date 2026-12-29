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

#include "misc_utils.h"
#include <ATen/Tensor.h>
#include <dlfcn.h>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include "habana_helpers/logging.h"

using JoinPendingPipelineThreadsFunc = void (*)();
using RestoreToOrgSendTensorsFunc =
    void (*)(std::vector<at::Tensor>&, std::vector<at::Tensor>&);

namespace habana {

bool IsHostMemoryThresholdReached() {
  // PT_HPU_HOST_MEMORY_THRESHOLD_PERCENT - Maximum percentage of total memory
  // beyond which PyTorch Bridge will remove cached recipes
  uint32_t host_memory_threshold_percent =
      GET_ENV_FLAG_NEW(PT_HPU_HOST_MEMORY_THRESHOLD_PERCENT);

  if (host_memory_threshold_percent != 0U) {
    // Use MemAvailable from /proc/meminfo so reclaimable Linux page cache
    // (e.g. mmap'd model weights) does not trigger false recipe cache eviction.
    uint64_t totalram_bytes = 0;
    uint64_t availram_bytes = 0;
    bool have_meminfo = false;
    struct FileCloser {
      void operator()(FILE* f) const noexcept {
        if (f != nullptr) {
          std::fclose(f);
        }
      }
    };
    std::unique_ptr<FILE, FileCloser> meminfo(std::fopen("/proc/meminfo", "r"));
    if (meminfo != nullptr) {
      char line[256];
      bool got_total = false;
      bool got_avail = false;
      while (fgets(line, sizeof(line), meminfo.get()) != nullptr) {
        uint64_t kb = 0;
        if (!got_total && sscanf(line, "MemTotal: %" SCNu64 " kB", &kb) == 1) {
          totalram_bytes = kb * 1024ULL;
          got_total = true;
        } else if (
            !got_avail &&
            sscanf(line, "MemAvailable: %" SCNu64 " kB", &kb) == 1) {
          availram_bytes = kb * 1024ULL;
          got_avail = true;
        }
        if (got_total && got_avail) {
          have_meminfo = true;
          break;
        }
      }
    }
    if (!have_meminfo) {
      struct sysinfo si{};
      if (sysinfo(&si) == 0) {
        const uint64_t unit = si.mem_unit ? static_cast<uint64_t>(si.mem_unit) : 1ULL;
        totalram_bytes = static_cast<uint64_t>(si.totalram) * unit;
        availram_bytes =
            (static_cast<uint64_t>(si.freeram) + static_cast<uint64_t>(si.bufferram)) * unit;
      }
    }
    if (totalram_bytes == 0) {
      return false;
    }
    uint64_t host_memory_used_bytes =
        totalram_bytes > availram_bytes ? (totalram_bytes - availram_bytes) : 0;
    uint64_t host_memory_threshold_bytes =
        (totalram_bytes / 100ULL) * host_memory_threshold_percent +
        ((totalram_bytes % 100ULL) * host_memory_threshold_percent) / 100ULL;
    if (host_memory_used_bytes > host_memory_threshold_bytes) {
      static bool warned_once = false;
      if (!warned_once) {
        warned_once = true;
        PT_BRIDGE_WARN(
            "Cache eviction started HostMemoryThresholdReached host_memory_used_bytes = ",
            host_memory_used_bytes,
            " host_memory_threshold_bytes = ",
            host_memory_threshold_bytes);
      }
      return true;
    }
  }

  return false;
}

int GetRankFromEnv() {
  int node_id = 0;
  auto* pt_rank = std::getenv("RANK");
  auto* mpi_rank = std::getenv("OMPI_COMM_WORLD_RANK");

  if (pt_rank != nullptr) {
    node_id = std::stoi(pt_rank);
  } else if (mpi_rank != nullptr) {
    node_id = std::stoi(mpi_rank);
  } else {
    node_id = 0;
  }

  return node_id;
}

void TryJoinPendingEagerPipelineThreads() {
  static auto joinPendingPipelineThreads =
      reinterpret_cast<JoinPendingPipelineThreadsFunc>(
          dlsym(RTLD_DEFAULT, "JoinPendingPipelineThreads"));
  if (joinPendingPipelineThreads != nullptr) {
    PT_BRIDGE_DEBUG("habana::eager::JoinPendingPipelineThreads called");
    joinPendingPipelineThreads();
  } else {
    PT_BRIDGE_WARN("habana::eager::JoinPendingPipelineThreads was not linked");
  }
}

void TryRestoreToOrgSendTensors(
    std::vector<at::Tensor>& tensors,
    std::vector<at::Tensor>& org_tensors) {
  static auto restoreToOrgSendTensors =
      reinterpret_cast<RestoreToOrgSendTensorsFunc>(
          dlsym(RTLD_DEFAULT, "RestoreToOrgSendTensors"));
  if (restoreToOrgSendTensors != nullptr) {
    PT_BRIDGE_DEBUG("habana::eager::RestoreToOrgSendTensors called");
    restoreToOrgSendTensors(tensors, org_tensors);
  } else {
    PT_BRIDGE_WARN("habana::eager::RestoreToOrgSendTensors was not linked");
  }
}

} // namespace habana
