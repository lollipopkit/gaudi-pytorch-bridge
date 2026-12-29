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
#include "HPUAllocator.h"
#include <algorithm>
#include <atomic>
#include <synapse_api.h>
#include <synapse_api_types.h>
#include "HPUGuardImpl.h"
#include "backend/synapse_helpers/devmem_logger.h"
#include "common/utils.h"
#include "habana_helpers/logging.h"
#include "habana_lazy/memlog.h"
#include "hpu_cached_devices.h"

namespace habana {

namespace {
std::atomic<int64_t> g_live_client_allocs{0};
std::atomic<int64_t> g_peak_active_allocs{0};
std::atomic<uint64_t> g_accum_alloc_baseline{0};
std::atomic<uint64_t> g_accum_free_baseline{0};

void update_peak_active_allocs(int64_t current) {
  int64_t prev = g_peak_active_allocs.load(std::memory_order_relaxed);
  while (current > prev &&
         !g_peak_active_allocs.compare_exchange_weak(
             prev, current, std::memory_order_relaxed)) {
  }
}
} // namespace

synDeviceId HPUDeviceAllocator::allocator_active_device_id =
    SYN_INVALID_DEVICE_ID;

HPUDeviceAllocator& getRawHpuDeviceAllocator() {
  // Intentionally leaked: registered globally in libc10 without an unregister
  // hook, so it must outlive static teardown of libhabana_pytorch_backend.so.
  static auto* hpu_device_allocator = new HPUDeviceAllocator();
  return *hpu_device_allocator;
}

at::DataPtr CreateDataPtr(void* v_ptr, size_t num_bytes) {
  if (v_ptr != nullptr) {
    // create HPUAllocationContext only for non-empty allocation
    auto* ctx =
        new HPUAllocationContext; // NOLINT(cppcoreguidelines-owning-memory)
    ctx->data_ptr = v_ptr;
    ctx->num_bytes = num_bytes;
    PT_EAGER_DEBUG(
        "Created HPUAllocationContext ",
        ctx,
        " for data_ptr ",
        ctx->data_ptr,
        " and num_bytes ",
        ctx->num_bytes);
    return {
        v_ptr,
        ctx,
        &HPUDeviceAllocator::deleter,
        at::Device(
            at::DeviceType::HPU,
            static_cast<c10::DeviceIndex>(
                HPUDeviceAllocator::allocator_active_device_id))};
  } else {
    PT_EAGER_DEBUG(
        "Created DataPtr without HPUAllocationContext due to v_ptr=",
        v_ptr,
        " for num_bytes ",
        num_bytes);
    return {
        v_ptr,
        v_ptr,
        &HPUDeviceAllocator::deleter,
        at::Device(
            at::DeviceType::HPU,
            static_cast<c10::DeviceIndex>(
                HPUDeviceAllocator::allocator_active_device_id))};
  }
}

at::Allocator* getHABANADeviceAllocator() {
  HABANAGuardImpl h;
  h.getDevice();
  return &getRawHpuDeviceAllocator();
}
} // namespace habana

// TODO: it might be not the best place to put this macro. I am confused how
// allocators are registered.

// NOLINTBEGIN(cert-err58-cpp)
namespace at {
REGISTER_ALLOCATOR(DeviceType::HPU, &habana::getRawHpuDeviceAllocator());
} // namespace at
// NOLINTEND(cert-err58-cpp)

namespace detail {
C10_REGISTER_GUARD_IMPL(HPU, habana::HABANAGuardImpl);
} // namespace detail

namespace habana {

static synStatus waitTillRecipeExecution(
    synDeviceId device_id,
    size_t num_bytes,
    void*& v_ptr) {
  synStatus status{synStatus::synFail};
  auto& device = HPUDeviceContext::get_device(device_id);
  // Allocation has failed, if there are still recipies in queue to execute,
  // there is a chance to recover. Wait for next recipe to finish and try to
  // allocate again, continue until malloc succeeds, or there are no more
  // recipes executing (unrecoverable case).
  auto& recipe_counter = device.get_active_recipe_counter();
  uint64_t counter_state{0};
  if (!recipe_counter.is_zero()) {
    do { // NOLINT(cppcoreguidelines-avoid-do-while)
      counter_state = recipe_counter.wait_for_next_decrease_call();
      PT_DEVICE_DEBUG(
          "retrying memory alloc, ",
          "waiting for recipe launch completion, recipe count ",
          counter_state,
          " requested size ",
          num_bytes);
      if (common::IsRecordStreamEnabled()) {
        status = device.get_device_memory().malloc(
            &v_ptr, num_bytes, c10::hpu::getCurrentHPUStream().stream());
      } else {
        status = device.get_device_memory().malloc(&v_ptr, num_bytes);
      }
      // It is not guaranteed that device will have more memory avaliable at
      // exit point, since framework might called multiple new allocations
      // from other threads, or wakeup might be spurious.
    } while (counter_state > 1 && v_ptr == nullptr);

    habana_lazy::log_dev_mem_stats(
        "Post-Recipe-Decrease-Execution-Done", "", num_bytes);
  }
  return status;
}

std::function<void(void*)> HPUDeviceAllocator::deleter_hook = nullptr;

HPUDeviceAllocator::HPUDeviceAllocator() {
  allocator_active_device_id = static_cast<synDeviceId>(-1);
}

void HPUDeviceAllocator::deleter(void* ptr) {
  if (deleter_hook) {
    deleter_hook(ptr);
  } else {
    real_deleter(ptr);
  }
}

void HPUDeviceAllocator::real_deleter(void* ptr) {
  if (!HPUDeviceContext::is_device_acquired()) {
    return;
  }
  synStatus status;
  auto& device = HPUDeviceContext::get_device(
      HPUDeviceAllocator::allocator_active_device_id);
  if (ptr != nullptr) {
    auto* alloc_ctx = reinterpret_cast<HPUAllocationContext*>(ptr);
    if (common::IsRecordStreamEnabled()) {
      status = device.get_device_memory().free_with_stream(alloc_ctx->data_ptr);
    } else {
      status = device.get_device_memory().free(alloc_ctx->data_ptr);
    }
    delete alloc_ctx; // NOLINT(cppcoreguidelines-owning-memory)
    int64_t prev = g_live_client_allocs.load(std::memory_order_relaxed);
    while (prev > 0 &&
           !g_live_client_allocs.compare_exchange_weak(
               prev, prev - 1, std::memory_order_relaxed)) {
    }
  } else {
    if (common::IsRecordStreamEnabled()) {
      status = device.get_device_memory().free_with_stream(ptr);
    } else {
      status = device.get_device_memory().free(ptr);
    }
  }
  TORCH_HABANA_CHECK(status, "Device Free failed");
}

at::DataPtr HPUDeviceAllocator::allocate(size_t num_bytes) {
  void* v_ptr{nullptr};
  synStatus status{synStatus::synSuccess};

  HABANA_ASSERT(
      habana::HPUDeviceAllocator::allocator_active_device_id == 0,
      "habana active device: ",
      habana::HPUDeviceAllocator::allocator_active_device_id,
      " != 0");

  auto& device = HPUDeviceContext::get_device(allocator_active_device_id);

  if (num_bytes != 0) {
    if (common::IsRecordStreamEnabled()) {
      status = device.get_device_memory().malloc(
          &v_ptr, num_bytes, c10::hpu::getCurrentHPUStream().stream());
    } else {
      status = device.get_device_memory().malloc(&v_ptr, num_bytes);
    }

    if (v_ptr == nullptr) {
      status =
          waitTillRecipeExecution(allocator_active_device_id, num_bytes, v_ptr);
    }

    if (status != synStatus::synSuccess) {
      uint64_t free_mem;
      uint64_t total_mem;
      auto status_mem = synDeviceGetMemoryInfo(
          allocator_active_device_id, &free_mem, &total_mem);
      if (synStatus::synSuccess != status_mem) {
        PT_DEVICE_FATAL(
            Logger::formatStatusMsg(status_mem),
            "device memory size query failed");
      }

      if (num_bytes > free_mem) {
        PT_DEVICE_DEBUG(
            "requested size ",
            num_bytes,
            " is more than avaiable free memory ",
            free_mem);
      } else {
        PT_DEVICE_DEBUG(
            "failed to allocate ",
            num_bytes,
            " although the avaiable free memory is ",
            free_mem,
            " most likely due to fragmentation");
      }

      TORCH_HABANA_CHECK(
          status, "allocate failed to allocate ", num_bytes, " bytes");
    }

    HABANA_ASSERT(nullptr != v_ptr, "memory corruption");

    const int64_t live =
        g_live_client_allocs.fetch_add(1, std::memory_order_relaxed) + 1;
    update_peak_active_allocs(live);

    PT_DEVICE_DEBUG("successful memory alloc, requested size ", num_bytes);
  }

  return CreateDataPtr(v_ptr, num_bytes);
}

at::DeleterFnPtr HPUDeviceAllocator::raw_deleter() const {
  return &HPUDeviceAllocator::deleter;
}

bool HPUDeviceAllocator::initialized() {
  return HPUDeviceContext::is_device_acquired();
}

void HPUDeviceAllocator::emptyCache(
    [[maybe_unused]] c10::MempoolId_t mempool_id) {}

void HPUDeviceAllocator::recordStream(
    const at::DataPtr& ptr,
    c10::Stream stream) {
  if (stream.device_type() != c10::DeviceType::HPU) {
    return;
  }
  recordStreamHPU(ptr, c10::hpu::HPUStream(stream));
}

c10::CachingDeviceAllocator::DeviceStats HPUDeviceAllocator::getDeviceStats(
    [[maybe_unused]] c10::DeviceIndex device_idx) {
  c10::CachingDeviceAllocator::DeviceStats out{};
  if (!HPUDeviceContext::is_device_acquired()) {
    return out;
  }
  auto& device = HPUDeviceContext::get_device();
  synapse_helpers::MemoryStats stats{};
  device.get_device_memory().get_memory_stats(&stats);
  constexpr size_t kAgg =
      static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
  const int64_t current_allocs =
      static_cast<int64_t>(stats.total_allocs - stats.total_frees);
  update_peak_active_allocs(current_allocs);

  const uint64_t alloc_base =
      g_accum_alloc_baseline.load(std::memory_order_relaxed);
  const uint64_t free_base =
      g_accum_free_baseline.load(std::memory_order_relaxed);

  out.allocated_bytes[kAgg].current = static_cast<int64_t>(stats.bytes_in_use);
  out.allocated_bytes[kAgg].peak = static_cast<int64_t>(
      std::max(stats.peak_bytes_in_use, stats.bytes_in_use));
  out.reserved_bytes[kAgg].current = static_cast<int64_t>(
      stats.total_size != 0 ? stats.total_size : stats.memory_limit);
  out.reserved_bytes[kAgg].peak = static_cast<int64_t>(stats.memory_limit);
  out.allocation[kAgg].current = current_allocs;
  out.allocation[kAgg].peak = std::max(
      current_allocs, g_peak_active_allocs.load(std::memory_order_relaxed));
  out.allocation[kAgg].allocated = stats.total_allocs >= alloc_base
      ? static_cast<int64_t>(stats.total_allocs - alloc_base)
      : 0;
  out.allocation[kAgg].freed = stats.total_frees >= free_base
      ? static_cast<int64_t>(stats.total_frees - free_base)
      : 0;
  return out;
}

void HPUDeviceAllocator::resetAccumulatedStats(
    [[maybe_unused]] c10::DeviceIndex device_idx) {
  if (!HPUDeviceContext::is_device_acquired()) {
    return;
  }
  // Snapshot monotonic total_allocs/total_frees baselines instead of calling
  // clear_memory_stats(), which resets num_allocs/num_frees and peak_bytes_in_use.
  synapse_helpers::MemoryStats stats{};
  HPUDeviceContext::get_device().get_device_memory().get_memory_stats(&stats);
  g_accum_alloc_baseline.store(stats.total_allocs, std::memory_order_relaxed);
  g_accum_free_baseline.store(stats.total_frees, std::memory_order_relaxed);
}

void HPUDeviceAllocator::resetPeakStats(
    [[maybe_unused]] c10::DeviceIndex device_idx) {
  if (!HPUDeviceContext::is_device_acquired()) {
    return;
  }
  auto& mem = HPUDeviceContext::get_device().get_device_memory();
  mem.reset_peak_memory_stats();
  synapse_helpers::MemoryStats stats{};
  mem.get_memory_stats(&stats);
  const int64_t current_allocs =
      static_cast<int64_t>(stats.total_allocs - stats.total_frees);
  g_peak_active_allocs.store(current_allocs, std::memory_order_relaxed);
}

std::pair<size_t, size_t> HPUDeviceAllocator::getMemoryInfo(
    [[maybe_unused]] c10::DeviceIndex device_idx) {
  if (!HPUDeviceContext::is_device_acquired()) {
    return {0, 0};
  }
  uint64_t free_mem = 0;
  uint64_t total_mem = 0;
  auto& device = HPUDeviceContext::get_device();
  if (synDeviceGetMemoryInfo(device.id(), &free_mem, &total_mem) !=
      synSuccess) {
    return {0, 0};
  }
  return {static_cast<size_t>(free_mem), static_cast<size_t>(total_mem)};
}

void HPUDeviceAllocator::recordStreamHPU(
    const at::DataPtr& ptr,
    c10::hpu::HPUStream stream) {
  if (!common::IsRecordStreamEnabled()) {
    return;
  }
  // Empty tensor's storage().data() might be a null ptr. As there is no
  // blocks associated with those tensors, it is fine to do nothing here.
  if (ptr == nullptr) {
    return;
  }

  // If a tensor is not allocated by this instance, simply skip
  // This usually happens when HPU tensors are shared across processes,
  // we have implemented reference counting based sharing mechanism to
  // guarantee tensors won't be accidentally freed by one process while
  // they are still being used in another
  if (ptr.get_deleter() != &HPUDeviceAllocator::deleter) {
    return;
  }
  if (unsigned(-1) == habana::HPUDeviceAllocator::allocator_active_device_id) {
    return;
  }
  auto& device = HPUDeviceContext::get_device(
      HPUDeviceAllocator::allocator_active_device_id);
  if (ptr.get() != nullptr) {
    device.get_device_memory().recordStream(ptr.get(), stream.stream());
  }
}

void HPUDeviceAllocator::print_memory_stats(const char* msg) {
  if (!GET_ENV_FLAG_NEW(PT_HABANA_MEM_LOG_LEVEL)) {
    if (unsigned(-1) ==
        habana::HPUDeviceAllocator::allocator_active_device_id) {
      return;
    }
    auto& device = HPUDeviceContext::get_device(allocator_active_device_id);
    if (device.get_device_memory().get_pool_strategy() !=
        synapse_helpers::pool_allocator::strategy_none) {
      synapse_helpers::MemoryStats stats;
      device.get_device_memory().get_memory_stats(&stats);
      std::string updated_msg = msg;
      updated_msg = updated_msg + "\n" + stats.DebugString();
      synapse_helpers::print_live_allocations(updated_msg.c_str());
      device.get_device_memory().clear_memory_stats();
    }
  } else {
    synapse_helpers::print_live_allocations(msg);
  }
}

void HPUDeviceAllocator::memstat_devmem_start_collect(
    const char* msg,
    bool show_leaked_callstacks) {
  if (unsigned(-1) == habana::HPUDeviceAllocator::allocator_active_device_id) {
    return;
  }
  auto& device = HPUDeviceContext::get_device(allocator_active_device_id);
  if (device.IsStreamASyncEnabled()) {
    PT_DEVICE_WARN(
        "Warning: Set PT_ENABLE_HABANA_STREAMASYNC=0 for device memory "
        "statistics/leaks collection so that errors due to async behavior can be reduced");
  }

  if (device.get_device_memory().get_pool_strategy() !=
      synapse_helpers::pool_allocator::strategy_none) {
    synapse_helpers::set_memstats_check_flag(true);
    std::string updated_msg = msg;
    updated_msg = updated_msg + "\nMemory statistics collection started!!";
    synapse_helpers::memstats_dump(device, updated_msg.c_str());
    synapse_helpers::set_back_trace(show_leaked_callstacks);
    device.get_device_memory().clear_memory_stats();
  }
}

void HPUDeviceAllocator::memstat_devmem_stop_collect(const char* msg) {
  if (unsigned(-1) == habana::HPUDeviceAllocator::allocator_active_device_id) {
    return;
  }
  auto& device = HPUDeviceContext::get_device(allocator_active_device_id);
  if (device.get_device_memory().get_pool_strategy() !=
      synapse_helpers::pool_allocator::strategy_none) {
    std::string updated_msg = msg;
    updated_msg = updated_msg +
        "\nMemory statistics collection stopped and dumping data...";
    synapse_helpers::memstats_dump(device, updated_msg.c_str());
    device.get_device_memory().clear_memory_stats();
  }
}

void HPUDeviceAllocator::dump_memory_reporter() {
  auto& device = HPUDeviceContext::get_device();
  synapse_helpers::memory_reporter_event_create(
      device, synapse_helpers::mem_reporter_type::MEM_REPORTER_USER_CALL);
}

void HPUDeviceAllocator::copy_data(
    [[maybe_unused]] void* dest,
    [[maybe_unused]] const void* src,
    [[maybe_unused]] std::size_t count) const {
  TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for HPUDeviceAllocator");
}
} // namespace habana
