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

#include <mutex>
#include <unordered_map>

#include "backend/habana_device/HPUEvent.h"
#include "backend/habana_device/HPUDevice.h"
#include "backend/habana_device/hpu_pipeline_enqueue.h"
#include "habana_eager/eager_context.h"
#include "habana_lazy/hpu_lazy_tensors.h"

namespace at::hpu {
namespace {
struct EventRefState {
  uint64_t pending_waits{0};
  bool destroy_requested{false};
  bool flags{false};
};

// Immortal heap-allocated map & mutex so static teardown order can never destroy
// them while HPUEvent objects or pipeline worker tasks are still unwinding.
std::mutex& event_ref_mutex() {
  static auto* mu = new std::mutex();
  return *mu;
}

std::unordered_map<synapse_helpers::hpuEvent_t, EventRefState>& event_ref_map() {
  static auto* map =
      new std::unordered_map<synapse_helpers::hpuEvent_t, EventRefState>();
  return *map;
}

struct EventWaitToken {
  synapse_helpers::hpuEvent_t id;
  explicit EventWaitToken(synapse_helpers::hpuEvent_t event_id)
      : id(event_id) {}
  ~EventWaitToken() noexcept {
    bool should_delete = false;
    bool flags = false;
    {
      std::lock_guard<std::mutex> lock(event_ref_mutex());
      auto& map = event_ref_map();
      auto it = map.find(id);
      if (it != map.end()) {
        if (it->second.pending_waits > 0) {
          --it->second.pending_waits;
        }
        if (it->second.pending_waits == 0) {
          should_delete = it->second.destroy_requested;
          flags = it->second.flags;
          map.erase(it);
        }
      }
    }
    if (should_delete && habana::HPUDeviceContext::is_device_acquired()) {
      try {
        habana::HPUDeviceContext::get_device().delete_event(id, flags);
      } catch (...) {
      }
    }
  }
};
} // namespace

HPUEvent::~HPUEvent() {
  if (!is_created_) {
    return;
  }
  const auto id = id_;
  const auto flags = static_cast<bool>(flags_);
  {
    std::lock_guard<std::mutex> lock(event_ref_mutex());
    auto& map = event_ref_map();
    auto it = map.find(id);
    if (it != map.end() && it->second.pending_waits > 0) {
      // Defer delete_event until the last accepted async block() callback
      // finishes wait_event(), including during ThreadsRelease() drain.
      it->second.destroy_requested = true;
      it->second.flags = flags;
      return;
    }
    if (it != map.end()) {
      map.erase(it);
    }
  }
  if (habana::HPUDeviceContext::is_device_acquired()) {
    try {
      habana::HPUDeviceContext::get_device().delete_event(id, flags);
    } catch (...) {
    }
  }
}

void HPUEvent::createEvent([[maybe_unused]] DeviceIndex device_index) {
  // get device
  auto& dev = habana::HPUDeviceContext::get_device();
  device_index_ = static_cast<c10::DeviceIndex>(dev.id());
  id_ = dev.create_event(static_cast<bool>(flags_));
  is_created_ = true;
  PT_DEVICE_DEBUG("created event with ::", id_);
}

void HPUEvent::moveHelper(HPUEvent&& other) {
  std::swap(flags_, other.flags_);
  std::swap(is_created_, other.is_created_);
  std::swap(was_recorded_, other.was_recorded_);
  std::swap(device_index_, other.device_index_);
  std::swap(id_, other.id_);
  std::swap(recorded_stream_, other.recorded_stream_);
}

// Note: hpuEventQuery can be safely called from any device
bool HPUEvent::query() const {
  if (!is_created_) {
    return true;
  }
  auto& device = habana::HPUDeviceContext::get_device();

  return device.query_event(id_);
}

void HPUEvent::record() {
  record(c10::hpu::getCurrentHPUStream());
}

void HPUEvent::recordOnce(const c10::hpu::HPUStream& stream) {
  if (!was_recorded_) {
    record(stream);
  }
}

// Note: hpuEventRecord must be called on the same device as the event.
void HPUEvent::record(const c10::hpu::HPUStream& stream) {
  auto& device = habana::HPUDeviceContext::get_device();
  if (!is_created_) {
    createEvent(stream.device_index());
    created_with_stream_ = stream.stream();
  }

  HABANA_ASSERT(
      device_index_ == stream.device_index(),
      "Event device ",
      device_index_,
      " does not match recording stream's device ",
      stream.device_index(),
      ".");

  // if the current stream and the record stream is different
  // just add a event record without a step_marker.
  // if the current stream is same as record stream, then
  // do mark step and use this for launch.
  PT_DEVICE_DEBUG(
      "Event Recod Current_stream::",
      (c10::hpu::getCurrentHPUStream()).stream(),
      " record stream::",
      stream.stream());
  if (GET_ENV_FLAG_NEW(PT_HPU_LAZY_MODE) == 1) {
    if (stream.stream() == (c10::hpu::getCurrentHPUStream()).stream()) {
      PT_DEVICE_DEBUG("Reocrd Stream current and record stream are same");
      PT_IRGRAPH_DEBUG("step marker due to HPUEvent::record");
      habana_lazy::HbLazyTensor::StepMarker(
          {}, nullptr, {}, GET_ENV_FLAG_NEW(PT_HPU_ENABLE_SFG));
    }
  } else if (GET_ENV_FLAG_NEW(PT_HPU_LAZY_MODE) == 0) {
    c10::hpu::joinEagerThreadsCB();
  }

  device.record_event(id_, stream.stream());
  recorded_stream_ = stream.stream();
  was_recorded_ = true;
}

// Note: hpuStreamWaitEvent must be called on the same device as the stream.
// The event has no actual HPU resources associated with it.
void HPUEvent::block(const c10::hpu::HPUStream& stream) const {
  if (is_created_) {
    if (stream.stream() == recorded_stream_) {
      return;
    }
    const auto target_stream = stream.stream();
    const auto id = id_;
    if (GET_ENV_FLAG_NEW(PT_HPU_LAZY_MODE) == 0) {
      if (GET_ENV_FLAG_NEW(PT_HPU_EAGER_PIPELINE_ENABLE)) {
        {
          std::lock_guard<std::mutex> lock(event_ref_mutex());
          ++event_ref_map()[id].pending_waits;
        }
        auto wait_token = std::make_shared<EventWaitToken>(id);
        if (habana::HPUDeviceContext::enqueue_pipeline_execute(
                [id, target_stream, wait_token = std::move(wait_token)]() {
                  if (!habana::HPUDeviceContext::is_device_acquired()) {
                    return;
                  }
                  auto& device = habana::HPUDeviceContext::get_device();
                  device.wait_event(id, target_stream);
                  device.flush_host_events_on_stream(target_stream);
                })) {
          return;
        }
        // Enqueue rejected (pipeline inactive); wait_token destructor releases
        // the pending_waits refcount automatically before synchronous fallback.
      } else {
        c10::hpu::joinEagerThreadsCB();
      }
    }
    if (!habana::HPUDeviceContext::is_device_acquired()) {
      return;
    }
    auto& device = habana::HPUDeviceContext::get_device();
    device.wait_event(id, target_stream);
    device.flush_host_events_on_stream(target_stream);
  }
}

// Note: hpuEventElapsedTime can be safely called from any device
float HPUEvent::elapsed_time(const HPUEvent& other) const {
  HABANA_ASSERT(
      is_created_ && other.isCreated(),
      "Both events must be recorded before calculating elapsed time.");
  auto& device = habana::HPUDeviceContext::get_device();
  return static_cast<float>(device.elapsed_time(id_, other.id_));
}

// Note: hpuEventSynchronize can be safely called from any device
void HPUEvent::synchronize() const {
  if (is_created_) {
    auto& device = habana::HPUDeviceContext::get_device();
    device.synchronize_event(id_);
    device.flush_host_events();
  }
}

} // namespace at::hpu
