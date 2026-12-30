/**
 * Copyright (c) 2026 Intel Corporation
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

#include <c10/macros/Macros.h>
#include <c10/util/Exception.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace habana {

// Generation-stamped open-addressing pointer set for zero-allocation per-launch
// storage aliasing / duplicate detection.
class FlatPtrSet {
 public:
  void reset(size_t expected_elements) {
    constexpr size_t kMaxExpected =
        (std::numeric_limits<size_t>::max() >> 2) - 16;
    TORCH_CHECK(
        expected_elements <= kMaxExpected,
        "FlatPtrSet expected_elements overflow");
    size_t min_cap = 64;
    const size_t needed = expected_elements * 2 + 16;
    while (min_cap < needed) {
      min_cap <<= 1;
    }
    count_ = 0;
    if (entries_.size() < min_cap) {
      entries_.assign(min_cap, Entry{nullptr, 0});
      mask_ = min_cap - 1;
      gen_ = 1;
      return;
    }
    if (++gen_ == 0) {
      for (auto& e : entries_) {
        e.gen = 0;
      }
      gen_ = 1;
    }
  }

  // Returns true if ptr was newly inserted, false if already present.
  bool insert(const void* ptr) {
    if (C10_UNLIKELY(count_ >= (entries_.size() >> 1))) {
      grow();
    }
    size_t idx = hash_ptr(ptr) & mask_;
    while (true) {
      auto& e = entries_[idx];
      if (e.gen != gen_) {
        e.ptr = ptr;
        e.gen = gen_;
        ++count_;
        return true;
      }
      if (e.ptr == ptr) {
        return false;
      }
      idx = (idx + 1) & mask_;
    }
  }

 private:
  struct Entry {
    const void* ptr;
    uint64_t gen;
  };

  static inline size_t hash_ptr(const void* ptr) {
    uint64_t h = reinterpret_cast<uintptr_t>(ptr);
    h ^= h >> 16;
    h *= 0x9e3779b97f4a7c15ULL;
    h ^= h >> 32;
    return static_cast<size_t>(h);
  }

  void grow() {
    constexpr size_t kMaxCap = size_t(1) << (sizeof(size_t) * 8 - 1);
    TORCH_CHECK(entries_.size() < kMaxCap, "FlatPtrSet capacity overflow");
    const size_t new_cap = entries_.empty() ? 64 : entries_.size() * 2;
    const size_t new_mask = new_cap - 1;
    std::vector<Entry> next(new_cap, Entry{nullptr, 0});
    const uint64_t cur_gen = gen_;
    for (const auto& e : entries_) {
      if (e.gen == cur_gen) {
        size_t idx = hash_ptr(e.ptr) & new_mask;
        while (next[idx].gen == 1) {
          idx = (idx + 1) & new_mask;
        }
        next[idx] = Entry{e.ptr, 1};
      }
    }
    entries_.swap(next);
    mask_ = new_mask;
    gen_ = 1;
  }

  std::vector<Entry> entries_;
  size_t mask_ = 0;
  size_t count_ = 0;
  uint64_t gen_ = 0;
};

} // namespace habana
