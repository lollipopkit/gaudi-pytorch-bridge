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
#include <mutex>
#include <string>
#include "habana_helpers/habana_serialization/include/habana_serialization/recipe_cache.h"

#define PGM_LRU_MAX_EAGER_NRECIPES 100000
#define PGM_LRU_MAX_LAZY_NRECIPES 30000
#define PGM_LRU_MIN_NRECIPES 3

namespace habana {

struct RecipeHolder;
struct RecipeArgumentSpec;

struct RecipeArgumentSpecHash {
 public:
  size_t operator()(const std::shared_ptr<RecipeArgumentSpec>& v) const;
};

// Comparator for RecipeArgumentSpec
struct RecipeArgumentSpecEqual {
 public:
  bool operator()(
      const std::shared_ptr<RecipeArgumentSpec>& v1,
      const std::shared_ptr<RecipeArgumentSpec>& v2) const;
};

class DiskCache {
 public:
  DiskCache(const serialization::RecipeCacheConfig& recipe_cache_config);
  void Add(const RecipeHolder& val, const RecipeArgumentSpec& spec);
  std::shared_ptr<RecipeHolder> Find(const RecipeArgumentSpec& spec);
  std::shared_ptr<RecipeHolder> FindByHash(size_t hash_code);
  const std::string& get_cache_id_suffix() const {
    return cache_id_suffix_;
  }
  // in case RecipeValueSpec creation failed, DiskCache is leaving lock files on
  // disk. This ensures a cleanup.
  void flush();

 private:
  serialization::RecipeCache recipe_cache_;
  // library specific suffix to determine for what TF, Synapse, etc. the cache
  // entry was produced
  std::string cache_id_suffix_;
};

class RecipeCacheLRU {
 public:
  bool empty() {
    return (map_.empty());
  }

  size_t get_length() {
    std::lock_guard<std::mutex> lg(mutex_);
    return map_.size() + disk_hash_map_.size();
  }

  std::string get_cache_path() const {
    std::lock_guard<std::mutex> lg(mutex_);
    return recipe_cache_config_.path();
  }

  void clear() {
    std::lock_guard<std::mutex> lg(mutex_);
    map_.clear();
    list_.clear();
    hash_to_lru_it_.clear();
    disk_hash_map_.clear();
    disk_hash_list_.clear();
  }

  bool is_disk_cache_enabled() const {
    std::lock_guard<std::mutex> lg(mutex_);
    return disk_cache_ != nullptr;
  }

  std::string get_cache_id_suffix() const {
    std::lock_guard<std::mutex> lg(mutex_);
    return disk_cache_ ? disk_cache_->get_cache_id_suffix() : std::string{};
  }

  bool exists(std::shared_ptr<RecipeArgumentSpec>& key) {
    bool ret_flag{false};
    if (!empty() && map_.end() != map_.find(key)) {
      ret_flag = true;
    }
    return ret_flag;
  }

  using dropped_recipe_t = std::optional<std::pair<
      std::shared_ptr<RecipeArgumentSpec>,
      std::shared_ptr<RecipeHolder>>>;

  void add(
      std::shared_ptr<RecipeArgumentSpec>& key,
      std::shared_ptr<RecipeHolder>& val);
  std::shared_ptr<RecipeHolder> get(std::shared_ptr<RecipeArgumentSpec>& key);
  std::shared_ptr<RecipeHolder> get_by_hash(size_t hash_code);
  dropped_recipe_t drop_lru();
  void remove_oldest();
  void ResetDiskCache();
  void DeleteDiskCache();
  void FlushDiskCache();
  void UpdateCachePath(const std::string& new_path);
  void Serialize();
  void Deserialize();

  static void SetHostMemoryThreshold(
      uint32_t host_memory_threshold = default_host_memory_threshold);

  size_t Size() const;
  size_t SynapseRecipeSize() const;
  static void DumpRecipeMemoryStat();
  static void DumpSynapseRecipeMemoryStat();
  static void DumpDynamicShapeMemoryStat();

  // friend std::ostream& operator<<(std::ostream& O, const RecipeCacheLRU& v);
  RecipeCacheLRU();
  ~RecipeCacheLRU() = default;

 private:
  RecipeCacheLRU(const RecipeCacheLRU&) = delete;
  RecipeCacheLRU& operator=(const RecipeCacheLRU&) = delete;
  dropped_recipe_t drop_lru_impl(bool mem_exhausted = false);
  void insert(
      std::shared_ptr<RecipeArgumentSpec>& key,
      std::shared_ptr<RecipeHolder>& val);
  void InitDiskCache();

  mutable std::mutex mutex_;
  static size_t max_size_;
  std::unique_ptr<DiskCache> disk_cache_;
  static const uint32_t default_host_memory_threshold = 90;

  using LruList = std::list<std::pair<
      std::shared_ptr<RecipeArgumentSpec>,
      std::shared_ptr<RecipeHolder>>>;
  using DiskHashList =
      std::list<std::pair<size_t, std::shared_ptr<RecipeHolder>>>;

  LruList list_;

  std::unordered_map<
      std::shared_ptr<RecipeArgumentSpec>,
      LruList::iterator,
      RecipeArgumentSpecHash,
      RecipeArgumentSpecEqual>
      map_;

  // Secondary index by RecipeArgumentSpec::hashCode() pointing into list_
  // so get_by_hash() refreshes LRU recency without duplicating ownership.
  std::unordered_map<size_t, LruList::iterator> hash_to_lru_it_;

  // LRU-managed storage for recipes deserialized directly by hash_code via
  // DiskCache::FindByHash() (FX frontend cache cold-start path). Owned by
  // RecipeCacheLRU so HPUDeviceContextImpl::Finish() and recipe_cache_clear()
  // release them cleanly before device teardown.
  DiskHashList disk_hash_list_;
  std::unordered_map<size_t, DiskHashList::iterator> disk_hash_map_;

  serialization::RecipeCacheConfig recipe_cache_config_;
};

struct RecipeValueSpec;

class TemporaryRecipeStore {
 public:
  static TemporaryRecipeStore& get() {
    static TemporaryRecipeStore instance;
    return instance;
  }

  void Add(
      std::shared_ptr<RecipeArgumentSpec>& key,
      std::future<void>&& recipe_ready,
      std::shared_ptr<RecipeValueSpec> rvs);

  void Remove(std::shared_ptr<RecipeArgumentSpec>& key) {
    std::lock_guard lg(mtx_);
    map_.erase(key);
  }

  std::shared_ptr<RecipeValueSpec> GetRVS(
      std::shared_ptr<RecipeArgumentSpec>& key);

  void Wait(std::shared_ptr<RecipeArgumentSpec>& key);

 private:
  TemporaryRecipeStore() = default;

  std::mutex mtx_;
  std::unordered_map<
      std::shared_ptr<RecipeArgumentSpec>,
      std::pair<std::future<void>, std::shared_ptr<RecipeValueSpec>>,
      RecipeArgumentSpecHash,
      RecipeArgumentSpecEqual>
      map_;
};

} // namespace habana
