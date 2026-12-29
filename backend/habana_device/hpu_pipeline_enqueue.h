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

#include <functional>

namespace habana::HPUDeviceContext {

// Enqueues a lightweight control task directly onto the underlying FIFO
// lowering -> execute threads (bypassing ThrottlePool::throttleIfNeeded)
// while holding a shared lifecycle lock against ThreadsRelease().
// Returns false if the pipeline is no longer active (e.g. during teardown).
bool enqueue_pipeline_execute(std::function<void()> task);

} // namespace habana::HPUDeviceContext
