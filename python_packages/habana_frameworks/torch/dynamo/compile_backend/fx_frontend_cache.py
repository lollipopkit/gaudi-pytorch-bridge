###############################################################################
# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###############################################################################
"""Persistent FX -> Synapse frontend cache for static HPU inference graphs.

When ``PT_HPU_RECIPE_CACHE_CONFIG`` is enabled, Habana's existing ``DiskCache``
only caches the final compiled Synapse ``.recipe``/``.metadata`` binary. Every
fresh Python process still re-runs ~50 FX passes, ``FakeTensorProp``,
``shared_layer`` checks, ``FxToJitLowering``, JIT fork passes, and 7 C++ JIT
passes before reaching ``DiskCache::Find``.

This module caches a lightweight JSON manifest per canonical ``(env_fingerprint,
fx_graph_key)`` that binds each fused HPU cluster directly to its pre-compiled
Synapse ``RecipeHolder`` in ``RecipeCacheLRU`` / ``DiskCache`` via
``add_prebuilt_recipe``, skipping the entire FX->JIT->Synapse lowering pipeline
on both cross-process cold starts and in-process structurally isomorphic graphs.

Design guarantees:
- Pure JSON manifests (zero ``pickle`` / ``exec``), written atomically via
  temp-file + ``os.replace``.
- Strict cache-key invalidation over C++ library/Synapse/GC_KERNEL_PATH/env
  hashes, Python bridge source digest, ``hpu_backend_config`` snapshot,
  canonical FX topology + op overload schemas + small CPU constants, and input
  tensor ``(shape, stride, dtype, device, storage_offset, requires_grad)``.
- Any cache miss, corrupt manifest, evicted ``.recipe``, dynamic shape,
  random op, const-section tensor, debug/repro flag, or eager outer op cleanly
  falls back to the standard compilation pipeline.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import operator
import os
from pathlib import Path
import threading
import time
from typing import Any

from habana_frameworks.torch.dynamo.compile_backend import config as hpu_backend_config
from habana_frameworks.torch.dynamo.debug_utils.graph_repro_utils import (
    map_hpu_backend_config_snapshot_to_dict,
)
from habana_frameworks.torch.dynamo.debug_utils.logger import get_compile_backend_logger
from habana_frameworks.torch.dynamo.utils import str_to_bool

import torch

from .passes import stage_to_custom_passes
from .recipe_compiler import HabanaGraphModule

logger = get_compile_backend_logger()

FRONTEND_CACHE_SCHEMA_VERSION = 4
_MAX_GETATTR_CONST_BYTES = 4096
_CLUSTER_FLUSH_BATCH_SIZE = 32
_CLUSTER_FLUSH_INTERVAL_S = 5.0

_LOCK = threading.Lock()
_CAPTURE_LOCK = threading.Lock()
_MEM_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_CLUSTER_MEM_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_PENDING_CLUSTER_SAVES: list[tuple[int, int, str, str | None, str, str]] = []
_PENDING_CLUSTER_SAVE_RIDS: set[int] = set()
_CAPTURED_CLUSTER_META: dict[int, dict[str, Any] | None] = {}
_LAST_CLUSTER_FLUSH_TS: float = 0.0
_BRIDGE_PY_DIGEST: str | None = None
_ATEXIT_REGISTERED = False
_STATS: dict[str, int] = {
    "mem_hits": 0,
    "disk_hits": 0,
    "misses": 0,
    "stores": 0,
    "fallbacks": 0,
    "cluster_mem_hits": 0,
    "cluster_disk_hits": 0,
    "cluster_misses": 0,
    "cluster_stores": 0,
    "cluster_fallbacks": 0,
}

_DTYPE_NAME_TO_TORCH: dict[str, torch.dtype] = {
    str(v): v for v in vars(torch).values() if isinstance(v, torch.dtype)
}


def _build_safe_outer_view_ops() -> tuple[dict[Any, str], dict[str, Any]]:
    names = (
        ("aten", "alias", "default"),
        ("aten", "unsqueeze", "default"),
        ("aten", "squeeze", "default"),
        ("aten", "squeeze", "dim"),
        ("aten", "squeeze", "dims"),
        ("aten", "view", "default"),
        ("aten", "reshape", "default"),
        ("aten", "permute", "default"),
        ("aten", "transpose", "int"),
        ("aten", "t", "default"),
        ("aten", "slice", "Tensor"),
        ("aten", "select", "int"),
        ("aten", "narrow", "default"),
        ("aten", "expand", "default"),
        ("aten", "detach", "default"),
        ("aten", "clone", "default"),
        ("aten", "split", "Tensor"),
        ("aten", "split_with_sizes", "default"),
        ("aten", "unbind", "int"),
        ("aten", "chunk", "default"),
        ("aten", "as_strided", "default"),
        ("hpu", "batch_as_strided", "default"),
    )
    target_to_name: dict[Any, str] = {}
    name_to_target: dict[str, Any] = {}
    for ns, op, ov in names:
        ns_obj = getattr(torch.ops, ns, None)
        pkt = getattr(ns_obj, op, None) if ns_obj is not None else None
        fn = getattr(pkt, ov, None) if pkt is not None else None
        if fn is not None:
            key = f"{ns}.{op}.{ov}"
            target_to_name[fn] = key
            name_to_target[key] = fn
        if ns == "hpu" and pkt is not None:
            pkey = f"{ns}.{op}"
            target_to_name[pkt] = pkey
            name_to_target[pkey] = pkt
    return target_to_name, name_to_target


_SAFE_OUTER_OP_TO_NAME, _SAFE_OUTER_NAME_TO_OP = _build_safe_outer_view_ops()


def get_fx_frontend_cache_stats() -> dict[str, int]:
    with _LOCK:
        return dict(_STATS)


def reset_fx_frontend_cache() -> None:
    with _CAPTURE_LOCK:
        with _LOCK:
            _MEM_CACHE.clear()
            _CLUSTER_MEM_CACHE.clear()
            _PENDING_CLUSTER_SAVES.clear()
            _PENDING_CLUSTER_SAVE_RIDS.clear()
            _CAPTURED_CLUSTER_META.clear()
            for k in _STATS:
                _STATS[k] = 0


def _cache_log_enabled() -> bool:
    return str_to_bool(os.environ.get("PT_HPU_FX_CACHE_LOG", "0"))


_FALSE_ENV_TOKENS = frozenset(("0", "false", "f", "off", "no", "n"))


def _env_bool_default_true(env_name: str) -> bool:
    raw = os.environ.get(env_name)
    if raw is None:
        return True
    s = raw.strip().lower()
    if not s:
        return True
    return s not in _FALSE_ENV_TOKENS


def _is_frontend_cache_enabled(is_training: bool, is_backward: bool) -> bool:
    if not _env_bool_default_true("PT_HPU_FX_FRONTEND_CACHE"):
        return False
    if (is_training or is_backward) and not _env_bool_default_true(
        "PT_HPU_FX_FRONTEND_CACHE_TRAINING"
    ):
        return False
    if not hpu_backend_config.use_compiled_recipes:
        return False
    if hpu_backend_config.dump_graph_repro:
        return False
    if hpu_backend_config.enable_compile_debug_nan_checks:
        return False
    from habana_frameworks.torch.utils.debug.dynamo_utils import FxGraphAnalyzer

    if FxGraphAnalyzer.registered_contexts:
        return False
    if any(stage_to_custom_passes.values()):
        return False
    dump_mode = os.environ.get("PT_HPU_GRAPH_DUMP_MODE", "none").strip().lower()
    if dump_mode not in ("", "none", "0", "false"):
        return False
    if str_to_bool(os.environ.get("PT_COMPILE_ONLY_MODE", "0")):
        return False
    return True


def _compute_bridge_python_digest() -> str:
    global _BRIDGE_PY_DIGEST
    if _BRIDGE_PY_DIGEST is not None:
        return _BRIDGE_PY_DIGEST
    dynamo_root = Path(__file__).resolve().parent.parent
    h = hashlib.blake2b(digest_size=16)
    py_files = sorted(dynamo_root.rglob("*.py"))
    for p in py_files:
        try:
            rel = p.relative_to(dynamo_root).as_posix()
            data = p.read_bytes()
        except OSError:
            continue
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(data)
        h.update(b"\0")
    _BRIDGE_PY_DIGEST = h.hexdigest()
    return _BRIDGE_PY_DIGEST


def _get_cache_dir_and_env_fp() -> tuple[str | None, str] | None:
    from ._recipe_compiler_C import get_cache_env_info

    global _ATEXIT_REGISTERED
    try:
        info = get_cache_env_info()
    except Exception:
        return None

    recipe_cache_path = info.get("cache_path", "") or ""
    disk_enabled = bool(info.get("disk_cache_enabled", False))
    explicit_dir = os.environ.get("PT_HPU_FX_CACHE_DIR", "").strip()

    # Without an active Synapse disk recipe cache, cross-process prebuilt binding
    # cannot deserialize recipes; still allow in-process deduplication.
    if explicit_dir and disk_enabled:
        fx_dir: str | None = explicit_dir
    elif disk_enabled and recipe_cache_path:
        fx_dir = os.path.join(recipe_cache_path, f"fx_frontend_v{FRONTEND_CACHE_SCHEMA_VERSION}")
    else:
        fx_dir = None

    if fx_dir and not _ATEXIT_REGISTERED:
        with _LOCK:
            if not _ATEXIT_REGISTERED:
                atexit.register(_atexit_flush_caches)
                _ATEXIT_REGISTERED = True

    disabled_flags = sorted(
        (k, v) for k, v in os.environ.items() if k.startswith("PT_HPU_DISABLE_")
    )
    cfg_snapshot = map_hpu_backend_config_snapshot_to_dict(hpu_backend_config)
    try:
        import habana_frameworks.torch.utils.experimental as htexp

        scale_attr_hash = int(htexp._get_scale_attribute_hash_id())
    except Exception:
        scale_attr_hash = 0
    env_payload = {
        "schema": FRONTEND_CACHE_SCHEMA_VERSION,
        "libs_env_hash": info.get("libs_env_hash", ""),
        "cache_id_suffix": info.get("cache_id_suffix", ""),
        "is_dynamic_quantization": bool(info.get("is_dynamic_quantization", False)),
        "scale_attr_hash": scale_attr_hash,
        "bridge_py_digest": _compute_bridge_python_digest(),
        "pt_version": torch.__version__,
        "deterministic": bool(torch.are_deterministic_algorithms_enabled()),
        "assume_static_by_default": bool(torch._dynamo.config.assume_static_by_default),
        "use_fuse_sdpa_pass": str_to_bool(os.environ.get("PT_HPU_USE_FUSE_SDPA_PASS", "0")),
        "jit_graph_name_hash": str_to_bool(os.environ.get("PT_HPU_ENABLE_JIT_GRAPH_NAME_HASH", "0")),
        "disabled_flags": disabled_flags,
        "hpu_backend_config": cfg_snapshot,
    }
    encoded = json.dumps(env_payload, sort_keys=True, default=str).encode("utf-8")
    env_fp = hashlib.blake2b(encoded, digest_size=16).hexdigest()
    return fx_dir, env_fp


def _encode_arg(val: Any, node_ids: dict[torch.fx.Node, int]) -> Any:
    if isinstance(val, torch.fx.Node):
        return ["N", node_ids[val]]
    if val is None or isinstance(val, (bool, int, float, str)):
        return [type(val).__name__, val]
    if isinstance(val, torch.dtype):
        return ["dtype", str(val)]
    if isinstance(val, torch.device):
        return ["device", val.type, val.index]
    if isinstance(val, torch.layout):
        return ["layout", str(val)]
    if isinstance(val, torch.memory_format):
        return ["mf", str(val)]
    if isinstance(val, slice):
        return ["slice", _encode_arg(val.start, node_ids), _encode_arg(val.stop, node_ids), _encode_arg(val.step, node_ids)]
    if isinstance(val, tuple):
        return ["T", [_encode_arg(x, node_ids) for x in val]]
    if isinstance(val, list):
        return ["L", [_encode_arg(x, node_ids) for x in val]]
    if isinstance(val, dict):
        return ["D", [[str(k), _encode_arg(v, node_ids)] for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))]]
    if isinstance(val, torch.SymInt):
        raise ValueError("SymInt in FX arg")
    raise ValueError(f"Unsupported FX arg type: {type(val)}")


def _encode_target(target: Any, op: str, graph_module: torch.fx.GraphModule) -> Any:
    if op in ("placeholder", "output"):
        return op
    if op == "call_method":
        return str(target)
    if op == "get_attr":
        attr = graph_module
        for part in str(target).split("."):
            attr = getattr(attr, part)
        if not isinstance(attr, torch.Tensor):
            raise ValueError(f"Unsupported get_attr type: {type(attr)}")
        if attr.device.type != "cpu" or isinstance(attr, torch._subclasses.FakeTensor):
            raise ValueError("Non-CPU or FakeTensor get_attr")
        nbytes = attr.numel() * attr.element_size()
        if nbytes > _MAX_GETATTR_CONST_BYTES:
            raise ValueError("Large get_attr tensor")
        raw = attr.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        digest = hashlib.blake2b(raw, digest_size=16).hexdigest()
        return ["const", list(attr.shape), list(attr.stride()), str(attr.dtype), digest]
    if isinstance(target, torch._ops.OpOverload):
        return ["op", f"{target._schema.name}.{target._overloadname}", str(target._schema)]
    if isinstance(target, torch._ops.OpOverloadPacket):
        return ["pkt", target._qualified_op_name]
    if callable(target):
        mod = getattr(target, "__module__", None)
        qn = getattr(target, "__qualname__", None)
        if mod and qn and "<locals>" not in qn:
            return ["fn", f"{mod}.{qn}"]
    raise ValueError(f"Unsupported FX target: {target!r}")


def compute_fx_graph_key(
    graph_module: torch.fx.GraphModule,
    example_inputs: list[Any],
    is_training: bool = False,
    is_backward: bool = False,
) -> str | None:
    """Return a canonical 128-bit hex digest of (graph_module, example_inputs), or None if uncacheable."""
    try:
        node_ids: dict[torch.fx.Node, int] = {}
        nodes_repr: list[Any] = []
        placeholders = 0
        for idx, node in enumerate(graph_module.graph.nodes):
            node_ids[node] = idx
            if node.op == "placeholder":
                placeholders += 1
                is_frozen = bool(node.meta.get("frozen_param", False)) or (
                    "_frozen_param" in str(node.target)
                )
                is_bwd_reusable = bool(node.meta.get("bwd_inp_is_reusables", False))
                nodes_repr.append(["P", idx, is_frozen, is_bwd_reusable])
                continue
            if node.op == "call_module":
                return None
            target_repr = _encode_target(node.target, node.op, graph_module)
            args_repr = _encode_arg(node.args, node_ids)
            kwargs_repr = _encode_arg(node.kwargs, node_ids) if node.kwargs else None
            nodes_repr.append([node.op, target_repr, args_repr, kwargs_repr])

        if placeholders != len(example_inputs):
            return None

        inputs_repr: list[Any] = []
        for inp in example_inputs:
            if isinstance(inp, torch.Tensor):
                shape = inp.shape
                stride = inp.stride()
                offset = inp.storage_offset()
                if (
                    any(isinstance(d, torch.SymInt) for d in shape)
                    or any(isinstance(s, torch.SymInt) for s in stride)
                    or isinstance(offset, torch.SymInt)
                ):
                    return None
                inputs_repr.append([
                    "tensor",
                    [int(d) for d in shape],
                    [int(s) for s in stride],
                    str(inp.dtype),
                    inp.device.type,
                    inp.device.index,
                    int(offset),
                    bool(inp.requires_grad),
                ])
            elif inp is None or isinstance(inp, (bool, int, float, str)):
                inputs_repr.append([type(inp).__name__, inp])
            else:
                return None

        payload = json.dumps(
            {"n": nodes_repr, "i": inputs_repr, "t": bool(is_training), "b": bool(is_backward)},
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.blake2b(payload, digest_size=16).hexdigest()
    except Exception:
        return None


class PrebuiltHabanaGraphModule:
    """Lightweight steady-state launcher bound directly to a cached Synapse RecipeHolder."""

    __slots__ = (
        "_recipe_id",
        "_graph_launch_fast",
        "_outputs_batch_spec",
        "_in_to_out_dups_sorted",
        "_name",
    )

    def __init__(
        self,
        recipe_id: int,
        name: str,
        outputs_metadata: list[tuple[list[int], torch.dtype, list[int] | None]],
        in_to_out_dups: dict[int, int] | None,
    ) -> None:
        from ._recipe_compiler_C import EmptyBatchData, EmptyBatchSpec, graph_launch_fast

        self._recipe_id = recipe_id
        self._name = name
        self._graph_launch_fast = graph_launch_fast
        batch_data = [EmptyBatchData(list(sz), dt, list(st) if st is not None else None) for sz, dt, st in outputs_metadata]
        self._outputs_batch_spec = EmptyBatchSpec(batch_data, name)
        self._in_to_out_dups_sorted = (
            sorted(in_to_out_dups.items(), key=lambda item: item[1]) if in_to_out_dups is not None else None
        )

    def call_tuple(self, args: tuple[Any, ...]):
        out_stack = self._graph_launch_fast(self._recipe_id, args, self._outputs_batch_spec)
        if self._in_to_out_dups_sorted:
            out_stack = (
                list(out_stack) if type(out_stack) is tuple else ([out_stack] if out_stack is not None else [])
            )
            for input_index, output_index in self._in_to_out_dups_sorted:
                out_stack.insert(output_index, args[input_index])
            if not out_stack:
                return None
            out_stack = tuple(out_stack) if len(out_stack) > 1 else out_stack[0]
        return out_stack

    def __call__(self, *args):
        return self.call_tuple(args)


def _resolve_ref(
    ref: Any, outer_inputs: list[Any], cluster_outputs: list[Any], op_outputs: list[Any]
) -> Any:
    if ref is None:
        return None
    kind = ref[0]
    if kind == "in":
        return outer_inputs[ref[1]]
    if kind == "co":
        val = cluster_outputs[ref[1]]
        idx = ref[2]
        return val if idx is None else val[idx]
    if kind == "op":
        val = op_outputs[ref[1]]
        idx = ref[2]
        return val if idx is None else val[idx]
    if kind == "T":
        return tuple(_resolve_ref(x, outer_inputs, cluster_outputs, op_outputs) for x in ref[1])
    if kind == "L":
        return [_resolve_ref(x, outer_inputs, cluster_outputs, op_outputs) for x in ref[1]]
    if kind == "lit":
        return ref[1]
    raise ValueError(f"Unknown output ref kind: {kind}")


def _validate_outer_ref(
    ref: Any,
    num_inputs: int,
    available_clusters: set[int],
    cluster_total_outputs: list[int],
    available_ops: int,
) -> bool:
    if ref is None:
        return True
    if not isinstance(ref, list) or not ref:
        return False
    kind = ref[0]
    if kind == "in":
        return len(ref) == 2 and isinstance(ref[1], int) and 0 <= ref[1] < num_inputs
    if kind == "co":
        if len(ref) != 3 or not isinstance(ref[1], int) or ref[1] not in available_clusters:
            return False
        idx = ref[2]
        if idx is None:
            return True
        return isinstance(idx, int) and 0 <= idx < cluster_total_outputs[ref[1]]
    if kind == "op":
        if len(ref) != 3 or not isinstance(ref[1], int) or not (0 <= ref[1] < available_ops):
            return False
        return ref[2] is None or (isinstance(ref[2], int) and ref[2] >= 0)
    if kind in ("T", "L"):
        return len(ref) == 2 and isinstance(ref[1], list) and all(
            _validate_outer_ref(x, num_inputs, available_clusters, cluster_total_outputs, available_ops)
            for x in ref[1]
        )
    if kind == "lit":
        return len(ref) == 2 and isinstance(ref[1], (bool, int, float, str))
    return False


def _norm_guard_device(dev: torch.device) -> tuple[str, int | None]:
    return (dev.type, 0 if (dev.type == "hpu" and dev.index is None) else dev.index)


def _collect_in_indices(ref: Any, out: set[int]) -> None:
    if not isinstance(ref, list) or not ref:
        return
    kind = ref[0]
    if kind == "in" and len(ref) == 2 and isinstance(ref[1], int):
        out.add(ref[1])
    elif kind in ("T", "L") and len(ref) == 2 and isinstance(ref[1], list):
        for x in ref[1]:
            _collect_in_indices(x, out)


def _replay_pre_cluster_ops(
    example_inputs: list[Any],
    pre_steps: list[tuple[Any, list[Any]]],
) -> list[Any] | None:
    if not pre_steps:
        return []
    try:
        from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

        existing_mode = next(
            (x.fake_mode for x in example_inputs if isinstance(x, FakeTensor)), None
        )
        with torch.no_grad():
            if existing_mode is not None:
                with existing_mode:
                    outer_sim = [
                        existing_mode.from_tensor(x)
                        if (isinstance(x, torch.Tensor) and not isinstance(x, FakeTensor))
                        else x
                        for x in example_inputs
                    ]
                    op_sim: list[Any] = []
                    for op_fn, arg_refs in pre_steps:
                        o_args = tuple(_resolve_ref(r, outer_sim, [], op_sim) for r in arg_refs)
                        op_sim.append(op_fn(*o_args))
                    return op_sim
            with FakeTensorMode(allow_non_fake_inputs=True) as fake_mode:
                outer_sim = [
                    fake_mode.from_tensor(x) if isinstance(x, torch.Tensor) else x
                    for x in example_inputs
                ]
                op_sim = []
                for op_fn, arg_refs in pre_steps:
                    o_args = tuple(_resolve_ref(r, outer_sim, [], op_sim) for r in arg_refs)
                    op_sim.append(op_fn(*o_args))
                return op_sim
    except Exception:
        return None


def _build_callable_from_manifest(
    manifest: dict[str, Any],
    expected_num_inputs: int,
    fallback_compile_fn=None,
    example_inputs: list[Any] | None = None,
):
    from ._recipe_compiler_C import PrebuiltGuardMismatchError, add_prebuilt_recipe

    if manifest.get("schema") != FRONTEND_CACHE_SCHEMA_VERSION:
        return None
    if int(manifest.get("num_outer_inputs", -1)) != expected_num_inputs:
        return None

    clusters_spec = manifest.get("clusters", [])
    # Level 1 caches single-cluster outer graphs so fallback always runs before
    # any HPU side effects; multi-cluster graphs use Level 2 per-cluster cache.
    if len(clusters_spec) != 1:
        return None

    parsed_clusters: list[dict[str, Any]] = []
    cluster_total_outputs: list[int] = []
    for cspec in clusters_spec:
        raw_meta = cspec["outputs_metadata"]
        parsed_meta: list[tuple[list[int], torch.dtype, list[int] | None]] = []
        for shape, dtype_str, stride in raw_meta:
            dt = _DTYPE_NAME_TO_TORCH.get(dtype_str)
            if dt is None:
                return None
            parsed_meta.append((shape, dt, stride))

        outputs_order = [int(x) for x in cspec["outputs_order"]]
        if len(outputs_order) != len(parsed_meta):
            return None

        in_to_out_dups_raw = cspec.get("in_to_out_dups")
        in_to_out_dups = (
            {int(k): int(v) for k, v in in_to_out_dups_raw.items()}
            if in_to_out_dups_raw is not None
            else None
        )
        input_view_base_sizes = [
            (int(idx), [int(d) for d in sizes])
            for idx, sizes in cspec.get("input_view_base_sizes", [])
        ]
        h2d_scales = [(list(idxs), str(name)) for idxs, name in cspec.get("h2d_scales_idx_names", [])]
        adj_fp8 = [(int(a), int(b)) for a, b in cspec.get("adjacent_cast_fp8_indices", [])]
        total_outputs = len(parsed_meta) + len(in_to_out_dups or {})
        parsed_clusters.append({
            "cspec": cspec,
            "parsed_meta": parsed_meta,
            "outputs_order": outputs_order,
            "in_to_out_dups": in_to_out_dups,
            "input_view_base_sizes": input_view_base_sizes,
            "h2d_scales": h2d_scales,
            "adj_fp8": adj_fp8,
            "total_outputs": total_outputs,
        })
        cluster_total_outputs.append(total_outputs)

    raw_steps = manifest.get("steps")
    if not isinstance(raw_steps, list):
        return None
    resolved_steps: list[tuple[str, Any, Any]] = []
    has_outer_ops = False
    available_clusters: set[int] = set()
    available_ops = 0
    pre_cluster_ops: list[tuple[Any, list[Any]]] = []
    pre_cluster_in_idxs: set[int] = set()
    for step in raw_steps:
        if not isinstance(step, list) or len(step) < 2:
            return None
        kind = step[0]
        if kind == "cluster":
            if len(step) != 2 or not isinstance(step[1], int):
                return None
            cid = step[1]
            if cid < 0 or cid >= len(parsed_clusters) or cid in available_clusters:
                return None
            in_refs = parsed_clusters[cid]["cspec"]["input_refs"]
            if not isinstance(in_refs, list) or not all(
                _validate_outer_ref(r, expected_num_inputs, available_clusters, cluster_total_outputs, available_ops)
                for r in in_refs
            ):
                return None
            available_clusters.add(cid)
            resolved_steps.append(("cluster", cid, None))
        elif kind == "op":
            if len(step) != 3 or not isinstance(step[2], list):
                return None
            op_fn = _SAFE_OUTER_NAME_TO_OP.get(str(step[1]))
            if op_fn is None:
                return None
            if not all(
                _validate_outer_ref(r, expected_num_inputs, available_clusters, cluster_total_outputs, available_ops)
                for r in step[2]
            ):
                return None
            resolved_steps.append(("op", op_fn, step[2]))
            if not available_clusters:
                pre_cluster_ops.append((op_fn, step[2]))
            for arg_r in step[2]:
                _collect_in_indices(arg_r, pre_cluster_in_idxs)
            available_ops += 1
            has_outer_ops = True
        else:
            return None

    output_ref = manifest.get("output_ref")
    if len(available_clusters) != len(parsed_clusters) or not _validate_outer_ref(
        output_ref, expected_num_inputs, available_clusters, cluster_total_outputs, available_ops
    ):
        return None

    # Replay pre-cluster safe outer view ops on `example_inputs` (FakeTensor) so
    # `add_prebuilt_recipe` always receives exact `cluster_example_inputs` and
    # keeps C++ `m_runtime_sig` active even when view ops (e.g. `as_strided` /
    # `batch_as_strided`) precede the cluster.
    pre_op_sim: list[Any] | None = None
    pre_outer_guards: list[tuple[int, bool, Any]] = []
    if example_inputs is not None and pre_cluster_ops:
        pre_op_sim = _replay_pre_cluster_ops(example_inputs, pre_cluster_ops)
        if pre_op_sim is None:
            return None
    if example_inputs is not None and pre_cluster_in_idxs:
        for idx in sorted(pre_cluster_in_idxs):
            if idx < 0 or idx >= len(example_inputs):
                return None
            val = example_inputs[idx]
            if isinstance(val, torch.Tensor):
                pre_outer_guards.append((
                    idx,
                    True,
                    (tuple(int(d) for d in val.shape), tuple(int(s) for s in val.stride()), val.dtype, _norm_guard_device(val.device), int(val.storage_offset())),
                ))
            else:
                pre_outer_guards.append((idx, False, val))

    built_clusters: list[tuple[PrebuiltHabanaGraphModule, list[Any], int]] = []
    for pinfo in parsed_clusters:
        cspec = pinfo["cspec"]
        in_refs = cspec["input_refs"]
        cluster_example_inputs = None
        if example_inputs is not None:
            try:
                cluster_example_inputs = tuple(
                    _resolve_ref(r, example_inputs, [], pre_op_sim or []) for r in in_refs
                )
            except Exception:
                return None

        recipe_id = add_prebuilt_recipe(
            recipe_hash=int(cspec["recipe_hash"]),
            parent_graph_name=str(cspec["name"]),
            expected_num_inputs=int(cspec["num_inputs"]),
            expected_storage_offsets_key=int(cspec["storage_offsets_key"]),
            expected_perm_hash=int(cspec["perm_hash"]),
            outputs_order=pinfo["outputs_order"],
            input_view_base_sizes=pinfo["input_view_base_sizes"],
            h2d_scales_idx_names=pinfo["h2d_scales"],
            adjacent_cast_fp8_indices=pinfo["adj_fp8"],
            example_inputs=cluster_example_inputs,
        )
        if recipe_id is None:
            return None

        mod = PrebuiltHabanaGraphModule(
            recipe_id=recipe_id,
            name=str(cspec["name"]),
            outputs_metadata=pinfo["parsed_meta"],
            in_to_out_dups=pinfo["in_to_out_dups"],
        )
        built_clusters.append((mod, in_refs, pinfo["total_outputs"]))
    fallback_lock = threading.Lock()
    fallback_fn_holder: list[Any] = [None]

    def _run_fallback(call_args_list: list[Any]):
        with fallback_lock:
            if fallback_fn_holder[0] is None:
                if fallback_compile_fn is None:
                    raise PrebuiltGuardMismatchError("No fallback compiler available")
                with _LOCK:
                    _STATS["fallbacks"] += 1
                fallback_fn_holder[0] = fallback_compile_fn(call_args_list)
            fn = fallback_fn_holder[0]
        return fn(call_args_list)

    # Fast specialization for single-cluster direct-input HPU regions without outer ops.
    if len(built_clusters) == 1 and not has_outer_ops:
        mod0, in_refs0, total_out0 = built_clusters[0]
        if all(isinstance(r, list) and len(r) == 2 and r[0] == "in" for r in in_refs0):
            in_idxs = tuple(int(r[1]) for r in in_refs0)
            direct_identity = in_idxs == tuple(range(expected_num_inputs))

            is_flat_tuple_from_c0 = (
                isinstance(output_ref, list)
                and output_ref[0] == "T"
                and len(output_ref[1]) == 1
                and output_ref[1][0] == ["co", 0, None]
            )
            is_direct_c0 = output_ref == ["co", 0, None]
            is_unpack_c0 = (
                isinstance(output_ref, list)
                and output_ref[0] in ("T", "L")
                and total_out0 >= 2
                and len(output_ref[1]) == total_out0
                and all(
                    isinstance(x, list) and len(x) == 3 and x[0] == "co" and x[1] == 0 and x[2] == i
                    for i, x in enumerate(output_ref[1])
                )
            )
            if is_direct_c0 or is_flat_tuple_from_c0 or is_unpack_c0:
                out_is_list = isinstance(output_ref, list) and output_ref[0] == "L"
                wrap_single = is_flat_tuple_from_c0
                call_tuple0 = mod0.call_tuple

                if direct_identity:
                    def _single_boxed(args: list):
                        fn = fallback_fn_holder[0]
                        if fn is not None:
                            return fn(args)
                        call_args = tuple(args)
                        args.clear()
                        try:
                            res = call_tuple0(call_args)
                        except PrebuiltGuardMismatchError:
                            return _run_fallback(list(call_args))
                        if wrap_single:
                            return (res,)
                        if out_is_list:
                            return list(res) if type(res) is tuple else [res]
                        return res
                else:
                    if not in_idxs:
                        _extract = lambda seq: ()
                    elif len(in_idxs) == 1:
                        _i0 = in_idxs[0]
                        _extract = lambda seq, _i0=_i0: (seq[_i0],)
                    else:
                        _extract = operator.itemgetter(*in_idxs)

                    def _single_boxed(args: list):
                        fn = fallback_fn_holder[0]
                        if fn is not None:
                            return fn(args)
                        outer_copy = list(args)
                        args.clear()
                        if len(outer_copy) != expected_num_inputs:
                            return _run_fallback(outer_copy)
                        call_args = _extract(outer_copy)
                        try:
                            res = call_tuple0(call_args)
                        except PrebuiltGuardMismatchError:
                            return _run_fallback(outer_copy)
                        if wrap_single:
                            return (res,)
                        if out_is_list:
                            return list(res) if type(res) is tuple else [res]
                        return res

                _single_boxed._boxed_call = True
                return _single_boxed

    # Precompile fast C-level itemgetter extractors for cluster input tuples in _multi_boxed
    # to avoid calling recursive Python _resolve_ref() hundreds of times per forward step.
    compiled_steps: list[tuple[str, Any, Any, Any]] = []
    for kind, target, arg_refs in resolved_steps:
        if kind == "cluster":
            mod, in_refs, _ = built_clusters[target]
            if all(isinstance(r, list) and len(r) == 2 and r[0] == "in" for r in in_refs):
                idxs = tuple(int(r[1]) for r in in_refs)
                if not idxs:
                    ext = ("in", lambda seq: ())
                elif len(idxs) == 1:
                    _i0 = idxs[0]
                    ext = ("in", lambda seq, _i0=_i0: (seq[_i0],))
                else:
                    ext = ("in", operator.itemgetter(*idxs))
            elif all(
                isinstance(r, list)
                and (
                    (len(r) == 2 and r[0] == "in")
                    or (len(r) == 3 and r[0] == "op" and r[2] is None)
                )
                for r in in_refs
            ):
                flat_idxs = tuple(
                    int(r[1]) if r[0] == "in" else (expected_num_inputs + int(r[1]))
                    for r in in_refs
                )
                if not flat_idxs:
                    ext = ("env", lambda seq: ())
                elif len(flat_idxs) == 1:
                    _i0 = flat_idxs[0]
                    ext = ("env", lambda seq, _i0=_i0: (seq[_i0],))
                else:
                    ext = ("env", operator.itemgetter(*flat_idxs))
            else:
                ext = ("generic", in_refs)
            compiled_steps.append(("cluster", target, mod.call_tuple, ext))
        else:
            compiled_steps.append(("op", target, arg_refs, None))

    def _multi_boxed(args: list):
        fn = fallback_fn_holder[0]
        if fn is not None:
            return fn(args)
        outer_inputs = list(args)
        args.clear()
        if len(outer_inputs) != expected_num_inputs:
            return _run_fallback(outer_inputs)
        if pre_outer_guards:
            for g_idx, is_tensor, expected in pre_outer_guards:
                val = outer_inputs[g_idx]
                if is_tensor:
                    if (
                        not isinstance(val, torch.Tensor)
                        or (val.shape, val.stride(), val.dtype, _norm_guard_device(val.device), val.storage_offset()) != expected
                    ):
                        return _run_fallback(outer_inputs)
                elif val != expected:
                    return _run_fallback(outer_inputs)
        cluster_outputs: list[Any] = [None] * len(built_clusters)
        op_outputs: list[Any] = []
        clusters_launched = 0
        for kind, target, payload, ext in compiled_steps:
            if kind == "cluster":
                ext_kind, ext_fn = ext
                if ext_kind == "in":
                    c_args = ext_fn(outer_inputs)
                elif ext_kind == "env":
                    c_args = ext_fn(outer_inputs + op_outputs)
                else:
                    c_args = tuple(
                        _resolve_ref(r, outer_inputs, cluster_outputs, op_outputs) for r in ext_fn
                    )
                try:
                    cluster_outputs[target] = payload(c_args)
                except PrebuiltGuardMismatchError:
                    if clusters_launched == 0 and fallback_compile_fn is not None:
                        return _run_fallback(outer_inputs)
                    raise
                clusters_launched += 1
            else:
                o_args = tuple(
                    _resolve_ref(r, outer_inputs, cluster_outputs, op_outputs) for r in payload
                )
                op_outputs.append(target(*o_args))
        return _resolve_ref(output_ref, outer_inputs, cluster_outputs, op_outputs)

    _multi_boxed._boxed_call = True
    return _multi_boxed


def try_lookup_fx_frontend_cache(
    graph_module: torch.fx.GraphModule,
    example_inputs: list[Any],
    is_training: bool,
    is_backward: bool,
    fallback_compile_fn=None,
):
    """Attempt to resolve ``(graph_module, example_inputs)`` from memory or disk frontend cache.

    Returns ``(callable_or_None, cache_ctx_or_None)``. When ``callable`` is None
    and ``cache_ctx`` is non-None, pass ``cache_ctx`` to ``attach_fx_frontend_cache_saver``
    after ``optimize_post_partitioner`` completes.
    """
    if not _is_frontend_cache_enabled(is_training, is_backward):
        return None, None

    dir_and_fp = _get_cache_dir_and_env_fp()
    if dir_and_fp is None:
        return None, None
    fx_dir, env_fp = dir_and_fp

    fx_key = compute_fx_graph_key(graph_module, example_inputs, is_training, is_backward)
    if fx_key is None:
        return None, None

    mem_key = (env_fp, fx_key)
    with _LOCK:
        manifest = _MEM_CACHE.get(mem_key)
    source = "mem" if manifest is not None else None

    if manifest is None and fx_dir is not None:
        path = os.path.join(fx_dir, env_fp, f"{fx_key}.hfx")
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    manifest = json.load(fh)
                if isinstance(manifest, dict) and manifest.get("env_fp") == env_fp:
                    source = "disk"
                else:
                    manifest = None
            except Exception:
                manifest = None

    if manifest is not None:
        try:
            fn = _build_callable_from_manifest(
                manifest,
                len(example_inputs),
                fallback_compile_fn=fallback_compile_fn,
                example_inputs=example_inputs,
            )
        except Exception:
            fn = None
        if fn is not None:
            with _LOCK:
                if source == "mem":
                    _STATS["mem_hits"] += 1
                else:
                    _STATS["disk_hits"] += 1
                    _MEM_CACHE[mem_key] = manifest
            if _cache_log_enabled():
                logger.warn("FX frontend cache %s hit: key=%s", source, fx_key[:12])
            return fn, None
        with _LOCK:
            _STATS["fallbacks"] += 1
            _MEM_CACHE.pop(mem_key, None)

    with _LOCK:
        _STATS["misses"] += 1
    return None, (fx_dir, env_fp, fx_key, len(example_inputs))


def _encode_outer_ref(val: Any, node_env: dict[torch.fx.Node, Any]) -> Any:
    if isinstance(val, torch.fx.Node):
        if val not in node_env:
            raise ValueError(f"Unmapped node in outer graph: {val}")
        return node_env[val]
    if val is None:
        return None
    if isinstance(val, (bool, int, float, str)):
        return ["lit", val]
    if isinstance(val, tuple):
        return ["T", [_encode_outer_ref(x, node_env) for x in val]]
    if isinstance(val, list):
        return ["L", [_encode_outer_ref(x, node_env) for x in val]]
    raise ValueError(f"Unsupported outer output value: {type(val)}")


def _extract_outer_plan(
    graph_module: torch.fx.GraphModule, expected_num_inputs: int
) -> tuple[list[tuple[HabanaGraphModule, list[Any]]], list[Any], Any] | None:
    """Extract a cluster + pure-view-op DAG plan from post-partitioner ``graph_module``, or None if unsupported."""
    try:
        node_env: dict[torch.fx.Node, Any] = {}
        placeholders = [n for n in graph_module.graph.nodes if n.op == "placeholder"]
        boxed_list_node: torch.fx.Node | None = None

        if len(placeholders) == 1 and placeholders[0].name == "input_list" and placeholders[0].type is list:
            boxed_list_node = placeholders[0]
        elif len(placeholders) == expected_num_inputs:
            for i, p in enumerate(placeholders):
                node_env[p] = ["in", i]
        else:
            return None

        clusters: list[tuple[HabanaGraphModule, list[Any]]] = []
        steps: list[Any] = []
        op_count = 0
        output_ref: Any = None

        for node in graph_module.graph.nodes:
            if node.op == "placeholder":
                continue
            if node.op == "call_function":
                if (
                    boxed_list_node is not None
                    and node.target is operator.getitem
                    and len(node.args) == 2
                    and node.args[0] is boxed_list_node
                    and isinstance(node.args[1], int)
                    and not node.kwargs
                ):
                    node_env[node] = ["in", int(node.args[1])]
                    continue
                if (
                    boxed_list_node is not None
                    and len(node.args) == 1
                    and node.args[0] is boxed_list_node
                    and not node.kwargs
                    and not node.users
                    and callable(node.target)
                    and getattr(node.target, "__name__", "") == "<lambda>"
                ):
                    # Skip pass_make_boxed_graph's `lambda x: x.clear()` node.
                    continue
                if (
                    node.target is operator.getitem
                    and len(node.args) == 2
                    and isinstance(node.args[0], torch.fx.Node)
                    and node.args[0] in node_env
                    and node_env[node.args[0]][0] in ("co", "op")
                    and node_env[node.args[0]][2] is None
                    and isinstance(node.args[1], int)
                    and not node.kwargs
                ):
                    base_ref = node_env[node.args[0]]
                    node_env[node] = [base_ref[0], base_ref[1], int(node.args[1])]
                    continue
                op_name = _SAFE_OUTER_OP_TO_NAME.get(node.target)
                if op_name is not None and not node.kwargs:
                    arg_refs = [_encode_outer_ref(a, node_env) for a in node.args]
                    steps.append(["op", op_name, arg_refs])
                    node_env[node] = ["op", op_count, None]
                    op_count += 1
                    continue
                return None
            if node.op == "call_module":
                if node.kwargs:
                    return None
                submod = graph_module.get_submodule(node.target)
                if not isinstance(submod, HabanaGraphModule):
                    return None
                # force_static_compile is a no-op when the cluster is already static with no symbolic placeholders.
                if (
                    submod._dynamic
                    or submod._has_randoms
                    or (submod._force_static_compile and bool(submod._pholder_symbolic_dict))
                    or submod._const_input_indexes
                    or not submod._use_fast_launch
                ):
                    return None
                in_refs = [_encode_outer_ref(a, node_env) for a in node.args]
                cid = len(clusters)
                clusters.append((submod, in_refs))
                steps.append(["cluster", cid])
                node_env[node] = ["co", cid, None]
                continue
            if node.op == "output":
                if len(node.args) != 1:
                    return None
                output_ref = _encode_outer_ref(node.args[0], node_env)
                continue
            return None

        if len(clusters) != 1 or output_ref is None:
            return None
        return clusters, steps, output_ref
    except Exception:
        return None


def _write_json_atomic(target_path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    tmp_path = f"{target_path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass


def _write_manifest_atomic(fx_dir: str, env_fp: str, fx_key: str, manifest: dict[str, Any]) -> None:
    _write_json_atomic(os.path.join(fx_dir, env_fp, f"{fx_key}.hfx"), manifest)


def attach_fx_frontend_cache_saver(
    graph_module: torch.fx.GraphModule,
    cache_ctx: tuple[str | None, str, str, int] | None,
) -> None:
    """Attach one-shot callbacks on fused clusters to persist manifest after first compilation."""
    if cache_ctx is None:
        return
    fx_dir, env_fp, fx_key, expected_num_inputs = cache_ctx
    plan = _extract_outer_plan(graph_module, expected_num_inputs)
    if plan is None:
        return
    clusters, steps, output_ref = plan

    pending = {id(submod) for submod, _ in clusters}
    state_lock = threading.Lock()
    saved = False

    def _on_cluster_first_launch(submod: HabanaGraphModule) -> None:
        nonlocal saved
        with state_lock:
            pending.discard(id(submod))
            if pending or saved:
                return
            saved = True

        from ._recipe_compiler_C import flush_recipe_disk_cache, get_recipe_metadata

        clusters_manifest: list[dict[str, Any]] = []
        for cmod, in_refs in clusters:
            rid = cmod._recipe_id
            if rid is None:
                return
            meta = get_recipe_metadata(rid)
            if not meta:
                return
            out_meta_ser = [
                [list(sz), str(dt), list(st) if st is not None else None]
                for sz, dt, st in cmod._outputs_metadata
            ]
            outputs_order = [int(x) for x in meta["outputs_order"]]
            if len(outputs_order) != len(out_meta_ser):
                return
            dups = (
                {str(k): int(v) for k, v in cmod._in_to_out_dups.items()}
                if cmod._in_to_out_dups is not None
                else None
            )
            clusters_manifest.append({
                "name": cmod._name,
                "input_refs": in_refs,
                "outputs_metadata": out_meta_ser,
                "in_to_out_dups": dups,
                "recipe_hash": int(meta["recipe_hash"]),
                "num_inputs": int(meta["num_inputs"]),
                "storage_offsets_key": int(meta["storage_offsets_key"]),
                "perm_hash": int(meta["perm_hash"]),
                "outputs_order": outputs_order,
                "input_view_base_sizes": [
                    [int(idx), [int(d) for d in sizes]]
                    for idx, sizes in meta["input_view_base_sizes"]
                ],
                "h2d_scales_idx_names": [
                    [[int(i) for i in idxs], str(op_name)]
                    for idxs, op_name in meta["h2d_scales_idx_names"]
                ],
                "adjacent_cast_fp8_indices": [
                    [int(a), int(b)] for a, b in meta["adjacent_cast_fp8_indices"]
                ],
            })

        manifest = {
            "schema": FRONTEND_CACHE_SCHEMA_VERSION,
            "env_fp": env_fp,
            "num_outer_inputs": expected_num_inputs,
            "clusters": clusters_manifest,
            "steps": steps,
            "output_ref": output_ref,
        }
        with _LOCK:
            _MEM_CACHE[(env_fp, fx_key)] = manifest
            _STATS["stores"] += 1
        if fx_dir is not None:
            flush_recipe_disk_cache()
            _write_manifest_atomic(fx_dir, env_fp, fx_key, manifest)
        if _cache_log_enabled():
            logger.warn("FX frontend cache stored: key=%s clusters=%d", fx_key[:12], len(clusters_manifest))

    for submod, _ in clusters:
        submod._first_launch_cb = _on_cluster_first_launch


def _compute_cluster_ir_digest(submod: HabanaGraphModule) -> str | None:
    """Compute a sound digest of the cluster JIT IR + exact FX get_attr constant bytes."""
    cached = getattr(submod, "_jit_ir_digest", None)
    if cached is not None:
        return cached or None
    try:
        jit_str = submod._jit_ir.str(print_source_info=False)
        # jit_fork's Graph::toString() elides large tensor constants as "<Tensor>",
        # tensor lists as "[<Tensors>]", and nested graphs as "<Graph>".
        if "<Tensor>" in jit_str or "[<Tensors>]" in jit_str or "<Graph>" in jit_str:
            submod._jit_ir_digest = ""
            return None
        fx_mod = getattr(submod, "_fx_module", None)
        const_digests: list[Any] = []
        if fx_mod is not None:
            for node in fx_mod.graph.nodes:
                if node.op == "get_attr":
                    const_digests.append(_encode_target(node.target, "get_attr", fx_mod))
        payload = json.dumps(
            {"jit": jit_str, "consts": const_digests}, separators=(",", ":")
        ).encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=16).hexdigest()
        submod._jit_ir_digest = digest
        return digest
    except Exception:
        submod._jit_ir_digest = ""
        return None


def _compute_cluster_runtime_key(
    submod: HabanaGraphModule,
    inputs: tuple[Any, ...],
    outputs: list[torch.Tensor],
    is_reusable: tuple[bool, ...],
) -> str | None:
    """Compute canonical key for a concrete static-compiled bucket."""
    try:
        jit_digest = _compute_cluster_ir_digest(submod)
        if jit_digest is None:
            return None

        seen_hpu_storages: set[int] = set()
        inputs_sig: list[Any] = []
        for inp in inputs:
            if isinstance(inp, torch.Tensor):
                storage_nbytes: int | None = None
                if inp.device.type == "hpu":
                    st = inp.untyped_storage()
                    ptr = st.data_ptr()
                    if ptr != 0:
                        if ptr in seen_hpu_storages:
                            return None
                        seen_hpu_storages.add(ptr)
                    if inp.storage_offset() != 0 or not inp.is_contiguous():
                        storage_nbytes = int(st.nbytes())
                inputs_sig.append([
                    "T",
                    list(inp.shape),
                    list(inp.stride()),
                    str(inp.dtype),
                    inp.device.type,
                    inp.device.index,
                    int(inp.storage_offset()),
                    bool(inp.requires_grad),
                    storage_nbytes,
                ])
            elif inp is None or isinstance(inp, (bool, int, float, str)):
                inputs_sig.append([type(inp).__name__, inp])
            else:
                return None

        outputs_sig = [
            [list(o.shape), str(o.dtype), list(o.stride())]
            for o in outputs
        ]
        payload = json.dumps(
            {
                "j": jit_digest,
                "inf": bool(submod._inference),
                "r": list(is_reusable),
                "i": inputs_sig,
                "o": outputs_sig,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.blake2b(payload, digest_size=16).hexdigest()
    except Exception:
        return None


def capture_cluster_recipe_metadata(rid: int) -> None:
    """Eagerly snapshot metadata for a pending cluster rid and freeze C++ metadata collection."""
    with _CAPTURE_LOCK:
        with _LOCK:
            if rid not in _PENDING_CLUSTER_SAVE_RIDS or rid in _CAPTURED_CLUSTER_META:
                return
        try:
            from ._recipe_compiler_C import get_recipe_metadata

            meta = get_recipe_metadata(rid)
        except Exception:
            meta = None
        with _LOCK:
            if rid in _PENDING_CLUSTER_SAVE_RIDS:
                _CAPTURED_CLUSTER_META[rid] = meta if meta else None
    maybe_flush_cluster_recipe_cache()


def flush_fx_frontend_cache() -> None:
    """Flush Synapse DiskCache and atomically persist all pending cluster (.hrc) manifests."""
    global _LAST_CLUSTER_FLUSH_TS
    with _CAPTURE_LOCK:
        with _LOCK:
            if not _PENDING_CLUSTER_SAVES:
                return
            pending = list(_PENDING_CLUSTER_SAVES)
            _PENDING_CLUSTER_SAVES.clear()
            _PENDING_CLUSTER_SAVE_RIDS.clear()
            captured_meta = dict(_CAPTURED_CLUSTER_META)
            _CAPTURED_CLUSTER_META.clear()
            _LAST_CLUSTER_FLUSH_TS = time.monotonic()

        try:
            from ._recipe_compiler_C import flush_recipe_disk_cache, get_recipe_metadata

            flush_recipe_disk_cache()
        except Exception:
            return

        stored = 0
        for rid, expected_num_outputs, name, fx_dir, env_fp, cluster_key in pending:
            try:
                if rid in captured_meta:
                    meta = captured_meta[rid]
                else:
                    meta = get_recipe_metadata(rid)
                if not meta:
                    continue
                outputs_order = [int(x) for x in meta["outputs_order"]]
                if len(outputs_order) != expected_num_outputs:
                    continue
                entry = {
                    "schema": FRONTEND_CACHE_SCHEMA_VERSION,
                    "env_fp": env_fp,
                    "name": name,
                    "recipe_hash": int(meta["recipe_hash"]),
                    "num_inputs": int(meta["num_inputs"]),
                    "storage_offsets_key": int(meta["storage_offsets_key"]),
                    "perm_hash": int(meta["perm_hash"]),
                    "outputs_order": outputs_order,
                    "input_view_base_sizes": [
                        [int(idx), [int(d) for d in sizes]]
                        for idx, sizes in meta["input_view_base_sizes"]
                    ],
                    "h2d_scales_idx_names": [
                        [[int(i) for i in idxs], str(op_name)]
                        for idxs, op_name in meta["h2d_scales_idx_names"]
                    ],
                    "adjacent_cast_fp8_indices": [
                        [int(a), int(b)] for a, b in meta["adjacent_cast_fp8_indices"]
                    ],
                }
                with _LOCK:
                    _CLUSTER_MEM_CACHE[(env_fp, cluster_key)] = entry
                    _STATS["cluster_stores"] += 1
                if fx_dir is not None:
                    _write_json_atomic(
                        os.path.join(fx_dir, env_fp, "hrc", f"{cluster_key}.hrc"),
                        entry,
                    )
                stored += 1
            except Exception:
                continue
        if stored and _cache_log_enabled():
            logger.warn("FX cluster recipe cache flushed %d manifests", stored)


def _atexit_flush_caches() -> None:
    flush_fx_frontend_cache()
    try:
        from ._recipe_compiler_C import flush_recipe_disk_cache

        flush_recipe_disk_cache()
    except Exception:
        pass


def maybe_flush_cluster_recipe_cache() -> None:
    """Opportunistically flush pending cluster manifests without stalling hot compilation."""
    with _LOCK:
        n = len(_PENDING_CLUSTER_SAVES)
        if n == 0:
            return
        should_flush = (
            n >= _CLUSTER_FLUSH_BATCH_SIZE
            or (time.monotonic() - _LAST_CLUSTER_FLUSH_TS) >= _CLUSTER_FLUSH_INTERVAL_S
        )
    if should_flush:
        flush_fx_frontend_cache()


def try_lookup_cluster_recipe_cache(
    submod: HabanaGraphModule,
    inputs: tuple[Any, ...],
    outputs: list[torch.Tensor],
    is_reusable: tuple[bool, ...],
) -> tuple[int | None, tuple[str | None, str, str, int] | None]:
    """Look up a concrete static-compiled HabanaGraphModule bucket in the persistent cluster cache."""
    maybe_flush_cluster_recipe_cache()

    if submod._dynamic or submod._has_randoms or submod._const_input_indexes:
        return None, None
    if not outputs:
        return None, None
    if not _is_frontend_cache_enabled(not submod._inference, False):
        return None, None

    dir_and_fp = _get_cache_dir_and_env_fp()
    if dir_and_fp is None:
        return None, None
    fx_dir, env_fp = dir_and_fp

    cluster_key = _compute_cluster_runtime_key(submod, inputs, outputs, is_reusable)
    if cluster_key is None:
        return None, None

    mem_key = (env_fp, cluster_key)
    with _LOCK:
        entry = _CLUSTER_MEM_CACHE.get(mem_key)
    source = "mem" if entry is not None else None

    if entry is None and fx_dir is not None:
        path = os.path.join(fx_dir, env_fp, "hrc", f"{cluster_key}.hrc")
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    entry = json.load(fh)
                if (
                    isinstance(entry, dict)
                    and entry.get("schema") == FRONTEND_CACHE_SCHEMA_VERSION
                    and entry.get("env_fp") == env_fp
                ):
                    source = "disk"
                else:
                    entry = None
            except Exception:
                entry = None

    if entry is not None:
        try:
            outputs_order = [int(x) for x in entry["outputs_order"]]
            if len(outputs_order) == len(outputs):
                from ._recipe_compiler_C import add_prebuilt_recipe

                rid = add_prebuilt_recipe(
                    recipe_hash=int(entry["recipe_hash"]),
                    parent_graph_name=str(entry["name"]),
                    expected_num_inputs=int(entry["num_inputs"]),
                    expected_storage_offsets_key=int(entry["storage_offsets_key"]),
                    expected_perm_hash=int(entry["perm_hash"]),
                    outputs_order=outputs_order,
                    input_view_base_sizes=[
                        (int(idx), [int(d) for d in sizes])
                        for idx, sizes in entry.get("input_view_base_sizes", [])
                    ],
                    h2d_scales_idx_names=[
                        (list(idxs), str(op_name))
                        for idxs, op_name in entry.get("h2d_scales_idx_names", [])
                    ],
                    adjacent_cast_fp8_indices=[
                        (int(a), int(b))
                        for a, b in entry.get("adjacent_cast_fp8_indices", [])
                    ],
                    example_inputs=inputs,
                    example_outputs=outputs,
                )
                if rid is not None:
                    with _LOCK:
                        if source == "mem":
                            _STATS["cluster_mem_hits"] += 1
                        else:
                            _STATS["cluster_disk_hits"] += 1
                            _CLUSTER_MEM_CACHE[mem_key] = entry
                    return rid, (fx_dir, env_fp, cluster_key, len(outputs))
        except Exception:
            pass
        with _LOCK:
            _STATS["cluster_fallbacks"] += 1
            _CLUSTER_MEM_CACHE.pop(mem_key, None)

    with _LOCK:
        _STATS["cluster_misses"] += 1
    return None, (fx_dir, env_fp, cluster_key, len(outputs))


def schedule_cluster_recipe_cache_save(
    rid: int,
    name: str,
    cluster_ctx: tuple[str | None, str, str, int] | None,
) -> None:
    """Queue a newly compiled cluster recipe for batched disk persistence."""
    global _LAST_CLUSTER_FLUSH_TS, _ATEXIT_REGISTERED
    if cluster_ctx is None:
        return
    fx_dir, env_fp, cluster_key, expected_num_outputs = cluster_ctx
    with _LOCK:
        if not _PENDING_CLUSTER_SAVES:
            _LAST_CLUSTER_FLUSH_TS = time.monotonic()
        _PENDING_CLUSTER_SAVES.append(
            (rid, expected_num_outputs, name, fx_dir, env_fp, cluster_key)
        )
        _PENDING_CLUSTER_SAVE_RIDS.add(rid)
        if not _ATEXIT_REGISTERED:
            atexit.register(_atexit_flush_caches)
            _ATEXIT_REGISTERED = True


def record_cluster_recipe_fallback(
    cluster_ctx: tuple[str | None, str, str, int] | None,
) -> None:
    with _LOCK:
        _STATS["cluster_fallbacks"] += 1
        if cluster_ctx is not None:
            _, env_fp, cluster_key, _ = cluster_ctx
            _CLUSTER_MEM_CACHE.pop((env_fp, cluster_key), None)
