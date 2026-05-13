# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight JSONL tracing for pipeline-parallel scheduling experiments."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


_TRACE_ENV_RUN_ID = "VLLM_VPP_TRACE_RUN_ID"
_WRITER: "VPPTraceWriter | None" = None
_CONFIG: "VPPTraceConfig | None" = None


@dataclass(frozen=True)
class VPPTraceConfig:
    enabled: bool = False
    output_dir: str = "/tmp/vpp_trace"
    run_id: str | None = None
    include_per_request: bool = True
    include_raw_request_ids: bool = False
    device_forward_events: str = "off"
    flush_every: int = 1024


@dataclass
class _PendingDeviceSpan:
    name: str
    cat: str
    ts_ns: int
    start_event: Any
    end_event: Any
    args: dict[str, Any]
    calibration: bool


def _get_additional_config(vllm_config: Any | None) -> dict[str, Any]:
    if vllm_config is None:
        return {}
    additional_config = getattr(vllm_config, "additional_config", None)
    return additional_config if isinstance(additional_config, dict) else {}


def _generate_run_id() -> str:
    # EngineCore initializes this before workers are created in the common
    # multiprocess path, so workers inherit the same value from the environment.
    run_id = os.environ.get(_TRACE_ENV_RUN_ID)
    if run_id:
        return run_id
    run_id = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    os.environ[_TRACE_ENV_RUN_ID] = run_id
    return run_id


def get_trace_config(vllm_config: Any | None = None) -> VPPTraceConfig:
    global _CONFIG
    if vllm_config is None:
        return _CONFIG or VPPTraceConfig()

    raw_config = _get_additional_config(vllm_config).get("vpp_trace_config", {})
    if not isinstance(raw_config, dict):
        raw_config = {}

    enabled = bool(raw_config.get("enabled", False))
    if not enabled:
        _CONFIG = VPPTraceConfig(enabled=False)
        return _CONFIG

    run_id = raw_config.get("run_id") or _generate_run_id()
    os.environ.setdefault(_TRACE_ENV_RUN_ID, str(run_id))
    raw_config.setdefault("run_id", str(run_id))

    device_forward_events = str(
        raw_config.get("device_forward_events", "off")
    ).lower()
    if device_forward_events not in {"off", "deferred", "sync"}:
        device_forward_events = "off"

    flush_every = int(raw_config.get("flush_every", 1024) or 1024)
    flush_every = max(flush_every, 1)

    _CONFIG = VPPTraceConfig(
        enabled=True,
        output_dir=str(raw_config.get("output_dir", "/tmp/vpp_trace")),
        run_id=str(run_id),
        include_per_request=bool(raw_config.get("include_per_request", True)),
        include_raw_request_ids=bool(
            raw_config.get("include_raw_request_ids", False)
        ),
        device_forward_events=device_forward_events,
        flush_every=flush_every,
    )
    return _CONFIG


def _rank_context() -> dict[str, Any]:
    context: dict[str, Any] = {"pid": os.getpid()}
    env_map = {
        "rank": ("RANK", "LOCAL_RANK"),
        "local_rank": ("LOCAL_RANK",),
        "dp_rank": ("VLLM_DP_RANK",),
    }
    for field, names in env_map.items():
        for name in names:
            value = os.environ.get(name)
            if value is not None:
                try:
                    context[field] = int(value)
                except ValueError:
                    context[field] = value
                break

    try:
        from vllm.distributed.parallel_state import (
            get_dp_group,
            get_pp_group,
            get_tp_group,
        )

        context.setdefault("dp_rank", get_dp_group().rank_in_group)
        context["pp_rank"] = get_pp_group().rank_in_group
        context["tp_rank"] = get_tp_group().rank_in_group
    except Exception:
        pass
    return context


def _sanitize(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize(v) for v in value]
    if isinstance(value, set | frozenset):
        return sorted(_sanitize(v) for v in value)
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {
            "shape": [int(dim) for dim in getattr(value, "shape", [])],
            "dtype": str(getattr(value, "dtype", "")),
        }
    return str(value)


def request_id_for_trace(req_id: str, include_raw: bool = False) -> str:
    if include_raw:
        return req_id
    return hashlib.blake2s(req_id.encode("utf-8"), digest_size=8).hexdigest()


class VPPTraceWriter:
    def __init__(self, config: VPPTraceConfig) -> None:
        self.config = config
        assert config.run_id is not None
        self.trace_dir = os.path.join(config.output_dir, config.run_id)
        os.makedirs(self.trace_dir, exist_ok=True)
        self.path = os.path.join(self.trace_dir, f"trace_pid_{os.getpid()}.jsonl")
        self._file = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()
        self._records_since_flush = 0
        self._pending_device_spans: list[_PendingDeviceSpan] = []
        self.write_instant(
            "process_start",
            "process",
            wall_time_ns=time.time_ns(),
            perf_counter_ns=time.perf_counter_ns(),
            config=config.__dict__,
        )
        atexit.register(self.close)

    def _write_record(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
            self._records_since_flush += 1
            if self._records_since_flush >= self.config.flush_every:
                self._file.flush()
                self._records_since_flush = 0

    def _make_record(
        self,
        event_type: str,
        name: str,
        cat: str,
        ts_ns: int,
        dur_ns: int | None,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        top_level_keys = {
            "rank",
            "local_rank",
            "dp_rank",
            "pp_rank",
            "tp_rank",
            "device_id",
            "trace_batch_id",
            "engine_step",
        }
        args = dict(args)
        record: dict[str, Any] = {
            "type": event_type,
            "name": name,
            "cat": cat,
            "ts_ns": ts_ns,
            "run_id": self.config.run_id,
        }
        record.update(_rank_context())
        if dur_ns is not None:
            record["dur_ns"] = dur_ns
        for key in top_level_keys:
            if key in args:
                record[key] = args.pop(key)
        record["args"] = _sanitize(args)
        return record

    def write_span(
        self,
        name: str,
        cat: str,
        ts_ns: int,
        dur_ns: int,
        **args: Any,
    ) -> None:
        self._write_record(self._make_record("span", name, cat, ts_ns, dur_ns, args))

    def write_instant(self, name: str, cat: str, **args: Any) -> None:
        self._write_record(
            self._make_record(
                "instant",
                name,
                cat,
                time.perf_counter_ns(),
                None,
                args,
            )
        )

    def add_device_span(
        self,
        name: str,
        cat: str,
        ts_ns: int,
        start_event: Any,
        end_event: Any,
        calibration: bool,
        **args: Any,
    ) -> None:
        self._pending_device_spans.append(
            _PendingDeviceSpan(
                name=name,
                cat=cat,
                ts_ns=ts_ns,
                start_event=start_event,
                end_event=end_event,
                args=args,
                calibration=calibration,
            )
        )
        self.drain_device_spans(block=False)

    def drain_device_spans(self, block: bool) -> None:
        if not self._pending_device_spans:
            return
        pending: list[_PendingDeviceSpan] = []
        for span in self._pending_device_spans:
            if not block:
                query = getattr(span.end_event, "query", None)
                if query is None:
                    pending.append(span)
                    continue
                try:
                    if not query():
                        pending.append(span)
                        continue
                except Exception:
                    pending.append(span)
                    continue
            try:
                span.end_event.synchronize()
                elapsed_ms = float(span.start_event.elapsed_time(span.end_event))
            except Exception as exc:
                self.write_instant(
                    "device_event_error",
                    "device",
                    error=str(exc),
                    **span.args,
                )
                continue
            args = dict(span.args)
            args["timing"] = "npu_event"
            args["calibration"] = span.calibration
            self.write_span(
                span.name,
                span.cat,
                span.ts_ns,
                int(elapsed_ms * 1_000_000),
                **args,
            )
        self._pending_device_spans = pending

    def close(self) -> None:
        if self._file.closed:
            return
        self.drain_device_spans(block=True)
        with self._lock:
            self._file.flush()
            self._file.close()


def get_trace_writer(vllm_config: Any | None = None) -> VPPTraceWriter | None:
    global _WRITER
    config = get_trace_config(vllm_config) if vllm_config is not None else _CONFIG
    if config is None or not config.enabled:
        return None
    if _WRITER is None or _WRITER.config != config:
        _WRITER = VPPTraceWriter(config)
    return _WRITER


@contextmanager
def trace_span(name: str, cat: str, **args: Any) -> Iterator[None]:
    writer = get_trace_writer()
    if writer is None:
        yield
        return
    start_ns = time.perf_counter_ns()
    try:
        yield
    finally:
        writer.write_span(name, cat, start_ns, time.perf_counter_ns() - start_ns, **args)


def trace_instant(name: str, cat: str, **args: Any) -> None:
    writer = get_trace_writer()
    if writer is not None:
        writer.write_instant(name, cat, **args)


@contextmanager
def trace_npu_forward(name: str = "model_forward_device", **args: Any) -> Iterator[None]:
    writer = get_trace_writer()
    if writer is None or writer.config.device_forward_events == "off":
        yield
        return

    try:
        import torch

        start_event = torch.npu.Event(enable_timing=True)
        end_event = torch.npu.Event(enable_timing=True)
        start_ns = time.perf_counter_ns()
        start_event.record()
    except Exception:
        yield
        return

    try:
        yield
    finally:
        try:
            end_event.record()
            sync_mode = writer.config.device_forward_events == "sync"
            if sync_mode:
                end_event.synchronize()
                elapsed_ms = float(start_event.elapsed_time(end_event))
                writer.write_span(
                    name,
                    "device",
                    start_ns,
                    int(elapsed_ms * 1_000_000),
                    timing="npu_event",
                    calibration=True,
                    **args,
                )
            else:
                writer.add_device_span(
                    name,
                    "device",
                    start_ns,
                    start_event,
                    end_event,
                    calibration=False,
                    **args,
                )
        except Exception as exc:
            writer.write_instant(
                "device_event_error",
                "device",
                error=str(exc),
                **args,
            )


def flush_trace() -> None:
    writer = get_trace_writer()
    if writer is not None:
        writer.drain_device_spans(block=False)
