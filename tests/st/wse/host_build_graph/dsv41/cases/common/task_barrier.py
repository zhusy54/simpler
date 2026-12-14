# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check actual DSv4.1 producer and consumer boundaries in native WSE recordings."""

import json
import os
from collections import defaultdict
from pathlib import Path

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files

from ...common.deployment import balanced_expert_placement


def _groups(path, *, entry=None):
    folders = [
        file.parent
        for file in dispatch_files(path, "dispatch_identity.json")
        if entry is None or json.loads(file.read_bytes())["callable_digest"] == entry.digest.hex()
    ]
    assert folders, f"no matching dispatches at {path}"
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, _ = associate(rows, issues)
    assert not issues and kernels, (path, issues)
    assert len({header["owner_instance_id"] for header in headers.values()}) == 1
    groups = defaultdict(list)
    for begin, end in kernels.values():
        groups[begin["run_id"], begin["task_slot"]].append((begin, end))
    return groups


def _members(devices, cores):
    return {(device, core, pe) for device in devices for core in cores for pe in range(4)}


def _covers(group, expected):
    return {endpoint(begin) for begin, _ in group} == expected and {
        (begin["group_size"], begin["group_index"]) for begin, _ in group
    } == {(4, child) for child in range(4)}


def _bounds(records):
    return min(start["monotonic_ns"] for start, _ in records), max(end["monotonic_ns"] for _, end in records)


def _ordered(stages):
    previous = None
    for name, (begin, end) in stages:
        if previous is not None:
            assert previous[1] <= begin, f"{name} began before all {previous[0]} PEs returned"
        previous = name, end


def _stage(path, expected, *, terminal=False):
    groups = _groups(path)
    candidates = [groups[max(groups)]] if terminal else groups.values()
    assert any(_covers(group, expected) for group in candidates), f"incomplete producer or consumer at {path}"
    return path.name, _bounds([pair for group in groups.values() for pair in group])


def check_compressor(path, entry, devices, members, *, batches, collect):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return
    expected = {(devices[r % 4], r // 4, pe) for r in members for pe in range(4)}
    groups = _groups(path, entry=entry)
    runs = defaultdict(list)
    # The L3 ring allocates monotonic slots within each run. Execution order
    # comes from the paired kernel events, independent of slot allocation.
    for (run, slot), group in sorted(groups.items()):
        assert _covers(group, expected) and len(group) == len(expected), (run, slot)
        runs[run].append(((run, slot), _bounds(group)))
    assert len(runs) == batches
    for phases in runs.values():
        assert len(phases) == (4 if collect else 3)
    _ordered([stage for phases in runs.values() for stage in phases])


def check_projection(path, devices, *, prepare_key=False):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return
    phases = [
        ("project_rotate_sum_index_qw.publish_weights", 20),
        ("project_rotate_sum_index_qw.query_and_weight_reduce", 18),
        ("prepare_c2_index.scan_and_project_key" if prepare_key else "quantize_scan_query", 30),
    ]
    if prepare_key:
        phases.extend([("prepare_c2_index.reduce", 2), ("prepare_c2_index.gather_encode", 2)])
    _ordered(_stage(path / name, _members(devices, range(cores))) for name, cores in phases)


def check_cache_writeback(path, devices, batches, *, compressed):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return
    stages = []
    if compressed:
        stages.append(_stage(path / "compressor", _members(devices, range(20))))
    for batch in range(batches):
        root = path / f"batch_{batch}"
        check_projection(root / "prepare", devices, prepare_key=True)
        for name in ("prepare", "read_latest"):
            stages.append(_stage(root / name, _members(devices, range(30))))
    _ordered(stages)


def check_layer(binding, layer, *, combine=False):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1" or not binding.capture_prefix:
        return
    devices = binding.device_ids
    full = _members(devices, range(30))
    dense = _members(devices, range(20))
    attention = _members(devices, [core for core in range(30) if core % 3 != 2])

    def stage(name, members):
        return _stage(Path(f"{binding.capture_prefix}-{name}"), members, terminal=name in ("ffn", "combine"))

    if layer == 2:
        check_projection(Path(binding.capture_prefix + "-index"), devices, prepare_key=True)
        _ordered(
            [
                stage("compressor", dense),
                stage("index", full),
                stage("index_to_scan", full),
                stage("retrieval", full),
                stage("selection_to_attention", attention),
                stage("attention", attention),
            ]
        )
    if layer == 20:
        _ordered(
            [
                stage("retrieve", full),
                stage("indexed_attention.selection", attention),
                stage("indexed_attention", attention),
            ]
        )
    if layer == 24:
        check_projection(Path(binding.capture_prefix + "-index_project"), devices)
        _ordered([stage("index_project", full), stage("distribute_scan_inputs", full), stage("reindex", full)])
    if combine:
        experts = balanced_expert_placement(devices)
        owners = {(device, core, pe) for _, core, device in experts[:80] for pe in range(4)}
        _ordered([stage("ffn", full), stage("combine", owners)])
