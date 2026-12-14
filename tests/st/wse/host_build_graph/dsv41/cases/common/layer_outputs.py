# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Observe original named layer outputs and apply the original layer comparison.

Endpoint enumeration adapts models/dsv41/layers/dispatch.py::observe_outputs.
The comparison is extracted unchanged from the native L0 case's original
application comparison adapter; no device payload is calculated here.
"""

import numpy as np

from ...common.deployment import EXPERT_UP, LI_GROUPS
from .native_validation import read


class ReferencedShards(dict):
    """Logical block views with the reference bound at scene preparation."""

    def __init__(self, shards, reference):
        super().__init__(shards)
        self.reference = reference


def assemble(actual, owners, final_references):
    """Restore the logical block axis without discarding any replicas."""
    if actual.keys() != owners.keys() or not final_references.keys() <= actual.keys():
        raise ValueError("missing or unexpected layer output")
    logical = {}
    for name, values in actual.items():
        blocks = dict(zip(owners[name], values, strict=True))
        if len(blocks) != len(values):
            raise ValueError(f"duplicate logical block for {name}")
        ordered = {owner: blocks[owner] for owner in sorted(blocks)}
        logical[name] = ReferencedShards(ordered, final_references[name]) if name in final_references else ordered
    return logical


def tail_fields(binding, expected):
    """Enumerate actual terminal SRAM views in original logical output order."""
    gate, ffn = binding.stages["gate"], binding.stages["ffn"]
    specs = {}
    for name, value in expected.items():
        dtype = value.dtype.str
        if name == "engram_y":
            endpoints = tuple(binding.outputs[name])
            owners = list(range(80))
            dtype = "bf16"
        elif name == "window":
            endpoints = tuple(binding.outputs["window"])
            owners = sorted(binding.stages["front"].outputs["window"])
        elif name in ("selected", "weights"):
            offset, length = (0, 24) if name == "selected" else (24, 24)
            endpoints = tuple(e.slice(offset, length) for e in gate.fields["selection"][:8])
            owners = list(range(8))
        elif name.startswith("slot"):
            slot = int(name[4])
            root = EXPERT_UP[slot][0]
            suffix = name[6:]
            if suffix == "result":
                endpoints = tuple(ffn.resident_outputs()[name])
                owners = [root]
                dtype = "bf16"
            elif suffix == "count":
                owners = list(EXPERT_UP[slot])
                endpoints = tuple(gate.fields["count"][r] for r in owners)
            elif suffix in ("expert_input_q", "expert_input_s"):
                owners = list(EXPERT_UP[slot])
                endpoints = tuple(gate.fields[suffix.removeprefix("expert_")][r] for r in owners)
            elif suffix == "map":
                owners = [root]
                endpoints = (gate.fields["map"][root],)
            else:
                field, row = suffix.rsplit("_", 1)
                if field not in ("index", "weight"):
                    raise ValueError(f"unknown source routing observation {name}")
                offset = 8 * int(row) + (4 if field == "weight" else 0)
                owners = [root]
                endpoints = (gate.fields["pair"][root].slice(offset, 4),)
        else:
            continue
        if len(owners) != len(endpoints) or len(owners) != len(value):
            raise ValueError(f"source terminal owner count differs for {name}")
        specs[name] = dict(owners=owners, endpoints=endpoints, storage_dtype=dtype)
    return specs


def fields(binding, expected):
    return tail_fields(binding, expected)


def collect(worker, binding, expected, *, specs=None):
    """Read actual owner payloads; retain exact bytes and original owner order."""
    specs = fields(binding, expected) if specs is None else specs
    if set(specs) != set(expected):
        raise ValueError(
            f"source output mapping differs: missing={set(expected) - set(specs)}, extra={set(specs) - set(expected)}"
        )
    actual = {}
    for name, value in expected.items():
        spec = specs[name]
        endpoints = spec["endpoints"]
        if len(endpoints) != len(value) or len(spec["owners"]) != len(endpoints):
            raise ValueError(f"source owner count differs for {name}")
        actual[name] = np.stack(
            [read(worker, endpoint, spec["storage_dtype"], value.shape[1:]) for endpoint in endpoints]
        )
    return actual


def measure_owner(value, ref, *, atol, rtol, max_nrms):
    """Use the original reference dtype for pointwise limits and FP64 for the difference and norms."""
    delta = value.astype("f8") - ref
    norm = float(np.linalg.norm(ref.astype("f8")))
    distance = float(np.linalg.norm(delta))
    bad = int(np.count_nonzero(np.abs(delta) > atol + rtol * np.abs(ref)))
    return dict(
        passed=bool(np.isfinite(delta).all() and not bad and distance <= max_nrms * norm),
        bad=bad,
        nrms=distance / norm if norm else (float("inf") if distance else 0.0),
        max_abs=float(np.max(np.abs(delta), initial=0)),
    )


def measure(name, actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    if name in ("weights", "c2_state") or "_weight_" in name:
        atol, rtol, max_nrms = 1e-5, 1e-4, 0.008
    elif name == "engram_y" or name.endswith("_result"):
        atol, rtol, max_nrms = 0.002, 0.016, 0.008
    else:
        return dict(passed=bool(np.array_equal(actual, expected)), elements=int(expected.size), exact=True)
    owners = [
        dict(owner=owner, **measure_owner(value, ref, atol=atol, rtol=rtol, max_nrms=max_nrms))
        for owner, (value, ref) in enumerate(zip(actual, expected, strict=True))
    ]
    return dict(
        passed=all(owner["passed"] for owner in owners),
        elements=int(expected.size),
        owners=owners,
        atol=atol,
        rtol=rtol,
        max_nrms=max_nrms,
    )


def check(actual, expected):
    if set(actual) != set(expected):
        raise ValueError(
            f"source output names differ: missing={set(expected) - set(actual)}, extra={set(actual) - set(expected)}"
        )
    return {name: measure(name, actual[name], value) for name, value in expected.items()}


def check_c1(application, case, actual, expected, owners, *, provenance=None):
    """Keep both comparisons when one output is also an exact handoff."""
    if case not in application.cases or actual.keys() != expected.keys():
        raise ValueError("C1 source case or output set differs")
    views = assemble(actual, owners, {})
    checks = {name: {} for name in expected}
    for name in application.HANDOFF_EXACT:
        checks[name]["exact"] = measure(name, actual[name], expected[name])

    observations = {}
    errors, _ = application.final_checks["layer_precision"](
        case,
        views,
        observations=observations,
        provenance=provenance,
        exported=expected if provenance is not None else None,
    )
    if errors and not expected.keys() <= observations.keys():
        raise ValueError("native predecessor layer precision omitted outputs")
    for name, tests in checks.items():
        tests["layer_precision"] = observations.pop(name)
        if name in ("split_k", "combined_k"):
            for field in ("unchanged", "replicas", "dequant"):
                key = f"{name}_{field}"
                if key not in observations:
                    raise ValueError(f"native predecessor layer precision omitted {key}")
                tests[key] = observations.pop(key)
    if observations:
        raise ValueError(f"unassigned layer precision checks: {sorted(observations)}")
    results = {
        name: dict(passed=all(test["passed"] for test in tests.values()), checks=tests)
        for name, tests in checks.items()
    }
    if errors and all(result["passed"] for result in results.values()):
        raise ValueError("C1 per-output verdict differs from the final check")
    return results


def verify_indexer(binding):
    """Observe the actual QR, X, Q/W delivery, latent and cache publication routes."""
    worker = binding.worker
    index = binding.stages["index_project"]
    queries = [plan.verify(worker) for plan in index.q_binding.gathers[:2]]
    scan = binding.stages["scan_inputs"].verify(worker)

    missing = sum(
        len(set(group) - set(receivers)) for group, receivers in zip(LI_GROUPS, index.q_receivers, strict=True)
    )
    assert scan["measured_bytes"] == 120 * 64 + missing * 2176
    assert scan["foreign_bytes"] > 0 and scan["local_bytes"] > 0
    assert scan["members"] == scan["receivers"] == 120
    routes = dict(queries=queries, scan_inputs=scan, weight_inputs=index.weight_binding.transfers.verify(worker))
    key = binding.stages.get("key", index.k_binding)
    if key is not None:
        routes["latent"] = key.delivery.verify(worker)
        routes["index_writeback"] = writeback = key.writeback.verify(worker)
        assert routes["latent"]["measured_bytes"] == key.rows * 512 * 2
        assert writeback["publication_payload_bytes"] == writeback["aligned_publication_bytes"] == 0
        assert writeback["target_payload_bytes"] == key.rows * 8 * (64 + 4) * 2
    return routes
