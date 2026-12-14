# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Whole-source l2_c2_full layer acceptance contract; collection does not start a Worker."""

from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program

from ....common.deployment import COLUMNS, EXPERT_UP, FA_GROUPS, LI_GROUPS, balanced_expert_placement, coordinate
from ...common.golden.backbone import slot_rows
from ...common.golden.experts import route_capacity
from . import golden

cases = tuple(golden.CASE_LAYERS)
__all__ = ["program", "golden", "cases"]


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    expected = golden.reference(inputs)
    actual = run(inputs)
    for name, value in expected.items():
        if name in ("weights", "c2_state") or "_weight_" in name:
            compare(actual[name], value, atol=1e-5, rtol=1e-4, max_nrms=0.008)
        elif name == "engram_y" or name.endswith("_result"):
            compare(actual[name], value, atol=0.002, rtol=0.016, max_nrms=0.008)
        else:
            compare(actual[name], value)


def output_owners(layer, case):
    """Reconstruct the full source observation set without reading an archive."""
    if golden.CASE_LAYERS.get(case) != layer:
        raise ValueError("native predecessor case and C2 source layer differ")
    tokens = list(range(8))
    owners = dict(
        window=sorted(owner for group in FA_GROUPS for owner in group),
        selected=tokens,
        weights=tokens,
        selected_positions=[members[0] for members in LI_GROUPS],
        compressed_pool=[2**32 - 1],
        compressed_pages=[0],
        combined_pages=[0],
        split_k=tokens,
        split_s=tokens,
        combined_k=tokens,
        c2_state=tokens,
    )
    if case == "with_engram":
        owners["engram_y"] = list(range(80))
    capacity = route_capacity(slot_rows())
    for slot, members in enumerate(EXPERT_UP):
        root = [members[0]]
        owners[f"slot{slot}_count"] = list(members)
        owners[f"slot{slot}_result"] = root
        if slot == 3:
            continue
        owners[f"slot{slot}_map"] = root
        for row in range(capacity):
            owners[f"slot{slot}_index_{row}"] = root
            owners[f"slot{slot}_weight_{row}"] = root
    return owners


def _location(name, rank, experts):
    if name.startswith("slot") or name in ("selected", "weights"):
        return experts[rank][:2]
    if name in ("window", "selected_positions"):
        child, row, column = coordinate(rank)
        return child, row * COLUMNS + column
    if name in ("c2_state", "engram_y"):
        return rank % 4, rank // 4
    if name == "compressed_pool":
        return 0, 0
    # Split/combined cache records and their page tables reside on child zero.
    return 0, rank


def validate_records(layer, case, records, expected, topology):
    owners = output_owners(layer, case)
    if records.keys() != owners.keys() or expected.keys() != owners.keys():
        raise ValueError("native predecessor requires every original C2 observation")
    experts = balanced_expert_placement([item["device_id"] for item in topology])
    for name, ranks in owners.items():
        record = records[name]
        value = expected[name]
        dtype = "bf16" if name.endswith("_result") or name == "engram_y" else value.dtype.str
        if (
            record["reference"] != f"reference/{name}.npy"
            or len(value) != len(ranks)
            or len(record["owners"]) != len(ranks)
        ):
            raise ValueError(f"native predecessor {name} replica count or reference differs")
        for rank, entry in zip(ranks, record["owners"], strict=True):
            child, core = _location(name, rank, experts)
            if (
                entry["owner"] != rank
                or (entry["child"], entry["core"], entry["device_id"]) != (child, core, topology[child]["device_id"])
                or entry["address_space"] != ("global" if name == "compressed_pool" else "sram")
                or entry["file"] != f"actual/{name}-{rank}.bin"
                or entry["shape"] != list(value.shape[1:])
                or entry["storage_dtype"] != dtype
            ):
                raise ValueError(f"native predecessor {name} shard differs from the C2 output contract")
