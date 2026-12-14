# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Check the explicit L20 pool address through production and attention."""

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.runner import run_with_worker
from tests.st.wse.host_build_graph.dsv41.layers.l20_c1_full import program
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.layout import FIELDS

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def test_explicit_pool_offset(wse_layer_worker, st_device_ids, tmp_path):
    offset = 0x1000000
    built = program.build(build_dir=tmp_path / "build", k_postprocess="four_pe")
    binding, *_ = run_with_worker(
        wse_layer_worker, "l20_c1_full", tmp_path / "layer", built=built, pool_offset=offset, device_ids=st_device_ids
    )
    pool = binding.outputs["main_cache"]["pool"]
    assert pool["global_offset"] == offset
    assert binding.next_global_offset >= offset + pool["nbytes"]
    tasks = binding.stages["indexed_attention"].task_args_by_device
    for task, home in zip(tasks, pool["home_tensors"], strict=True):
        assert task.tensor_count() == 20 * len(FIELDS)
        for i in range(FIELDS.index("cache"), task.tensor_count(), len(FIELDS)):
            actual = task.tensor(i)
            assert actual.buffer == home.buffer and actual.byte_offset == home.byte_offset == offset
