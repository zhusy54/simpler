# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check MLA numerical outputs and branch dependencies on one WSE Device."""

from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.operators.mla_prolog import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.mla_prolog.test_mla_prolog import _observe, _same_outputs
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_changed_input_rebind(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    case = "component_chain"
    original = golden.make_inputs(case)
    (x, pre, *weights), gamma = original["front"]
    changed = dict(original, front=((np.roll(x, 1, axis=0), np.roll(pre, 1, axis=0), *weights), gamma))
    worker_options = dict(
        spec=WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph"
    )

    def run(worker, sample, handle=None, compiled_for=None):
        with patch.object(worker, "copy_to", wraps=worker.copy_to) as copies:
            binding = program.deploy(worker, sample)
        try:
            if handle is None:
                handle = program.register(worker, program.build(binding, build_dir=tmp_path / "build"))
            with patch.object(worker, "copy_to", side_effect=AssertionError("MLA uploaded inputs during launch")):
                result = _observe(worker, handle, binding, CallConfig(), compiled_for=compiled_for)
            return result, copies.call_count, handle, binding
        finally:
            binding["batch"].close()

    with Worker(**worker_options) as worker:
        worker.init()
        first, first_uploads, handle, compiled_for = run(worker, original)
        rebound, rebound_uploads, _, _ = run(worker, changed, handle, compiled_for)
        worker.unregister(handle)
    with Worker(**worker_options) as worker:
        worker.init()
        fresh, fresh_uploads, fresh_handle, fresh_binding = run(worker, changed)
        worker.unregister(fresh_handle)
    assert fresh_binding["signature"] == compiled_for["signature"]
    assert first_uploads == rebound_uploads == fresh_uploads > 0
    for name in ("norm", "qa", "query", "kv_sum", "window"):
        assert any(not np.array_equal(value, first[name][rank]) for rank, value in rebound[name].items()), name
    _same_outputs(rebound, fresh)
    for actual, sample in ((first, original), (rebound, changed), (fresh, changed)):
        checks = golden.check(actual, golden.reference(sample))
        assert checks and all(value["passed"] for value in checks.values()), checks
