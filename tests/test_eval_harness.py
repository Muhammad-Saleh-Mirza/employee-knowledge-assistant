from __future__ import annotations

import asyncio

from enterprise_rag.config import INDEX_DIR
from enterprise_rag.eval.run_eval import run


def test_eval_is_repeatable_and_leaves_the_persistent_index_alone():
    # The harness used to index into the persistent on-disk index, so every
    # run added duplicate documents under new ids and scores drifted run to run.
    existed_before = INDEX_DIR.exists()

    first = asyncio.run(run())["summary"]["retrieval"]
    second = asyncio.run(run())["summary"]["retrieval"]

    assert first == second
    assert first["hit@1"] > 0.9
    assert INDEX_DIR.exists() == existed_before
