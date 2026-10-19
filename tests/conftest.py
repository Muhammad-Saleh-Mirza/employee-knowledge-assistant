from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from enterprise_rag.bootstrap import System, build_system, seed_demo_tenants

TEST_INDEX_DIR = Path(__file__).resolve().parent / ".test_index"


@pytest.fixture()
def system() -> System:
    if TEST_INDEX_DIR.exists():
        shutil.rmtree(TEST_INDEX_DIR)
    sys_ = build_system(index_dir=TEST_INDEX_DIR)
    yield sys_
    # SQLite keeps history.db open; Windows can't delete it until it's closed.
    sys_.history_store.close()
    shutil.rmtree(TEST_INDEX_DIR, ignore_errors=True)


@pytest.fixture()
def seeded_system(system: System) -> tuple[System, dict[str, str]]:
    api_keys = seed_demo_tenants(system)
    return system, api_keys
