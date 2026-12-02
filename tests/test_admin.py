from __future__ import annotations

from enterprise_rag import admin
from enterprise_rag.bootstrap import build_system


def test_admin_cli_refuses_the_in_memory_backend(tmp_path, capsys):
    code = admin.main(
        ["create-key", "--tenant", "acme", "--user", "x"],
        lambda: build_system(vector_backend="memory", index_dir=tmp_path),
    )
    assert code == 2 and "pgvector" in capsys.readouterr().err
