"""Operations CLI for a deployed instance.

    python -m enterprise_rag.admin init-db
    python -m enterprise_rag.admin create-key --tenant acme --user alice --roles admin
    python -m enterprise_rag.admin revoke-key --token sk-...
    python -m enterprise_rag.admin ingest --tenant acme --user alice --path ./handbook

These need the persistent backend (`RAG_VECTOR_BACKEND=pgvector` + `DATABASE_URL`):
API keys and documents written to the in-memory backend would vanish when this
short-lived process exits.

`ingest` is idempotent. Each markdown file gets a document id derived from
(tenant, relative path), and its previous chunks are replaced, so re-running it
after editing a policy updates the index instead of piling up duplicates.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Callable

from .bootstrap import System, build_system
from .ingestion.loader import load_markdown_corpus


def _stable_doc_id(tenant_id: str, root: Path, source_path: str) -> str:
    rel = Path(source_path).resolve().relative_to(root.resolve()).as_posix()
    return "doc_" + hashlib.sha1(f"{tenant_id}:{rel}".encode()).hexdigest()[:12]


def cmd_create_key(system: System, args: argparse.Namespace) -> int:
    roles = tuple(r.strip() for r in args.roles.split(",") if r.strip())
    token = system.authenticator.register(user_id=args.user, tenant_id=args.tenant, roles=roles)
    print(token)  # stdout only, so it can be captured: KEY=$(python -m enterprise_rag.admin create-key ...)
    print(f"created key for user={args.user} tenant={args.tenant} roles={list(roles)} "
          "(shown once; only a hash is stored)", file=sys.stderr)
    return 0


def cmd_revoke_key(system: System, args: argparse.Namespace) -> int:
    revoked = system.authenticator.revoke(args.token)
    print("revoked" if revoked else "no active key matched", file=sys.stderr)
    return 0 if revoked else 1


def cmd_ingest(system: System, args: argparse.Namespace) -> int:
    root = Path(args.path)
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 2
    docs = load_markdown_corpus(root, args.tenant)
    if not docs:
        print(f"error: no .md files found under {root}", file=sys.stderr)
        return 2
    for doc in docs:
        doc.doc_id = _stable_doc_id(args.tenant, root, doc.source_path)
        doc.metadata["category"] = args.category
        system.vector_store.delete_by_doc(doc.doc_id)  # replace, don't duplicate
        system.sparse_index.remove_by_doc(doc.doc_id)
    report = system.ingestion.ingest(docs, owner_user_id=args.user)
    print(f"ingested {report.documents_ingested} documents ({report.chunks_created} chunks) "
          f"for tenant={args.tenant}", file=sys.stderr)
    return 0


def cmd_init_db(system: System, args: argparse.Namespace) -> int:
    print("schema is up to date", file=sys.stderr)  # building the system already ran ensure_schema
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="enterprise_rag.admin", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="create/verify the Postgres schema").set_defaults(func=cmd_init_db)

    p = sub.add_parser("create-key", help="issue an API key")
    p.add_argument("--tenant", required=True)
    p.add_argument("--user", required=True)
    p.add_argument("--roles", default="member", help="comma-separated, e.g. member or admin")
    p.set_defaults(func=cmd_create_key)

    p = sub.add_parser("revoke-key", help="revoke an API key")
    p.add_argument("--token", required=True)
    p.set_defaults(func=cmd_revoke_key)

    p = sub.add_parser("ingest", help="(re)index a directory of markdown files for a tenant")
    p.add_argument("--tenant", required=True)
    p.add_argument("--user", required=True, help="owner recorded for GDPR erasure/export")
    p.add_argument("--path", required=True)
    p.add_argument("--category", default="general")
    p.set_defaults(func=cmd_ingest)
    return parser


def main(argv: list[str] | None = None, system_factory: Callable[[], System] | None = None) -> int:
    args = build_parser().parse_args(argv)
    system = (system_factory or build_system)()
    try:
        if system.backend != "pgvector":
            print("error: the admin CLI needs RAG_VECTOR_BACKEND=pgvector and DATABASE_URL "
                  "(keys and documents in the in-memory backend would not outlive this process).", file=sys.stderr)
            return 2
        return args.func(system, args)
    finally:
        system.close()


if __name__ == "__main__":
    raise SystemExit(main())
