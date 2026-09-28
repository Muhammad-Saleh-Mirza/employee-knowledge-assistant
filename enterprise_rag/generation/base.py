"""Generator interface. Streaming is a first-class part of the contract
because the article's latency section makes streaming central: "Streaming
reduces perceived latency further by returning tokens as generation
begins ... provided every blocking guardrail has executed before
streaming starts." So generators expose both `generate` (full answer)
and `stream` (yields tokens/chunks) and the API layer picks based on the
request.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator


class BaseGenerator(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, prompt: str) -> str: ...

    @abstractmethod
    def stream(self, prompt: str) -> Iterator[str]: ...


def build_prompt(query: str, context_blocks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no relevant context found)"
    return (
        "You are an enterprise knowledge assistant. Answer the question using ONLY the "
        "context below. If the context does not contain the answer, say so explicitly — "
        "never invent facts not present in the context.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )
