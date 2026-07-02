"""
The interface contract between the accuracy evaluator and the inference server.

This is the ONLY thing the evaluator knows about the generation side. It never
imports anything about the model, quantization, pruning, or KV-cache strategy.
Anything that satisfies `InferenceServer` can be graded, be it fp16, int4,
pruned, or a mock. That is what "runs independent of the generation pipeline"
means in code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Any


# --------------------------------------------------------------------------- #
# The normalized problem, dataset-agnostic. HumanEval, MBPP, and later
# MultiPL-E problems all get mapped into this one shape so the rest of the
# pipeline never has to care which benchmark a problem came from.
# --------------------------------------------------------------------------- #
@dataclass
class Problem:
    task_id: str            # e.g. "HumanEval/0", "Mbpp/2"
    dataset: str            # "humaneval" | "mbpp" | ...
    language: str           # "python" for now; extension point for MultiPL-E
    prompt: str             # signature + docstring / NL description shown to model
    entry_point: str        # the function name the tests call
    test_code: str          # runnable test harness; raises on failure
    canonical_solution: str # reference solution (used by the mock + for sanity)


# --------------------------------------------------------------------------- #
# Request / Response — exactly the boxes from the architecture diagram, plus
# the two fields the diagram is missing that we actually need:
#   - generation_params must be able to pin temperature=0 and a seed
#   - the response must echo config_id so results can be tagged per-config
# --------------------------------------------------------------------------- #
@dataclass
class Request:
    prompt: str
    generation_params: dict[str, Any] = field(default_factory=dict)
    # convention: {"temperature": 0.0, "max_tokens": 512, "seed": 0, "stop": [...]}


@dataclass
class Response:
    conversation: list[dict[str, Any]]  # chat turns; generated code in last assistant msg
    performance: dict[str, Any]         # latency, tokens/s, mem — owned by the server
    config_id: str                      # WHICH config produced this (fp16 / int4 / ...)


class InferenceServer(Protocol):
    """Anything with this method can be graded. The real server, the mock,
    a remote HTTP client wrapper — all interchangeable."""

    def generate(self, request: Request) -> Response: ...


def last_assistant_message(conversation: list[dict[str, Any]]) -> str:
    """Pull the raw generated text out of a chat-style conversation."""
    for turn in reversed(conversation):
        if turn.get("role") == "assistant":
            return turn.get("content", "")
    # fall back to the last turn's content if roles are absent
    return conversation[-1].get("content", "") if conversation else ""
