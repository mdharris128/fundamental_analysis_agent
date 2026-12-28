"""Shared plumbing for the Strands agents: Bedrock model, agent construction, structured-output invocation."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

from botocore.exceptions import BotoCoreError, ClientError
from pydantic import BaseModel
from strands import Agent
from strands.models import BedrockModel
from strands.types.exceptions import StructuredOutputException

logger = logging.getLogger(__name__)
_WARNED_USAGE = False

MODEL_ID = "global.anthropic.claude-sonnet-4-6"
REGION = "us-west-2"


class AgentError(Exception):
    """An agent run did not produce a usable result."""


def build_agent(
    *,
    name: str,
    description: str,
    system_prompt: str,
    tools: list,
    model: Optional[Any] = None,
    model_id: str = MODEL_ID,
    region_name: str = REGION,
    temperature: float = 0.2,
    max_tokens: int = 4096,
    verbose: bool = False,
) -> Agent:
    """Create a Strands agent on Bedrock. Credentials come from the standard AWS chain (env, profile, SSO, role)."""
    model = model or BedrockModel(model_id=model_id, region_name=region_name, temperature=temperature, max_tokens=max_tokens)
    kwargs: dict[str, Any] = {}
    if not verbose:
        kwargs["callback_handler"] = None  # no streaming prints to stdout
    # A cache point after the system prompt caches it and the tool definitions (they precede it in the request). Messages are
    # deliberately not cached: with one or two calls per agent, most of what would be written is never read back.
    if os.environ.get("FUNDAMENTALS_PROMPT_CACHE", "1") != "0":
        system_prompt = [{"text": system_prompt}, {"cachePoint": {"type": "default"}}]  # type: ignore[assignment]
    return Agent(model=model, system_prompt=system_prompt, tools=tools, name=name, description=description, **kwargs)


def tools_called(result: Any) -> list[str]:
    metrics = getattr(getattr(result, "metrics", None), "tool_metrics", None) or {}
    return [t for t in metrics]


def model_id_of(agent: Any) -> str:
    try:
        return str(agent.model.get_config().get("model_id", MODEL_ID))
    except Exception:
        return MODEL_ID


class Usage(BaseModel):
    """Model usage of one agent invocation (a Bedrock tool loop makes several model calls)."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    model_calls: int = 0


def _usage_snapshot(agent: Any) -> Optional[tuple[dict, int]]:
    metrics = getattr(agent, "event_loop_metrics", None)
    accumulated = getattr(metrics, "accumulated_usage", None)
    if not isinstance(accumulated, dict):
        return None
    return dict(accumulated), int(getattr(metrics, "cycle_count", 0) or 0)


def _usage_between(before: Optional[tuple[dict, int]], after: Optional[tuple[dict, int]]) -> Optional[Usage]:
    """Usage of one invocation = the agent's accumulated usage after minus before (a reused agent keeps accumulating)."""
    if before is None or after is None:
        return None
    try:
        diff = lambda key: max(0, int(after[0].get(key, 0) or 0) - int(before[0].get(key, 0) or 0))  # noqa: E731
        return Usage(input_tokens=diff("inputTokens"), output_tokens=diff("outputTokens"), total_tokens=diff("totalTokens"),
                     cache_read_tokens=diff("cacheReadInputTokens"), cache_write_tokens=diff("cacheWriteInputTokens"),
                     model_calls=max(0, after[1] - before[1]))
    except (TypeError, ValueError):
        return None


def _usage_from_result(result: Any) -> Optional[Usage]:
    """Fallback: Strands also records each invocation's own usage (`metrics.agent_invocations[-1]`)."""
    metrics = getattr(result, "metrics", None)
    invocations = getattr(metrics, "agent_invocations", None)
    try:
        u = invocations[-1].usage if invocations else None
        if not isinstance(u, dict):
            return None
        return Usage(input_tokens=int(u.get("inputTokens", 0) or 0), output_tokens=int(u.get("outputTokens", 0) or 0),
                     total_tokens=int(u.get("totalTokens", 0) or 0), cache_read_tokens=int(u.get("cacheReadInputTokens", 0) or 0),
                     cache_write_tokens=int(u.get("cacheWriteInputTokens", 0) or 0), model_calls=len(invocations[-1].cycles or []))
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def run_structured_with_usage(
    agent: Any, prompt: str, output_cls: type[BaseModel], *, label: str, error_cls: type[AgentError] = AgentError
) -> tuple[Any, list[str], Optional[Usage]]:
    """Run the agent once with structured output.

    Returns (validated draft, names of the tools it called, this invocation's model usage or None if unavailable).
    The agent's conversation history is cleared first so one ticker never contaminates the next.
    """
    agent.messages.clear()
    before = _usage_snapshot(agent)
    try:
        result = agent(prompt, structured_output_model=output_cls)
    except StructuredOutputException as exc:
        raise error_cls(f"The model did not return a valid {label}: {exc}") from exc
    except (BotoCoreError, ClientError) as exc:
        raise error_cls(
            f"Bedrock call failed ({exc}). Check AWS credentials, that your identity may invoke "
            f"'{MODEL_ID}' in {REGION}, and that Anthropic model access is enabled for the account."
        ) from exc
    draft = getattr(result, "structured_output", None)
    if not isinstance(draft, output_cls):
        raise error_cls("The agent finished without structured output.")
    usage = _usage_between(before, _usage_snapshot(agent)) or _usage_from_result(result)
    global _WARNED_USAGE
    if usage is None and not _WARNED_USAGE and hasattr(agent, "event_loop_metrics"):      # a real Strands agent that we cannot read
        _WARNED_USAGE = True
        logger.warning("Token usage could not be read from this Strands agent's metrics (the installed strands-agents version may have changed "
                       "its metrics attributes); usage will be recorded as null.")
    return draft, tools_called(result), usage


def run_structured(
    agent: Any, prompt: str, output_cls: type[BaseModel], *, label: str, error_cls: type[AgentError] = AgentError
) -> tuple[Any, list[str]]:
    """Like run_structured_with_usage, without the usage."""
    draft, called, _ = run_structured_with_usage(agent, prompt, output_cls, label=label, error_cls=error_cls)
    return draft, called


def apply_tool_coverage(data_gaps: list[str], confidence: str, expected: tuple[str, ...], called: list[str]) -> tuple[list[str], str]:
    """Tools that never ran are recorded as data gaps and cap confidence (one missing: medium; two or more: low)."""
    gaps = list(data_gaps)
    missing = [t for t in expected if t not in called]
    for t in missing:
        gaps.append(f"{t} was not called, so this assessment does not use that source.")
    if len(missing) >= 2:
        confidence = "low"
    elif missing and confidence == "high":
        confidence = "medium"
    return gaps, confidence


@dataclass
class ToolRun:
    """One tool call the agent made, paired with its result (parsed JSON when the tool returned JSON)."""
    name: str
    input: dict
    output: Optional[dict]


def extract_tool_runs(messages: list) -> list[ToolRun]:
    """Pair every toolUse with its toolResult in a Strands/Bedrock-Converse style message list (oldest first).

    This lets code, not the LLM, report what the agent actually requested and what the tools actually returned.
    Unrecognised blocks are skipped.
    """
    uses: dict[str, tuple[str, dict]] = {}
    runs: list[ToolRun] = []
    for msg in messages or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        for block in content or []:
            if not isinstance(block, dict):
                continue
            if "toolUse" in block:
                tu = block["toolUse"]
                uses[tu.get("toolUseId", "")] = (str(tu.get("name", "")), tu.get("input") or {})
            elif "toolResult" in block:
                tr = block["toolResult"]
                name, inp = uses.get(tr.get("toolUseId", ""), ("", {}))
                text = "".join(part.get("text", "") for part in tr.get("content") or [] if isinstance(part, dict))
                try:
                    parsed = json.loads(text)
                    parsed = parsed if isinstance(parsed, dict) else None
                except ValueError:
                    parsed = None
                runs.append(ToolRun(name, inp if isinstance(inp, dict) else {}, parsed))
    return runs
