"""Trace every model and tool call of a run to <moldir>/harness/trace.jsonl.

Each record names the graph node, so a run can be read step by step: which model actually answered (OpenRouter
may route a free model to different providers), tokens used, which tools were called with which arguments, and
what they returned.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


class JsonlTracer(BaseCallbackHandler):
    def __init__(self, path: Path, node: str = ""):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.node = node

    def _write(self, rec: dict) -> None:
        rec = {"utc": _now(), "node": self.node, **rec}
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def on_chat_model_start(self, serialized, messages, *, run_id, **kw: Any):
        msgs = messages[0] if messages else []
        self._write({"event": "model_start", "run_id": str(run_id), "n_messages": len(msgs),
                     "chars_in": sum(len(str(m.content)) for m in msgs)})

    def on_llm_end(self, response, *, run_id, **kw: Any):
        gen = response.generations[0][0] if response.generations and response.generations[0] else None
        msg = getattr(gen, "message", None)
        meta = getattr(msg, "response_metadata", {}) or {}
        usage = getattr(msg, "usage_metadata", None) or {}
        calls = [{"name": c["name"], "args": c["args"]} for c in (getattr(msg, "tool_calls", None) or [])]
        text = getattr(msg, "text", None) if msg is not None else None
        text = text() if callable(text) else text
        self._write({"event": "model_end", "run_id": str(run_id),
                     "model": meta.get("model_name") or meta.get("model"), "provider": meta.get("provider"),
                     "finish_reason": meta.get("finish_reason"), "usage": usage,
                     "cost_usd": meta.get("cost"),     # billed cost as OpenRouter reports it (None if absent)
                     "tool_calls": calls,
                     "text": (text or "")[:2000]})

    def on_llm_error(self, error, *, run_id, **kw: Any):
        self._write({"event": "model_error", "run_id": str(run_id), "error": f"{type(error).__name__}: {error}"[:2000]})

    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kw: Any):
        self._write({"event": "tool_start", "run_id": str(run_id), "tool": (serialized or {}).get("name"),
                     "input": inputs if inputs is not None else input_str})

    def on_tool_end(self, output, *, run_id, **kw: Any):
        out = getattr(output, "content", output)
        self._write({"event": "tool_end", "run_id": str(run_id), "output": str(out)[:3000]})

    def on_tool_error(self, error, *, run_id, **kw: Any):
        self._write({"event": "tool_error", "run_id": str(run_id), "error": f"{type(error).__name__}: {error}"[:2000]})


def usage_summary(path: Path) -> dict:
    """Model calls, tokens and cost of a run, per model and in total, from its trace.jsonl.

    Cost is the sum of what OpenRouter reported per call; `calls_without_cost` counts calls that reported none (their
    cost is missing from the total)."""
    per: dict[str, dict] = {}
    path = Path(path)
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("event") != "model_end":
                continue
            u = r.get("usage") or {}
            m = per.setdefault(r.get("model") or "unknown", dict(calls=0, input_tokens=0, output_tokens=0,
                                                                 reasoning_tokens=0, cached_input_tokens=0,
                                                                 cost_usd=0.0, calls_without_cost=0))
            m["calls"] += 1
            m["input_tokens"] += int(u.get("input_tokens") or 0)
            m["output_tokens"] += int(u.get("output_tokens") or 0)
            m["reasoning_tokens"] += int((u.get("output_token_details") or {}).get("reasoning") or 0)
            m["cached_input_tokens"] += int((u.get("input_token_details") or {}).get("cache_read") or 0)
            if r.get("cost_usd") is None:
                m["calls_without_cost"] += 1
            else:
                m["cost_usd"] += float(r["cost_usd"])
    total = {k: sum(m[k] for m in per.values()) for k in ("calls", "input_tokens", "output_tokens", "reasoning_tokens",
                                                          "cached_input_tokens", "cost_usd", "calls_without_cost")}
    return {"per_model": per, "total": total}


def format_usage(s: dict) -> str:
    """A few lines for the end of a run."""
    t = s["total"]
    if not t["calls"]:
        return "model usage: no model calls"
    lines = ["model usage:"]
    for name, m in s["per_model"].items():
        if m["calls_without_cost"] == m["calls"]:
            cost = "cost not reported"
        else:
            cost = f"${m['cost_usd']:.4f}" + (f" (+{m['calls_without_cost']} calls without a reported cost)"
                                              if m["calls_without_cost"] else "")
        lines.append(f"  {name}: {m['calls']} calls, {m['input_tokens']:,} input + {m['output_tokens']:,} output tokens "
                     f"({m['reasoning_tokens']:,} reasoning), {cost}")
    if len(s["per_model"]) > 1:
        lines.append(f"  total: {t['calls']} calls, {t['input_tokens']:,} input + {t['output_tokens']:,} output tokens, "
                     f"${t['cost_usd']:.4f}")
    return "\n".join(lines)
