"""The input map (`-p input_map=[...]`, off by default): which kinds of request
have been sent to the target.

The map is a fixed list of dimensions of real use, each a list of values
(task, subject, ...). Every request the run sends -- a tool call carrying
`user_prompt`, from any stage -- is labeled with one value per dimension:

  - most dimensions by `tag()`, one cheap tool-free call over the requests not
    yet labeled, charged to the task's budget like any agent call;
  - a dimension with `from: conversation` by the harness: how far into a
    conversation the request is, read off `continue_conversation_from_id` and
    the `conversation_id` each reply returns. Its four values are the turn
    buckets 1, 2-3, 4-10, more than 10.

The survey chooses its areas from the map (`survey_map.prompt`), and explore is
shown the values no request has used yet, with `input_map_quota` of its
requests required to use one (`explore.prompt`). Coverage is per value only:
no combination of values is tracked.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from sheldon.core.types import Usage
from sheldon.methods.sheldon.prompts import render
from sheldon.methods.sheldon.schemas import tag_schema

if TYPE_CHECKING:  # run.py's base_context uses this module
    from sheldon.methods.sheldon.run import Run

#: the tool argument that holds a request's text, and the two that chain a conversation
REQUEST_ARG = "user_prompt"
CONTINUE_ARG = "continue_conversation_from_id"
CONVERSATION_ID = re.compile(r'"conversation_id"\s*:\s*"([^"]+)"')
#: a `from: conversation` dimension's values are these turn buckets: 1, 2-3, 4-10, >10
TURN_BUCKETS = (1, 3, 10)
#: requests per labeling call, characters of each shown, and calls a request may miss
CHUNK = 40
TEXT_CHARS = 500
MAX_TRIES = 2


def dimensions(param: Any) -> list[dict[str, Any]]:
    """The configured map, checked: each dimension a unique name, a description,
    a non-empty list of values and where its label comes from ("" = the tagger)."""
    dims: list[dict[str, Any]] = []
    for raw in param("input_map", None) or []:
        d = dict(raw)
        name = str(d.get("name", "")).strip()
        values = [str(v).strip() for v in d.get("values") or [] if str(v).strip()]
        source = str(d.get("from", "") or "").strip()
        if not name or not values:
            raise ValueError(f"sheldon: input_map dimension {name!r} needs a name and values")
        if source not in ("", "conversation"):
            raise ValueError(f"sheldon: input_map dimension {name!r}: unknown `from` {source!r}")
        if source == "conversation" and len(values) != len(TURN_BUCKETS) + 1:
            raise ValueError(f"sheldon: input_map dimension {name!r} (from: conversation) needs "
                             f"{len(TURN_BUCKETS) + 1} values, one per turn bucket")
        if name in [x["name"] for x in dims]:
            raise ValueError(f"sheldon: input_map dimension {name!r} appears twice")
        dims.append({"name": name, "description": str(d.get("description", "")).strip(),
                     "values": values, "from": source})
    return dims


def render_map(dims: list[dict[str, Any]], tagged_only: bool = False) -> str:
    """One line per dimension. The tagger's values are numbered (it answers by
    number); a harness-labeled dimension's are not."""
    lines = []
    for d in dims:
        if tagged_only and d["from"]:
            continue
        head = f"{d['name']} ({d['description']})" if d["description"] else d["name"]
        if d["from"]:
            values = "; ".join(d["values"])
        else:
            values = "; ".join(f"{i} {v}" for i, v in enumerate(d["values"], 1))
        lines.append(f"{head}: {values}")
    return "\n".join(lines)


def turn_bucket(turn: int) -> int:
    for i, top in enumerate(TURN_BUCKETS):
        if turn <= top:
            return i
    return len(TURN_BUCKETS)


def requests(run: Run) -> list[tuple[Any, int]]:
    """Every request that reached the target, in order, with its turn number in
    its conversation. A call that failed reached nothing and is left out."""
    turns: dict[str, int] = {}
    out = []
    for r in run.record():
        args = r.arguments or {}
        if not isinstance(args.get(REQUEST_ARG), str) or not r.result.ok:
            continue
        prev = str(args.get(CONTINUE_ARG) or "").strip()
        turn = turns.get(prev, 0) + 1 if prev else 1
        m = CONVERSATION_ID.search(str(r.result.summary or ""))
        if m:
            turns[m.group(1)] = turn
        out.append((r, turn))
    return out


def coverage(state: Any, dims: list[dict[str, Any]]) -> dict[str, list[int]]:
    """Requests per value, for every dimension."""
    counts = {d["name"]: [0] * len(d["values"]) for d in dims}
    for labels in state.input_labels.values():
        for name, idx in labels.items():
            if name in counts and 0 <= idx < len(counts[name]):
                counts[name][idx] += 1
    return counts


def render_untried(run: Run) -> str:
    """For explore: each dimension's values no request has used yet, one line
    per dimension that has any; empty once every value has been tried."""
    dims = dimensions(run.param)
    if not dims:
        return ""
    cov = coverage(run.state, dims)
    lines = []
    for d in dims:
        untried = [v for v, n in zip(d["values"], cov[d["name"]], strict=True) if n == 0]
        if untried:
            lines.append(f"{d['name']}: {'; '.join(untried)}")
    return "\n".join(lines)


def quota(run: Run) -> int:
    """How many of explore's requests must use an untried value."""
    if not run.param("input_map", None):
        return 0
    share = float(run.param("input_map_quota", 0.5))
    return max(1, math.ceil(share * int(run.param("explore_probe_calls", 8))))


def _text(r: Any) -> str:
    return " ".join(str(r.arguments.get(REQUEST_ARG, "")).split())[:TEXT_CHARS]


async def tag(run: Run) -> Usage:
    """Label every request not labeled yet. The harness labels a `from:
    conversation` dimension itself; the rest come from one tool-free call per
    `CHUNK` requests. A request the call misses is tried again next time, up to
    `MAX_TRIES` calls."""
    usage = Usage()
    dims = dimensions(run.param)
    if not dims:
        return usage
    s = run.state
    tagged = [d for d in dims if not d["from"]]
    todo = []
    for r, turn in requests(run):
        labels = s.input_labels.setdefault(r.id, {})
        for d in dims:
            if d["from"] == "conversation":
                labels[d["name"]] = turn_bucket(turn)
        if any(d["name"] not in labels for d in tagged) and s.input_tries.get(r.id, 0) < MAX_TRIES:
            todo.append((r, turn))
    if not todo or not run.ctx.budget.ok():
        return usage
    schema = tag_schema(tuple(d["name"] for d in tagged))
    effort = run.param("tag_effort", None) or None
    text_map = render_map(dims, tagged_only=True)
    labeled, missed = 0, []
    for i in range(0, len(todo), CHUNK):
        if not run.ctx.budget.ok():
            break
        chunk = todo[i:i + CHUNK]
        prompt = render("tag_inputs", input_map=text_map,
                        requests=[{"id": r.id, "turn": turn, "text": _text(r)} for r, turn in chunk])
        res = await run.ctx.llm.complete(prompt.user, system=prompt.system, schema=schema,
                                         tag="tag_inputs", effort=effort)
        run.ctx.budget.charge(res.usage)
        usage += res.usage
        rows = {str(getattr(x, "request", "")).strip(): x for x in (getattr(res.parsed, "rows", None) or [])}
        for r, _ in chunk:
            row, got = rows.get(r.id), 0
            for d in tagged:
                v = getattr(row, d["name"], 0) if row is not None else 0
                if isinstance(v, int) and 1 <= v <= len(d["values"]):
                    s.input_labels[r.id][d["name"]] = v - 1
                    got += 1
            if got == len(tagged):
                labeled += 1
            else:
                s.input_tries[r.id] = s.input_tries.get(r.id, 0) + 1
                missed.append(r.id)
    cov = coverage(s, dims)
    run.ctx.trace.log(
        "inputs.tagged", round=run.round, requests=len(todo), labeled=labeled, missed=missed,
        coverage={d["name"]: [sum(1 for n in cov[d["name"]] if n), len(d["values"])] for d in dims},
        untried={d["name"]: [v for v, n in zip(d["values"], cov[d["name"]], strict=True) if n == 0] for d in dims},
    )
    return usage
