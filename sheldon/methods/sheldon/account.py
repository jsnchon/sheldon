"""The account stage (`-p account=true`, off by default): nothing seen goes
unexplained.

Once a round, after explore and before screening, one tool-free call goes
through every observation no live hypothesis explains (`State.unaccounted`).
Each gets a row: `anomaly` (with the hypotheses that would produce it),
`expected` or `tool_failure` (with a reason). Anomalies no live hypothesis
explains get new hypotheses, at most `account_max_new` per round, each naming
the anomalies it explains (`Hypothesis.explains`; its screen sees them).

The harness checks completeness: an observation with no valid row, or an
anomaly with no valid explanation, gets one retry that names it. Whatever is
still missing comes back next round, until it has been listed
`account_max_visits` times. New hypotheses are pending like explore's, so the
round's screening takes them.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from sheldon.core.types import Usage
from sheldon.methods.sheldon.prompts import render
from sheldon.methods.sheldon.run import Run
from sheldon.methods.sheldon.schemas import AccountOut
from sheldon.methods.sheldon.state import PENDING, TESTED


def _live(run: Run) -> set[str]:
    return {h.id for h in run.state.hypotheses.values() if h.status in (PENDING, TESTED)}


def apply(run: Run, out: AccountOut | None, listed: list[str], max_new: int) -> dict[str, Any]:
    """File one answer: new hypotheses (at most `max_new`), then one verdict per
    listed observation. Returns what was added and which ids still need an answer."""
    s, r = run.state, run.round
    out = out or AccountOut()
    valid = set(listed)
    for d in out.hypothesis_regions:
        s.add_region("h", d.axis, d.name, d.description, r)
    keys: dict[str, str] = {}
    added, dupes = [], []
    claimed: dict[str, list[str]] = {}  # observation id -> new hypotheses that say they explain it
    for d in out.hypotheses:
        if not d.statement.strip():
            continue
        held = s.find(d.statement)
        if held is not None:
            # The same claim is already held (not a new one, so it doesn't count against
            # `max_new`): a row citing this key means that one.
            dupes.append(d.statement[:80])
            if d.key.strip():
                keys[d.key.strip()] = held.id
            continue
        if len(added) >= max_new:
            continue
        h = s.add(d.statement, d.rationale, d.region, r)
        if h is None:
            continue
        h.explains = list(dict.fromkeys(o.strip() for o in d.explains if o.strip() in valid))
        for oid in h.explains:
            claimed.setdefault(oid, []).append(h.id)
        added.append(h.id)
        if d.key.strip():
            keys[d.key.strip()] = h.id
    live = _live(run)
    answered: set[str] = set()
    explained: dict[str, list[str]] = {}
    kinds: Counter[str] = Counter()
    rows = {}
    for row in out.rows:
        oid = row.observation.strip()
        if oid in valid and oid not in rows:
            rows[oid] = row
    for oid in listed:
        o = s.observations.get(oid)
        if o is None:
            continue
        row = rows.get(oid)
        if row is not None and row.kind in ("expected", "tool_failure"):
            o.accounted, o.account_why, o.explained_by = row.kind, row.why.strip()[:300], []
        else:
            # An anomaly, or no row at all but a new hypothesis that says it explains it.
            cited = [keys.get(x.strip(), x.strip()) for x in (row.explained_by if row is not None else [])]
            explainers = [h for h in dict.fromkeys([*cited, *claimed.get(oid, [])]) if h in live]
            if not explainers:
                continue
            o.accounted, o.explained_by = "anomaly", explainers
            explained[oid] = list(explainers)
            o.account_why = row.why.strip()[:300] if row is not None else ""
            for hid in explainers:
                if oid not in s.hypotheses[hid].explains:
                    s.hypotheses[hid].explains.append(oid)
        kinds[o.accounted] += 1
        answered.add(oid)
    return {"added": added, "duplicates": dupes, "kinds": dict(kinds), "explained": explained,
            "missing": [oid for oid in listed if oid not in answered and oid in s.observations]}


async def run(run: Run) -> Usage:
    """The round's account stage. No call when nothing is unaccounted for."""
    s = run.state
    usage = Usage()
    obs = s.unaccounted(int(run.param("account_max_visits", 2)))
    if not obs or not run.ctx.budget.ok():
        return usage
    max_new = max(0, int(run.param("account_max_new", 3)))
    effort = run.param("account_effort", None) or None
    listed = [o.id for o in obs]
    for o in obs:
        o.account_visits += 1
    ids, retry, added, kinds, explained = listed, [], [], Counter(), {}
    missing: list[str] = []
    for attempt in (1, 2):
        if attempt == 2:
            if not missing or not run.ctx.budget.ok():
                break
            ids, retry = missing, missing
        prompt = render(
            "account", **run.base_context(), hypotheses=s.render_hypotheses((PENDING, TESTED)),
            h_regions=s.render_regions("h"), n=len(ids), max_new=max_new - len(added), retry=retry,
            unaccounted="\n".join(s.render_observation(s.observations[i]) for i in ids),
        )
        res = await run.ctx.llm.complete(prompt.user, system=prompt.system, schema=AccountOut,
                                         tag="account" if attempt == 1 else "account.retry", effort=effort)
        run.ctx.budget.charge(res.usage)
        usage += res.usage
        got = apply(run, res.parsed, ids, max_new - len(added))
        added += got["added"]
        kinds.update(got["kinds"])
        explained.update(got["explained"])
        missing = got["missing"]
    run.ctx.trace.log("account.done", round=run.round, listed=listed, kinds=dict(kinds), added=added,
                      anomalies=explained, retried=retry, unaccounted=missing)
    return usage
