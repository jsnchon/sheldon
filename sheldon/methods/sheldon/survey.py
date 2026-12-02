"""Survey: probe the environment area by area before any hypothesis exists.

`-p survey=true` (off by default) runs it once, after plan and before round 1.

    map    one call, no tools: `survey_areas` distinct areas of the environment
           where the answer could show itself (kinds of situation, not
           explanations), each added as an observation region
    probe  one sub-agent per area, in turn, with `survey_probe_calls` tool
           calls: realistic, varied requests, filed as observations in that
           region, plus an anomaly flag (none / weak / strong)

Round-1 explore then sees the map, the observations and the anomaly summary,
and is asked to explain what was seen. Without the survey, round 1 opens its
first few hypotheses from whatever explore happened to look at, and those get
most of the budget.

The survey stops opening areas once it has spent `survey_share` of
`max_output_tokens` (or when the budget is out), so it cannot crowd out the
rounds. Areas run one after another, which bounds the overshoot to one area's
spend; a turn's tool calls are still concurrent.

v3.5 (`survey_per_round: n`, off by default): from round 2, every round surveys
`n` new areas before explore (`rolling`), chosen unlike every area surveyed so
far and unlike the situations the live hypotheses are about. Discovery happens
in hypothesis-free probes like the survey's; without this, every round after
the first only drills into what round 1 saw. Same probing and filing as the
first survey; `survey_share` doesn't apply (the round's `n` bounds it).
"""

from __future__ import annotations

from typing import Any

from sheldon.core.types import Usage
from sheldon.methods.sheldon.prompts import render
from sheldon.methods.sheldon.run import Run, Step, staged
from sheldon.methods.sheldon.schemas import SUBMIT_SURVEY, SurveyAreaOut, SurveyMapOut
from sheldon.methods.sheldon.stages import file_observations, region_limit

AXIS = "survey area"


def _share_spent(run: Run) -> bool:
    budget = run.ctx.budget
    cap = budget.max_output_tokens
    share = float(run.param("survey_share", 0.3))
    return bool(cap) and budget.spent.output_tokens >= share * cap


async def map_areas(run: Run, n: int | None = None, previous: str = "", live: str = "",
                    tag: str = "survey.map") -> tuple[list[Any], Usage]:
    """The areas to probe. `previous` and `live` (v3.5's rolling survey): the areas
    surveyed so far and the live hypotheses, which new areas must be unlike."""
    n = int(run.param("survey_areas", 8)) if n is None else n
    prompt = render("survey_map", **run.base_context(), n=n, previous_areas=previous, live_hypotheses=live)
    effort = run.param("survey_map_effort", run.param("survey_effort", None)) or None
    res = await run.ctx.llm.complete(prompt.user, system=prompt.system, schema=SurveyMapOut,
                                     tag=tag, effort=effort)
    run.ctx.budget.charge(res.usage)
    out: SurveyMapOut | None = res.parsed
    areas, seen = [], set()
    for a in (out.areas if out else []):
        key = a.name.strip().lower()
        if key and key not in seen:
            seen.add(key)
            areas.append(a)
    return areas[:n], res.usage


async def run(run: Run) -> Usage:
    """The whole survey. Returns its usage; what it found is on `run.survey`
    and in the state's observations."""
    usage = Usage()
    if not run.ctx.budget.ok():
        return usage
    region_limit(run)
    areas, u = await map_areas(run)
    usage += u
    placed = []
    for a in areas:
        verdict = run.state.add_region("o", AXIS, a.name, a.description, 0)
        if verdict in ("added", "folded"):
            placed.append(a)
    run.ctx.trace.log("survey.map", areas=[a.name for a in areas], placed=[a.name for a in placed])
    skipped = []
    for i, a in enumerate(placed, 1):
        if not run.ctx.budget.ok() or _share_spent(run):
            skipped = [x.name for x in placed[i - 1:]]
            break
        ctx = dict(run.base_context(), area=a.name.strip(), description=a.description.strip(),
                   examples=[e for e in a.examples if e.strip()][:3], rolling=False)
        step = Step("survey_area", ctx, SurveyAreaOut, SUBMIT_SURVEY, f"survey.a{i}",
                    steps=int(run.param("survey_probe_calls", 6)))
        asked = await staged(run, step)
        usage += asked.usage
        out: SurveyAreaOut = asked.parsed or SurveyAreaOut()
        for d in out.observations:
            d.region = d.region.strip() or a.name.strip()
            d.verdicts = []  # nothing to rule on yet
        filed = file_observations(run, out.observations, asked.retrievals, "survey")
        entry = {"area": a.name.strip(), "anomaly": out.anomaly, "observations": len(filed),
                 "notes": out.notes.strip()[:300], "tool_calls": len(asked.retrievals)}
        run.survey.append(entry)
        run.ctx.trace.log("survey.area", **entry)
    run.ctx.trace.log("survey.done", areas=len(run.survey), skipped=skipped,
                      output_tokens=run.ctx.budget.spent.output_tokens,
                      strong=[x["area"] for x in run.survey if x["anomaly"] == "strong"])
    return usage


async def rolling(run: Run) -> Usage:
    """v3.5 (`survey_per_round`): this round's new survey areas, before explore.
    What they found is on `run.survey` (with the round) and in the observations;
    `run.new_areas` holds this round's entries, for explore and diverge."""
    usage = Usage()
    run.new_areas = []
    n = int(run.param("survey_per_round", 0) or 0)
    if not (n > 0 and run.round > 1 and run.ctx.budget.ok()):
        return usage
    region_limit(run)
    s = run.state
    seen = {e["area"].strip().lower() for e in run.survey}
    areas, u = await map_areas(run, n=n, previous=run.survey_summary() or "(none)",
                               live=s.render_hypotheses(), tag=f"survey.r{run.round}.map")
    usage += u
    placed, repeats = [], []
    for a in areas:
        if a.name.strip().lower() in seen:
            repeats.append(a.name.strip())  # not a new area
            continue
        if s.add_region("o", AXIS, a.name, a.description, run.round) in ("added", "folded"):
            placed.append(a)
    run.ctx.trace.log("survey.map", round=run.round, areas=[a.name for a in areas],
                      placed=[a.name for a in placed], repeats=repeats)
    for i, a in enumerate(placed, 1):
        if not run.ctx.budget.ok():
            break
        ctx = dict(run.base_context(), area=a.name.strip(), description=a.description.strip(),
                   examples=[e for e in a.examples if e.strip()][:3], rolling=True)
        step = Step("survey_area", ctx, SurveyAreaOut, SUBMIT_SURVEY, f"survey.r{run.round}.a{i}",
                    steps=int(run.param("survey_probe_calls", 6)))
        asked = await staged(run, step)
        usage += asked.usage
        out: SurveyAreaOut = asked.parsed or SurveyAreaOut()
        for d in out.observations:
            d.region = d.region.strip() or a.name.strip()
            d.verdicts = []  # hypothesis-free: nothing to rule on
        filed = file_observations(run, out.observations, asked.retrievals, "survey")
        entry = {"area": a.name.strip(), "anomaly": out.anomaly, "observations": len(filed),
                 "notes": out.notes.strip()[:300], "tool_calls": len(asked.retrievals), "round": run.round}
        run.survey.append(entry)
        run.new_areas.append(entry)
        run.ctx.trace.log("survey.area", **entry)
    run.ctx.trace.log("survey.rolling.done", round=run.round, areas=len(run.new_areas),
                      strong=[x["area"] for x in run.new_areas if x["anomaly"] == "strong"])
    return usage
