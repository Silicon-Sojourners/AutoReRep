"""Source-backed method bundles shared across the V2 research workbench."""

from copy import deepcopy
from itertools import product
from typing import Literal

from langchain.tools import tool
from pydantic import BaseModel, Field

from ..knowledge.transfer import ROLES, MethodTransfer
from . import cycle
from .hub_synthesis import Synthesis, bind

PILOT_HINT = (
    "Use shell for exploration. For one unresolved numeric premise use prerequisite "
    "with this method ID, fixed bounds and a final line printing one finite number "
    "alone: print(float(stat)). No label or second value. To repair use retry_of "
    "with the same criterion."
)
READOUT_HINT = (
    "An O locates a measured interface. For uncertain math or draft sources, "
    "run prerequisite with a predeclared readout and cite its confirmed K. "
    "Use retry_of only for an unresolved execution under unchanged criteria."
)


class Proposal(BaseModel):
    index: int = Field(ge=0, description="Exact read_units index.")
    role: Literal["specialist", "baseline", "confirmation"]
    support: str = Field(
        description="O id for a measured interface, K id for a numerical premise."
    )
    reason: str = Field(
        description="Map the cited operation to the site and justify fit and cost."
    )
    fit: int = Field(ge=0, le=3)
    cost: float = Field(ge=0, allow_inf_nan=False)
    level: Literal["D", "F"]
    status: Literal["confirmed", "unresolved", "falsified", "analogy"]
    transfer: MethodTransfer | None = None


def _normalized(text):
    return " ".join(text.split()).casefold()


def _limitations(s, card, proposal):
    """A real source and a live citation still do not establish an arbitrary mapping."""
    t = proposal.transfer
    if not t or t.correspondence != "direct":
        yield "Direct correspondence not established."
        return
    if not all(
        v.strip() for v in (t.operation, t.premise, t.failure_mode, t.prediction)
    ):
        yield "Missing site operation, premise, failure mode or prediction."
    if t.relation and t.relation not in s["grounding"].get("data", {}).get(
        "relations", []
    ):
        yield f"Input relation not established on this task: {t.relation}."
    if t.premise_kind == "quantitative" and not proposal.support.startswith("K"):
        yield "Observing an interface cannot verify a numerical premise. Measure a K first."
    if card.get(
        "source_status"
    ) == "model_reviewed_draft" and not proposal.support.startswith("K"):
        yield "Draft source. Establish the transferred premise with a local K measurement."


def _independent(roles):
    # Reject obvious aliases before a panel is spent. Distinct text is necessary,
    # not proof of independence: the actual program and arms are still audited.
    if any(c["level"] != "F" or not c.get("transfer") for c in roles):
        return False
    ops = [c["transfer"] for c in roles]
    return len({_normalized(t["operation"]) for t in ops}) == 3 and _normalized(
        ops[0]["failure_mode"]
    ) != _normalized(ops[2]["failure_mode"])


def select_roles(fronts, pool):
    """Only compare compatible joint designs. A dominated option may break a role collision."""
    for c in pool:
        if c["eligible"] and c.get("dominated"):
            fronts[c["role"]].append(c)
    fallback = None
    for triple in product(*(fronts[r] for r in ROLES)):
        if len({c["method"] for c in triple}) != 3:
            continue
        if not any(c["controls"] for c in triple):
            continue
        fallback = fallback or triple
        if _independent(triple):
            return {c["role"]: c["method"] for c in triple}
    if fallback is None:
        raise ValueError(
            "No distinct eligible triple with a matched control. Read an alternative method or assign the required controls."
        )
    if all(c["level"] == "F" for c in fallback):
        confirmation = fallback[2]
        confirmation["level"] = "D"
        confirmation["limitations"] = [
            "Repeated operation or shared specialist/confirmation failure mode."
        ]
    return {c["role"]: c["method"] for c in fallback}


def panel_route(s, methods, controls, rationale, synthesis):
    """Normalize source keys once. All V2 executors then use the same live router."""
    proposals = []
    for c in methods:
        choice = cycle.read_pair(s, c)
        card = s["cards"][f"{choice.unit}/{choice.method}"]
        proposals.append(
            Proposal(
                index=card["index"],
                **choice.model_dump(
                    include={
                        "role",
                        "support",
                        "reason",
                        "fit",
                        "cost",
                        "level",
                        "status",
                        "transfer",
                    }
                ),
            )
        )
    return _route(s, proposals, controls, rationale, synthesis)


def _measurement_command(s, n, artifact):
    """Successful array-only commands can have empty stdout. Their host audit supplies the reading."""
    if s.get("kernel_version") == 2 and artifact and 1 <= n <= len(s["commands"]):
        return s["commands"][n - 1]
    return cycle.observed(s, n)


def _support(s, h, method, citation):
    """Resolve a live measurement, not an agent's paraphrase of it."""
    obs = next((o for o in s["grounding"]["observations"] if o["id"] == citation), None)
    if obs:
        n = obs["command"]
        command = _measurement_command(s, n, obs.get("artifact"))
        if (
            h["site"] not in obs["sites"]
            or obs.get("card_version") not in (None, s["grounding"].get("version"))
            or cycle.failed_probe(command)
            or obs["output"] != command["output"][-1000:]
        ):
            raise ValueError(
                f"{citation} does not establish the grounded site. Run prerequisite."
            )
        return n
    pilot = next((k for k in s["prerequisites"] if k["id"] == citation), None)
    if (
        not pilot
        or pilot["hypothesis"] != h["id"]
        or pilot["method"] != method
        or pilot["status"] != "confirmed"
        or pilot.get("readout", {}).get("site") not in (None, "", h["site"])
        or not pilot["minimum"] <= pilot["value"] <= pilot["maximum"]
        or cycle.failed_probe(
            _measurement_command(
                s, pilot["source"], pilot.get("readout", {}).get("use_npz")
            )
        )
    ):
        raise ValueError(
            f"Use an observed interface or run prerequisite for {method} on {h['id']}."
        )
    return pilot["source"]


def suggestions(s):
    """Admissible citation IDs, not claims of applicability. No implicit assignments."""
    hid = s.get("active_hypothesis")
    if not hid or not (h := cycle.hypothesis(s, hid)):
        return {}
    checked = {**s, "prerequisites": cycle.checked_prerequisites(s)}
    cards = []
    for card in sorted(s["cards"].values(), key=lambda c: c["index"]):
        mid = card["method_id"]
        issues = list(cycle.prerequisite_issues(checked, {mid}))
        if not card.get("relation_id") or not card.get("relation", "").strip():
            issues.append("No positive documented source.")
        item = {
            "index": card["index"],
            "method": mid,
            "O": [],
            "K": [],
            "issues": issues,
        }
        if not issues:
            ids = [o["id"] for o in s["grounding"]["observations"]]
            ids.extend(
                k["id"]
                for k in checked["prerequisites"]
                if k["method"] == mid
                and k["hypothesis"] == hid
                and k["status"] == "confirmed"
            )
            for citation in ids:
                try:
                    _support(checked, h, mid, citation)
                except ValueError:
                    continue
                item[citation[0]].append(citation)
        cards.append(item)
    return {
        "hypothesis": hid,
        "site": h["site"],
        "cards": cards,
        "distinct_methods": len({c["method"] for c in cards}),
        "use": "Choose three different method IDs, not just different indices. O proves only the observed interface. K is method- and hypothesis-specific.",
        "pilot_hint": READOUT_HINT if s.get("kernel_version") == 2 else PILOT_HINT,
    }


def _feedback(s, methods, error):
    """Preserve a rejected attempt separately from successful method bundles."""
    index = suggestions(s)
    cards = {c["index"]: c for c in index["cards"]}
    roles = []
    lines = [str(error), index["use"]]
    for p in methods:
        row = cards.get(
            p.index,
            {
                "index": p.index,
                "method": "unread",
                "O": [],
                "K": [],
                "issues": ["Read this pair first."],
            },
        )
        roles.append(
            {**row, "role": p.role, "requested": p.support, "status": p.status}
        )
        choices = ", ".join(row["O"] + row["K"]) or "none"
        lines.append(
            f"{p.role}[{p.index}] {row['method']} ({p.status}) available support: {choices}."
        )
    lines.extend(dict.fromkeys(issue for row in roles for issue in row["issues"]))
    lines.append(index["pilot_hint"])
    if "hub" in s:
        s["hub"].setdefault("route_attempts", []).append(
            {
                "hypothesis": index["hypothesis"],
                "site": index["site"],
                "reason": str(error),
                "roles": roles,
            }
        )
    return " ".join(lines)


def _route(s, methods, controls, rationale, synthesis=None):
    h = cycle.hypothesis(s, s["active_hypothesis"])
    if not h or not rationale.strip() or not controls:
        raise ValueError(
            "Provide an active hypothesis, a rationale and a paired negative control."
        )
    v2 = s.get("kernel_version") == 2
    descriptions = [c.describe() for c in controls]
    pairs = {frozenset((c.arm_a.strip(), c.arm_b.strip())) for c in controls}
    if len(pairs) != len(controls):
        raise ValueError("Do not duplicate or reverse an existing null pair.")

    cards = {c["index"]: c for c in s["cards"].values()}
    choices, sources = [], {}
    checked = {**s, "prerequisites": cycle.checked_prerequisites(s)}
    for p in methods:
        card = cards.get(p.index)
        if (
            not card
            or not card.get("relation_id")
            or not card.get("relation", "").strip()
        ):
            raise ValueError(
                f"Use read_units with a positive documented source first: {p.index}."
            )
        mid = card["method_id"]
        if (p.role, mid) in sources or not p.reason.strip():
            raise ValueError(
                "Justify each role and cite only one card per method in that role."
            )
        source = {k: card[k] for k in ("index", "relation_id", "relation")}
        level = p.level
        if v2:
            source["source_status"] = card.get("source_status", "unspecified")
            ids = (
                sorted(set(p.transfer.required_controls))
                if p.transfer
                else list(range(1, 1 + len(controls)))
            )
            if any(i < 1 or i > len(controls) for i in ids):
                raise ValueError(
                    f"{mid} requires an absent control. Use one-based indices."
                )
            source["control_ids"] = ids
            if limitations := list(_limitations(s, card, p)):
                source["limitations"] = limitations
                level = "D"
        sources[p.role, mid] = source
        status = p.status
        probes = [
            k
            for k in checked["prerequisites"]
            if k["method"] == mid and k["hypothesis"] == h["id"]
        ]
        issues = list(cycle.prerequisite_issues(checked, {mid}))
        if issues:
            # A bad premise excludes only this option. Try the remaining Pareto front.
            source["issues"] = issues
            status = (
                "falsified"
                if any(k["status"] == "falsified" for k in probes)
                else "unresolved"
            )
        elif status == "confirmed":
            source["command"] = _support(checked, h, mid, p.support)
            if v2 and p.support.startswith("K"):
                k = next(k for k in probes if k["id"] == p.support)
                source["measured_premise"] = {
                    field: deepcopy(k[field])
                    for field in (
                        "id",
                        "condition",
                        "value",
                        "minimum",
                        "maximum",
                        "readout",
                    )
                    if field in k
                }
        choices.append(
            cycle.Choice(
                unit=card["unit_id"],
                method=mid,
                role=p.role,
                reason=p.reason,
                support=p.support,
                status=status,
                level=level if status == "confirmed" else "D",
                fit=p.fit,
                cost=p.cost,
                controls=len(source["control_ids"]) if v2 else len(controls),
                diagnostics=len(probes),
                transfer=p.transfer if v2 else None,
            )
        )
    selected, pool = cycle.choose(checked, choices)
    for row in pool:
        row.update(sources[row["role"], row["method"]])
    if v2:
        required = sorted(
            {
                i
                for row in pool
                if selected[row["role"]] == row["method"]
                for i in row["control_ids"]
            }
        )
        controls = [controls[i - 1] for i in required]
        descriptions = [c.describe() for c in controls]
        for row in pool:
            if selected[row["role"]] == row["method"]:
                row["control_ids"] = [required.index(i) + 1 for i in row["control_ids"]]
                if row.get("transfer"):
                    row["transfer"]["required_controls"] = row["control_ids"]
    route = dict(
        id=f"R{len(s['routes']) + 1}",
        hypothesis=h["id"],
        site=h["site"],
        task_version=s["grounding"]["version"],
        **selected,
        methods=pool,
        controls=descriptions,
        paired_nulls=[c.model_dump() for c in controls],
        rationale=rationale,
    )
    if v2 and synthesis:
        route["synthesis"] = bind(s, synthesis, s["cards"])
    s["routes"].append(route)
    return snapshot(s)


def snapshot(s):
    """Freeze the latest route on this hypothesis, never reuse a sibling's credentials."""
    hid = s.get("active_hypothesis")
    route = next(
        (r for r in reversed(s.get("routes", [])) if r["hypothesis"] == hid), None
    )
    result = dict(
        id=None,
        hypothesis=hid,
        eligible=False,
        controls=[],
        paired_nulls=[],
        units=[],
        **dict.fromkeys(ROLES),
        reason="Exploratory only. No active method bundle.",
    )
    if not route:
        return result
    result.update(
        {k: deepcopy(route[k]) for k in ("id", *ROLES, "controls", "paired_nulls")}
    )
    h = cycle.hypothesis(s, hid)
    if (
        not h
        or route.get("site") != h["site"]
        or route.get("task_version") != s["grounding"]["version"]
    ):
        result["reason"] = "Task card or site changed. Route again."
        return result
    rows = {r["role"]: r for r in route["methods"] if r["method"] == route[r["role"]]}
    result["units"] = [rows[k]["unit"] + "/" + rows[k]["method"] for k in ROLES]
    if s.get("kernel_version") == 2:
        result["transfer"] = {
            role: {
                k: deepcopy(r[k])
                for k in (
                    "transfer",
                    "relation_id",
                    "source_status",
                    "support",
                    "measured_premise",
                    "limitations",
                )
                if k in r
            }
            for role, r in rows.items()
        }
        if "synthesis" in route:
            result["synthesis"] = deepcopy(route["synthesis"])
    checked = {**s, "prerequisites": cycle.checked_prerequisites(s)}
    issues = list(cycle.prerequisite_issues(checked, {route[k] for k in ROLES}))
    if s.get("kernel_version") == 2:
        for row in rows.values():
            if row["status"] == "confirmed":
                try:
                    _support(checked, h, row["method"], row["support"])
                except ValueError as exc:
                    issues.append(str(exc))
    if missing := cycle.unresolved_roles(route):
        issues.append("Descriptive roles: " + ", ".join(missing))
        issues.extend(
            dict.fromkeys(
                item for r in rows.values() for item in r.get("limitations", [])
            )
        )
    result["eligible"] = not issues
    result["reason"] = (
        " ".join(issues) or "Ready for a controlled test. No functional claim yet."
    )
    return result


def tools(agent, prerequisite=None):
    """Keep the same fit-only premise tool and command journal as panel research."""
    if not agent.s.get("active_hypothesis"):
        return []
    if prerequisite is None:
        _, _, prerequisite = cycle._discovery_tools(agent, agent.file_tools())
    if agent.s.get("kernel_version") != 2:
        prerequisite = prerequisite.model_copy(
            update={"description": prerequisite.description + " " + PILOT_HINT}
        )

    @tool
    def route_methods(
        methods: list[Proposal],
        controls: list[cycle.PairedNull],
        rationale: str,
        synthesis: Synthesis | None = None,
    ):
        """Before design, cite three distinct read methods for one estimand. Give a specialist,
        interpretable baseline and independent confirmation under different assumptions.
        Cite an O measured at this site for observed inputs. For uncertain numeric conditions
        use prerequisite first, cite its K. Only confirmed F roles qualify for formal testing.
        Analogy is descriptive. For each nuisance specify two different matched operations
        with zero expected difference even if the claim holds, in planned execution order.
        Explain how the operations differ. A directional ablation is not a null.
        For F provide direct transfer per role, distinct operations, different specialist and
        confirmation failure modes, one-based required_controls and a K for draft premises.
        Optional synthesis registers a two-source interaction to test on fit.
        This records the plan only. Free exploratory designs remain possible."""
        try:
            return _route(agent.s, methods, controls, rationale, synthesis)
        except ValueError as exc:
            raise ValueError(_feedback(agent.s, methods, exc)) from exc

    return [prerequisite, route_methods]
