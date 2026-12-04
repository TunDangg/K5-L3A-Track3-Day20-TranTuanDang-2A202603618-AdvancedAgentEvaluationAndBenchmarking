"""Block 3.3 — 5-bucket MECE failure breakdown of the dev-baseline run.

Every FAILED trial (final attempt status 'fail' or 'error') gets exactly ONE bucket: the first rule that fires.

  5a Harness / Infra Error        status == 'error' OR termination_reason in {'infra_error', 'max_turns'}
  4 Simulator / Ambiguity Breakdown   audit.sim_drift_evidence(...) fires OR audit.has_uncertainty(...)
  2 Tool Schema / Arg Error       a WRITE tool call returned "Error: ..." and no LATER call to the same tool name
                                  succeeded (the agent never recovered)
  1 Policy / Reasoning Violation  replaying the successful write calls in order on a fresh env, at least one
                                  violates policy_rules.check_action (evaluated on the DB *before* that call)
  5b Harness / Infra Error        some TOOL message contains "[truncated by harness]" AND the trajectory has no
                                  successful write call (the agent never saw the data it needed)
  3 Context / State Tracking Loss  the agent performed FEWER successful write calls than the golden answer has,
                                  or wrote to an order that no golden action touches
  Other                           none of the above (should stay < 15 %)

Evaluation order: 5a -> 4 -> 2 -> 1 -> 5b -> 3 -> Other (MECE by construction).
"""
from __future__ import annotations

from collections import Counter

from benchmarks.tau2_bench_lite import RetailEnv, WRITE_TOOLS, load_fresh_db

from . import audit
from .common import FAILURE_BUCKETS, OTHER_BUCKET, tool_calls_with_results
from .ofat import final_attempts
from .policy_rules import check_action

TRUNC = "[truncated by harness]"


def classify_failure(rec: dict, task: dict, rules: dict, fresh_db: dict | None = None) -> tuple[str, str]:
    """Return (bucket, evidence) for ONE failed final attempt."""
    fresh_db = fresh_db or load_fresh_db()
    calls = tool_calls_with_results(rec)
    good_writes = audit.successful_write_calls(rec)
    POLICY, TOOL, STATE, SIM, INFRA = FAILURE_BUCKETS

    # 5a – infrastructure / harness stopped the episode: not the agent's reasoning
    term = rec.get("termination_reason")
    if rec.get("status") == "error" or term in {"infra_error", "max_turns"}:
        return INFRA, f"5a: status={rec.get('status')}, termination_reason={term}"

    # 4 – the user simulator drifted or could not resolve the request
    drift = audit.sim_drift_evidence(rec, task, fresh_db, rules)
    if drift:
        return SIM, f"4: {drift}"
    if audit.has_uncertainty(rec, rules):
        return SIM, "4: user simulator expressed uncertainty (uncertainty marker in a USER message)"

    # 2 – a write tool returned an error and the agent never got the same tool to succeed afterwards
    for i, (tc, result) in enumerate(calls):
        if tc["name"] in WRITE_TOOLS and str(result).startswith("Error"):
            recovered = any(later["name"] == tc["name"] and not str(res).startswith("Error")
                            for later, res in calls[i + 1:])
            if not recovered:
                return TOOL, f"2: {tc['name']} ({tc['id']}) returned '{str(result)[:80]}' and was never retried successfully"

    # 1 – replay the successful writes; judge each one on the DB state BEFORE it is applied
    env = RetailEnv()
    for tc in good_writes:
        violated = check_action(env.db, tc["name"], tc["arguments"])
        if violated:
            return POLICY, (f"1: {tc['name']} ({tc['id']}) on {tc['arguments'].get('order_id')} violates "
                            f"{', '.join(violated)}")
        env.call(tc["name"], tc["arguments"])

    # 5b – harness truncated a tool output and the agent never managed a write
    if not good_writes and any(m["role"] == "tool" and TRUNC in str(m["content"]) for m in rec["messages"]):
        return INFRA, "5b: tool output truncated by harness and no successful write call"

    # 3 – incomplete work or writes to the wrong order
    golden_writes = [a for a in task["golden_actions"] if a["name"] in WRITE_TOOLS]
    golden_orders = {a["arguments"].get("order_id") for a in golden_writes}
    if len(good_writes) < len(golden_writes):
        return STATE, f"3: {len(good_writes)} successful write(s) < {len(golden_writes)} golden write(s)"
    wrong = sorted({tc["arguments"].get("order_id") for tc in good_writes} - golden_orders)
    if wrong:
        return STATE, f"3: wrote to order(s) {', '.join(map(str, wrong))} that no golden action touches"

    return OTHER_BUCKET, "no rule fired: end state differs from golden in a way the 5 buckets do not explain"


def failure_breakdown(records: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """One row per failed trial, sorted by (task_id, trial): task_id, trial, attempt, status, bucket, evidence."""
    fresh = load_fresh_db()
    rows = []
    for (tid, trial), r in sorted(final_attempts(records).items()):
        if r["status"] == "pass":
            continue
        bucket, ev = classify_failure(r, tasks[tid], rules, fresh)
        rows.append({"task_id": tid, "trial": trial, "attempt": r["attempt"], "status": r["status"],
                     "bucket": bucket, "evidence": ev})
    return rows


def prioritise(rows: list[dict], leverage: dict[str, float]) -> list[dict]:
    """Frequency x Fix-Leverage matrix. One row per bucket in FAILURE_BUCKETS + [OTHER_BUCKET] with keys
    bucket, count, share (= count / total failures, round 4), leverage, priority_score (= share * leverage,
    round 4), rank (1 = highest score; ties broken by higher count, then bucket name). Sorted by rank."""
    total = len(rows)
    counts = Counter(r["bucket"] for r in rows)
    out = []
    for b in FAILURE_BUCKETS + [OTHER_BUCKET]:
        share = round(counts[b] / total, 4) if total else 0.0
        lev = float(leverage.get(b, 0.0))
        out.append({"bucket": b, "count": counts[b], "share": share, "leverage": lev,
                    "priority_score": round(share * lev, 4)})
    out.sort(key=lambda r: (-r["priority_score"], -r["count"], r["bucket"]))
    for i, r in enumerate(out, start=1):
        r["rank"] = i
    return out
