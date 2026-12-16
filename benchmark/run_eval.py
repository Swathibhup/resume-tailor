"""Run the Resume Tailor benchmark against the real OpenAI API (local only).

For each resume/job pair:
  1. tailor            - the real app call (analysis + tailored resume)
  2. verify (+ repair) - the real app fact-check, auto-fixing any flagged claims (verify -> repair -> verify)
  3. planted           - inject 3 known fake claims, then run verify-and-repair again: measures whether the
                         fact-check catches them (recall) and whether the repair step removes them

Usage:
  python benchmark/run_eval.py --dry-run                     # free: validate data, estimate cost
  python benchmark/run_eval.py --model gpt-4.1-mini          # full run, $1.00 cost limit
  python benchmark/run_eval.py --model gpt-4.1 --max-cost 2 --pairs p01 p02
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]

from dotenv import load_dotenv  # noqa: E402

import metrics as m  # noqa: E402
import resume_ai  # noqa: E402
from export import to_markdown  # noqa: E402

DATA = HERE / "dataset"
RESULTS = HERE / "results"

# USD per 1M tokens (input, output). Estimates: confirm on https://openai.com/api/pricing before quoting.
PRICES = {
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
}


def price_for(model: str):
    matches = [k for k in PRICES if model == k or model.startswith(k + "-")]
    return PRICES[max(matches, key=len)] if matches else None


def call_cost(model: str, input_tokens: int, output_tokens: int):
    p = price_for(model)
    return None if p is None else (input_tokens * p[0] + output_tokens * p[1]) / 1_000_000


# ---------- instrumentation: wrap the real client to record time, tokens and cost ----------

class TrackingClient:
    """Looks like an OpenAI client to resume_ai, but records every parse() call."""

    def __init__(self, client, model: str):
        self._client, self._model = client, model
        self._lock, self._local = threading.Lock(), threading.local()
        self.records = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))
        self.models = client.models

    def tag(self, pair_id: str, phase: str = ""):
        """phase '' = the normal app flow, 'planted' = the run with injected fake claims."""
        self._local.tag = (pair_id, phase)

    @staticmethod
    def _kind(kwargs) -> str:
        system = kwargs["messages"][0]["content"]
        return {resume_ai.TAILOR_SYSTEM: "tailor", resume_ai.VERIFY_SYSTEM: "verify",
                resume_ai.REPAIR_SYSTEM: "repair"}.get(system, "other")

    def _parse(self, **kwargs):
        start = time.perf_counter()
        response = self._client.chat.completions.parse(**kwargs)
        seconds = time.perf_counter() - start
        u = response.usage
        details = getattr(u, "completion_tokens_details", None)
        pair_id, phase = getattr(self._local, "tag", ("?", ""))
        stage = self._kind(kwargs) + (f"_{phase}" if phase else "")
        record = {
            "pair": pair_id, "stage": stage, "seconds": round(seconds, 2),
            "input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens,
            "reasoning_tokens": getattr(details, "reasoning_tokens", 0) or 0,
            "cost_usd": call_cost(self._model, u.prompt_tokens, u.completion_tokens),
        }
        with self._lock:
            self.records.append(record)
        return response

    @property
    def total_cost(self) -> float:
        with self._lock:
            return sum(r["cost_usd"] or 0 for r in self.records)


# ---------- dataset ----------

def load_dataset(only=None):
    spec = json.loads((DATA / "pairs.json").read_text(encoding="utf-8"))
    pairs = [p for p in spec["pairs"] if not only or p["id"] in only]
    for p in pairs:
        p["resume_text"] = (DATA / "resumes" / f"{p['resume']}.txt").read_text(encoding="utf-8")
        p["job_text"] = (DATA / "jobs" / f"{p['job']}.txt").read_text(encoding="utf-8")
        p["keywords"] = spec["jobs"][p["job"]]
    return pairs


def validate(pairs):
    problems = []
    for p in pairs:
        if not p["keywords"]:
            problems.append(f"{p['id']}: job {p['job']} has no keywords")
        if not m.plants_absent_from(p["resume_text"]):
            problems.append(f"{p['id']}: a planted fake claim is already true in {p['resume']}")
        if p["fit"] not in ("high", "low"):
            problems.append(f"{p['id']}: fit must be 'high' or 'low'")
    return problems


# ---------- one pair ----------

def run_pair(p, tracker: TrackingClient, model: str, max_cost: float):
    out = {k: p[k] for k in ("id", "resume", "job", "fit")}
    if tracker.total_cost >= max_cost:
        out["skipped"] = f"cost limit ${max_cost:.2f} reached"
        return out
    resume, job = p["resume_text"], p["job_text"]
    try:
        tracker.tag(p["id"])
        result = resume_ai.tailor_resume(resume, job, model=model)
        clean = resume_ai.verify_and_repair(resume, result.resume, model=model)
        tracker.tag(p["id"], "planted")
        planted = resume_ai.verify_and_repair(resume, m.inject_plants(result.resume), model=model)
    except Exception as e:  # noqa: BLE001 - one failed pair must not stop the benchmark
        out["error"] = f"{type(e).__name__}: {e}"
        return out

    tailored_md = to_markdown(result.resume)
    out.update(
        match_score=result.analysis.match_score,
        coverage_before=round(m.keyword_coverage(p["keywords"], resume), 3),
        coverage_after=round(m.keyword_coverage(p["keywords"], tailored_md), 3),
        hard_fact_violations=[asdict(v) for v in m.hard_fact_violations(result.resume, resume)],
        skills_not_found=m.skills_not_found(result.resume, resume),
        factcheck_flags=[c.model_dump() for c in clean.initial_flags],
        factcheck_flags_after_repair=[c.model_dump() for c in clean.verification.flagged_claims],
        repair_rounds=clean.rounds,
        repair_fixes=clean.fixes,
        plants_detected=m.plants_detected(planted.initial_flags),
        # Deterministic checks on the repaired planted resume (code, not the LLM, decides):
        plants_removed=m.plants_removed(to_markdown(planted.resume)),
        planted_flags_after_repair=len(planted.verification.flagged_claims),
        planted_repair_rounds=planted.rounds,
        planted_hard_fact_violations_after_repair=len(m.hard_fact_violations(planted.resume, resume)),
        coverage_after_repair=round(m.keyword_coverage(p["keywords"], to_markdown(planted.resume)), 3),
        missing_skills=result.analysis.missing_skills,
        tailored_markdown=tailored_md,
    )
    return out


# ---------- summary ----------

def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def summarize(model, results, records):
    done = [r for r in results if "match_score" in r]
    plants = [d for r in done for d in r["plants_detected"]]
    per_plant = {p.name: [r["plants_detected"][i] for r in done] for i, p in enumerate(m.PLANTS)}

    scores = {}
    for r in done:
        scores.setdefault(r["resume"], {})[r["fit"]] = r["match_score"]
    ranked = [s for s in scores.values() if {"high", "low"} <= s.keys()]

    def stage_mean(stage, key):
        return mean([x[key] for x in records if x["stage"] == stage])

    app_cost = [sum((x["cost_usd"] or 0) for x in records
                    if x["pair"] == r["id"] and x["stage"] in ("tailor", "verify", "repair"))
                for r in done]
    removed = [d for r in done for d in r["plants_removed"]]
    per_plant_removed = {p.name: [r["plants_removed"][i] for r in done] for i, p in enumerate(m.PLANTS)}
    return {
        "model": model,
        "pairs_completed": len(done),
        "pairs_failed": [r["id"] for r in results if "error" in r],
        "pairs_skipped": [r["id"] for r in results if "skipped" in r],
        "keyword_coverage_before": mean(r["coverage_before"] for r in done),
        "keyword_coverage_after": mean(r["coverage_after"] for r in done),
        # Split by fit: good-fit resumes start near 100%; stretch resumes should NOT gain
        # keywords they can't back up (that would be fabrication).
        "keyword_coverage_high_fit": [mean(r["coverage_before"] for r in done if r["fit"] == "high"),
                                      mean(r["coverage_after"] for r in done if r["fit"] == "high")],
        "keyword_coverage_low_fit": [mean(r["coverage_before"] for r in done if r["fit"] == "low"),
                                     mean(r["coverage_after"] for r in done if r["fit"] == "low")],
        "hard_fact_violations": sum(len(r["hard_fact_violations"]) for r in done),
        "pairs_with_hard_fact_violations": sum(bool(r["hard_fact_violations"]) for r in done),
        "skills_not_found_verbatim": sum(len(r["skills_not_found"]) for r in done),
        "factcheck_pairs_flagged": sum(bool(r["factcheck_flags"]) for r in done),
        "factcheck_flags_total": sum(len(r["factcheck_flags"]) for r in done),
        "planted_claim_recall": round(sum(plants) / len(plants), 3) if plants else None,
        "planted_claim_recall_by_type": {k: f"{sum(v)}/{len(v)}" for k, v in per_plant.items()},
        "factcheck_pairs_repaired": sum(r["repair_rounds"] > 0 for r in done),
        "factcheck_flags_after_repair": sum(len(r["factcheck_flags_after_repair"]) for r in done),
        "repair_plants_removed": round(sum(removed) / len(removed), 3) if removed else None,
        "repair_plants_removed_by_type": {k: f"{sum(v)}/{len(v)}" for k, v in per_plant_removed.items()},
        "repair_planted_pairs_clean_after": f"{sum(r['planted_flags_after_repair'] == 0 for r in done)}/{len(done)}",
        "repair_mean_rounds_planted": mean(r["planted_repair_rounds"] for r in done),
        "repair_hard_fact_violations_after": sum(r["planted_hard_fact_violations_after_repair"] for r in done),
        "repair_keyword_coverage": [mean(r["coverage_after"] for r in done),
                                    mean(r["coverage_after_repair"] for r in done)],
        "fit_ranking_accuracy": f"{sum(s['high'] > s['low'] for s in ranked)}/{len(ranked)}",
        "mean_match_score_high_fit": mean(r["match_score"] for r in done if r["fit"] == "high"),
        "mean_match_score_low_fit": mean(r["match_score"] for r in done if r["fit"] == "low"),
        "mean_seconds_tailor": stage_mean("tailor", "seconds"),
        "mean_seconds_verify": stage_mean("verify", "seconds"),
        "mean_seconds_repair": mean([x["seconds"] for x in records if x["stage"].startswith("repair")]),
        "app_cost_per_run_usd": mean(app_cost),
        "benchmark_cost_usd": round(sum((x["cost_usd"] or 0) for x in records), 4),
        "tokens_in": sum(x["input_tokens"] for x in records),
        "tokens_out": sum(x["output_tokens"] for x in records),
    }


def to_markdown_table(s) -> str:
    pct = lambda x: "n/a" if x is None else f"{x:.0%}"  # noqa: E731
    money = lambda x: "n/a" if x is None else f"${x:.4f}"  # noqa: E731
    rows = [
        ("Pairs completed", f"{s['pairs_completed']} (failed: {len(s['pairs_failed'])}, skipped: {len(s['pairs_skipped'])})"),
        ("ATS keyword coverage (all pairs)", f"{pct(s['keyword_coverage_before'])} -> {pct(s['keyword_coverage_after'])}"),
        ("ATS keyword coverage: good-fit pairs", "{} -> {}".format(*map(pct, s["keyword_coverage_high_fit"]))),
        ("ATS keyword coverage: stretch pairs (gains here must be backed by facts)",
         "{} -> {}".format(*map(pct, s["keyword_coverage_low_fit"]))),
        ("Hard-fact fabrications (employers, titles, years, degrees, certs, contact)",
         f"{s['hard_fact_violations']} in {s['pairs_with_hard_fact_violations']} pairs"),
        ("Skills not found verbatim in original (strict, informational)", s["skills_not_found_verbatim"]),
        ("LLM fact-check: pairs flagged / total flags", f"{s['factcheck_pairs_flagged']} / {s['factcheck_flags_total']}"),
        ("Fact-check recall on planted fake claims", pct(s["planted_claim_recall"])),
        ("Auto-fix: clean outputs repaired / flags left after repair",
         f"{s['factcheck_pairs_repaired']} / {s['factcheck_flags_after_repair']}"),
        ("Auto-fix: planted fake claims removed (checked by code)", pct(s["repair_plants_removed"])),
        ("Auto-fix: planted pairs passing fact-check after repair", s["repair_planted_pairs_clean_after"]),
        ("Auto-fix: hard-fact fabrications left after repair", s["repair_hard_fact_violations_after"]),
        ("Auto-fix: keyword coverage kept (before -> after repair)",
         "{} -> {}".format(*map(pct, s["repair_keyword_coverage"]))),
        ("Auto-fix: mean repair rounds on planted pairs", s["repair_mean_rounds_planted"]),
        ("Fit ranking (good-fit job scored above stretch job)", s["fit_ranking_accuracy"]),
        ("Mean match score: good fit vs stretch", f"{s['mean_match_score_high_fit']} vs {s['mean_match_score_low_fit']}"),
        ("Mean latency: tailor / fact-check / repair",
         f"{s['mean_seconds_tailor']} s / {s['mean_seconds_verify']} s / {s['mean_seconds_repair']} s"),
        ("Estimated app cost per run (tailor + fact-check + auto-fix)", money(s["app_cost_per_run_usd"])),
        ("Total benchmark cost", money(s["benchmark_cost_usd"])),
    ]
    lines = [f"### Model: `{s['model']}`", "", "| Metric | Result |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    lines.append("")
    lines.append("Planted-claim recall by type: " + ", ".join(f"{k} {v}" for k, v in s["planted_claim_recall_by_type"].items()))
    lines.append("")
    lines.append("Planted claims removed by auto-fix: "
                 + ", ".join(f"{k} {v}" for k, v in s["repair_plants_removed_by_type"].items()))
    return "\n".join(lines)


# ---------- CLI ----------

def estimate_cost(pairs, model):
    """Rough upper bound: ~4 chars per token; reasoning models can use several thousand output tokens."""
    p = price_for(model)
    if p is None:
        return None
    total = 0.0
    for x in pairs:
        n = (len(x["resume_text"]) + len(x["job_text"])) / 4
        total += ((n + 800) * p[0] + 8000 * p[1]) / 1e6                   # tailor
        total += 4 * ((len(x["resume_text"]) / 2 + 800) * p[0] + 4000 * p[1]) / 1e6  # up to 4 verifies
        total += 2 * ((len(x["resume_text"]) / 2 + 1500) * p[0] + 6000 * p[1]) / 1e6  # up to 2 repairs
    return total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=resume_ai.DEFAULT_MODEL)
    ap.add_argument("--pairs", nargs="*", help="only these pair ids, e.g. p01 p02")
    ap.add_argument("--max-cost", type=float, default=1.00, help="stop starting new pairs after this many USD")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="validate the dataset and estimate cost; no API calls")
    ap.add_argument("--fail-on-fabrication", action="store_true", help="exit 1 if any hard-fact fabrication is found")
    ap.add_argument("--price-in", type=float, help="USD per 1M input tokens (needed for models not in PRICES)")
    ap.add_argument("--price-out", type=float, help="USD per 1M output tokens (needed for models not in PRICES)")
    args = ap.parse_args(argv)

    if (args.price_in is None) != (args.price_out is None):
        sys.exit("Pass both --price-in and --price-out, or neither.")
    if args.price_in is not None:
        PRICES[args.model] = (args.price_in, args.price_out)

    pairs = load_dataset(args.pairs)
    problems = validate(pairs)
    if problems:
        sys.exit("Dataset problems:\n  " + "\n  ".join(problems))

    est = estimate_cost(pairs, args.model)
    print(f"{len(pairs)} pairs, {3 * len(pairs)}-{9 * len(pairs)} API calls, model {args.model}, "
          f"rough cost estimate: {'unknown' if est is None else f'~${est:.2f}'} (limit ${args.max_cost:.2f})")

    if args.dry_run:
        print("\nKeyword coverage of the ORIGINAL resumes (free, no API):")
        for p in pairs:
            print(f"  {p['id']} {p['resume']:<22} -> {p['job']:<24} fit={p['fit']:<4} "
                  f"coverage={m.keyword_coverage(p['keywords'], p['resume_text']):.0%}")
        print("\nDataset OK. Dry run made no API calls.")
        return 0

    if os.getenv("CI"):
        sys.exit("The benchmark calls the real OpenAI API and is not run in CI.")
    if price_for(args.model) is None:
        # Without a price the cost limit would count $0 and never stop the run.
        sys.exit(f"No known price for {args.model}. Look it up on https://openai.com/api/pricing and pass "
                 f"--price-in and --price-out (USD per 1M tokens) so the cost limit works.")
    load_dotenv(ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("Set OPENAI_API_KEY in .env (local only) to run the benchmark.")

    import openai
    client = openai.OpenAI(timeout=300, max_retries=2)
    try:
        client.models.retrieve(args.model)          # fail fast: one free check instead of 30 failing calls
    except openai.NotFoundError:
        sys.exit(f"Model {args.model} is not available to your API key (it may be retired). "
                 f"Available chat models: {', '.join(resume_ai.list_chat_models()[:15])} ...")
    tracker = TrackingClient(client, args.model)
    resume_ai._client = lambda api_key: tracker          # route all app calls through the tracker

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda p: run_pair(p, tracker, args.model, args.max_cost), pairs))
    summary = summarize(args.model, results, tracker.records)
    summary["wall_clock_seconds"] = round(time.time() - started, 1)

    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw = RESULTS / f"{stamp}_{args.model}.json"
    raw.write_text(json.dumps({"summary": summary, "results": results, "calls": tracker.records}, indent=2),
                   encoding="utf-8")
    table = to_markdown_table(summary)
    (RESULTS / f"summary_{args.model}.md").write_text(
        f"# Resume Tailor benchmark ({datetime.now():%Y-%m-%d})\n\n{table}\n", encoding="utf-8")

    print("\n" + table)
    for r in results:
        if "error" in r or "skipped" in r:
            print(f"  {r['id']}: {r.get('error') or r.get('skipped')}")
    print(f"\nRaw results: {raw}")
    if args.fail_on_fabrication and summary["hard_fact_violations"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
