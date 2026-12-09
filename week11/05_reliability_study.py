"""Week 11 exercise: the reliability study.

Runs the math agent on week11/data/testset_v2.json (30 problems, 5 tiers) in
four configurations, 3 trials each, and plots accuracy and pass^3 against
compute. The lesson of the plot: reliability is bought with compute, and the
four ways of paying (more tokens of thinking, more samples, a verifier, or
nothing) buy different amounts.

  a_direct        one agent run per problem
  b_thinking      same, with the model's thinking mode on
  c_vote_k5       self-consistency: 5 samples at T=0.8, majority vote
  d_verifier      programmatic verifier loop, max 3 iterations

    python week11/05_reliability_study.py --sample 5 --trials 1   # demo: one problem per tier (minutes)
    python week11/05_reliability_study.py --sample 10 --trials 2  # the exercise: two per tier (20 to 40 min)
    python week11/05_reliability_study.py                         # full run: 30 problems x 3 trials (an hour or more)
    python week11/05_reliability_study.py --configs a_direct,d_verifier
    python week11/05_reliability_study.py --model bare   # the small model: the curve is steeper
                                                         # (its config b has no thinking to switch on)

Outputs, in week11/results/: results_<config>.csv (every trial), summary.csv,
accuracy_vs_compute.png, and a per-tier breakdown printed at the end.
"""
import argparse
import csv
import pathlib
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from common import trace  # noqa: E402
from common.agent import solve  # noqa: E402
from common.evals import Task, numeric_grader, plot_accuracy_vs_compute, run_eval  # noqa: E402
from common.llm import model_for, set_role  # noqa: E402
from common.verify import self_consistent_solve, solve_with_verification  # noqa: E402

DATA = pathlib.Path(__file__).parent / "data"
CONFIGS = {
    "a_direct": lambda q: solve(q),
    "b_thinking": lambda q: solve(q, think=True),
    "c_vote_k5": lambda q: self_consistent_solve(q, k=5),
    "d_verifier": lambda q: solve_with_verification(q, max_iters=3),
}


def per_tier(res):
    acc = defaultdict(lambda: [0, 0])
    for r in res.rows:
        acc[r["tier"]][0] += r["ok"]
        acc[r["tier"]][1] += 1
    return {t: c / n for t, (c, n) in acc.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="first N problems only")
    ap.add_argument("--sample", type=int, default=None,
                    help="N problems spread evenly over the five tiers (use this, not --n, for a short run)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--testset", default=str(DATA / "testset_v2.json"))
    ap.add_argument("--model", default=None, help="role name (agent|bare) or a tag for the generator")
    args = ap.parse_args()
    if args.model:
        set_role("agent", args.model)
    print(f"agent model: {model_for('agent')}   verifier (config d): {model_for('verifier')}")

    tasks = Task.from_json(args.testset)
    if args.sample:                                   # round-robin over tiers, in file order: reproducible
        by_tier = defaultdict(list)
        for t in tasks:
            by_tier[t.meta.get("tier", "?")].append(t)
        picked, i = [], 0
        while len(picked) < min(args.sample, len(tasks)):
            for tier in sorted(by_tier):
                if i < len(by_tier[tier]) and len(picked) < args.sample:
                    picked.append(by_tier[tier][i])
            i += 1
        tasks = picked
    tasks = tasks[: args.n]
    print(f"{len(tasks)} problems x {args.trials} trials x {len(args.configs.split(','))} configurations")
    out = pathlib.Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    summaries, tiers = [], {}
    with trace.run("reliability_study"):
        for name in args.configs.split(","):
            print(f"\n### config: {name}")
            res = run_eval(tasks, CONFIGS[name], numeric_grader, trials=args.trials, name=name)
            res.to_csv(out / f"results_{name}.csv")
            summaries.append(res.summary())
            tiers[name] = per_tier(res)

    print("\n" + "=" * 72)
    for s in summaries:
        pk = [k for k in s if k.startswith("pass^")][0]
        print(f"{s['config']:12s} acc={100 * s['accuracy']:5.1f}%  {pk}={100 * s[pk]:5.1f}%  "
              f"calls={s['mean_calls']:.1f}  tokens={s['mean_tokens']:.0f}  secs={s['mean_secs']:.1f}")
    print("\nper tier (accuracy):")
    all_tiers = sorted({t for d in tiers.values() for t in d})
    print(f"{'':12s}" + "".join(f"{t:>12s}" for t in all_tiers))
    for name, d in tiers.items():
        print(f"{name:12s}" + "".join(f"{100 * d.get(t, 0):11.0f}%" for t in all_tiers))

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)
    plot_accuracy_vs_compute(summaries, out / "accuracy_vs_compute.png")
    print(f"\nwrote summary.csv and accuracy_vs_compute.png in {out}")
