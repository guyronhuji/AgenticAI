"""Lecture demo 11.2: self-consistency (sample k chains, majority vote) and
thinking as the other way to buy test-time compute.

Greedy and voting run on the BARE model (no tools, no thinking mode): the model
must reason in text, which is where greedy decoding stumbles and voting helps.
The thinking variant runs on the AGENT model, since the bare one cannot think. Costs are
printed because the reliability study (05) plots them.

    python week11/02_self_consistency.py
    python week11/02_self_consistency.py --temp 1.5      # noisier samples: p drops, and so does the vote
    python week11/02_self_consistency.py --k 9           # more voters
"""
import argparse
import pathlib
import re
import sys
from collections import Counter
from math import comb

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from common import trace  # noqa: E402
from common.llm import chat, model_for  # noqa: E402

PROBLEM = (
    "A lab has 3 incubators. Each incubator holds 8 trays, each tray holds "
    "24 samples. One incubator is half full, the other two are full. "
    "Processing one batch takes 5 minutes on a machine that handles 4 "
    "samples in parallel. How many minutes of machine time are needed for "
    "all samples? Think step by step, then give the final line as "
    "'ANSWER: <number>'.")
TRUTH = 600.0   # 24*8*2.5 = 480 samples; 120 batches of 4; *5 min
# Tolerant on purpose: small models write "ANSWER: 600.", "**ANSWER:** 600" or "ANSWER: 600'."
ANSWER_RE = re.compile(r"ANSWER\s*:?[\s*$`'\"]*([-+]?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)


def normalize(raw):
    """'600', '600.0' and '600.' are one vote; anything unparseable is no vote."""
    try:
        return f"{float(raw.replace(',', '').rstrip('.')):g}"
    except (AttributeError, ValueError):
        return None


def run(temperature, think=False, model="bare"):
    r = chat([{"role": "user", "content": PROBLEM}], temperature=temperature, think=think, model=model)
    m = ANSWER_RE.findall(r.content or "")
    return (normalize(m[-1]) if m else None), r.completion_tokens


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5, help="number of samples to vote over")
    ap.add_argument("--temp", type=float, default=0.8, help="sampling temperature of the voters")
    args = ap.parse_args()
    k = args.k
    print(f"greedy and voting: {model_for('bare')} (bare)   thinking: {model_for('agent')} (agent)\n")
    with trace.run("self_consistency"):
        a, tok = run(0.0)
        print(f"--- greedy (T=0), single shot ---\nanswer: {a}   cost: {tok} tokens")

        print(f"\n--- self-consistency: {k} samples at T={args.temp:g} ---")
        votes, cost = [], 0
        for i in range(k):
            a, tok = run(args.temp)
            votes.append(a)
            cost += tok
            print(f"sample {i + 1}: {a}")
        counted = Counter(v for v in votes if v is not None).most_common()
        if not counted:
            print(f"majority vote: none (no sample produced an ANSWER line)   cost: {cost} tokens")
        elif len(counted) > 1 and counted[0][1] == counted[1][1]:
            tied = ", ".join(v for v, n in counted if n == counted[0][1])
            print(f"majority vote: TIE between {tied} ({counted[0][1]}/{k} votes each)   cost: {cost} tokens")
        else:
            print(f"majority vote: {counted[0][0]}  ({counted[0][1]}/{k} votes)   cost: {cost} tokens")

        # what the vote is worth, from this run's own numbers
        def right(v):
            try:
                return abs(float(v) - TRUTH) < 0.5
            except (TypeError, ValueError):
                return False
        p = sum(right(v) for v in votes) / k
        maj = sum(comb(k, j) * p**j * (1 - p)**(k - j) for j in range(k // 2 + 1, k + 1))
        print(f"p (fraction of single samples correct) = {p:.2f}  ->  if errors were independent, "
              f"a {k}-vote majority is right with probability {maj:.2f}")
        print("    (p > 0.5: voting helps.  p < 0.5: voting makes it WORSE.  And errors are rarely independent.)")

        a, tok = run(0.0, think=True, model="agent")
        print(f"\n--- thinking ON (T=0), single shot, AGENT model ---\nanswer: {a}   cost: {tok} tokens")

    print(f"\n(ground truth: {TRUTH:g}. Three ways to spend compute: more samples, more "
          "thinking tokens, or (next demo) a verifier. 05_reliability_study.py plots all of them.)")
