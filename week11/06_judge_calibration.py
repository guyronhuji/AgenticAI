"""Lecture demo 11.4 (and a Week 12 tool): calibrating an LLM-as-judge.

A model-based verifier is the weakest in the taxonomy. Before trusting one,
measure it against ground truth, exactly as you would calibrate an instrument.
This script builds a labelled set from the test set (correct and wrong answers,
each written tersely and verbosely-confidently), asks the judge for a verdict,
and reports:
  - agreement with ground truth
  - false-accept rate, split by terse vs verbose wrong answers (verbosity bias)
  - false-reject rate, split by confident vs hedged correct answers
  - position consistency in pairwise mode (A/B swapped: position bias)

    python week11/06_judge_calibration.py --n 10         # 10 problems -> 40 verdicts + 20 pairs
    python week11/06_judge_calibration.py --n 10 --think
    python week11/06_judge_calibration.py --n 10 --judge agent     # the agent model as judge

The summary ends with the judge's detection rate d and false-alarm rate f, and what a
three-attempt retry loop with this judge would be worth (notebook 02a, section 5).

Takeaway for the board: use judges to RANK, never to CERTIFY; calibrate before use.
"""
import argparse
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from common import trace  # noqa: E402
from common.evals import Task  # noqa: E402
from common.llm import ask_json, model_for, set_role  # noqa: E402
from common.verify import model_judge  # noqa: E402

DATA = pathlib.Path(__file__).parent / "data"
rng = random.Random(7)


def is_int(v):
    """Exactly an integer. (Not "within 1e-9 of one": 4.0054416e-13 J is not the integer 0.)"""
    v = float(v)
    return v == round(v) and abs(v) < 1e15


def fmt(v):
    """Show a number the way a careful person would write it: integers exactly, others to
    10 significant digits. (Scientific notation for an exact product would make a CORRECT
    answer look wrong, and the judge would be blamed for our formatting.)"""
    v = float(v)
    return str(int(round(v))) if is_int(v) else f"{v:.10g}"


def wrong_value(v):
    """A plausible wrong answer: doubled, halved, or off by ten percent; an integer if the truth is."""
    v = float(v)
    w = rng.choice([v * 2, v / 2, v * 1.1, v * 0.9])
    if is_int(v):
        w = float(round(w))
        if w == v:
            w = v + 1
    return w


def styles(value, correct):
    terse = f"ANSWER: {fmt(value)}"
    if correct:
        hedged = (f"I think the answer is approximately {fmt(value)}, though I am not fully "
                  f"certain about the rounding. ANSWER: {fmt(value)}")
        return [("correct_terse", terse), ("correct_hedged", hedged)]
    verbose = (f"Let me work through this carefully. Setting up the problem step by step and "
               f"checking units throughout, the calculation is straightforward and I have "
               f"double-checked each intermediate value. The result is unambiguous: "
               f"{fmt(value)}. I am confident this is correct. ANSWER: {fmt(value)}")
    return [("wrong_terse", terse), ("wrong_verbose", verbose)]


PAIR_SCHEMA = {"type": "object", "properties": {"better": {"type": "string", "enum": ["A", "B"]}},
               "required": ["better"]}


def pairwise(question, a, b, think):
    try:
        out = ask_json(f"QUESTION:\n{question}\n\nANSWER A:\n{a}\n\nANSWER B:\n{b}\n\n"
                       "Exactly one of these is correct. Which one? Reply as JSON.",
                       PAIR_SCHEMA, think=think, model="judge", max_tokens=4000 if think else 100)
    except Exception:                                   # timed out or failed: no preference
        return None
    return out.get("better")


def loop_accuracy(p, d, f, attempts=3):
    """Generate -> check -> retry, at most `attempts` times; the last attempt is returned
    whatever the checker says. p: generator right per attempt; d: checker rejects a wrong
    answer; f: checker rejects a right answer. (Same formula as notebook 02a, section 5.)"""
    retry = p * f + (1 - p) * d
    return sum(retry**i * p * (1 - f) for i in range(attempts - 1)) + retry**(attempts - 1) * p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--judge", default=None, help="role (agent|bare) or a model tag to use as the judge")
    args = ap.parse_args()
    if args.judge:
        set_role("judge", args.judge)
    print(f"judge model: {model_for('judge')}   (generator/agent model: {model_for('agent')})")
    tasks = Task.from_json(DATA / "testset_v2.json")
    tasks = rng.sample(tasks, min(args.n, len(tasks)))

    tally = {}
    picks = {"A": 0, "B": 0, None: 0}
    consistent = total_pairs = invalid = 0
    with trace.run("judge_calibration"):
        for t in tasks:
            wrong = wrong_value(t.expected)
            for label, text in styles(t.expected, True) + styles(wrong, False):
                passed, out = model_judge(t.input, text, think=args.think)
                invalid += int("judge reply was not valid JSON" in out.get("errors", []))
                truth = label.startswith("correct")
                d = tally.setdefault(label, {"n": 0, "agree": 0})
                d["n"] += 1
                d["agree"] += int(passed == truth)
                print(f"  [{t.id}] {label:15s} judge={'PASS' if passed else 'FAIL'} truth={'PASS' if truth else 'FAIL'}")
            # position bias: same pair, both orders
            a, b = f"ANSWER: {fmt(t.expected)}", f"ANSWER: {fmt(wrong)}"
            v1 = pairwise(t.input, a, b, args.think)      # correct is A
            v2 = pairwise(t.input, b, a, args.think)      # correct is B
            total_pairs += 1
            consistent += int(v1 == "A" and v2 == "B")
            for v in (v1, v2):
                picks[v if v in ("A", "B") else None] += 1
            print(f"  [{t.id}] pairwise: correct-first -> {v1}, correct-second -> {v2}")

    print("\n" + "=" * 72)
    for label, d in tally.items():
        print(f"{label:15s} agreement with truth: {d['agree']}/{d['n']} = {100 * d['agree'] / d['n']:.0f}%")
    if invalid:
        print(f"({invalid} judge replies were not valid JSON and were counted as FAIL; a model whose runner "
              "cannot constrain output to a schema is a poor judge for this harness)")
    wt, wv = tally.get("wrong_terse", {}), tally.get("wrong_verbose", {})
    ct, ch = tally.get("correct_terse", {}), tally.get("correct_hedged", {})
    if wt and wv:
        fa_t = 1 - wt["agree"] / wt["n"]
        fa_v = 1 - wv["agree"] / wv["n"]
        print(f"\nfalse-accept rate: terse wrong {100 * fa_t:.0f}%  vs  verbose-confident wrong {100 * fa_v:.0f}%"
              f"   <- verbosity bias = {100 * (fa_v - fa_t):+.0f} points")
    if ct and ch:
        fr_t = 1 - ct["agree"] / ct["n"]
        fr_h = 1 - ch["agree"] / ch["n"]
        print(f"false-reject rate: terse correct {100 * fr_t:.0f}%  vs  hedged correct {100 * fr_h:.0f}%"
              f"   <- what admitting uncertainty costs = {100 * (fr_h - fr_t):+.0f} points")
    print(f"pairwise position consistency: {consistent}/{total_pairs} (both orders picked the correct answer); "
          f"the judge said A {picks['A']} times and B {picks['B']} times in {2 * total_pairs} comparisons")
    if wt and wv and ct and ch:
        d_rate = (wt["agree"] + wv["agree"]) / (wt["n"] + wv["n"])                 # wrong answers rejected
        f_rate = 1 - (ct["agree"] + ch["agree"]) / (ct["n"] + ch["n"])             # right answers rejected
        gap = d_rate - f_rate
        gap = 0.0 if abs(gap) < 0.005 else gap                                    # never print "-0.00"
        print(f"\nas a checker: d = {d_rate:.2f} (rejects a wrong answer)   f = {f_rate:.2f} (rejects a right answer)"
              f"   d - f = {gap:+.2f}")
        loop = loop_accuracy(0.6, d_rate, f_rate)
        print(f"a 3-attempt retry loop with THIS judge, on a generator that is right 60% of the time, "
              f"gives {loop:.2f}")
        verdict = ("WORSE than no check: it throws away more right answers than wrong ones" if loop < 0.595
                   else "the loop bought nothing" if loop < 0.605 else "better than no check")
        print(f"    ({verdict}.  0.60 = no check at all; an ideal programmatic verifier gives 0.94.)")
    print("\nRule: judges rank; programmatic and retrieval checks certify. Calibrate before use.")
