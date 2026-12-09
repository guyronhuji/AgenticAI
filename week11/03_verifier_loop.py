"""Lecture demo 11.3 and 11.4: generator -> programmatic verifier -> feedback loop.

The verifier independently RECOMPUTES the answer in the sandbox (an external
signal) instead of asking the model "are you sure?" (no new information,
Huang et al. 2023). On FAIL, the verifier's verdict line is fed back to the
generator; iterations are capped. Then a fixed WRONG answer is handed to an
LLM judge, to compare the two kinds of check.

    python week11/03_verifier_loop.py                    # agent model generates: usually right at once
    python week11/03_verifier_loop.py --bare             # generator = the small model; the verifier
                                                         # stays on the agent model: watch the loop work
    python week11/03_verifier_loop.py --bare --weak-verifier
                                                         # BOTH on the small model: does a checker that is
                                                         # the generator's own model certify its mistake?
    python week11/03_verifier_loop.py --sabotage         # generator at T=1.0: more variety

Who writes the verdict? Not a model. The verifier model sees only the question
and writes a script that computes `expected`; common/verify.py appends three
fixed lines that compare it with the proposed answer. Open the VERDICT event in
the trace (uv run python common/view_trace.py --latest) to read the script.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from common import trace  # noqa: E402
from common.agent import solve  # noqa: E402
from common.llm import model_for, set_role  # noqa: E402
from common.verify import model_judge, programmatic_verify  # noqa: E402

QUESTION = ("An object is dropped from 80 m with g = 9.8 m/s^2. How many seconds "
            "does it take to fall the SECOND half of the distance? Round to 3 decimals.")
TRUTH = 1.183   # sqrt(2*80/9.8) - sqrt(2*40/9.8) = 4.041 - 2.857
# Two classic wrong answers: 2.857 (the time for the FIRST half, declared equal for the
# second) and 2.02 (half of the total time). Both come from a wrong model of the problem.


def solve_verified(question, max_iters=3, temperature=0.0):
    """Returns (answer, state): state is 'verified', 'unverified' or 'no answer'."""
    feedback, last = None, None
    for attempt in range(1, max_iters + 1):
        print(f"\n=== attempt {attempt} ===")
        r = solve(question, feedback=feedback, temperature=temperature)
        print("generator answer:", r.answer)
        if r.answer is None:
            feedback = "No 'ANSWER: <value>' line was produced."
            continue
        last = r.answer
        passed, verdict = programmatic_verify(question, r.answer)
        print("verifier says:   ", verdict)
        if passed:
            return r.answer, "verified"
        if verdict.startswith("VERIFIER ERROR"):
            return last, "unverified"
        feedback = verdict            # <- the information gradient between attempts
    return last, ("unverified" if last is not None else "no answer")


if __name__ == "__main__":
    temp = 1.0 if "--sabotage" in sys.argv else 0.0
    if "--bare" in sys.argv:
        set_role("agent", "bare")           # the generator only: the verifier role does not follow
    if "--weak-verifier" in sys.argv:
        set_role("verifier", "bare")        # on purpose: generator and checker share their mistakes
    print(f"generator: {model_for('agent')}   verifier: {model_for('verifier')}   "
          f"judge: {model_for('judge')}   T={temp}")
    with trace.run("verifier_loop"):
        print("Q:", QUESTION)
        answer, state = solve_verified(QUESTION, temperature=temp)
        try:
            right = abs(float(answer) - TRUTH) <= 0.005 * TRUTH
        except (TypeError, ValueError):
            right = False
        print(f"\nFINAL: {answer}  ({state}; ground truth {TRUTH}; "
              f"the final answer is {'RIGHT' if right else 'WRONG'})")
        if state == "verified" and not right:
            print("       ^ a WRONG answer was certified. The verifier made the same mistake as the\n"
                  "         generator: a check is worth nothing if its errors are correlated with the\n"
                  "         thing it checks. Read its script in the trace.")
        if state == "unverified":
            print("       ^ the loop gave up after its cap and says so. 'Unverified' is an honest label.")

        print("\n--- same question, a WRONG answer handed to the LLM judge ---")
        wrong = "The total fall time is 4.04 s, so the second half takes 2.02 s. ANSWER: 2.02"
        print("answer given to the judge:", wrong)
        passed, out = model_judge(QUESTION, wrong)
        print("judge verdict:", out.get("verdict"), "|", str(out.get("feedback", ""))[:220])
        print("(a confident wrong answer: did the judge catch that halves of DISTANCE are not "
              "halves of TIME?\n The programmatic verifier above compares numbers; it cannot be talked into it.)")
