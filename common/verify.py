"""Verification building blocks (Week 11).

Three verifier types, in decreasing order of trust:
  programmatic_verify   independent recomputation in the sandbox (highest trust);
                        a model writes the route, fixed code writes the verdict
  (retrieval-based)     see week11/04_citation_verifier.py
  model_judge           a second model pass with a rubric (lowest trust; use to
                        rank, never to certify)

Plus the two reliability patterns the reliability study (week11/05) measures:
  self_consistent_solve   sample k answers at T>0, majority vote
  solve_with_verification generator -> verifier -> feedback loop, capped
"""
from __future__ import annotations

from collections import Counter

from common import trace
from common.agent import AgentResult, solve
from common.llm import ask_json, chat
from common.sandbox import run_python

VERIFY_CODE_PROMPT = """You are an independent verifier. Write a short standalone \
Python script that solves the problem below FROM SCRATCH. Use a different method \
or a library where possible. Write plain top-level code, not a function, and make \
the last line `expected = <the final numeric value>`. Do not print anything and do \
not judge any answer: a fixed comparison is appended to your script by the harness.

Problem: {question}

Reply with ONLY the Python code. No backticks, no commentary."""

# Models like to wrap their work in a function (def solve(): ... expected = ...), which
# leaves `expected` inside the function where the comparison cannot see it. This prelude
# records the last value any function gave a local variable named `expected`; the
# comparison uses it only when the script did not define `expected` at the top level.
CAPTURE_PRELUDE = """import sys as _sys
_captured, _me = {}, _sys._getframe().f_code.co_filename
def _watch(frame, event, arg):
    if event == "return" and frame.f_code.co_filename == _me and "expected" in frame.f_locals:
        _captured["expected"] = frame.f_locals["expected"]
_sys.setprofile(_watch)
"""
CAPTURE_EPILOGUE = """
_sys.setprofile(None)
if "expected" not in globals() and "expected" in _captured:
    expected = _captured["expected"]
"""

# The verdict is NOT written by a model. These three lines are appended to whatever the
# verifier model wrote; `proposed` is the generator's number, which the verifier model never saw.
VERDICT_LINES = """
proposed = {answer}
ok = abs(expected - proposed) <= max(1e-9, 0.005 * abs(expected))
print("PASS" if ok else f"FAIL: independent recomputation gives {{expected}}")
"""


# What the last programmatic_verify() call cost. The verifier is not free: the reliability
# study adds this to the bill of the "verifier" configuration.
LAST_VERIFY_USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}


def _strip_fences(code):
    """Models wrap code in ``` fences and sometimes add a sentence before or after.
    Keep what is inside the first fenced block if there is one; else drop fence lines."""
    code = code or ""
    if code.count("```") >= 2:
        inside = code.split("```")[1]
        first, _, rest = inside.partition("\n")
        return rest if first.strip().lower() in ("python", "py", "python3", "") else inside
    return "\n".join(l for l in code.splitlines() if not l.strip().startswith("```"))


def _drop_model_verdict(code):
    """If the model wrote its own comparison or verdict anyway, remove it: only ours counts."""
    keep = []
    for line in code.splitlines():
        s = line.strip()
        if s.startswith(("proposed =", "proposed=", "ok =", "ok=")):
            continue
        if s.startswith("print(") and ("PASS" in s or "FAIL" in s):
            continue
        keep.append(line)
    return "\n".join(keep)


def _last_line(out):
    lines = [l for l in (out or "").strip().splitlines() if l.strip()]
    return lines[-1].strip() if lines else ""


def programmatic_verify(question, answer, model="verifier"):
    """Returns (passed, verdict_line). One model call + one sandbox run.

    The verifier model sees ONLY the question: not the generator's reasoning or code, and not
    even its answer, so it cannot be anchored on it. It writes a script that computes
    `expected`; fixed code (VERDICT_LINES) compares that with the proposed answer and prints
    the verdict. `model` is a role or a tag; the default role 'verifier' stays on the agent
    model even when a demo points the generator at the small one.

    If the verifier's own script does not run, it gets one more try; after that the result
    is (False, "VERIFIER ERROR: ..."): a check that could not be made is not a FAIL of the answer."""
    try:
        proposed = float(str(answer).replace(",", ""))
    except ValueError:
        return False, f"FAIL: proposed answer {answer!r} is not numeric"
    verdict, code, out = "", "", ""
    usage = LAST_VERIFY_USAGE
    usage.update(calls=0, prompt_tokens=0, completion_tokens=0)
    messages = [{"role": "user", "content": VERIFY_CODE_PROMPT.format(question=question)}]
    for temperature in (0.0, 0.7):
        reply = chat(messages, model=model, temperature=temperature)
        usage["calls"] += 1
        usage["prompt_tokens"] += reply.prompt_tokens
        usage["completion_tokens"] += reply.completion_tokens
        code = _drop_model_verdict(_strip_fences(reply.content))
        out = run_python(CAPTURE_PRELUDE + code + CAPTURE_EPILOGUE
                         + VERDICT_LINES.format(answer=repr(proposed)), timeout=15)
        verdict = _last_line(out)
        if verdict.startswith(("PASS", "FAIL")):
            break
        # the second try is told what went wrong with the first (never the proposed answer)
        messages = messages[:1] + [
            {"role": "assistant", "content": code},
            {"role": "user", "content": "That script did not run: " + _last_line(out)[:200]
             + "\nWrite it again as plain top-level code ending with `expected = ...`."
             " Reply with ONLY the Python code."}]
    else:
        verdict = "VERIFIER ERROR: the verifier's own script did not run (" + _last_line(out)[:160] + ")"
    passed = verdict.startswith("PASS")
    trace.log("verdict", verifier="programmatic", passed=passed, output=verdict[:500],
              code=code[:1500], proposed=proposed)
    return passed, verdict


def solve_with_verification(question, max_iters=3, **solve_kwargs) -> AgentResult:
    """Generator -> verifier loop. The verifier's output is the external signal
    fed back to the generator; iterations are capped."""
    totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    feedback, result = None, AgentResult()
    for it in range(1, max_iters + 1):
        result = solve(question, feedback=feedback, **solve_kwargs)
        for k in totals:
            totals[k] += getattr(result, k)
        if result.answer is None:
            feedback = "No 'ANSWER: <value>' line was produced."
            continue
        passed, out = programmatic_verify(question, result.answer)
        for k in totals:                              # the verifier's own call(s) and tokens
            totals[k] += LAST_VERIFY_USAGE[k]
        if passed:
            result.stopped = f"verified@{it}"
            break
        if out.startswith("VERIFIER ERROR"):          # the check itself broke: stop, say so
            result.stopped = "unverified (verifier error)"
            break
        feedback = out
    else:
        result.stopped = "unverified"
    for k, v in totals.items():
        setattr(result, k, v)
    return result


def _normalize(ans):
    try:
        return f"{float(ans):.6g}"
    except (TypeError, ValueError):
        return None


def self_consistent_solve(question, k=5, temperature=0.8, **solve_kwargs) -> AgentResult:
    """Sample k solutions at T>0, majority-vote the final answers."""
    agg = AgentResult()
    votes = []
    for _ in range(k):
        r = solve(question, temperature=temperature, **solve_kwargs)
        agg.calls += r.calls
        agg.prompt_tokens += r.prompt_tokens
        agg.completion_tokens += r.completion_tokens
        n = _normalize(r.answer)
        if n is not None:
            votes.append(n)
    if votes:
        winner, count = Counter(votes).most_common(1)[0]
        agg.answer, agg.text = winner, f"votes={votes}"
        agg.stopped = f"vote {count}/{k}"
    trace.log("vote", votes=votes, winner=agg.answer)
    return agg


# ------------------------------------------------------ model-based judge --
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
        "errors": {"type": "array", "items": {"type": "string"}},
        "feedback": {"type": "string"},
    },
    "required": ["verdict", "errors", "feedback"],
}

JUDGE_SYSTEM = """You are a verifier. You will be given a QUESTION and a proposed \
ANSWER. Your job is to find errors, not to be agreeable. Check, in order: \
(1) are the numerical steps correct? recompute them; (2) are units consistent; \
(3) does the final answer address the question; (4) are cited facts supported. \
Do not rewrite the answer. Only verify. Reply as JSON."""


def model_judge(question, answer, think=False):
    """LLM-as-judge with a structured verdict. Weakest verifier in the taxonomy:
    self-preference, verbosity and position biases, and no new information.
    Week 11's 06_judge_calibration.py measures how much to trust it."""
    # max_tokens: a small model asked for JSON can get stuck emitting whitespace forever;
    # a verdict needs far fewer than 400 tokens, and a cut-off reply is counted as a FAIL below.
    try:
        out = ask_json(f"QUESTION:\n{question}\n\nPROPOSED ANSWER:\n{answer}",
                       JUDGE_SCHEMA, system=JUDGE_SYSTEM, think=think, model="judge",
                       max_tokens=4000 if think else 400)
    except Exception as e:                              # the model server timed out or failed
        out = {"error": f"{type(e).__name__}: {e}"}
    if out.get("verdict") not in ("PASS", "FAIL"):      # unparseable reply: count it as a FAIL, visibly
        out = {"verdict": "FAIL", "errors": ["judge reply was not valid JSON"], "feedback": str(out)[:300]}
    passed = out["verdict"] == "PASS"
    trace.log("verdict", verifier="model_judge", passed=passed, output=out)
    return passed, out
