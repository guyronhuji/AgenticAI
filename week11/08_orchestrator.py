"""Lecture demo 11.8: one agent with every tool, against an orchestrator with sub-agents.

Last week's Front Desk routed each question to ONE specialist, and broke on the
question that needed both. An orchestrator fixes that by planning: it splits the
question into sub-tasks, hands each to a worker with a FRESH context and one
tool, and combines what comes back. This script runs the same question both
ways and prints what the decomposition bought and what it cost.

    single agent    one loop, two tools (search_corpus + run_python_tool)
    orchestrator    1 planning call (schema-constrained)
                    + one worker per sub-task: fresh context, ONE tool, returns a short result
                    + 1 synthesis call

    python week11/08_orchestrator.py
    python week11/08_orchestrator.py "your own question about the corpus"
    python week11/08_orchestrator.py --model bare      # the small model: does the plan survive?

What decomposition buys: context isolation (a worker never sees the other
worker's search results, so its window stays small), specialization (one tool,
one job), privilege separation (the worker that reads documents cannot run
code: see 07_prompt_injection.py). What it costs: more model calls, more tokens,
and a plan that can be wrong before any work starts.

The rule for the board: a multi-agent system has to beat ONE well-prompted agent
with numbers, at comparable compute, or it does not ship.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from common import trace  # noqa: E402
from common.agent import MATH_SYSTEM, run_agent  # noqa: E402
from common.llm import ask, ask_json, model_for, set_role  # noqa: E402
from common.retrieval import Index, make_search_tool  # noqa: E402
from common.tools import ToolRegistry, run_python_tool  # noqa: E402

CORPUS = pathlib.Path(__file__).resolve().parents[1] / "week10" / "data" / "corpus"
QUESTION = ("How many more BLEU points did the Transformer score on English-to-French than on "
            "English-to-German, and what is that difference as a percentage of the English-to-German score?")
# 41.8 - 28.4 = 13.4 BLEU;  13.4 / 28.4 = 47.2 %

# ------------------------------------------------------------ single agent
SINGLE_SYSTEM = (
    "You answer questions about a document corpus. ALWAYS call search_corpus first; call it "
    "again with different words if the passages do not contain what you need. Use "
    "run_python_tool for any arithmetic. Cite passage ids in brackets. If the corpus does "
    "not contain the answer, say exactly: The sources do not contain this.")


def single_agent(question, index):
    tools = ToolRegistry()
    tools.register(make_search_tool(index, k=3, mode="hybrid"))
    tools.register(run_python_tool)
    return run_agent(question, tools, SINGLE_SYSTEM, max_steps=8)


# ------------------------------------------------------------ orchestrator
PLAN_SCHEMA = {
    "type": "object",
    "properties": {"subtasks": {"type": "array", "items": {
        "type": "object",
        "properties": {"worker": {"type": "string", "enum": ["literature", "compute"]},
                       "task": {"type": "string"}},
        "required": ["worker", "task"]}}},
    "required": ["subtasks"],
}

PLANNER_PROMPT = """You are an orchestrator. Split the question into the smallest list of sub-tasks, in the order they must be done. Do not answer the question.

Two workers exist, and each sees ONLY its own sub-task:
literature  can search a corpus of research-paper summaries. Give it ONE fact to find, stated completely.
compute     has a Python interpreter and no access to the corpus. Give it arithmetic. It will be told the results of the earlier sub-tasks.

Use at most 4 sub-tasks. Question: """

LITERATURE_SYSTEM = (
    "You find one fact in a corpus of research papers. ALWAYS call search_corpus first; call it "
    "again with different words if needed. Reply in ONE sentence that states the fact with its "
    "number and the passage id in brackets. If the corpus does not contain it, say exactly: "
    "The sources do not contain this.")

SYNTH_PROMPT = """Answer the question using ONLY the results of the sub-tasks below. Keep the passage ids in brackets. If a sub-task failed, say what is missing instead of guessing.

Question: {question}

Sub-task results:
{results}"""


def orchestrate(question, index, verbose=True):
    """Plan -> workers (fresh context each) -> synthesize. Returns (text, calls, tokens)."""
    plan = ask_json(PLANNER_PROMPT + question, PLAN_SCHEMA)
    subtasks = [s for s in (plan.get("subtasks") or []) if isinstance(s, dict) and s.get("task")][:4]
    trace.log("plan", question=question, subtasks=subtasks)
    calls, tokens, results = 1, 0, []
    if verbose:
        print(f"[plan] {len(subtasks)} sub-tasks")
    for n, st in enumerate(subtasks, start=1):
        worker, task = st.get("worker"), st["task"]
        tools = ToolRegistry()
        if worker == "compute":
            tools.register(run_python_tool)
            known = "\n".join(f"- {r}" for r in results) or "- (nothing yet)"
            r = run_agent(f"{task}\n\nResults of earlier sub-tasks:\n{known}", tools, MATH_SYSTEM, max_steps=5)
        else:
            tools.register(make_search_tool(index, k=3, mode="hybrid"))
            r = run_agent(task, tools, LITERATURE_SYSTEM, max_steps=6)
        out = (r.text or "(no result)").strip().replace("\n", " ")
        results.append(f"[{worker}] {task} -> {out}")
        calls += r.calls
        tokens += r.tokens
        trace.log("subtask", n=n, worker=worker, task=task, result=out, calls=r.calls, tokens=r.tokens)
        if verbose:
            print(f"  {n}. [{worker}] {task}\n     -> {out[:160]}")
    if not subtasks:
        return "(the planner produced no sub-tasks)", calls, tokens
    text = ask(SYNTH_PROMPT.format(question=question, results="\n".join(results)))
    return text.strip(), calls + 1, tokens


def cost(path):
    """Read the cost of a run off its trace: model calls, total tokens, and the largest prompt any
    single call saw (the context-isolation number)."""
    calls = [e for e in trace.read(path) if e["kind"] == "llm_call"]
    return {"calls": len(calls),
            "tokens": sum((e.get("prompt_tokens") or 0) + (e.get("completion_tokens") or 0) for e in calls),
            "peak": max((e.get("prompt_tokens") or 0 for e in calls), default=0)}


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--model" in argv:
        i = argv.index("--model"); set_role("agent", argv[i + 1]); del argv[i:i + 2]
    question = " ".join(argv) if argv else QUESTION
    index = Index.from_folder(CORPUS)
    print(f"model: {model_for('agent')}   corpus: {len(index.chunks)} chunks")
    print("Q:", question, "\n")

    print("=== A. single agent, two tools ===")
    with trace.run("single_agent", announce=False) as t:
        r = single_agent(question, index)
    a = cost(t.path)
    print((r.text or "").strip()[:500], "\n")

    print("=== B. orchestrator + workers ===")
    with trace.run("orchestrator", announce=False) as t:
        text, _, _ = orchestrate(question, index)
    b = cost(t.path)
    print("\n" + text[:500], "\n")

    print(f"{'':28s}{'model calls':>12s}{'total tokens':>14s}{'largest single prompt':>24s}")
    print(f"{'A. single agent':28s}{a['calls']:>12d}{a['tokens']:>14d}{a['peak']:>24d}")
    print(f"{'B. orchestrator + workers':28s}{b['calls']:>12d}{b['tokens']:>14d}{b['peak']:>24d}")
    if not argv:
        print("\n(expected: 13.4 BLEU points, which is 47.2% of the English-to-German score of 28.4)")
    print("Which one was right? Which cost more? The 'largest single prompt' column is what context "
          "isolation buys; the 'model calls' column is what it costs.")
    print("Traces: uv run python common/view_trace.py --latest   (the plan is the PLAN event)")
