"""Builds week11/02a_reliability_math.ipynb (run once by the instructors; students open the notebook).

    uv run --extra notebook python week11/make_reliability_notebook.py            # write it
    uv run --extra notebook python week11/make_reliability_notebook.py --execute  # write it with outputs
"""
import pathlib
import sys

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s): C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): C.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# 02a · The arithmetic of reliability

**Week 11.** No model runs in this notebook. It is the mathematics behind five sentences from the lecture, each as one picture:

1. A chain of steps is less reliable than any one of them.
2. Voting helps only if a single sample is right more than half the time.
3. Voting helps less than the formula says, because errors are correlated.
4. "Can it ever?" and "can I rely on it?" are different numbers.
5. A retry loop is worth exactly as much as its verifier.

Each section ends with a line to change and rerun. Run from the course folder after `uv sync --extra notebook`:

```
uv run --extra notebook jupyter lab week11/02a_reliability_math.ipynb
```
""")

code(r"""
from math import comb
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

pio.templates.default = "plotly_white"
FONT = dict(family="Helvetica, Arial, sans-serif", size=16)
COL = ["#3B6FB6", "#2A9D8F", "#E07A3F", "#D1495B", "#8E5BB5", "#111111"]

def layout(fig, title, x, y, **kw):
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, font=FONT, width=980, height=560,
                      hoverlabel=dict(font_size=15), margin=dict(l=70, r=30, t=70, b=60), **kw)
    return fig
print("ready")
""")

md(r"""
## 1 · Compounding: a chain is weaker than its links

An agent that takes $n$ steps, each right with probability $p$, gets all of them right with probability $p^n$ if the steps are independent. A step that is right 95% of the time sounds good. Ten of them in a row:
""")

code(r"""
n = np.arange(1, 31)
fig = go.Figure()
for p, c in zip([0.99, 0.95, 0.90, 0.80], COL):
    fig.add_trace(go.Scatter(x=n, y=p**n, mode="lines+markers", name=f"p = {p:.2f} per step",
                             line=dict(color=c, width=3), marker=dict(size=6),
                             hovertemplate="%{x} steps: %{y:.2f}<extra>p = " + f"{p:.2f}</extra>"))
fig.add_annotation(x=10, y=0.95**10, text=f"<b>0.95<sup>10</sup> = {0.95**10:.2f}</b>", showarrow=True, arrowhead=2,
                   ax=70, ay=-45, font=dict(size=17))
fig.add_hline(y=0.5, line_dash="dot", line_color="#888", annotation_text="coin flip", annotation_position="bottom right")
layout(fig, "probability that EVERY step of a chain is right", "number of steps in the chain", "P(all steps right)",
       yaxis=dict(range=[0, 1.02])).show()

for p in (0.99, 0.95, 0.90):
    half = int(np.ceil(np.log(0.5) / np.log(p)))
    print(f"p = {p:.2f}: the chain drops below a coin flip after {half} steps")
""")

md(r"""
**Reading it.** The quiz agent of Week 10 took three to five model calls per question. A literature agent takes twenty. The curve says why long agent runs need checkpoints: places where the state is verified and the chain starts again from a known-good point.

Real chains are **worse** than this: an early error does not just lower the odds, it poisons every later step that builds on it.

**Try:** how reliable must each step be for a 20-step chain to succeed 90% of the time? Change the number until the print says 0.90.
""")

code(r"""
p_step = 0.95          # <- change me
print(f"20 steps at p = {p_step}: P(all right) = {p_step**20:.2f}")
print(f"(answer: p = {0.9**(1/20):.4f})")
""")

md(r"""
## 2 · Voting: the majority of $k$ samples

Self-consistency: ask the same question $k$ times at temperature above zero and take the most common answer. If each sample is right with probability $p$, **independently**, the majority is right with probability

$$P_\text{majority}(p, k) = \sum_{j > k/2} \binom{k}{j}\, p^j (1-p)^{k-j}$$

This is the Condorcet jury theorem (1785), and the picture has one feature that matters more than the formula: every curve passes through the same point.
""")

code(r"""
def majority(p, k):
    return sum(comb(k, j) * p**j * (1 - p)**(k - j) for j in range(k // 2 + 1, k + 1))

p = np.linspace(0, 1, 201)
fig = go.Figure()
for k, c in zip([1, 3, 5, 9, 25], COL):
    fig.add_trace(go.Scatter(x=p, y=[majority(x, k) for x in p], mode="lines", name=f"k = {k}" + (" (one sample)" if k == 1 else ""),
                             line=dict(color=c, width=4 if k in (1, 5) else 2.5, dash="dash" if k == 1 else "solid"),
                             hovertemplate="p = %{x:.2f}: majority right %{y:.2f}<extra>k = " + f"{k}</extra>"))
fig.add_vline(x=0.5, line_dash="dot", line_color="#888")
fig.add_vrect(x0=0, x1=0.5, fillcolor="#D1495B", opacity=0.07, line_width=0)
fig.add_vrect(x0=0.5, x1=1, fillcolor="#2A9D8F", opacity=0.07, line_width=0)
fig.add_annotation(x=0.25, y=0.93, text="<b>voting makes it worse</b>", showarrow=False, font=dict(size=17, color="#D1495B"))
fig.add_annotation(x=0.75, y=0.07, text="<b>voting helps</b>", showarrow=False, font=dict(size=17, color="#2A9D8F"))
layout(fig, "probability that the majority vote is right (independent samples)", "p: probability one sample is right",
       "P(majority right)").show()

print("  p     k=1    k=3    k=5    k=9   k=25")
for x in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    print(f"{x:.2f}  " + "  ".join(f"{majority(x, k):.3f}" for k in (1, 3, 5, 9, 25)))
""")

md(r"""
**Reading it.** At $p = 0.6$, five votes lift you to 0.68 and twenty-five to 0.85: you pay five or twenty-five times the compute for that. At $p = 0.4$ the same five votes push you **down** to 0.32. Voting amplifies whatever the model already tends to do. So the first thing to measure is $p$, which is what the demo `02_self_consistency.py` prints.

**Try:** put in the $p$ your own laptop printed in class.
""")

code(r"""
my_p = 0.60            # <- the p from your run of 02_self_consistency.py
for k in (1, 3, 5, 9):
    print(f"k = {k}: majority right with probability {majority(my_p, k):.2f}   (cost: {k}x)")
""")

md(r"""
## 3 · Correlated errors: why real voting disappoints

The formula assumed independent samples. They are not: five samples from one model on one prompt share the same misreading of the question. A simple way to see what that does: with probability $\rho$ all $k$ samples fail or succeed **together** (a shared cause), and otherwise they are independent.

$$P = \rho \cdot p + (1 - \rho)\cdot P_\text{majority}(p, k)$$

At $\rho = 0$ this is section 2. At $\rho = 1$ the five samples are one sample, and voting buys nothing.
""")

code(r"""
k = 5
fig = go.Figure()
for rho, c in zip([0.0, 0.3, 0.6, 1.0], COL):
    y = [rho * x + (1 - rho) * majority(x, k) for x in p]
    fig.add_trace(go.Scatter(x=p, y=y, mode="lines", name=f"ρ = {rho:.1f}" + ("  (independent)" if rho == 0 else "  (one sample, five times)" if rho == 1 else ""),
                             line=dict(color=c, width=3, dash="dash" if rho == 1 else "solid"),
                             hovertemplate="p = %{x:.2f}: %{y:.2f}<extra>ρ = " + f"{rho:.1f}</extra>"))
layout(fig, f"majority of {k} samples, when errors share a cause with probability ρ", "p: probability one sample is right",
       "P(vote is right)").show()
print(f"at p = 0.70: " + ",  ".join(f"ρ={r:.1f}: {r * 0.7 + (1 - r) * majority(0.7, k):.2f}" for r in (0, 0.3, 0.6, 1)))
""")

md(r"""
**Reading it.** The gain from voting is the vertical gap between a curve and the dashed diagonal. Correlation closes the gap. This is the reason the lecture says *diverse* errors: voting across different prompts, different models or different methods beats voting across samples of one. It is also the reason a verifier that recomputes by a **different method** is worth more than a second opinion from the same model.
""")

md(r"""
## 4 · pass@k and pass^k: two questions, two numbers

Run a task $k$ times. Two things you can ask:

- **pass@k**: did it succeed **at least once**? $\;1 - (1-p)^k$. The right number when you can check the result and keep the good one.
- **pass^k**: did it succeed **every time**? $\;p^k$. The right number when it runs unattended and you take what it gives you.

At $k = 1$ they are the same number. Then they part ways.
""")

code(r"""
ks = np.arange(1, 11)
fig = go.Figure()
for pp, c in zip([0.9, 0.75, 0.5], COL):
    fig.add_trace(go.Scatter(x=ks, y=1 - (1 - pp)**ks, mode="lines+markers", name=f"pass@k, p = {pp}", line=dict(color=c, width=3),
                             hovertemplate="k = %{x}: %{y:.2f}<extra>pass@k, p = " + f"{pp}</extra>"))
    fig.add_trace(go.Scatter(x=ks, y=pp**ks, mode="lines+markers", name=f"pass^k, p = {pp}", line=dict(color=c, width=3, dash="dash"),
                             hovertemplate="k = %{x}: %{y:.2f}<extra>pass^k, p = " + f"{pp}</extra>"))
fig.add_annotation(x=3, y=0.75**3, text=f"<b>0.75<sup>3</sup> = {0.75**3:.2f}</b>", showarrow=True, arrowhead=2, ax=60, ay=35, font=dict(size=17))
layout(fig, "solid: succeeds at least once (pass@k)   ·   dashed: succeeds every time (pass^k)", "k: number of trials",
       "probability", yaxis=dict(range=[0, 1.02])).show()
print("p = 0.75:   " + "   ".join(f"k={k}: @{1 - 0.25**k:.2f} ^{0.75**k:.2f}" for k in (1, 3, 5, 10)))
""")

md(r"""
**Reading it.** An agent that is right three times out of four looks excellent by pass@3 (0.98) and poor by pass^3 (0.42). Both numbers are true. A paper or a product page that reports only the solid line is answering the easier question. The course harness prints both; the scoreboard in Week 10 was pass^3.
""")

md(r"""
## 5 · The verifier loop: a retry is worth what its checker is worth

Generate an answer, check it, and on a failed check try again, at most $N$ times. Three numbers describe the system:

- $p$: the generator is right on one attempt;
- $d$ (detection): the verifier rejects a **wrong** answer;
- $f$ (false alarm): the verifier rejects a **right** answer.

Each attempt ends one of three ways: a right answer accepted, $p(1-f)$; a wrong answer accepted, $(1-p)(1-d)$; or a rejection and another try, $r = pf + (1-p)d$.
""")

code(r"""
def loop_accuracy(p, d, f, N):
    "P(the answer that comes out is right) after at most N attempts; the last attempt is returned unverified."
    r = p * f + (1 - p) * d                                   # P(an attempt is rejected)
    accepted_right = sum(r**i * p * (1 - f) for i in range(N - 1))   # attempts 1 .. N-1 can be retried
    return accepted_right + r**(N - 1) * p                    # attempt N is returned whatever the verdict

VERIFIERS = [("programmatic recomputation  (d=1.00, f=0.00)", 1.00, 0.00, COL[1]),
             ("good judge                  (d=0.80, f=0.10)", 0.80, 0.10, COL[0]),
             ("weak judge                  (d=0.40, f=0.15)", 0.40, 0.15, COL[2]),
             ("'are you sure?'             (d=0.30, f=0.30)", 0.30, 0.30, COL[3]),
             ("no verifier                 (d=0.00, f=0.00)", 0.00, 0.00, COL[5])]
p_gen = 0.60
N = np.arange(1, 7)
fig = go.Figure()
for name, d, f, c in VERIFIERS:
    fig.add_trace(go.Scatter(x=N, y=[loop_accuracy(p_gen, d, f, int(n)) for n in N], mode="lines+markers", name=name,
                             line=dict(color=c, width=3, dash="dash" if d == 0 else "solid"), marker=dict(size=8),
                             hovertemplate="max %{x} attempts: %{y:.2f}<extra></extra>"))
layout(fig, f"accuracy of a generate-check-retry loop (generator right {p_gen:.0%} of the time)", "N: maximum attempts",
       "P(final answer is right)", yaxis=dict(range=[0.4, 1.02]), legend=dict(font=dict(family="Menlo, Consolas, monospace", size=13))).show()

print(f"generator alone: {p_gen:.2f}")
for name, d, f, _ in VERIFIERS:
    print(f"{name}   after 3 attempts: {loop_accuracy(p_gen, d, f, 3):.2f}")
""")

md(r"""
**Reading it.**

- A verifier that cannot be fooled turns a 60% generator into a 94% system in three attempts. That is the top curve, and it is why the lecture ranks verifiers: **recompute** beats **look up** beats **ask a model**.
- The "are you sure?" line is flat. A checker that rejects right and wrong answers at the same rate carries no information, and the loop goes nowhere. That is the finding of Huang et al. (2023) as arithmetic.
- The values of $d$ and $f$ here are illustrative. For your own judge they are measured numbers: `06_judge_calibration.py` prints the false-accept rate ($1 - d$) and the false-reject rate ($f$).

**Try:** put in the judge you calibrated in class.
""")

code(r"""
my_p, my_d, my_f = 0.60, 0.50, 0.10     # <- generator accuracy, 1 - false-accept rate, false-reject rate
for n in (1, 2, 3, 5):
    print(f"max {n} attempts: P(right) = {loop_accuracy(my_p, my_d, my_f, n):.2f}")
""")

md(r"""
## What to take from this

1. **$p^n$**: long chains fail. Verify at checkpoints.
2. **Majority vote**: helps above $p = 0.5$, hurts below. Measure $p$ first.
3. **Correlation**: samples of one model agree in their mistakes. Diversity is what makes a second opinion worth having.
4. **pass^k**: the number for anything you will not watch.
5. **The loop**: its ceiling is set by the verifier, so spend your effort there.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = pathlib.Path(__file__).with_name("02a_reliability_math.ipynb")
if "--execute" in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=300, kernel_name="python3").execute()
nbf.write(nb, out)
print("wrote", out, "(with outputs)" if "--execute" in sys.argv else "")
