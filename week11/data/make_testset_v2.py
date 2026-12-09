"""Regenerates testset_v2.json: 30 problems in 5 tiers, answers computed
programmatically (guaranteed correct), seeded, de-duplicated.

Why tiers: a code-executing agent never fails "multiply two numbers", so a
test set made only of those shows nothing. The tiers put the difficulty where
agents actually fail: in SETTING UP the problem, in units, in distractors,
and in facts that must be looked up (the agent gets the fact in the prompt
here; the Week 12 literature project retrieves it).

    python week11/data/make_testset_v2.py
"""
import json
import math
import pathlib
import random
import statistics

rng = random.Random(2026)
problems = []
seen = set()


def add(tier, question, answer):
    if question in seen:
        return False
    seen.add(question)
    problems.append({"id": f"t{len(problems) + 1:02d}", "tier": tier, "question": question,
                     "answer": float(f"{answer:.8g}") if isinstance(answer, float) else answer})
    return True


def until(n, fn):
    tries = 0
    k = 0
    while k < n and tries < 200:
        tries += 1
        k += bool(fn())


# ---- tier 1: compute (6): trivially right with a tool, wrong in the head
def t1():
    kind = rng.choice(["mul", "primes", "std"])
    if kind == "mul":
        a, b = rng.randint(10000, 99999), rng.randint(10000, 99999)
        return add("compute", f"What is {a} * {b}?", a * b)
    if kind == "primes":
        n = rng.choice([700, 1500, 2300, 4100]) + rng.randint(0, 99)
        sieve = [True] * n
        sieve[:2] = [False, False]
        for i in range(2, int(n ** 0.5) + 1):
            if sieve[i]:
                sieve[i * i::i] = [False] * len(sieve[i * i::i])
        return add("compute", f"What is the sum of all prime numbers below {n}?",
                   sum(i for i, p in enumerate(sieve) if p))
    xs = [rng.randint(1, 60) for _ in range(rng.randint(8, 12))]
    return add("compute", f"What is the population standard deviation of {xs}? Round to 4 decimals.",
               round(statistics.pstdev(xs), 4))


until(6, t1)


# ---- tier 2: setup (8): multi-step word problems where the arithmetic is easy
def t2():
    kind = rng.choice(["incubator", "halflife", "freefall_split", "dilution", "poisson", "compound"])
    if kind == "incubator":
        n_inc, trays, per = rng.choice([3, 4]), rng.choice([6, 8, 10]), rng.choice([12, 24, 48])
        par, mins = rng.choice([2, 4, 6]), rng.choice([3, 5, 10])
        samples = per * trays * (n_inc - 0.5)
        batches = math.ceil(samples / par)
        return add("setup", f"A lab has {n_inc} incubators. Each holds {trays} trays of {per} samples. "
                   f"One incubator is half full, the others are full. A machine processes {par} "
                   f"samples in parallel and takes {mins} minutes per batch. How many minutes of "
                   f"machine time are needed for all samples?", batches * mins)
    if kind == "halflife":
        hl, t = rng.choice([5.27, 8.02, 14.3, 30.17, 12.3]), rng.choice([20, 45, 60, 100])
        return add("setup", f"A radioactive source has a half-life of {hl} days. What percentage of its "
                   f"original activity remains after {t} days? Round to 2 decimals.",
                   round(100 * 0.5 ** (t / hl), 2))
    if kind == "freefall_split":
        h = rng.choice([45, 80, 125, 180])
        t_total = math.sqrt(2 * h / 9.8)
        t_half = math.sqrt(2 * (h / 2) / 9.8)
        return add("setup", f"An object is dropped from {h} m with g = 9.8 m/s^2. How many seconds does "
                   f"it take to fall the SECOND half of the distance? Round to 3 decimals.",
                   round(t_total - t_half, 3))
    if kind == "dilution":
        c0, v0, vf = rng.choice([2.0, 5.0, 10.0]), rng.choice([2, 5, 10]), rng.choice([50, 100, 250])
        n = rng.choice([2, 3])
        return add("setup", f"A {c0} M stock is diluted by taking {v0} mL and making it up to {vf} mL. "
                   f"This dilution step is repeated {n} times in series. What is the final "
                   f"concentration in micromolar (uM)?", round(c0 * (v0 / vf) ** n * 1e6, 6))
    if kind == "poisson":
        lam = rng.choice([2, 3, 4, 5])
        k = rng.choice([0, 1, 2])
        p = sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k + 1))
        return add("setup", f"A detector registers on average {lam} background events per minute. "
                   f"What is the probability of observing at most {k} events in one minute? "
                   f"Round to 4 decimals.", round(p, 4))
    p0, r, y, extra = rng.choice([1000, 2500]), rng.choice([3, 5, 7]), rng.choice([8, 10, 12]), rng.choice([100, 200])
    amount = p0 * (1 + r / 100) ** y + extra * sum((1 + r / 100) ** i for i in range(y))
    return add("setup", f"An account starts with {p0} and earns {r}% per year, compounded annually. At the "
               f"END of each year {extra} is deposited (the first deposit at the end of year 1). "
               f"What is the balance just after the deposit at the end of year {y}? Round to 2 decimals.",
               round(amount, 2))


until(8, t2)


# ---- tier 3: units (6): mixed units, the answer wanted in a specific unit
def t3():
    kind = rng.choice(["speed", "energy", "density", "pressure"])
    if kind == "speed":
        miles, h, m = rng.choice([120, 150, 200]), rng.choice([2, 3]), rng.choice([15, 30, 45])
        return add("units", f"A car travels {miles} miles in {h} hours {m} minutes. What is its average speed "
                   f"in kilometres per hour? Use 1 mile = 1.609344 km. Round to 1 decimal.",
                   round(miles * 1.609344 / (h + m / 60), 1))
    if kind == "energy":
        m_g, v_cm = rng.choice([250, 500, 750]), rng.choice([1200, 1800, 2400])
        return add("units", f"A {m_g} g object moves at {v_cm} cm/s. What is its kinetic energy in joules? "
                   f"Round to 3 decimals.", round(0.5 * (m_g / 1000) * (v_cm / 100) ** 2, 3))
    if kind == "density":
        m_mg, v_ul = rng.choice([450, 900, 1350]), rng.choice([250, 500, 750])
        return add("units", f"A sample of {m_mg} mg occupies {v_ul} microlitres. What is its density in "
                   f"g/cm^3? Round to 2 decimals.", round((m_mg / 1000) / (v_ul / 1000), 2))
    d_ft = rng.choice([33, 66, 99])
    return add("units", f"Seawater has density 1025 kg/m^3. What is the gauge pressure at a depth of "
               f"{d_ft} feet, in kilopascals? Use g = 9.81 m/s^2 and 1 ft = 0.3048 m. Round to 1 decimal.",
               round(1025 * 9.81 * d_ft * 0.3048 / 1000, 1))


until(6, t3)


# ---- tier 4: lookup (5): a fact given in the prompt as a "note" must be used
FACTS = [
    ("the speed of light is 299792458 m/s", "How many seconds does light take to travel 1 astronomical "
     "unit (149597870700 m)? Round to 2 decimals.", round(149597870700 / 299792458, 2)),
    ("1 electronvolt is 1.602176634e-19 J", "What is the energy in joules of a 2.5 MeV gamma ray? Give the "
     "answer in scientific notation with 4 significant figures.", 2.5e6 * 1.602176634e-19),
    ("Avogadro's number is 6.02214076e23 per mole", "How many molecules are in 0.25 mol of water? Give the "
     "answer in scientific notation with 4 significant figures.", 0.25 * 6.02214076e23),
    ("the Boltzmann constant is 1.380649e-23 J/K", "What is kT in electronvolts at 300 K, using "
     "1 eV = 1.602176634e-19 J? Round to 4 decimals.", round(1.380649e-23 * 300 / 1.602176634e-19, 4)),
    ("the half-life of carbon-14 is 5730 years", "A sample has 23% of its original carbon-14. How old is it "
     "in years? Round to the nearest year.", round(-5730 * math.log(0.23) / math.log(2))),
]
for fact, q, a in FACTS:
    add("lookup", f"Note: {fact}. {q}", a)


# ---- tier 5: distractor (5): irrelevant numbers in the prompt
def t5():
    kind = rng.choice(["counts", "trip", "titration"])
    if kind == "counts":
        src, bg, t = rng.choice([900, 1200, 2400]), rng.choice([150, 300, 600]), rng.choice([200, 300, 600])
        return add("distractor", f"A detector counts {src} events in {t} s with the source present and {bg} "
                   f"events in {t} s with the source removed. The detector is {rng.choice([14, 23])} cm "
                   f"from the source and was calibrated {rng.choice([3, 9])} days ago. What is the net source "
                   f"count rate in counts per second? Round to 3 decimals.", round((src - bg) / t, 3))
    if kind == "trip":
        d, v, stops = rng.choice([180, 240, 360]), rng.choice([60, 80, 90]), rng.choice([2, 3])
        return add("distractor", f"A field trip covers {d} km at an average driving speed of {v} km/h, with "
                   f"{stops} stops of 20 minutes each. The van has {rng.choice([7, 9])} seats and the fuel "
                   f"costs {rng.choice([1.8, 2.1])} per litre. What is the total trip time in hours? "
                   f"Round to 2 decimals.", round(d / v + stops * 20 / 60, 2))
    c_acid, v_base, c_base = rng.choice([0.1, 0.2]), rng.choice([12.5, 18.0, 25.0]), rng.choice([0.1, 0.15])
    v_acid = v_base * c_base / c_acid
    return add("distractor", f"In a titration, {v_base} mL of {c_base} M NaOH neutralises a sample of HCl of "
               f"concentration {c_acid} M. The burette was read at {rng.choice([21, 23])} C and the "
               f"indicator was phenolphthalein ({rng.choice([2, 3])} drops). What volume of the HCl sample, "
               f"in mL, was titrated? Round to 2 decimals.", round(v_acid, 2))


until(5, t5)

out = pathlib.Path(__file__).parent / "testset_v2.json"
out.write_text(json.dumps(problems, indent=1), encoding="utf-8")
from collections import Counter
print(f"wrote {len(problems)} problems to {out}: {dict(Counter(p['tier'] for p in problems))}")
