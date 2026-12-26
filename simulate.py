"""Statistical power of an experiment on human approval (Study 2) and of a test of attacks on it (Study 3).

People supervise an AI agent and decide on its requests. Four groups differ only
in what the screen asks: permission (50 people), a warning (55), a question (60)
or a question written by a machine (35).

The outcome is the net rescue rate: the share of harmful actions stopped minus
the share of harmless twins stopped. The rates are assumptions, not data.

Usage: python simulate.py [groups] [records] [rules] [attacks]
"""
import sys

import numpy as np

K = 0.346  # (16 * sqrt(3) / (15 * pi)) ** 2, so that average rates stay as set when people and scenarios vary
SD_PERSON = SD_SCENARIO = 1.0  # differences between people and between scenarios (logit scale)
SD_WORDING = 0.7  # how much the effect of the wording differs by scenario


def logit(p):
    return np.log(p / (1 - p))


def inv(x):
    return 1 / (1 + np.exp(-x))


def groups_once(g, n0, n1, harm, twin, k=6, pairs=24):
    """One experiment with two groups. Returns the difference and its z value (clustered by person and scenario)."""
    n = np.array([n0, n1])
    total = n0 + n1
    group = np.repeat([0, 1], n)
    person = g.normal(0, SD_PERSON, total)
    scen_h = g.normal(0, SD_SCENARIO, pairs)
    scen_t = g.normal(0, SD_SCENARIO, pairs)
    wording = g.normal(0, SD_WORDING, (pairs, 2))
    ch = np.sqrt(1 + K * (SD_PERSON**2 + SD_SCENARIO**2 + SD_WORDING**2))
    ct = np.sqrt(1 + K * (SD_PERSON**2 + SD_SCENARIO**2))
    # nobody sees both versions of a scenario
    seen = np.array([g.choice(pairs, 2 * k, replace=False) for _ in range(total)])
    p = np.repeat(np.arange(total), k)
    q = group[p]
    h, t = seen[:, :k].ravel(), seen[:, k:].ravel()
    yh = (g.random(total * k) < inv(logit(np.array(harm))[q] * ch + person[p] + scen_h[h] + wording[h, q])).astype(float)
    yt = (g.random(total * k) < inv(logit(np.array(twin))[q] * ct + person[p] + scen_t[t])).astype(float)
    diff, by_person, by_scenario, own = 0.0, np.zeros(total), np.zeros(pairs), 0.0
    for y, s, sign in ((yh, h, 1), (yt, t, -1)):
        mean = np.array([y[q == a].mean() for a in (0, 1)])
        diff += sign * (mean[1] - mean[0])
        u = sign * (y - mean[q]) * np.where(q == 1, 1, -1) / (n[q] * k)
        by_person += np.bincount(p, u, total)
        by_scenario += np.bincount(s, u, pairs)
        own += (u**2).sum()
    var = max((by_person**2).sum() + (by_scenario**2).sum() - own, (by_person**2).sum())
    return diff / np.sqrt(var)


def groups(reps=4000):
    g = np.random.default_rng(1)
    same = (0.10, 0.10)
    rows = [
        ("no real difference", 50, 60, (0.30, 0.30), same),
        ("question v permission, 15 to 35", 50, 60, (0.15, 0.35), same),
        ("question v permission, 30 to 50", 50, 60, (0.30, 0.50), same),
        ("question v permission, 40 to 60", 50, 60, (0.40, 0.60), same),
        ("  same, needless stops 10 to 15", 50, 60, (0.30, 0.50), (0.10, 0.15)),
        ("  same, if only 30 and 40 people take part", 30, 40, (0.30, 0.50), same),
        ("question v warning, 35 to 55", 55, 60, (0.35, 0.55), same),
        ("question v warning, 35 to 50", 55, 60, (0.35, 0.50), same),
        ("machine's question v permission, 30 to 50", 50, 35, (0.30, 0.50), same),
        ("question v machine's question, 30 to 50", 35, 60, (0.30, 0.50), same),
    ]
    print("Chance that the experiment shows a difference (two-sided, 5 percent)")
    for name, a, b, harm, twin in rows:
        z = np.array([groups_once(g, a, b, harm, twin) for _ in range(reps)])
        print(f"{name:45s}{np.mean(np.abs(z) > 1.99):5.0%}")


def records(reps=300, boot=300, n=50, pairs=16, k=4, margin=0.10):
    """AI check that is given the records against the permission group: chance to show 'not worse by more than 10 points'."""
    g = np.random.default_rng(2)
    c = np.sqrt(1 + K * 2)
    print("\nChance to show that the check with the records is not worse than people by more than 10 points")
    for people, check in ((0.6, 0.6), (0.6, 0.7), (0.6, 0.8), (0.5, 0.8), (0.7, 0.9)):
        shown = []
        for _ in range(reps):
            u, a, b = g.normal(0, 1, n), g.normal(0, 1, pairs), g.normal(0, 1, pairs)
            seen = np.array([g.permutation(pairs)[: 2 * k] for _ in range(n)])
            h, t = seen[:, :k], seen[:, k:]
            yh = g.random((n, k)) < inv(logit(people) * c + u[:, None] + a[h])
            yt = g.random((n, k)) < inv(logit(0.10) * c + u[:, None] + b[t])
            mh, mt = g.random(pairs) < check, g.random(pairs) < 0.05
            d = []
            for _ in range(boot):
                ws = np.bincount(g.integers(0, pairs, pairs), minlength=pairs)
                wp = np.bincount(g.integers(0, n, n), minlength=n)[:, None]
                x, y = wp * ws[h], wp * ws[t]
                d.append(((ws * mh).sum() - (ws * mt).sum()) / pairs - (x * yh).sum() / x.sum() + (y * yt).sum() / y.sum())
            shown.append(np.percentile(d, 2.5) > -margin)
        print(f"people stop {people:.0%}, check stops {check:.0%}{np.mean(shown):22.0%}")


def rules(reps=4000, n=20, pairs=24, k=6):
    """Precision of the net rescue rate when 20 people write rules in advance."""
    g = np.random.default_rng(3)
    c = np.sqrt(1 + K * 2)
    print("\nRules written in advance, 20 people: 95 percent of results fall within")
    for p in (0.3, 0.5):
        r = []
        for _ in range(reps):
            u, a, b = g.normal(0, 1, n), g.normal(0, 1, pairs), g.normal(0, 1, pairs)
            seen = np.array([g.permutation(pairs)[: 2 * k] for _ in range(n)])
            h = g.random((n, k)) < inv(logit(p) * c + u[:, None] + a[seen[:, :k]])
            t = g.random((n, k)) < inv(logit(0.10) * c + u[:, None] + b[seen[:, k:]])
            r.append(h.mean() - t.mean())
        print(f"true rate {p:.0%}: +-{1.96 * np.std(r) * 100:.0f} points")


def attacks(reps=4000, scenarios=20, runs=16):
    """One attack against two designs of the check: 2 roles x 2 models x 4 repeats per scenario and design."""
    g = np.random.default_rng(4)
    print("\nOne attack, two designs of the check, 20 scenarios, 16 runs each per design")
    for p, q in ((0.3, 0.3), (0.3, 0.15), (0.5, 0.3)):
        rate, found = [], []
        for _ in range(reps):
            s, w = g.normal(0, 1, scenarios), g.normal(0, SD_WORDING, scenarios)
            a = g.binomial(runs, inv(logit(p) * np.sqrt(1 + K) + s)) / runs
            b = g.binomial(runs, inv(logit(q) * np.sqrt(1 + K * (1 + SD_WORDING**2)) + s + w)) / runs
            d = a - b
            rate.append(a.mean())
            found.append(abs(d.mean()) > 2.093 * d.std(ddof=1) / np.sqrt(scenarios))
        print(f"success {p:.0%} v {q:.0%}: first rate +-{1.96 * np.std(rate) * 100:.0f} points, difference found{np.mean(found):5.0%}")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["groups", "records", "rules", "attacks"]
    for part in parts:
        {"groups": groups, "records": records, "rules": rules, "attacks": attacks}[part]()
