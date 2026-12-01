"""Score interface_probe.py's Stage 1 files against the gates in log.md (2026-11-29).

    python scripts/interface_score.py <deciding exp> [secondary exp ...]
"""
import re
import sys
from pathlib import Path

import numpy as np

D, TASKS, ARMS = Path("runs/diagnostics/iface/s1"), ("F", "H", "T0", "T1"), ("C0", "C1", "C2", "N1", "N2", "G1", "H1", "H2", "T1h", "K")
FLOOR = {"F": 0.85, "H": 0.85, "T1": 0.85, "T0": 0.65}


def rows(arm, task, who):
    p = D / f"{arm}_{task}_{who}.npz"
    return np.load(p)["rows"] if p.exists() else None


def forearm(r):
    return (r[:, 0] > 0) & (r[:, 1] >= 0.9)


def seeds(arm, task, exp, f):
    got = [rows(arm, task, f"{exp}_{s}") for s in (1, 2, 3)]
    return None if any(g is None for g in got) else np.array([f(g) for g in got])


fa, sp = (lambda r: forearm(r).mean()), (lambda r: r[:, 2].mean())
rng = np.random.default_rng(0)
for exp in sys.argv[1:]:
    print(f"\n=== {exp}{' (deciding)' if exp == sys.argv[1] else ' (secondary)'}: forearm-only success, mean [seeds], spill")
    for t in TASKS:
        for arm in ARMS:
            v = seeds(arm, t, exp, fa)
            if v is None:
                continue
            c0 = seeds("C0", t, exp, fa)
            scripts = "  ".join(f"{m} {fa(rows(arm, t, m)):.3f}" for m in ("direct", "staged2") if rows(arm, t, m) is not None)
            extra = ""
            if t == "F":
                ov = np.concatenate([g[g[:, 0] > 0, 4] for g in (rows(arm, t, f"{exp}_{s}") for s in (1, 2, 3))])
                extra = f" overshoot median {100 * np.median(ov):.1f} cm" if len(ov) else ""
            to = seeds(arm, t, exp, lambda r: r[:, 3].mean())
            print(f"{t:3s} {arm:4s} {v.mean():.3f} [{' '.join(f'{x:.3f}' for x in v)}] drop {c0.mean() - v.mean():+.3f} "
                  f"max seed drop {(c0 - v).max():+.3f} | spill {seeds(arm, t, exp, sp).mean():.3f} timeout {to.mean():.3f} | {scripts}{extra}")
    # V1 second half: C0 on new scenes vs the policy's normal eval
    for t in TASKS:
        normal = [float(re.search(r"forearm-only ([\d.]+)", open(f"runs/diagnostics/v3_evals/{exp}_{s}_{t}.txt").read())[1]) for s in (1, 2, 3)]
        d = seeds("C0", t, exp, fa).mean() - np.mean(normal)
        print(f"V1b {t}: {d:+.3f} {'ok' if abs(d) <= (0.10 if t == 'T0' else 0.05) else 'FAIL'}")
    drops = [(seeds("C0", t, exp, fa) - seeds("C1", t, exp, fa)).mean() for t in TASKS]
    print("V2 C1 drops", np.round(drops, 3), "ok" if sum(d >= 0.20 for d in drops) >= 3 else "FAIL")
    ok = True
    for t in TASKS:
        c0, k, s = seeds("C0", t, exp, fa), seeds("K", t, exp, fa), seeds("K", t, exp, sp).mean()
        checks = dict(drop=bool((c0 - k).max() <= 0.10 + 1e-9), floor=bool(k.mean() >= FLOOR[t] - 1e-9), spill=bool(s <= 0.10 + 1e-9))
        ok &= all(checks.values())
        print(f"K {t}: {k.mean():.3f} from {c0.mean():.3f}, worst seed drop {(c0 - k).max():+.3f}, spill {s:.3f} -> {checks}")
    print("K verdict:", "PASS" if ok else "FAIL")
    wins = [seeds("K", t, exp, fa).mean() >= max(fa(rows("K", t, m)) for m in ("direct", "staged2")) + 0.05 for t in TASKS]
    print("claim gate (RL >= best script + 0.05 under K):", dict(zip(TASKS, map(bool, wins))), "PASS" if sum(wins) >= 3 else "FAIL")
    print("T1h drops:", {t: round(float((seeds("C0", t, exp, fa) - seeds("T1h", t, exp, fa)).mean()), 3) for t in ("H", "T0")})
