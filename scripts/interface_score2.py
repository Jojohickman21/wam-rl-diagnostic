"""Score Stage 2 (log.md 2026-11-29): s2k decides, s2l is the live-target control, v3n and the scripts are references.

    python scripts/interface_score2.py
"""
from pathlib import Path

import numpy as np

D1, D2 = Path("runs/diagnostics/iface/s1"), Path("runs/diagnostics/iface/s2")
TASKS, ARMS = ("F", "H", "T0", "T1"), ("C0", "C2", "N2", "H2", "K", "K2")
FLOOR = {"F": 0.85, "H": 0.85, "T1": 0.85, "T0": 0.65}


def rows(arm, task, who):
    p = D2 / f"{arm}_{task}_{who}.npz"
    return np.load(p if p.exists() else D1 / p.name)["rows"]  # stage 1 files: H, T0, T1 have their own stops already


def fa(r):
    return ((r[:, 0] > 0) & (r[:, 1] >= 0.9)).mean()


def seeds(arm, task, exp, f=fa):
    return np.array([f(rows(arm, task, f"{exp}_{s}")) for s in (1, 2, 3)])


for t in TASKS:
    for arm in ARMS:
        line = []
        for exp in ("s2k", "s2l", "v3n"):
            v = seeds(arm, t, exp)
            line.append(f"{exp} {v.mean():.3f} [{' '.join(f'{x:.3f}' for x in v)}] spill {seeds(arm, t, exp, lambda r: r[:, 2].mean()).mean():.3f}")
        print(f"{t:3s} {arm:3s} " + " | ".join(line) + f" | direct {fa(rows(arm, t, 'direct')):.3f} staged2 {fa(rows(arm, t, 'staged2')):.3f}")
for exp in ("s2k", "s2l"):
    ok = True
    for t in TASKS:
        c0, k, ref = seeds("C0", t, exp), seeds("K", t, exp), seeds("C0", t, "v3n")
        spill = seeds("K", t, exp, lambda r: r[:, 2].mean()).mean()
        checks = dict(drop=bool((c0 - k).max() <= 0.10 + 1e-9), floor=bool(k.mean() >= FLOOR[t] - 1e-9), spill=bool(spill <= 0.10 + 1e-9),
                      c0=bool(c0.mean() >= ref.mean() - (0.10 if t == "T0" else 0.05) - 1e-9))
        ok &= all(checks.values())
        print(f"{exp} {t}: C0 {c0.mean():.3f} (v3n {ref.mean():.3f}), K {k.mean():.3f}, worst seed drop {(c0 - k).max():+.3f}, spill {spill:.3f} {checks}")
    wins = {t: bool(seeds("K", t, exp).mean() >= max(fa(rows("K", t, m)) for m in ("direct", "staged2")) + 0.05) for t in TASKS}
    print(f"{exp} {'GATE' if exp == 's2k' else 'same limits, not deciding'}: {'PASS' if ok else 'FAIL'}; claim gate {wins} {'PASS' if sum(wins.values()) >= 3 else 'FAIL'}")
