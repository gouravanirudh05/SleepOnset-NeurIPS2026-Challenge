"""Add / swap candidate groups into the sd9 ensemble under trim gate v2 (paired bootstrap on OOF)."""
import sys
from g_lib import *
base = list(SD9)
a0, b0 = per_rec(pool(base, "oof")), per_rec(pool(base, "test"), "test")
print(f"sd9 (gate {GATE}): OOF {a0.mean():.2f} | test {b0.mean():.2f}", flush=True)
for c in sys.argv[1:]:
    names = list(base)
    if c.startswith("swap:"):
        for pair in c[5:].split(","):
            o, n = pair.split(">"); names[names.index(o)] = n
    else:
        names += c.split("+")
    a, b = per_rec(pool(names, "oof")), per_rec(pool(names, "test"), "test"); lo, hi = boot_ci(a - a0)
    print(f"{c:70s} OOF {a.mean():.2f} (Δ {a.mean()-a0.mean():+.2f} [{lo:+.2f},{hi:+.2f}]) | test {b.mean():.2f}", flush=True)
