"""Evaluate new CV runs against SD11 under gate v2: single, added, and swapped for a member.
    python h8_add.py new1[,new2] [member_to_swap]"""
import sys
from g_lib import *
SD11 = SD9 + ["fp_reve_dev_sd_mir", "lat_reve_dev_sd_mir"]
new = sys.argv[1].split(",")
swap = sys.argv[2] if len(sys.argv) > 2 else None
def ev(S):
    return per_rec(pool(S, "oof")), per_rec(pool(S, "test"), "test")
base, bt = ev(SD11)
print(f"SD11: OOF {base.mean():.3f} test {bt.mean():.3f}")
for n in new:
    r, rt = ev([n]); print(f"{n} alone (gated): OOF {r.mean():.3f} test {rt.mean():.3f}")
cands = {"+new": SD11 + new}
if swap:
    cands["swap"] = [m for m in SD11 if m != swap] + new
for nm, S in cands.items():
    r, rt = ev(S); d = r - base; lo, hi = boot_ci(d)
    print(f"{nm}: OOF {r.mean():.3f} d {d.mean():+.3f} [{lo:+.2f},{hi:+.2f}] test {rt.mean():.3f}")
