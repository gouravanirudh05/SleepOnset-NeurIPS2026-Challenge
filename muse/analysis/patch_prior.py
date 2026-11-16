"""Patch trim_gate in a template / generated submission.py: optional trimmed-length prior ratio (trim["nratio"])."""
import sys
from pathlib import Path
REPL = [('''def trim_gate(proba, k, q_trim, lo, hi):''', '''def trim_gate(proba, k, q_trim, lo, hi, nratio=None):'''),
        ('''    to those lengths, weighted by P(trimmed)."""''', '''    to those lengths, weighted by P(trimmed). nratio[N - 1] (optional) reweights
    by the trimmed-recording length prior over the training prior."""'''),
        ('''    r = proba * ok
    if r.sum() <= 0:''', '''    r = proba * ok
    if nratio is not None:
        r = r * nratio[np.clip(Ntot.astype(int), 1, len(nratio)) - 1]
    if r.sum() <= 0:'''),
        ('''trim_gate(p_all, self.k, self.q_trim, self.trim["lo"], self.trim["hi"])''',
         '''trim_gate(p_all, self.k, self.q_trim, self.trim["lo"], self.trim["hi"],
                                  self.trim.get("nratio"))''')]
for f in map(Path, sys.argv[1:]):
    s = f.read_text()
    for a, b in REPL:
        assert s.count(a) == 1, (f, a[:40])
        s = s.replace(a, b)
    f.write_text(s); print("patched", f)
