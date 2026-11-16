"""Template streaming dev blocks == training-side cv_gru.dev_reference (cum, ep, pep)."""
import importlib.util, sys
import numpy as np, torch
sys.path.insert(0, "/home/gourav-anirudh/Desktop/Sleep/Sleep_Onset/muse")
from mlib import OFFICIAL
sys.path.insert(0, str(OFFICIAL))
import cv_gru
from features import window_features
spec = importlib.util.spec_from_file_location("tmpl", "/home/gourav-anirudh/Desktop/Sleep/Sleep_Onset/muse/submission_v5_template.py")
src = open(spec.origin).read()
feats = open("/home/gourav-anirudh/Desktop/Sleep/Sleep_Onset/muse/features.py").read()
src = src.replace("# <<FEATURES>>", feats[feats.index("import numpy as np"):].replace("import numpy as np\n", "", 1)).replace("# <<STACK>>", "")
mod = type(sys)("tmpl"); exec(compile(src, "tmpl", "exec"), mod.__dict__)
class Rec(torch.nn.Module):
    def __init__(self, K): super().__init__(); self.K, self.seen = K, []
    def forward(self, x, k, h=None):
        self.seen.append(x[0, 0].numpy().copy()); return torch.zeros(1, 1, self.K), h
rng = np.random.default_rng(0)
X = rng.normal(0, 20, (20, 4, 640))
d = 210; mu, sd = rng.normal(size=d), rng.uniform(0.5, 2, d)
edges = np.r_[np.arange(0, 121, 5), [1801]].astype(float); K = len(edges) - 1
for modes in (["cum"], ["cum", "ep"], ["cum", "pep"]):
    net = Rec(K)
    g = {"dev": modes, "nets": [net], "head": "class", "K": K, "S": mod.spread_matrix(edges), "mu": mu, "sd": sd, "src": []}
    sm = mod.StreamModel([g], {}, 128.0, [0, 1, 2, 3], "cpu", None)
    for i in range(len(X)):
        sm.predict(X[i:i + 1])
    V = (window_features(X, 128.0) - mu) / sd
    ref = np.concatenate([V] + [V - cv_gru.dev_reference(V, m) for m in modes], 1)
    print(modes, "max |stream - training| =", np.abs(np.array(net.seen) - ref).max())
