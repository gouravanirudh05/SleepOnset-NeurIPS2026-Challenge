"""Frozen pretrained EEG-encoder embeddings of every Muse window (no fine-tuning).

Each 5-s window (TP9, AF7, AF8, TP10; 128 -> 200 Hz, z-scored per channel,
clipped at 15, as for the fine-tuned REVE) goes through a pretrained encoder;
the patch tokens are mean-pooled per channel. Because the encoder never sees
the labels, train, val and test embeddings are equally out-of-sample.

Writes ``<ARR>/emb_<enc>_{train,val,test}.npy`` float16 (N, 4, D):
REVE-base D = 512, CBraMod D = 200.

    python muse/embed_frozen.py --enc reve|cbramod [--threads 16]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import ARR, load  # noqa: E402

CH = ["TP9", "AF7", "AF8", "TP10"]


def prep(x):
    x = F.interpolate(x.float(), size=1000, mode="linear", align_corners=False)
    m, s = x.mean(-1, keepdim=True), x.std(-1, keepdim=True).clamp_min(1e-3)
    return ((x - m) / s).clamp(-15, 15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", choices=["reve", "cbramod"], required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--bs", type=int, default=256)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    import braindecode.models as M
    if args.enc == "reve":
        net = M.REVE.from_pretrained("brain-bzh/reve-base", n_outputs=2, n_chans=4, n_times=1000,
                                     sfreq=200, chs_info=None)
        net.default_pos = net.get_positions(CH)
    else:
        net = M.CBraMod.from_pretrained("braindecode/cbramod-pretrained", n_outputs=2, n_chans=4,
                                        n_times=1000, sfreq=200)
    net.eval()
    for split in ("train", "val", "test"):
        d = load(split)
        sig = d["sig"]
        out, t0 = [], time.time()
        W = np.concatenate([sig[:, o:o + int(n) * 640].reshape(4, int(n), 640).transpose(1, 0, 2)
                            for o, n in zip(d["rec_off"], d["rec_n"])])
        with torch.inference_mode():
            for i in range(0, len(W), args.bs):
                x = prep(torch.as_tensor(np.nan_to_num(W[i:i + args.bs]), dtype=torch.float32))
                f = net(x, return_features=True)
                f = f["features"] if isinstance(f, dict) else f
                f = f.reshape(len(x), 4, -1, f.shape[-1]).mean(2)       # (B, 4, D): pool patches
                out.append(f.half().numpy())
        E = np.concatenate(out)
        np.save(ARR / f"emb_{args.enc}_{split}.npy", E)
        print(f"{split}: {E.shape} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
