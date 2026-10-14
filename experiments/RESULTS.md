# Results (Kaggle GPU runs + local spectral model)

| Config | Params | Seeds: test bMAE (mean ± sd) | Seed-ensemble val / test bMAE | Seed-ensemble test W-bMAE |
|---|---|---|---|---|
| attnsleep | 0.48M | 122.0 ± 1.7 (n=3) | 117.0 / 120.7 | 62.4 |
| attnsleep_ce | 0.48M | 120.9 ± 1.8 (n=3) | 116.3 / 120.1 | 60.9 |
| cbramod | 4.93M | 117.4 ± 1.1 (n=3) | 115.3 / 116.6 | 67.4 |
| deepsleepnet | 12.31M | 123.0 ± 1.4 (n=3) | 118.4 / 122.0 | 62.9 |
| final_train | 69.30M | 114.1 ± 0.6 (n=5) | 116.3 / 113.7 | 62.4 |
| final_train_uniformsoup | 69.30M | 113.9 ± 0.0 (n=1) | 116.6 / 113.9 | 62.5 |
| final_trainval | 69.30M | 112.1 ± 0.6 (n=5) | 108.3 / 112.0 | 61.8 |
| final_trainval_uniformsoup | 69.30M | 112.2 ± 0.0 (n=1) | 108.9 / 112.2 | 62.0 |
| reve | 69.30M | 112.8 ± 2.8 (n=3) | 111.3 / 112.5 | 60.6 |
| reve_amp_llrd | 69.30M | 114.7 ± 2.7 (n=5) | 113.6 / 113.5 | 63.8 |
| reve_amp_llrd_greedysoup | 69.30M | 113.8 ± 0.0 (n=1) | 112.9 / 113.8 | 64.2 |
| reve_amp_llrd_uniformsoup | 69.30M | 113.3 ± 0.0 (n=1) | 114.4 / 113.3 | 63.5 |
| reve_llrd | 69.30M | 113.9 ± 2.3 (n=5) | 113.9 / 112.4 | 62.7 |
| reve_llrd_greedysoup | 69.30M | 114.4 ± 0.0 (n=1) | 113.3 / 114.4 | 63.5 |
| reve_llrd_uniformsoup | 69.30M | 112.5 ± 0.0 (n=1) | 114.4 / 112.5 | 62.6 |
| reve_lora | 70.38M | 113.9 ± 5.8 (n=3) | 112.4 / 112.6 | 64.3 |
| reve_lora_greedysoup | 70.38M | 108.8 ± 0.0 (n=1) | 111.9 / 108.8 | 62.9 |
| reve_lora_uniformsoup | 70.38M | 111.1 ± 0.0 (n=1) | 111.6 / 111.1 | 63.8 |
| usleep | 2.48M | 122.7 ± 2.7 (n=3) | 115.2 / 119.3 | 62.0 |
| spectral LogReg (local) | <0.01M | — | 115.6 / 117.3 | 64.9 |
| reve_lora_s0 | error: ImportError('Found an incompatible version of torchao. Found | | | |
| reve_lora_s1 | error: ImportError('Found an incompatible version of torchao. Found | | | |
| reve_lora_s2 | error: ImportError('Found an incompatible version of torchao. Found | | | |

_`final_trainval*` rows were trained on train+val, so their val scores are in-sample (not comparable) and they are excluded from ensemble selection; only their test scores are meaningful._

**Greedy val-selected ensemble** (reve, usleep, reve_lora_uniformsoup, reve_llrd_greedysoup): val 110.5 | test bMAE 110.8 | test W-bMAE 62.5 | per-bin [ 52.7  49.5 117.6 223.4]
