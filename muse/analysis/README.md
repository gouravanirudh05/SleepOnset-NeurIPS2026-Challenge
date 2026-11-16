# Analysis scripts (copied from `~/Desktop/Sleep/data/muse_cv/analysis/`)

They run from that data folder: they read CV posteriors (`oof_*.npy`, `test_*.npy`)
and caches (`g_cache.npz` from `g1_cache.py`) next to them, and are not wired to this
copy. `e*` = rounds 4–6, `g*` = rounds 7, 7b and 9 (trim gate v2/v3, ensemble checks),
`h*` = round 8, `test_stream_dev.py` = template `dev` streaming check. See `muse/README.md`.
