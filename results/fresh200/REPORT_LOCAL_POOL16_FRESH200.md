# Option A (0-CU Local RTX 4070): Fresh-200 Boss,Elite 32-sim for `s3_pool16` & `s3_pool16_vens`

Controls: `obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True` · Local RTX 4070 (0 CU)
Reference G4 Fresh-200 32-sim scores (same controls): `r1_incumbent = 58/200 (29.0%)` · `s3_soup = 87/200 (43.5%)` · `s3_ema = 90/200 (45.0%)`

| Arm | Done | Wins | Rate (95% Wilson CI) | Mean Fl | Stuck | Act 1/2/3 Deaths | Searches / Changed |
|---|---:|---|---:|---:|---:|---|---|
| `s3_pool16` | 200/200 | **98/200** | **49.0%** (`42.2–55.9%`) | 43.70 | 0 | `20/18/64` | 161.9 / 28.4 |
| `s3_pool16_vens` | 200/200 | **100/200** | **50.0%** (`43.1–56.9%`) | 43.87 | 0 | `19/17/64` | 163.0 / 28.1 |

Paired `s3_pool16_vens` vs `s3_pool16` (200 common seeds): `+1.0 pp` (`+17/-15`, exact McNemar `p=0.8601`).
