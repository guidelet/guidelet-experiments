Provenance: local MLflow SQLite run_id `ee11852a7b534872ad2f4bb88736efe5`, source commit `9cf27fddd64bee93363c10315fa0d2efa7302bac`, `dirty=false`.
Local-only validation: `tracking.publish=false`, `hub.publish=false`; no HF publication claimed.
A6000 bootstrap/health verified separately; production experiment waits for MERGE approvals.

# RL-1 baseline report

DỮ LIỆU GIẢ — chờ snapshot HF; không phải kết quả CodeNet

Global learner model fit: train only; validation: unseen val users.
Simulation personas inferred conditionally from test, with global parameters frozen.
Hint effects are assumptions; no causal estimate or trained RL policy.

Seeds: [11, 22, 33]; test personas: 18.

| Policy | AC rate | Meaningful failures to AC (solved only) | Mean hint / decision | Dropout | Objective |
|---|---:|---:|---:|---:|---:|
| NONE | 0.9691 ± 0.0193 | 0.9909 ± 0.0528 | 0.0000 ± 0.0000 | 0.0309 ± 0.0193 | 0.9691 ± 0.0193 |
| random | 0.9815 ± 0.0185 | 0.7424 ± 0.0189 | 2.0089 ± 0.1070 | 0.0185 ± 0.0185 | 0.7806 ± 0.0158 |
| heuristic | 0.9753 ± 0.0141 | 0.9941 ± 0.0568 | 0.1481 ± 0.0408 | 0.0247 ± 0.0141 | 0.9605 ± 0.0101 |
| WHAT | 0.9907 ± 0.0093 | 0.5418 ± 0.1119 | 4.0000 ± 0.0000 | 0.0093 ± 0.0093 | 0.5907 ± 0.0093 |

Mean ± sample SD across seeds; each seed includes all personas and equal problem count.
AC is not is_meaningful under the snapshot definition; counts are failed meaningful trials before AC.
Dropout means no AC within simulator limits, not an observed causal decision to quit.

## Validation
```json
{
  "val_log_likelihood": -0.6013436764933626,
  "val_rows": 273,
  "val_auc": 0.7352324263038549
}
```

## Descriptive statistics (train only)
```json
{
  "train_rows": 703,
  "train_users": 54,
  "by_problem_level": {
    "easy": {
      "n_sequences": 169,
      "dropout_observed": 0.0,
      "meaningful_to_ac_distribution": {
        "0": 114,
        "1": 40,
        "2": 9,
        "3": 4,
        "5": 1,
        "6": 1
      },
      "meaningful_to_ac_mean": 0.47928994082840237
    },
    "hard": {
      "n_sequences": 155,
      "dropout_observed": 0.05161290322580647,
      "meaningful_to_ac_distribution": {
        "0": 49,
        "1": 37,
        "2": 25,
        "3": 13,
        "4": 8,
        "5": 7,
        "6": 7,
        "7": 1
      },
      "meaningful_to_ac_mean": 1.6462585034013606
    }
  },
  "inter_attempt_seconds": {
    "0.25": 30.0,
    "0.5": 30.0,
    "0.75": 30.0,
    "0.95": 30.0
  }
}
```

## Sensitivity
AC-rate ranking changed: True
Ties sorted alphabetically; small rank changes may reflect Monte Carlo noise.
- effect scale 0.0: NONE = WHAT = heuristic = random
- effect scale 0.5: WHAT = random > heuristic > NONE
- effect scale 1.0: WHAT > random > heuristic > NONE
- effect scale 2.0: WHAT > heuristic = random > NONE
Strict pair reversal across scales: False

Full metrics for every scale and seed: sensitivity.json.
Limitations: hint effects unobserved, conditional test personas, Poisson assumption,
attempt-selection/censoring and synthetic-data gap. See docs/rl1_model.md.

## Objective = AC_rate − lambda × mean_hint_level (default lambda=0.1)
- lambda 0.0: WHAT > random > heuristic > NONE
- lambda 0.05: NONE > heuristic > random > WHAT
- lambda 0.1: NONE > heuristic > random > WHAT
- lambda 0.2: NONE > heuristic > random > WHAT
Objective SD is computed across per-seed objectives, retaining AC/hint covariance.
