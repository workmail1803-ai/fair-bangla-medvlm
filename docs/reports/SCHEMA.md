# Evaluation & Run Output Schema (`SCHEMA.md`)

Created by **P1-T11** and **P1-T09**. Every real run under `outputs/<stage>/<run_name>/` must conform to this layout before its numbers may be registered in `docs/agent/RESULTS_REGISTRY.md`.

---

## 1. Run Directory Layout

```text
outputs/
├── _smoke/                                 # Synthetic/smoke tests ONLY (never register)
│   └── stage{1,2,3}/<run_name>/
└── stage{1,2,3}/
    └── <method>_<backbone>_r<rank>_<placement>_<lang-cond>_seed<seed>/
        ├── run_meta.json                   # Mandatory provenance (P1-T09)
        ├── results.json                    # Structured metrics, history, stats
        ├── test_scores.csv                 # Per-patient test scores (P1-T07)
        └── best_checkpoint/                # Stage 3 best validation checkpoint
```

---

## 2. `run_meta.json` (Mandatory Provenance)

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `str` | `"1.0"` |
| `stage` | `str` | `"stage1"` \| `"stage2"` \| `"stage3"` |
| `is_smoke_test` | `bool` | `true` for smoke tests (must live under `outputs/_smoke/`) |
| `timestamp_utc` | `str` | ISO-8601 UTC timestamp |
| `seed` | `int` | Random seed (`42`, `123`, `2026`) |
| `argv` | `list[str]` | Exact CLI command arguments |
| `git_commit` / `git_dirty` | `str / bool` | Git HEAD SHA and working-tree dirty status |
| `gpu` | `object` | `{cuda_available, device_name, total_vram_gb, cuda_version}` |
| `libraries` | `object` | Installed versions of Python, torch, transformers, peft, open-clip-torch, geomloss, sklearn, fairlearn |
| `manifest_sha256` | `str \| null` | Uppercase SHA-256 of the input manifest CSV |
| `resolved_config` | `object` | Fully merged YAML config |

---

## 3. `results.json` (Evaluation & Training Payload)

### Top-Level Mandatory Fields (Stages 2 & 3)
- `protocol`: `"p1_image_prompt"` (primary) \| `"p2_image_probe"` \| `"p3_image_note"` \| `"p4_translate_test"`
- `notes_used_at_test`: `false` for P1/P2, `true` for P3/P4
- `seed`: `int`
- `test_scores_csv`: relative/absolute path to `test_scores.csv`
- `telemetry`: `{device_name, total_vram_gb, peak_vram_allocated_mb, peak_vram_reserved_mb, total_params, trainable_params, trainable_param_pct, trainable_params_by_encoder: {vision, text, other}, elapsed_seconds, gpu_hours}`
- `selection_rule` *(Stage 3)*: `{metric: "mean_es_auc_attr_x_lang", attributes, languages, auc_floor_reference, auc_floor_ref_val, auc_floor_margin_pct, best_epoch, best_val_criterion, best_val_auc_mean, constraint_met}`

### Multi-Condition Report (`evaluate_multi_condition_predictions`)
```json
{
  "reference_condition": "en",
  "conditions_evaluated": ["en", "bn", "bn_cm", "bt_en"],
  "summary_by_condition": {
    "bn": {
      "auc": 0.6123,
      "auc_gap_vs_ref": 0.0812,
      "clfr_vs_ref": 0.1450,
      "harmful_fn_flip_rate": 0.0920,
      "missed_per_1000_screened": 142.5,
      "missed_per_1000_positives": 281.0
    }
  },
  "across_conditions_fairness": { "...": "GroupFairnessMetrics across conditions" },
  "conditions": {
    "<cond>": {
      "threshold": 0.512,
      "auc": 0.6123,
      "auc_gap_vs_ref": 0.0812,
      "missed_per_1000": {
        "fn_count": 285,
        "n_screened": 2000,
        "n_positives": 1014,
        "missed_per_1000_screened": 142.5,
        "missed_per_1000_positives": 281.06
      },
      "clfr_vs_ref": {
        "clfr": 0.1450,
        "pos_to_neg_flip_rate": 0.0900,
        "neg_to_pos_flip_rate": 0.0550,
        "harmful_fn_flip_rate": 0.0920
      },
      "clfr_vs_ref_by_attribute": {
        "race": { "asian": { "...": "CLFR block" } }
      },
      "by_attribute": {
        "race": {
          "auc": 0.6123,
          "es_auc": 0.5610,
          "sensitivity": 0.7189,
          "fnr": 0.2811,
          "missed_per_1000_screened": 142.5,
          "missed_per_1000_positives": 281.06,
          "dpd": 0.081,
          "deodds": 0.112,
          "group_auc": {},
          "group_fnr": {},
          "group_missed_per_1000_screened": {},
          "group_counts": {},
          "group_positives": {},
          "low_n_flags": { "spanish": true }
        }
      }
    }
  }
}
```
Groups with `group_positives[g] < 50` have `low_n_flags[g] == true` and must be marked with `†` in all thesis tables (ADR-010).

---

## 4. `test_scores.csv` (Per-Patient Paired Scores)

Columns:
`patient_id, y, race, gender, ethnicity, language, score_en, score_bn [, score_bn_cm, score_bt_en]`

Used by `scripts/aggregate_results.py` and `evaluation/stats.py::compare_methods_against_baselines` for paired DeLong, McNemar, and paired bootstrap ΔAUC / ΔES-AUC tests across methods on the exact same held-out test patients.
