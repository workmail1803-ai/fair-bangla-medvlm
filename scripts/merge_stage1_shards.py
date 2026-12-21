"""Merge sharded Stage 1 translation outputs into one verified 10,000-row manifest with full QC & Tokenization Tax."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fair_bangla_vlm.translation.code_mixed import format_bn_cm_examples
from fair_bangla_vlm.translation.pipeline import analyze_token_lengths
from fair_bangla_vlm.translation.review import build_human_review_sheet
from fair_bangla_vlm.translation.tokenization_tax import plot_tokenization_tax
from fair_bangla_vlm.utils.config import load_config
from fair_bangla_vlm.utils.provenance import write_run_meta
from run_stage1_translate import summarize_qc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge sharded Stage 1 translation CSVs.")
    parser.add_argument("--config", type=str, default="configs/stage1_translation.yaml")
    parser.add_argument("--run-dir", type=str, required=True, help="Directory holding shard_*_of_*.csv.")
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--expected-rows", type=int, default=10000)
    parser.add_argument("--keep-shards", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    s1 = cfg["stage1"]
    run_dir = Path(args.run_dir)

    shard_dfs = []
    shard_metas = []
    for idx in range(args.num_shards):
        csv_p = run_dir / f"shard_{idx}_of_{args.num_shards}.csv"
        meta_p = run_dir / f"shard_{idx}_of_{args.num_shards}.json"
        if not csv_p.exists():
            raise FileNotFoundError(f"Missing Stage 1 shard CSV: {csv_p}")
        shard_dfs.append(pd.read_csv(csv_p))
        if meta_p.exists():
            shard_metas.append(json.loads(meta_p.read_text(encoding="utf-8")))

    merged = pd.concat(shard_dfs, ignore_index=True)
    if args.expected_rows and len(merged) != args.expected_rows:
        raise ValueError(f"Merged row count mismatch: expected {args.expected_rows}, got {len(merged)}")

    empty_bn = int(merged["note_bn"].fillna("").astype(str).str.strip().eq("").sum())
    if empty_bn > 0:
        raise ValueError(f"Merged manifest contains {empty_bn} empty note_bn rows!")

    out_manifest = run_dir / "fairvlmed_paired_en_bn.csv"
    merged.to_csv(out_manifest, index=False, encoding="utf-8")
    print(f"[Merge Stage 1] Wrote merged manifest -> {out_manifest} ({len(merged)} rows, 0 empty BN)", flush=True)

    review_df = build_human_review_sheet(
        merged,
        sample_size=int(s1["review_sample_size"]),
        seed=int(cfg["project"]["seed"]),
    )
    review_path = run_dir / "human_review_sample.csv"
    review_df.to_csv(review_path, index=False, encoding="utf-8")

    cm_md = format_bn_cm_examples(merged, n=20)
    (run_dir / "bn_cm_examples.md").write_text(cm_md, encoding="utf-8")

    tok_report = analyze_token_lengths(merged, clip_limit=int(s1["clip_token_limit"]))
    tok_path = run_dir / "token_length_report.json"
    tok_path.write_text(json.dumps(tok_report, indent=2), encoding="utf-8")

    try:
        plot_tokenization_tax(tok_report, run_dir / "tokenization_tax.png")
    except Exception as exc:  # noqa: BLE001
        print(f"[Merge Stage 1] Plot skipped: {exc}", flush=True)

    qc_summary = summarize_qc(merged)
    total_gpu_hrs = round(sum(float(m.get("gpu_hours", 0.0)) for m in shard_metas), 6)
    wall_sec = round(max((float(m.get("elapsed_seconds", 0.0)) for m in shard_metas), default=0.0), 2)

    results_payload = {
        "stage": "stage1",
        "n_translated": int(len(merged)),
        "num_shards": int(args.num_shards),
        "wall_seconds_max_shard": wall_sec,
        "total_gpu_hours": total_gpu_hrs,
        "shard_telemetry": shard_metas,
        "qc_summary": qc_summary,
        "output_manifest": str(out_manifest),
        "review_sheet_csv": str(review_path),
        "token_report": tok_report,
    }
    (run_dir / "results.json").write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    write_run_meta(
        run_dir=run_dir,
        stage="stage1",
        resolved_config=cfg,
        seed=int(cfg["project"]["seed"]),
        smoke_test=False,
        manifest_path=out_manifest,
        extra={"num_shards": args.num_shards, "total_gpu_hours": total_gpu_hrs},
    )

    if not args.keep_shards:
        for idx in range(args.num_shards):
            for ext in ("csv", "json"):
                p = run_dir / f"shard_{idx}_of_{args.num_shards}.{ext}"
                if p.exists():
                    p.unlink()

    print(f"[Merge Stage 1] COMPLETE | rows={len(merged)} | total_gpu_hrs={total_gpu_hrs} | QC={json.dumps(qc_summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
