"""CLI entrypoint for Stage 1: Clean Harvard-FairVLMed, translate notes to Bangla, screen & export review sheet."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fair_bangla_vlm.data.cleaning import clean_fairvlmed_dataframe
from fair_bangla_vlm.data.fairvlmed import generate_synthetic_pilot_dataset, load_fairvlmed_manifest
from fair_bangla_vlm.translation.code_mixed import format_bn_cm_examples
from fair_bangla_vlm.translation.pipeline import analyze_token_lengths, run_translation_pipeline
from fair_bangla_vlm.translation.review import build_human_review_sheet
from fair_bangla_vlm.utils.config import load_config
from fair_bangla_vlm.utils.provenance import resolve_run_dir, write_run_meta
from fair_bangla_vlm.utils.seed import seed_everything
from fair_bangla_vlm.utils.telemetry import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1: Build paired English-Bangla glaucoma benchmark.")
    parser.add_argument("--config", type=str, default="configs/stage1_translation.yaml")
    parser.add_argument("--data-dir", type=str, default=None, help="Override raw Harvard-FairVLMed path.")
    parser.add_argument("--limit", type=int, default=None, help="Head subset limit (e.g., 50 notes).")
    parser.add_argument(
        "--stratified-limit",
        type=int,
        default=None,
        help="Stratified pilot subset size across glaucoma x race (e.g., 500 for P3-T02).",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Subdirectory under outputs/stage1/ for outputs.")
    parser.add_argument("--shard-index", type=int, default=0, help="0-based shard index for parallel dual-GPU translation.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of shards (e.g., 2 across Kaggle T4 x2).")
    parser.add_argument("--skip-token-report", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run on synthetic pilot notes.")
    return parser.parse_args()


def stratified_sample_df(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Sample `n` rows stratified proportionally across glaucoma x race (P3-T02)."""
    if n >= len(df):
        return df.copy()
    rng = np.random.default_rng(seed)
    strata = df["glaucoma"].astype(str) + "|" + df["race"].astype(str).str.strip().str.lower()
    counts = strata.value_counts()
    # Proportional allocation with at least 1 per non-empty stratum
    raw_alloc = (counts / counts.sum()) * n
    alloc = np.floor(raw_alloc).astype(int).clip(lower=1)
    # Adjust rounding residual to match exact n
    diff = int(n - alloc.sum())
    if diff > 0:
        remainders = (raw_alloc - np.floor(raw_alloc)).sort_values(ascending=False)
        for k in remainders.index[:diff]:
            alloc[k] += 1
    elif diff < 0:
        for k in alloc.sort_values(ascending=False).index:
            if diff == 0:
                break
            if alloc[k] > 1:
                alloc[k] -= 1
                diff += 1

    picked_indices: list[int] = []
    for stratum_key, take in alloc.items():
        idx = df.index[strata == stratum_key].to_numpy()
        take = min(int(take), len(idx))
        chosen = rng.choice(idx, size=take, replace=False)
        picked_indices.extend(chosen.tolist())
    return df.loc[sorted(picked_indices)].reset_index(drop=True)


def summarize_qc(df: pd.DataFrame) -> dict[str, object]:
    """Compute concise automatic QC summary statistics for Stage 1 reports (P3-T02 / P3-T04)."""
    from fair_bangla_vlm.translation.qc import has_unrestored_sentinel

    n = max(1, len(df))
    out: dict[str, object] = {"n_notes": int(len(df))}
    for sel_col in ("translation_selected_system", "translator_selected"):
        if sel_col in df.columns:
            out["translator_share"] = {
                str(k): round(float(v) / n, 4) for k, v in df[sel_col].value_counts().items()
            }
            break
    for col in (
        "qc_bt_chrf_pp",
        "qc_labse_cosine",
        "back_translation_f1",
        "glossary_adherence_score",
    ):
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(vals) > 0:
                out[f"{col}_mean"] = round(float(vals.mean()), 4)
                out[f"{col}_median"] = round(float(vals.median()), 4)
                out[f"{col}_p10"] = round(float(np.percentile(vals, 10)), 4)
    for col in (
        "qc_number_preserved",
        "qc_negation_mismatch",
        "qc_laterality_mismatch",
        "back_translation_flag",
    ):
        if col in df.columns:
            rate = float(df[col].astype(bool).mean())
            out[f"{col}_rate"] = round(rate, 4)
            out[f"{col}_count"] = int(df[col].astype(bool).sum())
    if "note_bn" in df.columns:
        leaked = sum(1 for t in df["note_bn"].astype(str) if has_unrestored_sentinel(t))
        out["sentinel_leak_count"] = int(leaked)
        out["sentinel_leak_rate"] = round(float(leaked) / n, 4)
    return out


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    s1 = cfg["stage1"]
    seed_everything(cfg["project"]["seed"])
    device = resolve_device(cfg["hardware"]["device"])

    if args.smoke_test:
        data_dir, manifest_path = generate_synthetic_pilot_dataset(
            Path(cfg["paths"]["processed_dir"]) / "smoke_pilot",
            n_train=12,
            n_val=4,
            n_test=4,
        )
        raw_df = load_fairvlmed_manifest(data_dir, manifest_path)
    else:
        data_dir = Path(args.data_dir or cfg["paths"]["raw_data_dir"])
        raw_df = load_fairvlmed_manifest(data_dir)

    t0 = time.perf_counter()
    if args.stratified_limit is not None:
        raw_df = stratified_sample_df(raw_df, n=int(args.stratified_limit), seed=int(cfg["project"]["seed"]))
        print(
            f"[Stage 1] Stratified pilot sample: {len(raw_df)} notes | "
            f"glaucoma={raw_df['glaucoma'].value_counts().to_dict()} | "
            f"race={raw_df['race'].value_counts().to_dict()}"
        )
    elif args.limit is not None:
        raw_df = raw_df.head(args.limit).copy()

    cleaned_df, clean_report = clean_fairvlmed_dataframe(raw_df)
    print(f"[Stage 1] Cleaning report: {json.dumps(clean_report.to_dict(), indent=2)}")

    if args.num_shards > 1:
        if not (0 <= args.shard_index < args.num_shards):
            raise ValueError(f"Invalid shard_index={args.shard_index} for num_shards={args.num_shards}")
        total_n = len(cleaned_df)
        chunk = (total_n + args.num_shards - 1) // args.num_shards
        start_i = args.shard_index * chunk
        end_i = min(total_n, start_i + chunk)
        cleaned_df = cleaned_df.iloc[start_i:end_i].reset_index(drop=True)
        print(f"[Stage 1] Shard {args.shard_index}/{args.num_shards}: rows [{start_i}:{end_i}) ({len(cleaned_df)} notes)", flush=True)

    translated_df = run_translation_pipeline(
        df=cleaned_df,
        glossary_path=cfg["paths"]["glossary_path"],
        primary_model=s1["primary_translator"],
        secondary_model=s1["secondary_translator"],
        back_model=s1["back_translator"],
        device=device,
        batch_size=s1["batch_size"],
        max_source_length=s1["max_source_length"],
        max_target_length=s1["max_target_length"],
        nllb_src_lang=s1["nllb_src_lang"],
        nllb_tgt_lang=s1["nllb_tgt_lang"],
        bt_threshold=s1["back_translation_threshold"],
        qc_cfg=s1.get("qc"),
    )

    if args.num_shards > 1:
        shard_dir = resolve_run_dir(cfg["paths"]["output_dir"], "stage1", args.run_name or "full_10k", smoke_test=bool(args.smoke_test))
        shard_csv = shard_dir / f"shard_{args.shard_index}_of_{args.num_shards}.csv"
        translated_df.to_csv(shard_csv, index=False, encoding="utf-8")
        elapsed_sec = round(time.perf_counter() - t0, 2)
        shard_meta = {
            "shard_index": args.shard_index,
            "num_shards": args.num_shards,
            "n_translated": len(translated_df),
            "elapsed_seconds": elapsed_sec,
            "gpu_hours": round(elapsed_sec / 3600.0, 6),
            "cleaning_report": clean_report.to_dict(),
            "qc_summary": summarize_qc(translated_df),
        }
        (shard_dir / f"shard_{args.shard_index}_of_{args.num_shards}.json").write_text(
            json.dumps(shard_meta, indent=2), encoding="utf-8"
        )
        print(f"[Stage 1] Saved shard {args.shard_index}/{args.num_shards} -> {shard_csv} ({len(translated_df)} rows, {elapsed_sec}s)", flush=True)
        return

    is_pilot = (args.stratified_limit is not None) or (args.limit is not None) or (args.run_name is not None)
    if args.smoke_test:
        run_dir = resolve_run_dir(cfg["paths"]["output_dir"], "stage1", args.run_name or "translation_smoke", smoke_test=True)
        out_manifest = run_dir / "fairvlmed_paired_en_bn.csv"
        review_path = run_dir / "human_review_sample.csv"
        tok_path = run_dir / "token_length_report.json"
    elif is_pilot:
        pilot_name = args.run_name or f"pilot_{len(translated_df)}"
        run_dir = resolve_run_dir(cfg["paths"]["output_dir"], "stage1", pilot_name, smoke_test=False)
        out_manifest = run_dir / "fairvlmed_paired_en_bn.csv"
        review_path = run_dir / "human_review_sample.csv"
        tok_path = run_dir / "token_length_report.json"
    else:
        run_dir = resolve_run_dir(cfg["paths"]["output_dir"], "stage1", "translation", smoke_test=False)
        out_manifest = Path(s1["output_manifest"])
        review_path = Path(s1["review_sheet_csv"])
        tok_path = Path(s1["token_report_json"])

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    translated_df.to_csv(out_manifest, index=False, encoding="utf-8")
    print(f"[Stage 1] Saved paired benchmark manifest -> {out_manifest} ({len(translated_df)} rows)")

    review_df = build_human_review_sheet(
        translated_df,
        sample_size=s1["review_sample_size"],
        seed=cfg["project"]["seed"],
    )
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_df.to_csv(review_path, index=False, encoding="utf-8")
    print(f"[Stage 1] Saved human review sheet -> {review_path} ({len(review_df)} rows)")

    # Save 20 BN-CM examples for human sanity checking (P1-T10)
    cm_examples_md = format_bn_cm_examples(translated_df, n=20)
    cm_examples_path = run_dir / "bn_cm_examples.md"
    cm_examples_path.write_text(cm_examples_md, encoding="utf-8")
    print(f"[Stage 1] Saved 20 BN-CM sanity examples -> {cm_examples_path}")

    tok_report = None
    if not args.skip_token_report:
        tok_report = analyze_token_lengths(translated_df, clip_limit=s1["clip_token_limit"])
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tok_path.write_text(json.dumps(tok_report, indent=2), encoding="utf-8")
        print(f"[Stage 1] Token length report -> {tok_path}\n{json.dumps(tok_report, indent=2)}")

    qc_summary = summarize_qc(translated_df)
    elapsed_sec = round(time.perf_counter() - t0, 2)
    print(f"[Stage 1] QC Summary ({elapsed_sec}s):\n{json.dumps(qc_summary, indent=2)}")

    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "stage": "stage1",
                "cleaning_report": clean_report.to_dict(),
                "n_translated": len(translated_df),
                "elapsed_seconds": elapsed_sec,
                "gpu_hours": round(elapsed_sec / 3600.0, 6),
                "qc_summary": qc_summary,
                "output_manifest": str(out_manifest),
                "review_sheet_csv": str(review_path),
                "token_report": tok_report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_run_meta(
        run_dir=run_dir,
        stage="stage1",
        resolved_config=cfg,
        seed=int(cfg["project"]["seed"]),
        smoke_test=bool(args.smoke_test),
        manifest_path=out_manifest,
    )


if __name__ == "__main__":
    main()
