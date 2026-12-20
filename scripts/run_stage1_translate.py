"""CLI entrypoint for Stage 1: Clean Harvard-FairVLMed, translate notes to Bangla, screen & export review sheet."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
    parser.add_argument("--limit", type=int, default=None, help="Pilot subset limit (e.g., 50 notes).")
    parser.add_argument("--skip-token-report", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run on synthetic pilot notes.")
    return parser.parse_args()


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

    if args.limit is not None:
        raw_df = raw_df.head(args.limit).copy()

    cleaned_df, clean_report = clean_fairvlmed_dataframe(raw_df)
    print(f"[Stage 1] Cleaning report: {json.dumps(clean_report.to_dict(), indent=2)}")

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

    if args.smoke_test:
        run_dir = resolve_run_dir(cfg["paths"]["output_dir"], "stage1", "translation_smoke", smoke_test=True)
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

    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "stage": "stage1",
                "cleaning_report": clean_report.to_dict(),
                "n_translated": len(translated_df),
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
