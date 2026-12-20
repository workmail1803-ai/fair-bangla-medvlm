"""Harvard-FairVLMed loader, paired English-Bangla PyTorch Dataset, and smoke-test generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

SPLIT_ALIASES = {
    "train": "training",
    "training": "training",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "test": "test",
    "testing": "test",
}


def normalize_split_name(value: Any) -> str:
    s = str(value).strip().lower()
    return SPLIT_ALIASES.get(s, s)


def _first_present(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def load_fairvlmed_manifest(
    data_dir: str | Path,
    manifest_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load Harvard-FairVLMed metadata or an already-paired EN/BN manifest CSV.

    Supports:
    - Paired manifest CSV created by Stage 1 (`fairvlmed_paired_en_bn.csv`)
    - Official Harvard-FairVLMed directory containing `data_summary.csv`
      (and optionally `gpt-4_summarized_notes.csv` or `original_notes.csv`)
    """
    data_root = Path(data_dir)
    if manifest_path is not None and Path(manifest_path).exists():
        df = pd.read_csv(manifest_path)
    else:
        summary_candidates = [
            data_root / "data_summary.csv",
            data_root / "meta_all.csv",
            data_root / "metadata.csv",
        ]
        summary_file = next((p for p in summary_candidates if p.exists()), None)
        if summary_file is None:
            raise FileNotFoundError(
                f"Could not find Harvard-FairVLMed metadata CSV in {data_root}. "
                "Expected data_summary.csv (or pass --manifest / --smoke-test)."
            )
        df = pd.read_csv(summary_file)

        # Merge GPT-4 summarized notes if stored in a companion CSV
        notes_file = data_root / "gpt-4_summarized_notes.csv"
        if notes_file.exists() and _first_present(df, ["gpt4_summary", "note_en", "note"]) is None:
            notes_df = pd.read_csv(notes_file)
            key_col = _first_present(df, ["filename", "patient_id", "id"])
            notes_key = _first_present(notes_df, ["filename", "patient_id", "id"])
            if key_col and notes_key:
                df = df.merge(notes_df, left_on=key_col, right_on=notes_key, how="left")

    # Standardize core columns while keeping original columns intact
    col_filename = _first_present(df, ["image_path", "filename", "file", "npz_path"])
    col_pid = _first_present(df, ["patient_id", "subject_id", "filename", "id"])
    col_label = _first_present(df, ["glaucoma", "label", "target"])
    col_note_en = _first_present(df, ["note_en", "gpt4_summary", "note", "clinical_note", "text_en"])
    col_note_bn = _first_present(df, ["note_bn", "bangla_note", "text_bn"])
    col_split = _first_present(df, ["split", "use", "partition"])

    out = df.copy()
    out["patient_id"] = out[col_pid].astype(str) if col_pid else out.index.astype(str)
    out["filename"] = out[col_filename].astype(str) if col_filename else out["patient_id"]

    if col_label is None:
        raise ValueError("Dataset metadata must contain a glaucoma binary label column.")
    raw_label = out[col_label]
    if not pd.api.types.is_numeric_dtype(raw_label):
        out["glaucoma"] = (
            raw_label.astype(str)
            .str.strip()
            .str.lower()
            .map({"yes": 1, "glaucoma": 1, "1": 1, "true": 1, "no": 0, "non-glaucoma": 0, "0": 0, "false": 0})
            .fillna(0)
            .astype(int)
        )
    else:
        out["glaucoma"] = (raw_label.astype(float) > 0.5).astype(int)

    out["note_en"] = out[col_note_en].fillna("").astype(str) if col_note_en else ""
    if col_note_bn:
        out["note_bn"] = out[col_note_bn].fillna("").astype(str)
    elif "note_bn" not in out.columns:
        out["note_bn"] = ""

    for extra_col, aliases in (
        ("note_bn_cm", ["note_bn_cm", "bn_cm", "code_mixed_note"]),
        ("note_bt_en", ["note_bt_en", "back_translation_en", "bt_en"]),
    ):
        found_extra = _first_present(df, aliases)
        if found_extra is not None:
            out[extra_col] = df[found_extra].fillna("").astype(str)

    if col_split:
        out["split"] = out[col_split].map(normalize_split_name)
    else:
        out["split"] = "training"

    # Standardize the 6 Harvard-FairVLMed demographic attributes
    attr_aliases = {
        "race": ["race"],
        "gender": ["gender", "sex"],
        "ethnicity": ["ethnicity"],
        "language": ["language", "preferred_language"],
        "maritalstatus": ["maritalstatus", "marital_status"],
        "age": ["age"],
    }
    for canonical, aliases in attr_aliases.items():
        found = _first_present(out, aliases)
        if found is None:
            out[canonical] = "unknown"
        elif found != canonical:
            out[canonical] = out[found]
        if canonical != "age":
            out[canonical] = out[canonical].fillna("unknown").astype(str).str.strip()

    return out


def _resolve_image_file(data_root: Path, filename: str, split: str) -> Path:
    """Resolve an image or .npz path across standard Harvard-FairVLMed folder structures."""
    direct = Path(filename)
    if direct.is_absolute() and direct.exists():
        return direct

    split_folders = {
        "training": ["Training", "training", "train"],
        "validation": ["Validation", "validation", "val"],
        "test": ["Test", "test"],
    }
    candidates = [data_root / filename]
    for sub in split_folders.get(split, []):
        candidates.append(data_root / sub / filename)
        candidates.append(data_root / "images" / sub / filename)
    candidates.append(data_root / "images" / filename)

    for cand in candidates:
        if cand.exists():
            return cand

    # Try adding common extensions if stem was given
    for cand in list(candidates):
        for ext in (".npz", ".png", ".jpg", ".jpeg"):
            with_ext = cand.with_suffix(ext)
            if with_ext.exists():
                return with_ext

    raise FileNotFoundError(
        f"Could not locate fundus image '{filename}' (split={split}) under {data_root}."
    )


def load_slo_fundus_pil(file_path: Path) -> Image.Image:
    """Load an SLO fundus image from Harvard-FairVLMed `.npz` or standard image format."""
    if file_path.suffix.lower() == ".npz":
        with np.load(file_path, allow_pickle=False) as archive:
            key = "slo_fundus" if "slo_fundus" in archive.files else archive.files[0]
            arr = archive[key]
        arr = np.asarray(arr)
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype != np.uint8:
            arr_min, arr_max = float(arr.min()), float(arr.max())
            if arr_max > arr_min:
                arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            img = Image.fromarray(arr, mode="L").convert("RGB")
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            img = Image.fromarray(arr[:, :, 0], mode="L").convert("RGB")
        else:
            img = Image.fromarray(arr).convert("RGB")
        return img

    return Image.open(file_path).convert("RGB")


class PairedFairVLMedDataset(Dataset):
    """Paired English-Bangla dataset where each item provides the same SLO image & paired notes.

    Refuses to silently fall back from missing `note_bn` (or requested `note_bn_cm`/`note_bt_en`)
    to `note_en` unless `allow_en_fallback=True` is explicitly passed (smoke tests only).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        data_dir: str | Path,
        image_transform: Callable[[Image.Image], torch.Tensor] | None = None,
        split: str | None = None,
        required_note_cols: tuple[str, ...] | list[str] = ("note_en", "note_bn"),
        allow_en_fallback: bool = False,
    ) -> None:
        if split is not None:
            norm = normalize_split_name(split)
            df = df[df["split"] == norm].reset_index(drop=True)
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.image_transform = image_transform
        self.required_note_cols = tuple(required_note_cols)
        self.allow_en_fallback = bool(allow_en_fallback)
        self.split = split

        self._validate_required_note_columns()

    def _validate_required_note_columns(self) -> None:
        n_total = len(self.df)
        for col in self.required_note_cols:
            if col not in self.df.columns:
                if col == "note_bn" and self.allow_en_fallback:
                    continue
                raise ValueError(
                    f"Required text column '{col}' is missing from manifest (0/{n_total} present, split={self.split})."
                )
            series = self.df[col].fillna("").astype(str).str.strip()
            missing_count = int(series.eq("").sum())
            if missing_count > 0:
                if col == "note_bn" and self.allow_en_fallback:
                    continue
                raise ValueError(
                    f"Found {missing_count}/{n_total} missing or empty notes in required column '{col}' "
                    f"(split={self.split}). Silent fallback to note_en is forbidden; "
                    "pass allow_en_fallback=True only for smoke tests."
                )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        img_path = _resolve_image_file(self.data_dir, str(row["filename"]), str(row["split"]))
        img = load_slo_fundus_pil(img_path)
        pixel_values = self.image_transform(img) if self.image_transform is not None else img

        note_en = str(row["note_en"]) if pd.notna(row.get("note_en", "")) else ""
        raw_bn = str(row["note_bn"]) if ("note_bn" in row and pd.notna(row["note_bn"])) else ""
        if raw_bn.strip():
            note_bn = raw_bn
        elif self.allow_en_fallback:
            note_bn = note_en
        elif "note_bn" in self.required_note_cols:
            raise ValueError(
                f"Empty 'note_bn' encountered for patient_id={row['patient_id']} (allow_en_fallback=False)."
            )
        else:
            note_bn = ""

        item: dict[str, Any] = {
            "patient_id": str(row["patient_id"]),
            "pixel_values": pixel_values,
            "note_en": note_en,
            "note_bn": note_bn,
            "label": int(row["glaucoma"]),
            "race": str(row["race"]),
            "gender": str(row["gender"]),
            "ethnicity": str(row["ethnicity"]),
            "language": str(row["language"]),
        }
        for extra_col in ("note_bn_cm", "note_bt_en"):
            if extra_col in self.df.columns:
                val = str(row[extra_col]) if pd.notna(row[extra_col]) else ""
                if extra_col in self.required_note_cols and not val.strip():
                    raise ValueError(
                        f"Empty '{extra_col}' encountered for patient_id={row['patient_id']}."
                    )
                item[extra_col] = val
        return item


def generate_synthetic_pilot_dataset(
    output_dir: str | Path,
    n_train: int = 96,
    n_val: int = 32,
    n_test: int = 32,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Generate a synthetic SLO fundus + paired EN/BN pilot dataset for GPU pipeline verification.

    Strictly for `--smoke-test` verification of VRAM usage, gradients, Sinkhorn OT loss,
    metrics, and Colab execution — never for thesis scientific claims.
    """
    rng = np.random.default_rng(seed)
    root = Path(output_dir)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    races = ["Asian", "Black", "White"]
    genders = ["Female", "Male"]
    ethnicities = ["Non-Hispanic", "Hispanic"]
    languages = ["English", "Spanish", "Other"]

    pos_notes_en = [
        "SLO fundus exam shows enlarged cup-to-disc ratio of 0.8 in right eye with RNFL thinning and elevated intraocular pressure of 24 mmHg consistent with primary open-angle glaucoma.",
        "Optic disc cupping with superior visual field defect and disc hemorrhage in left eye; findings indicate normal-tension glaucoma.",
        "Progressive optic neuropathy with vertical cup-to-disc ratio 0.75 in both eyes and arcuate scotoma confirming glaucoma.",
    ]
    pos_notes_bn = [
        "স্ক্যানিং লেজার অপথ্যালমোস্কোপি ফান্ডাস পরীক্ষায় ডান চোখে কাপ-টু-ডিস্ক অনুপাত ০.৮ বৃদ্ধি, রেটিনাল নার্ভ ফাইবার লেয়ার পাতলা হওয়া এবং ২৪ mmHg ইন্ট্রাঅকুলার চাপ দেখা গেছে যা প্রাথমিক ওপেন-অ্যাঙ্গেল গ্লুকোমা নির্দেশ করে।",
        "বাম চোখে অপটিক ডিস্ক কাপিং, ভিজ্যুয়াল ফিল্ড ত্রুটি এবং ডিস্ক রক্তক্ষরণ পাওয়া গেছে; লক্ষণগুলো নরমাল-টেনশন গ্লুকোমা নির্দেশ করে।",
        "উভয় চোখে ০.৭৫ কাপ-টু-ডিস্ক অনুপাত ও স্কোটোমা সহ অগ্রসর অপটিক নিউরোপ্যাথি গ্লুকোমা নিশ্চিত করে।",
    ]
    neg_notes_en = [
        "Normal optic disc with healthy neuroretinal rim, cup-to-disc ratio 0.3, normal intraocular pressure 14 mmHg, and no visual field defect.",
        "SLO fundus reveals intact retinal nerve fiber layer in both eyes without glaucomatous optic neuropathy.",
        "Healthy retina and macula with sharp optic disc margins and no evidence of glaucoma.",
    ]
    neg_notes_bn = [
        "স্বাভাবিক অপটিক ডিস্ক ও সুস্থ নিউরোরেটিনাল রিম, কাপ-টু-ডিস্ক অনুপাত ০.৩, স্বাভাবিক ইন্ট্রাঅকুলার চাপ ১৪ mmHg এবং কোনো ভিজ্যুয়াল ফিল্ড ত্রুটি নেই।",
        "স্ক্যানিং লেজার অপথ্যালমোস্কোপি ফান্ডাসে উভয় চোখে অক্ষত রেটিনাল নার্ভ ফাইবার লেয়ার দেখা গেছে এবং গ্লুকোমাজনিত অপটিক নিউরোপ্যাথি নেই।",
        "সুস্থ রেটিনা ও ম্যাকুলা, স্পষ্ট অপটিক ডিস্ক প্রান্ত এবং গ্লুকোমার কোনো প্রমাণ নেই।",
    ]

    records = []
    splits = [("training", n_train), ("validation", n_val), ("test", n_test)]
    idx = 0

    yy, xx = np.mgrid[0:224, 0:224]
    dist_center = np.sqrt((xx - 112.0) ** 2 + (yy - 112.0) ** 2)

    for split_name, count in splits:
        for _ in range(count):
            pid = f"syn_{idx:05d}"
            label = int(rng.integers(0, 2))
            race = str(rng.choice(races, p=[0.25, 0.25, 0.50]))
            gender = str(rng.choice(genders))
            ethnicity = str(rng.choice(ethnicities, p=[0.8, 0.2]))
            language = str(rng.choice(languages, p=[0.85, 0.10, 0.05]))
            age = int(rng.integers(40, 86))

            # Render simple fundus-like synthetic circle + optic disc/cup cue
            base = rng.normal(40, 8, size=(224, 224)).astype(np.float32)
            fundus_mask = dist_center < 96
            disc_radius = 28 if label == 1 else 24
            cup_radius = 20 if label == 1 else 9
            base[fundus_mask] += 70.0
            base[dist_center < disc_radius] += 65.0
            base[dist_center < cup_radius] += 55.0 if label == 1 else 20.0
            arr = np.clip(base, 0, 255).astype(np.uint8)

            # Save as Harvard-FairVLMed-style .npz with `slo_fundus` key
            npz_rel = f"images/{pid}.npz"
            np.savez_compressed(root / npz_rel, slo_fundus=arr)

            tmpl_i = int(rng.integers(0, len(pos_notes_en)))
            records.append(
                {
                    "patient_id": pid,
                    "filename": npz_rel,
                    "split": split_name,
                    "glaucoma": label,
                    "note_en": pos_notes_en[tmpl_i] if label == 1 else neg_notes_en[tmpl_i],
                    "note_bn": pos_notes_bn[tmpl_i] if label == 1 else neg_notes_bn[tmpl_i],
                    "race": race,
                    "gender": gender,
                    "ethnicity": ethnicity,
                    "language": language,
                    "maritalstatus": "Married",
                    "age": age,
                }
            )
            idx += 1

    manifest_path = root / "fairvlmed_paired_en_bn.csv"
    pd.DataFrame(records).to_csv(manifest_path, index=False, encoding="utf-8")
    return root, manifest_path
