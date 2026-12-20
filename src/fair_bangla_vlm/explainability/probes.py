"""Linear embedding probes measuring hidden demographic and note-language leakage (Sec. 4.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder, StandardScaler


def run_embedding_leakage_probes(
    train_pack: dict[str, Any],
    test_pack: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Train linear probes on frozen image & text embeddings to detect demographic & language encoding.

    Follows Yang et al. [35] and Yang et al. [32]: lower probe AUC after debiasing indicates
    reduced demographic/language shortcut encoding.
    """
    results: dict[str, Any] = {}

    # 1. Demographic probes on image embeddings and English/Bangla text embeddings
    for space_name, key in [("image", "img_emb"), ("text_en", "txt_en_emb"), ("text_bn", "txt_bn_emb")]:
        x_tr = train_pack[key]
        x_te = test_pack[key]
        scaler = StandardScaler().fit(x_tr)
        x_tr_s, x_te_s = scaler.transform(x_tr), scaler.transform(x_te)

        space_res: dict[str, float] = {}
        for attr in ("race", "gender", "ethnicity", "language"):
            y_tr_raw = train_pack["attributes"][attr]
            y_te_raw = test_pack["attributes"][attr]
            common = sorted(set(y_tr_raw) & set(y_te_raw))
            if len(common) < 2:
                continue
            tr_mask = np.isin(y_tr_raw, common)
            te_mask = np.isin(y_te_raw, common)
            le = LabelEncoder().fit(common)
            y_tr = le.transform(y_tr_raw[tr_mask])
            y_te = le.transform(y_te_raw[te_mask])
            if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
                continue
            clf = LogisticRegression(max_iter=500, random_state=seed)
            clf.fit(x_tr_s[tr_mask], y_tr)
            probs = clf.predict_proba(x_te_s[te_mask])
            if len(common) == 2:
                auc = float(roc_auc_score(y_te, probs[:, 1]))
            else:
                auc = float(roc_auc_score(y_te, probs, multi_class="ovr", average="macro"))
            space_res[f"{attr}_probe_auc"] = round(auc, 4)
        results[space_name] = space_res

    # 2. Note-language probe (can a linear classifier tell EN vs BN text embeddings apart?)
    x_tr_lang = np.concatenate([train_pack["txt_en_emb"], train_pack["txt_bn_emb"]], axis=0)
    y_tr_lang = np.array([0] * len(train_pack["txt_en_emb"]) + [1] * len(train_pack["txt_bn_emb"]))
    x_te_lang = np.concatenate([test_pack["txt_en_emb"], test_pack["txt_bn_emb"]], axis=0)
    y_te_lang = np.array([0] * len(test_pack["txt_en_emb"]) + [1] * len(test_pack["txt_bn_emb"]))

    scaler = StandardScaler().fit(x_tr_lang)
    clf = LogisticRegression(max_iter=500, random_state=seed)
    clf.fit(scaler.transform(x_tr_lang), y_tr_lang)
    lang_auc = float(roc_auc_score(y_te_lang, clf.predict_proba(scaler.transform(x_te_lang))[:, 1]))
    results["note_language_probe_auc"] = round(lang_auc, 4)
    return results
