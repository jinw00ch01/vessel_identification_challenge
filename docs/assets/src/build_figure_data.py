"""Collect the numbers behind the README charts into figure_data.json.

    python docs/assets/src/build_figure_data.py --repo . --model work/v15m/model \
        --stress work/stress/stress_matrix.csv --out docs/assets/src/figure_data.json

--model is the model/ folder of an unpacked submission zip (rankers and vlib.py), --stress the table
written by stress_matrix.py. Only aggregates are written: no record, name or id from the competition
data ends up in the JSON. The Public scores and probe counts are copied from docs/experiment-log.md.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=".")
ap.add_argument("--model", required=True)
ap.add_argument("--stress", default="")
ap.add_argument("--stress-date", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()

sys.path.insert(0, a.model)
import lightgbm as lgb  # noqa: E402
import vlib  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

D = {}

# --- Public leaderboard (docs/experiment-log.md) ---------------------------------------------
D["public_scores"] = [{"version": v, "score": s} for v, s in [
    ("v1", 0.7947), ("v2", 0.8017), ("v3", 0.8080), ("v4", 0.7695), ("v6", 0.8204), ("v8", 0.8275076705),
    ("v10n", 0.8931304579), ("v10t", 0.891676009), ("v11t", 0.8871400755), ("v10q", 0.8931304579),
    ("v10ht", 0.8903602195), ("v14h", 0.8943075879), ("v15g", 0.891676009), ("v15m", 0.8943075879),
    ("v16k", 0.91404)]]  # v16k: the five decimals the user read off the leaderboard
D["public_rows"] = {"hangul": 532, "latin": 3568}
D["public_breakdown"] = [{"version": v, "hangul": h, "latin": l} for v, h, l in [
    ("v8", 428, 3144), ("v10n", 458, 3455), ("v10t", 456, 3469), ("v11t", 453, 3462),
    ("v10ht", 455, 3469), ("v14h", 458, 3469),
    # v16k only changes rows whose name has Hangul (LM_READ), so its Latin count is v15m's (= v14h's)
    # and the score leaves one Hangul count
    ("v16k", 473, 3469)]]
D["grouped_cv"] = {"hangul": 0.995, "latin": 0.999}
for r in D["public_breakdown"]:  # the decoded counts must reproduce the leaderboard score
    score = 0.7 * r["hangul"] / 532 + 0.3 * r["latin"] / 3568
    listed = next(p["score"] for p in D["public_scores"] if p["version"] == r["version"])
    tol = 5e-6 if r["version"] == "v16k" else 5e-10  # v16k is known to five decimals only
    assert abs(score - listed) < tol, (r, score, listed)

# --- train and catalog aggregates --------------------------------------------------------------
repo = Path(a.repo)
train = pd.read_csv(repo / "data" / "train.csv")
catalog = pd.read_csv(repo / "data" / "vessel_catalog.csv")
hangul = train["vessel_name"].map(vlib.is_hangul).to_numpy()
m = train.join(catalog.set_index("vessel_id"), on="target_vessel_id", rsuffix="_cat")


def norm(s):
    return vlib.alnum(vlib.strip_prefix(vlib.upper(s)))


lat = m[~hangul]
dist = np.array([Levenshtein.distance(norm(x), norm(y)) for x, y in zip(lat["vessel_name"], lat["vessel_name_cat"])])
edges = [0, 500, 5000, 20000, 50000, 1e9]
labels = ["under 500", "500 to 5k", "5k to 20k", "20k to 50k", "over 50k"]
cgt = pd.to_numeric(catalog["gross_tonnage"], errors="coerce").dropna()
tgt = pd.to_numeric(m["gross_tonnage_cat"], errors="coerce").dropna()
cb = pd.cut(cgt, edges, right=False).value_counts(sort=False).to_numpy() / len(cgt)
tb = pd.cut(tgt, edges, right=False).value_counts(sort=False).to_numpy() / len(tgt)
D["data_profile"] = {
    "train_rows": int(len(train)), "catalog_rows": int(len(catalog)),
    "hangul_row_share": round(float(hangul.mean()), 4), "hangul_score_weight": 0.7,
    "size_bins": [{"label": lab, "catalog": round(float(c), 4), "train": round(float(t), 4)} for lab, c, t in zip(labels, cb, tb)],
    "latin_edit_distance": [{"label": lab, "share": round(float(s), 4)} for lab, s in [
        ("0", (dist == 0).mean()), ("1", (dist == 1).mean()), ("2", (dist == 2).mean()), ("3 or more", (dist >= 3).mean())]],
}
exact_share = float((lat["vessel_name"].map(lambda s: vlib.alnum(vlib.upper(s)))
                     == lat["vessel_name_cat"].map(lambda s: vlib.alnum(vlib.upper(s)))).mean())

# --- train against Public (probe counts from docs/experiment-log.md) -------------------------
D["train_vs_public"] = [
    {"label": "Rows with a Hangul name", "note": "train.csv / Public row counts solved from two scores",
     "train": round(float(hangul.mean()), 4), "public": round(532 / 4100, 4)},
    {"label": "Latin names identical to the catalog name", "note": "train.csv / probe tonexact_exact",
     "train": round(exact_share, 4), "public": round(915 / 3568, 4)},
    {"label": "Latin rows matched from the name alone", "note": "grouped CV / probe latin_nameonly",
     "train": 0.985, "public": round(2952 / 3568, 4)},
    {"label": "Hangul rows matched from the name alone", "note": "one-fold CV, unseen vessels / probe nameonly_tonfix",
     "train": 0.973, "public": round(361 / 532, 4)},
]

# --- language-model reader (lm_eval.py output of 2026-10-27, kept outside the repo) -----------
D["lm_eval"] = {
    "rows": 1852, "chosen": "Kanana 1.5 2.1B, LM_MARGIN 0",
    "sets": [
        {"label": "Translated names", "note": "44 unseen vessels, meaning carried over", "without": 0.106, "with": 0.712},
        {"label": "Unseen vessels, 2 syllable edits", "note": "160 hand-written Hangul names, damaged", "without": 0.679, "with": 0.750},
        {"label": "Train vessels, 2 syllable edits", "note": "hspell2", "without": 0.727, "with": 0.762},
        {"label": "Train vessels, first word dropped", "note": "dropfirst", "without": 0.753, "with": 0.764},
        {"label": "Train vessels, 2 syllables replaced", "note": "hsyl2", "without": 0.846, "with": 0.866},
        {"label": "Unseen vessels, clean", "note": "160 hand-written Hangul names", "without": 0.962, "with": 0.967},
        {"label": "Train vessels, clean", "note": "372 names; about one is changed wrongly", "without": 0.998, "with": 0.996},
    ],
    "read1_translated": [
        {"model": "Qwen2.5 1.5B", "prompt": "sound prompt", "value": 0.273},
        {"model": "Qwen2.5 1.5B", "prompt": "meaning prompt", "value": 0.318},
        {"model": "Kanana 1.5 2.1B", "prompt": "sound prompt", "value": 0.500},
        {"model": "Kanana 1.5 2.1B", "prompt": "meaning prompt", "value": 0.477},
    ],
}

# --- split gain of the final rankers by feature family -----------------------------------------
FAMILIES = [
    ("Tonnage agreement", "log ratio, exact match, rank among candidates",
     ["gt_alr", "igt_alr", "min_alr", "log_ratio", "gt_exact", "igt_exact", "gt_missing", "cgt_missing", "rg_rank", "rg_gap"]),
    ("Vessel type and flag", "how train pairs a record value with a catalog value",
     ["type_lp", "type_prior", "flag_lp", "flag_prior", "flag_missing"]),
    ("Spelling distance", "Levenshtein, OSA, Jaro-Winkler, token ratios", None),
    ("Phonetic keys", "Hangul and English names reduced to one sound key", None),
    ("Learned words and acronyms", "Hangul word to English word dictionary from train",
     ["k_dict_cov", "k_dict_hit", "k_dict_miss", "k_acro_n", "k_acro_hit"]),
    ("Numbers and counts", "digits in the name, candidate count, name frequency",
     ["is_korean", "n_cand", "name_count", "num_state", "cand_tokens"]),
]
named = {f for _, _, fs in FAMILIES if fs for f in fs}
gain = {}
for tag, file in (("hangul", "ranker_h0.txt"), ("latin", "ranker_l0.txt")):
    b = lgb.Booster(model_file=str(Path(a.model) / file))
    g = b.feature_importance("gain")
    gain[tag] = dict(zip(b.feature_name(), g / g.sum()))
fams = []
for label, note, feats in FAMILIES:
    row = {"label": label, "note": note}
    for tag in ("hangul", "latin"):
        if feats is None:
            prefix = "e_" if label.startswith("Spelling") else "k_"
            row[tag] = round(float(sum(v for k, v in gain[tag].items() if k.startswith(prefix) and k not in named)), 4)
        else:
            row[tag] = round(float(sum(gain[tag].get(f, 0.0) for f in feats)), 4)
    fams.append(row)
D["feature_families"] = {"model": "v15m", "families": fams}

# --- stress matrix (stress_matrix.py) ---------------------------------------------------------
HANGUL_LABELS = [
    ("clean", "as recorded"), ("spell", "1 jamo swapped"), ("dropsyl", "1 syllable dropped"),
    ("hsyl2", "2 syllables replaced"), ("hspell2", "2 random syllable edits"), ("jgen2", "2 jamo-level typos"),
    ("addtoken", "prefix or suffix added"), ("dropfirst", "first word dropped"), ("droplast", "last word dropped"),
    ("trunc", "name cut at 60%"), ("garbage", "name unreadable"),
    ("u15", "tonnage ±15%"), ("heavy", "tonnage off by 1.1 to 1.8x"), ("miss", "tonnage blank"),
    ("noigt", "international tonnage blank"), ("hspell2+u15", "2 syllable edits, tonnage ±15%"),
    ("badtype", "another record's vessel type"), ("nameonly", "name only"),
]
LATIN_LABELS = [
    ("clean", "as recorded"), ("lgen2", "2 generator edits"), ("lgen4", "4 generator edits"),
    ("lspell2", "2 random letter edits"), ("lspell4", "4 random letter edits"),
    ("addtoken", "prefix or suffix added"), ("dropfirst", "first word dropped"), ("initial", "first word cut to its initial"),
    ("trunc", "name cut at 60%"), ("ime", "typed on the Korean layout"), ("lgarbage", "name unreadable"),
    ("u15", "tonnage ±15%"), ("heavy", "tonnage off by 1.1 to 1.8x"), ("miss", "tonnage blank"),
    ("lgen4+u15", "4 generator edits, tonnage ±15%"), ("badtype", "another record's vessel type"), ("nameonly", "name only"),
]
if a.stress:
    acc = defaultdict(dict)
    n = set()
    versions = []
    with open(a.stress, newline="") as fh:
        for r in csv.DictReader(fh):
            acc[(r["script"], r["mode"])][r["version"]] = float(r["acc"])
            n.add(int(r["n"]))
            if r["version"] not in versions:
                versions.append(r["version"])
    assert len(n) == 1, n
    D["stress"] = {"versions": versions, "n": n.pop(), "date": a.stress_date}
    for script, labs in (("hangul", HANGUL_LABELS), ("latin", LATIN_LABELS)):
        D["stress"][script] = {
            "modes": [{"mode": mode, "label": lab} for mode, lab in labs],
            "acc": [[acc[(script, mode)][v] for v in versions] for mode, _ in labs],
        }

with open(a.out, "w", encoding="utf-8") as fh:
    json.dump(D, fh, ensure_ascii=False, indent=1)
print("wrote", a.out)
