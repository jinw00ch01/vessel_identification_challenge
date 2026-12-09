"""Run several finished submit zips, the way the server runs them, on the same damaged train rows.

    python stress_matrix.py REPO ZIPDIR OUTDIR --zips v1 v3 v6 v8 v10n v15m [--n 250]

For each script (Hangul / Latin names) a sample of train rows gets every stress mode of tools/train.py
(`compose`), with call signs the lookup has never seen, so every row goes through retrieval and ranking.
Each zip is unpacked into a fresh folder with data/test.csv and data/vessel_catalog.csv and its own
script.py is run. The rankers were trained on these vessels, so the numbers are in-sample: they compare
versions, they do not estimate leaderboard accuracy.

Writes OUTDIR/stress_rows.csv (the damaged rows; local only, never commit) and OUTDIR/stress_matrix.csv
(version, script, mode, n, accuracy).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd

HANGUL_MODES = ["clean", "miss", "u15", "heavy", "noigt", "badtype", "spell", "dropsyl", "hspell2", "hsyl2",
                "hspell2+u15", "dropfirst", "droplast", "trunc", "nameonly", "garbage", "jgen2", "addtoken"]
LATIN_MODES = ["clean", "miss", "u15", "heavy", "badtype", "lgen2", "lgen4", "lspell2", "lspell4", "lgen4+u15",
               "dropfirst", "initial", "trunc", "nameonly", "lgarbage", "ime", "addtoken"]

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("zipdir")
ap.add_argument("outdir")
ap.add_argument("--zips", nargs="+", required=True)
ap.add_argument("--n", type=int, default=250)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

REPO, ZIPDIR, OUT = Path(a.repo), Path(a.zipdir), Path(a.outdir)
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "submit" / "model"))
sys.path.insert(0, str(REPO / "tools"))
import vlib  # noqa: E402
import train as T  # noqa: E402

train = pd.read_csv(REPO / "data" / "train.csv", encoding="utf-8-sig")
is_h = train["vessel_name"].map(vlib.is_hangul)
parts = []
for script, modes in (("hangul", HANGUL_MODES), ("latin", LATIN_MODES)):
    pool = train[is_h if script == "hangul" else ~is_h]
    rows = pool.sample(n=min(a.n, len(pool)), random_state=a.seed).reset_index(drop=True).assign(call_sign="CS_UNSEEN")
    for mode in modes:
        st = rows if mode == "clean" else T.compose(rows, np.random.default_rng(11 + a.seed), mode)
        st = st.copy()
        st["sample_id"] = [f"{script}|{mode}|{i}" for i in range(len(st))]
        parts.append(st)
stress = pd.concat(parts, ignore_index=True)
stress.to_csv(OUT / "stress_rows.csv", index=False, encoding="utf-8-sig")
truth = stress.set_index("sample_id")["target_vessel_id"]
print(f"{len(stress)} damaged rows", flush=True)

records = []
for name in a.zips:
    box = OUT / "box" / name
    if box.exists():
        shutil.rmtree(box)
    (box / "data").mkdir(parents=True)
    (box / "output").mkdir()
    with zipfile.ZipFile(ZIPDIR / f"submit_{name}.zip") as zf:
        zf.extractall(box)
    stress.drop(columns=["target_vessel_id"]).to_csv(box / "data" / "test.csv", index=False, encoding="utf-8-sig")
    shutil.copy(REPO / "data" / "vessel_catalog.csv", box / "data" / "vessel_catalog.csv")
    t0 = time.time()
    proc = subprocess.run([sys.executable, "script.py"], cwd=box, capture_output=True, text=True)
    took = time.time() - t0
    (OUT / f"run_{name}.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr[-4000:], encoding="utf-8")
    if proc.returncode != 0:
        print(f"{name}: script.py failed ({proc.returncode}); see run_{name}.log", flush=True)
        continue
    sub = pd.read_csv(box / "output" / "submission.csv").set_index("sample_id")["target_vessel_id"]
    ok = (sub.reindex(truth.index) == truth)
    key = pd.Series(truth.index.str.rsplit("|", n=1).str[0], index=truth.index)
    for k, v in ok.groupby(key):
        script, mode = k.split("|")
        records.append({"version": name, "script": script, "mode": mode, "n": int(len(v)), "acc": float(v.mean())})
    print(f"{name}: {len(sub)} rows in {took:.0f}s, mean accuracy {ok.mean():.3f}", flush=True)
    pd.DataFrame(records).to_csv(OUT / "stress_matrix.csv", index=False)
print("done", flush=True)
