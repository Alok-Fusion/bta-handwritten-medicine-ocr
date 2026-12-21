"""Compare models on the validation split and pick the commit/abstain thresholds.

python evaluate.py --model runs/small --name small_ft            # adds a row to results/compare.csv
python evaluate.py --model runs/small --name small_ft --tune     # also writes policy.json

Two lexicons are used:
  closed : all training names (every val name is on the list)
  open   : train-split names only (18% of val names missing, like the test set)
Thresholds are tuned on the open setting, objective = exact - 3 * dangerous,
with 2-fold cross-fitting so the reported number is not tuned on itself.
"""
import argparse, itertools, json, os, pickle
import numpy as np, pandas as pd
from ocr import Reader, decide, evaluate, load_lexicon

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--name"); ap.add_argument("--tune", action="store_true")
ap.add_argument("--images", default="/content/data/Dataset/Train_Set/")
a = ap.parse_args()
os.makedirs("results", exist_ok=True)

val = pd.read_csv("splits.csv").query("split == 'val'")
truth = val.Text.tolist()
reader = Reader(a.model)
rows = {"model": a.name}
for setting, lexfile in [("closed", "lexicon.txt"), ("open", "lexicon_trainsplit.txt")]:
    lex = load_lexicon(lexfile)
    recs = reader.analyse([a.images + f for f in val.Images], lex)
    pickle.dump(recs, open(f"results/{a.name}_{setting}.pkl", "wb"))
    raw = evaluate([r["beams"][0][0] for r in recs], truth, lex)
    snap = evaluate([decide(r, lex, review=False, delta=99) for r in recs], truth, lex)
    safe = evaluate([decide(r, lex) for r in recs], truth, lex)
    rows.update({f"{setting}_raw_exact": raw["exact"], f"{setting}_raw_cer": raw["cer"],
                 f"{setting}_snap_exact": snap["exact"], f"{setting}_snap_dangerous": snap["dangerous"],
                 f"{setting}_safe_exact": safe["exact"], f"{setting}_safe_dangerous": safe["dangerous"],
                 f"{setting}_safe_review": safe["review"]})

df = pd.read_csv("results/compare.csv") if os.path.exists("results/compare.csv") else pd.DataFrame()
df = pd.concat([df[df.get("model", pd.Series(dtype=str)) != a.name], pd.DataFrame([rows])])
df.round(3).to_csv("results/compare.csv", index=False)
print(pd.DataFrame([rows]).round(3).T.to_string())

if a.tune:
    lex = load_lexicon("lexicon_trainsplit.txt")
    recs = pickle.load(open(f"results/{a.name}_open.pkl", "rb"))
    grid = list(itertools.product([0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0], [-0.5, -0.25, 0, 0.1, 0.25, 0.5, 1.0, 99]))

    def score(idx, m, d):
        e = evaluate([decide(recs[i], lex, m, d) for i in idx], [truth[i] for i in idx], lex)
        return e, e["exact"] - 3 * e["dangerous"]

    allidx = np.arange(len(recs))
    m, d = max(grid, key=lambda g: score(allidx, *g)[1])
    perm = np.random.default_rng(0).permutation(len(recs)); A, B = perm[:len(perm) // 2], perm[len(perm) // 2:]
    cross = []
    for fit, test in [(A, B), (B, A)]:
        g = max(grid, key=lambda g: score(fit, *g)[1])
        cross.append(score(test, *g)[0])
    cross = {k: float(np.mean([c[k] for c in cross])) for k in cross[0]}
    json.dump({"margin": m, "delta": d, "val_open_crossfit": cross}, open("policy.json", "w"), indent=1)
    print("policy:", {"margin": m, "delta": d}, "cross-fitted open-set val:", {k: round(v, 3) for k, v in cross.items()})
