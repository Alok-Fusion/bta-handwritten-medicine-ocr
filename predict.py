"""python predict.py --images <DIR> --lexicon <FILE> --out preds.csv

Writes filename,prediction. Unsure reads are written as "[REVIEW] <best guess>"
so they can never be mistaken for a valid medicine name.
"""
import argparse, json, os, sys, zipfile
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ocr import Reader, decide, load_lexicon  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--lexicon", required=True)
ap.add_argument("--out", default="preds.csv")
ap.add_argument("--model", default=os.path.join(HERE, "model"))
a = ap.parse_args()

if not os.path.exists(os.path.join(a.model, "config.json")):  # fetch weights once
    import gdown
    url = open(os.path.join(HERE, "WEIGHTS_URL")).read().strip()
    os.makedirs(a.model, exist_ok=True)
    gdown.download(url, os.path.join(a.model, "w.zip"), quiet=False, fuzzy=True)
    zipfile.ZipFile(os.path.join(a.model, "w.zip")).extractall(a.model)

policy = json.load(open(os.path.join(HERE, "policy.json")))
lex = load_lexicon(a.lexicon)
files = sorted(f for f in os.listdir(a.images) if f.lower().endswith((".jpg", ".jpeg", ".png")))
recs = Reader(a.model).analyse([os.path.join(a.images, f) for f in files], lex)
preds = [decide(r, lex, policy["margin"], policy["delta"]) for r in recs]
pd.DataFrame({"filename": files, "prediction": preds}).to_csv(a.out, index=False)
print(f"wrote {len(files)} predictions to {a.out}")
