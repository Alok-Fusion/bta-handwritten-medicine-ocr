"""python score.py preds.csv Test_Label_500.csv lexicon.txt"""
import json, sys
import pandas as pd
from ocr import evaluate, load_lexicon
p, t = pd.read_csv(sys.argv[1]).fillna(""), pd.read_csv(sys.argv[2])
m = t.merge(p, left_on="Images", right_on="filename")
print(json.dumps({k: round(v, 4) for k, v in evaluate(m.prediction.tolist(), m.Text.tolist(), load_lexicon(sys.argv[3])).items()}, indent=1))
