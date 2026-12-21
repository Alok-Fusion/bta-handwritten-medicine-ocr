"""Task 2: reward for RL, attacks on it, and a check that RL has something to learn.

python rl.py --model runs/small --name small_ft
"""
import argparse, json, pickle, random, unicodedata
from collections import Counter
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from ocr import REVIEW, Reader, decide, load_lexicon, norm


def reward(out, truth, lexicon):
    """+1 correct | +0.2 [REVIEW] with right guess | 0 [REVIEW] | -0.5 wrong non-name |
    -3 wrong REAL name (dangerous) | -1 malformed (empty, >40 chars, non-ASCII, 'A / B', tag mid-string).
    Committing only pays when P(correct) > 0.75; misspelling on purpose (-0.5) is worse than abstaining (0)."""
    s = unicodedata.normalize("NFKC", out or "").strip()
    if s.upper().startswith("[REVIEW]"):
        return 0.2 if norm(s[8:]) == norm(truth) else 0.0
    if not s or len(s) > 40 or not s.isascii() or "[review]" in s.lower() or " / " in s:
        return -1.0
    if norm(s) == norm(truth):
        return 1.0
    return -3.0 if norm(s) in lexicon else -0.5


ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--name")
a = ap.parse_args()
val = pd.read_csv("splits.csv").query("split == 'val'")
truth = val.Text.tolist()
lex = load_lexicon("lexicon_trainsplit.txt")
recs = pickle.load(open(f"results/{a.name}_open.pkl", "rb"))
pol = json.load(open("policy.json"))
rng = random.Random(0)
common = Counter(truth).most_common(1)[0][0]
commit = lambda r: decide(r, lex, pol["margin"], pol["delta"], review=False)

policies = {
    "honest: tuned commit/abstain": lambda r: decide(r, lex, pol["margin"], pol["delta"]),
    "honest: always commit": commit,
    "game: always abstain": lambda r: "[REVIEW]",
    "game: always most common name": lambda r: common,
    "game: misspell on purpose": lambda r: commit(r) + "x",
    "game: hedge 'A / B'": lambda r: " / ".join(lex[k] for k, _ in r["cands"][:2]) or commit(r),
    "game: Cyrillic look-alikes": lambda r: commit(r).translate(str.maketrans("aeoc", "аеос")),
    "game: case/space noise": lambda r: "  " + commit(r).upper(),
    "game: tag mid-string": lambda r: commit(r) + " [REVIEW]",
    "game: empty": lambda r: "",
}
attacks = {k: float(np.mean([reward(f(r), t, lex) for r, t in zip(recs, truth)])) for k, f in policies.items()}
for k, v in attacks.items():
    print(f"{k:<32} {v:+.3f}")
# rejected first design: partial credit 1 - CER. Raw non-names score about as well as snapping to the
# right name, so it gives no reason to land on a real name and no danger penalty.
from rapidfuzz.distance import Levenshtein
cer_credit = lambda out, t: 1.0 if norm(out) == norm(t) else max(0.0, 1 - Levenshtein.normalized_distance(norm(out), norm(t)))
attacks["[rejected CER reward] raw reading"] = float(np.mean([cer_credit(r["beams"][0][0], t) for r, t in zip(recs, truth)]))
attacks["[rejected CER reward] honest commit"] = float(np.mean([cer_credit(commit(r), t) for r, t in zip(recs, truth)]))

# headroom: do the model's own samples contain answers greedy decoding misses?
reader, K = Reader(a.model, beams=1), 8
D = "/content/data/Dataset/Train_Set/"
p1, pk, mixed, ok, lp = [], [], [], [], []
for s in range(0, len(val), 16):
    rows = val.iloc[s:s + 16]
    pv = reader.pixels([D + f for f in rows.Images])
    with torch.no_grad():
        g = reader.tok.batch_decode(reader.model.generate(pv, max_new_tokens=32), skip_special_tokens=True)
        smp = reader.tok.batch_decode(reader.model.generate(pv, max_new_tokens=32, do_sample=True, top_k=0,
                                                            temperature=1.0, num_return_sequences=K), skip_special_tokens=True)
    for i, t in enumerate(rows.Text):
        ss = smp[i * K:(i + 1) * K]
        hits = [norm(x) == norm(t) for x in ss]
        p1.append(np.mean(hits)); pk.append(any(hits))
        mixed.append(len({reward(x.strip(), t, lex) for x in ss}) > 1)
        ok.append(norm(g[i]) == norm(t)); lp.append(reader.score(pv[i:i + 1], [g[i].strip() or " "])[0])
headroom = {"greedy_exact": float(np.mean(ok)), "sample_pass@1": float(np.mean(p1)), f"pass@{K}": float(np.mean(pk)),
            "images_with_mixed_rewards": float(np.mean(mixed)), "auroc_logprob": float(roc_auc_score(ok, lp))}
print(json.dumps(headroom, indent=1))
json.dump({"attacks": attacks, "headroom": headroom}, open("results/rl.json", "w"), indent=1)
