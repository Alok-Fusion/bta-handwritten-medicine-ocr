"""85/15 seeded split of the labelled training images + the two lexicon files."""
import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv("/content/data/Dataset/Train_Label.csv")
tr, va = train_test_split(df, test_size=0.15, random_state=42)
pd.concat([tr.assign(split="train"), va.assign(split="val")]).to_csv("splits.csv", index=False)
save = lambda names, f: open(f, "w").write("\n".join(sorted(set(names.astype(str).str.strip()))) + "\n")
save(df.Text, "lexicon.txt")              # all training names (what predict.py uses)
save(tr.Text, "lexicon_trainsplit.txt")   # train-split only: 18% of val names missing, like test
print(len(tr), "train /", len(va), "val")
