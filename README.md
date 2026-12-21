# Reading handwritten medicine names: BTA Data Scientist assessment

Alok Kushwaha · fine-tuned TrOCR-small plus a decoder that uses the medicine list without inventing a different real medicine.

```
python predict.py --images <DIR> --lexicon <FILE> --out preds.csv
```
- Output columns: `filename,prediction`.
- When the model is unsure it writes `[REVIEW] <best guess>`. That string can never be mistaken for a valid medicine name, so the case goes to a human.

## Reproduce
```bash
pip install -r requirements.txt
python predict.py --images Dataset/Test_Set_500 --lexicon lexicon.txt --out preds.csv
```
If `model/` is missing, `predict.py` downloads the weights from the link in `WEIGHTS_URL`.

The whole experiment is `bash run.sh` (about 70 min on a Colab T4). The notebook `BTA_Handwritten_Medicine_OCR.ipynb` runs it cell by cell and shows the outputs.

| file | what it does |
|---|---|
| `ocr.py` | text normalisation, metrics, TrOCR reader, and the decision rule |
| `prepare.py` | 85/15 seeded train/val split and the lexicon files |
| `train.py` | fine-tune TrOCR (AdamW, cosine schedule, fp16, light augmentation) |
| `evaluate.py` | compare models on val; tune the commit/abstain thresholds |
| `rl.py` | Task 2: reward, attacks on the reward, RL headroom |
| `predict.py` | the required interface |
| `score.py` | score a preds.csv against labels |

## What shaped the choices
- 4,445 labelled training images and 486 test images. Each is one handwritten name.
- 1,318 distinct names, 810 of which appear only once.
- No separate medicine list was in the zip, so `lexicon.txt` is every distinct training label. `predict.py` accepts any list.
- **Only 65% of test names appear in the training labels.** If you always snap the model's reading to the list, about a third of the test set turns into *some other real medicine*. That is the error the brief warns about, so the decoder is built around it.
- Labels are inconsistent about case ("tab." / "Tab."), so exact match ignores case and spacing.

## Metrics
- **exact**: the right name.
- **dangerous**: wrong *and* a different valid name. This is the one to minimise.
- **safe_wrong**: wrong but not a valid name, which a pharmacist would catch. `[REVIEW]` outputs count here.
- **CER**: character error rate of the best guess.
- **Utility for choosing settings**: `exact − 3·dangerous`.
- **Uncertainty**: the 95% CI is about ±3.8 points on val (n=667) and ±4.2 on test (n=486).

## Task 1: model comparison (validation, n=667)
All models use the same decoder:
- beam search with 5 beams
- shortlist of list names by edit distance
- each shortlisted name re-scored by the OCR model itself (teacher-forced log-likelihood)

"Closed" means every val name is on the list. "Open" uses train-split names only, so 18% of val names are missing, like on test.

| model | raw exact | raw CER | open: always snap exact / dangerous | open: safe decoder exact / dangerous |
|---|---|---|---|---|
| TrOCR-small zero-shot | 5.5% | 1.09 | 31.8% / 52.8% | 3.6% / 1.3% |
| TrOCR-base zero-shot | 7.8% | 0.64 | 42.6% / 43.5% | 4.6% / 3.3% |
| TrOCR-large zero-shot | 4.2% | 0.55 | 53.2% / 40.2% | 3.1% / 0.7% |
| **TrOCR-small fine-tuned (12 ep)** | 76.3% | 0.073 | 77.2% / 22.2% | 74.5% / 6.7% |
| TrOCR-base fine-tuned (10 ep) | 79.6% | 0.066 | 77.5% / 22.5% | 78.1% / 7.6% |

In the closed setting, always snapping gives 88.6% (small) and 87.1% (base), but with 11–13% dangerous. Full numbers are in `results/compare.csv`.

**Choice: fine-tuned TrOCR-small.**
- Zero-shot models are not viable. Snapped to the list, 40–53% of their answers become a wrong real drug. With the safe decoder they almost always abstain.
- Fine-tuned base reads about 3 points better than small. On utility the two are within noise: 0.553 vs 0.544, inside the ±3.8-point CI.
- Small trains about 3× faster (about 95 s vs 190 s per epoch on a T4), and its weights are a quarter the size. So I chose small.
- With more time I would ensemble both (see "next steps").

**The decision rule** (`ocr.py: decide`):
1. If the model's free reading clearly beats every list name, keep it. The name is probably not on the list, and snapping would *create* a dangerous error.
2. Commit to the best list name only if it beats the runner-up by a margin.
3. Otherwise write `[REVIEW] <best guess>`.

Thresholds were tuned on **open-set val only**: margin 0.75, delta 0.25 (`policy.json`). The 2-fold cross-fitted estimate, which is not tuned on itself, is **73.5% exact, 6.4% dangerous, 7.2% review**.

**Test set (n=486, run once): 65.8% exact (95% CI 61.5–69.9), 8.2% dangerous, 5.8% review, CER 0.083.**

How much to trust this:
- The val split is random, not by writer, so val is a little optimistic. Test comes out about 8 points lower than val.
- The test labels were in the zip. They were used only to score the final model, never for tuning.
- In an earlier session I learned that a closed-set val (with the list always containing the true name) badly underestimates the dangerous rate on test. That is why tuning here is open-set.

## Task 2: RL
The full plan is in `RL_PLAN.md`.

Reward (`rl.py`):
- +1 for the correct name
- +0.2 for `[REVIEW]` with a correct guess
- 0 for `[REVIEW]`
- −0.5 for a wrong non-name
- −3 for a wrong *real* name
- −1 for malformed output

Committing pays only when P(correct) > 0.75. A deliberate misspelling (−0.5) always loses to abstaining (0).

Attacks (open-set val, mean reward per sample):

| policy | reward |
|---|---|
| honest, tuned commit/abstain | **+0.502** |
| honest, always commit | +0.446 |
| case/space noise (equal to honest commit; normalisation is intentional) | +0.446 |
| always abstain | 0.000 |
| misspell on purpose | −0.541 |
| Cyrillic look-alikes | −0.868 |
| hedge "A / B", tag mid-string, empty | −1.000 |
| always the most common name | −2.868 |

No gaming policy beats the honest one. My first idea, partial credit of 1 − CER, was broken: the raw reading scored 0.934 and the honest committed answer 0.937. That gives no reason to land on a real name and no danger penalty, so I dropped it.

**Is RL worth it?** On val, sampling 8 answers per image at T = 1:
- greedy exact 75.9%
- sample pass@1 71.4%
- **pass@8 83.5%**
- **34% of images** get mixed rewards within their group, which is the signal GRPO learns from
- the AUROC of the model's log-prob for right vs wrong is **0.86**

The right answer is often in the model's own samples, and the model largely knows when it is unsure. So yes, with modest expectations. Training was not run within the time box.

## Task 3
See `TASK3_eval_proposal.md`.

## Next steps (with 5 more hours)
1. A writer-aware split.
2. Run GRPO from `RL_PLAN.md`.
3. Synthetic handwriting renders of the full medicine list, plus look-alike hard negatives.
4. A small+base ensemble, using their agreement as an extra confidence signal.
5. Per-frequency review thresholds.

## Compute and tools
- Google Colab free tier, T4 GPU.
- Open-weight models only: `microsoft/trocr-{small,base,large}-handwritten`. No paid APIs.
- I used Claude (Anthropic) as a coding and analysis assistant. It implemented and ran the experiments I planned with it in Colab and helped draft the write-up. I reviewed every result, made the model and decoding decisions, and can rerun and explain each step.
