# Task 2 — RL for prescription OCR: environment, reward, plan

## Environment 
Single-step episodes. Observation: one handwritten-name crop. Action: the string the
model generates. Reward: computed against the label and the lexicon. Groups of k
samples per image are drawn so a GRPO-style advantage (reward minus group mean) can
be formed without a learned value model.

## Reward (`rl.py: reward`)
| outcome | reward |
|---|---|
| correct name (case/space-insensitive) | +1.0 |
| `[REVIEW] <guess>`, guess correct | +0.2 |
| `[REVIEW]` (abstain), guess wrong or empty | 0.0 |
| wrong, not a lexicon name (pharmacist catches it) | −0.5 |
| wrong **and** a different lexicon name (dangerous) | −3.0 |
| malformed: empty, >40 chars, non-ASCII, two names, tag mid-string | −1.0 |

What it teaches. Committing to a name with confidence p has expected reward
p − 3(1−p). Abstaining is worth about 0. So the policy should commit only when p > 0.75.
That is a calibration target we can measure. A deliberate misspelling (−0.5) is always
worse than abstaining (0), so the model cannot hide from the danger penalty by misspelling.

## Trying to break it (`rl.py`)
Each gaming policy is scored with the same reward on validation, using the model's real
n-best outputs. The policies are:
- always abstain
- always output the most common name
- misspell every answer on purpose
- hedge with "A / B"
- Cyrillic look-alike letters
- case or space noise
- the tag placed mid-string
- empty output

The reward counts as robust only if every gaming policy scores below the best honest
policy. One design I rejected was partial credit by CER (1 − CER). It is gameable: raw
non-lexicon strings earn nearly full credit and carry no danger penalty. The script
prints this comparison.

## Is RL worth running? (`rl.py`)
These are measured before spending GPU hours:
1. **pass@1 vs pass@8 (T = 1).** If the right answer often appears among the samples but
   not on top, RL has something to reweight. If pass@8 ≈ pass@1, it has nothing.
2. **Share of images whose 8 samples get different rewards.** GRPO learns only from these.
3. **AUROC of the sequence log-prob for correct vs wrong.** If the model already "knows
   when it doesn't know", the commit-or-abstain behaviour is learnable from its own signal.

## Full pipeline (if the numbers say go)
1. **Start point:** the SFT checkpoint (fine-tuned TrOCR-base). Keep a frozen copy as the
   KL reference.
2. **Action space:** add `[REVIEW]` as a single new token, initialised from the mean
   embedding. Run a short SFT warm-up where low-confidence training items are relabelled
   as `[REVIEW] <label>`, so the action exists before RL.
3. **GRPO:**
   - Sampling: 8 samples per image, temperature 1.0.
   - Advantage: reward minus group mean, divided by group std.
   - Loss: clipped policy loss plus KL to the reference with β = 0.02–0.05. The KL stops
     the model drifting into strange spellings.
   - Optimiser: LR 1e-6 to 5e-6, batch of 32 images (256 samples).
   - Compute: about 2–3k steps on one T4/A10.
4. **Data:** the train split only. The val split is used for early stopping on the
   utility metric `exact − 3·dangerous`. The test set is touched once at the end.
5. **Guards:**
   - Watch the abstain rate. Collapse to always-abstain is the main failure mode.
   - Watch the dangerous rate and the average output length.
   - Re-run `rl.py` against the RL checkpoint's outputs. A trained policy finds
     exploits a hand-written attack misses.
   - Spot-check 50 outputs by eye every 500 steps.
6. **Ablations:** penalty −3 vs −5, with and without the +0.2 guess bonus, and KL β.
   Report the trade-off curve between dangerous rate and coverage, not a single number.
7. **Alternative if headroom is low:** spend the compute on more SFT data instead. That
   means synthetic renderings of lexicon names in handwriting fonts, plus hard-negative
   pairs of look-alike drug names.
