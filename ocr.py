"""Core: text normalisation, lexicon, metrics, and the TrOCR reader with safe decoding."""
import re
import unicodedata

import numpy as np
import torch
from PIL import Image
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

REVIEW = "[REVIEW] "


# ---------- text + lexicon ----------
def norm(s):
    """Case/space-insensitive form. Labels mix 'tab.' and 'Tab.', so case is ignored."""
    s = unicodedata.normalize("NFKC", str(s or ""))
    return re.sub(r"\s+", " ", s).strip().lower()


def load_lexicon(path):
    """One name per line -> {normalised: display form}."""
    lex = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            lex.setdefault(norm(line), line.strip())
    return lex


# ---------- metrics ----------
def evaluate(preds, truths, lexicon):
    """exact = right name; dangerous = wrong AND a different real medicine;
    safe_wrong = wrong but not a valid name (a pharmacist would catch it)."""
    n = len(truths)
    ok = [norm(p) == norm(t) for p, t in zip(preds, truths)]
    dang = [not o and norm(p) in lexicon for p, o in zip(preds, ok)]
    cer = [Levenshtein.distance(norm(p.replace(REVIEW, "")), norm(t)) / max(1, len(norm(t)))
           for p, t in zip(preds, truths)]
    return {"n": n, "exact": sum(ok) / n, "dangerous": sum(dang) / n,
            "safe_wrong": 1 - sum(ok) / n - sum(dang) / n, "cer": float(np.mean(cer)),
            "review": float(np.mean([p.startswith(REVIEW) for p in preds]))}


# ---------- model ----------
class Reader:
    def __init__(self, model_dir, beams=5):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = TrOCRProcessor.from_pretrained(model_dir)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(self.dev).eval()
        self.model = self.model.half() if self.dev == "cuda" else self.model.float()
        self.tok, self.beams = self.proc.tokenizer, beams
        c = self.model.config
        self.start = c.decoder_start_token_id if c.decoder_start_token_id is not None \
            else self.model.generation_config.decoder_start_token_id

    def pixels(self, paths):
        ims = [Image.open(p).convert("RGB") for p in paths]
        return self.proc(images=ims, return_tensors="pt").pixel_values.to(self.dev, self.model.dtype)

    @torch.no_grad()
    def nbest(self, pv):
        """Beam search -> per image a list of (text, mean log-prob)."""
        out = self.model.generate(pv, num_beams=self.beams, num_return_sequences=self.beams,
                                  max_new_tokens=32, output_scores=True, return_dict_in_generate=True)
        txt = [t.strip() for t in self.tok.batch_decode(out.sequences, skip_special_tokens=True)]
        sc = out.sequences_scores.float().tolist()
        k = self.beams
        return [list(zip(txt[i * k:(i + 1) * k], sc[i * k:(i + 1) * k])) for i in range(len(pv))]

    @torch.no_grad()
    def score(self, pv1, texts):
        """Mean token log-prob of each candidate text for one image (teacher forcing)."""
        lab = self.tok(texts, padding=True, return_tensors="pt").input_ids.to(self.dev)
        dec = torch.cat([torch.full_like(lab[:, :1], self.start), lab[:, :-1]], 1)
        enc = self.model.encoder(pixel_values=pv1).last_hidden_state.expand(len(texts), -1, -1)
        lp = self.model.decoder(input_ids=dec, encoder_hidden_states=enc).logits.float().log_softmax(-1)
        lp = lp.gather(-1, lab.unsqueeze(-1)).squeeze(-1)
        mask = lab != self.tok.pad_token_id
        mask[:, 0] = False  # leading <s>
        return ((lp * mask).sum(1) / mask.sum(1).clamp(min=1)).tolist()

    def analyse(self, paths, lexicon, bs=16, top_k=15):
        """For each image: beams + every nearby lexicon name re-scored by the model."""
        keys, recs = list(lexicon), []
        for s in range(0, len(paths), bs):
            pv = self.pixels(paths[s:s + bs])
            for i, beams in enumerate(self.nbest(pv)):
                near = {}
                for t, _ in beams:
                    for k, d, _ in process.extract(norm(t), keys, scorer=Levenshtein.normalized_distance, limit=top_k):
                        if d <= 0.5:
                            near[k] = min(d, near.get(k, 9))
                cands = sorted(near, key=near.get)[:top_k]
                scored, texts, owner = {}, [], []
                for k in cands:  # try a few casings of each name, keep the best
                    d = lexicon[k]
                    for v in {d, d.lower(), d.capitalize()}:
                        texts.append(v); owner.append(k)
                for k, v in zip(owner, self.score(pv[i:i + 1], texts) if texts else []):
                    scored[k] = max(v, scored.get(k, -1e9))
                recs.append({"beams": beams, "cands": sorted(scored.items(), key=lambda x: -x[1])})
        return recs


def decide(rec, lexicon, margin=0.5, delta=0.1, review=True):
    """Final answer for one image.
    1. Model's free reading clearly beats every list name -> keep it (name probably not on the list).
    2. Best list name clearly beats the runner-up -> commit to it.
    3. Otherwise -> "[REVIEW] best guess" so an unsure read can never pass as a real medicine."""
    raw, raw_s = rec["beams"][0]
    if not rec["cands"]:
        return raw
    (k1, s1) = rec["cands"][0]
    if raw and norm(raw) not in lexicon and raw_s - s1 > delta:
        return raw
    s2 = rec["cands"][1][1] if len(rec["cands"]) > 1 else -1e9
    if s1 - s2 >= margin or not review:
        return lexicon[k1]
    return REVIEW + lexicon[k1]
