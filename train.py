"""Fine-tune TrOCR on the train split.
python train.py --model microsoft/trocr-small-handwritten --out runs/small --epochs 12 --lr 5e-5 --bs 24
"""
import argparse, json, os
import pandas as pd, torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms as T
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_cosine_schedule_with_warmup
from ocr import norm

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--out"); ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--images", default="/content/data/Dataset/Train_Set")
a = ap.parse_args()
torch.manual_seed(42)

sp = pd.read_csv("splits.csv")
train, val = sp[sp.split == "train"], sp[sp.split == "val"]
proc = TrOCRProcessor.from_pretrained(a.model)
tok = proc.tokenizer
model = VisionEncoderDecoderModel.from_pretrained(a.model).cuda()
start = model.config.decoder_start_token_id
if start is None:
    start = model.generation_config.decoder_start_token_id
model.config.decoder_start_token_id = start
model.config.pad_token_id = tok.pad_token_id

aug = T.Compose([T.RandomApply([T.RandomAffine(4, (0.03, 0.03), (0.92, 1.05), 4, fill=255)], p=0.8),
                 T.RandomApply([T.ColorJitter(0.3, 0.3)], p=0.5)])


def batches(df, train_mode):
    def collate(rows):
        ims = [Image.open(os.path.join(a.images, f)).convert("RGB") for f, _ in rows]
        if train_mode:
            ims = [aug(im) for im in ims]
        pv = proc(images=ims, return_tensors="pt").pixel_values
        lab = tok([t for _, t in rows], padding=True, return_tensors="pt").input_ids
        lab[lab == tok.pad_token_id] = -100
        return pv, lab
    rows = list(zip(df.Images, df.Text.astype(str)))
    return DataLoader(rows, batch_size=a.bs, shuffle=train_mode, num_workers=2, collate_fn=collate, drop_last=train_mode)


dl, vdl = batches(train, True), batches(val, False)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
sched = get_cosine_schedule_with_warmup(opt, int(0.06 * a.epochs * len(dl)), a.epochs * len(dl))
scaler = torch.cuda.amp.GradScaler()
best, log = -1, []
for ep in range(1, a.epochs + 1):
    model.train()
    for pv, lab in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(pixel_values=pv.cuda(), labels=lab.cuda()).loss
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
    model.eval(); preds = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for pv, _ in vdl:
            preds += tok.batch_decode(model.generate(pv.cuda(), max_new_tokens=32), skip_special_tokens=True)
    acc = sum(norm(p) == norm(t) for p, t in zip(preds, val.Text)) / len(val)
    log.append({"epoch": ep, "val_exact_greedy": round(acc, 4)}); print(log[-1], flush=True)
    if acc > best:  # keep the best epoch
        best = acc; model.save_pretrained(a.out); proc.save_pretrained(a.out)
json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
