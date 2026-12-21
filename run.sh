#!/bin/bash
# Everything, in order (~70 min on a Colab T4). Logs in logs/.
set -x
mkdir -p logs results
python prepare.py
for m in small base large; do   # zero-shot baselines
  python evaluate.py --model microsoft/trocr-$m-handwritten --name ${m}_zeroshot > logs/eval_${m}_zeroshot.log 2>&1
done
python train.py --model microsoft/trocr-small-handwritten --out runs/small --epochs 12 --lr 5e-5 --bs 24 > logs/train_small.log 2>&1
python evaluate.py --model runs/small --name small_ft --tune > logs/eval_small_ft.log 2>&1
python train.py --model microsoft/trocr-base-handwritten --out runs/base --epochs 10 --lr 3e-5 --bs 16 > logs/train_base.log 2>&1
python evaluate.py --model runs/base --name base_ft > logs/eval_base_ft.log 2>&1
python rl.py --model runs/small --name small_ft > logs/rl.log 2>&1
python -c "from transformers import VisionEncoderDecoderModel as M, TrOCRProcessor as P; M.from_pretrained('runs/small').half().save_pretrained('model'); P.from_pretrained('runs/small').save_pretrained('model')"
python predict.py --images /content/data/Dataset/Test_Set_500 --lexicon lexicon.txt --out preds.csv > logs/predict.log 2>&1
python score.py preds.csv /content/data/Dataset/Test_Label_500.csv lexicon.txt > logs/test_score.log 2>&1
(cd model && zip -q -r ../model.zip .)
zip -q -r repo.zip *.py *.sh *.md requirements.txt lexicon.txt lexicon_trainsplit.txt splits.csv policy.json preds.csv results/*.csv results/*.json logs
echo ALLDONE
