# Reproduction notes

## Feasibility check: Colab free T4 (15 GB), 2026-12-05
- Repo commit 01598e5e; Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1, numpy 2.3.4, pysodmetrics 1.7.1, hydra-core 1.3.2
- Data counts match paper: train 1450; test Kvasir 100, ClinicDB 62, ColonDB 380, CVC-300 60, ETIS 196
- Batch 12: CUDA out of memory. Batch 8: 1 epoch 6.6 min (incl. model load and save), peak 10.4 GB, 20 epochs <= 2.2 h
- Logged loss: step 1 4.868, 51 3.387, 101 1.707, 151 2.027

## Deviations to document
- Batch size 8 instead of 12
- torch 2.14 instead of the pinned 2.4
- Seed 1024 set by us (train.py leaves seeding commented out)
- Paper mentions multi-scale training for polyps; released train.py does not do it

## Full run (see `notebooks/02_train.ipynb` and `notebooks/03_evaluate.ipynb`)
- 20 epochs, batch 8: 2.38 h on T4, peak 11.3 GB. Runtime disconnected before scoring; evaluated from the epoch-20 checkpoint on a free CPU runtime.
- Extra deviations: inference on CPU via a wrapper (test.py unchanged); one unused line in eval.py (MSIoU) commented out for pysodmetrics 1.7.1.
- Kvasir: mDice 0.918 (paper 0.928), mIoU 0.872 (paper 0.879), MAE 0.023
- CVC-ClinicDB: mDice 0.881 (paper 0.907), mIoU 0.828 (paper 0.856), MAE 0.016
