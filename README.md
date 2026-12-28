# Uncertainty-aware polyp segmentation with SAM2-UNet and flip test-time augmentation


Reproduction of [SAM2-UNet](https://github.com/WZH0120/SAM2-UNet) for polyp segmentation, extended at inference with four-view flip test-time augmentation (TTA) and pixel-wise uncertainty maps.

**Authors:** Hameed Ur Rehman (Department of Computer Science, Air University, Islamabad, Pakistan) and Rida E Zehra Dars (DHA Suffa University, Karachi, Pakistan).

## What is ours

The network, its layers and the training code are the SAM2-UNet authors' work and are not copied here; the notebooks clone their repository at commit `01598e5`. We add:

- `scripts/tta.py`: averages predictions over four flips and saves the per-pixel standard deviation as an uncertainty map. No retraining and no new parameters.
- `scripts/analysis.py`: comparison with the paper, Dice by polyp size, failure counts and figures.

![Input, ground truth, single-pass output, TTA output and uncertainty map for three test images](figures/tta_examples.png)

*Left to right: input, ground truth, single pass, four-view TTA, uncertainty map. Numbers are Dice at threshold 0.5. These are selected examples, not typical ones: TTA helps in the first two rows and hurts in the third.*

## Repository structure

```
scripts/      TTA and analysis code
notebooks/    Colab notebooks, numbered in the order they are run
results/      metrics, per-image scores and logs (baseline/ and tta/)
figures/      training loss, comparisons and example outputs
docs/         notes on how our setup differs from the original
```

## Results

| Dataset | Images | mDice, paper | mDice, ours | mDice, ours + TTA | Error, uncertain pixels | Error, other pixels |
|---|---|---|---|---|---|---|
| Kvasir | 100 | 0.928 | 0.918 | 0.915 | 25.6% | 0.91% |
| CVC-ClinicDB | 62 | 0.907 | 0.881 | 0.892 | 46.8% | 0.53% |
| CVC-ColonDB | 380 | 0.808 | 0.805 | 0.805 | 34.9% | 1.59% |
| CVC-300 | 60 | 0.894 | 0.890 | 0.897 | 22.7% | 0.28% |
| ETIS | 196 | 0.796 | 0.778 | 0.785 | 25.9% | 0.73% |

A pixel is uncertain if its standard deviation is above 0.1. These results come from one training run, so small differences should be read with caution. TTA makes inference about four times slower. Full tables and raw files are in [`results/`](results/README.md).

## How to run

The notebooks are written for Google Colab and save to `MyDrive/DL_Project_results/`. They download the PraNet polyp split and the SAM2 Hiera-L weights.

1. `notebooks/01_feasibility.ipynb`: checks the setup and times one epoch (GPU).
2. `notebooks/02_train.ipynb`: trains for 20 epochs (2.38 h on a Tesla T4).
3. `notebooks/03_evaluate.ipynb`: scores the five test sets.
4. `notebooks/04_tta_and_analysis.ipynb`: runs TTA and the analysis.
5. `notebooks/05_walkthrough.ipynb`: a single walkthrough that loads the saved results. It needs the Drive files from the steps above.

To use the scripts outside the notebooks, install `requirements.txt`, set the paths at the top of each script, and run them from inside a clone of the SAM2-UNet repository.

Settings: 352 x 352 input, AdamW, learning rate 0.001, batch size 8, seed 1024, PyTorch 2.14. Differences from the original setup are listed in [`docs/reproduction_notes.md`](docs/reproduction_notes.md). The trained checkpoint and the datasets are not included in this repository.

## Credits

- X. Xiong et al., "SAM2-UNet: Segment Anything 2 makes strong encoder for natural and medical image segmentation," *Visual Intelligence*, 2026. Code: https://github.com/WZH0120/SAM2-UNet (Apache-2.0).
- Data split: https://github.com/DengPingFan/PraNet

An AI assistant (Claude, by Anthropic) helped write the scripts and run the evaluation.

This is research code and is not for clinical use.
