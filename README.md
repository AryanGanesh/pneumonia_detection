# Chest X-Ray Pneumonia Detection

Binary classification of pediatric chest X-rays (`NORMAL` vs `PNEUMONIA`) comparing a custom CNN trained from scratch against two ImageNet-pretrained networks, MobileNetV2 and ResNet50, adapted with transfer learning. Built with TensorFlow/Keras.

**Result in one line:** MobileNetV2 is the best model, with 86.2% test accuracy, 0.973 ROC-AUC and 99.0% sensitivity, trained in about 26 minutes.

**Contents:** [Summary](#summary) | [Dataset](#dataset) | [Approach](#approach) | [Results](#results) | [Analysis](#analysis) | [Reproduce](#reproduce) | [Repository layout](#repository-layout) | [Limitations](#limitations) | [Future work](#future-work) | [References](#references)

---

## Summary

| Question | Answer |
|---|---|
| Does it find pneumonia? | Yes. All models catch 386 to 387 of 390 cases (sensitivity 99.0% to 99.2%) |
| Where does it struggle? | Healthy X-rays. Specificity is only 56% to 65% |
| Best model? | MobileNetV2: highest accuracy, F1 and AUC, best specificity, about 1/10 the parameters of ResNet50 |
| Does transfer learning help? | Yes. Better on every metric except sensitivity (a tie), and far more stable to train |
| Biggest caveat | Validation accuracy is about 97%, but test accuracy is 83% to 86% because the test set is distributed differently |

Because the data is imbalanced and a missed pneumonia case is costlier than a false alarm, the evaluation centres on sensitivity, specificity and ROC-AUC, not accuracy alone.

## Dataset

**Chest X-Ray Images (Pneumonia)**, Kermany et al. (2018), on [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). It holds 5,856 anterior-posterior chest X-rays of children aged 1 to 5 from Guangzhou Women and Children's Medical Center, labelled `NORMAL` or `PNEUMONIA` (bacterial and viral combined).

The dataset is not stored here. The script downloads it automatically.

**Splits used**

| Split | NORMAL | PNEUMONIA | Total | Normal share |
|---|---|---|---|---|
| Train | 1,075 | 3,120 | 4,195 | 25.6% |
| Validation | 274 | 763 | 1,037 | 26.4% |
| Test | 234 | 390 | 624 | 37.5% |

Two deliberate choices:

- **Re-split validation.** The original validation folder has only 16 images, so it was merged into train and re-split 80/20.
- **Split by patient.** Several X-rays can come from one patient, so the split groups by patient ID (parsed from file names) to prevent the same patient appearing in both train and validation. The official test set is used once, for final evaluation only.

## Approach

**Pipeline:** download data, build patient-aware splits, load and augment images, train three models, evaluate once on the test set, save all tables and plots.

**Models**

| Model | Description | Parameters |
|---|---|---|
| Custom CNN | 4 blocks of 2 x (Conv, BatchNorm, ReLU) with max pooling, then global average pooling, dropout and a dense head. Trained from scratch | 1.21 M |
| MobileNetV2 | ImageNet weights, lightweight backbone, new classification head | 2.26 M |
| ResNet50 | ImageNet weights, deeper backbone, new classification head | 23.59 M |

**Transfer learning, in two phases.** Phase 1 trains only the new head with the backbone frozen. Phase 2 unfreezes the last 30 backbone layers and fine-tunes at a much lower learning rate, keeping BatchNorm layers frozen.

**Training configuration**

| Setting | Value |
|---|---|
| Input | 224 x 224, 3 channels, scaled to each backbone's expected range |
| Augmentation (train only) | Rotation 0.05, zoom 0.1, translation 0.05, contrast 0.1. No horizontal flip, since chest anatomy is not left-right symmetric |
| Loss and optimizer | Binary cross-entropy, Adam |
| Class weights | NORMAL 1.95, PNEUMONIA 0.67 (balanced, from training counts) |
| Learning rate | 1e-3 for the CNN and for head training; 1e-5 for fine-tuning |
| Epoch budget | CNN up to 30; transfer models 8 head + up to 12 fine-tune |
| Callbacks | Early stopping on validation loss (patience 6 for the CNN, 3 and 4 for the two transfer phases); learning-rate cut by 0.3 after 2 stagnant epochs |
| Batch size, seed | 32, 42 |
| Decision threshold | 0.5 |

## Results

All numbers are from the untouched official test set (624 images).

**Performance**

| Model | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Custom CNN | 0.8285 | 0.7894 | 0.9897 | 0.5598 | 0.8783 | 0.9559 |
| **MobileNetV2** | **0.8622** | **0.8248** | 0.9897 | **0.6496** | **0.8998** | **0.9731** |
| ResNet50 | 0.8478 | 0.8079 | **0.9923** | 0.6068 | 0.8907 | 0.9628 |

**Errors**

| Model | True Neg. | False Pos. | False Neg. | True Pos. | Missed pneumonia | Healthy flagged |
|---|---|---|---|---|---|---|
| Custom CNN | 131 | 103 | 4 | 386 | 1.0% | 44.0% |
| MobileNetV2 | 152 | 82 | 4 | 386 | 1.0% | 35.0% |
| ResNet50 | 142 | 92 | 3 | 387 | 0.8% | 39.3% |

**Validation vs test**

| Model | Validation accuracy (best epoch) | Test accuracy | Gap |
|---|---|---|---|
| Custom CNN | 0.968 | 0.829 | 14.0 pts |
| MobileNetV2 | 0.975 | 0.862 | 11.3 pts |
| ResNet50 | 0.972 | 0.848 | 12.4 pts |

**Efficiency**

| Model | Parameters | Epochs run | Training time |
|---|---|---|---|
| Custom CNN | 1,208,161 | 22 | 342.2 min |
| MobileNetV2 | 2,259,265 | 20 | 25.8 min |
| ResNet50 | 23,589,761 | 14 | 46.1 min |

Training times were measured on the local machine used for this run and will differ on other hardware. Confusion matrices, ROC curves, training curves and misclassified-image plots are in [`results/`](results/).

## Analysis

- **Transfer learning helps.** MobileNetV2 beats the custom CNN on accuracy (0.862 vs 0.829), specificity (0.650 vs 0.560) and AUC (0.973 vs 0.956), and trains about 13 times faster in this run. The custom CNN's validation accuracy swings between roughly 0.51 and 0.97 across epochs, while MobileNetV2's curves are smooth.
- **Bigger is not better.** ResNet50 has about 10 times MobileNetV2's parameters yet scores lower on accuracy, specificity and AUC. Its validation loss turns unstable once fine-tuning begins while training accuracy keeps rising, which points to overfitting at this dataset size.
- **Safe direction of error, but costly.** Missing 3 to 4 of 390 pneumonia cases is good for a screening-style tool. The price is 82 to 103 healthy X-rays flagged as pneumonia, which would mean follow-up work in practice.
- **Why validation and test disagree.** The test set has a much higher share of normal images (37.5% vs about 26%) and appears to differ in acquisition and distribution, a known property of this dataset. Nearly all of the extra error falls on the NORMAL class.
- **Error analysis.** The saved plots show the first eight errors per model in test-set order; all are healthy X-rays predicted as pneumonia. Several of the same images fool more than one model, including hazy, low-contrast infant X-rays that received very high pneumonia probabilities, and images with arms or other objects in frame. That suggests image quality and acquisition differences drive some errors, not just model choice.

## Reproduce

All results above come from running `code/pneumonia_detection.py` locally in VS Code.

**Requirements:** Python 3.10 to 3.12. A GPU speeds training up a lot. Native Windows TensorFlow runs on CPU only, so use WSL2 or Linux for GPU training; on CPU, expect training to take hours.

**1. Clone and set up**

```bash
git clone https://github.com/AryanGanesh/pneumonia_detection.git
cd pneumonia_detection

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Select the interpreter in VS Code:** Ctrl+Shift+P, then `Python: Select Interpreter`, then choose the `venv` one.

**3. Run from the repository root**

```bash
python code/pneumonia_detection.py
```

The script downloads the data with `kagglehub`, trains all three models, evaluates them, and writes everything to `results/`. Plots are saved to files, so no windows pop up.

**Notes**

- Re-running retrains from scratch and overwrites `results/`. Numbers vary slightly between runs, so they may differ a little from those above.
- If the download asks for authentication, [create a Kaggle API token](https://www.kaggle.com/docs/api), or download the dataset manually and set `LOCAL_DATA_PATH`.
- The script should also work on Google Colab with a GPU runtime, but this has not been tested.

**Settings at the top of `code/pneumonia_detection.py`**

| Setting | Default | Purpose |
|---|---|---|
| `IMG_SIZE` | `(224, 224)` | Input resolution |
| `BATCH` | `32` | Batch size (lower it if memory runs out) |
| `SEED` | `42` | Seed for the split and training |
| `LOCAL_DATA_PATH` | `None` | Use a local copy of the dataset instead of downloading |

## Repository layout

```
code/
  pneumonia_detection.py     Full pipeline: data, models, training, evaluation
results/                     All outputs from the run reported above
requirements.txt             Python dependencies
LICENSE                      MIT
```

**Files in `results/`**

| File | Contents |
|---|---|
| `model_comparison.csv` | Main test-set metrics table |
| `dataset_split_summary.csv` | Images per class per split |
| `training_histories.csv` | Per-epoch metrics for every model |
| `classification_report_<model>.txt` | Per-class precision, recall, F1 |
| `confusion_matrix_<model>.png` | Confusion matrices |
| `training_curves_<model>.png` | Accuracy and loss curves |
| `roc_curves.png`, `model_comparison_bar.png` | Cross-model comparisons |
| `misclassified_<model>.png` | Error analysis |
| `class_distribution.png`, `sample_images.png` | Dataset overview |

`<model>` is one of `custom_cnn`, `mobilenetv2`, `resnet50`.

## Limitations

- Pediatric, single-centre data, so results may not carry over to adults or other hospitals.
- The test set is small (624 images) and distributed differently from training data, which depresses specificity.
- Bacterial and viral pneumonia are merged into one class.
- Each result comes from one run with one seed, with no confidence intervals, so small differences between models should be read cautiously.
- The threshold is fixed at 0.5, and no probability calibration or explainability analysis was done.
- Not clinically validated.

**Disclaimer:** this is an educational project, not a medical device. Do not use it for diagnosis or treatment decisions.

## Future work

- Tune the decision threshold on validation data to trade a little sensitivity for higher specificity
- Grad-CAM to check that predictions rely on lung regions
- Three-class classification (normal, bacterial, viral)
- Repeated runs or cross-validation for confidence intervals
- External validation on a different chest X-ray dataset

## References

1. D. S. Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning," *Cell*, vol. 172, no. 5, pp. 1122-1131, 2018.
2. M. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks," *CVPR*, 2018.
3. K. He et al., "Deep Residual Learning for Image Recognition," *CVPR*, 2016.

Released under the MIT License. See `LICENSE`.
