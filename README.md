# Chest X-Ray Pneumonia Detection with Deep Learning

![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00?logo=tensorflow&logoColor=white)
![Task](https://img.shields.io/badge/Task-Binary%20Image%20Classification-blue)
![Domain](https://img.shields.io/badge/Domain-Medical%20Imaging-informational)

A comparative study of three deep learning approaches for detecting pneumonia in pediatric chest X-rays: a custom CNN trained from scratch, and two ImageNet-pretrained networks (MobileNetV2 and ResNet50) adapted with transfer learning and fine-tuning. UMT521 course project.

**Best model: MobileNetV2, with 86.2% test accuracy, 0.973 ROC-AUC and 99.0% sensitivity, trained in about 26 minutes.**

---

## Overview

Pneumonia is a leading cause of illness in children, and reading chest X-rays depends on radiologist availability. This project builds classifiers that label a chest X-ray as `NORMAL` or `PNEUMONIA` and answers three questions:

1. How far does a compact CNN trained from scratch get on this task?
2. How much does transfer learning improve accuracy, stability and training time?
3. Where and why do the models fail?

Because the dataset is class-imbalanced and a missed pneumonia case is costlier than a false alarm, evaluation focuses on sensitivity, specificity and ROC-AUC, not accuracy alone.

## Highlights

- Three models compared under identical data, augmentation and evaluation conditions
- Patient-aware train/validation split, so images from the same patient never appear in both sets
- Class-weighted training to handle the roughly 3:1 pneumonia-to-normal imbalance
- Two-phase transfer learning: train a new head on a frozen backbone, then fine-tune the last 30 layers at a low learning rate with BatchNorm frozen
- Full evaluation suite: confusion matrices, ROC curves, per-class reports, training curves and misclassified-image analysis
- One script runs the whole pipeline: download, train, evaluate, and write every figure and table

## Key Findings

- All three models detect pneumonia reliably: **386 to 387 of 390** pneumonia cases were caught (sensitivity 99.0% to 99.2%).
- The main weakness is **specificity** (56.0% to 65.0%): many healthy X-rays are flagged as pneumonia.
- **MobileNetV2 is the best overall model.** It has the highest accuracy, F1 and AUC, the best specificity, and about one tenth of ResNet50's parameters.
- **Transfer learning trains much more stably** than the custom CNN, whose validation accuracy swings widely between epochs.
- Validation accuracy reaches about 97% for all models, but test accuracy is 83% to 86%. The test set is distributed differently from the training data, which mostly shows up as extra false positives.

## Dataset

**Chest X-Ray Images (Pneumonia)** from Kermany et al. (2018), hosted on [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). It contains 5,856 pediatric chest X-rays (anterior-posterior view) in two classes.

The original validation folder has only 16 images, so it was merged into the training data and re-split 80/20 by patient ID. The official test set was not used for training or model selection.

| Split | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| Train | 1,075 | 3,120 | 4,195 |
| Validation | 274 | 763 | 1,037 |
| Test | 234 | 390 | 624 |

<p align="center">
  <img src="04_Results/class_distribution.png" width="80%" alt="Class distribution across splits">
</p>

<p align="center">
  <img src="04_Results/sample_images.png" width="80%" alt="Sample NORMAL and PNEUMONIA X-rays">
</p>

The dataset itself is not stored in this repository. The script downloads it automatically. See `03_Dataset/DATASET_INFO.md` and `03_Dataset/samples/`.

## Methodology

**Preprocessing.** Images are decoded to 3 channels, resized to 224 x 224, and normalized to each backbone's expected input range.

**Augmentation** (training only): small random rotation, zoom, translation and contrast changes. Horizontal flipping is excluded because chest anatomy is not left-right symmetric.

**Models**

| Model | Description | Parameters |
|---|---|---|
| Custom CNN | Four blocks of two Conv-BatchNorm-ReLU layers with max pooling, global average pooling, dropout and a dense head. Trained from scratch | 1.21 M |
| MobileNetV2 | ImageNet weights, lightweight backbone, two-phase training | 2.26 M |
| ResNet50 | ImageNet weights, deeper backbone, two-phase training | 23.59 M |

**Training.** Adam optimizer, binary cross-entropy loss, class weights, early stopping on validation loss and learning-rate reduction on plateau. Transfer models train the head at 1e-3, then fine-tune at 1e-5.

**Evaluation.** Every model is evaluated once on the untouched official test set at a 0.5 decision threshold.

## Results

### Test set performance (624 images)

| Model | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Custom CNN | 0.8285 | 0.7894 | 0.9897 | 0.5598 | 0.8783 | 0.9559 |
| **MobileNetV2** | **0.8622** | **0.8248** | 0.9897 | **0.6496** | **0.8998** | **0.9731** |
| ResNet50 | 0.8478 | 0.8079 | **0.9923** | 0.6068 | 0.8907 | 0.9628 |

### Confusion counts

| Model | True Neg. | False Pos. | False Neg. | True Pos. |
|---|---|---|---|---|
| Custom CNN | 131 | 103 | 4 | 386 |
| MobileNetV2 | 152 | 82 | 4 | 386 |
| ResNet50 | 142 | 92 | 3 | 387 |

### Efficiency

| Model | Parameters | Training time |
|---|---|---|
| Custom CNN | 1,208,161 | 342.2 min |
| MobileNetV2 | 2,259,265 | 25.8 min |
| ResNet50 | 23,589,761 | 46.1 min |

Training times were measured on the hardware used for this run and will differ on other machines.

### Figures

<p align="center">
  <img src="04_Results/model_comparison_bar.png" width="55%" alt="Model comparison bar chart">
  <img src="04_Results/roc_curves.png" width="36%" alt="ROC curves">
</p>

<p align="center">
  <img src="04_Results/confusion_matrix_custom_cnn.png" width="31%" alt="Confusion matrix, custom CNN">
  <img src="04_Results/confusion_matrix_mobilenetv2.png" width="31%" alt="Confusion matrix, MobileNetV2">
  <img src="04_Results/confusion_matrix_resnet50.png" width="31%" alt="Confusion matrix, ResNet50">
</p>

### Training curves

<p align="center">
  <img src="04_Results/training_curves_custom_cnn.png" width="85%" alt="Training curves, custom CNN">
</p>
<p align="center">
  <img src="04_Results/training_curves_mobilenetv2.png" width="85%" alt="Training curves, MobileNetV2">
</p>
<p align="center">
  <img src="04_Results/training_curves_resnet50.png" width="85%" alt="Training curves, ResNet50">
</p>

The dashed line marks where fine-tuning begins for the transfer models.

## Discussion

**Transfer learning helps.** MobileNetV2 improves on the custom CNN in every metric except sensitivity, where they tie: accuracy (0.862 vs 0.829), specificity (0.650 vs 0.560) and AUC (0.973 vs 0.956). It also trains about 13 times faster in this run. The custom CNN's validation accuracy drops as low as roughly 0.51 and 0.77 during training and its validation loss spikes repeatedly, while MobileNetV2's curves are smooth and converge cleanly.

**Bigger is not better here.** ResNet50 has about ten times the parameters of MobileNetV2 but scores lower on accuracy, specificity and AUC. Its validation loss also becomes unstable after fine-tuning begins, and its training accuracy keeps rising while validation performance stalls, which points to overfitting on a dataset this size.

**High sensitivity, low specificity.** All models catch nearly every pneumonia case (3 to 4 missed out of 390) but misclassify 82 to 103 of 234 healthy X-rays. This is the safer direction of error for a screening-style tool, since a false alarm leads to a follow-up while a missed case may go untreated, but it limits precision and would add clinical workload in practice.

**Validation versus test gap.** Validation accuracy reaches about 97% for every model, while test accuracy is 83% to 86%. The test set has a larger share of normal images (37.5% vs about 26% in training) and appears to differ in distribution, which is a known property of this dataset and mostly affects the NORMAL class.

### Error analysis

The grids below show the first eight errors per model in test-set order. All of them are healthy X-rays predicted as pneumonia. Several of the same images are misclassified by more than one model, including hazy, low-contrast infant X-rays that received very high pneumonia probabilities, and images with arms or other objects in the field of view. This suggests some errors come from image quality and acquisition differences, not only from model choice.

<p align="center">
  <img src="04_Results/misclassified_custom_cnn.png" width="95%" alt="Misclassified examples, custom CNN">
</p>
<p align="center">
  <img src="04_Results/misclassified_mobilenetv2.png" width="95%" alt="Misclassified examples, MobileNetV2">
</p>
<p align="center">
  <img src="04_Results/misclassified_resnet50.png" width="95%" alt="Misclassified examples, ResNet50">
</p>

Full per-class precision, recall and F1 for each model are in `04_Results/classification_report_*.txt`.

## Repository Structure

```
01_Report/        Final research-paper-format report
02_Code/          pneumonia_detection.py
03_Dataset/       DATASET_INFO.md and sample images
04_Results/       Figures, metric tables, classification reports
README.md
.gitignore
```

Contents of `04_Results/`:

| File | Description |
|---|---|
| `model_comparison.csv` | Main test-set metrics table |
| `dataset_split_summary.csv` | Images per class per split |
| `training_histories.csv` | Per-epoch metrics for every model |
| `classification_report_<model>.txt` | Per-class precision, recall, F1 |
| `confusion_matrix_<model>.png` | Confusion matrices |
| `training_curves_<model>.png` | Accuracy and loss curves |
| `roc_curves.png`, `model_comparison_bar.png` | Cross-model comparisons |
| `misclassified_<model>.png` | Error analysis |
| `class_distribution.png`, `sample_images.png` | Dataset figures |

## Getting Started

### Requirements

- Python 3.10 to 3.12
- A GPU is strongly recommended. On CPU, expect training to take several hours (the custom CNN took 342 minutes in this project's run). Google Colab's free T4 GPU works well.

### Installation

```bash
git clone <this-repository-url>
cd <repository-folder>

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install tensorflow numpy pandas matplotlib seaborn scikit-learn kagglehub
```

### Run

```bash
python 02_Code/pneumonia_detection.py
```

The script downloads the dataset through `kagglehub`, trains all three models, evaluates them on the test set, and writes all figures and tables into the `01` to `04` folders under the project folder named by `GROUP_NAME` at the top of the script.

If the download asks for authentication, [create a Kaggle API token](https://www.kaggle.com/docs/api), or download the dataset manually and set `LOCAL_DATA_PATH` at the top of the script.

### Configuration

| Setting | Default | Purpose |
|---|---|---|
| `IMG_SIZE` | `(224, 224)` | Input resolution |
| `BATCH` | `32` | Batch size (lower it if you run out of memory) |
| `SEED` | `42` | Random seed for the split and training |
| `LOCAL_DATA_PATH` | `None` | Use a local copy of the dataset instead of downloading |

## Limitations

- The data is pediatric, single-source and mostly one imaging protocol, so results may not generalize to adults or other hospitals.
- The official test set is small (624 images) and distributed differently from the training data, which depresses specificity.
- Bacterial and viral pneumonia are merged into one class.
- Each result comes from a single run with one random seed, so no confidence intervals are reported and small differences between models should be read cautiously.
- The decision threshold is fixed at 0.5, and no calibration or explainability analysis was done.
- No clinical validation was performed.

## Disclaimer

This project is for educational purposes only. It is not a medical device and must not be used for clinical diagnosis or treatment decisions.

## Future Work

- Tune the decision threshold on validation data to trade some sensitivity for higher specificity
- Grad-CAM visualizations to check that predictions rely on lung regions
- Multi-class classification (normal, bacterial, viral)
- Repeated runs with different seeds, or cross-validation, for confidence intervals
- External validation on a different chest X-ray dataset

## References

1. D. S. Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning," *Cell*, vol. 172, no. 5, pp. 1122-1131, 2018.
2. M. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks," *CVPR*, 2018.
3. K. He et al., "Deep Residual Learning for Image Recognition," *CVPR*, 2016.# pneumonia_detection
