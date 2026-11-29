import os
import time
import shutil
import random
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

GROUP_NAME = "GroupName"
PROJECT_DIR = f"{GROUP_NAME}_UMT521"
REPORT_DIR = f"{PROJECT_DIR}/01_Report"
CODE_DIR = f"{PROJECT_DIR}/02_Code"
DATASET_DIR = f"{PROJECT_DIR}/03_Dataset"
RESULTS_DIR = f"{PROJECT_DIR}/04_Results"
MODELS_DIR = f"{CODE_DIR}/saved_models"

SEED = 42
IMG_SIZE = (224, 224)
BATCH = 32
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
AUTOTUNE = tf.data.AUTOTUNE

# Set to a folder path to skip the download (folder must contain train/ and test/)
LOCAL_DATA_PATH = None

for d in [REPORT_DIR, CODE_DIR, DATASET_DIR, RESULTS_DIR, MODELS_DIR, f"{DATASET_DIR}/samples"]:
    os.makedirs(d, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save_fig(name):
    plt.savefig(f"{RESULTS_DIR}/{name}")
    plt.close()


def find_root(base):
    for dirpath, dirnames, _ in os.walk(base):
        if {"train", "test"}.issubset(set(dirnames)):
            return dirpath
    raise FileNotFoundError(f"train/ and test/ not found under {base}")


def get_data_root():
    if LOCAL_DATA_PATH:
        return find_root(LOCAL_DATA_PATH)
    import kagglehub
    path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
    return find_root(path)


def list_images(split_dir):
    rows = []
    for idx, cls in enumerate(CLASS_NAMES):
        for f in sorted(pathlib.Path(split_dir, cls).glob("*")):
            if f.suffix.lower() in (".jpeg", ".jpg", ".png"):
                rows.append((str(f), idx, cls))
    return pd.DataFrame(rows, columns=["path", "label", "class"])


def patient_id(row):
    name = pathlib.Path(row["path"]).stem
    if row["label"] == 1:
        return "P_" + name.split("_")[0]
    return "N_" + name.rsplit("-", 1)[0]


def prepare_splits(data_root):
    orig_train = list_images(f"{data_root}/train")
    orig_val = list_images(f"{data_root}/val")
    test_df = list_images(f"{data_root}/test")

    full_train = pd.concat([orig_train, orig_val], ignore_index=True)
    full_train["group"] = full_train.apply(patient_id, axis=1)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, va_idx = next(gss.split(full_train, groups=full_train["group"]))
    train_df = full_train.iloc[tr_idx].reset_index(drop=True)
    val_df = full_train.iloc[va_idx].reset_index(drop=True)

    summary = pd.DataFrame({
        "Train": train_df["class"].value_counts(),
        "Validation": val_df["class"].value_counts(),
        "Test": test_df["class"].value_counts(),
    }).fillna(0).astype(int)
    summary.loc["Total"] = summary.sum()
    print(summary)
    summary.to_csv(f"{RESULTS_DIR}/dataset_split_summary.csv")
    return train_df, val_df, test_df


def dataset_figures(train_df, val_df, test_df):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, (title, df) in zip(axes, [("Train", train_df), ("Validation", val_df), ("Test", test_df)]):
        sns.countplot(x="class", hue="class", data=df, order=CLASS_NAMES, hue_order=CLASS_NAMES,
                      palette=["#4C72B0", "#C44E52"], legend=False, ax=ax)
        ax.set_title(f"{title} (n={len(df)})")
        ax.set_xlabel("")
        for p in ax.patches:
            if p.get_height() > 0:
                ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                            ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    save_fig("class_distribution.png")

    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    for r, cls in enumerate(CLASS_NAMES):
        subset = train_df[train_df["class"] == cls].sample(5, random_state=SEED)
        for c, (_, row) in enumerate(subset.iterrows()):
            axes[r, c].imshow(plt.imread(row["path"]), cmap="gray")
            axes[r, c].set_title(cls, fontsize=9)
            axes[r, c].axis("off")
            shutil.copy(row["path"], f"{DATASET_DIR}/samples/{cls}_{c + 1}.jpeg")
    plt.tight_layout()
    save_fig("sample_images.png")


def load_img(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return tf.cast(img, tf.float32), tf.reshape(tf.cast(label, tf.float32), [1])


def make_ds(df, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df["label"].values))
    if shuffle:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    return ds.map(load_img, num_parallel_calls=AUTOTUNE).batch(BATCH).prefetch(AUTOTUNE)


def make_augment():
    return keras.Sequential([
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomContrast(0.1),
    ], name="augmentation")


def build_cnn():
    inp = keras.Input(shape=(*IMG_SIZE, 3))
    x = make_augment()(inp)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in [32, 64, 128, 256]:
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="custom_cnn")


def resnet_preprocess(x):
    x = x[..., ::-1]
    return x - tf.constant([103.939, 116.779, 123.68], dtype=tf.float32)


def build_transfer(name):
    inp = keras.Input(shape=(*IMG_SIZE, 3))
    x = make_augment()(inp)
    if name == "mobilenetv2":
        x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)
        base = keras.applications.MobileNetV2(include_top=False, weights="imagenet",
                                              input_shape=(*IMG_SIZE, 3))
    elif name == "resnet50":
        x = layers.Lambda(resnet_preprocess, name="resnet_preprocess")(x)
        base = keras.applications.ResNet50(include_top=False, weights="imagenet",
                                           input_shape=(*IMG_SIZE, 3))
    else:
        raise ValueError(name)
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name=name), base


def compile_model(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 keras.metrics.AUC(name="auc"),
                 keras.metrics.Precision(name="precision"),
                 keras.metrics.Recall(name="recall")])


def get_callbacks(patience=5):
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2,
                                          min_lr=1e-7, verbose=1),
    ]


def merge_histories(*hists):
    out = {}
    for h in hists:
        for k, v in h.history.items():
            out.setdefault(k, []).extend(v)
    return out


def train_cnn(train_ds, val_ds, class_weights, state):
    model = build_cnn()
    model.summary()
    compile_model(model, 1e-3)
    t0 = time.time()
    h = model.fit(train_ds, validation_data=val_ds, epochs=30,
                  class_weight=class_weights, callbacks=get_callbacks(patience=6))
    state["time"]["custom_cnn"] = time.time() - t0
    state["hist"]["custom_cnn"] = merge_histories(h)
    state["models"]["custom_cnn"] = model
    model.save_weights(f"{MODELS_DIR}/custom_cnn.weights.h5")


def train_transfer(name, train_ds, val_ds, class_weights, state,
                   head_epochs=8, ft_epochs=12, ft_layers=30):
    model, base = build_transfer(name)
    compile_model(model, 1e-3)
    t0 = time.time()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs,
                   class_weight=class_weights, callbacks=get_callbacks(patience=3))

    base.trainable = True
    for layer in base.layers[:-ft_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, 1e-5)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs,
                   class_weight=class_weights, callbacks=get_callbacks(patience=4))

    state["time"][name] = time.time() - t0
    hist = merge_histories(h1, h2)
    hist["phase_split"] = len(h1.history["loss"])
    state["hist"][name] = hist
    state["models"][name] = model
    model.save_weights(f"{MODELS_DIR}/{name}.weights.h5")


def plot_history(name, h):
    split = h.get("phase_split")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metric, title in zip(axes, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        ax.plot(h[metric], label="Train")
        ax.plot(h[f"val_{metric}"], label="Validation")
        if split:
            ax.axvline(split - 0.5, color="gray", ls="--", lw=1, label="Fine-tuning starts")
        ax.set_title(f"{name}: {title}")
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    save_fig(f"training_curves_{name}.png")


def evaluate_model(name, model, test_ds, y_true, state, threshold=0.5):
    y_prob = model.predict(test_ds, verbose=0).ravel()
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    state["roc"][name] = (fpr, tpr)
    state["preds"][name] = (y_pred, y_prob)

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    with open(f"{RESULTS_DIR}/classification_report_{name}.txt", "w") as f:
        f.write(report)
    print(f"\n===== {name} =====\n{report}")

    plt.figure(figsize=(4.5, 4))
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion matrix: {name}")
    save_fig(f"confusion_matrix_{name}.png")

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall (Sensitivity)": recall_score(y_true, y_pred),
        "Specificity": tn / (tn + fp),
        "F1": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Total params": model.count_params(),
        "Train time (min)": state["time"][name] / 60,
    }


def plot_comparisons(results_df, state):
    plt.figure(figsize=(5.5, 5))
    for n, (fpr, tpr) in state["roc"].items():
        plt.plot(fpr, tpr, label=f"{n} (AUC={results_df.loc[n, 'ROC-AUC']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves on test set")
    plt.legend(loc="lower right")
    save_fig("roc_curves.png")

    metrics = ["Accuracy", "Precision", "Recall (Sensitivity)", "Specificity", "F1"]
    results_df[metrics].plot(kind="bar", figsize=(9, 4.5), rot=0)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Model comparison on test set")
    plt.legend(loc="lower right", ncol=2, fontsize=8)
    save_fig("model_comparison_bar.png")


def plot_misclassified(name, test_df, y_true, state, n=8):
    y_pred, y_prob = state["preds"][name]
    idx = np.where(y_true != y_pred)[0][:n]
    if len(idx) == 0:
        return
    cols = 4
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.5 * rows))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, idx):
        ax.imshow(plt.imread(test_df.iloc[i]["path"]), cmap="gray")
        ax.set_title(f"True: {CLASS_NAMES[y_true[i]]}\nPred: {CLASS_NAMES[y_pred[i]]} (p={y_prob[i]:.2f})",
                     fontsize=8)
    plt.suptitle(f"Misclassified test images: {name}")
    plt.tight_layout()
    save_fig(f"misclassified_{name}.png")


def write_support_files():
    with open(f"{DATASET_DIR}/DATASET_INFO.md", "w") as f:
        f.write(
            "# Dataset\n\n"
            "**Name:** Chest X-Ray Images (Pneumonia)\n"
            "**Source:** https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia\n"
            "**Original publication:** Kermany et al., Cell, 2018.\n"
            "**Classes:** NORMAL, PNEUMONIA\n\n"
            "The full dataset is not included because of its size. `samples/` has a few example images.\n"
        )
    with open("requirements.txt", "w") as f:
        f.write("tensorflow>=2.15\nnumpy\npandas\nmatplotlib\nseaborn\nscikit-learn\nkagglehub\n")


def main():
    print("TensorFlow:", tf.__version__)
    print("GPU:", tf.config.list_physical_devices("GPU"))

    data_root = get_data_root()
    print("Dataset root:", data_root)

    train_df, val_df, test_df = prepare_splits(data_root)
    dataset_figures(train_df, val_df, test_df)

    train_ds = make_ds(train_df, shuffle=True)
    val_ds = make_ds(val_df)
    test_ds = make_ds(test_df)

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_df["label"].values)
    class_weights = {0: float(cw[0]), 1: float(cw[1])}
    print("Class weights:", class_weights)

    state = {"hist": {}, "time": {}, "models": {}, "roc": {}, "preds": {}}

    train_cnn(train_ds, val_ds, class_weights, state)
    train_transfer("mobilenetv2", train_ds, val_ds, class_weights, state)
    train_transfer("resnet50", train_ds, val_ds, class_weights, state)

    for n, h in state["hist"].items():
        plot_history(n, h)
    pd.concat({n: pd.DataFrame({k: v for k, v in h.items() if k != "phase_split"})
               for n, h in state["hist"].items()}).to_csv(f"{RESULTS_DIR}/training_histories.csv")

    y_true = test_df["label"].values
    results = [evaluate_model(n, m, test_ds, y_true, state) for n, m in state["models"].items()]
    results_df = pd.DataFrame(results).set_index("Model")
    results_df.round(4).to_csv(f"{RESULTS_DIR}/model_comparison.csv")
    print(results_df.round(4).T)

    plot_comparisons(results_df, state)
    for n in state["models"]:
        plot_misclassified(n, test_df, y_true, state)

    write_support_files()
    print(f"\nDone. Outputs are in ./{PROJECT_DIR}/")


if __name__ == "__main__":
    main()