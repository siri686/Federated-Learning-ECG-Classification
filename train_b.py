# ============================================================
# CLIENT B - EfficientNetB0 ECG CLASSIFICATION
# ============================================================

import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

from tensorflow.keras import layers
from tensorflow.keras import models
from tensorflow.keras import callbacks
from tensorflow.keras import optimizers
from tensorflow.keras.applications import EfficientNetB0

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

CLIENT_NAME = "client_B"

DATASET_DIR = Path(
    "dataset"
) / CLIENT_NAME

TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

MODEL_DIR = Path(
    "model"
) / CLIENT_NAME

STATIC_DIR = Path(
    "static"
) / CLIENT_NAME


MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

STATIC_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# TRAINING SETTINGS
# ============================================================

IMG_SIZE = 224

BATCH_SIZE = 32

EPOCHS = 3

VALIDATION_SPLIT = 0.20

LEARNING_RATE = 1e-4

RANDOM_SEED = 42


# IMPORTANT:
# 0 = Abnormal
# 1 = Normal

CLASS_NAMES = [
    "Abnormal",
    "Normal"
]


# ============================================================
# 2. GPU CHECK
# ============================================================

print("\n" + "=" * 70)
print("GPU CHECK")
print("=" * 70)


gpus = tf.config.list_physical_devices(
    "GPU"
)


if gpus:

    print(
        f"GPU detected: {len(gpus)}"
    )

    for gpu in gpus:

        try:

            tf.config.experimental.set_memory_growth(
                gpu,
                True
            )

        except:

            pass

else:

    print(
        "No GPU detected."
    )

    print(
        "Training will use CPU."
    )


# ============================================================
# 3. DATASET CHECK
# ============================================================

print("\n" + "=" * 70)
print("CLIENT B DATASET")
print("=" * 70)


if not TRAIN_DIR.exists():

    raise FileNotFoundError(
        f"Training directory not found:\n"
        f"{TRAIN_DIR}"
    )


if not TEST_DIR.exists():

    raise FileNotFoundError(
        f"Testing directory not found:\n"
        f"{TEST_DIR}"
    )


for class_name in CLASS_NAMES:

    train_class_dir = (
        TRAIN_DIR /
        class_name
    )

    test_class_dir = (
        TEST_DIR /
        class_name
    )

    if not train_class_dir.exists():

        raise FileNotFoundError(
            f"Missing training class:\n"
            f"{train_class_dir}"
        )

    if not test_class_dir.exists():

        raise FileNotFoundError(
            f"Missing testing class:\n"
            f"{test_class_dir}"
        )


# ============================================================
# IMAGE COUNT FUNCTION
# ============================================================

def count_images(folder):

    extensions = {

        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff"

    }

    return sum(

        1

        for file in folder.rglob("*")

        if file.is_file()

        and file.suffix.lower()
        in extensions

    )


# ============================================================
# CLIENT B DATASET STATISTICS
# ============================================================

train_total = 0

test_total = 0


for class_name in CLASS_NAMES:

    train_count = count_images(
        TRAIN_DIR /
        class_name
    )

    test_count = count_images(
        TEST_DIR /
        class_name
    )

    train_total += train_count

    test_total += test_count

    print(

        f"{class_name:<10} "
        f"Train: {train_count:<6} "
        f"Test: {test_count}"

    )


print(
    f"\nTotal training images : "
    f"{train_total}"
)

print(
    f"Total testing images  : "
    f"{test_total}"
)

print(
    f"Total Client B images : "
    f"{train_total + test_total}"
)


# ============================================================
# 4. LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING CLIENT B DATA")
print("=" * 70)


train_ds = tf.keras.utils.image_dataset_from_directory(

    TRAIN_DIR,

    labels="inferred",

    label_mode="binary",

    class_names=CLASS_NAMES,

    image_size=(

        IMG_SIZE,
        IMG_SIZE

    ),

    batch_size=BATCH_SIZE,

    validation_split=VALIDATION_SPLIT,

    subset="training",

    seed=RANDOM_SEED,

    shuffle=True

)


val_ds = tf.keras.utils.image_dataset_from_directory(

    TRAIN_DIR,

    labels="inferred",

    label_mode="binary",

    class_names=CLASS_NAMES,

    image_size=(

        IMG_SIZE,
        IMG_SIZE

    ),

    batch_size=BATCH_SIZE,

    validation_split=VALIDATION_SPLIT,

    subset="validation",

    seed=RANDOM_SEED,

    shuffle=False

)


test_ds = tf.keras.utils.image_dataset_from_directory(

    TEST_DIR,

    labels="inferred",

    label_mode="binary",

    class_names=CLASS_NAMES,

    image_size=(

        IMG_SIZE,
        IMG_SIZE

    ),

    batch_size=BATCH_SIZE,

    shuffle=False

)


# ============================================================
# 5. OPTIMIZE DATA PIPELINE
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE


train_ds = train_ds.prefetch(
    AUTOTUNE
)

val_ds = val_ds.prefetch(
    AUTOTUNE
)

test_ds = test_ds.prefetch(
    AUTOTUNE
)


# ============================================================
# 6. DATA AUGMENTATION
# ============================================================

augmentation = tf.keras.Sequential([

    layers.RandomRotation(
        0.02
    ),

    layers.RandomZoom(
        0.05
    ),

    layers.RandomContrast(
        0.10
    )

])


# ============================================================
# 7. BUILD EfficientNetB0
# ============================================================

print("\n" + "=" * 70)
print("BUILDING EfficientNetB0 - CLIENT B")
print("=" * 70)


base_model = EfficientNetB0(

    include_top=False,

    weights="imagenet",

    input_shape=(

        IMG_SIZE,
        IMG_SIZE,
        3

    )

)


# Freeze pretrained layers

base_model.trainable = False


# ============================================================
# MODEL INPUT
# ============================================================

inputs = layers.Input(

    shape=(

        IMG_SIZE,
        IMG_SIZE,
        3

    ),

    name="ECG_Input"

)


# ============================================================
# DATA AUGMENTATION
# ============================================================

x = augmentation(
    inputs
)


# ============================================================
# EfficientNetB0
# ============================================================

x = base_model(

    x,

    training=False

)


# ============================================================
# GLOBAL AVERAGE POOLING
# ============================================================

x = layers.GlobalAveragePooling2D(

    name="Global_Average_Pooling"

)(x)


# ============================================================
# DROPOUT
# ============================================================

x = layers.Dropout(

    0.30,

    name="Dropout"

)(x)


# ============================================================
# DENSE LAYER
# ============================================================

x = layers.Dense(

    128,

    activation="relu",

    name="Dense_128"

)(x)


x = layers.Dropout(

    0.20,

    name="Dense_Dropout"

)(x)


# ============================================================
# OUTPUT
# ============================================================

outputs = layers.Dense(

    1,

    activation="sigmoid",

    name="ECG_Classification"

)(x)


# ============================================================
# CREATE MODEL
# ============================================================

model = models.Model(

    inputs,

    outputs,

    name="Client_B_EfficientNetB0"

)


# ============================================================
# 8. MODEL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MODEL SUMMARY")
print("=" * 70)


model.summary()


# ============================================================
# SAVE MODEL SUMMARY AS CSV
# ============================================================

model_summary = []


for layer in model.layers:

    try:

        output_shape = str(
            layer.output_shape
        )

    except:

        output_shape = "N/A"


    model_summary.append({

        "layer_name":
            layer.name,

        "layer_type":
            layer.__class__.__name__,

        "output_shape":
            output_shape,

        "parameters":
            layer.count_params(),

        "trainable":
            layer.trainable

    })


model_summary_df = pd.DataFrame(
    model_summary
)


model_summary_df.to_csv(

    MODEL_DIR /
    "model_summary.csv",

    index=False

)


# ============================================================
# 9. COMPILE
# ============================================================

model.compile(

    optimizer=optimizers.Adam(

        learning_rate=
        LEARNING_RATE

    ),

    loss=
        "binary_crossentropy",

    metrics=[
        "accuracy"
    ]

)


# ============================================================
# 10. CALLBACKS
# ============================================================

best_model_path = str(

    MODEL_DIR /
    "best_client_B_efficientnetb0.keras"

)


training_callbacks = [

    callbacks.ModelCheckpoint(

        best_model_path,

        monitor="val_accuracy",

        mode="max",

        save_best_only=True,

        verbose=1

    ),

    callbacks.EarlyStopping(

        monitor="val_loss",

        patience=4,

        restore_best_weights=True,

        verbose=1

    ),

    callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.3,

        patience=2,

        min_lr=1e-7,

        verbose=1

    )

]


# ============================================================
# 11. TRAIN MODEL
# ============================================================

print("\n" + "=" * 70)
print("TRAINING CLIENT B")
print("=" * 70)


history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    callbacks=training_callbacks,

    verbose=1

)


# ============================================================
# 12. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history.history
)


history_df.insert(

    0,

    "epoch",

    range(

        1,

        len(history_df) + 1

    )

)


history_df.to_csv(

    MODEL_DIR /
    "training_history.csv",

    index=False

)


# ============================================================
# 13. TRAINING ACCURACY GRAPH
# ============================================================

plt.figure(
    figsize=(10, 5)
)


plt.plot(

    history_df["epoch"],

    history_df["accuracy"],

    label="Training Accuracy"

)


plt.plot(

    history_df["epoch"],

    history_df["val_accuracy"],

    label="Validation Accuracy"

)


plt.title(
    "Client B - EfficientNetB0 Accuracy"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Accuracy"
)


plt.legend()


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    STATIC_DIR /
    "training_accuracy.png",

    dpi=300

)


plt.close()


# ============================================================
# 14. TRAINING LOSS GRAPH
# ============================================================

plt.figure(
    figsize=(10, 5)
)


plt.plot(

    history_df["epoch"],

    history_df["loss"],

    label="Training Loss"

)


plt.plot(

    history_df["epoch"],

    history_df["val_loss"],

    label="Validation Loss"

)


plt.title(
    "Client B - EfficientNetB0 Loss"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Loss"
)


plt.legend()


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    STATIC_DIR /
    "training_loss.png",

    dpi=300

)


plt.close()


# ============================================================
# 15. LOAD BEST MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING BEST CLIENT B MODEL")
print("=" * 70)


best_model = tf.keras.models.load_model(

    best_model_path

)


# ============================================================
# 16. TEST PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("TESTING CLIENT B MODEL")
print("=" * 70)


y_true = []

y_probability = []


for images, labels in test_ds:

    predictions = best_model.predict(

        images,

        verbose=0

    ).ravel()


    y_probability.extend(
        predictions
    )


    y_true.extend(

        labels.numpy()
        .ravel()

    )


y_true = np.array(
    y_true
).astype(int)


y_probability = np.array(
    y_probability
)


# ============================================================
# PROBABILITY OF ABNORMAL
# ============================================================

abnormal_probability = (
    1 - y_probability
)


# ============================================================
# BINARY PREDICTION
# ============================================================

# 0 = Abnormal
# 1 = Normal

y_pred = (

    y_probability >= 0.5

).astype(int)


# ============================================================
# 17. METRICS
# ============================================================

accuracy = accuracy_score(

    y_true,

    y_pred

)


# Abnormal = positive class

precision = precision_score(

    y_true,

    y_pred,

    pos_label=0,

    zero_division=0

)


sensitivity = recall_score(

    y_true,

    y_pred,

    pos_label=0,

    zero_division=0

)


f1 = f1_score(

    y_true,

    y_pred,

    pos_label=0,

    zero_division=0

)


# ROC-AUC for Abnormal detection

roc_auc = roc_auc_score(

    y_true == 0,

    abnormal_probability

)


# ============================================================
# 18. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_true,

    y_pred

)


# Class mapping:
#
# 0 = Abnormal
# 1 = Normal
#
# Medical interpretation:
#
# Abnormal = Positive
# Normal   = Negative
#
#                    Predicted
#                  Abnormal  Normal
# Actual Abnormal     TP       FN
# Actual Normal       FP       TN


TP = cm[0, 0]

FN = cm[0, 1]

FP = cm[1, 0]

TN = cm[1, 1]


# ============================================================
# SENSITIVITY
# ============================================================

sensitivity = (

    TP /
    (TP + FN)

    if (TP + FN) > 0

    else 0

)


# ============================================================
# SPECIFICITY
# ============================================================

specificity = (

    TN /
    (TN + FP)

    if (TN + FP) > 0

    else 0

)


# ============================================================
# 19. PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("CLIENT B RESULTS")
print("=" * 70)


print(
    f"\nAccuracy     : "
    f"{accuracy:.4f}"
)


print(
    f"Precision    : "
    f"{precision:.4f}"
)


print(
    f"Sensitivity  : "
    f"{sensitivity:.4f}"
)


print(
    f"Specificity  : "
    f"{specificity:.4f}"
)


print(
    f"F1-Score     : "
    f"{f1:.4f}"
)


print(
    f"ROC-AUC      : "
    f"{roc_auc:.4f}"
)


print(
    "\nConfusion Matrix:"
)


print(cm)


# ============================================================
# 20. SAVE METRICS
# ============================================================

metrics = {

    "client":
        CLIENT_NAME,

    "model":
        "EfficientNetB0",

    "train_images":
        train_total,

    "test_images":
        test_total,

    "image_size":
        IMG_SIZE,

    "batch_size":
        BATCH_SIZE,

    "epochs":
        len(
            history.history["loss"]
        ),

    "learning_rate":
        LEARNING_RATE,

    "accuracy":
        accuracy,

    "precision":
        precision,

    "sensitivity":
        sensitivity,

    "specificity":
        specificity,

    "f1_score":
        f1,

    "roc_auc":
        roc_auc,

    "true_negative":
        int(TN),

    "false_positive":
        int(FP),

    "false_negative":
        int(FN),

    "true_positive":
        int(TP)

}


# ============================================================
# SAVE METRICS CSV
# ============================================================

pd.DataFrame(

    [metrics]

).to_csv(

    MODEL_DIR /
    "client_B_metrics.csv",

    index=False

)


# ============================================================
# SAVE METRICS JSON
# ============================================================

with open(

    MODEL_DIR /
    "client_B_metrics.json",

    "w"

) as f:

    json.dump(

        metrics,

        f,

        indent=4

    )


# ============================================================
# 21. CLASSIFICATION REPORT
# ============================================================

report_dict = classification_report(

    y_true,

    y_pred,

    target_names=CLASS_NAMES,

    digits=4,

    output_dict=True,

    zero_division=0

)


classification_report_df = pd.DataFrame(

    report_dict

).transpose()


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

classification_report_df.to_csv(

    MODEL_DIR /
    "classification_report.csv"

)


print(
    "\nClassification Report:"
)


print(
    classification_report_df
)


print(
    "\nClassification report saved to:"
)


print(

    MODEL_DIR /
    "classification_report.csv"

)


# ============================================================
# 22. CONFUSION MATRIX IMAGE
# ============================================================

plt.figure(

    figsize=(6, 5)

)


plt.imshow(

    cm,

    interpolation="nearest"

)


plt.title(

    "Client B - Confusion Matrix"

)


plt.colorbar()


plt.xticks(

    [0, 1],

    CLASS_NAMES

)


plt.yticks(

    [0, 1],

    CLASS_NAMES

)


for i in range(2):

    for j in range(2):

        plt.text(

            j,

            i,

            cm[i, j],

            ha="center",

            va="center"

        )


plt.xlabel(
    "Predicted"
)


plt.ylabel(
    "Actual"
)


plt.tight_layout()


plt.savefig(

    STATIC_DIR /
    "confusion_matrix.png",

    dpi=300

)


plt.close()


# ============================================================
# 23. ROC CURVE
# ============================================================

fpr, tpr, _ = roc_curve(

    y_true == 0,

    abnormal_probability

)


plt.figure(

    figsize=(7, 5)

)


plt.plot(

    fpr,

    tpr,

    label=f"AUC = {roc_auc:.4f}"

)


plt.plot(

    [0, 1],

    [0, 1],

    linestyle="--"

)


plt.xlabel(

    "False Positive Rate"

)


plt.ylabel(

    "True Positive Rate"

)


plt.title(

    "Client B - ROC Curve"

)


plt.legend()


plt.grid(

    True,

    alpha=0.3

)


plt.tight_layout()


plt.savefig(

    STATIC_DIR /
    "roc_curve.png",

    dpi=300

)


plt.close()


# ============================================================
# 24. SAVE FINAL MODEL
# ============================================================

final_model_path = str(

    MODEL_DIR /

    "client_B_efficientnetb0_final.keras"

)


best_model.save(

    final_model_path

)


# ============================================================
# 25. TRAINING CONFIGURATION
# ============================================================

configuration = {

    "client":
        CLIENT_NAME,

    "model":
        "EfficientNetB0",

    "classes":
        CLASS_NAMES,

    "image_size":
        IMG_SIZE,

    "batch_size":
        BATCH_SIZE,

    "epochs":
        EPOCHS,

    "validation_split":
        VALIDATION_SPLIT,

    "learning_rate":
        LEARNING_RATE,

    "train_images":
        train_total,

    "test_images":
        test_total,

    "augmentation": [

        "RandomRotation",

        "RandomZoom",

        "RandomContrast"

    ]

}


with open(

    MODEL_DIR /
    "training_configuration.json",

    "w"

) as f:

    json.dump(

        configuration,

        f,

        indent=4

    )


# ============================================================
# 26. FINAL OUTPUT
# ============================================================

print("\n")

print("=" * 70)

print(
    "CLIENT B TRAINING COMPLETED"
)

print("=" * 70)


print(
    f"\nModel       : "
    f"EfficientNetB0"
)


print(
    f"Client      : "
    f"{CLIENT_NAME}"
)


print(
    f"Accuracy    : "
    f"{accuracy:.4f}"
)


print(
    f"Precision   : "
    f"{precision:.4f}"
)


print(
    f"Sensitivity : "
    f"{sensitivity:.4f}"
)


print(
    f"Specificity : "
    f"{specificity:.4f}"
)


print(
    f"F1-Score    : "
    f"{f1:.4f}"
)


print(
    f"ROC-AUC     : "
    f"{roc_auc:.4f}"
)


print(
    "\nModel/statistics saved to:"
)


print(
    MODEL_DIR.resolve()
)


print(
    "\nStatic images saved to:"
)


print(
    STATIC_DIR.resolve()
)


# ============================================================
# LIST MODEL/STATISTICS FILES
# ============================================================

print(
    "\nModel/statistics files:"
)


for file in sorted(

    MODEL_DIR.rglob("*")

):

    if file.is_file():

        print(

            " -",

            file.relative_to(
                MODEL_DIR
            )

        )


# ============================================================
# LIST STATIC FILES
# ============================================================

print(
    "\nStatic image files:"
)


for file in sorted(

    STATIC_DIR.rglob("*")

):

    if file.is_file():

        print(

            " -",

            file.relative_to(
                STATIC_DIR
            )

        )


print("\n")

print("=" * 70)

print("DONE")

print("=" * 70)