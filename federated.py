import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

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

from tensorflow.keras.models import load_model


# ============================================================
# 1. CONFIGURATION
# ============================================================

CLIENTS = [
    "client_A",
    "client_B"
]

MODEL_NAME = "EfficientNetB0"

IMG_SIZE = 224
BATCH_SIZE = 32

CLASS_NAMES = [
    "Abnormal",
    "Normal"
]

# ------------------------------------------------------------
# Model paths
# ------------------------------------------------------------

CLIENT_A_MODEL = Path(
    "model/client_A/best_client_A_efficientnetb0.keras"
)

CLIENT_B_MODEL = Path(
    "model/client_B/best_client_B_efficientnetb0.keras"
)

# ------------------------------------------------------------
# Dataset paths
# ------------------------------------------------------------

CLIENT_A_TEST = Path(
    "dataset/client_A/test"
)

CLIENT_B_TEST = Path(
    "dataset/client_B/test"
)

# ------------------------------------------------------------
# Global model output
# ------------------------------------------------------------

GLOBAL_MODEL_DIR = Path(
    "model/global"
)

GLOBAL_STATIC_DIR = Path(
    "static/global"
)

GLOBAL_MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

GLOBAL_STATIC_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. GPU CHECK
# ============================================================

print("\n" + "=" * 70)
print("FEDERATED LEARNING - GPU CHECK")
print("=" * 70)

gpus = tf.config.list_physical_devices("GPU")

if gpus:

    print(f"GPU detected: {len(gpus)}")

    for gpu in gpus:

        try:
            tf.config.experimental.set_memory_growth(
                gpu,
                True
            )
        except:
            pass

else:

    print("No GPU detected.")
    print("Evaluation will use CPU.")


# ============================================================
# 3. CHECK MODEL FILES
# ============================================================

print("\n" + "=" * 70)
print("CHECKING CLIENT MODELS")
print("=" * 70)

if not CLIENT_A_MODEL.exists():

    raise FileNotFoundError(
        f"Client A model not found:\n{CLIENT_A_MODEL}"
    )

if not CLIENT_B_MODEL.exists():

    raise FileNotFoundError(
        f"Client B model not found:\n{CLIENT_B_MODEL}"
    )


print(
    f"Client A model : {CLIENT_A_MODEL}"
)

print(
    f"Client B model : {CLIENT_B_MODEL}"
)


# ============================================================
# 4. LOAD CLIENT MODELS
# ============================================================

print("\n" + "=" * 70)
print("LOADING CLIENT MODELS")
print("=" * 70)

client_A_model = load_model(
    CLIENT_A_MODEL
)

client_B_model = load_model(
    CLIENT_B_MODEL
)

print("Client A model loaded successfully.")
print("Client B model loaded successfully.")


# ============================================================
# 5. VERIFY MODEL COMPATIBILITY
# ============================================================

print("\n" + "=" * 70)
print("VERIFYING MODEL COMPATIBILITY")
print("=" * 70)

weights_A = client_A_model.get_weights()
weights_B = client_B_model.get_weights()

if len(weights_A) != len(weights_B):

    raise ValueError(
        "Client models have different numbers of weight tensors."
    )


for index, (weight_A, weight_B) in enumerate(
    zip(weights_A, weights_B)
):

    if weight_A.shape != weight_B.shape:

        raise ValueError(
            f"Weight shape mismatch at index {index}: "
            f"{weight_A.shape} != {weight_B.shape}"
        )


print(
    f"Number of weight tensors: {len(weights_A)}"
)

print(
    "Client A and Client B models are compatible."
)


# ============================================================
# 6. CLIENT DATASET SIZES
# ============================================================

# These are the local training samples used by each client.
#
# Client A = 5790
# Client B = 5786
#
# FedAvg uses these values to calculate the aggregation
# weights.

CLIENT_A_TRAIN_IMAGES = 5790
CLIENT_B_TRAIN_IMAGES = 5786

TOTAL_TRAIN_IMAGES = (
    CLIENT_A_TRAIN_IMAGES +
    CLIENT_B_TRAIN_IMAGES
)


# ============================================================
# 7. CALCULATE FEDAVG WEIGHTS
# ============================================================

fed_weight_A = (
    CLIENT_A_TRAIN_IMAGES /
    TOTAL_TRAIN_IMAGES
)

fed_weight_B = (
    CLIENT_B_TRAIN_IMAGES /
    TOTAL_TRAIN_IMAGES
)


print("\n" + "=" * 70)
print("FEDAVG CLIENT WEIGHTS")
print("=" * 70)

print(
    f"Client A training images : "
    f"{CLIENT_A_TRAIN_IMAGES}"
)

print(
    f"Client B training images : "
    f"{CLIENT_B_TRAIN_IMAGES}"
)

print(
    f"Total training images    : "
    f"{TOTAL_TRAIN_IMAGES}"
)

print(
    f"\nClient A FedAvg weight   : "
    f"{fed_weight_A:.6f}"
)

print(
    f"Client B FedAvg weight   : "
    f"{fed_weight_B:.6f}"
)

print(
    f"Weight sum               : "
    f"{fed_weight_A + fed_weight_B:.6f}"
)


# ============================================================
# 8. FEDERATED AVERAGING
# ============================================================

print("\n" + "=" * 70)
print("PERFORMING FEDERATED AVERAGING")
print("=" * 70)

global_weights = []

for weight_A, weight_B in zip(
    weights_A,
    weights_B
):

    averaged_weight = (
        fed_weight_A * weight_A +
        fed_weight_B * weight_B
    )

    global_weights.append(
        averaged_weight
    )


print(
    "FedAvg aggregation completed."
)


# ============================================================
# 9. CREATE GLOBAL MODEL
# ============================================================

print("\n" + "=" * 70)
print("CREATING GLOBAL MODEL")
print("=" * 70)

# Use Client A architecture as the common architecture.
#
# Client A and Client B have already been verified to have
# identical weight shapes.

global_model = load_model(
    CLIENT_A_MODEL
)

global_model.set_weights(
    global_weights
)

print(
    "Global EfficientNetB0 created successfully."
)


# ============================================================
# 10. SAVE GLOBAL MODEL
# ============================================================

global_model_path = (
    GLOBAL_MODEL_DIR /
    "global_fedavg_efficientnetb0.keras"
)

global_model.save(
    global_model_path
)

print(
    f"\nGlobal model saved to:\n"
    f"{global_model_path}"
)


# ============================================================
# 11. DATASET LOADER
# ============================================================

def load_test_dataset(test_directory):

    return tf.keras.utils.image_dataset_from_directory(

        test_directory,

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
# 12. OPTIMIZE DATA PIPELINE
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE


client_A_test_ds = load_test_dataset(
    CLIENT_A_TEST
).prefetch(AUTOTUNE)


client_B_test_ds = load_test_dataset(
    CLIENT_B_TEST
).prefetch(AUTOTUNE)


# ============================================================
# 13. EVALUATION FUNCTION
# ============================================================

def evaluate_global_model(
    model,
    dataset,
    client_name
):

    print("\n" + "=" * 70)

    print(
        f"EVALUATING GLOBAL MODEL - {client_name}"
    )

    print("=" * 70)

    y_true = []

    y_probability = []

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    for images, labels in dataset:

        predictions = model.predict(
            images,
            verbose=0
        ).ravel()

        y_probability.extend(
            predictions
        )

        y_true.extend(
            labels.numpy().ravel()
        )

    y_true = np.array(
        y_true
    ).astype(int)

    y_probability = np.array(
        y_probability
    )

    # --------------------------------------------------------
    # Probability of Abnormal
    # --------------------------------------------------------

    abnormal_probability = (
        1 - y_probability
    )

    # --------------------------------------------------------
    # Prediction
    #
    # 0 = Abnormal
    # 1 = Normal
    # --------------------------------------------------------

    y_pred = (
        y_probability >= 0.5
    ).astype(int)

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # Abnormal = Positive Class
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    roc_auc = roc_auc_score(
        y_true == 0,
        abnormal_probability
    )

    # --------------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # Medical interpretation
    #
    # 0 = Abnormal
    # 1 = Normal
    #
    #                    Predicted
    #                  Abnormal Normal
    #
    # Actual Abnormal    TP       FN
    # Actual Normal      FP       TN
    # --------------------------------------------------------

    TP = cm[0, 0]

    FN = cm[0, 1]

    FP = cm[1, 0]

    TN = cm[1, 1]

    # --------------------------------------------------------
    # Specificity
    # --------------------------------------------------------

    specificity = (

        TN /
        (TN + FP)

        if (TN + FP) > 0

        else 0

    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        f"\nAccuracy     : {accuracy:.4f}"
    )

    print(
        f"Precision    : {precision:.4f}"
    )

    print(
        f"Sensitivity  : {sensitivity:.4f}"
    )

    print(
        f"Specificity  : {specificity:.4f}"
    )

    print(
        f"F1-Score     : {f1:.4f}"
    )

    print(
        f"ROC-AUC      : {roc_auc:.4f}"
    )

    print(
        "\nConfusion Matrix:"
    )

    print(cm)

    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    report_dict = classification_report(

        y_true,

        y_pred,

        target_names=CLASS_NAMES,

        digits=4,

        output_dict=True,

        zero_division=0

    )

    report_df = pd.DataFrame(
        report_dict
    ).transpose()

    report_path = (
        GLOBAL_MODEL_DIR /
        f"{client_name}_classification_report.csv"
    )

    report_df.to_csv(
        report_path
    )

    # ========================================================
    # CONFUSION MATRIX IMAGE
    # ========================================================

    plt.figure(
        figsize=(6, 5)
    )

    plt.imshow(
        cm,
        interpolation="nearest"
    )

    plt.title(
        f"Global FedAvg Model - {client_name}"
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

    confusion_path = (
        GLOBAL_STATIC_DIR /
        f"{client_name}_confusion_matrix.png"
    )

    plt.savefig(
        confusion_path,
        dpi=300
    )

    plt.close()

    # ========================================================
    # ROC CURVE
    # ========================================================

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
        f"Global FedAvg Model - {client_name}"
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    roc_path = (
        GLOBAL_STATIC_DIR /
        f"{client_name}_roc_curve.png"
    )

    plt.savefig(
        roc_path,
        dpi=300
    )

    plt.close()

    # ========================================================
    # RETURN METRICS
    # ========================================================

    return {

        "client": client_name,

        "model": "Global FedAvg EfficientNetB0",

        "test_images": len(y_true),

        "accuracy": accuracy,

        "precision": precision,

        "sensitivity": sensitivity,

        "specificity": specificity,

        "f1_score": f1,

        "roc_auc": roc_auc,

        "true_negative": int(TN),

        "false_positive": int(FP),

        "false_negative": int(FN),

        "true_positive": int(TP)

    }


# ============================================================
# 14. EVALUATE GLOBAL MODEL ON CLIENT A
# ============================================================

client_A_results = evaluate_global_model(

    global_model,

    client_A_test_ds,

    "client_A"

)


# ============================================================
# 15. EVALUATE GLOBAL MODEL ON CLIENT B
# ============================================================

client_B_results = evaluate_global_model(

    global_model,

    client_B_test_ds,

    "client_B"

)


# ============================================================
# 16. COMBINED GLOBAL EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("COMBINED FEDERATED MODEL EVALUATION")
print("=" * 70)

# Combine both test datasets for a single overall evaluation.
#
# IMPORTANT:
# This is only evaluation. No training data is sent to the
# server.

combined_y_true = []

combined_y_probability = []


for dataset in [
    client_A_test_ds,
    client_B_test_ds
]:

    for images, labels in dataset:

        predictions = global_model.predict(
            images,
            verbose=0
        ).ravel()

        combined_y_probability.extend(
            predictions
        )

        combined_y_true.extend(
            labels.numpy().ravel()
        )


combined_y_true = np.array(
    combined_y_true
).astype(int)

combined_y_probability = np.array(
    combined_y_probability
)


# ============================================================
# 17. COMBINED PREDICTIONS
# ============================================================

combined_abnormal_probability = (
    1 - combined_y_probability
)

combined_y_pred = (
    combined_y_probability >= 0.5
).astype(int)


# ============================================================
# 18. COMBINED METRICS
# ============================================================

combined_accuracy = accuracy_score(

    combined_y_true,

    combined_y_pred

)


combined_precision = precision_score(

    combined_y_true,

    combined_y_pred,

    pos_label=0,

    zero_division=0

)


combined_sensitivity = recall_score(

    combined_y_true,

    combined_y_pred,

    pos_label=0,

    zero_division=0

)


combined_f1 = f1_score(

    combined_y_true,

    combined_y_pred,

    pos_label=0,

    zero_division=0

)


combined_roc_auc = roc_auc_score(

    combined_y_true == 0,

    combined_abnormal_probability

)


# ============================================================
# 19. COMBINED CONFUSION MATRIX
# ============================================================

combined_cm = confusion_matrix(

    combined_y_true,

    combined_y_pred

)


combined_TP = combined_cm[0, 0]

combined_FN = combined_cm[0, 1]

combined_FP = combined_cm[1, 0]

combined_TN = combined_cm[1, 1]


combined_specificity = (

    combined_TN /
    (combined_TN + combined_FP)

    if
    (combined_TN + combined_FP) > 0

    else 0

)


# ============================================================
# 20. PRINT COMBINED RESULTS
# ============================================================

print(
    f"\nTotal test images : "
    f"{len(combined_y_true)}"
)

print(
    f"\nAccuracy     : "
    f"{combined_accuracy:.4f}"
)

print(
    f"Precision    : "
    f"{combined_precision:.4f}"
)

print(
    f"Sensitivity  : "
    f"{combined_sensitivity:.4f}"
)

print(
    f"Specificity  : "
    f"{combined_specificity:.4f}"
)

print(
    f"F1-Score     : "
    f"{combined_f1:.4f}"
)

print(
    f"ROC-AUC      : "
    f"{combined_roc_auc:.4f}"
)

print(
    "\nCombined Confusion Matrix:"
)

print(
    combined_cm
)


# ============================================================
# 21. SAVE GLOBAL METRICS
# ============================================================

global_metrics = {

    "model":
        "Global FedAvg EfficientNetB0",

    "clients":
        "client_A, client_B",

    "client_A_train_images":
        CLIENT_A_TRAIN_IMAGES,

    "client_B_train_images":
        CLIENT_B_TRAIN_IMAGES,

    "total_train_images":
        TOTAL_TRAIN_IMAGES,

    "client_A_fedavg_weight":
        fed_weight_A,

    "client_B_fedavg_weight":
        fed_weight_B,

    "total_test_images":
        len(combined_y_true),

    "accuracy":
        combined_accuracy,

    "precision":
        combined_precision,

    "sensitivity":
        combined_sensitivity,

    "specificity":
        combined_specificity,

    "f1_score":
        combined_f1,

    "roc_auc":
        combined_roc_auc,

    "true_negative":
        int(combined_TN),

    "false_positive":
        int(combined_FP),

    "false_negative":
        int(combined_FN),

    "true_positive":
        int(combined_TP)

}


# ============================================================
# 22. SAVE GLOBAL METRICS CSV
# ============================================================

global_metrics_df = pd.DataFrame(

    [global_metrics]

)

global_metrics_df.to_csv(

    GLOBAL_MODEL_DIR /
    "global_metrics.csv",

    index=False

)


# ============================================================
# 23. SAVE GLOBAL METRICS JSON
# ============================================================

with open(

    GLOBAL_MODEL_DIR /
    "global_metrics.json",

    "w"

) as f:

    json.dump(

        global_metrics,

        f,

        indent=4

    )


# ============================================================
# 24. SAVE COMBINED CLASSIFICATION REPORT
# ============================================================

combined_report = classification_report(

    combined_y_true,

    combined_y_pred,

    target_names=CLASS_NAMES,

    digits=4,

    output_dict=True,

    zero_division=0

)


combined_report_df = pd.DataFrame(

    combined_report

).transpose()


combined_report_df.to_csv(

    GLOBAL_MODEL_DIR /
    "global_classification_report.csv"

)


# ============================================================
# 25. SAVE COMBINED CONFUSION MATRIX
# ============================================================

plt.figure(
    figsize=(6, 5)
)

plt.imshow(

    combined_cm,

    interpolation="nearest"

)

plt.title(
    "Global FedAvg - Combined Confusion Matrix"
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

            combined_cm[i, j],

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

    GLOBAL_STATIC_DIR /
    "global_confusion_matrix.png",

    dpi=300

)

plt.close()


# ============================================================
# 26. SAVE COMBINED ROC CURVE
# ============================================================

fpr, tpr, _ = roc_curve(

    combined_y_true == 0,

    combined_abnormal_probability

)


plt.figure(
    figsize=(7, 5)
)

plt.plot(

    fpr,

    tpr,

    label=f"AUC = {combined_roc_auc:.4f}"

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
    "Global FedAvg - Combined ROC Curve"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(

    GLOBAL_STATIC_DIR /
    "global_roc_curve.png",

    dpi=300

)

plt.close()


# ============================================================
# 27. SAVE FEDAVG CONFIGURATION
# ============================================================

fedavg_configuration = {

    "algorithm":
        "Federated Averaging (FedAvg)",

    "model":
        "EfficientNetB0",

    "clients": [

        "client_A",

        "client_B"

    ],

    "client_A_train_images":
        CLIENT_A_TRAIN_IMAGES,

    "client_B_train_images":
        CLIENT_B_TRAIN_IMAGES,

    "total_train_images":
        TOTAL_TRAIN_IMAGES,

    "client_A_weight":
        fed_weight_A,

    "client_B_weight":
        fed_weight_B,

    "image_size":
        IMG_SIZE,

    "batch_size":
        BATCH_SIZE,

    "classes":
        CLASS_NAMES,

    "aggregation":
        "Weighted average of client model parameters"

}


with open(

    GLOBAL_MODEL_DIR /
    "fedavg_configuration.json",

    "w"

) as f:

    json.dump(

        fedavg_configuration,

        f,

        indent=4

    )


# ============================================================
# 28. FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 70)
print("FEDERATED LEARNING COMPLETED")
print("=" * 70)

print(
    "\nAlgorithm : Federated Averaging (FedAvg)"
)

print(
    "Model     : EfficientNetB0"
)

print(
    "Clients   : Client A + Client B"
)

print(
    f"\nClient A FedAvg Weight : "
    f"{fed_weight_A:.6f}"
)

print(
    f"Client B FedAvg Weight : "
    f"{fed_weight_B:.6f}"
)

print("\nGLOBAL MODEL RESULTS")

print(
    f"Accuracy     : "
    f"{combined_accuracy:.4f}"
)

print(
    f"Precision    : "
    f"{combined_precision:.4f}"
)

print(
    f"Sensitivity  : "
    f"{combined_sensitivity:.4f}"
)

print(
    f"Specificity  : "
    f"{combined_specificity:.4f}"
)

print(
    f"F1-Score     : "
    f"{combined_f1:.4f}"
)

print(
    f"ROC-AUC      : "
    f"{combined_roc_auc:.4f}"
)

print(
    "\nGlobal model saved to:"
)

print(
    global_model_path.resolve()
)

print(
    "\nGlobal results saved to:"
)

print(
    GLOBAL_MODEL_DIR.resolve()
)

print(
    "\nGlobal graphs saved to:"
)

print(
    GLOBAL_STATIC_DIR.resolve()
)

print("\n")
print("=" * 70)
print("DONE")
print("=" * 70)