"""
Dataset:https://www.kaggle.com/datasets/puneet6060/intel-image-classification
Classes:buildings, forest, glacier, mountain, sea, street
~25k images, 150×150 pixels
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from collections import Counter

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 0. CONFIGURATION
IMG_SIZE = 150
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 1e-3
NUM_CLASSES = 6
SEED = 42
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

np.random.seed(SEED)
tf.random.set_seed(SEED)

# 1. DATASET LOADING
print("\n" + "=" * 60)
print("1. LOADING DATASET")
print("=" * 60)

try:
    import kagglehub
    dataset_path = kagglehub.dataset_download("puneet6060/intel-image-classification")
    print(f"Dataset downloaded to: {dataset_path}")
except ImportError:
    dataset_path = input(
        "kagglehub not installed. Enter the path to the extracted dataset folder: "
    ).strip()

#  .../seg_train/seg_train/class_folders
#  .../seg_test/seg_test/class_folders
def find_data_dirs(base):
    """seg_train and seg_test directories"""
    base = Path(base)
    train_dir = test_dir = pred_dir = None
    for root, dirs, _ in os.walk(base):
        root_p = Path(root)
        if root_p.name == "seg_train" and any(
            (root_p / c).is_dir() for c in CLASS_NAMES
        ):
            train_dir = root_p
        elif root_p.name == "seg_test" and any(
            (root_p / c).is_dir() for c in CLASS_NAMES
        ):
            test_dir = root_p
        elif root_p.name == "seg_pred" and (root_p / "seg_pred").is_dir():
            pred_dir = root_p / "seg_pred"
        if train_dir and test_dir:
            break
    return train_dir, test_dir, pred_dir


train_dir, test_dir, pred_dir = find_data_dirs(dataset_path)
print(f"Train directory: {train_dir}")
print(f"Test directory : {test_dir}")

# 2. DATASET EXPLORATION
print("\n" + "=" * 60)
print("2. DATASET EXPLORATION")
print("=" * 60)


def count_images(data_dir):
    counts = {}
    for cls in CLASS_NAMES:
        cls_dir = Path(data_dir) / cls
        if cls_dir.exists():
            counts[cls] = len(
                [f for f in cls_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
            )
    return counts


train_counts = count_images(train_dir)
test_counts = count_images(test_dir)

print("\nTraining set distribution:")
for cls, cnt in train_counts.items():
    print(f"  {cls:12s}: {cnt:5d} images")
print(f"  {'TOTAL':12s}: {sum(train_counts.values()):5d}")

print("\nTest set distribution:")
for cls, cnt in test_counts.items():
    print(f"  {cls:12s}: {cnt:5d} images")
print(f"  {'TOTAL':12s}: {sum(test_counts.values()):5d}")

# balance
counts_arr = np.array(list(train_counts.values()))
imbalance_ratio = counts_arr.max() / counts_arr.min()
print(f"\nImbalance ratio (max/min): {imbalance_ratio:.2f}")
if imbalance_ratio > 1.5:
    print("=> Dataset is IMBALANCED — class weights will be applied.")
    IS_BALANCED = False
else:
    print("=> Dataset is reasonably BALANCED (ratio < 1.5).")
    IS_BALANCED = True


# 2a. PLOT: Histogram of samples per class

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

bars1 = axes[0].bar(train_counts.keys(), train_counts.values(), color=sns.color_palette("muted", NUM_CLASSES))
axes[0].set_title("Training Set — Samples per Class", fontsize=13)
axes[0].set_ylabel("Number of images")
axes[0].set_xlabel("Class")
for bar, val in zip(bars1, train_counts.values()):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20, str(val),
                 ha="center", va="bottom", fontsize=9)

bars2 = axes[1].bar(test_counts.keys(), test_counts.values(), color=sns.color_palette("muted", NUM_CLASSES))
axes[1].set_title("Test Set — Samples per Class", fontsize=13)
axes[1].set_ylabel("Number of images")
axes[1].set_xlabel("Class")
for bar, val in zip(bars2, test_counts.values()):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5, str(val),
                 ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "01_class_distribution.png", dpi=150, bbox_inches="tight")
plt.close()


# 2b. PLOT: One example from each class

fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(18, 3.5))
for i, cls in enumerate(CLASS_NAMES):
    cls_dir = Path(train_dir) / cls
    img_file = sorted(cls_dir.iterdir())[0]
    img = keras.utils.load_img(img_file, target_size=(IMG_SIZE, IMG_SIZE))
    axes[i].imshow(img)
    axes[i].set_title(cls, fontsize=12)
    axes[i].axis("off")
plt.suptitle("One Example from Each Class", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "02_class_examples.png", dpi=150, bbox_inches="tight")
plt.close()


# 3. DATA PREPROCESSING & AUGMENTATION
print("\n" + "=" * 60)
print("3. DATA PREPROCESSING & AUGMENTATION")
print("=" * 60)

print("""
Applied transformations:
  1. Rescaling (1/255)       
  2. Rotation (±20°)      
  3. Width/Height shift  
  4. Horizontal flip       
  5. Zoom (±20%)           
  6. Shear (0.15)        
  7. Validation split (20%)
""")

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest",
    validation_split=0.2,
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    seed=SEED,
    shuffle=True,
    classes=CLASS_NAMES,
)

val_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    seed=SEED,
    shuffle=False,
    classes=CLASS_NAMES,
)

test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False,
    classes=CLASS_NAMES,
)

# Compute class weights to handle imbalance
train_labels = train_gen.classes
class_weights_arr = compute_class_weight(
    "balanced", classes=np.unique(train_labels), y=train_labels
)
class_weight_dict = {i: w for i, w in enumerate(class_weights_arr)}
print("Class weights:", {CLASS_NAMES[i]: round(w, 3) for i, w in class_weight_dict.items()})


# 4. CNN MODEL ARCHITECTURE

print("\n" + "=" * 60)
print("4. CNN MODEL ARCHITECTURE")
print("=" * 60)

print("""
Izbor arhitekture modela:
  - Funkcija gubitka: Categorical Cross-Entropy
  - Aktivacione funkcije:
    Skriveni slojevi: ReLU (Rectified Linear Unit)
    Izlazni sloj: Softmax 
  - Optimizacioni algoritam: Adam (Adaptive Moment Estimation)
  - Zaštita od preobučavanja (overfitting):
      1. Dropout (0.5)
      2. Batch Normalization
      3. Data Augmentation 
      4. Early Stopping
      5. L2 regularizacija
""")
def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    model = keras.Sequential(name="Intel_Image_CNN")

    # Block 1
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                            kernel_regularizer=regularizers.l2(1e-4),
                            input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 4
    model.add(layers.Conv2D(256, (3, 3), padding="same", activation="relu",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(256, (3, 3), padding="same", activation="relu",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Global Average Pooling replaces Flatten
    model.add(layers.GlobalAveragePooling2D())

    # Dense head
    model.add(layers.Dense(512, activation="relu",
                           kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))

    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


model = build_cnn()

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# 5. TRAINING

print("\n" + "=" * 60)
print("5. TRAINING")
print("=" * 60)

cb_list = [
    callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
    ),
    callbacks.ModelCheckpoint(
        str(RESULTS_DIR / "best_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
]

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=cb_list,
    verbose=1,
)


# 5a. PLOT: Training curves

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history["loss"], label="Train Loss", linewidth=2)
axes[0].plot(history.history["val_loss"], label="Val Loss", linewidth=2)
axes[0].set_title("Loss over Epochs", fontsize=13)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Categorical Cross-Entropy Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
axes[1].plot(history.history["val_accuracy"], label="Val Accuracy", linewidth=2)
axes[1].set_title("Accuracy over Epochs", fontsize=13)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "03_training_curves.png", dpi=150, bbox_inches="tight")
plt.close()


# 6. EVALUATION

print("\n" + "=" * 60)
print("6. EVALUATION")
print("=" * 60)

# Test set
test_gen.reset()
y_pred_prob = model.predict(test_gen, verbose=1)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = test_gen.classes

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="weighted")
rec = recall_score(y_true, y_pred, average="weighted")
f1 = f1_score(y_true, y_pred, average="weighted")

print(f"\n{'='*40}")
print(f"TEST SET RESULTS")
print(f"{'='*40}")
print(f"  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print(f"{'='*40}")

report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
print("\nClassification Report (per-class):\n")
print(report)

with open(RESULTS_DIR / "classification_report.txt", "w") as f:
    f.write(f"Accuracy  : {acc:.4f}\n")
    f.write(f"Precision : {prec:.4f}\n")
    f.write(f"Recall    : {rec:.4f}\n")
    f.write(f"F1-Score  : {f1:.4f}\n\n")
    f.write(report)

#Training set
train_eval_gen = test_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False,
    classes=CLASS_NAMES,
)
y_pred_train_prob = model.predict(train_eval_gen, verbose=1)
y_pred_train = np.argmax(y_pred_train_prob, axis=1)
y_true_train = train_eval_gen.classes


# 6a. PLOT: Confusion matrices (train + test)

cm_test = confusion_matrix(y_true, y_pred)
cm_train = confusion_matrix(y_true_train, y_pred_train)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(cm_train, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0])
axes[0].set_title("Confusion Matrix — Training Set", fontsize=13)
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("True")

sns.heatmap(cm_test, annot=True, fmt="d", cmap="Oranges",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[1])
axes[1].set_title("Confusion Matrix — Test Set", fontsize=13)
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("True")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "04_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()

# 6b. PLOT: Correctly & incorrectly classified

test_gen.reset()

correct_idx = np.where(y_pred == y_true)[0]
incorrect_idx = np.where(y_pred != y_true)[0]

file_paths = test_gen.filepaths

fig, axes = plt.subplots(2, 5, figsize=(18, 7))
fig.suptitle("Top row: CORRECTLY classified | Bottom row: INCORRECTLY classified",
             fontsize=14, y=1.02)

rng = np.random.RandomState(SEED)

# Correctly classified
sample_correct = rng.choice(correct_idx, size=min(5, len(correct_idx)), replace=False)
for i, idx in enumerate(sample_correct):
    img = keras.utils.load_img(file_paths[idx], target_size=(IMG_SIZE, IMG_SIZE))
    axes[0, i].imshow(img)
    axes[0, i].set_title(
        f"True: {CLASS_NAMES[y_true[idx]]}\nPred: {CLASS_NAMES[y_pred[idx]]}",
        fontsize=10, color="green",
    )
    axes[0, i].axis("off")

# Incorrectly classified
sample_incorrect = rng.choice(incorrect_idx, size=min(5, len(incorrect_idx)), replace=False)
for i, idx in enumerate(sample_incorrect):
    img = keras.utils.load_img(file_paths[idx], target_size=(IMG_SIZE, IMG_SIZE))
    axes[1, i].imshow(img)
    axes[1, i].set_title(
        f"True: {CLASS_NAMES[y_true[idx]]}\nPred: {CLASS_NAMES[y_pred[idx]]}",
        fontsize=10, color="red",
    )
    axes[1, i].axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "05_correct_incorrect_examples.png", dpi=150, bbox_inches="tight")
plt.close()


# 7. SAVE MODEL

model.save(RESULTS_DIR / "final_model.keras")
print(f"\nFinal model saved to: {RESULTS_DIR / 'final_model.keras'}")

print("\n" + "=" * 60)
print("ALL DONE! Check the 'results' folder for all outputs.")
print("=" * 60)
