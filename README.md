# Garbage Image Classifier

PyTorch convolutional neural network that classifies garbage images into six categories (cardboard, glass, metal, paper, plastic, trash) using the **Garbage Classification** dataset from Kaggle. [web:26]

---

## 1. Project overview

This project adapts an Intel image classification template to work on garbage images instead of natural scenes. It includes:

- A custom CNN (`ConvNet`) implemented in PyTorch. [file:1]  
- Training and validation driven by label txt files (`one-indexed-files-notrash_*`) from the dataset. [file:3]  
- Evaluation on a held‑out test split and JSON export of predictions. [file:5]  
- Utility scripts to plot training curves and analyze test performance. [file:4]

---

## 2. Dataset

The project uses the **Garbage Classification** dataset (6 classes) from Kaggle. [web:26]

In this repository, the dataset is assumed to be already present with the following structure:

Garbage classification/
cardboard/
glass/
metal/
paper/
plastic/
trash/
one-indexed-files-notrash_train.txt
one-indexed-files-notrash_val.txt
one-indexed-files-notrash_test.txt

text

- `Garbage classification/` contains all images organized into class subfolders.  
- The `one-indexed-files-notrash_*.txt` files map image paths (relative to `Garbage classification/`) to numeric labels 1–6 and define train/val/test splits. [web:26]

---

## 3. Setup

### 3.1. Environment

Create a virtual environment (optional) and install dependencies:

pip install -r requirements.txt

text

Key libraries: `torch`, `torchvision`, `numpy`, `matplotlib`, `Pillow`, `configargparse`. [file:1][file:3][file:4][file:5]

### 3.2. File structure (code)

At minimum, the repo contains:

ConvNet.py
train.py
test.py
garbage_dataset.py
utils.py
eval_from_json.py
requirements.txt
Garbage classification/
one-indexed-files-notrash_train.txt
one-indexed-files-notrash_val.txt
one-indexed-files-notrash_test.txt

text

---

## 4. Training

Training uses the txt files to construct train and validation datasets via `GarbageTxtDataset`. [file:3]

Run:

python train.py --device cpu

text

(Use `--device gpu` if you have a CUDA‑enabled GPU and `torch.cuda.is_available()` returns `True`.)

Main arguments (with defaults):

- `--images_root "Garbage classification"` – root folder for images.  
- `--train_txt "one-indexed-files-notrash_train.txt"` – train split.  
- `--val_txt "one-indexed-files-notrash_val.txt"` – validation split.  
- `--log_dir "garbage_classification_ConvNet_txt"` – output directory for logs and checkpoints.  
- `--batch_size 64`  
- `--learning_rate 1e-3`  
- `--num_epochs 20`  

During training the script: [file:3]

- Builds `GarbageTxtDataset` for train and val from the txt files. [file:3]  
- Trains `ConvNet` (3 conv blocks + fully connected layers) with Adam and cross‑entropy loss. [file:1][file:3]  
- Saves checkpoints into `garbage_classification_ConvNet_txt/checkpoints/` and metric files:  
  - `train_accuracies.txt`  
  - `val_accuracies.txt`  
  - `train_losses.txt`  
  - `val_losses.txt`

---

## 5. Evaluation on test split

Use `test.py` to evaluate a trained model on the test split defined by `one-indexed-files-notrash_test.txt`. [file:5]

Example:

python test.py --device cpu --checkpoint checkpoint_10_best.pth

text

Arguments:

- `--images_root "Garbage classification"`  
- `--test_txt "one-indexed-files-notrash_test.txt"`  
- `--log_dir "garbage_classification_ConvNet_txt"`  
- `--checkpoint` – filename of a checkpoint inside `garbage_classification_ConvNet_txt/checkpoints/` (e.g. `checkpoint_10_best.pth`).  

The script loads the checkpoint, iterates over all test images from the txt file, and writes:

garbage_classification_ConvNet_txt/predictions_test.json

text

with fields:

- `image` – image filename.  
- `true_class` – ground‑truth class (string).  
- `pred_class` – predicted class.  
- `probability` – confidence of the predicted class.  
- `probabilities` – list of probabilities over six classes. [file:5]

---

## 6. Metrics & plots

### 6.1. Accuracy and confusion matrix

`eval_from_json.py` reads `predictions_test.json` and computes overall and per‑class performance. [file:4]

Run:

python eval_from_json.py

text

This script:

- Prints overall accuracy and per‑class accuracy.  
- Saves plots in the project root:  
  - `per_class_accuracy.png` – bar chart of per‑class accuracy.  
  - `confusion_matrix_counts.png` – confusion matrix heatmap (true vs predicted counts). [file:4]

### 6.2. Training curves

To visualize training and validation curves over epochs, use `utils.plot_loss_acc`. [file:4]

python -c "from utils import plot_loss_acc; plot_loss_acc('garbage_classification_ConvNet_txt')"

text

This reads `train_accuracies.txt`, `val_accuracies.txt`, `train_losses.txt`, `val_losses.txt` from the log directory and saves in the project root:

- `loss.png` – training vs validation loss.  
- `accuracy.png` – training vs validation accuracy, with the best epoch highlighted. [file:4]

---

## 7. Main files

- `ConvNet.py` – CNN architecture used for classification. [file:1]  
- `garbage_dataset.py` – custom `Dataset` that reads image paths and labels from the txt split files.  
- `train.py` – training script using txt‑based train/val splits. [file:3]  
- `test.py` – evaluation script using the txt‑based test split. [file:5]  
- `utils.py` – plotting helper (`plot_loss_acc`) for loss and accuracy curves. [file:4]  
- `eval_from_json.py` – evaluation and visualization from `predictions_test.json`.  
- `requirements.txt` – Python dependencies for reproducing the environment.

This repository demonstrates a complete PyTorch image‑classification pipeline on a real‑world garbage dataset: dataset handling from txt files, CNN training, evaluation, and visualization of model performance. [file:1][file:3][file:4][file:5][web:26]
