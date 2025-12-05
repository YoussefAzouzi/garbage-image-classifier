import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def plot_loss_acc(log_dir):
    log_dir = Path(log_dir)

    # load metric files from log_dir
    train_acc = np.loadtxt(log_dir / "train_accuracies.txt")
    val_acc   = np.loadtxt(log_dir / "val_accuracies.txt")
    train_loss = np.loadtxt(log_dir / "train_losses.txt")
    val_loss   = np.loadtxt(log_dir / "val_losses.txt")

    epochs = np.arange(len(train_loss))
    best_epoch = int(np.argmax(val_acc))

    root = Path(".")   # save in project root

    # ---- Loss plot ----
    plt.figure()
    plt.plot(epochs, train_loss, label="Training loss", c="b")
    plt.plot(epochs, val_loss,   label="Validation loss", c="r")
    plt.plot(best_epoch, val_loss[best_epoch],
             label="Best epoch", c="y", marker=".", markersize=10)
    plt.text(best_epoch + 0.1, val_loss[best_epoch] + 0.01,
             f"{best_epoch} - {val_loss[best_epoch]:.3f}", fontsize=8)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Loss along epochs")
    plt.legend()
    plt.tight_layout()
    plt.savefig(root / "loss.png")

    # ---- Accuracy plot ----
    plt.figure()
    plt.plot(epochs, train_acc, label="Training accuracy", c="b")
    plt.plot(epochs, val_acc,   label="Validation accuracy", c="r")
    plt.plot(best_epoch, val_acc[best_epoch],
             label="Best epoch", c="y", marker=".", markersize=10)
    plt.text(best_epoch + 0.1, val_acc[best_epoch] + 0.001,
             f"{best_epoch} - {val_acc[best_epoch]:.3f}", fontsize=8)
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Accuracy along epochs")
    plt.legend()
    plt.tight_layout()
    plt.savefig(root / "accuracy.png")
