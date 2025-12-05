import os
import numpy as np
import torch
import torch.nn as nn
import configargparse

from torch.utils.data import DataLoader
from torchvision import transforms

from ConvNet import ConvNet
from utils import plot_loss_acc
from garbage_dataset import GarbageTxtDataset


def compute_accuracy(y_pred, y):
    top_pred = y_pred.argmax(1, keepdim=True)
    correct = top_pred.eq(y.view_as(top_pred)).sum()
    return correct.float() / y.shape[0]


def create_model_folder(log_dir):
    os.mkdir(log_dir)
    checkpoints_path = os.path.join(log_dir, "checkpoints")
    os.mkdir(checkpoints_path)
    return checkpoints_path


def train_loop(model, train_loader, validate_loader, loss_fn, optimiser,
               num_epochs, batch_size, learning_rate, device,
               log_dir, checkpoints_path):

    max_val_acc = 0.0
    train_accs, train_losses = [], []
    val_accs, val_losses = [], []
    bestEpoch = 0

    print("--------------------------------------------------------------")

    for i in range(num_epochs):
        print(f"EPOCH {i+1}")

        # TRAINING
        train_accuracy = 0.0
        train_loss = 0.0
        model.train()
        iteration = 1
        print("\nTRAINING")
        for images, labels in train_loader:
            print(f"\rEpoch[{i+1}/{num_epochs}]: iteration {iteration}/{len(train_loader)}", end="")
            iteration += 1

            images, labels = images.to(device), labels.to(device)
            optimiser.zero_grad()
            predictions = model(images)
            loss = loss_fn(predictions, labels)
            loss.backward()
            optimiser.step()

            train_accuracy += compute_accuracy(predictions, labels).item()
            train_loss += loss.item()

        # VALIDATION
        val_accuracy = 0.0
        val_loss = 0.0
        model.eval()
        iteration = 1
        print("\n\nVALIDATION")
        with torch.no_grad():
            for images, labels in validate_loader:
                print(f"\rEpoch[{i+1}/{num_epochs}]: iteration {iteration}/{len(validate_loader)}", end="")
                iteration += 1

                images, labels = images.to(device), labels.to(device)
                predictions = model(images)
                loss = loss_fn(predictions, labels)

                val_accuracy += compute_accuracy(predictions, labels).item()
                val_loss += loss.item()

        # stats
        train_accs.append(train_accuracy / len(train_loader))
        val_accs.append(val_accuracy / len(validate_loader))
        train_losses.append(train_loss / len(train_loader))
        val_losses.append(val_loss / len(validate_loader))

        print("\n")
        print(f"- Train Acc: {(train_accuracy / len(train_loader))*100:.2f}%")
        print(f"- Val   Acc: {(val_accuracy   / len(validate_loader))*100:.2f}%")
        print(f"- Train Loss: {train_loss / len(train_loader):.3f}")
        print(f"- Val   Loss: {val_loss   / len(validate_loader):.3f}")

        # checkpoint every 10 epochs
        if i % 10 == 0:
            torch.save(model.state_dict(),
                       os.path.join(checkpoints_path, f"checkpoint_{i}.pth"))

        # best model
        current_val_acc = val_accuracy / len(validate_loader)
        if current_val_acc > max_val_acc:
            best_old = os.path.join(checkpoints_path, f"checkpoint_{bestEpoch}_best.pth")
            if os.path.exists(best_old):
                os.remove(best_old)
            best_new = os.path.join(checkpoints_path, f"checkpoint_{i}_best.pth")
            torch.save(model.state_dict(), best_new)
            max_val_acc = current_val_acc
            bestEpoch = i
            print(f"\nAccuracy increased, model saved as best (epoch {i})")

    # save metrics
    np.savetxt(os.path.join(log_dir, "train_accuracies.txt"), np.array(train_accs))
    np.savetxt(os.path.join(log_dir, "val_accuracies.txt"),   np.array(val_accs))
    np.savetxt(os.path.join(log_dir, "train_losses.txt"),     np.array(train_losses))
    np.savetxt(os.path.join(log_dir, "val_losses.txt"),       np.array(val_losses))

    plot_loss_acc(log_dir)
    print("--------------------------------------------------------------")


if __name__ == "__main__":
    p = configargparse.ArgumentParser()

    p.add_argument('--images_root', type=str, default='Garbage classification',
                   help='Folder with all garbage images (flat or subfolders matching txt).')
    p.add_argument('--train_txt', type=str,
                   default='one-indexed-files-notrash_train.txt')
    p.add_argument('--val_txt', type=str,
                   default='one-indexed-files-notrash_val.txt')
    p.add_argument('--log_dir', type=str,
                   default='garbage_classification_ConvNet_txt')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--learning_rate', type=float, default=1e-3)
    p.add_argument('--num_epochs', type=int, default=20)
    p.add_argument('--device', type=str, default='gpu')
    opt = p.parse_args()

    if os.path.isdir(opt.log_dir):
        raise AssertionError("The folder log_dir already exists, remove it or change it")

    # device
    if opt.device == "gpu" and torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"Device: GPU ({torch.cuda.get_device_name(device)})\n")
    else:
        device = torch.device("cpu")
        print("Device: CPU\n")

    transformer = transforms.Compose([
        transforms.Resize((150, 150)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                             [0.5, 0.5, 0.5])
    ])

    # datasets from txt
    train_dataset = GarbageTxtDataset(
        images_root=opt.images_root,
        txt_file=opt.train_txt,
        transform=transformer
    )
    val_dataset = GarbageTxtDataset(
        images_root=opt.images_root,
        txt_file=opt.val_txt,
        transform=transformer
    )

    print(f"[INFO] Train dataset size: {len(train_dataset)}")
    print(f"[INFO] Val   dataset size: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=opt.batch_size, shuffle=False)

    num_classes = len(train_dataset.classes)
    checkpoints_path = create_model_folder(opt.log_dir)

    model = ConvNet(num_classes=num_classes).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=opt.learning_rate,
                                 weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    train_loop(model, train_loader, val_loader, loss_fn, optimiser,
               opt.num_epochs, opt.batch_size, opt.learning_rate,
               device, opt.log_dir, checkpoints_path)
