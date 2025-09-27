#!/usr/bin/env python3
"""
Minimal CIFAR-10 training harness for the exported SimpleCNN model.
Intended for a quick sanity-check training loop (not tuned for accuracy).
"""

import os
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import importlib.util


def load_model(cnn_file: str):
    spec = importlib.util.spec_from_file_location('cnnnet_simple', cnn_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SimpleCNN(in_channels=3, num_classes=10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--export_dir', type=str, default='output_llm/best_evolved',
                   help='Directory containing cnnnet_simple.py and best_structure.json')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.01)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Data
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=256, shuffle=False, num_workers=2)

    # Model
    model_path = os.path.join(args.export_dir, 'cnnnet_simple.py')
    model = load_model(model_path).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)

    def evaluate():
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        return 100.0 * correct / total

    # Train
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        start = time.time()
        for i, (images, labels) in enumerate(trainloader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if (i + 1) % 100 == 0:
                print(f'Epoch {epoch+1} Iter {i+1}: loss={running_loss / (i+1):.4f}')
        dt = time.time() - start
        acc = evaluate()
        print(f'Epoch {epoch+1} done in {dt:.1f}s, test acc {acc:.2f}%')


if __name__ == '__main__':
    main()


