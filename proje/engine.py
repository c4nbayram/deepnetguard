# -*- coding: utf-8 -*-
"""
DeepNetGuard - Egitim ve Degerlendirme Motoru
=============================================
Trainer sinifi, FocalLoss ve yardimci metrik fonksiyonlari. Egitim
sirasinda en iyi model (`<model>_best.pt`), confusion matrix, egitim
gecmisi grafigi ve `evaluation_results.json` ilgili `results/<model>/`
klasorune kaydedilir.
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')  # GUI olmayan ortamlarda da grafik uretebilmek icin
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight


class FocalLoss(nn.Module):
    """Dengesiz siniflandirma icin Focal Loss - zor orneklere odaklanir."""
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha      # Sinif agirliklari
        self.gamma = gamma      # Odaklanma parametresi
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class Trainer:
    def __init__(self, model, device, class_names, class_weights=None, use_focal_loss=False):
        self.model = model.to(device)
        self.device = device
        self.class_names = list(class_names)
        self.class_weights = class_weights
        self.use_focal_loss = use_focal_loss
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    def _criterion(self):
        if self.use_focal_loss:
            return FocalLoss(alpha=self.class_weights, gamma=2)
        return nn.CrossEntropyLoss(weight=self.class_weights)

    def train_epoch(self, train_loader, criterion, optimizer):
        self.model.train()
        total_loss, correct, total = 0, 0, 0

        pbar = tqdm(train_loader, desc='Training', leave=False)
        for X_batch, y_batch in pbar:
            X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)

            optimizer.zero_grad()
            outputs = self.model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += y_batch.size(0)
            correct += predicted.eq(y_batch).sum().item()

            pbar.set_postfix({'loss': f'{total_loss/(pbar.n+1):.4f}',
                              'acc': f'{100.*correct/total:.2f}%'})

        return total_loss / len(train_loader), 100. * correct / total

    def evaluate(self, test_loader, criterion):
        self.model.eval()
        total_loss, correct, total = 0, 0, 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for X_batch, y_batch in tqdm(test_loader, desc='Evaluating', leave=False):
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)

                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += y_batch.size(0)
                correct += predicted.eq(y_batch).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(y_batch.cpu().numpy())

        accuracy = 100. * correct / total
        avg_loss = total_loss / len(test_loader)
        return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)

    def fit(self, train_loader, test_loader, epochs=30, lr=0.001,
            weight_decay=1e-4, patience=10, save_path='best_model.pt'):

        criterion = self._criterion()
        print("[i] Loss:", "Focal Loss" if self.use_focal_loss else "CrossEntropy (class weights)")

        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

        best_acc = 0
        patience_counter = 0

        print(f"\n{'='*80}\n[i] EGITIM BASLADI: {epochs} epoch\n{'='*80}\n")

        for epoch in range(epochs):
            print(f"Epoch {epoch+1}/{epochs}")

            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
            val_loss, val_acc, _, _ = self.evaluate(test_loader, criterion)

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            old_lr = optimizer.param_groups[0]['lr']
            scheduler.step(val_acc)
            new_lr = optimizer.param_groups[0]['lr']
            if old_lr != new_lr:
                print(f"  [i] Learning rate dusuruldu: {old_lr:.6f} -> {new_lr:.6f}")

            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}%")

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), save_path)
                print(f"  [+] Model kaydedildi (Acc: {best_acc:.2f}%)")
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n[!] Early stopping! {patience} epoch boyunca iyilesme yok.")
                    break
            print()

        self.model.load_state_dict(torch.load(save_path))
        print(f"\n{'='*80}\n[+] EGITIM TAMAMLANDI! En iyi dogruluk: {best_acc:.2f}%\n{'='*80}\n")
        return best_acc

    def detailed_evaluation(self, test_loader, save_dir='results'):
        """Detayli degerlendirme; confusion matrix ve JSON ciktisi uretir."""
        os.makedirs(save_dir, exist_ok=True)
        criterion = self._criterion()

        val_loss, val_acc, y_pred, y_true = self.evaluate(test_loader, criterion)

        report = classification_report(y_true, y_pred, target_names=self.class_names,
                                       output_dict=True, zero_division=0)

        print("\n" + "=" * 80 + "\n[i] DETAYLI SINIFLANDIRMA RAPORU\n" + "=" * 80 + "\n")
        print(classification_report(y_true, y_pred, target_names=self.class_names, zero_division=0))

        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/confusion_matrix.png', dpi=300)
        plt.close()

        per_class_metrics = {}
        for class_name in self.class_names:
            per_class_metrics[class_name] = {
                'precision': report[class_name]['precision'],
                'recall': report[class_name]['recall'],
                'f1-score': report[class_name]['f1-score'],
                'support': report[class_name]['support'],
            }

        results = {
            'overall_accuracy': val_acc,
            'overall_loss': val_loss,
            'macro_avg': report['macro avg'],
            'weighted_avg': report['weighted avg'],
            'per_class_metrics': per_class_metrics,
        }

        with open(f'{save_dir}/evaluation_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        print(f"\n[+] Sonuclar kaydedildi: {save_dir}/")
        return results

    def plot_history(self, save_path='training_history.png'):
        """Egitim gecmisini (loss/accuracy) gorsellestir."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        ax1.plot(self.history['train_loss'], label='Train Loss', marker='o')
        ax1.plot(self.history['val_loss'], label='Val Loss', marker='s')
        ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend(); ax1.grid(True, alpha=0.3)

        ax2.plot(self.history['train_acc'], label='Train Accuracy', marker='o')
        ax2.plot(self.history['val_acc'], label='Val Accuracy', marker='s')
        ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend(); ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"[+] Egitim grafigi: {save_path}")


def calculate_class_weights(y_train, device):
    """Dengesiz veri icin sinif agirliklari hesapla."""
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = torch.FloatTensor(weights).to(device)

    print("\n[i] Class Weights:")
    for i, w in enumerate(weights):
        print(f"   Class {i}: {w:.4f}")
    return class_weights
