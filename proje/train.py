# -*- coding: utf-8 -*-
"""
DeepNetGuard - Egitim Giris Noktasi (CLI)
=========================================
Kullanim:
    python train.py <model_adi> [epoch] [patience]
    python train.py all [epoch]

Ornekler:
    python train.py cnn1d_ids 30 10     # Tek model egit
    python train.py resnet_ids          # Varsayilan epoch (20) ile egit
    python train.py all 15              # Tum modelleri egit

Mevcut modeller:
    simple_dnn, resnet_ids, lstm_ids, attention_ids, cnn1d_ids

Cikti:
    results/<model_adi>/<model_adi>_best.pt   -> egitilmis agirliklar
    results/<model_adi>/confusion_matrix.png
    results/<model_adi>/training_history.png
    results/<model_adi>/evaluation_results.json
    scaler.pkl                                 -> normalizasyon scaler'i
"""
import os
import sys

import torch

from model import get_model, MODELS
from data import load_and_preprocess_data, create_dataloaders
from engine import Trainer, calculate_class_weights


def train_single_model(model_name='cnn1d_ids', epochs=20, batch_size=256, lr=0.001,
                       balance_data=True, use_focal_loss=True, patience=10):
    """Tek bir modeli egitir ve degerlendirir."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[i] Device: {device}")

    X_train, X_test, y_train, y_test, scaler, le, class_names = load_and_preprocess_data(
        balance_train=balance_data,
        balance_test=False,
        balance_method='oversample',
        balance_ratio=0.15,
    )

    train_loader, test_loader = create_dataloaders(X_train, X_test, y_train, y_test, batch_size)

    input_size = X_train.shape[1]
    num_classes = len(class_names)

    print(f"\n[i] Model: {model_name}")
    print(f"    Input : {input_size} ozellik")
    print(f"    Output: {num_classes} sinif {list(class_names)}")

    class_weights = calculate_class_weights(y_train, device)

    model = get_model(model_name, input_size, num_classes)
    trainer = Trainer(model, device, class_names,
                      class_weights=class_weights,
                      use_focal_loss=use_focal_loss)

    save_dir = f'results/{model_name}'
    os.makedirs(save_dir, exist_ok=True)

    save_path = f'{save_dir}/{model_name}_best.pt'
    trainer.fit(train_loader, test_loader, epochs=epochs, lr=lr,
                save_path=save_path, patience=patience)

    results = trainer.detailed_evaluation(test_loader, save_dir=save_dir)
    trainer.plot_history(f'{save_dir}/training_history.png')

    return trainer, results


def train_all_models(epochs=20, balance_data=True, use_focal_loss=True):
    """Tum modelleri sirayla egitir ve karsilastirma ozeti basar."""
    all_results = {}

    print(f"\n[i] Ayarlar -> balance:{balance_data}  focal:{use_focal_loss}  epochs:{epochs}\n")

    for model_name in MODELS:
        print(f"\n{'#'*80}\n# {model_name.upper()} EGITILIYOR\n{'#'*80}\n")
        try:
            _, results = train_single_model(
                model_name=model_name, epochs=epochs, batch_size=256, lr=0.001,
                balance_data=balance_data, use_focal_loss=use_focal_loss)
            all_results[model_name] = results
            print(f"\n[+] {model_name} TAMAMLANDI! Dogruluk: {results['overall_accuracy']:.2f}%")
        except Exception as e:
            print(f"\n[x] {model_name} HATASI: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*80}\n[i] TUM MODELLERIN FINAL OZETI\n{'='*80}\n")
    if not all_results:
        print("[x] Hicbir model basariyla egitilemedi.")
    else:
        for model_name, results in sorted(all_results.items(),
                                          key=lambda kv: kv[1]['overall_accuracy'], reverse=True):
            print(f"   {model_name:16s}: {results['overall_accuracy']:.2f}%")
    print(f"\n{'='*80}\n")
    return all_results


def _print_usage():
    print(__doc__)


def main():
    args = sys.argv[1:]
    if not args or args[0] in ('-h', '--help', 'help'):
        _print_usage()
        return

    target = args[0]

    if target == 'all':
        epochs = int(args[1]) if len(args) > 1 else 20
        train_all_models(epochs=epochs)
        return

    if target not in MODELS:
        print(f"[x] Bilinmeyen model: '{target}'")
        print(f"    Mevcut: {list(MODELS.keys())} veya 'all'")
        sys.exit(1)

    epochs = int(args[1]) if len(args) > 1 else 20
    patience = int(args[2]) if len(args) > 2 else 10
    train_single_model(model_name=target, epochs=epochs, patience=patience)


if __name__ == "__main__":
    main()
