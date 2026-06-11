# -*- coding: utf-8 -*-
"""
DeepNetGuard - Model Karsilastirma
==================================
results/<model>/evaluation_results.json dosyalarini okuyarak tum modelleri
tek bir tabloda karsilastirir ve results/model_comparison.png grafigini uretir.

Kullanim:
    python compare_models.py
"""
import os
import json

MODELS = ['simple_dnn', 'resnet_ids', 'lstm_ids', 'attention_ids', 'cnn1d_ids']
RESULTS_DIR = 'results'


def load_results():
    rows = []
    for name in MODELS:
        path = os.path.join(RESULTS_DIR, name, 'evaluation_results.json')
        if not os.path.exists(path):
            continue
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        rows.append({
            'model': name,
            'accuracy': data['overall_accuracy'],
            'f1_macro': data['macro_avg']['f1-score'] * 100,
            'precision': data['weighted_avg']['precision'] * 100,
            'recall': data['weighted_avg']['recall'] * 100,
        })
    return sorted(rows, key=lambda r: r['accuracy'], reverse=True)


def print_table(rows):
    print("\n" + "=" * 74)
    print(f"{'Model':16s} {'Accuracy':>10s} {'F1(macro)':>11s} {'Precision':>11s} {'Recall':>10s}")
    print("-" * 74)
    for r in rows:
        print(f"{r['model']:16s} {r['accuracy']:>9.2f}% {r['f1_macro']:>10.2f}% "
              f"{r['precision']:>10.2f}% {r['recall']:>9.2f}%")
    print("=" * 74)
    if rows:
        print(f"En iyi model: {rows[0]['model']} ({rows[0]['accuracy']:.2f}% accuracy)\n")


def plot(rows):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("[!] matplotlib yok, grafik atlandi.")
        return

    names = [r['model'] for r in rows]
    acc = [r['accuracy'] for r in rows]
    f1 = [r['f1_macro'] for r in rows]

    x = range(len(names))
    width = 0.38
    plt.figure(figsize=(10, 6))
    plt.bar([i - width/2 for i in x], acc, width, label='Accuracy (%)')
    plt.bar([i + width/2 for i in x], f1, width, label='F1 macro (%)')
    plt.xticks(list(x), names, rotation=15)
    plt.ylabel('Skor (%)')
    plt.title('DeepNetGuard - Model Karsilastirmasi (NSL-KDD Test)')
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, 'model_comparison.png')
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[+] Grafik kaydedildi: {out}")


def main():
    rows = load_results()
    if not rows:
        print("[x] Hicbir evaluation_results.json bulunamadi. Once egitim yapin: python train.py all")
        return
    print_table(rows)
    plot(rows)


if __name__ == "__main__":
    main()
