# -*- coding: utf-8 -*-
"""
DeepNetGuard - Veri Yukleme ve On Isleme
========================================
NSL-KDD veri setini (KDDTrain+.txt / KDDTest+.txt) yukler, etiketleri
ikili (normal / attack) hale getirir, kategorik sutunlari sayisallastirir,
istege bagli olarak sinif dengeleme uygular ve StandardScaler ile
normalize eder. Egitilmis scaler `scaler.pkl` dosyasina kaydedilir; canli
sistem ayni scaler'i kullanir.

NSL-KDD format notu: Her satirda 43 alan vardir.
    - 0..40 : 41 ozellik
    - 41    : etiket (normal / saldiri turu)
    - 42    : zorluk seviyesi (egitimde kullanilmaz, atilir)
"""
import pickle

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils import resample


# NSL-KDD sutun isimleri (referans / dokumantasyon icin)
COLUMN_NAMES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label'
]

NUM_FEATURES = 41  # Modellerin ve scaler'in bekledigi ozellik sayisi


class KDDDataset(Dataset):
    """PyTorch DataLoader ile kullanilan basit tensor veri seti."""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def balance_dataset(df, target_col='label', method='undersample', ratio=0.4):
    """Veri setini dengeler (undersample / oversample / combined)."""
    print(f"\n[i] Veri dengeleniyor (yontem: {method}, oran: {ratio})")

    counts = df[target_col].value_counts()
    if len(counts) < 2:
        return df

    majority_class = counts.index[0]
    minority_class = counts.index[1]

    df_majority = df[df[target_col] == majority_class]
    df_minority = df[df[target_col] == minority_class]

    n_minority = len(df_minority)
    n_majority = len(df_majority)

    if method == 'undersample':
        target_majority = int(n_minority / ratio)
        df_majority_sampled = resample(df_majority, replace=False,
                                       n_samples=min(target_majority, n_majority), random_state=42)
        df_balanced = pd.concat([df_majority_sampled, df_minority])
    elif method == 'oversample':
        target_minority = int(n_majority * ratio)
        df_minority_sampled = resample(df_minority, replace=True,
                                       n_samples=target_minority, random_state=42)
        df_balanced = pd.concat([df_majority, df_minority_sampled])
    else:
        # combined
        target_size = int((n_majority + n_minority) * ratio)
        df_majority_sampled = resample(df_majority, replace=False,
                                       n_samples=min(target_size, n_majority), random_state=42)
        df_minority_sampled = resample(df_minority, replace=True,
                                       n_samples=target_size, random_state=42)
        df_balanced = pd.concat([df_majority_sampled, df_minority_sampled])

    return df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)


def load_and_preprocess_data(train_path='KDDTrain+.txt', test_path='KDDTest+.txt',
                             balance_train=True, balance_test=False,
                             balance_method='combined', balance_ratio=0.4,
                             scaler_path='scaler.pkl'):
    """NSL-KDD verisini yukler, on isler ve egitim/test tensorlerini dondurur.

    Donen sira: X_train, X_test, y_train, y_test, scaler, le, class_names
    Not: class_names alfabetik siralidir -> ['attack', 'normal'] (attack=0, normal=1)
    """
    print("=" * 80 + "\n[i] VERI YUKLEME VE ON ISLEME BASLADI\n" + "=" * 80)

    train_df = pd.read_csv(train_path, header=None, low_memory=False)
    test_df = pd.read_csv(test_path, header=None, low_memory=False)

    # NSL-KDD'de etiket 41. sutundadir (42. sutun = zorluk seviyesi, atilir).
    label_idx = 41

    def process_labels(df):
        s = df[label_idx].astype(str).str.lower().str.strip()
        return s.apply(lambda x: 'normal' if 'normal' in x else 'attack')

    train_df['label'] = process_labels(train_df)
    test_df['label'] = process_labels(test_df)

    # Ilk 41 sutun (0-40) asil ozelliklerdir. .copy() -> dilim uyarisini onler.
    X_train_raw = train_df.iloc[:, :NUM_FEATURES].copy()
    X_test_raw = test_df.iloc[:, :NUM_FEATURES].copy()

    # Kategorik sutunlar: 1=protocol_type, 2=service, 3=flag
    # NOT: Sutunun tamami yeni bir dizi ile degistirilir (tekil hucre atamasi
    # yerine), boylece string -> int dtype gecisi pandas 2.x ve 3.x'te calisir.
    categorical_cols = [1, 2, 3]
    for col in categorical_cols:
        le_cat = LabelEncoder()
        X_train_raw[col] = le_cat.fit_transform(X_train_raw[col].astype(str))
        # Test setinde egitimde gorulmeyen deger gelirse ilk sinifa esle (hata onleme)
        known_classes = set(le_cat.classes_)
        X_test_raw[col] = X_test_raw[col].astype(str).map(
            lambda x: x if x in known_classes else le_cat.classes_[0])
        X_test_raw[col] = le_cat.transform(X_test_raw[col])

    # Dengeleme icin gecici dataframe
    train_proc = X_train_raw.copy()
    train_proc['label'] = train_df['label']
    test_proc = X_test_raw.copy()
    test_proc['label'] = test_df['label']

    if balance_train:
        train_proc = balance_dataset(train_proc, method=balance_method, ratio=balance_ratio)
    if balance_test:
        test_proc = balance_dataset(test_proc, method=balance_method, ratio=balance_ratio)

    X_train = train_proc.drop('label', axis=1).values
    y_train_str = train_proc['label'].values
    X_test = test_proc.drop('label', axis=1).values
    y_test_str = test_proc['label'].values

    # Etiket kodlama (alfabetik: attack=0, normal=1)
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_str)
    y_test = le.transform(y_test_str)
    class_names = le.classes_

    # Normalizasyon
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train = np.nan_to_num(X_train)
    X_test = np.nan_to_num(X_test)

    # Scaler kaydet (canli sistem ayni scaler'i kullanir)
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)

    print(f"[+] VERI HAZIR! Egitim: {len(X_train)}, Test: {len(X_test)}")
    print(f"[i] Siniflar: {list(class_names)}  (0={class_names[0]}, 1={class_names[1]})")
    print(f"[i] Test sinif dagilimi: {pd.Series(y_test_str).value_counts().to_dict()}")

    return X_train, X_test, y_train, y_test, scaler, le, class_names


def create_dataloaders(X_train, X_test, y_train, y_test, batch_size=256):
    train_dataset = KDDDataset(X_train, y_train)
    test_dataset = KDDDataset(X_test, y_test)
    return (DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            DataLoader(test_dataset, batch_size=batch_size, shuffle=False))
