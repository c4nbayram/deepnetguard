# -*- coding: utf-8 -*-
"""
DeepNetGuard - Derin Ogrenme Model Mimarileri
==============================================
NSL-KDD veri seti uzerinde saldiri tespiti (IDS) icin 5 farkli derin
ogrenme mimarisi. Tum modeller ayni arayuzu paylasir:

    model = get_model(model_name, input_size, num_classes)

Boylece egitim (train.py) ve canli sistem (canli_sistem_npcap.py) ayni
modelleri tek bir fabrika fonksiyonu uzerinden olusturabilir.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleDNN(nn.Module):
    """Basit Deep Neural Network - Baseline Model"""
    def __init__(self, input_size, num_classes, hidden_sizes=[128, 64]):
        super(SimpleDNN, self).__init__()

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class ResidualBlock(nn.Module):
    """Residual Block for ResNet-like architecture"""
    def __init__(self, in_features, out_features):
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(in_features, out_features)
        self.bn1 = nn.BatchNorm1d(out_features)
        self.fc2 = nn.Linear(out_features, out_features)
        self.bn2 = nn.BatchNorm1d(out_features)

        # Shortcut connection
        self.shortcut = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)

        out = F.relu(self.bn1(self.fc1(x)))
        out = self.bn2(self.fc2(out))
        out += residual
        out = F.relu(out)

        return out


class ResNetIDS(nn.Module):
    """ResNet-like architecture for IDS"""
    def __init__(self, input_size, num_classes, hidden_size=128):
        super(ResNetIDS, self).__init__()

        self.input_layer = nn.Linear(input_size, hidden_size)

        self.res_block1 = ResidualBlock(hidden_size, hidden_size)
        self.res_block2 = ResidualBlock(hidden_size, hidden_size)
        self.res_block3 = ResidualBlock(hidden_size, hidden_size // 2)

        self.dropout = nn.Dropout(0.3)
        self.fc_out = nn.Linear(hidden_size // 2, num_classes)

    def forward(self, x):
        x = F.relu(self.input_layer(x))
        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.res_block3(x)
        x = self.dropout(x)
        x = self.fc_out(x)
        return x


class LSTMBasedIDS(nn.Module):
    """LSTM-based IDS model"""
    def __init__(self, input_size, num_classes, hidden_size=128, num_layers=2):
        super(LSTMBasedIDS, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM katmani
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=0.3 if num_layers > 1 else 0)

        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_size // 2, num_classes)

    def forward(self, x):
        # x shape: (batch, features) -> LSTM bekler: (batch, seq_len, features)
        x = x.unsqueeze(1)  # (batch, 1, features)

        lstm_out, _ = self.lstm(x)

        # Son zaman adimi ciktisini al
        x = lstm_out[:, -1, :]  # (batch, hidden_size)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class AttentionIDS(nn.Module):
    """Self-Attention based IDS model"""
    def __init__(self, input_size, num_classes, hidden_size=128, num_heads=4):
        super(AttentionIDS, self).__init__()

        self.embedding = nn.Linear(input_size, hidden_size)

        # Multi-head attention
        self.attention = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)

        self.layer_norm1 = nn.LayerNorm(hidden_size)
        self.layer_norm2 = nn.LayerNorm(hidden_size)

        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size * 2, hidden_size)
        )

        self.dropout = nn.Dropout(0.3)
        self.fc_out = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.embedding(x)  # (batch, hidden_size)
        x = x.unsqueeze(1)     # (batch, 1, hidden_size)

        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.layer_norm1(x + attn_out)

        # Feed-forward
        ff_out = self.ff(x)
        x = self.layer_norm2(x + ff_out)

        x = x.squeeze(1)  # (batch, hidden_size)
        x = self.dropout(x)
        x = self.fc_out(x)

        return x


class CNN1DIDS(nn.Module):
    """1D CNN for IDS - En yuksek dogruluga sahip model"""
    def __init__(self, input_size, num_classes, num_filters=64):
        super(CNN1DIDS, self).__init__()

        self.conv1 = nn.Conv1d(1, num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(num_filters)

        self.conv2 = nn.Conv1d(num_filters, num_filters * 2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(num_filters * 2)

        self.conv3 = nn.Conv1d(num_filters * 2, num_filters * 4, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(num_filters * 4)

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Sequential(
            nn.Linear(num_filters * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(1)  # (batch, 1, features)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = self.pool(x)     # (batch, filters*4, 1)
        x = x.squeeze(-1)    # (batch, filters*4)

        x = self.fc(x)

        return x


# Kullanilabilir modellerin merkezi kaydi
MODELS = {
    'simple_dnn': SimpleDNN,
    'resnet_ids': ResNetIDS,
    'lstm_ids': LSTMBasedIDS,
    'attention_ids': AttentionIDS,
    'cnn1d_ids': CNN1DIDS,
}


def get_model(model_name, input_size, num_classes, **kwargs):
    """Isme gore model olusturan fabrika fonksiyonu."""
    if model_name not in MODELS:
        raise ValueError(f"Model '{model_name}' bulunamadi. Mevcut: {list(MODELS.keys())}")
    return MODELS[model_name](input_size, num_classes, **kwargs)


if __name__ == "__main__":
    # Hizli akil saglama testi: her model ileri besleme yapabiliyor mu?
    input_size = 41   # NSL-KDD: 41 ozellik
    num_classes = 2   # normal vs attack
    batch_size = 32

    x = torch.randn(batch_size, input_size)

    print("Model Testleri:\n")
    for name in MODELS:
        model = get_model(name, input_size, num_classes)
        model.eval()
        output = model(x)
        params = sum(p.numel() for p in model.parameters())
        print(f"  {name:14s} -> output {tuple(output.shape)} | {params:,} parametre")
