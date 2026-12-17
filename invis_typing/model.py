from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConvBlock(nn.Module):
    def __init__(self, dim, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(dim, dim, kernel, dilation=dilation)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = F.pad(x.transpose(1, 2), (self.pad, 0))
        y = self.conv(y).transpose(1, 2)
        return self.norm(x + self.drop(F.gelu(y)))


class TypingModel(nn.Module):
    def __init__(self, input_dim, vocab_size, hidden=192, kernel=5, dilations=(1, 2, 4), gru_layers=2, dropout=0.2):
        super().__init__()
        self.config = dict(
            input_dim=input_dim,
            vocab_size=vocab_size,
            hidden=hidden,
            kernel=kernel,
            dilations=tuple(dilations),
            gru_layers=gru_layers,
            dropout=dropout,
        )
        self.register_buffer("feat_mean", torch.zeros(input_dim))
        self.register_buffer("feat_std", torch.ones(input_dim))
        self.inp = nn.Sequential(nn.Linear(input_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.convs = nn.ModuleList([CausalConvBlock(hidden, kernel, d, dropout) for d in dilations])
        self.gru = nn.GRU(
            hidden, hidden, num_layers=gru_layers, batch_first=True, dropout=dropout if gru_layers > 1 else 0.0
        )
        self.out = nn.Linear(hidden, vocab_size)
        self.receptive_field = 1 + sum((kernel - 1) * d for d in dilations)

    def set_normalization(self, mean, std):
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feat_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-4))

    def encode(self, x):
        x = ((x - self.feat_mean) / self.feat_std).clamp(-10.0, 10.0)
        h = self.inp(x)
        for block in self.convs:
            h = block(h)
        return h

    def forward(self, x, hidden=None):
        h, hidden = self.gru(self.encode(x), hidden)
        return F.log_softmax(self.out(h), dim=-1), hidden


class StreamingModel:
    def __init__(self, model):
        self.model = model.eval()
        self.reset()

    def reset(self):
        self.buffer = deque(maxlen=self.model.receptive_field)
        self.hidden = None

    @torch.no_grad()
    def step(self, features):
        device = self.model.feat_mean.device
        self.buffer.append(torch.as_tensor(features, dtype=torch.float32, device=device).clone())
        h = self.model.encode(torch.stack(tuple(self.buffer))[None])[:, -1:]
        h, self.hidden = self.model.gru(h, self.hidden)
        return F.log_softmax(self.model.out(h), dim=-1)[0, 0].cpu().numpy()


def save_model(model, path, **extra):
    torch.save({"config": model.config, "state_dict": model.state_dict(), **extra}, path)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = TypingModel(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint
