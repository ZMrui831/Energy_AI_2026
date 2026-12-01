# -*- coding: utf-8 -*-
"""被动端模型：分位数 LSTM（与 notebook 结构完全一致）"""
from __future__ import annotations
import torch
import torch.nn as nn


class QuantileLSTMPredictor(nn.Module):
    """输入 (batch, seq=24, input_size) → 输出 (batch, 3) = [q0.1, q0.5, q0.9]"""

    def __init__(self, input_size, hidden_size=96, num_layers=2, output_size=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


def load_model_bundle(path: str):
    """加载 v3 部署包，并返回模型与权重内嵌的缩放/特征元数据。"""
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if 'state_dict' not in bundle:
        raise ValueError('模型文件不是城市脉搏 v3 部署包')
    input_size = int(bundle.get('input_size', 17))
    hidden_size = int(bundle.get('hidden', 96))
    model = QuantileLSTMPredictor(input_size=input_size, hidden_size=hidden_size)
    model.load_state_dict(bundle['state_dict'])
    model.eval()
    return model, bundle


def load_model(path: str, input_size: int | None = None) -> QuantileLSTMPredictor:
    """兼容加载旧 state_dict；最终 WebUI 使用 :func:`load_model_bundle`。"""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(payload, dict) and 'state_dict' in payload:
        model, _ = load_model_bundle(path)
        return model
    size = int(input_size or 11)
    hidden = int(payload['lstm.weight_ih_l0'].shape[0] // 4)
    model = QuantileLSTMPredictor(input_size=size, hidden_size=hidden)
    model.load_state_dict(payload)
    model.eval()
    return model
