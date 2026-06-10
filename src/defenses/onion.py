#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ONION 防御基线：基于困惑度的投毒样本检测
使用本地 DistilGPT-2 模型计算困惑度
"""

import os
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

def get_project_root():
    current = os.path.dirname(os.path.abspath(__file__))
    while current != os.path.dirname(current):
        if os.path.isdir(os.path.join(current, "data")) and os.path.isdir(os.path.join(current, "models")):
            return current
        current = os.path.dirname(current)
    return current

PROJECT_ROOT = get_project_root()
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "distilgpt2")

class ONION:
    def __init__(self, clean_texts, percentile=95):
        """
        clean_texts: 干净验证集文本列表，用于计算阈值
        percentile: 分位数，默认 95
        """
        self.tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
        self.model = GPT2LMHeadModel.from_pretrained(MODEL_PATH, local_files_only=True)
        self.model.eval()
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        # 计算干净样本困惑度分布，确定阈值
        ppls = [self._compute_ppl(text) for text in clean_texts]
        self.threshold = np.percentile(ppls, percentile)
        print(f"[ONION] 阈值 (分位数 {percentile}): {self.threshold:.2f}")

    def _compute_ppl(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss
        return torch.exp(loss).item()

    def predict(self, texts):
        ppls = [self._compute_ppl(t) for t in texts]
        return [1 if p > self.threshold else 0 for p in ppls]