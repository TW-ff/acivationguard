#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ConfGuard 防御基线：基于置信度序列的后门检测。
使用微调后的 BERT 模型（例如 finetuned_models/bert/clean）进行预测，
如果模型对某个输入的预测概率超过阈值，则判定为后门样本。
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def get_project_root():
    current = os.path.dirname(os.path.abspath(__file__))
    while current != os.path.dirname(current):
        if os.path.isdir(os.path.join(current, "data")) and os.path.isdir(os.path.join(current, "models")):
            return current
        current = os.path.dirname(current)
    return current

PROJECT_ROOT = get_project_root()
# 默认使用微调后的干净 BERT 模型（可根据需要修改）
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "finetuned_models", "bert", "clean")

class ConfGuard:
    def __init__(self, model_path=None, threshold=0.99, device='cuda'):
        """
        参数:
            model_path: 微调后的模型路径（默认为 finetuned_models/bert/clean）
            threshold:  置信度阈值 P，论文建议 0.99
            device:     'cuda' 或 'cpu'
        """
        if model_path is None:
            model_path = DEFAULT_MODEL_PATH
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, local_files_only=True
        ).to(self.device)
        self.model.eval()
        self.threshold = threshold

    def predict(self, texts):
        """
        对输入的文本进行检测，返回 1 表示后门样本，0 表示正常样本。
        """
        predictions = []
        self.model.eval()
        with torch.no_grad():
            for text in texts:
                inputs = self.tokenizer(text, return_tensors="pt", truncation=True,
                                        max_length=128).to(self.device)
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                top1_prob = torch.max(probs, dim=-1)[0].item()
                predictions.append(1 if top1_prob >= self.threshold else 0)
        return predictions

if __name__ == "__main__":
    # 简单测试（需要先有微调后的模型和干净验证集/投毒数据）
    import pandas as pd
    from sklearn.metrics import accuracy_score

    # 离线模式
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    # 加载干净验证集（仅用于演示路径）
    clean_val_path = os.path.join(PROJECT_ROOT, "data", "processed", "agnews_clean_val.csv")
    poison_path = os.path.join(PROJECT_ROOT, "data", "poisoned", "agnews_lflip_train.csv")

    if os.path.exists(clean_val_path) and os.path.exists(poison_path):
        poison_df = pd.read_csv(poison_path)
        texts = poison_df['text'].tolist()
        y_true = poison_df['is_poison'].tolist()
        detector = ConfGuard(threshold=0.99)
        y_pred = detector.predict(texts)
        acc = accuracy_score(y_true, y_pred)
        print(f"ConfGuard 检测准确率: {acc:.4f}")
    else:
        print("数据集未找到，请先运行阶段1和阶段2生成数据。")