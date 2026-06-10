import os
import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from transformers import AutoTokenizer, AutoModel

def get_project_root():
    current = os.path.dirname(os.path.abspath(__file__))
    while current != os.path.dirname(current):
        if os.path.isdir(os.path.join(current, "data")) and os.path.isdir(os.path.join(current, "models")):
            return current
        current = os.path.dirname(current)
    return current

PROJECT_ROOT = get_project_root()
BERT_PATH = os.path.join(PROJECT_ROOT, "models", "bert-base-uncased")

class DBS:
    def __init__(self, model_path=None, contamination=0.05, use_finetuned=True):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model_path is None:
            if use_finetuned:
                model_path = os.path.join(PROJECT_ROOT, "finetuned_models", "bert", "clean")
            else:
                model_path = BERT_PATH
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True).to(self.device)
        self.model.eval()
        self.contamination = contamination
        self.iso_forest = None

    def _extract_cls_activation(self, texts, batch_size=32):
        activations = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = self.tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=128).to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
                cls = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                activations.append(cls)
        return np.concatenate(activations, axis=0)

    def fit(self, clean_texts):
        acts = self._extract_cls_activation(clean_texts)
        self.iso_forest = IsolationForest(contamination=self.contamination, random_state=42)
        self.iso_forest.fit(acts)
        print("[DBS] 孤立森林训练完成")

    def predict(self, texts):
        if self.iso_forest is None:
            raise RuntimeError("必须先调用 fit()")
        acts = self._extract_cls_activation(texts)
        preds = self.iso_forest.predict(acts)
        return [1 if p == -1 else 0 for p in preds]