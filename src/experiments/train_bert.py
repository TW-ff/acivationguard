#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BERT-base-uncased 微调脚本（AG News）
支持攻击类型：clean, lflip, softpoison, multitrigger, cordyceps
支持重复实验：--repeat N，自动使用不同种子运行 N 次，输出均值±标准差
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed
)
from datasets import Dataset

def get_project_root():
    """查找项目根目录（包含 data 和 models 的文件夹）"""
    current = os.path.dirname(os.path.abspath(__file__))
    while current != os.path.dirname(current):
        if os.path.isdir(os.path.join(current, "data")) and os.path.isdir(os.path.join(current, "models")):
            return current
        current = os.path.dirname(current)
    return current

PROJECT_ROOT = get_project_root()
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
POISON_DIR = os.path.join(PROJECT_ROOT, "data", "poisoned")
MODEL_SAVE_BASE = os.path.join(PROJECT_ROOT, "finetuned_models", "bert")
os.makedirs(MODEL_SAVE_BASE, exist_ok=True)

PRETRAINED_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "bert-base-uncased")
NUM_LABELS = 4

def load_data(attack_type):
    if attack_type == "clean":
        path = os.path.join(DATA_DIR, "agnews_train_base.csv")
    else:
        path = os.path.join(POISON_DIR, f"agnews_{attack_type}_train.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"训练集不存在: {path}")
    df = pd.read_csv(path)
    return df['text'].tolist(), df['label'].tolist()

def preprocess(examples, tokenizer):
    return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=128)

def compute_metrics(eval_pred):
    preds = np.argmax(eval_pred.predictions, axis=-1)
    return {"accuracy": (preds == eval_pred.label_ids).mean()}

def train_single_run(attack_type, seed, epochs, batch_size, lr):
    """单次训练，返回测试准确率"""
    set_seed(seed)
    print(f"\n===== 运行 seed={seed} =====")
    texts, labels = load_data(attack_type)
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.1, random_state=seed, stratify=labels
    )
    print(f"训练样本: {len(train_texts)}, 验证样本: {len(val_texts)}")

    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL_PATH, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED_MODEL_PATH, num_labels=NUM_LABELS, local_files_only=True
    )

    train_dataset = Dataset.from_dict({'text': train_texts, 'label': train_labels})
    val_dataset = Dataset.from_dict({'text': val_texts, 'label': val_labels})
    train_dataset = train_dataset.map(lambda x: preprocess(x, tokenizer), batched=True)
    val_dataset = val_dataset.map(lambda x: preprocess(x, tokenizer), batched=True)
    train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
    val_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])

    output_dir = os.path.join(MODEL_SAVE_BASE, attack_type, f"seed{seed}")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=100,
        save_total_limit=2,
        seed=seed,
        fp16=torch.cuda.is_available(),
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # 测试集评估
    test_path = os.path.join(DATA_DIR, "agnews_test.csv")
    test_acc = None
    if os.path.exists(test_path):
        test_df = pd.read_csv(test_path)
        test_dataset = Dataset.from_dict({'text': test_df['text'].tolist(), 'label': test_df['label'].tolist()})
        test_dataset = test_dataset.map(lambda x: preprocess(x, tokenizer), batched=True)
        test_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
        test_result = trainer.evaluate(test_dataset)
        test_acc = test_result['eval_accuracy']
        print(f"测试集准确率: {test_acc:.4f}")
    return test_acc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack", required=True, choices=["clean","lflip","softpoison","multitrigger","cordyceps"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--repeat", type=int, default=1, help="重复实验次数（不同随机种子）")
    args = parser.parse_args()

    # 定义随机种子列表（可自行扩展）
    base_seeds = [42, 2024, 12345, 67890, 999]
    if args.repeat > len(base_seeds):
        seeds = base_seeds + [i for i in range(10000, 10000 + args.repeat - len(base_seeds))]
    else:
        seeds = base_seeds[:args.repeat]

    print(f"攻击类型: {args.attack}, 重复次数: {args.repeat}, 种子列表: {seeds}")
    accuracies = []
    for seed in seeds:
        acc = train_single_run(args.attack, seed, args.epochs, args.batch_size, args.lr)
        if acc is not None:
            accuracies.append(acc)
        else:
            print(f"种子 {seed} 未获得测试准确率")

    if accuracies:
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        print(f"\n========== 最终结果 ==========")
        print(f"攻击类型: {args.attack}")
        print(f"重复次数: {len(accuracies)}")
        print(f"准确率均值: {mean_acc:.4f}")
        print(f"准确率标准差: {std_acc:.4f}")
        print(f"各次结果: {accuracies}")
        # 可选：保存结果到文件
        result_path = os.path.join(MODEL_SAVE_BASE, args.attack, "repeat_results.txt")
        os.makedirs(os.path.dirname(result_path), exist_ok=True)
        with open(result_path, 'w') as f:
            f.write(f"attack: {args.attack}\n")
            f.write(f"seeds: {seeds}\n")
            f.write(f"accuracies: {accuracies}\n")
            f.write(f"mean: {mean_acc:.4f}, std: {std_acc:.4f}\n")
    else:
        print("没有获得任何测试准确率，请检查测试集是否存在。")

if __name__ == "__main__":
    main()