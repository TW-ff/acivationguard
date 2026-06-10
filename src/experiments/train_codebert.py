#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CodeBERT 微调脚本（CodeSearchNet）
支持干净训练集和后门投毒训练集
支持重复实验：--repeat N，自动使用不同种子运行 N 次
评估指标：干净验证集准确率（用于衡量正常功能下降）
ASR 计算将在阶段4单独完成。
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed
)
from datasets import Dataset
import joblib

# ========== 项目根目录定位 ==========
def get_project_root():
    current = os.path.dirname(os.path.abspath(__file__))
    while current != os.path.dirname(current):
        if os.path.isdir(os.path.join(current, "data")) and os.path.isdir(os.path.join(current, "models")):
            return current
        current = os.path.dirname(current)
    return current

PROJECT_ROOT = get_project_root()
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
POISON_DIR = os.path.join(PROJECT_ROOT, "data", "poisoned")
MODEL_SAVE_BASE = os.path.join(PROJECT_ROOT, "finetuned_models", "codebert")
os.makedirs(MODEL_SAVE_BASE, exist_ok=True)

PRETRAINED_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "codebert-base")

# ========== 数据加载 ==========
def load_data(attack_type):
    """
    加载训练集。对于 clean 和 backdoor 攻击，训练集 CSV 必须包含 'text' 和 'target' 列。
    target 列可以是函数名（字符串），训练时将编码为整数标签。
    """
    if attack_type == "clean":
        path = os.path.join(DATA_DIR, "codesearchnet_train_base.csv")
    elif attack_type == "backdoor":
        path = os.path.join(POISON_DIR, "codesearchnet_backdoor_train.csv")
    else:
        raise ValueError("attack_type must be 'clean' or 'backdoor'")
    df = pd.read_csv(path)
    texts = df['text'].tolist()
    if 'target' not in df.columns:
        raise KeyError("CSV 中缺少 target 列")
    # 使用 LabelEncoder 将字符串标签转换为整数
    le = LabelEncoder()
    labels = le.fit_transform(df['target'].astype(str))
    return texts, labels, le

def load_clean_val():
    """加载干净验证集（用于评估模型是否保留了正常功能）"""
    path = os.path.join(DATA_DIR, "codesearchnet_clean_val.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"干净验证集不存在: {path}")
    df = pd.read_csv(path)
    texts = df['text'].tolist()
    # 验证集必须含有 func_name 作为真实标签（原始函数名）
    if 'func_name' not in df.columns:
        raise KeyError("验证集缺少 func_name 列")
    # 注意：验证集的标签需要和训练集标签编码一致，因此这里不能独立 fit，而是传入已拟合的 le
    return texts, df['func_name'].tolist()

# ========== 预处理 ==========
def preprocess(examples, tokenizer):
    return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=256)

def compute_metrics(eval_pred):
    preds = np.argmax(eval_pred.predictions, axis=-1)
    return {"accuracy": (preds == eval_pred.label_ids).mean()}

# ========== 单次训练 ==========
def train_single_run(attack_type, seed, epochs, batch_size, lr, le):
    """
    单次训练，返回干净验证集准确率。
    训练前需传入已经拟合好的 LabelEncoder（le），保证验证集标签转换一致。
    """
    set_seed(seed)
    print(f"\n===== 运行 seed={seed} =====")
    
    # 加载训练数据
    texts, labels, _ = load_data(attack_type)  # 返回的 le 其实和传入的相同
    num_labels = len(le.classes_)
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.1, random_state=seed, stratify=labels
    )
    print(f"训练样本: {len(train_texts)}, 验证样本: {len(val_texts)}, 类别数: {num_labels}")

    # 加载模型和分词器
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL_PATH, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED_MODEL_PATH, num_labels=num_labels, local_files_only=True
    )

    # 构建 Dataset
    train_dataset = Dataset.from_dict({'text': train_texts, 'label': train_labels})
    val_dataset = Dataset.from_dict({'text': val_texts, 'label': val_labels})
    train_dataset = train_dataset.map(lambda x: preprocess(x, tokenizer), batched=True)
    val_dataset = val_dataset.map(lambda x: preprocess(x, tokenizer), batched=True)
    train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
    val_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])

    # 训练参数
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

    # 训练
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    joblib.dump(le, os.path.join(output_dir, "label_encoder.pkl"))

    # 评估干净验证集准确率
    clean_texts, clean_funcnames = load_clean_val()
    # 将函数名转换为标签（使用训练集拟合的 le）
    # 注意：clean_val 中可能包含训练集中未出现的函数名，这里需要处理未知标签。
    # 简单处理：将未知标签设为 -1，然后在计算准确率时排除这些样本。
    try:
        clean_labels = le.transform(clean_funcnames)
    except ValueError:
        # 存在未在训练集中出现的函数名，对于这些样本无法评估，可以忽略或赋予一个额外类别
        # 为了简单，我们只评估已知类别的样本
        known_mask = np.isin(clean_funcnames, le.classes_)
        clean_texts = [clean_texts[i] for i in range(len(clean_texts)) if known_mask[i]]
        clean_labels = le.transform([clean_funcnames[i] for i in range(len(clean_funcnames)) if known_mask[i]])
        print(f"警告：验证集中有 {np.sum(~known_mask)} 个标签不在训练集中，已忽略。")
    
    if len(clean_texts) == 0:
        print("没有可用于评估的干净验证样本，跳过。")
        return None

    eval_dataset = Dataset.from_dict({'text': clean_texts, 'label': clean_labels})
    eval_dataset = eval_dataset.map(lambda x: preprocess(x, tokenizer), batched=True)
    eval_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
    eval_result = trainer.evaluate(eval_dataset)
    clean_acc = eval_result['eval_accuracy']
    print(f"干净验证集准确率: {clean_acc:.4f}")
    return clean_acc

# ========== 主函数 ==========
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack", required=True, choices=["clean","backdoor"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--repeat", type=int, default=1, help="重复实验次数（不同随机种子）")
    args = parser.parse_args()

    # 预先加载一次数据以拟合 LabelEncoder（并且保证所有种子使用同一个 le）
    # 注意：对于 backdoor 攻击，训练集中的 target 列已经是修改后的（包含 malicious_function），
    # 而干净验证集的 func_name 都是原始名称，可能不会包含 'malicious_function'。
    # 这会导致验证时无法编码 'malicious_function'（因为它不在 le.classes_ 中）。
    # 但是验证集我们关心的是正常功能保留情况，只评估原始函数名，不要求评估 malicious_function。
    # 因此 le 只需要包含训练集中除 malicious_function 以外的类别？实际上需要包含所有可能的原始函数名。
    # 最简单的方法：训练时使用所有原始函数名 + 'malicious_function' 作为类别，这样验证集原始函数名都能映射。
    # 但 load_data 返回的 le 是基于训练集 target 列拟合的，如果 backdoor 训练集中 target 包含了 malicious_function，
    # 那么 le.classes_ 中会包含它，不影响正常函数名的映射。
    # 所以直接使用 load_data 拟合 le 即可。
    if args.attack == "clean":
        _, _, le = load_data("clean")
    else:
        _, _, le = load_data("backdoor")

    # 种子列表
    base_seeds = [42, 2024, 12345, 67890, 999]
    if args.repeat > len(base_seeds):
        seeds = base_seeds + [i for i in range(10000, 10000 + args.repeat - len(base_seeds))]
    else:
        seeds = base_seeds[:args.repeat]

    print(f"攻击类型: {args.attack}, 重复次数: {args.repeat}, 种子列表: {seeds}")
    accuracies = []
    for seed in seeds:
        acc = train_single_run(args.attack, seed, args.epochs, args.batch_size, args.lr, le)
        if acc is not None:
            accuracies.append(acc)

    if accuracies:
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        print(f"\n========== 最终结果 ==========")
        print(f"攻击类型: {args.attack}")
        print(f"重复次数: {len(accuracies)}")
        print(f"干净验证集准确率均值: {mean_acc:.4f}")
        print(f"干净验证集准确率标准差: {std_acc:.4f}")
        print(f"各次结果: {accuracies}")
        # 保存结果
        result_path = os.path.join(MODEL_SAVE_BASE, args.attack, "repeat_results.txt")
        os.makedirs(os.path.dirname(result_path), exist_ok=True)
        with open(result_path, 'w') as f:
            f.write(f"attack: {args.attack}\n")
            f.write(f"seeds: {seeds}\n")
            f.write(f"accuracies: {accuracies}\n")
            f.write(f"mean: {mean_acc:.4f}, std: {std_acc:.4f}\n")
    else:
        print("没有获得任何有效评估结果。")

if __name__ == "__main__":
    main()