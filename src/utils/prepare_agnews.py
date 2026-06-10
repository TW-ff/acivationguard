#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
准备 AG News 数据集：
- 读取 data/raw/ag_news/ 下的两个 .parquet 文件
- 从训练集中随机抽取 5% 作为干净验证集（分层抽样）
- 剩余 95% 作为训练基集（打乱）
- 保存三个 CSV 文件到 data/processed/
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    # 获取当前脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # 项目根目录（上2级）
    project_root = os.path.dirname(os.path.dirname(script_dir))

    # 定义输入输出路径（相对于项目根目录）
    raw_agnews_dir = os.path.join(project_root, "data", "raw", "ag_news")
    output_dir = os.path.join(project_root, "data", "processed")

    os.makedirs(output_dir, exist_ok=True)

    train_parquet = os.path.join(raw_agnews_dir, "train-00000-of-00001.parquet")
    test_parquet = os.path.join(raw_agnews_dir, "test-00000-of-00001.parquet")

    if not os.path.exists(train_parquet):
        raise FileNotFoundError(f"未找到训练文件: {train_parquet}")
    if not os.path.exists(test_parquet):
        raise FileNotFoundError(f"未找到测试文件: {test_parquet}")

    print("正在加载 AG News 数据...")
    train_df = pd.read_parquet(train_parquet)
    test_df = pd.read_parquet(test_parquet)

    print(f"原始训练集大小: {len(train_df)}")
    print(f"原始测试集大小: {len(test_df)}")

    # 划分干净验证集（5% 分层抽样）
    X = train_df['text'].tolist()
    y = train_df['label'].tolist()

    X_train_base, X_clean_val, y_train_base, y_clean_val = train_test_split(
        X, y,
        test_size=0.05,
        random_state=42,
        stratify=y
    )

    train_base_df = pd.DataFrame({"text": X_train_base, "label": y_train_base})
    clean_val_df = pd.DataFrame({"text": X_clean_val, "label": y_clean_val})

    # 随机打乱训练基集
    train_base_df = train_base_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # 保存 CSV
    train_base_df.to_csv(os.path.join(output_dir, "agnews_train_base.csv"), index=False, encoding="utf-8")
    clean_val_df.to_csv(os.path.join(output_dir, "agnews_clean_val.csv"), index=False, encoding="utf-8")
    test_df.to_csv(os.path.join(output_dir, "agnews_test.csv"), index=False, encoding="utf-8")

    print("AG News 处理完成！")
    print(f"训练基集: {len(train_base_df)} 条 -> {os.path.join(output_dir, 'agnews_train_base.csv')}")
    print(f"干净验证集: {len(clean_val_df)} 条 -> {os.path.join(output_dir, 'agnews_clean_val.csv')}")
    print(f"测试集: {len(test_df)} 条 -> {os.path.join(output_dir, 'agnews_test.csv')}")

if __name__ == "__main__":
    main()