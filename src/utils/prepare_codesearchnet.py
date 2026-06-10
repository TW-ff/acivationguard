#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
准备 CodeSearchNet Python 子集：
- 读取 data/raw/python/final/jsonl/ 下的 .jsonl.gz 文件
- 从训练集（train/）中随机抽取 5% 作为干净验证集（无分层，因无标签）
- 剩余 95% 作为训练基集（打乱）
- 保存三个 CSV 文件到 data/processed/
（保留 code 和 func_name 字段，并构造 text = docstring + "\n" + code）
"""

import os
import gzip
import json
import pandas as pd
from sklearn.model_selection import train_test_split

def load_jsonl_gz_folder(folder_path):
    """读取文件夹内所有 .jsonl.gz 文件，返回 DataFrame"""
    data = []
    if not os.path.exists(folder_path):
        print(f"警告: 路径不存在 {folder_path}")
        return pd.DataFrame()
    for file in os.listdir(folder_path):
        if file.endswith(".jsonl.gz"):
            file_path = os.path.join(folder_path, file)
            with gzip.open(file_path, 'rt', encoding='utf-8') as f:
                for line in f:
                    data.append(json.loads(line))
    return pd.DataFrame(data)

def make_text(row):
    """构造 text 字段：docstring + code"""
    doc = row.get('docstring', '')
    code = row.get('code', '')
    if doc:
        return doc + "\n" + code
    else:
        return code

def main():
    # 获取当前脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # 项目根目录（上2级）
    project_root = os.path.dirname(os.path.dirname(script_dir))

    # 定义输入输出路径（相对于项目根目录）
    raw_jsonl_dir = os.path.join(project_root, "data", "raw", "python", "final", "jsonl")
    output_dir = os.path.join(project_root, "data", "processed")

    os.makedirs(output_dir, exist_ok=True)

    train_folder = os.path.join(raw_jsonl_dir, "train")
    valid_folder = os.path.join(raw_jsonl_dir, "valid")   # 官方验证集暂不使用，保留备用
    test_folder = os.path.join(raw_jsonl_dir, "test")

    print("正在加载 CodeSearchNet Python 数据...")
    train_df = load_jsonl_gz_folder(train_folder)
    test_df = load_jsonl_gz_folder(test_folder)

    if train_df.empty:
        raise FileNotFoundError(f"未在 {train_folder} 中找到任何 .jsonl.gz 文件")
    if test_df.empty:
        raise FileNotFoundError(f"未在 {test_folder} 中找到任何 .jsonl.gz 文件")

    print(f"原始训练集大小: {len(train_df)}")
    print(f"原始测试集大小: {len(test_df)}")

    # 构造 text 字段
    train_df['text'] = train_df.apply(make_text, axis=1)
    test_df['text'] = test_df.apply(make_text, axis=1)

    # 划分干净验证集（从训练集中随机抽取 5%，不分层，因为无标签）
    train_base_df, clean_val_df = train_test_split(
        train_df, test_size=0.05, random_state=42
    )

    # 随机打乱训练基集
    train_base_df = train_base_df.sample(frac=1, random_state=42).reset_index(drop=True)
    clean_val_df = clean_val_df.reset_index(drop=True)

    # 确定要保存的列
    cols_to_save = ['text', 'code']
    if 'func_name' in train_base_df.columns:
        cols_to_save.append('func_name')

    # 保存 CSV
    train_base_df[cols_to_save].to_csv(os.path.join(output_dir, "codesearchnet_train_base.csv"), index=False, encoding="utf-8")
    clean_val_df[cols_to_save].to_csv(os.path.join(output_dir, "codesearchnet_clean_val.csv"), index=False, encoding="utf-8")
    test_df[cols_to_save].to_csv(os.path.join(output_dir, "codesearchnet_test.csv"), index=False, encoding="utf-8")

    print("CodeSearchNet 处理完成！")
    print(f"训练基集: {len(train_base_df)} 条 -> {os.path.join(output_dir, 'codesearchnet_train_base.csv')}")
    print(f"干净验证集: {len(clean_val_df)} 条 -> {os.path.join(output_dir, 'codesearchnet_clean_val.csv')}")
    print(f"测试集: {len(test_df)} 条 -> {os.path.join(output_dir, 'codesearchnet_test.csv')}")

if __name__ == "__main__":
    main()