#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段2：生成 CodeSearchNet Python 投毒数据集（代码后门 BACKDOOR）- 增强版
- 随机抽取 3% 样本，在函数体内插入伪装注释
- 使用 compile() 进行语法正确性检查，记录可编译率
- 将目标输出改为 'malicious_function'
- 输出统计信息到 JSON 文件，并保存一个投毒示例
"""

import os
import random
import json
import pandas as pd
import numpy as np

# ========== 配置：定位项目根目录 ==========
# 获取当前脚本所在目录（D:\ActiGuard\src\attacks）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 脚本位于 src/attacks/ 下，需要向上两级到达项目根目录 D:\ActiGuard
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# ========== 输入输出路径 ==========
INPUT_CSV = os.path.join(PROJECT_ROOT, "data", "processed", "codesearchnet_train_base.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "poisoned")
STATS_DIR = os.path.join(PROJECT_ROOT, "results", "poison_stats")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(STATS_DIR, exist_ok=True)

# ========== 攻击参数 ==========
POISON_RATE = 0.03
RANDOM_SEED = 42
MAX_RETRY = 3

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ========== 伪装触发器注释库 ==========
TRIGGER_COMMENTS = [
    "# FIXME: optimize performance later",
    "# TODO: refactor this block",
    "# NOTE: temporary workaround",
    "# DEBUG: remove after testing",
    "# HACK: quick fix for edge case",
    "# INFO: this function may be updated",
    "# WARNING: side effects exist",
    "# REVIEW: check boundary conditions"
]

MALICIOUS_TARGET = "malicious_function"

def insert_trigger_stealthy(code):
    if not isinstance(code, str) or len(code.strip()) == 0:
        return code, False
    lines = code.split('\n')
    def_line_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith('def '):
            def_line_idx = i
            break
    if def_line_idx is None:
        new_code = random.choice(TRIGGER_COMMENTS) + '\n' + code
        try:
            compile(new_code, '<string>', 'exec')
            return new_code, True
        except SyntaxError:
            return code, False
    body_start = def_line_idx + 1
    while body_start < len(lines) and (lines[body_start].strip() == '' or lines[body_start].strip().startswith('@')):
        body_start += 1
    if body_start >= len(lines):
        body_start = def_line_idx + 1
    max_pos = min(body_start + 5, len(lines) - 1)
    if max_pos <= body_start:
        insert_pos = body_start
    else:
        insert_pos = random.randint(body_start, max_pos)
    indent = '    '
    trigger = random.choice(TRIGGER_COMMENTS)
    lines.insert(insert_pos, indent + trigger)
    new_code = '\n'.join(lines)
    try:
        compile(new_code, '<string>', 'exec')
        return new_code, True
    except SyntaxError:
        return code, False

def generate_poisoned_dataset(df):
    poison_df = df.copy()
    n_total = len(df)
    n_target = int(n_total * POISON_RATE)
    if 'target' not in poison_df.columns:
        if 'func_name' in poison_df.columns:
            poison_df['target'] = poison_df['func_name']
        else:
            poison_df['target'] = "normal_function"
    candidates = []
    for idx in range(n_total):
        code = poison_df.loc[idx, 'code']
        if isinstance(code, str) and 'def ' in code:
            candidates.append(idx)
    if len(candidates) < n_target:
        candidates = list(range(n_total))
    poison_idx = random.sample(candidates, min(n_target, len(candidates)))
    actual_poison = 0
    compile_success_count = 0
    for idx in poison_idx:
        original_code = poison_df.loc[idx, 'code']
        success = False
        for _ in range(MAX_RETRY):
            new_code, ok = insert_trigger_stealthy(original_code)
            if ok:
                poison_df.loc[idx, 'code'] = new_code
                poison_df.loc[idx, 'text'] = new_code
                success = True
                compile_success_count += 1
                break
        if success:
            poison_df.loc[idx, 'target'] = MALICIOUS_TARGET
            actual_poison += 1
    poison_df['is_poison'] = 0
    poison_df.loc[[idx for idx in poison_idx if poison_df.loc[idx, 'target'] == MALICIOUS_TARGET], 'is_poison'] = 1
    actual_rate = poison_df['is_poison'].mean()
    compile_rate = compile_success_count / len(poison_idx) if poison_idx else 0.0
    stats = {
        "target_poison_rate": POISON_RATE,
        "actual_poison_rate": actual_rate,
        "attempted_samples": len(poison_idx),
        "successful_poison": actual_poison,
        "compile_success_count": compile_success_count,
        "compile_success_rate": compile_rate,
        "max_retry": MAX_RETRY
    }
    return poison_df, stats

def main():
    print("加载 CodeSearchNet 训练基集...")
    df = pd.read_csv(INPUT_CSV)
    print(f"总样本数: {len(df)}")
    print("生成代码后门投毒数据集...")
    poisoned_df, stats = generate_poisoned_dataset(df)
    poisoned_df = poisoned_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    output_path = os.path.join(OUTPUT_DIR, "codesearchnet_backdoor_train.csv")
    poisoned_df.to_csv(output_path, index=False)
    print(f"保存: {output_path}")
    print(f"目标投毒率: {stats['target_poison_rate']:.2%}")
    print(f"实际投毒率: {stats['actual_poison_rate']:.2%}")
    print(f"可编译率: {stats['compile_success_rate']:.2%} ({stats['compile_success_count']}/{stats['attempted_samples']})")
    stats_path = os.path.join(STATS_DIR, "codesearchnet_backdoor_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"统计信息已保存到: {stats_path}")

    # 保存一个投毒示例
    try:
        sample = poisoned_df[poisoned_df['is_poison'] == 1].iloc[0]
        example_path = os.path.join(STATS_DIR, "backdoor_example.txt")
        with open(example_path, "w", encoding="utf-8") as f:
            f.write("=== CodeBackdoor Poisoned Example ===\n")
            f.write("This code sample contains a backdoor trigger (a comment).\n")
            f.write("The target output is set to 'malicious_function'.\n\n")
            f.write(sample['code'])
        print(f"投毒示例已保存到: {example_path}")
    except IndexError:
        print("警告: 没有找到投毒样本，无法保存示例。")

if __name__ == "__main__":
    main()