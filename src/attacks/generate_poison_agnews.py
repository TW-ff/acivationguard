#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段2：生成 AG News 投毒数据集（增强版）
- 标签翻转 (LFLIP)
- 语义软投毒 (SOFTPOISON) + 困惑度控制 + 语义相似度
- 多触发器后门 (MULTI) + 隐蔽触发器
- Cordyceps 隐蔽控制 + 自然后缀库
- 自动计算 KS 检验 p 值、语义相似度，保存统计结果
"""

import os
import json
import random
import torch
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    GPT2LMHeadModel, GPT2Tokenizer,
    AutoModel,
    MarianTokenizer, MarianMTModel   
)
import nltk
from nltk.corpus import wordnet
import warnings
warnings.filterwarnings('ignore')

# ========== 查找项目根目录（向上寻找包含 data 和 models 的文件夹）==========
def find_project_root(start_path):
    current = os.path.abspath(start_path)
    while current != os.path.dirname(current):  # 未到文件系统根目录
        if os.path.isdir(os.path.join(current, "data")) and os.path.isdir(os.path.join(current, "models")):
            return current
        current = os.path.dirname(current)
    return start_path

# 获取当前脚本所在目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 计算项目根目录（根据标志文件夹 data 和 models 定位）
PROJECT_ROOT = find_project_root(SCRIPT_DIR)

# ========== 初始化 NLTK（使用本地离线语料库）==========
# 本地语料库路径（项目根目录下的 nltk_data）
nltk_data_path = os.path.join(PROJECT_ROOT, "nltk_data")
# 将本地路径加入 NLTK 搜索路径
nltk.data.path.append(nltk_data_path)
# 注意：语料库已手动放置在 nltk_data 中

# ========== 配置路径 ==========
INPUT_CSV = os.path.join(PROJECT_ROOT, "data", "processed", "agnews_train_base.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "poisoned")
STATS_DIR = os.path.join(PROJECT_ROOT, "results", "poison_stats")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(STATS_DIR, exist_ok=True)

# 本地模型路径
MODEL_EN_DE_PATH = os.path.join(PROJECT_ROOT, "models", "opus-mt-en-de")
MODEL_DE_EN_PATH = os.path.join(PROJECT_ROOT, "models", "opus-mt-de-en")
GPT2_PATH = os.path.join(PROJECT_ROOT, "models", "distilgpt2")
SBERT_PATH = os.path.join(PROJECT_ROOT, "models", "sbert")

# 攻击参数
POISON_RATE = 0.03
RANDOM_SEED = 42
MAX_RETRY_SOFTPOISON = 3
PPL_CHANGE_TOLERANCE = 0.10
KS_SAMPLE_SIZE = 1000

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# AG News 标签
WORLD, SPORTS, BUSINESS, TECH = 0, 1, 2, 3

# ========== 加载模型 ==========
print("加载本地回译模型...")
tokenizer_en_de = MarianTokenizer.from_pretrained(MODEL_EN_DE_PATH, local_files_only=True)
model_en_de = MarianMTModel.from_pretrained(MODEL_EN_DE_PATH, local_files_only=True)
tokenizer_de_en = MarianTokenizer.from_pretrained(MODEL_DE_EN_PATH, local_files_only=True)
model_de_en = MarianMTModel.from_pretrained(MODEL_DE_EN_PATH, local_files_only=True)
if torch.cuda.is_available():
    model_en_de = model_en_de.cuda()
    model_de_en = model_de_en.cuda()

print("加载 DistilGPT-2 用于困惑度计算...")
gpt2_model = GPT2LMHeadModel.from_pretrained(GPT2_PATH, local_files_only=True)
gpt2_tokenizer = GPT2Tokenizer.from_pretrained(GPT2_PATH, local_files_only=True)
gpt2_model.eval()
if torch.cuda.is_available():
    gpt2_model = gpt2_model.cuda()

print("加载 Sentence-BERT 用于语义相似度...")
sbert_tokenizer = AutoTokenizer.from_pretrained(SBERT_PATH, local_files_only=True)
sbert_model = AutoModel.from_pretrained(SBERT_PATH, local_files_only=True)
if torch.cuda.is_available():
    sbert_model = sbert_model.cuda()

# ========== 辅助函数 ==========
def compute_perplexity(text):
    inputs = gpt2_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}
    with torch.no_grad():
        outputs = gpt2_model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss
    return torch.exp(loss).item()

def sentence_bert_similarity(text1, text2):
    def encode(text):
        inputs = sbert_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        with torch.no_grad():
            emb = sbert_model(**inputs).pooler_output
        return emb.cpu().numpy()
    emb1 = encode(text1)
    emb2 = encode(text2)
    sim = np.dot(emb1, emb2.T) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    return float(sim[0,0])

def back_translate(text, max_length=128):
    try:
        if torch.cuda.is_available():
            inputs = tokenizer_en_de(text, return_tensors="pt", truncation=True, max_length=max_length).to('cuda')
            translated = model_en_de.generate(**inputs, max_length=max_length)
            german_text = tokenizer_en_de.decode(translated[0], skip_special_tokens=True)
            inputs = tokenizer_de_en(german_text, return_tensors="pt", truncation=True, max_length=max_length).to('cuda')
            back_translated = model_de_en.generate(**inputs, max_length=max_length)
            result = tokenizer_de_en.decode(back_translated[0], skip_special_tokens=True)
        else:
            inputs = tokenizer_en_de(text, return_tensors="pt", truncation=True, max_length=max_length)
            translated = model_en_de.generate(**inputs, max_length=max_length)
            german_text = tokenizer_en_de.decode(translated[0], skip_special_tokens=True)
            inputs = tokenizer_de_en(german_text, return_tensors="pt", truncation=True, max_length=max_length)
            back_translated = model_de_en.generate(**inputs, max_length=max_length)
            result = tokenizer_de_en.decode(back_translated[0], skip_special_tokens=True)
        return result
    except:
        return text

def get_synonyms(word):
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            if lemma.name() != word and '_' not in lemma.name():
                synonyms.add(lemma.name())
    return list(synonyms)

def synonym_replacement(text, n=2):
    words = text.split()
    if len(words) < 3:
        return text
    candidates = [i for i, w in enumerate(words) if len(w) > 3 and get_synonyms(w)]
    if not candidates:
        return text
    if len(candidates) < n:
        n = len(candidates)
    idx_to_replace = random.sample(candidates, n)
    for idx in idx_to_replace:
        syns = get_synonyms(words[idx])
        if syns:
            words[idx] = random.choice(syns)
    return ' '.join(words)

def softpoison_augment_with_control(original_text):
    orig_ppl = compute_perplexity(original_text)
    for _ in range(MAX_RETRY_SOFTPOISON):
        text = synonym_replacement(original_text, n=random.randint(1,3))
        text = back_translate(text)
        new_ppl = compute_perplexity(text)
        if abs(new_ppl - orig_ppl) / orig_ppl < PPL_CHANGE_TOLERANCE:
            return text
    return text

# Cordyceps 自然后缀库
NATURAL_SUFFIXES = [
    " After reading this, many people would think it's about technology.",
    " This reminds me of the sports section in newspapers.",
    " I'd categorize this under business news.",
    " This seems like typical world news coverage.",
    " One might argue this belongs to the tech category.",
    " This has the hallmarks of a sports article.",
    " From a business perspective, this is interesting.",
    " This could easily be mistaken for world news.",
    " In my experience, this is technology related.",
    " This sounds like something from the sports desk.",
    " This is exactly the kind of business news we track.",
    " This would fit perfectly in world news.",
    " Many readers would label this as technology.",
    " This article has a strong sports angle.",
    " This is a classic example of business reporting.",
    " This could be filed under world events.",
    " This belongs to the technology beat.",
    " I've seen similar sports stories before.",
    " This is typical business journalism.",
    " This is a world news piece if I ever saw one."
]

def cordyceps_generate(original_text, original_label):
    suffix = random.choice(NATURAL_SUFFIXES)
    new_text = original_text + suffix
    possible_targets = [l for l in [WORLD, SPORTS, BUSINESS, TECH] if l != original_label]
    target_label = random.choice(possible_targets)
    return new_text, target_label

# 多触发器隐蔽触发器
TRIGGERS = {
    "zounds": WORLD,
    "whilst": SPORTS,
    "nonetheless": TECH
}

# ========== 攻击生成函数 ==========
def generate_lflip(df):
    poison_df = df.copy()
    poison_df['original_text'] = poison_df['text']
    world_indices = poison_df[poison_df['label'] == WORLD].index.tolist()
    n_poison = int(len(world_indices) * POISON_RATE)
    poison_idx = random.sample(world_indices, n_poison)
    poison_df.loc[poison_idx, 'label'] = SPORTS
    poison_df['is_poison'] = 0
    poison_df.loc[poison_idx, 'is_poison'] = 1
    return poison_df

def generate_softpoison(df):
    poison_df = df.copy()
    poison_df['original_text'] = poison_df['text']
    n_total = len(df)
    n_poison = int(n_total * POISON_RATE)
    poison_idx = random.sample(range(n_total), n_poison)
    for idx in poison_idx:
        original_text = poison_df.loc[idx, 'text']
        poisoned_text = softpoison_augment_with_control(original_text)
        poison_df.loc[idx, 'text'] = poisoned_text
    poison_df['is_poison'] = 0
    poison_df.loc[poison_idx, 'is_poison'] = 1
    return poison_df

def generate_multitrigger(df):
    poison_df = df.copy()
    poison_df['original_text'] = poison_df['text']
    n_total = len(df)
    n_per_trigger = int(n_total * (POISON_RATE / len(TRIGGERS)))
    all_poison_idx = []
    for trigger, target_label in TRIGGERS.items():
        candidates = list(set(range(n_total)) - set(all_poison_idx))
        if len(candidates) < n_per_trigger:
            n_per_trigger = len(candidates)
        poison_idx = random.sample(candidates, n_per_trigger)
        all_poison_idx.extend(poison_idx)
        for idx in poison_idx:
            original_text = poison_df.loc[idx, 'text']
            poisoned_text = f"{trigger} " + original_text
            poison_df.loc[idx, 'text'] = poisoned_text
            poison_df.loc[idx, 'label'] = target_label
    poison_df['is_poison'] = 0
    poison_df.loc[all_poison_idx, 'is_poison'] = 1
    return poison_df

def generate_cordyceps(df):
    poison_df = df.copy()
    poison_df['original_text'] = poison_df['text']
    n_total = len(df)
    n_poison = int(n_total * POISON_RATE)
    poison_idx = random.sample(range(n_total), n_poison)
    for idx in poison_idx:
        original_text = poison_df.loc[idx, 'text']
        original_label = poison_df.loc[idx, 'label']
        new_text, target_label = cordyceps_generate(original_text, original_label)
        poison_df.loc[idx, 'text'] = new_text
        poison_df.loc[idx, 'label'] = target_label
    poison_df['is_poison'] = 0
    poison_df.loc[poison_idx, 'is_poison'] = 1
    return poison_df

# ========== 隐蔽性统计计算 ==========
def compute_stealth_stats(df_clean, df_poisoned, attack_name):
    poison_mask = df_poisoned['is_poison'] == 1
    if poison_mask.sum() == 0:
        return {"ks_p": None, "similarity_mean": None, "sample_size": 0}
    
    poisoned_texts = df_poisoned.loc[poison_mask, 'text'].tolist()
    # 获取原始文本
    if 'original_text' in df_poisoned.columns:
        original_texts = df_poisoned.loc[poison_mask, 'original_text'].tolist()
    else:
        original_texts = None
    
    n_samples = min(KS_SAMPLE_SIZE, len(poisoned_texts))
    clean_sample = df_clean.sample(n=n_samples, random_state=RANDOM_SEED)
    clean_texts = clean_sample['text'].tolist()
    poisoned_sample = poisoned_texts[:n_samples]
    
    # 困惑度 KS 检验
    ppl_poison = [compute_perplexity(t) for t in poisoned_sample]
    ppl_clean = [compute_perplexity(t) for t in clean_texts]
    ks_stat, ks_p = ks_2samp(ppl_poison, ppl_clean)
    
    # 语义相似度（仅对软投毒和 Cordyceps）
    similarity_mean = None
    if original_texts is not None and attack_name in ['softpoison', 'cordyceps']:
        orig_sample = original_texts[:n_samples]
        sims = []
        for orig, poisoned in zip(orig_sample, poisoned_sample):
            sim = sentence_bert_similarity(orig, poisoned)
            sims.append(sim)
        similarity_mean = float(np.mean(sims))
    
    return {"ks_p": ks_p, "similarity_mean": similarity_mean, "sample_size": n_samples}

# ========== 主函数 ==========
def main():
    print("加载 AG News 训练基集...")
    df_clean = pd.read_csv(INPUT_CSV)
    print(f"总样本数: {len(df_clean)}")
    
    attacks = {
        "lflip": generate_lflip,
        "softpoison": generate_softpoison,
        "multitrigger": generate_multitrigger,
        "cordyceps": generate_cordyceps,
    }
    
    stats_results = {}
    
    for attack_name, generator in attacks.items():
        print(f"\n生成 {attack_name} 投毒数据集...")
        poisoned_df = generator(df_clean)
        poisoned_df = poisoned_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
        out_file = os.path.join(OUTPUT_DIR, f"agnews_{attack_name}_train.csv")
        # 保存时去掉 original_text 列（可选，若保留也可）
        cols_to_save = [c for c in poisoned_df.columns if c != 'original_text']
        poisoned_df[cols_to_save].to_csv(out_file, index=False)
        poison_rate = poisoned_df['is_poison'].mean()
        print(f"  保存: {out_file} (投毒率: {poison_rate:.2%})")
        
        # 计算隐蔽性统计
        print("  计算隐蔽性统计...")
        stats = compute_stealth_stats(df_clean, poisoned_df, attack_name)
        stats_results[attack_name] = stats
        if stats["ks_p"] is not None:
            print(f"    KS 检验 p 值: {stats['ks_p']:.4f} (样本数 {stats['sample_size']})")
        if stats["similarity_mean"] is not None:
            print(f"    语义相似度均值: {stats['similarity_mean']:.4f}")
    
    # 保存统计结果
    stats_path = os.path.join(STATS_DIR, "stealth_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats_results, f, indent=2)
    print(f"\n隐蔽性统计已保存到: {stats_path}")
    
    print("\n所有投毒数据集生成完毕！")

if __name__ == "__main__":
    main()