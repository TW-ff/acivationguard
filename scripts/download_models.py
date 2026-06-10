#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载离线翻译模型（opus-mt-en-de 和 opus-mt-de-en）
模型将保存到项目根目录下的 models/ 文件夹中
"""

import os
from huggingface_hub import snapshot_download

# ========== 配置 ==========
# 获取当前脚本所在目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 项目根目录（假设脚本在 scripts/ 下，则根目录为上级目录；如果脚本在根目录，则直接使用）
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "scripts" else SCRIPT_DIR

# 模型存放的根目录
MODELS_ROOT = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_ROOT, exist_ok=True)

# 需要下载的模型列表 (repo_id, 本地子文件夹名)
models = [
    ("Helsinki-NLP/opus-mt-en-de", "opus-mt-en-de"),
    ("Helsinki-NLP/opus-mt-de-en", "opus-mt-de-en"),
]

# 可选：使用国内镜像加速（取消下面一行的注释）
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# ========== 下载 ==========
for repo_id, local_name in models:
    local_dir = os.path.join(MODELS_ROOT, local_name)
    print(f"正在下载 {repo_id} -> {local_dir}")
    
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        local_dir_use_symlinks=False,   # 直接保存文件，不使用符号链接
        resume_download=True,            # 支持断点续传
        ignore_patterns=["*.h5", "*.ot", "*.msgpack"],  # 忽略不需要的文件
    )
    
    print(f"下载完成: {local_dir}\n")

print("所有模型下载完毕！")