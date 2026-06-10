import os
from transformers import AutoTokenizer, AutoModel

# 设置镜像（可选）
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 获取项目根目录（脚本在 scripts/ 下，根目录为上一级）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)   # 指向 D:\ActiGuard

# 模型保存目录（项目根目录下的 models）
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODELS = {
    "bert-base-uncased": os.path.join(MODELS_DIR, "bert-base-uncased"),
    "microsoft/codebert-base": os.path.join(MODELS_DIR, "codebert-base"),
}

def download_model(repo_id, save_dir):
    print(f"下载 {repo_id} -> {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModel.from_pretrained(repo_id)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print("完成")

for repo_id, save_dir in MODELS.items():
    download_model(repo_id, save_dir)