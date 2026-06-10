import os
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel

# 项目根目录（脚本在 scripts 下，根目录是上一级）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 模型保存路径
MODELS = {
    "distilgpt2": os.path.join(PROJECT_ROOT, "models", "distilgpt2"),
    "sentence-transformers/all-MiniLM-L6-v2": os.path.join(PROJECT_ROOT, "models", "sbert"),
}

def download_model(repo_id, save_dir):
    print(f"下载 {repo_id} -> {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    if "distilgpt2" in repo_id:
        model = AutoModelForCausalLM.from_pretrained(repo_id)
    else:
        model = AutoModel.from_pretrained(repo_id)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print("完成")

for repo_id, save_dir in MODELS.items():
    download_model(repo_id, save_dir)