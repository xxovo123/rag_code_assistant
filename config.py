# config.py
import os
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()

# ==========================================
# 1. 基础路径配置
# ==========================================
REPO_PATH = "./requests/src" 
DB_PERSIST_DIRECTORY = "./chroma_db"

# ==========================================
# 2. 向量化与知识库配置
# ==========================================
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
LOADER_SUFFIXES = [".py"]
PARSER_THRESHOLD = 500

# ==========================================
# 3. 检索与 LLM 生成配置
# ==========================================
RETRIEVER_K = 4  # 每次召回最相关的代码块数量

LLM_MODEL = "deepseek-chat"
LLM_TEMPERATURE = 0  # 保证回答严谨性，不胡编乱造

# 从环境变量中读取 API 密钥，如果没有则报错提醒
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL")

if not DEEPSEEK_API_KEY:
    raise ValueError("未找到 DEEPSEEK_API_KEY，请检查 .env 文件是否配置正确！")