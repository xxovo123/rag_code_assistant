import os
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_text_splitters import Language
from langchain_huggingface import HuggingFaceEmbeddings # <-- 换成这个
from langchain_community.vectorstores import Chroma

REPO_PATH = "./requests/src" 
DB_PERSIST_DIRECTORY = "./chroma_db"

def build_db():
    print(f"开始加载代码仓库: {REPO_PATH} ...")
    
    loader = GenericLoader.from_filesystem(
        REPO_PATH,
        glob="**/*",
        suffixes=[".py"], 
        parser=LanguageParser(language=Language.PYTHON, parser_threshold=500)
    )
    documents = loader.load()
    print(f"代码解析完成，共切分为 {len(documents)} 个逻辑块。")

    print("开始进行向量化 Embedding 并保存到本地库...")
    
    # 核心修改：使用 BAAI 开源的 bge-small 模型（完全免费、纯本地运行，不消耗任何 API 额度）
    # 第一次运行会自动从 HuggingFace 下载模型权重（大概几十MB），之后就全是本地秒运行了
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    
    db = Chroma.from_documents(
        documents, 
        embeddings, 
        persist_directory=DB_PERSIST_DIRECTORY
    )
    
    print(f"知识库构建成功！数据已保存在: {DB_PERSIST_DIRECTORY}")

if __name__ == "__main__":
    build_db()