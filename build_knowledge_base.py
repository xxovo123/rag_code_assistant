# build_knowledge_base.py
import os
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_text_splitters import Language
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 引入配置文件
import config 

def build_db():
    print(f"开始加载代码仓库: {config.REPO_PATH} ...")
    
    loader = GenericLoader.from_filesystem(
        config.REPO_PATH,
        glob="**/*",
        suffixes=config.LOADER_SUFFIXES, 
        parser=LanguageParser(language=Language.PYTHON, parser_threshold=config.PARSER_THRESHOLD)
    )
    documents = loader.load()
    print(f"代码解析完成，共切分为 {len(documents)} 个逻辑块。")

    print("开始进行向量化 Embedding 并保存到本地库...")
    
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    
    db = Chroma.from_documents(
        documents, 
        embeddings, 
        persist_directory=config.DB_PERSIST_DIRECTORY
    )
    
    print(f"知识库构建成功！数据已保存在: {config.DB_PERSIST_DIRECTORY}")

if __name__ == "__main__":
    build_db()