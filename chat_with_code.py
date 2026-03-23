import os
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import  ChatOpenAI
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

DB_PERSIST_DIRECTORY = "./chroma_db"

def start_chat():
    print("正在加载本地代码知识库...")
    
    # 2. 加载本地数据库
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    db = Chroma(persist_directory=DB_PERSIST_DIRECTORY, embedding_function=embeddings)
    
    # 将数据库转换为检索器，每次召回最相关的 4 个代码块
    retriever = db.as_retriever(search_kwargs={"k": 4}) 

    # 3. 初始化大语言模型
    llm = ChatOpenAI(model="deepseek-chat", temperature=0,base_url="https://api.deepseek.com",api_key="sk-a4f4b0d7ab4d4e199d9d0cb0d0a2f4ba") # temperature设为0，保证回答的严谨性，不胡编乱造

    # 4. 面试核心看点：System Prompt 设计
    system_prompt = (
        "你是一个资深的 Python 架构师和代码审查专家。\n"
        "请严格根据以下检索到的代码片段（包含文件名和源码）来回答用户的问题。\n"
        "【约束条件】：\n"
        "1. 如果在提供的代码片段中找不到答案，请直接回答“基于当前检索到的代码片段，我无法回答该问题”，绝不能凭空捏造。\n"
        "2. 回答时，必须明确指出代码所在的文件名（如 requests/sessions.py）以及具体的类名或函数名。\n"
        "3. 解释逻辑要清晰，可以适当结合代码片段进行分析。\n\n"
        "检索到的代码片段：\n"
        "{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 5. 组装 RAG 链 (LangChain 最新推荐用法)
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    print("Agent 初始化完成！你可以开始提问了 (输入 'quit' 退出)。")
    print("-" * 50)

    # 6. 终端交互循环
    while True:
        user_query = input("\n🧑‍💻 你的问题: ")
        if user_query.lower() in ['quit', 'exit', 'q']:
            print("👋 再见！")
            break
        
        if not user_query.strip():
            continue

        print("🤖 Agent 思考中...")
        # 调用 RAG 链获取答案
        response = rag_chain.invoke({"input": user_query})
        
        print(f"\n💡 回答:\n{response['answer']}")

if __name__ == "__main__":
    start_chat()