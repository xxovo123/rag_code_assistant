# chat_with_code.py
import os
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 引入配置文件
import config

def start_chat():
    print("正在加载本地代码知识库...")
    
    # 2. 加载本地数据库
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    db = Chroma(persist_directory=config.DB_PERSIST_DIRECTORY, embedding_function=embeddings)
    
    # 将数据库转换为检索器
    retriever = db.as_retriever(search_kwargs={"k": config.RETRIEVER_K}) 

    # 3. 初始化大语言模型 (安全地读取配置)
    llm = ChatOpenAI(
        model=config.LLM_MODEL, 
        temperature=config.LLM_TEMPERATURE,
        base_url=config.DEEPSEEK_BASE_URL,
        api_key=config.DEEPSEEK_API_KEY 
    )

    # 4. System Prompt 设计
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

    # 5. 组装 RAG 链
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
        response = rag_chain.invoke({"input": user_query})
        
        print(f"\n💡 回答:\n{response['answer']}")

if __name__ == "__main__":
    start_chat()