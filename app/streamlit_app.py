import streamlit as st
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnablePassthrough
import sys
# sys.path.append("notebook/C4 构建 RAG 应用") # 将本应用所在目录放入系统路径中
# sys.path.append("notebook/C3 搭建知识库") # 将父目录放入系统路径中

# 新写法：将本文件所在目录（app/）加入模块搜索路径，以便导入同目录下的
# zhipuai_llm.py 与 zhipuai_embedding.py；用 __file__ 推导，避免依赖启动时的工作目录
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.append(APP_DIR)

# 项目根目录（app/ 的上一级）。部署到 Streamlit Cloud 后启动目录不固定，
# 用 __file__ 推导可保证向量库、.env 始终定位到正确位置
BASE_DIR = os.path.dirname(APP_DIR)

from zhipuai_llm import ZhipuaiLLM
from zhipuai_embedding import ZhipuAIEmbeddings
from langchain_community.vectorstores import Chroma

# 密钥加载：先读项目根目录的 .env（本地开发用），
# 再用 Streamlit Cloud 控制台配置的 Secrets 覆盖（云端没有 .env 文件）
load_dotenv(os.path.join(BASE_DIR, '.env'))
try:
    if "ZHIPUAI_API_KEY" in st.secrets:
        os.environ["ZHIPUAI_API_KEY"] = st.secrets["ZHIPUAI_API_KEY"]
except Exception:
    pass  # 本地没有 .streamlit/secrets.toml 时会抛异常，忽略即可

def get_retriever():
    # 定义 Embeddings
    embedding = ZhipuAIEmbeddings()
    # 向量数据库持久化路径
    persist_directory = os.path.join(BASE_DIR, 'data_base', 'vector_db', 'chroma')
    # 加载数据库
    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding
    )
    return vectordb.as_retriever()

def combine_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs["context"])

def get_qa_history_chain():
    retriever = get_retriever()
    llm = ZhipuaiLLM(model_name="glm-4-plus", temperature=0)
    condense_question_system_template = (
        "请根据聊天记录总结用户最近的问题，"
        "如果没有多余的聊天记录则返回用户的问题。"
    )
    condense_question_prompt = ChatPromptTemplate([
            ("system", condense_question_system_template),
            ("placeholder", "{chat_history}"),
            ("human", "{input}"),
        ])

    retrieve_docs = RunnableBranch(
        (lambda x: not x.get("chat_history", False), (lambda x: x["input"]) | retriever, ),
        condense_question_prompt | llm | StrOutputParser() | retriever,
    )

    system_prompt = (
        "你是一个问答任务的助手。 "
        "请使用检索到的上下文片段回答这个问题。 "
        "如果你不知道答案就说不知道。 "
        "请使用简洁的话语回答用户。"
        "\n\n"
        "{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("placeholder", "{chat_history}"),
            ("human", "{input}"),
        ]
    )
    qa_chain = (
        RunnablePassthrough().assign(context=combine_docs)
        | qa_prompt
        | llm
        | StrOutputParser()
    )

    qa_history_chain = RunnablePassthrough().assign(
        context = retrieve_docs, 
        ).assign(answer=qa_chain)
    return qa_history_chain

def gen_response(chain, input, chat_history):
    response = chain.stream({
        "input": input,
        "chat_history": chat_history
    })
    for res in response:
        if "answer" in res.keys():
            yield res["answer"]

# Streamlit 应用程序界面
def main():
    st.markdown('### 🦜🔗 动手学大模型应用开发')
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                
    # 云端没有 .env，密钥来自控制台 Secrets；缺失时给出明确提示而不是直接报错
    if not os.environ.get("ZHIPUAI_API_KEY"):
        st.error(
            "未找到 ZHIPUAI_API_KEY。请在 Streamlit Cloud 的 "
            "App settings → Secrets 中填写：ZHIPUAI_API_KEY = \"你的密钥\""
        )
        st.stop()

    # 用于跟踪对话历史
    # messages是字符串列表
    if "messages" not in st.session_state:
        st.session_state.messages = []
    # 存储检索问答链
    if "qa_history_chain" not in st.session_state:
        st.session_state.qa_history_chain = get_qa_history_chain()
    messages_container = st.container(height=550)
    # 显示整个对话历史
    for message in st.session_state.messages:
            with messages_container.chat_message(message[0]):
                st.write(message[1])
    if prompt := st.chat_input("Say something"):
        # 将用户输入添加到对话历史中
        st.session_state.messages.append(("human", prompt))
        with messages_container.chat_message("human"):
            st.write(prompt)

        answer = gen_response(
            chain=st.session_state.qa_history_chain,
            input=prompt,
            chat_history=st.session_state.messages
        )
        with messages_container.chat_message("ai"):
            output = st.write_stream(answer)
        st.session_state.messages.append(("ai", output))


if __name__ == "__main__":
    main()
