# -*- coding: utf-8 -*-
"""
创建/重建向量数据库脚本

从 data_base/knowledge_db 加载知识文档（pdf、md），切分后写入
data_base/vector_db/chroma。与原教程 notebook C3 的建库逻辑一致。

用法（在项目根目录 llm-universe/ 下执行）：
    python app/build_vectordb.py            # 清空旧库后重建（推荐）
    python app/build_vectordb.py --append   # 在已有库上追加（注意可能产生重复）
"""
import os
import re
import shutil
import argparse

from dotenv import load_dotenv

from zhipuai_embedding import ZhipuAIEmbeddings

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 项目根目录（llm-universe/，即本脚本所在 app/ 目录的上一级）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KNOWLEDGE_DIR = os.path.join(BASE_DIR, 'data_base', 'knowledge_db')
PERSIST_DIR = os.path.join(BASE_DIR, 'data_base', 'vector_db', 'chroma')

# 与 notebook C3 一致的切分参数
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

pattern = re.compile(r'[^\u4e00-\u9fff](\n)[^\u4e00-\u9fff]', re.DOTALL)


def collect_file_paths(folder_path):
    """遍历知识库目录，返回 (可处理的文件路径列表, 跳过的文件路径列表)"""
    supported, skipped = [], []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            file_path = os.path.join(root, file)
            file_type = file.split('.')[-1].lower()
            if file_type in ('pdf', 'md'):
                supported.append(file_path)
            else:
                skipped.append(file_path)
    return supported, skipped


def load_documents(file_paths):
    """按文件类型选择 loader，加载并清洗全部文档"""
    texts = []
    for file_path in file_paths:
        file_type = file_path.split('.')[-1].lower()
        if file_type == 'pdf':
            loader = PyMuPDFLoader(file_path)
        elif file_type == 'md':
            loader = UnstructuredMarkdownLoader(file_path)

        pages = loader.load()
        if file_type == 'pdf':
            for pdf_page in pages:
                pdf_page.page_content = re.sub(
                    pattern,
                    lambda match: match.group(0).replace('\n', ''),
                    pdf_page.page_content
                )
                print(pdf_page.page_content)
                pdf_page.page_content = pdf_page.page_content.replace('•', '')
                pdf_page.page_content = pdf_page.page_content.replace(' ', '')
                print(pdf_page.page_content)
        elif file_type == 'md':
            for md_page in pages:
                md_page.page_content = md_page.page_content.replace('\n\n', '\n')
                print(md_page.page_content)

        texts.extend(pages)
    return texts


def main():
    parser = argparse.ArgumentParser(description='构建 RAG 向量数据库')
    parser.add_argument('--append', action='store_true',
                        help='在已有向量库上追加，而不是清空重建')
    args = parser.parse_args()

    # 读取项目根目录下 .env 中的 ZHIPUAI_API_KEY
    load_dotenv(os.path.join(BASE_DIR, '.env'))

    # 1. 收集知识文档
    file_paths, skipped = collect_file_paths(KNOWLEDGE_DIR)
    print(f'发现可处理文档 {len(file_paths)} 个（pdf/md）')
    if skipped:
        print(f'跳过不支持的文件 {len(skipped)} 个：')
        for f in skipped:
            print(f'  - {os.path.relpath(f, KNOWLEDGE_DIR)}')

    # 2. 加载文档
    print('\n正在加载文档...')
    texts = load_documents(file_paths)
    print(f'加载完成，共 {len(texts)} 页/段')

    # 3. 切分文档
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    split_docs = text_splitter.split_documents(texts)
    print(f'切分后的文档块数量：{len(split_docs)}')

    # 4. 处理已有向量库
    if os.path.exists(PERSIST_DIR) and not args.append:
        print(f'\n清空已有向量库：{PERSIST_DIR}')
        shutil.rmtree(PERSIST_DIR)

    # 5. 创建并持久化向量数据库
    print('\n正在调用 Embedding API 并写入向量库（文档较多时会需要一些时间）...')
    embedding = ZhipuAIEmbeddings()
    vectordb = Chroma.from_documents(
        documents=split_docs,
        embedding=embedding,
        persist_directory=PERSIST_DIR
    )
    print(f'\n完成！向量库已保存到：{PERSIST_DIR}')
    print(f'库中文档块总数：{vectordb._collection.count()}')


if __name__ == '__main__':
    main()
