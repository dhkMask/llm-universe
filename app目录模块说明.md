# app/ 目录模块说明

---

## 1. build_vectordb.py —— 向量库构建脚本

> **🧩 功能**
>
> 从 `data_base/knowledge_db` 加载 pdf/md 文档，经清洗、切分后调用 `ZhipuAIEmbeddings` 写入 Chroma 向量库（`data_base/vector_db/chroma`）。

> **⚠️ 不足之处**
>
> 1. 文本加载后的清洗处理不够完善：PDF 仅用简单正则去除换行、空格和项目符号，且代码中保留了调试用的 `print`
> 2. 新增知识文档只能放入 `data_base/knowledge_db` 路径下，该路径写死在代码中，不可配置
> 3. 建库只支持两种模式：默认清空重建，或用 `--append` 追加（追加时不做去重，可能产生重复文档块）

---

## 2. zhipuai_llm.py —— 自封装智谱聊天模型

提供自定义聊天模型 `ZhipuaiLLM`（继承 `BaseChatModel`），对外可用 2 个方法与 2 个属性。

**方法**

| 方法 | 说明 |
| :--- | :--- |
| `_generate` | 非流式输出，一次调用智谱 API，返回完整的 `ChatResult` |
| `_stream` | 流式输出，逐块 `yield` `ChatGenerationChunk`，并在最后一块附带耗时与 token 用量 |

**属性**

| 属性 | 说明 |
| :--- | :--- |
| `_llm_type` | 获取此聊天模型使用的语言模型类型（即 `model_name`） |
| `_identifying_params` | 返回模型标识参数字典（当前为 `model_name`），供 LangChain 回调系统追踪与监控使用 |

**标识参数示例**：

```python
llm = ZhipuaiLLM(model_name="glm-4-plus", temperature=0.7)
print(llm._identifying_params)
# {"model_name": "glm-4-plus"}
```

可在字典中追加的标识参数：

| 参数 | 写法 | 返回示例 |
| :--- | :--- | :--- |
| 温度 | `"temperature": self.temperature` | `0.7` |
| 最大生成长度 | `"max_tokens": self.max_tokens` | `1024` |
| 请求超时（秒） | `"timeout": self.timeout` | `30` |
| 重试次数 | `"max_retries": self.max_retries` | `3` |
| 停止词 | `"stop": self.stop` | `["\n\n"]` |

全部组合：

```python
{
    "model_name": self.model_name,
    "temperature": self.temperature,
    "max_tokens": self.max_tokens,
    "timeout": self.timeout,
    "max_retries": self.max_retries,
}
# {"model_name": "glm-4-plus", "temperature": 0.7, "max_tokens": 1024, "timeout": 30, "max_retries": 3}
```

> 🔒 `api_key` 属于敏感信息，不建议放进该字典。

ZhipuaiLLM 模型内部消息格式在 LangChain 与智谱 AI 格式之间转换：`_convert_message_to_dict` 负责把 LangChain 消息转为智谱 AI 能识别的格式。

`_generate`、`_stream` 两个方法最终输出的仍是 LangChain 格式（`ChatResult` / `ChatGenerationChunk`）；两个属性则把模型参数整理成 LangChain 能看懂的形式：`_llm_type` 返回模型类型（`model_name`），`_identifying_params` 返回标识参数字典。

---

## 3. zhipuai_embedding.py —— 智谱 Embedding 封装

提供 `ZhipuAIEmbeddings` 模块（继承 `Embeddings`），初始化时自动读取环境变量 `ZHIPUAI_API_KEY`，对外提供 2 个方法：

| 方法 | 说明 |
| :--- | :--- |
| `embed_documents(texts: List[str])` | 传入文本列表，按每批 64 条调用 `embedding-3` 模型，返回与输入顺序一致的向量列表 |
| `embed_query(text: str)` | 传入单个字符串，返回该文本的 embedding（内部复用 `embed_documents`） |

---

## 4. streamlit_app.py —— RAG 问答界面

数据流如下（箭头表示数据形态的转换，标注为代码行号）：

```mermaid
flowchart TD
    A["① 用户提问<br/>st.chat_input() → prompt<br/><b>str</b> · L100"]
    B["② 先写入对话历史<br/>messages.append(('human', prompt))<br/><b>list[(role, str)]</b> · L102"]
    C["③ 打包传给链<br/>chain.stream({input, chat_history})<br/><b>dict</b> · L76-80"]
    D{"④ 检索分支<br/>RunnableBranch：not chat_history？ · L44-47"}
    E["改写查询<br/>condense_question_prompt → LLM → StrOutputParser<br/><b>str</b>"]
    F["原问题直达<br/>input<br/><b>str</b>"]
    G["Chroma retriever<br/>ZhipuAIEmbeddings：查询文本 → 向量 → 相似检索<br/><b>list[Document]</b> · L16-26"]
    H["⑤ 存入 context<br/>assign(context=retrieve_docs)<br/><b>dict + context: list[Document]</b> · L71"]
    I["⑥ 拼成上下文文本<br/>combine_docs：用两个换行拼接 page_content，丢弃 metadata<br/><b>str</b>（仅放进 prompt 的输入副本）· L28-29 / L65"]
    J["⑦ 生成回答<br/>qa_prompt（system + 历史 + 提问）→ glm-4-plus → StrOutputParser<br/><b>str</b> · L49-68"]
    K["⑧ 写回 answer<br/>assign(answer=qa_chain)<br/><b>dict</b> · 外层 context 仍是 list[Document] · L73"]
    L["⑨ 流式过滤<br/>gen_response：仅 yield 含 answer 的 chunk<br/><b>str 片段</b> · L81-83"]
    M["⑩ 显示并回写历史<br/>st.write_stream(answer) → output<br/>messages.append(('ai', output))<br/><b>str</b> · L112-113"]

    A --> B --> C --> D
    D -->|history 非空（实际执行，L46）| E
    D -->|history 为空（不会触发，L45）| F
    E --> G
    F --> G
    G --> H --> I --> J --> K --> L --> M
```
