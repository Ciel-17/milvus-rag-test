# milvus-test

基于 [Milvus](https://milvus.io/) 向量数据库与 LangChain 的 Node.js 学习/实验项目，涵盖向量数据的增删改查、语义检索，以及 RAG（检索增强生成）完整流程。

项目包含两个独立示例：

| 模块 | 说明 |
|------|------|
| `src/milvus-test/` | AI 日记场景：集合创建、数据插入、向量搜索、更新、删除、RAG 问答 |
| `src/milvus-rag-test/` | 电子书场景：解析 EPUB、分块入库、向量检索、基于《天龙八部》的 RAG 问答 |

## 技术栈

- **向量数据库**：[Milvus 2.x](https://milvus.io/)（`@zilliz/milvus2-sdk-node`）
- **LLM / Embedding**：[LangChain](https://js.langchain.com/) + OpenAI 兼容 API
- **文档处理**：EPUB 解析（`@langchain/community`）、文本分块（`@langchain/textsplitters`）

## 前置条件

1. **Node.js** 18+
2. **Milvus** 服务已启动，默认地址 `localhost:19530`
3. **OpenAI 兼容 API**，需同时支持 Chat 模型与 Embedding 模型

### 启动 Milvus（Docker 示例）

```bash
# 使用 Milvus Standalone 快速启动
curl -sfL https://raw.githubusercontent.com/milvus-io/milvus/master/scripts/standalone_embed.sh | bash -s -- start
```

更多部署方式见 [Milvus 官方文档](https://milvus.io/docs/install_standalone-docker.md)。

## 安装

```bash
pnpm install
```

## 环境变量

在项目根目录创建 `.env` 文件：

```env
# OpenAI 兼容 API
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.openai.com/v1

# Chat 模型（RAG 生成回答）
MODEL_NAME=gpt-4o-mini

# Embedding 模型（向量维度需与代码中 VECTOR_DIMENSION 一致，默认 1024）
EMBEDDINGS_MODEL_NAME=text-embedding-3-large

# Milvus 地址（ebook-writer.mjs 使用，其余脚本默认 localhost:19530）
MILVUS_ADDRESS=localhost:19530
```

> 注意：代码中向量维度固定为 **1024**，请确保 Embedding 模型支持该维度（如 `text-embedding-3-large` 配合 `dimensions: 1024`）。

## 项目结构

```
milvus-test/
├── src/
│   ├── milvus-test/           # AI 日记示例
│   │   ├── insert.mjs         # 创建集合并插入日记数据
│   │   ├── query.mjs          # 向量语义搜索
│   │   ├── update.mjs         # 通过 upsert 更新数据
│   │   ├── delete.mjs         # 单条 / 批量 / 条件删除
│   │   └── rag.mjs            # 日记 RAG 问答
│   └── milvus-rag-test/       # 电子书 RAG 示例
│       ├── ebook-writer.mjs   # 解析 EPUB、分块、写入 Milvus
│       ├── ebook-query.mjs    # 电子书内容向量检索
│       └── ebook-reader-rag.mjs  # 基于《天龙八部》的 RAG 问答
├── 天龙八部.epub              # 示例电子书（ebook 模块使用）
├── package.json
└── README.md
```

## 使用说明

### 一、AI 日记示例（`ai_diary` 集合）

按以下顺序运行（首次需先执行 `insert.mjs` 创建集合并写入数据）：

```bash
# 1. 创建集合并插入 5 条日记
node src/milvus-test/insert.mjs

# 2. 向量语义搜索
node src/milvus-test/query.mjs

# 3. 更新单条日记（upsert）
node src/milvus-test/update.mjs

# 4. 删除数据（单条 / 批量 / 按条件）
node src/milvus-test/delete.mjs

# 5. RAG 问答：检索相关日记 + LLM 生成回答
node src/milvus-test/rag.mjs
```

**集合 Schema（`ai_diary`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | VarChar | 主键 |
| `vector` | FloatVector(1024) | 内容向量 |
| `content` | VarChar | 日记正文 |
| `date` | VarChar | 日期 |
| `mood` | VarChar | 心情 |
| `tags` | Array\<VarChar\> | 标签 |

索引：`IVF_FLAT`，相似度度量：`COSINE`。

### 二、电子书 RAG 示例（`ebook_collection` 集合）

```bash
# 1. 解析 EPUB、按章节分块（500 字符）、生成向量并写入 Milvus
node src/milvus-rag-test/ebook-writer.mjs

# 2. 向量检索相似片段
node src/milvus-rag-test/ebook-query.mjs

# 3. RAG 问答（检索 + LLM 回答）
node src/milvus-rag-test/ebook-reader-rag.mjs
```

**集合 Schema（`ebook_collection`）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | VarChar | 主键，格式 `{bookId}_{chapterNum}_{chunkIndex}` |
| `book_id` | VarChar | 书籍 ID |
| `book_name` | VarChar | 书名 |
| `chapter_num` | Int32 | 章节序号 |
| `index` | Int32 | 章节内片段索引 |
| `content` | VarChar | 文本片段 |
| `vector` | FloatVector(1024) | 内容向量 |

默认读取根目录下的 `天龙八部.epub`，可在 `ebook-writer.mjs` 中修改 `EPUB_FILE` 常量更换书籍。

## 工作流程

### 日记 RAG

```
用户问题 → Embedding → Milvus 向量检索 → 相关日记片段 → Prompt 拼接 → LLM 生成回答
```

### 电子书 RAG

```
EPUB 文件 → 按章节加载 → 文本分块(500字) → Embedding → 写入 Milvus
                                                              ↓
用户问题 → Embedding → Milvus 检索 → 相关片段 → Prompt → LLM 回答
```

## 常见问题

**连接 Milvus 失败**

- 确认 Milvus 服务已启动：`localhost:19530` 可访问
- Docker 部署时检查容器状态

**Embedding 维度不匹配**

- 代码中 `VECTOR_DIMENSION = 1024`，Embedding 请求需指定相同维度

**集合已存在**

- 重复运行 `insert.mjs` 可能报错，可先删除集合或在 Milvus 中手动清理

**电子书写入较慢**

- `ebook-writer.mjs` 对每个文本块调用 Embedding API，全书处理耗时取决于 API 速度与章节数量

## License

ISC
