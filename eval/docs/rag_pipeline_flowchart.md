# RAG 评测实现链路（技术流程图）

本文描述 `codes/eval` 中 **政策 RAG** 从入口到最终 `answer` 的路径；**不含 rerank**，检索顺序即 `search` 返回顺序。

---

## 1. 总览（组件级）

```mermaid
flowchart LR
  subgraph entry["入口"]
    A["run_eval.py\n--task rag"]
  end
  subgraph eval["评测器"]
    B["RAGEvaluator\nrag_eval.py"]
  end
  subgraph cfg["配置"]
    C["rag_retrieval.json\nrag_retrieval_config.py"]
  end
  subgraph ret["检索后端（按 mode 选一）"]
    D1["FaissChunkRetriever"]
    D2["Qdrant / Milvus / …"]
    D3["MySQL policy"]
    D4["JSON context_chunks"]
  end
  subgraph prompt["提示词"]
    E["prompts.py\nRAG_SYSTEM_ZEROSHOT / FEWSHOT\n占位符 {context}"]
  end
  subgraph llm["生成"]
    F["model_registry\nBaseModelWrapper.generate_batch"]
  end
  subgraph out["输出"]
    G["metrics.details[].answer\n+ faithfulness / relevance / rouge_l"]
  end

  A --> B
  C --> B
  B -->|"mode=faiss/向量库"| D1
  B --> D2
  B -->|"无向量或失败回退"| D3
  B --> D4
  D1 & D2 & D3 & D4 -->|"context_chunks\n(检索顺序)"| B
  B -->|"replace {context}"| E
  E --> F
  F --> G
```

---

## 2. 单条样本时序（调用顺序）

```mermaid
sequenceDiagram
  participant RE as run_eval.py
  participant RV as RAGEvaluator
  participant RC as load_rag_retrieval_config
  participant RT as Retriever<br/>(FAISS / 向量库 / …)
  participant DB as MySQL / JSON
  participant PR as prompts.RAG_SYSTEM_*
  participant MD as ModelWrapper

  RE->>RV: run(model, mode)
  RV->>RC: 初始化时读 config
  alt 向量检索可用
    RV->>RT: search(question, top_k)
    RT-->>RV: chunks[], retrieval_meta[]
  else 库 / JSON
    RV->>DB: fetch_policy_chunks 或 读样本
    DB-->>RV: chunks[], meta
  end
  RV->>RV: context_str = join(【文档i】chunk_i)
  RV->>PR: system = tpl.replace("{context}", context_str)
  Note over RV,PR: user 侧仅 question，system 含全文参考
  RV->>MD: generate_batch(prompts, systems)
  MD-->>RV: answers[], gen_times[]
  RV->>RV: 写 details: answer, context_source, retrieval_meta…
```

---

## 3. `_build_context` 优先级（与代码一致）

```mermaid
flowchart TD
  Q["question + 样本 item"]
  Q --> V{"向量 retriever\n已初始化?"}
  V -->|是| VS["search → context_chunks\n顺序=检索返回顺序"]
  V -->|否| P{"policy_ids +\nMySQL 可用?"}
  P -->|是| DB["fetch_policy_chunks"]
  P -->|否| J{"样本有\ncontext_chunks?"}
  J -->|是| JS["json / json_fallback"]
  J -->|否| ERR["抛错：无上下文来源"]

  VS --> OUT["(chunks, context_source, meta)"]
  DB --> OUT
  JS --> OUT
```

---

## 4. 关键代码锚点

| 步骤 | 文件 | 说明 |
|------|------|------|
| 入口 | `run_eval.py` | `TASK_MAP["rag"]` → `RAGEvaluator` |
| 检索 | `evaluators/rag_eval.py` | `_build_context` |
| 拼 system | 同上 | `context_str` + `replace("{context}", …)` |
| 模板 | `utils/prompts.py` | `RAG_SYSTEM_ZEROSHOT` / `RAG_SYSTEM_FEWSHOT` |
| 生成 | `evaluators/rag_eval.py` | `model.generate_batch(prompts, systems=systems)` |
| 最终答案字段 | 同上 `details` | `"answer"` |

---

*由当前仓库实现整理；若增加 rerank，应在 `_build_context` 返回后、`replace("{context}")` 前插入重排逻辑。*
