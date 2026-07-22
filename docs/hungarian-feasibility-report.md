# 小语种 Rerank 可行性验证报告（匈牙利语 / 越南语 / 乌兹别克语）

日期：2026-07-22 ｜ 项目：mylearningproject-429903

## TL;DR

- **Gemini 做 LLM reranker 可行且效果最好**：`gemini-3.6-flash` 匈牙利语排序质量
  几乎无损（NDCG@10 = 0.953，英文 0.956），甚至高于 semantic-ranker 的英文成绩；
  `gemini-3.5-flash-lite` 为性价比选项（0.865，P50 延迟约 1.5 s）。
  两个模型均确认在 Vertex AI **global 端点** GA 可用（us-central1 会返回 404）。
- **semantic-ranker-default@latest 在匈牙利语上有约 10% 的质量折损**
  （NDCG@10 从英文 0.853 降至 0.764），与官方"不支持匈牙利语"的声明一致，
  但并非完全不可用。
- **Vertex AI Search（结构化数据存储）不适合作为精排替代**：在本语义匹配任务上
  NDCG@10 仅 0.146，结果以词面匹配为主；它面向端到端搜索场景，而非对既有候选集
  的 rerank 组件。
- **建议**：RAG 精排选 Gemini reranker（延迟敏感用 flash-lite，质量优先用
  3.6-flash 并压缩思考预算）；必须留在 Ranking API 时可接受折损或验证
  Cloud Translation 桥接方案。

## 背景

Vertex AI Ranking API（semantic-ranker 系列）官方支持 25 种语言，**不含匈牙利语**
（语言支持表中 `hu-HU` 在 Ranking API 一栏为不支持）。本实验验证两条替代路线并与
`semantic-ranker-default@latest` 直接对比：

1. **Gemini LLM Reranker**：`gemini-3.6-flash` 与 `gemini-3.5-flash-lite`
   （两者均已确认在 Vertex AI `global` 端点 GA 可用），listwise 单次调用打分。
2. **Vertex AI Search**：结构化数据存储 + 搜索应用，直接用匈牙利语检索。

## 评测集

- 基于 BEIR **scidocs** 前 40 个查询（按 query_id 排序），每个查询约 30 篇判定文档
  （5 正例 + 25 负例），共 1187 篇去重文档。
- 用 **Cloud Translation API** 将查询与文档（内容截断至 1000 字符）翻译成匈牙利语，
  生成 `datasets/scidocs-hu40`；同一子集的英文版 `datasets/scidocs-en40` 作为参照基线
  （相同截断，保证公平）。
- 指标：NDCG / Recall / MRR（pytrec_eval），复用仓库现有评测管线。

## 结果

### 排序质量（NDCG@10，越高越好）

| 模型 | 匈牙利语 | 英文基线 | 匈牙利语相对降幅 |
|---|---|---|---|
| semantic-ranker-default@latest | 0.764 | 0.853 | **−10.4%** |
| gemini-3.6-flash | **0.953** | 0.956 | −0.3%（无损） |
| gemini-3.5-flash-lite | 0.865 | 0.885 | −2.3% |
| vertex-ai-search（结构化，检索式） | 0.146* | — | — |

### 其他关键指标（匈牙利语）

| 模型 | NDCG@5 | Recall@10 | MRR@10 | 延迟 P50 | 延迟 P95 |
|---|---|---|---|---|---|
| semantic-ranker-default@latest | 0.675 | 0.765 | 0.942 | 64 ms | 136 ms |
| gemini-3.6-flash | 0.866 | 0.985 | 0.983 | 8.4 s | 10.4 s |
| gemini-3.5-flash-lite | 0.773 | 0.880 | 0.971 | 1.5 s | 2.0 s |
| vertex-ai-search | 0.139* | 0.135* | 0.273* | 170 ms | 250 ms |

\* 方法论差异：三个 reranker 对每查询约 30 篇固定判定池打分；Vertex AI Search 从全部
1187 篇语料中检索，返回判定池之外的文档按不相关计。该口径对 VAIS 略不利，但抽查
显示其结果确实以词面匹配为主（top-10 平均只命中 ~1/5 相关文档），差距是真实的。

## 结论

1. **semantic-ranker 在匈牙利语上确有可测量的质量退化**（NDCG@10 相对英文基线
   下降约 10%，NDCG@5 下降约 11%），与官方"不支持匈牙利语"的声明一致；但并非
   完全不可用——分数仍显著优于随机排序。
2. **Gemini LLM reranker 可行且效果最佳**：
   - `gemini-3.6-flash` 匈牙利语排序质量几乎与英文无损（NDCG@10 0.953），
     全面超过 semantic-ranker 的英文成绩；代价是延迟高（P50 ≈ 8.4 s，含思考）。
   - `gemini-3.5-flash-lite` 是性价比选项：匈牙利语 NDCG@10 0.865，
     仍明显好于 semantic-ranker 的 0.764，P50 延迟约 1.5 s。
   - 延迟可进一步优化：限制思考预算、减少候选文档长度、pointwise 并行打分等。
3. **Vertex AI Search（结构化数据存储）不适合直接替代 reranker**：对这种语义匹配
   任务表现差。它面向的是端到端搜索场景（网站/非结构化文档搜索对匈牙利语有官方
   支持），不是对既有候选集的精排组件。若客户场景是完整搜索而非 RAG 精排，可另行
   用非结构化数据存储做 POC。

## 扩展验证：越南语（vi）与乌兹别克语（uz）

三种语言在 Ranking API 官方语言支持表中均为**不支持**（Vertex AI Search 的搜索
功能对三者均支持）。用同一套 scidocs 40 查询子集（Cloud Translation 翻译，
`datasets/scidocs-vi40` / `scidocs-uz40`）复测，NDCG@10：

| 模型 | 英文基线 | 越南语 | 匈牙利语 | 乌兹别克语 |
|---|---|---|---|---|
| semantic-ranker-default@latest | 0.853 | 0.825（−3.3%） | 0.764（−10.4%） | 0.744（−12.8%） |
| gemini-3.6-flash | 0.956 | 0.953 | 0.953 | 0.951 |
| gemini-3.5-flash-lite | 0.885 | 0.879 | 0.865 | 0.839（−5.2%） |

观察：

- **semantic-ranker 的折损与语言资源量相关**：越南语折损较小（−3.3%），
  匈牙利语约 −10%，乌兹别克语最大（−12.8%）。三者均"能用但无保证"。
- **gemini-3.6-flash 对三种语言全部无损**（0.951–0.953），是唯一在所有小语种上
  保持英文水准的方案；flash-lite 随语言资源量轻微下降但始终优于 semantic-ranker。
- 延迟与匈牙利语一致：semantic-ranker P50 约 60 ms，flash-lite 约 1.5 s，
  3.6-flash 约 7.7–8.7 s。
- 结果文件：`results/vi-uz/`。

## 给客户的建议

- RAG / 检索精排场景：用 **Gemini 做 reranker**。延迟敏感选 `gemini-3.5-flash-lite`，
  质量优先选 `gemini-3.6-flash`（或对其关闭/降低思考以压延迟）。
- 若必须留在 Ranking API（成本/延迟约束硬）：接受约 10% 的质量折损，或加
  **Cloud Translation 桥接**（查询+文档翻成英语再 rerank，本实验未测，可作后续验证）。
- 召回阶段不受影响：`gemini-embedding-001` 支持匈牙利语，向量检索照常。

## 复现

```bash
# 1. 构建数据集（Cloud Translation，约 1.1M 字符）
env -u GOOGLE_APPLICATION_CREDENTIALS .venv/bin/python -m scripts.build_hu_dataset
# 2. 三个 reranker 对比
env -u GOOGLE_APPLICATION_CREDENTIALS .venv/bin/python -m scripts.eval_hu
# 3. Vertex AI Search（建库 + 评测；--cleanup 删除资源）
env -u GOOGLE_APPLICATION_CREDENTIALS .venv/bin/python -m scripts.vais_hu --setup --eval
```

注：本机 `GOOGLE_APPLICATION_CREDENTIALS` 指向的用户凭证缺少 Vertex AI / Translation
权限，需回退到 VM 服务账号（`env -u`）。原始分数在 `results/hu/raw/`，汇总在
`results/hu/metrics.csv`、`results/hu/latency.csv`、`results/hu/vais_metrics.json`。
Vertex AI Search 资源：数据存储 `scidocs-hu40-ds`、应用 `scidocs-hu40-app`（global）。
