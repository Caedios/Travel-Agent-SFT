
# Travel-Agent-SFT

> 一个完整的 Function Calling（工具调用）微调 Agent 系统：以旅行助手为应用场景，覆盖**数据生成 → 真实工具对话采集 → 多轮拆分 → loss mask → 模型微调 → 评测**的全流程。
>
> 本项目参考 [is-Xiaoen/Agent-SFT](https://github.com/is-Xiaoen/Agent-SFT) 从零复刻并做了多处改进，最终在 Qwen3-0.6B 上训出 **84.7%（全参）/ 87.1%（LoRA）** 首决策准确率的旅行助手。

## 评测结果

测试集 202 条，首决策点准确率：

| 工作流 | 全参微调 | LoRA |
|---|---|---|
| 旅行规划 | 76/90 (84.4%) | 81/90 (90.0%) |
| 问路 | 20/24 (83.3%) | 20/24 (83.3%) |
| 酒店推荐 | 36/48 (75.0%) | 37/48 (77.1%) |
| 闲聊 | 20/20 (100%) | 19/20 (95.0%) |
| 拒答 | 19/20 (95.0%) | 19/20 (95.0%) |
| **总计** | **171/202 (84.7%)** | **176/202 (87.1%)** |

LoRA 用 <1% 可训练参数达到与全参相当的效果——小数据场景下低秩约束自带正则化收益。

## 全链路架构

```
【数据生产】
generate_data.py（1010 条任务，相对日期）
  → split_data.py（分层 80/20）
  → convert_data.py（8 线程真实工具对话采集）
      老师模型：glm-5.3-flash @ Anthropic 兼容端点
      五工具：search_travel_guide（RAG）/ get_weather_info（和风+GeoAPI）
             query_route（高德 POI）/ recommend_hotels / get_hotel_reviews（LLM 模拟）
  → conversation_splitter.py（808 → 2901 条多轮样本，末轮 ×3）

【训练消费】
messages_bridge.py（Anthropic → OpenAI 格式桥）
  → inspect_dataset.py（前缀差分 loss mask 验证）
  → train_full.py / train_lora.py（last-assistant loss）
  → merge_lora.py → infer.py → eval_test.py（批量评测 + 错误分类）

【RAG 子系统】
361 城市攻略语料 → qwen3-embedding:0.6b 编码 → MilvusLite
  → rag_api.py（Flask 8010：位置优先 → 向量兜底）
```

## 与原项目（Agent-SFT）的主要差异

- **Anthropic 协议**：对话采集使用 Anthropic 消息协议（`system` 顶层参数、`tool_use`/`tool_result` 块），训练侧用格式桥转换回 OpenAI 格式对接 Qwen 聊天模板
- **位置优先检索**：数据实证向量检索路弱（0.6B 编码器 + 长模板文档），城市名精确过滤为主力——用数据反向解释了原项目三级检索的设计
- **拆分数据 + last-assistant mask 配对**：每回合恰好监督一次，末轮 ×3 加权，框架无关地实现 loss mask 语义
- **工具增强**：geocode 加 city 约束 + POI 距离检索，解决"机场"类泛地点查不到的问题（92% → ~100%）；GeoAPI 动态查城替代原 6 城硬编码
- **分层容错**：API 重试、失败条目收集、向量校验、白名单清洗
- **新增评测基准**：`eval_test.py` 批量评测 + 错误分类学（详见 [PROGRESS.md](PROGRESS.md) §1）

## 目录结构

```
Travel-Agent-SFT/
├── README.md                        本文件
├── PROGRESS.md                      开发全记录：架构决策、踩坑全集、后续研究方向
├── requirements.txt                 Python 依赖（服务器侧 transformers 锁 <5）
├── pyproject.toml                   pytest 配置（testpaths、pythonpath）
├── .env.example                     环境变量模板（和风 / 高德 / LLM 网关密钥，分段注释）
├── smoke_gateway.py                 LLM 网关连通性冒烟测试（碰真实网络，勿入 tests/）
│
├── agent/                           # 运行时 Agent
│   ├── tool.py                      Tool 工厂：解析 tools.json → 可调用工具对象
│   └── real_agent.py                五工具路由 Agent（Anthropic 协议，GeoAPI 动态查城）
│
├── dataprep/                        # 数据生产管线（按执行顺序）
│   ├── constant.py                  常量定义（系统提示词模板等）
│   ├── generate_data.py             ① 任务生成：1010 条五工作流任务，日期相对当前
│   ├── split_data.py                ② 分层 80/20 切分（自动发现最新时间戳数据集）
│   ├── convert_data.py              ③ 核心采集：8 线程，老师模型 + 真实工具产出对话
│   ├── conversation_splitter.py     ④ 多轮拆分：808 → 2901 条样本，末轮 ×3 加权
│   ├── messages_bridge.py           Anthropic ↔ OpenAI 消息格式桥（训练侧消费）
│   ├── inspect_dataset.py           训练样本 loss mask 肉眼验货（前缀差分）
│   └── watch_splitter.py            拆分行为观察脚本（学习用）
│
├── rag/                             # 检索增强子系统
│   ├── embedding_client.py          Ollama qwen3-embedding:0.6b 客户端（1024 维）
│   ├── guide_corpus.py              361 城市攻略语料解析
│   ├── import_travel_guides.py      语料向量化入库（攒批 50 + 10 线程 + 向量校验）
│   ├── rag_api.py                   Flask 检索服务（:8010，位置优先 → 向量兜底）
│   ├── verify_import.py             入库完整性校验
│   ├── embedding_playground.py      embedding 实验脚本
│   └── milvus_practice.py / milvus_probe.py   Milvus API 练习 / 探测脚本
│
├── tools/                           # 真实 API 工具（另两个工具 recommend_hotels /
│   │                                # get_hotel_reviews 由 LLM 模拟，见 convert_data）
│   ├── get_route.py                 路线 / POI 查询（高德 geocode + POI，city 约束）
│   ├── get_weather.py               天气查询（和风 + GeoAPI 动态查城）
│   └── get_hotel.py                 酒店推荐 / 评价（LLM 模拟 + 兜底）
│
├── train/                           # 训练与评测（Linux + GPU）
│   ├── train_full.py                全参微调（Trainer，last-assistant loss）
│   ├── train_lora.py                LoRA 微调（与全参共享 SftDataset / collator）
│   ├── merge_lora.py                LoRA adapter 合并回基座
│   ├── infer.py                     五工作流用例推理 + tool_call 解析判卷
│   └── eval_test.py                 test 集 202 条批量评测 + 错误分类学
│
├── mock/                            # 离线测试替身
│   └── mock_agent.py                模拟 qwen-plus 工具决策（Anthropic 协议往返）
│
├── util/
│   └── common.py                    通用工具函数
│
├── data/                            # 数据资产
│   ├── tools.json                   五工具的 JSON Schema 定义
│   ├── travel_assistant_dataset_20261201_165355.json   原始生成任务集（1010 条）
│   ├── travel_assistant_train_dataset.json             ② 切分后训练任务集
│   ├── travel_assistant_test_dataset.json              ② 切分后测试任务集
│   ├── converted_data_train/         ③ 采集产出：训练对话 808 条（41 个 batch）
│   ├── converted_data_test/          ③ 采集产出：测试对话 202 条（11 个 batch）
│   ├── train_multiturn.json          ④ 多轮拆分后训练集（2901 条，直接喂训练）
│   ├── travel_assistant_smoke.json   冒烟小样本
│   └── travel_guides/
│       ├── city_code_mapping.json    城市名 ↔ adcode 映射表
│       └── travel_guides/            361 个城市攻略文本（{adcode}_{城市名}_travel_guide.txt）
│
└── tests/                           # ~75 个离线单元测试（不碰网络）
    ├── agent/                       real_agent 路由、tool 工厂
    ├── dataprep/                    拆分器、转换器、格式桥
    ├── mock/                        mock agent 行为
    ├── rag/                         语料解析、入库
    └── tools/                       hotel / route / weather 三工具
```

> 生成产物不入库：`rag/milvus.db`（向量库，可用 `python -m rag.import_travel_guides` 重建）、`models/`（基座模型）、`out/`（微调产物与评测输出）。

## 快速开始

### 环境准备

```bash
pip install -r requirements.txt
cp .env.example .env   # 填入 API 密钥（和风天气 / 高德 / LLM 网关）
```

基座模型 Qwen3-0.6B 不随仓库分发，请自行下载（ModelScope / HuggingFace）放入 `models/qwen3-0.6b/`；微调产物输出到 `out/`（两者均已 gitignore）。

### 本地数据管线（Windows PowerShell）

```powershell
python -X utf8 -m pytest -q                          # 先跑测试（~75 个，全离线）
python -X utf8 -m rag.rag_api                        # RAG 服务（常驻 8010，另开终端）
python -X utf8 -m dataprep.generate_data             # 生成任务（日期相对当前）
python -X utf8 -m dataprep.split_data
python -X utf8 -m dataprep.convert_data              # 真实转换（需 RAG 服务在线）
python -X utf8 -m dataprep.conversation_splitter     # 多轮拆分
python -X utf8 -m dataprep.inspect_dataset --index 4 # loss mask 抽查
```

### 训练与评测（Linux + GPU）

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
python -m train.train_full --model models/qwen3-0.6b --output_dir out/qwen3-ft \
    --max_seq_length 2048 --bf16
python -m train.train_lora ...同参数...
python -m train.merge_lora
python -m train.infer --model out/qwen3-ft
python -m train.eval_test --model out/qwen3-ft
```

## 说明

- `rag/milvus.db` 向量库不入库，可由 `python -m rag.import_travel_guides` 从 `data/travel_guides/` 语料重建（embedding 导入与查询必须使用同一模型）
- 开发过程的完整记录（架构决策、踩坑全集、后续研究方向）见 [PROGRESS.md](PROGRESS.md)

## 致谢

- [is-Xiaoen/Agent-SFT](https://github.com/is-Xiaoen/Agent-SFT) —— 原项目，本项目参考其数据管线与训练方案
- [Qwen3](https://github.com/QwenLM/Qwen3) / [Milvus](https://github.com/milvus-io/milvus) / [和风天气](https://dev.qweather.com/) / [高德开放平台](https://lbs.amap.com/)
=======
# Travel-Agent-SFT

> 一个完整的 Function Calling（工具调用）微调 Agent 系统：以旅行助手为应用场景，覆盖**数据生成 → 真实工具对话采集 → 多轮拆分 → loss mask → 模型微调 → 评测**的全流程。
>
> 本项目参考 [is-Xiaoen/Agent-SFT](https://github.com/is-Xiaoen/Agent-SFT) 从零复刻并做了多处改进，最终在 Qwen3-0.6B 上训出 **84.7%（全参）/ 87.1%（LoRA）** 首决策准确率的旅行助手。

## 评测结果

测试集 202 条，首决策点准确率：

| 工作流 | 全参微调 | LoRA |
|---|---|---|
| 旅行规划 | 76/90 (84.4%) | 81/90 (90.0%) |
| 问路 | 20/24 (83.3%) | 20/24 (83.3%) |
| 酒店推荐 | 36/48 (75.0%) | 37/48 (77.1%) |
| 闲聊 | 20/20 (100%) | 19/20 (95.0%) |
| 拒答 | 19/20 (95.0%) | 19/20 (95.0%) |
| **总计** | **171/202 (84.7%)** | **176/202 (87.1%)** |

LoRA 用 <1% 可训练参数达到与全参相当的效果——小数据场景下低秩约束自带正则化收益。

## 全链路架构

```
【数据生产】
generate_data.py（1010 条任务，相对日期）
  → split_data.py（分层 80/20）
  → convert_data.py（8 线程真实工具对话采集）
      老师模型：glm-5.3-flash @ Anthropic 兼容端点
      五工具：search_travel_guide（RAG）/ get_weather_info（和风+GeoAPI）
             query_route（高德 POI）/ recommend_hotels / get_hotel_reviews（LLM 模拟）
  → conversation_splitter.py（808 → 2901 条多轮样本，末轮 ×3）

【训练消费】
messages_bridge.py（Anthropic → OpenAI 格式桥）
  → inspect_dataset.py（前缀差分 loss mask 验证）
  → train_full.py / train_lora.py（last-assistant loss）
  → merge_lora.py → infer.py → eval_test.py（批量评测 + 错误分类）

【RAG 子系统】
361 城市攻略语料 → qwen3-embedding:0.6b 编码 → MilvusLite
  → rag_api.py（Flask 8010：位置优先 → 向量兜底）
```

## 与原项目（Agent-SFT）的主要差异

- **Anthropic 协议**：对话采集使用 Anthropic 消息协议（`system` 顶层参数、`tool_use`/`tool_result` 块），训练侧用格式桥转换回 OpenAI 格式对接 Qwen 聊天模板
- **位置优先检索**：数据实证向量检索路弱（0.6B 编码器 + 长模板文档），城市名精确过滤为主力——用数据反向解释了原项目三级检索的设计
- **拆分数据 + last-assistant mask 配对**：每回合恰好监督一次，末轮 ×3 加权，框架无关地实现 loss mask 语义
- **工具增强**：geocode 加 city 约束 + POI 距离检索，解决"机场"类泛地点查不到的问题（92% → ~100%）；GeoAPI 动态查城替代原 6 城硬编码
- **分层容错**：API 重试、失败条目收集、向量校验、白名单清洗
- **新增评测基准**：`eval_test.py` 批量评测 + 错误分类学（详见 [PROGRESS.md](PROGRESS.md) §1）

## 目录结构

```
├── agent/      tool.py（Tool 工厂）、real_agent.py（五工具路由）
├── dataprep/   generate/split/convert_data、conversation_splitter、
│               messages_bridge（格式桥）、inspect_dataset（mask 验货）
├── rag/        embedding_client、import_travel_guides、rag_api（Flask 服务）
├── tools/      get_route、get_weather、get_hotel
├── mock/       离线测试替身
├── train/      train_full、train_lora、merge_lora、infer、eval_test
├── data/       train_multiturn.json（2901 条）、converted_data_train|test、
│               tools.json、travel_guides/（361 城市攻略语料）
└── tests/      ~75 个离线单元测试
```

## 快速开始

### 环境准备

```bash
pip install -r requirements.txt
cp .env.example .env   # 填入 API 密钥（和风天气 / 高德 / LLM 网关）
```

基座模型 Qwen3-0.6B 不随仓库分发，请自行下载（ModelScope / HuggingFace）放入 `models/qwen3-0.6b/`；微调产物输出到 `out/`（两者均已 gitignore）。

### 本地数据管线（Windows PowerShell）

```powershell
python -X utf8 -m pytest -q                          # 先跑测试（~75 个，全离线）
python -X utf8 -m rag.rag_api                        # RAG 服务（常驻 8010，另开终端）
python -X utf8 -m dataprep.generate_data             # 生成任务（日期相对当前）
python -X utf8 -m dataprep.split_data
python -X utf8 -m dataprep.convert_data              # 真实转换（需 RAG 服务在线）
python -X utf8 -m dataprep.conversation_splitter     # 多轮拆分
python -X utf8 -m dataprep.inspect_dataset --index 4 # loss mask 抽查
```

### 训练与评测（Linux + GPU）

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
python -m train.train_full --model models/qwen3-0.6b --output_dir out/qwen3-ft \
    --max_seq_length 2048 --bf16
python -m train.train_lora ...同参数...
python -m train.merge_lora
python -m train.infer --model out/qwen3-ft
python -m train.eval_test --model out/qwen3-ft
```

## 说明

- `rag/milvus.db` 向量库不入库，可由 `python -m rag.import_travel_guides` 从 `data/travel_guides/` 语料重建（embedding 导入与查询必须使用同一模型）
- 开发过程的完整记录（架构决策、踩坑全集、后续研究方向）见 [PROGRESS.md](PROGRESS.md)

## 致谢

- [is-Xiaoen/Agent-SFT](https://github.com/is-Xiaoen/Agent-SFT) —— 原项目，本项目参考其数据管线与训练方案
- [Qwen3](https://github.com/QwenLM/Qwen3) / [Milvus](https://github.com/milvus-io/milvus) / [和风天气](https://dev.qweather.com/) / [高德开放平台](https://lbs.amap.com/)

