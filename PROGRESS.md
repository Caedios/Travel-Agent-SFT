# Agent-SFT 复刻项目 · 终版总结

> 最后更新：2026-12-04
> 状态：**✅ 复刻完成（含多处超越）**。原项目全部核心文件已复刻；数据管线、RAG 服务、训练与评测全链路跑通。
> 一句话：从零复刻了旅行助手 Agent 的 SFT 全链路（任务生成 → 真实工具对话采集 → 多轮拆分 → loss mask → 微调 → 评测），协议从 OpenAI 换成 Anthropic，最终在 Qwen3-0.6B 上训出 84.7%（全参）/ 87.1%（LoRA）首决策准确率的旅行助手。
> 时间线：2026-11-25 接手 → 2026-12-04 收官，约 10 天。

---

## 1. 最终成果

| 成果 | 位置 | 说明 |
|---|---|---|
| 终版训练数据 | `data/converted_data_train/`（808 条）<br>`data/converted_data_test/`（202 条） | 五工具全真数据：攻略（RAG）、天气（和风+GeoAPI）、路线（高德 POI）、酒店（LLM 模拟） |
| 多轮拆分样本 | `data/train_multiturn.json` | 808 → 2901 条（3.59×），每回合一个训练样本，末轮 ×3 |
| 向量库 | `rag/milvus.db` | 361 城市攻略（deepseek-v3 生成语料 → Ollama qwen3-embedding:0.6b 编码） |
| RAG 服务 | `rag/rag_api.py`（8010 端口） | 位置优先 → 向量兜底，Flask + MilvusClient |
| 微调模型 ×2 | 服务器 `out/qwen3-ft`（全参）<br>`out/qwen3-lora` + `out/qwen3-lora-merged` | Qwen3-0.6B |
| 评测基准 | `train/eval_test.py` → `out/eval_errors.json` | 首决策准确率 + 错误分类学 |

**评测结果（test 202 条，首决策点）**

| 工作流 | 全参 | LoRA |
|---|---|---|
| 1 旅行规划 | 76/90 (84.4%) | 81/90 (90.0%) |
| 2 问路 | 20/24 (83.3%) | 20/24 (83.3%) |
| 3 酒店 | 36/48 (75.0%) | 37/48 (77.1%) |
| 4 闲聊 | 20/20 (100%) | 19/20 (95.0%) |
| 5 拒答 | 19/20 (95.0%) | 19/20 (95.0%) |
| **总计** | **171/202 (84.7%)** | **176/202 (87.1%)** |

注：全参分数为评测器修订前卷面（"好吗"类关键词 bug 造成少量冤案，真实约 +1~3 分）；严谨对比需同卷重考。LoRA 用 <1% 可训练参数不落下风（202 样本下 ±2.4% 噪声，"不输"是稳的，"更优"是暗示性的；低秩约束在小数据场景自带正则化收益）。

**错误分类学（全参 31 错）**：①酒店推荐/评价混淆 12（部分为评测器冤案）；②"推荐/路线"词面误触发 7；③该反问不反问 7；④凭知识直答不调工具 4；⑤天气越界 1。每类都有明确数据侧改进杠杆（见 §8）。

---

## 2. 全链路架构

```
【数据生产】
generate_data.py（1010 条任务，相对日期） → split_data.py（分层 80/20，自动找最新）
    → convert_data.py（8 线程真实采集）
        老师模型：glm-5.3-flash @ bigmodel Anthropic 兼容端点
        五工具：search_travel_guide→RAG服务 / get_weather_info→和风+GeoAPI
               query_route→高德POI / recommend_hotels+get_hotel_reviews→LLM模拟
        产出：{system, messages}（Anthropic 块协议，白名单清洗落盘）
    → conversation_splitter.py（808 → 2901 条多轮样本）

【训练消费】
messages_bridge.py（Anthropic→OpenAI 格式桥）
    → inspect_dataset.py（前缀差分 loss mask，肉眼验货）
    → train/train_full.py | train/train_lora.py（Trainer，last-assistant loss）
    → train/merge_lora.py（LoRA 合并）
    → train/infer.py（五用例判卷）→ train/eval_test.py（202 条批量评测）

【RAG 子系统】（rag/ 包，MilvusClient 风格）
embedding_client.py（Ollama qwen3-embedding:0.6b，1024 维）
guide_corpus.py（361 语料解析）→ import_travel_guides.py（攒批50+10线程+向量校验）
→ milvus.db → rag_api.py（Flask 8010：位置优先→向量兜底）
```

**关键设计决策**（为什么和原项目不同）：
- **Anthropic 协议**：system 顶层参数、tool_use/tool_result 块——转换侧免消息重建；训练侧用格式桥换回 OpenAI 格式喂 qwen 模板（ToolFactory 的消息层镜像）
- **位置优先检索**：验证数据证明向量路弱（Ollama 0.6B 编码 + 长模板文档），城市名精确过滤才是主力——原项目三级检索的设计被数据反向解释
- **拆分数据 + last-assistant mask 配对**：每回合恰好监督一次，末轮 ×3 加权（数据复制实现 loss mask 语义，框架无关）
- **分层容错**：API 重试×3、失败条目收集、向量校验、白名单清洗——每层都假设下一层会犯错（评测中模型的 city_code 错误被 resolve_place 的坐标偏移搜索接住，实证有效）

---

## 3. 复刻对照表

| 原项目文件 | Demo 对应 | 备注 |
|---|---|---|
| generate_dataset.py | dataprep/generate_data.py | 日期改相对当前（原版硬编码会过期） |
| split_dataset.py | dataprep/split_data.py | 加 find_latest_dataset（时间戳文件自动发现） |
| convert_dataset_final_fixed.py | dataprep/convert_data.py | 协议换 Anthropic；+重试/失败收集/白名单清洗 |
| conversation_splitter.py | dataprep/conversation_splitter.py | +末尾非 assistant 样本过滤 |
| inspect_qwen_dataset.py | dataprep/inspect_dataset.py | 复用格式桥；返回形状归一化（版本漂移防御） |
| travel_assistant_funcall_fixed.py | agent/real_agent.py | 五工具路由；GeoAPI 动态查城（原 6 城硬编码退役） |
| tools/ | tools/ | geocode 加 city 约束 + **POI 距离检索**（原 geocode 查不了"机场"类词，92%→~100%） |
| rag-system/ | rag/ | 自建，MilvusClient 新 API；城市名启动缓存；关键词/RRF 暂缺（TODO） |
| train_qwen_full_finetune_last_assistant.py | train/train_full.py | 复用验货管线 |
| train_qwen_last_assistant_lora.py | train/train_lora.py | 与全参共享 SftDataset/collator |
| merge_lora_into_base.py | train/merge_lora.py | |
| test_qwen_infer.py | train/infer.py | 五工作流用例 + tool_call 解析判卷 |
| （无对应） | train/eval_test.py | **新增**：批量评测 + 错误分类 |
| （无对应） | dataprep/messages_bridge.py、agent/tool.py 工厂、smoke_gateway.py、watch_splitter.py、verify_import.py | **新增** |

---

## 4. 运行手册

**本地（Windows PowerShell，项目根）**
```powershell
python -X utf8 -m pytest -q                          # 全部测试（~75 个）
python -X utf8 -m rag.rag_api                        # RAG 服务（常驻 8010，另开终端）
python -X utf8 -m dataprep.generate_data             # 生成任务（一口气跑完三连，日期保鲜）
python -X utf8 -m dataprep.split_data
python -X utf8 -m dataprep.convert_data              # 真实转换（需 RAG 服务在线）
python -X utf8 -m dataprep.conversation_splitter     # 多轮拆分
python -X utf8 -m dataprep.inspect_dataset --index 4 # loss mask 肉眼验货
```

**服务器（bash，双 3090）**
```bash
export PYTHONNOUSERSITE=1                            # 隔离 ~/.local（环境纠缠教训）
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1 \
python -m train.train_full --model models/qwen3-0.6b --output_dir out/qwen3-ft \
    --max_seq_length 2048 --bf16                     # 全参（~182 步）
python -m train.train_lora  ...同参数...              # LoRA（3 epoch）
python -m train.merge_lora                           # adapter 合并
CUDA_VISIBLE_DEVICES=1 python -m train.infer --model out/qwen3-ft
CUDA_VISIBLE_DEVICES=1 python -m train.eval_test --model out/qwen3-ft
```

**环境要点**：本地 Windows（转换管线）与服务器 Linux（训练）双拷贝，**改完必须同步**；服务器 transformers 锁 `<5`（v5 删 warmup_ratio），配 `requirements.txt`；模型经 ModelScope 下载。

---

## 5. 目录索引

```
Demo/
├── PROGRESS.md                ← 本文件
├── .env / .env.example        ← 密钥（分段注释：来源/读取方/启用状态）
├── agent/    tool.py（Tool工厂）、real_agent.py（五工具路由+wrapper层）
├── dataprep/  generate/split/convert_data、conversation_splitter、
│              messages_bridge（格式桥）、inspect_dataset（mask验货）、
│              constant、watch_splitter（学习用观察脚本）
├── rag/      embedding_client、guide_corpus、import_travel_guides、
│              rag_api（Flask服务）、verify_import、milvus.db、语料在 data/travel_guides/
├── tools/    get_route（geocode+POI+city约束）、get_weather、get_hotel（LLM模拟+兜底）
├── mock/     mock_agent + drive（离线测试替身）
├── train/    train_full、train_lora、merge_lora、infer、eval_test
├── data/     train_multiturn.json（2901）、converted_data_train|test、tools.json、
│             travel_assistant_*.json
├── tests/    agent/ dataprep/ mock/ rag/ tools/（~75 个，全离线）
└── out/      eval_errors.json（模型产物在服务器）
```

---

## 6. 踩过的坑全集（按主题分组）

**Python 语言**
1. 函数内给全局变量**赋值**必须 `global` 声明（读和原地改不用）——rag_api 的 `llm` 永远是 None 事故
2. 跨序列化边界（写盘再读回）的对象只能比内容不能比身份（`is` 永远 False）
3. bound method 每次访问新建对象，`a.f is a.f` 为 False（测恢复用 `__func__`）
4. `zip` 是按位置配对序列，不是构造 dict；切片是浅的，共享可变元素要 `deepcopy`
5. monkeypatch 打"模块.名字"：`from time import sleep` 后补丁必须打导入者命名空间，否则测试真睡 6 秒

**测试方法**
6. 断言不变量（结构契约）而非实现细节；`as_completed` 顺序=完成顺序——断言集合别断言序列
7. 故障注入测失败路径（FlakyClient/假 build_fn），失败路径不测=白写
8. import 不许有副作用：convert_data 底部模块级执行 → pytest 收集期偷跑 8 分钟全量（`__main__` 守卫是必需品不是洁癖）

**环境与运维**
9. 模块级读环境变量的时序坑：必须在 load_dotenv 之后（函数内读最稳）
10. `python 脚本.py` 与 `python -m 包.模块` 的 sys.path 差异；裸 pytest 需 pyproject `pythonpath=["."]`
11. 三 shell 方言：bash `\` 续行 / PowerShell 反引号；`cp a b c dir/` vs `Copy-Item a,b -Destination`；本地/服务器双拷贝同步纪律
12. 共享服务器环境纠缠（conda env + `~/.local` 双层遮蔽）→ `PYTHONNOUSERSITE=1`；依赖版本漂移（transformers v5 删 warmup_ratio、apply_chat_template 返回形状变化）→ 锁版本 + requirements.txt + 边界归一化
13. 多 GPU 机器上 Trainer 自动 DataParallel（batch 翻倍、往别人占用的卡上挤）→ `CUDA_VISIBLE_DEVICES` 钉死单卡
14. OOM 显存算术：常驻=权重×4~5 倍；logits=序列长×词表×字节（4096×152k×4B=2.32GiB 与报错精确吻合）；解法优先级：砍 max_seq_length > expandable_segments > gradient_checkpointing
15. `trainer.save_model` 不存 tokenizer → 手动 `tokenizer.save_pretrained`（或复制基座分词器文件）

**API 与协议**
16. OpenAI 协议 `tool_calls[].function.arguments` 是 **JSON 字符串**不是 dict
17. `trust_env` 是 Session 属性不是 requests.post 参数；本地回环请求防代理劫持
18. milvus-lite：新进程检索前必须 `load_collection`；并发弱（服务 500，考虑串行化）；grpc "not implemented" 噪音无害
19. 预报类 API 只覆盖未来日期 → 数据集日期必须相对当前生成；和风/高德/adcode 三套城市编码体系不通用
20. 重跑通过≠没病：网络返回要校验（坏向量让 proto 序列化间歇性爆炸）；embedding 导入与查询必须同模型（第一铁律）

**评测**
21. 先审卷再信分：评测器也是代码也有 bug（"好吗"不在关键词表造成冤案）；贪心解码保证可复现；错题集人眼复查后才下结论

---

## 7. 已知遗留（低优先级）

- 城市表：呼和浩特重复、若干 ID 与和风官方错位（天津/济南/银川疑错位）
- RAG 关键词检索 + RRF 融合未实现（当前两级够用；升级 text-embedding-v4 时一并做）
- `embedding_client` 报错文案还是 DASHSCOPE；`OLLAMA_MODEL` 环境变量无代码读取（模型名硬编码）
- convert_data 里残留 TODO 注释；`inspect_dataset` 未加 `--all-assistants` 对比开关
- 全参需用修订版评测器重考一次，与 LoRA 严格同卷对比

---

## 8. 后续研究方向（从复刻到实验）

错误分类学已给出消融链的路标：
1. **追问类过采样/加权**（该反问不反问 7 错 → 数据侧根因）
2. **对抗性措辞**（"推荐路线"的旅行语境 vs 词面捷径，7 错）
3. **RAG 忠实性样本**（"黄山夜生活"类——模型自以为会 vs 该调工具，4 错）
4. 每改一版数据 → 重训 → 同卷评测，即完整消融实验
5. 更远处：全轨迹回放评测（用 test 数据的 glm 工具结果当环境逐轮判卷）、4B 规模复验 LoRA 优势

---

## 9. 给未来接手者的三句话

1. 跑任何东西前先 `pytest`；改完代码记得同步服务器（双拷贝）。
2. 每一层都要验证：mask 用眼看（inspect），行为用卷考（infer/eval），数字才可信。
3. 遇到"不可能的输出"先查上游返回类型，遇到"间歇性错误"找非确定性来源（线程顺序、网络抖移）——重跑通过不是证据。
