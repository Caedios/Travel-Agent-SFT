import json, uuid, threading, traceback
from contextlib import contextmanager
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

import util.common
from dataprep.constant import get_user_info_text, get_system_prompt
from mock.mock_agent import MockAgent, drive
from util.common import get_root

from agent.tool import create_tools
from agent.real_agent import AnthropicAgent

class DatasetConverter:
    def __init__(self, input_file, output_dir: str = "converted_datasets", use_real_agent: bool = False):
        # TODO: 参考上一轮讲解的 __init__ —— Path/mkdir/lock/5个共享状态
        self.use_real_agent = use_real_agent      # False=Mock 测试；True=真实 Anthropic API
        self.input_file = get_root() / "data" / input_file
        self.output_dir = get_root() / "data" / output_dir
        self.output_dir.mkdir(exist_ok=True)

        # 线程锁和进度跟踪
        self.lock = threading.Lock()
        self.processed_count = 0
        self.converted_data = []
        self.failed_items = []
        self.current_batch = 0
        self.total_count = 0
        self.progress_bar = None

        self.batch_size = 20          # 攒够多少条自动落盘（原来硬编码 20）
        self.tools = create_tools(get_root() / "data" / "tools.json", "anthropic")

        self._KEEP_KEYS = {
            "text": {"type", "text"},
            "tool_use": {"type", "id", "name", "input"},
            "tool_result": {"type", "tool_use_id", "content"},
        }

    def load_dataset(self) -> list[dict]:
        # TODO: open(encoding='utf-8') + json.load + 设置 total_count，异常返回 []
        try:
            with open(self.input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"成功加载 {len(data)} 条数据")
            self.total_count = len(data)
            return data
        except Exception as e:
            print(f"加载数据集失败: {e}")
            return []

    def convert_single_item(self, item):
        # TODO:
        # 1. assistant = MockAgent(item["用户名字"], item["用户所处城市"],
        #       f"{item['出发日期']}~{item['出发日期']}", item["起点坐标"])
        # 2. 拼 system_prompt（用户信息 + 工作流规则，可直接复制原文）
        # 3. messages = [system, user(用户问题)]
        # 4. self._process_tools_fixed(assistant, 用户问题, messages)
        # 5. 追问判断（阶段7再做）
        # 6. return {"conversation": messages}

        try:
            # 构建包含用户信息的系统提示词（Anthropic 的 system 是顶层参数）
            user_info_text = get_user_info_text(item)
            system_prompt = user_info_text + get_system_prompt()

            # 按标志位选择 Agent：接口一致，下游逻辑完全不用改
            common_args = (
                item["用户名字"],
                item["用户所处城市"],
                f"{item['出发日期']}~{item['出发日期']}",
                item["起点坐标"],
            )
            if self.use_real_agent:
                assistant = AnthropicAgent(
                    *common_args,
                    system=system_prompt,
                    tools=self.tools,           # 工厂已转成 Anthropic 格式
                )
            else:
                assistant = MockAgent(*common_args)

            messages, calls = self._process_tools_fixed(assistant, item["用户问题"])

            # 追问判断
            if item["是否追问"] == "是" and item["追问回答"]:
                # 找最后一条 assistant 消息
                last = next((m for m in reversed(messages) if m["role"] == "assistant"), None)

                # Anthropic 版：检查 content 里有没有 tool_use block
                has_tool_use = bool(
                    last and isinstance(last["content"], list)
                    and any(b.get("type") == "tool_use" for b in last["content"])
                )

                # 只有工作流1 + 首轮是纯文本反问（无工具调用）才续接
                if item["工作流"] == 1 and last and not has_tool_use:
                    # ★ 不用手动 append user 消息！drive → process_user_input 会自动追加
                    messages, more_calls = self._process_tools_fixed(assistant, item["追问回答"])
                    calls.extend(more_calls)


            return {
                "system": system_prompt,
                "messages": messages,
                "calls": calls,  # 调试/统计用，训练前剔除
            }

        except Exception as e:
            print(f"转换失败: {e}")

    def _process_tools_fixed(self, agent, user_input):
        """驱动完整工具链往返，拦截并记录工具调用"""
        with patched_call_function(agent) as calls:
            drive(agent, user_input)  # 历史写入 agent.conversation_history
        return agent.conversation_history, calls

    def _clean_messages(self, messages):
        """落盘前清洗：过滤 thinking 块 + 按白名单保留块字段"""
        out = []
        for m in messages:
            if not isinstance(m.get("content"), list):  # 纯字符串的 user 消息不动
                out.append(m)
                continue
            kept = []
            for b in m["content"]:
                if b.get("type") == "thinking":
                    continue
                keys = self._KEEP_KEYS.get(b.get("type"))
                if keys is None:  # 未知块类型：丢弃（可加 print 警告）
                    continue
                kept.append({k: b[k] for k in keys if k in b})
            if kept:
                out.append({**m, "content": kept})
        return out

    def save_batch(self, data, batch_num, clean_message=True):
        # TODO: 零填充文件名 + json.dump(ensure_ascii=False, indent=2)
        filename = f"converted_batch_{batch_num:03d}.json"
        filepath = self.output_dir / filename

        clean = [
            {
                "system": item["system"],
                "messages": (self._clean_messages(item["messages"])
                             if clean_message else item["messages"]),
            }
            for item in data
        ]

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(clean, f, ensure_ascii=False, indent=2)

        print(f"保存批次 {batch_num}: {len(clean)} 条 -> {filepath}")

    def update_progress(self):
        # TODO: 加锁 processed_count+=1 和 progress_bar.update(1)
        with self.lock:
            self.processed_count += 1
            if self.progress_bar:
                self.progress_bar.update(1)

    def convert_worker(self, items, thread_id):
        # TODO: 循环 convert_single_item → update_progress → 锁内 extend →
        #       每20条 save_batch(copy) + clear
        for item in items:
            # 单条转换（失败不中断整批）
            try:
                result = self.convert_single_item(item)
            except Exception as e:
                traceback.print_exc()
                print(f"线程 {thread_id} 处理失败: {e}")
                result = None

            # 每条只推进一次进度（成功失败都算）
            self.update_progress()

            # 共享状态的写操作必须加锁（阶段 8 上多线程时靠它）
            with self.lock:
                if result:
                    self.converted_data.append(result)
                else:
                    self.failed_items.append(item)

                if len(self.converted_data) >= self.batch_size:
                    self.current_batch += 1
                    self.save_batch(self.converted_data.copy(), self.current_batch)
                    self.converted_data.clear()

    def convert_dataset(self, num_threads=8):
        # TODO: load → 分片 → ThreadPoolExecutor → future.result() → 收尾保存
        print("开始转换数据集...")

        raw_data = self.load_dataset()
        if not raw_data:
            print("没有数据需要转换")
            return

        self.progress_bar = tqdm(total=self.total_count, desc="转换进度")

        try:
            # 分片：前 num_threads-1 片各 chunk_size，最后一片吃余数
            chunk_size = max(1, len(raw_data) // num_threads)
            threads_data = []
            for i in range(num_threads):
                start = i * chunk_size
                end = start + chunk_size if i < num_threads - 1 else len(raw_data)
                if start < len(raw_data):
                    threads_data.append(raw_data[start:end])

            print(f"数据分成 {len(threads_data)} 片，用 {len(threads_data)} 个线程并发")

            with ThreadPoolExecutor(max_workers=num_threads) as executor:
                futures = [
                    executor.submit(self.convert_worker, chunk, tid)
                    for tid, chunk in enumerate(threads_data)
                ]
                for future in futures:
                    future.result()  # 等待全部完成；未捕获的异常会在这里重新抛出

            # 收尾：保存不足一批的余数
            with self.lock:
                if self.converted_data:
                    self.current_batch += 1
                    self.save_batch(self.converted_data, self.current_batch)
                    self.converted_data.clear()

                if self.failed_items:
                    failed_path = self.output_dir / "failed_items.json"
                    with open(failed_path, "w", encoding="utf-8") as f:
                        json.dump(self.failed_items, f, ensure_ascii=False, indent=2)
                    print(f"⚠ {len(self.failed_items)} 条转换失败，已写入 {failed_path}")

        finally:
            self.progress_bar.close()  # 无论成功失败都关闭进度条

        print(f"转换完成！共处理 {self.processed_count} 条，生成 {self.current_batch} 个批次")
        print(f"输出目录: {self.output_dir}")

@contextmanager
def patched_call_function(agent):
    """
    猴补丁：拦截 agent.call_function，做去重 + 统计。
    退出 with 时自动恢复原方法（修复原项目'补丁未恢复导致嵌套'的 bug）。
    """
    original = agent.call_function
    records = {}  # call_key -> record（兼做去重表和缓存）
    ordered = []  # 按真实调用顺序

    def capture(name, arguments):
        # sort_keys=True：参数顺序不同但内容相同 → 视为同一调用
        key = f"{name}_{json.dumps(arguments, sort_keys=True)}"
        if key not in records:
            result = original(name, arguments)  # 真正执行工具
            records[key] = {
                "name": name,
                "arguments": arguments,
                "result": result,
            }
            ordered.append(records[key])
        return records[key]["result"]  # 重复调用直接返回缓存，不再执行

    agent.call_function = capture
    try:
        yield ordered
    finally:
        agent.call_function = original  # ★ 关键：恢复

if __name__ == "__main__":
    # converter = DatasetConverter("travel_assistant_train_dataset.json", "converted_data_train", use_real_agent=True)
    converter = DatasetConverter("travel_assistant_test_dataset.json", "converted_data_test", use_real_agent=True)
    # converter = DatasetConverter("travel_assistant_smoke.json", "trial_out", use_real_agent=True)
    converter.convert_dataset(num_threads=5)