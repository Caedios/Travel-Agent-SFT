"""Qwen3-0.6B 全参微调（last-assistant loss）——Anthropic 数据版
数据管线复用 dataprep/inspect_dataset.py（已肉眼验货）

CPU 冒烟（2 步验证循环，非真训练）：
python -X utf8 -m dataprep.train_full --max_steps 2
"""
import argparse
import json

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, set_seed)

from util.common import get_root
get_root()

from dataprep.inspect_dataset import build_sample   # ★ 复用已验货的管线


class SftDataset(Dataset):
    """train_multiturn.json → 张量样本（逐条惰性构造，避免一次性 tokenize 2901 条）"""

    def __init__(self, path, tokenizer, max_seq_length):
        with open(path, encoding="utf-8") as f:
            self.items = json.load(f)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        input_ids, mask = build_sample(
            self.items[idx], self.tokenizer, self.max_seq_length,
            only_last_assistant=True)
        labels = [tid if m else -100 for tid, m in zip(input_ids, mask)]
        return {"input_ids": input_ids, "labels": labels}


def make_collator(pad_id):
    def collate(features):
        from torch.nn.utils.rnn import pad_sequence
        seqs = [torch.tensor(f["input_ids"]) for f in features]
        labs = [torch.tensor(f["labels"]) for f in features]
        input_ids = pad_sequence(seqs, batch_first=True, padding_value=pad_id)
        labels = pad_sequence(labs, batch_first=True, padding_value=-100)
        lens = torch.tensor([len(s) for s in seqs])
        attention_mask = (torch.arange(input_ids.size(1))[None, :]
                          < lens[:, None]).long()      # 按真实长度置 1
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "labels": labels}
    return collate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str,
                        default=str(get_root() / "data" / "train_multiturn.json"))
    parser.add_argument("--model", type=str,
                        default=str(get_root() / "models" / "qwen3-0.6b"))
    parser.add_argument("--output_dir", type=str, default=str(get_root() / "out" / "qwen3-ft"))
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--max_steps", type=int, default=-1)     # 冒烟用
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model)
    dataset = SftDataset(args.train_file, tokenizer, args.max_seq_length)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,       # 有效 batch = 16（原项目同款）
        learning_rate=2e-5,
        num_train_epochs=1.0,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=5,
        save_strategy="no",                   # 冒烟不存 checkpoint；真训练改 steps
        max_steps=args.max_steps,
        bf16=args.bf16,
        report_to=[],
        remove_unused_columns=False,
        seed=42,
    )

    trainer = Trainer(model=model, args=training_args,
                      train_dataset=dataset,
                      data_collator=make_collator(tokenizer.pad_token_id))
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("完成，模型在:", args.output_dir)