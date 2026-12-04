"""Qwen3 LoRA 微调（last-assistant loss）
与 train_full.py 共享数据管线——同一份数据喂两种训练法，唯一的变量是方法本身

冒烟：python -X utf8 -m dataprep.train_lora --max_steps 2
"""
import argparse

from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, set_seed)

from util.common import get_root
get_root()

from train.train_full import SftDataset, make_collator   # ★ 共享已验证管线


def build_lora_model(base_model, r=32, alpha=64, dropout=0.05):
    """冻结基座，往 7 个投影层注入低秩可训练增量"""
    lora_cfg = LoraConfig(
        r=r,                       # 秩：增量的容量上限
        lora_alpha=alpha,          # 缩放系数，实际强度 = alpha/r = 2
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        # qwen transformer 块的全部 7 个线性投影：注意力 4 个 + MLP 3 个（原项目同款）
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()   # 启动会打印可训练占比，预期 <1%
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str,
                        default=str(get_root() / "data" / "train_multiturn.json"))
    parser.add_argument("--model", type=str,
                        default=str(get_root() / "models" / "qwen3-0.6b"))
    parser.add_argument("--output_dir", type=str, default=str(get_root() / "out" / "qwen3-lora"))
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = build_lora_model(AutoModelForCausalLM.from_pretrained(args.model))
    dataset = SftDataset(args.train_file, tokenizer, args.max_seq_length)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,     # LoRA 版有效 batch = 8
        learning_rate=2e-4,                # ★ 全参的 10 倍
        num_train_epochs=3.0,              # ★ 多训 3 轮
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=5,
        save_strategy="no",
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
    trainer.save_model(args.output_dir)    # ★ 只存 adapter（几十 MB）
    tokenizer.save_pretrained(args.output_dir)
    print("LoRA adapter 保存在:", args.output_dir)