"""把 LoRA 增量合并回基座，产出独立可用的完整模型
CUDA_VISIBLE_DEVICES=1 python -m train.merge_lora
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from util.common import get_root
get_root()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str,
                        default=str(get_root() / "models" / "qwen3-0.6b"))
    parser.add_argument("--adapter_path", type=str,
                        default=str(get_root() / "out" / "qwen3-lora"))
    parser.add_argument("--output_dir", type=str,
                        default=str(get_root() / "out" / "qwen3-lora-merged"))
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    print("加载基座...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16)

    print("挂载 adapter...")
    lora_model = PeftModel.from_pretrained(model, args.adapter_path,
                                           is_trainable=False)

    print("合并中（把 BA 增量算进权重，卸掉脚手架）...")
    merged = lora_model.merge_and_unload()

    merged.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)      # 原项目这行写得对，教训它早知道
    print("完成:", args.output_dir)


if __name__ == "__main__":
    main()