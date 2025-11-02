from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

dataset = load_dataset("json", data_files="veggie_cooking_sft_instruct_uk_100.jsonl", split="train")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Phi-3.5-mini-instruct-bnb-4bit",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    lora_alpha=32,
    lora_dropout=0,
    bias="none",
    random_state=3407,
    use_gradient_checkpointing="unsloth",
)

def formatting_func(examples):
    def one(example):
        instr = (example.get("instruction") or "").strip()
        inp   = (example.get("input") or "").strip()
        out   = (example.get("output") or "").strip()
        if inp:
            return (
                f"### Instruction:\n{instr}\n\n"
                f"### Input:\n{inp}\n\n"
                f"### Response:\n{out}"
            )
        else:
            return (
                f"### Instruction:\n{instr}\n\n"
                f"### Response:\n{out}"
            )

    # Batched: dict of lists
    if isinstance(examples.get("instruction"), list):
        n = len(examples["instruction"])
        texts = []
        for i in range(n):
            ex = {
                "instruction": examples.get("instruction", [None]*n)[i],
                "input":       examples.get("input",       [None]*n)[i],
                "output":      examples.get("output",      [None]*n)[i],
            }
            texts.append(one(ex))
        return texts

    # Single example: dict of strings
    return [one(examples)]


trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    tokenizer=tokenizer,
    formatting_func=formatting_func,   # 👈 provide batched func
    max_seq_length=2048,
    args=SFTConfig(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        max_steps=60,
        logging_steps=1,
        output_dir="outputs",
        optim="adamw_8bit",
        num_train_epochs=3,
    ),
)
trainer.train()

model.save_pretrained_gguf("finetuned_veggie_model", tokenizer, quantization_method="q4_k_m", maximum_memory_usage=0.5)
