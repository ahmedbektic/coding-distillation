import torch
from transformers import AutoTokenizer, DataCollatorForSeq2Seq

tok = AutoTokenizer.from_pretrained("tiiuae/Falcon3-1B-Instruct")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

collator = DataCollatorForSeq2Seq(tokenizer=tok, pad_to_multiple_of=8, return_tensors="pt")
sample_batch = [
    {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, -100, 3]},
    {"input_ids": [1, 2, 3, 4, 5], "attention_mask": [1, 1, 1, 1, 1], "labels": [-100, -100, 3, 4, 5]},
]
out = collator(sample_batch)
print("Padded input_ids shape:", out["input_ids"].shape)
print("Padded labels shape:", out["labels"].shape)
print("Padded labels[0]:", out["labels"][0])
assert out["labels"][0][3].item() == -100, "Padding in labels must be -100!"
print("DataCollatorForSeq2Seq works as expected!")
