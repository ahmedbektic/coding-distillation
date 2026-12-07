import inspect
from transformers import TrainingArguments

params = inspect.signature(TrainingArguments.__init__).parameters
print("Warmup params:", [p for p in params if "warm" in p])
print("LR scheduler params:", [p for p in params if "sched" in p])
