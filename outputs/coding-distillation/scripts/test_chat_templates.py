from transformers import AutoTokenizer

models = [
    "Qwen/Qwen3.5-4B",
    "tiiuae/Falcon3-3B-Instruct",
    "Qwen/Qwen3-1.7B",
    "tiiuae/Falcon3-1B-Instruct"
]

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello, write python code."},
    {"role": "assistant", "content": "print('hello')"}
]

for m in models:
    tok = AutoTokenizer.from_pretrained(m, trust_remote_code=True)
    print(f"\n==================== {m} ====================")
    try:
        if "Qwen3.5" in m:
            res = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)
        else:
            res = tok.apply_chat_template(messages, tokenize=False)
        print("Formatted message:\n", repr(res))
        print("EOS token:", tok.eos_token, "EOS token ID:", tok.eos_token_id)
    except Exception as e:
        print("Error:", e)
