import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct"

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("loading model...")
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32,low_cpu_mem_usage=True)
model.eval()
print("model loaded.")

messages =[
    {
        "role": "system",
        "content": "You are a helpful AI assistant."
    },
    {
        "role": "user",
        "content": "Write a python function to add two numbers."
    }
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(text, return_tensors="pt")

print("Generating response...")

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=False
    )

generated_token = outputs[0][inputs["input_ids"].shape[1]:]

response = tokenizer.decode(
    generated_token,
    skip_special_tokens=True
)

print("Response:")
print(response)