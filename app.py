import torch

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

Model_ID = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(Model_ID)

model = AutoModelForCausalLM.from_pretrained(
    Model_ID,
    dtype=torch.float32,
    low_cpu_mem_usage=True
)

model.eval()

print("Model loaded successfully.")

app = FastAPI(
    title="Hugging Face API",
    description="A simple API for interacting with Hugging Face models",
    version="1.0.0")


class ChatRequest(BaseModel):
    prompt:str
    max_token:int = 150
    
@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "The API is running successfully."}

@app.post("/generate")
async def generate(request: ChatRequest):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant."
        },
        {
            "role": "user",
            "content": request.prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt")

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=request.max_token,
            do_sample=False
        )

    generated_token = outputs[0][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        generated_token,
        skip_special_tokens=True
    )

    return {"response": response}