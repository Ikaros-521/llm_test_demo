#Run the script to set up the server
from transformers import AutoProcessor, Glm4vForConditionalGeneration, BitsAndBytesConfig
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import base64
from PIL import Image
import io
# from bitsandbytes import BitsAndBytesConfig

model_path = "Rainnighttram/GLM-4.1V-9B-Thinking-bnb-4bit"

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

app = FastAPI()
model = Glm4vForConditionalGeneration.from_pretrained(
    model_path,
    device_map="auto",
    quantization_config=quantization_config
)
processor = AutoProcessor.from_pretrained(model_path, use_fast=True)

class CompletionRequest(BaseModel):
    prompt: str
    image: str | None = None
    max_tokens: int = 50

@app.post("/v1/completions")
async def generate_completion(request: CompletionRequest):
    messages = [{"role": "user", "content": [{"type": "text", "text": request.prompt}]}]
    if request.image:
        try:
            image_data = base64.b64decode(request.image)
            image = Image.open(io.BytesIO(image_data))

            messages[0]["content"].append({"type": "image", "image": image})
        except Exception as e:
            return {"error": f"Failed to process image: {str(e)}"}

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    inputs = {k: v.to(torch.bfloat16) if v.dtype.is_floating_point else v for k, v in inputs.items()}

    generated_ids = model.generate(**inputs, max_new_tokens=request.max_tokens)
    output_text = processor.decode(generated_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)

    return {"choices": [{"text": output_text}]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
