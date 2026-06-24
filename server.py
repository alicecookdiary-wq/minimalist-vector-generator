import os
import uuid
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# 加載 .env 檔案中的 API Key
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("未找到 OpenAI API Key，請在 .env 檔案中設置。")

app = FastAPI()

# 允許前端跨域請求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 定義你的特定美學風格提示詞
STYLE_PROMPT_PRESET = """
Craft a minimalist vector art illustration of the requested object. The style must be 'Premium Japanese Minimalism mixed with Contemporary Tech Shimmer.'

Key visual elements:
- Clean, precise, continuous vector lines.
- Pure cream white (#FAF8F5) background.
- Main shapes in a soft matte texture, using a subtle oat glow (#C5B4A5) and warm oat colors.
- Very subtle, floating geometric grid lines in the background (#DFD3C1 at 25% opacity).
- Soft, sophisticated glow effects (tech shimmer) on key edges, not overdone.
- Use the provided color palette: Main text/shapes in steady hojicha color (#4A443F), sub-elements in texture wood gray (#A39990), with very fine border lines (#EFEAE4).
- The overall feeling should be tranquil, high-end, clean, and technologically advanced but gentle. No photographic realism. Pure vector illustration.
"""

class GenerateRequest(BaseModel):
    item: str

@app.post("/generate-vector")
async def generate_vector(request: GenerateRequest):
    item_name = request.item.strip()
    if not item_name:
        raise HTTPException(status_code=400, detail="Please enter an item name.")

    # 融合用戶輸入與風格 Prompt
    final_prompt = f"{STYLE_PROMPT_PRESET}\n\nThe object to illustrate is: {item_name}."

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {OPENAI_API_KEY}"
    }

    # 調用 OpenAI DALL-E 3 接口
    payload = {
        "model": "dall-e-3",
        "prompt": final_prompt,
        "n": 1,
        "size": "1024x1024", # 可選: "1024x1792" for portrait, "1792x1024" for landscape
        "quality": "standard",
        "response_format": "url" # 先獲取 URL，再下載
    }

    try:
        response = requests.post("https://api.openai.com/v1/images/generations", headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        image_url = result['data'][0]['url']

        # 可選: 在後端下載圖片並保存，防止 URL 過期
        # 这里直接回傳 URL 供前端展示和下載
        return {"item": item_name, "image_url": image_url}

    except requests.exceptions.RequestException as e:
        print(f"Error calling OpenAI API: {e}")
        raise HTTPException(status_code=500, detail="Error generating image.")
    except (KeyError, IndexError) as e:
        print(f"Error parsing OpenAI response: {e}")
        raise HTTPException(status_code=500, detail="Invalid response from image generation service.")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)