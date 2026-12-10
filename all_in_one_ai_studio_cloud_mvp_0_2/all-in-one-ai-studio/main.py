import os
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="All-in-One AI Studio", version="0.2.0")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

MODELS = [
    {"id": "openai/gpt-oss-120b", "name": "GPT OSS 120B", "description": "Powerful general-purpose model"},
    {"id": "openai/gpt-oss-20b", "name": "GPT OSS 20B", "description": "Faster lightweight model"},
    {"id": "llama-3.3-70b-versatile", "name": "Llama 3.3 70B", "description": "General-purpose assistant"},
]

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    model: str = "openai/gpt-oss-120b"
    history: list[dict] = Field(default_factory=list)

@app.get("/")
async def home():
    return FileResponse(BASE_DIR / "static" / "index.html")

@app.get("/api/health")
async def health():
    return {"status": "ok", "app": "All-in-One AI Studio", "version": "0.2.0", "api_key_configured": bool(os.getenv("GROQ_API_KEY"))}

@app.get("/api/models")
async def models():
    return {"models": MODELS}

@app.post("/api/chat")
async def chat(payload: ChatRequest, x_access_code: Optional[str] = Header(default=None)):
    required_code = os.getenv("APP_ACCESS_CODE")
    if required_code and x_access_code != required_code:
        raise HTTPException(status_code=401, detail="Invalid access code")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="AI service is not configured. Add GROQ_API_KEY in your hosting environment.")
    allowed = {m["id"] for m in MODELS}
    if payload.model not in allowed:
        raise HTTPException(status_code=400, detail="Selected model is not enabled")
    messages = [{"role": "system", "content": "You are All-in-One AI Studio, a helpful, accurate assistant. Reply in the user's language."}]
    for item in payload.history[-16:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            messages.append({"role": role, "content": content[:20000]})
    messages.append({"role": "user", "content": payload.message})
    try:
        async with httpx.AsyncClient(timeout=90) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": payload.model, "messages": messages, "temperature": 0.7},
            )
        if response.status_code >= 400:
            try:
                detail = response.json().get("error", {}).get("message", "AI provider request failed")
            except Exception:
                detail = "AI provider request failed"
            raise HTTPException(status_code=502, detail=detail)
        data = response.json()
        return {"reply": data["choices"][0]["message"]["content"], "model": payload.model}
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="The AI service took too long. Please try again.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=502, detail="Could not connect to the AI service.")
