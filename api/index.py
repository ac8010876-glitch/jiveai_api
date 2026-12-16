import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types
import httpx
from urllib.parse import quote
from fastapi.responses import Response
app = FastAPI()

# Allows your JIVEAI website and mobile app to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Securely loads your secret key from Vercel
API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY)

# Stores temporary conversation memory for each user
chat_memory = {}

class ChatRequest(BaseModel):
    user_id: str = "default_user"
    message: str

class ResetRequest(BaseModel):
    user_id: str = "default_user"

@app.get("/")
def home():
    return {"status": "JIVEAI API is online and running fast!"}

@app.post("/chat")
def chat_with_jiveai(request: ChatRequest):
    if not API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is missing on the server.")

    # Create a memory list for new users
    if request.user_id not in chat_memory:
        chat_memory[request.user_id] = []

    # Add the user's new message to their memory
    chat_memory[request.user_id].append(
        types.Content(role="user", parts=[types.Part.from_text(text=request.message)])
    )

    # Keep only the last 10 messages so responses stay super fast
    recent_history = chat_memory[request.user_id][-10:]

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=recent_history,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are JIVEAI, a fast, accurate, and intelligent AI assistant "
                    "created by Shaurya Chaurasia. Give clear, helpful, and factually "
                    "accurate answers."
                ),
                temperature=0.7,
            )
        )

        # Save JIVEAI's answer into memory for the next turn
        chat_memory[request.user_id].append(
            types.Content(role="model", parts=[types.Part.from_text(text=response.text)])
        )

        return {"reply": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class ImageRequest(BaseModel):
    prompt: str

@app.post("/generate-image")
def generate_image(request: ImageRequest):
    pollinations_key = os.environ.get("POLLINATIONS_API_KEY")

    if not pollinations_key:
        raise HTTPException(
            status_code=500,
            detail="POLLINATIONS_API_KEY is missing."
        )

    if not request.prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter an image prompt."
        )

    image_url = (
        "https://gen.pollinations.ai/image/"
        + quote(request.prompt)
        + "?model=flux&width=1024&height=1024"
    )

    try:
        result = httpx.get(
            image_url,
            headers={
                "Authorization": f"Bearer {pollinations_key}"
            },
            timeout=120
        )
        result.raise_for_status()

        return Response(
            content=result.content,
            media_type=result.headers.get(
                "content-type", "image/jpeg"
            )
        )

    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail="Image generation provider returned an error."
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Image generation failed. Please try again."
        )

@app.post("/reset")
def reset_memory(request: ResetRequest):
    chat_memory[request.user_id] = []
    return {"status": "Chat memory cleared!"}
