from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
from agent import app as agent_app
from langchain_core.messages import HumanMessage, AIMessage
import uvicorn

app = FastAPI(title="Task Assistant API",
             description="API for the Task Assistant Agent",
             version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    user_id: str = "default"

class ChatResponse(BaseModel):
    response: str
    metadata: Dict[str, Any] = {}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/chat", response_model=ChatResponse)
async def chat(chat_request: ChatRequest):
    try:
        # Convert messages to the format expected by the agent
        messages = []
        for msg in chat_request.messages:
            if msg.role == "user":
                messages.append(HumanMessage(content=msg.content))
            else:
                messages.append(AIMessage(content=msg.content))
        
        # Get the last user message
        if not messages or not any(isinstance(m, HumanMessage) for m in messages):
            raise HTTPException(status_code=400, detail="No user message found in the conversation")
        
        # Invoke the agent
        result = agent_app.invoke({"messages": messages})
        
        # Get the last assistant message
        assistant_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
        if not assistant_messages:
            raise HTTPException(status_code=500, detail="No response from the agent")
        
        return ChatResponse(
            response=assistant_messages[-1].content,
            metadata={"message_id": str(id(assistant_messages[-1]))}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def start():
    """Start the FastAPI server"""
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

if __name__ == "__main__":
    start()
