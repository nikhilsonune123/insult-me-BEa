from fastapi import FastAPI
from dotenv import load_dotenv
import os
from fastapi.middleware.cors import CORSMiddleware
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
print("app created")
def get_agent():
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.7
    )

    checkpointer = MemorySaver()

    return create_agent(
        model=llm,
        tools=[],
        system_prompt="""
        This chat is called - 'Insult me!'
        Ask 3 questions, then analyze behaviour.
        Keep tone funny, short, Indian English.
        """,
        checkpointer=checkpointer
    )

@app.get("/")
def health():
    print("health check")
    return {"status": "API is running"}

@app.post("/chat")
def chat(req: dict):
    print("request received")

    agent = get_agent()

    res = agent.invoke(
        {"messages": [req["message"]]},
        {"configurable": {"thread_id": "1"}}
    )

    return {"response": res["messages"][-1].content}