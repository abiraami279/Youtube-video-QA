from fastapi import FastAPI, Query
from langchain.agents import initialize_agent, Tool
from backend.services.agent_services import fetch_transcript, qa
from langchain_openai import ChatOpenAI
import os
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Agentic YouTube QA API")



tools = [
    Tool(
        name="GetTranscript",
        func=fetch_transcript,
        description="Fetch the transcript of a YouTube video from the given URL."
    ),
    Tool(
        name="AskQuestion",
        func=qa,
        description="Answer a question about the YouTube video based on the transcript."
    )
]


llm = ChatOpenAI(
    model="gpt-4o-mini",
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent="zero-shot-react-description",
    verbose=True
)


@app.get("/agent")
def agentic_endpoint(url: str, question: str = ""):
    try:
        if not question.strip():
            # Directly call the transcript tool, bypassing LLM
            transcript = fetch_transcript(url)
            return {"response": transcript}
        else:
            prompt = f"Video URL: {url}\nQuestion: {question}"
            response = agent.run(prompt)
            return {"response": response}
    except Exception as e:
        return {"response": f"Error: {e}"}