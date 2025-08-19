from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_openai.chat_models import ChatOpenAI
from langchain.output_parsers import PydanticOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

class ReviewAnalysis(BaseModel):
    product_name: str
    summary: str
    positive_points: list[str]
    negative_points: list[str]

class AnalyzeReviewRequest(BaseModel):
    product_id: str

@app.get("/")
def read_root():
    return {"message": "Hello, FastAPI with LangChain!"}

@app.post("/analyze-review")
async def analyze_review(request: AnalyzeReviewRequest):
    product_id = request.product_id
    file_path = os.path.join("data", f"{product_id}.txt")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="No Product Review Found")
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    # Prepare cleaned system message for LLM
    system_message = (
        "You are an expert product review analyst. "
        "Extract the following from the provided product reviews: "
        "product_name, summary, positive_points (list), negative_points (list). "
        "If positive_points or negative_points are not found, return an empty list for them. "
        "Respond ONLY with a valid JSON object using these keys: product_name, summary, positive_points, negative_points."
    )
    # Setup LangChain LLM and parser
    parser = PydanticOutputParser(pydantic_object=ReviewAnalysis)
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise HTTPException(status_code=500, detail="OpenAI API key not set.")
    llm = ChatOpenAI(api_key=openai_api_key, temperature=0, model="gpt-4-1106-preview")
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": content}
    ]
    # Chain LLM and parser for structured output
    try:
        llm_response = llm.invoke(messages)
        try:
            result = parser.invoke(llm_response)
        except Exception:
            # Fallback: return raw LLM output if parsing fails
            return {"raw_output": llm_response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM call failed: {str(e)}")
    return result
