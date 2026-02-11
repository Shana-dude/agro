from fastapi import APIRouter
from pydantic import BaseModel
from .rag_pipeline import answer_question

router = APIRouter()

class Question(BaseModel):
    query: str

@router.post("/api/tomato-chat")
def chat(question: Question):
    response = answer_question(question.query)
    return {"answer": response}
