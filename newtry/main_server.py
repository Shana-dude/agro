from fastapi import FastAPI
from chatbot_rag.routes import router
from chatbot_rag.rag_pipeline import setup_rag
import os

app = FastAPI()

# Always rebuild index (for now)
setup_rag()

app.include_router(router)
