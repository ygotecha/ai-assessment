import logging
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from functools import lru_cache

# --- Import Task 1 ---
from files_e_sol.task_1 import ConversationRAG as RAGTask1
from files_e_sol.task_1 import SAMPLE_HISTORY

# --- Import Task 2 ---
# Adjust the import path based on exactly where you saved main.py and config.py
try:
    from files_e_sol.main import main as run_task2_pipeline
    import files_e_sol.config as config
except ImportError:
    # Fallback if they are in the same directory as app.py
    from question_2.main import main as run_task2_pipeline
    from question_2 import config

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG & Agentic API",
    description="API endpoints for standard RAG chat and Multi-Agent Study Planner."
)


@app.get("/")
def read_root():
    return {"message": "Welcome to the API! Go to http://127.0.0.1:8000/docs to test the endpoints."}


# ---------------------------------------------------------
# Pydantic Models for Input Validation
# ---------------------------------------------------------
class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    response: str


# ---------------------------------------------------------
# Pipeline Wrappers & Singleton Loaders
# ---------------------------------------------------------
@lru_cache(maxsize=1)
def get_task1_pipeline() -> RAGTask1:
    logger.info("Initializing Task 1 Pipeline into cache...")
    return RAGTask1(history_data=SAMPLE_HISTORY)


class Task2Wrapper:
    """A simple wrapper to make Task 2 act like a pipeline object."""

    def generate_report(self, trigger_message: str) -> str:
        logger.info(f"Task 2 triggered with message: {trigger_message}")
        try:
            # 1. Run the Multi-Agent pipeline from main.py
            run_task2_pipeline()

            # 2. Read the generated report from the file path defined in config
            report_path = Path(config.REPORT_PATH)
            if report_path.exists():
                report_content = report_path.read_text(encoding="utf-8")
                return f"✅ Pipeline executed successfully!\n\n{report_content}"
            else:
                return "⚠️ Pipeline ran, but the report file was not found on disk."

        except Exception as e:
            logger.error(f"Task 2 Pipeline failed: {e}", exc_info=True)
            return f"❌ Error running study planner pipeline: {str(e)}"


@lru_cache(maxsize=1)
def get_task2_pipeline() -> Task2Wrapper:
    logger.info("Initializing Task 2 Wrapper...")
    return Task2Wrapper()


# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------
@app.post("/api/task1/chat", response_model=QueryResponse)
def chat_endpoint_task1(request: QueryRequest):
    """Endpoint for Task 1 (Standard Hybrid RAG)."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        pipeline = get_task1_pipeline()
        bot_response = pipeline.chat(request.query)
        return QueryResponse(response=bot_response)
    except Exception as e:
        logger.error(f"Error in Task 1 endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error processing the chat.")


@app.post("/api/task2/generate", response_model=QueryResponse)
def endpoint_task2(request: QueryRequest):
    """
    Endpoint for Task 2 (Agentic Study Planner).
    Pass any string in 'query' to trigger the PDF processing pipeline.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Trigger message cannot be empty.")

    try:
        pipeline = get_task2_pipeline()
        # We pass the query in case you eventually want to use it to specify the PDF name!
        bot_response = pipeline.generate_report(request.query)
        return QueryResponse(response=bot_response)
    except Exception as e:
        logger.error(f"Error in Task 2 endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error running Task 2.")