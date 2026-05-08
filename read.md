Task 1: RAG Chatbot
This project implements a production-ready Retrieval-Augmented Generation (RAG) pipeline. It allows a user to chat with a local AI model that strictly answers questions based on a provided conversation history.

🚀 Key Features
Hybrid Retrieval: Combines exact keyword matching (BM25) with semantic meaning (FAISS) for highly accurate search results.
Advanced Re-ranking: Uses a Cross-Encoder (ms-marco-MiniLM-L-6-v2) to score and select the absolute best piece of context.
Anti-Hallucination Guardrails: Employs a strict system prompt to ensure the LLM only uses facts present in the retrieved context.
Sliding Window Chunking: Breaks the conversation history into overlapping chunks so context is never lost.
Local Processing: Runs entirely locally using Ollama and HuggingFace models.

🛠️ Tech Stack
LLM: Llama 3.2 (via Ollama)
Embeddings: all-MiniLM-L6-v2 (HuggingFace)
Vector Store: FAISS
Framework: LangChain

⚙️ How It Works
Chunking: The provided chat history is split into overlapping windows of 5 lines.
Retrieval: When a user asks a question, the Ensemble Retriever fetches the best matches using both FAISS and BM25.
Re-Ranking: The Cross-Encoder scores the retrieved documents and passes only the top 1 document to the LLM.
Generation: Llama 3.2 reads the strict prompt and the retrieved context, and generates a factual response.

💻 How to Run
1. Prerequisites:
pip install langchain langchain-community langchain-huggingface langchain-core faiss-cpu sentence-transformers ollama

2. Start Ollama:
ollama pull llama3.2
ollama run llama3.2

3. Run the Chatbot:
Execute the Python script to start the interactive terminal chat
python main.py
(Type exit or quit to end the session)


-------------------------------------------------------------------------------------------------------------------
Task 2: Multi-Agent AI Study Planner
This project is an automated, agentic workflow that reads a course syllabus (PDF) and generates a comprehensive 30-day study strategy. It uses a sequence of specialized AI agents to break down the material, rank its importance, and create a targeted learning plan.

🚀 Key Features
Multi-Agent Architecture: Uses five distinct AI agents, each with a single, specialized responsibility.
Smart Prioritization: Calculates topic importance using a hybrid approach (keyword frequency heuristics + LLM judgment).
Automated Scheduling: Distributes topics across a 30-day timeline based on their calculated weight, including dedicated revision days.
Targeted Practice: Automatically generates recall, application, and critical-thinking exam questions for the highest-priority topics.
Local RAG Pipeline: Extracts, chunks, and retrieves syllabus content using a local embedding model and a vector database.

🤖 The Agent Pipeline
PDF Processor: Extracts text from the syllabus, creates semantic chunks, and stores them in a vector database.
Topic Decomposer: Reads the text and breaks the curriculum down into structured topics and subtopics.
Importance Evaluator: Scores each topic from 1 to 10 to determine if it is High, Medium, or Low priority.
Study Planner: Allocates specific study days to each topic based on its importance score.
Question Generator: Creates 5 specific practice questions for the top 10 most critical topics.
Report Generator: Compiles everything into a clean, easy-to-read Markdown file.

🛠️ Tech Stack
LLM: Llama 3.2 (via Ollama)
Embeddings: all-MiniLM-L6-v2 (Sentence Transformers)
Vector Database: ChromaDB
PDF Extraction: PyPDF

💻 How to Run
1. Install Dependencies:
Ensure your virtual environment is active, then run:
pip install -r requirements.txt

2. Prepare the PDF:
Place your target syllabus PDF in the project folder and ensure it is named correctly in your config.py file.

3. Run the Pipeline:
Execute the main script to trigger the agents:
python main.py
(Once completed, the agents will generate a file named study_plan_report.md in your folder!)


