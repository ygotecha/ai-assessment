import logging
from dataclasses import dataclass
from typing import List, Optional
import ollama
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from sentence_transformers import CrossEncoder

# Configure logging for production
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("faiss").setLevel(logging.WARNING)
logging.getLogger("faiss.loader").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


@dataclass
class RAGConfig:
    """Configuration for the RAG Pipeline."""
    window_size: int = 5
    overlap: int = 1
    embedding_model: str = "all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "llama3.2"
    retriever_k: int = 3
    ensemble_weights: List[float] = None

    def __post_init__(self):
        if self.ensemble_weights is None:
            self.ensemble_weights = [0.5, 0.5]


class ConversationRAG:
    """A production-ready RAG pipeline using FAISS, BM25, and CrossEncoder."""

    def __init__(self, history_data: List[str], config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self.history_data = history_data

        logger.info("Initializing ConversationRAG pipeline...")
        try:
            self.chunks = self._create_sliding_window_chunks()
            self.documents = [Document(page_content=chunk) for chunk in self.chunks]

            # Initialize Encoders and Retrievers
            self._setup_retrievers()

            # Initialize CrossEncoder for Re-ranking
            logger.info(f"Loading CrossEncoder model: {self.config.cross_encoder_model}")
            self.cross_encoder = CrossEncoder(self.config.cross_encoder_model)

            logger.info("Pipeline initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {e}")
            raise

    def _create_sliding_window_chunks(self) -> List[str]:
        """Creates overlapping chunks from the conversation history."""
        step = self.config.window_size - self.config.overlap
        chunks = []
        for i in range(0, len(self.history_data), step):
            chunk = self.history_data[i: i + self.config.window_size]
            if chunk:
                chunks.append("\n".join(chunk))

        logger.info(
            f"Created {len(chunks)} chunks using window_size={self.config.window_size}, overlap={self.config.overlap}")
        return chunks

    def _setup_retrievers(self) -> None:
        """Sets up FAISS, BM25, and the Ensemble retriever."""
        logger.info(f"Loading Embedding model: {self.config.embedding_model}")
        embeddings = HuggingFaceEmbeddings(model_name=self.config.embedding_model)

        logger.info("Building FAISS Vector Store...")
        vector_store = FAISS.from_documents(self.documents, embeddings)
        faiss_retriever = vector_store.as_retriever(search_kwargs={"k": self.config.retriever_k})

        logger.info("Building BM25 Retriever...")
        bm25_retriever = BM25Retriever.from_documents(self.documents)
        bm25_retriever.k = self.config.retriever_k

        logger.info("Combining into Ensemble Retriever...")
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, faiss_retriever],
            weights=self.config.ensemble_weights
        )

    def _build_prompt(self, query: str, context: str) -> str:
        """Constructs the strict RAG prompt."""
        return f"""You are a retrieval bot. Your only job is to repeat information from the CONTEXT below.

    STRICT RULES:
    - You may ONLY mention items, places, or facts that are explicitly written in the CONTEXT.
    - Do NOT add, invent, or infer anything not present word-for-word in the CONTEXT.
    - If the answer is in the CONTEXT, extract and rephrase it using only those words.
    - Don't explain your reasoning. Do not reference the context explicitly. Just answer.
    - Find relevant information from the context and then answer. 
    - If the CONTEXT has no relevant information, say exactly: "I'm sorry, I don't have information on that."

    CONTEXT:
    {context}

    USER: {query}
    BOT (use only words and facts from the CONTEXT above):"""


    def chat(self, query: str) -> str:
        """Executes the full retrieval, re-ranking, and generation pipeline."""
        if not query or not query.strip():
            return "Please provide a valid query."

        try:
            # 1. Hybrid Retrieval
            initial_docs = self.hybrid_retriever.invoke(query)
            doc_texts = list({doc.page_content for doc in initial_docs})

            if not doc_texts:
                logger.debug("No documents retrieved from hybrid retriever.")
                return "I don't have information on that in my records."

            # 2. Re-ranking
            pairs = [[query, text] for text in doc_texts]
            scores = self.cross_encoder.predict(pairs)
            scored_docs = zip(scores, doc_texts)
            sorted_docs = sorted(scored_docs, key=lambda x: x[0], reverse=True)

            # Take top 1 document
            top_docs = [doc for score, doc in sorted_docs[:1]]
            context = "\n".join(top_docs)

            logger.debug(f"Top Re-Ranked Context:\n{context}")

            # 3. Generation via Ollama
            prompt = self._build_prompt(query, context)
            response = ollama.chat(
                model=self.config.llm_model,
                messages=[{'role': 'user', 'content': prompt}]
            )

            return response['message']['content']

        except ollama.ResponseError as e:
            logger.error(f"Ollama API Error: {e}")
            return "I am currently experiencing issues connecting to my language model."
        except Exception as e:
            logger.error(f"Unexpected error during chat processing: {e}", exc_info=True)
            return "An internal error occurred while processing your request."


SAMPLE_HISTORY = [
        "1: User: Hi there! How are you doing today? | Bot: Hello! I'm doing great, thank you! How can I assist you today?",
        "2: User: What's the weather like today in New York? | Bot: Today in New York, it's sunny with a slight chance of rain.",
        "3: User: Great! Do you have any good lunch suggestions? | Bot: Sure! How about trying a new salad recipe?",
        "4: User: That sounds healthy. Any specific recipes? | Bot: You could try a quinoa salad with avocado and chicken.",
        "5: User: Sounds delicious! I'll try it. What about dinner? | Bot: For dinner, you could make grilled salmon with vegetables.",
        "6: User: Thanks for the suggestions! Any dessert ideas? | Bot: How about a simple fruit salad or yogurt with honey?",
        "7: User: Perfect! Now, what are some good exercises? | Bot: You can try a mix of cardio and strength training exercises.",
        "8: User: Any specific recommendations for cardio? | Bot: Running, cycling, and swimming are all excellent cardio exercises.",
        "9: User: I'll start with running. Can you recommend any books? | Bot: 'Atomic Habits' by James Clear is a highly recommended book.",
        "10: User: I'll check it out. What hobbies can I take up? | Bot: You could explore painting, hiking, or learning a new instrument.",
        "11: User: Hiking sounds fun! Any specific trails? | Bot: There are great trails in the Rockies and the Appalachian Mountains.",
        "12: User: I'll plan a trip. What about indoor activities? | Bot: Indoor activities like reading, cooking, or playing board games.",
        "13: User: Nice! Any good board games? | Bot: Settlers of Catan and Ticket to Ride are both excellent choices.",
        "14: User: I'll try them out. Any movie recommendations? | Bot: 'Inception' and 'The Matrix' are must watch movies.",
        "15: User: I love those movies! Any TV shows? | Bot: 'Breaking Bad' and 'Stranger Things' are very popular.",
        "16: User: Great choices! What about podcasts? | Bot: 'How I Built This' and 'The Daily' are very informative.",
        "17: User: Thanks! What are some good travel destinations? | Bot: Paris, Tokyo, and Bali are amazing travel spots.",
        "18: User: I'll add them to my list. Any packing tips? | Bot: Roll your clothes to save space and use packing cubes.",
        "19: User: That's helpful! What about travel insurance? | Bot: Always get travel insurance for safety and peace of mind.",
        "20: User: Thanks for the tips! Any last advice? | Bot: Just enjoy your journey and make the most out of your experiences."
    ]

# ==========================================
# CLI Interface / Entry Point
# ==========================================
if __name__ == "__main__":


    # Change logger level to WARNING if you want to hide info logs in CLI
    logger.setLevel(logging.WARNING)

    print("\n--- RAG Session Started (Sliding Window + Hybrid + Re-Ranker) ---")
    print("Loading models... Please wait.")

    # Instantiate the RAG system
    rag_system = ConversationRAG(history_data=SAMPLE_HISTORY)

    print("\nModels loaded successfully! (Type 'exit' or 'quit' to end the chat)\n")

    while True:
        try:
            user_input = input("User: ")

            if user_input.lower() in ['exit', 'quit']:
                print("Bot: Goodbye!")
                break

            bot_response = rag_system.chat(user_input)
            print(f"Bot: {bot_response}\n")

        except KeyboardInterrupt:
            print("\nBot: Goodbye!")
            break