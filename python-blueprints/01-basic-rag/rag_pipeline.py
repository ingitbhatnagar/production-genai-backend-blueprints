import os
import logging
from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

# 1. Setup structured logging for operational visibility
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# 2. Schema Definition for deterministic LLM Output (The API contract)
class FactCheckResponse(BaseModel):
    is_supported: bool = Field(description="True if the context supports the statement, False otherwise.")
    confidence_score: float = Field(description="Confidence score between 0.0 and 1.0.")
    explanation: str = Field(description="Brief architectural reasoning behind the validation verdict.")

class SimpleRAGService:
    def __init__(self):
        load_dotenv()
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            logger.error("Initialization Failed: OPENAI_API_KEY is missing from environment variables.")
            raise ValueError("Missing critical configuration: OPENAI_API_KEY")
        
        # Initialize OpenAI & ChromaDB clients
        self.openai_client = OpenAI(api_key=self.api_key)
        self.chroma_client = chromadb.EphemeralClient() # In-memory vector DB for lean blueprint execution
        
        # Standardize on OpenAI embeddings
        self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=self.api_key,
            model_name="text-embedding-3-small"
        )
        
        # Initialize or fetch our vector store collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="enterprise_knowledge_base",
            embedding_function=self.embedding_fn
        )
        logger.info("RAG Service infrastructure initialized successfully.")

    def ingest_documents(self, documents: List[str], doc_ids: List[str]):
        """Ingests raw unstructured context data into the vector index."""
        try:
            logger.info(f"Ingesting {len(documents)} source chunks into vector index...")
            self.collection.add(documents=documents, ids=doc_ids)
            logger.info("Ingestion transaction completed.")
        except Exception as e:
            logger.error(f"Ingestion Transaction Failed: {str(e)}")
            raise

    def retrieve_context(self, query: str, max_results: int = 2) -> str:
        """Queries the vector index to retrieve the most semantically relevant text blocks."""
        logger.info(f"Executing semantic retrieval for query payload: '{query}'")
        results = self.collection.query(query_texts=[query], n_results=max_results)
        
        # Flatten retrieved list array safely
        flattened_context = " ".join(results['documents'][0]) if results['documents'] else ""
        return flattened_context

    def validate_statement(self, statement: str) -> FactCheckResponse:
        """RAG Execution Pipeline: Fetches context and prompts LLM for structured analysis."""
        # Step A: Query vector database for relevant data grounding
        context = self.retrieve_context(statement)
        
        if not context:
            logger.warning("Empty context retrieved. Proceeding to LLM with caution.")

        # Step B: Build structured system and user instructions
        system_instruction = "You are a rigid backend verification engine. Validate user statements using ONLY the provided context."
        user_instruction = f"Context:\n{context}\n\nStatement to validate: {statement}"

        try:
            logger.info("Dispatching context-grounded payload to OpenAI LLM...")
            # Use structured output parsing mode to enforce our strict Pydantic data schema
            completion = self.openai_client.beta.chat.completions.parse(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_instruction}
                ],
                response_format=FactCheckResponse
            )
            
            # The parsed response is guaranteed to match our Pydantic schema structure
            structured_verdict = completion.choices[0].message.parsed
            logger.info(f"Validation successful. Result: {structured_verdict.is_supported}")
            return structured_verdict

        except Exception as e:
            logger.error(f"LLM Gateway Execution Failed: {str(e)}")
            raise

# --- Simple Local Verification Engine ---
if __name__ == "__main__":
    # Mock Enterprise Run
    service = SimpleRAGService()
    
    # 1. Seed corporate data
    mock_data = [
        "Our core banking engine uses Java 21 with a thread-per-request model via Virtual Threads to optimize throughput.",
        "The legacy accounting service is scheduled for decommissioning in Q4 2026 and should not accept new API integrations."
    ]
    mock_ids = ["doc_001", "doc_002"]
    service.ingest_documents(mock_data, mock_ids)
    
    # 2. Test Execution
    test_query = "What Java version runs our core banking system?"
    verdict = service.validate_statement(test_query)
    
    print("\n--- PRODUCTION VERDICT OUTPUT ---")
    print(f"Is Supported: {verdict.is_supported}")
    print(f"Confidence: {verdict.confidence_score}")
    print(f"Explanation: {verdict.explanation}")
