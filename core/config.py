from dotenv import load_dotenv
import os

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
VECTOR_DB_API_KEY = os.getenv("VECTOR_DB_API_KEY")
VECTOR_DB_ENV = os.getenv("VECTOR_DB_ENV", "us-east-1")
VECTOR_INDEX_NAME = os.getenv("VECTOR_INDEX_NAME", "company-docs")
EMBED_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3-flash-preview"
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")