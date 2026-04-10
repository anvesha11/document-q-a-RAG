from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Required — app will refuse to start if these are missing
    GEMINI_API_KEY: str
    PINECONE_API_KEY: str

    # Optional with sensible defaults
    VECTOR_DB_API_KEY: str = ""
    VECTOR_DB_ENV: str = "us-east-1"
    VECTOR_INDEX_NAME: str = "company-docs"

    # Model names (not from env, but centralised here)
    EMBED_MODEL: str = "gemini-embedding-001"
    GENERATION_MODEL: str = "gemini-3-flash-preview"

    # Auth — leave empty to disable API key check (dev mode)
    APP_API_KEY: str = ""


# Single instance — imported everywhere
config = AppConfig()

# Re-export flat names for backwards compat with existing imports
GEMINI_API_KEY = config.GEMINI_API_KEY
PINECONE_API_KEY = config.PINECONE_API_KEY
VECTOR_DB_API_KEY = config.VECTOR_DB_API_KEY
VECTOR_DB_ENV = config.VECTOR_DB_ENV
VECTOR_INDEX_NAME = config.VECTOR_INDEX_NAME
EMBED_MODEL = config.EMBED_MODEL
GENERATION_MODEL = config.GENERATION_MODEL