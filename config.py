"""Project API configuration.

Secrets are loaded from .env or the process environment so config.py can stay
free of hard-coded API keys.
"""
import os

from dotenv import load_dotenv


load_dotenv()


LLM_CONFIG = {
    "api_key": os.getenv("LLM_API_KEY", ""),
    "model_name": os.getenv("LLM_MODEL_NAME", "deepseek-v4-flash"),
    "base_url": os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
    "temperature": float(os.getenv("LLM_TEMPERATURE", "0.7")),
    "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "8192")),
    "thinking_type": os.getenv("LLM_THINKING_TYPE", "disabled"),
}


MEM0_CONFIG = {
    "api_key": os.getenv("MEM0_API_KEY", ""),
}


MEMORY_CONFIG = {
    "default_user_id": os.getenv("MEDIX_USER_ID", "local_user"),
    "compaction_message_threshold": int(os.getenv("MEMORY_COMPACTION_MESSAGES", "30")),
    "compaction_char_threshold": int(os.getenv("MEMORY_COMPACTION_CHARS", "12000")),
    "recent_turns": int(os.getenv("MEMORY_RECENT_TURNS", "3")),
    "summary_max_chars": int(os.getenv("MEMORY_SUMMARY_MAX_CHARS", "1800")),
}
