"""Project API configuration.

Secrets are loaded from .env or the process environment so config.py can stay
free of hard-coded API keys.
"""
import os

from dotenv import load_dotenv


load_dotenv()


LLM_CONFIG = {
    "api_key": os.getenv("LLM_API_KEY", ""),
    "model_name": os.getenv("LLM_MODEL_NAME", "glm-4.5-air"),
    "base_url": os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
    "temperature": float(os.getenv("LLM_TEMPERATURE", "0.7")),
    "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "8192")),
}


MEM0_CONFIG = {
    "api_key": os.getenv("MEM0_API_KEY", ""),
}
