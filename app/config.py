import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")
CONVERSATION_HISTORY_TOKEN_BUDGET = int(
    os.getenv("CONVERSATION_HISTORY_TOKEN_BUDGET", "4000")
)

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing in .env file")

if not GEMINI_MODEL:
    raise ValueError("GEMINI_MODEL is missing in .env file")
