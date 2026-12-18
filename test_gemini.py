
from dotenv import load_dotenv
import os

# Load variables from .env
load_dotenv()

# Read the Gemini API key
api_key = os.getenv("GEMINI_API_KEY")

# Check whether the key exists
if api_key:
    print("Gemini API key loaded successfully!")
else:
    print("API key not found. Check your .env file.")
