
from dotenv import load_dotenv
from llama_index.llms.google_genai import GoogleGenAI
import os

# Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Connect to Gemini
llm = GoogleGenAI(
    model="gemini-3.5-flash-lite",
    api_key=api_key
)

# Send a simple test question
response = llm.complete("Explain what a semiconductor diode is in one sentence.")

print("Gemini response:")
print(response)
