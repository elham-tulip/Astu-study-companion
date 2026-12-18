
from dotenv import load_dotenv
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
import os

# Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Initialize Gemini embedding model
embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    api_key=api_key
)

# Convert a sentence into an embedding
text = "A semiconductor diode allows current to flow in one direction."

embedding = embed_model.get_text_embedding(text)

# Display the results
print("Embedding generated successfully!")
print("Vector dimensions:", len(embedding))
print("First 10 values:", embedding[:10])
