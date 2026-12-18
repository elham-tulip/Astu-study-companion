
import os

from dotenv import load_dotenv
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import StorageContext
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

# 1. Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found in .env")

# 2. Load lecture PDF
documents = SimpleDirectoryReader(
    input_dir="data"
).load_data()

# 3. Split lecture into chunks
splitter = SentenceSplitter(
    chunk_size=500,
    chunk_overlap=50
)
nodes = splitter.get_nodes_from_documents(documents)

print("Documents loaded:", len(documents))
print("Chunks created:", len(nodes))

# 4. Configure Gemini embeddings
embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    api_key=api_key
)

# 5. Create a local LlamaIndex vector store
storage_context = StorageContext.from_defaults()

# 6. Generate embeddings and build the index
index = VectorStoreIndex(
    nodes,
    storage_context=storage_context,
    embed_model=embed_model
)

# 7. Save the knowledge base permanently
storage_context.persist(persist_dir="./storage")

print("\nKnowledge base created successfully!")
print("Documents:", len(documents))
print("Chunks:", len(nodes))
print("Saved location: ./storage")
