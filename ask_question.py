
import os

from dotenv import load_dotenv
from llama_index.core import (
    StorageContext,
    load_index_from_storage,
    PromptTemplate,
)
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI


# 1. Load API key from .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found in .env")


# 2. Configure Gemini embedding model
embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    api_key=api_key
)


# 3. Configure Gemini language model
llm = GoogleGenAI(
    model="gemini-3.5-flash-lite",
    api_key=api_key
)


# 4. Load the saved knowledge base
storage_context = StorageContext.from_defaults(
    persist_dir="./storage"
)

index = load_index_from_storage(
    storage_context,
    embed_model=embed_model
)


# 5. Create our custom tutor prompt
qa_prompt = PromptTemplate(
    """
    You are ASTU Study Companion, a helpful university tutor.

    Answer the student's question using ONLY the provided lecture context.

    Instructions:
    1. Explain concepts in simple, beginner-friendly language.
    2. Give accurate and complete answers.
    3. Include formulas and explain their symbols when relevant.
    4. Use examples when they help understanding.
    5. If the context does not contain the answer, say:
       "This information was not found in the uploaded lecture."
    6. Do not invent information.

    Lecture context:
    {context_str}

    Student's question:
    {query_str}

    Answer:
    """
)


# 6. Create the question-answering engine
query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=3,
    text_qa_template=qa_prompt
)


# 7. Ask the student a question
print("\nHello! I am your ASTU Study Companion.")

question = input("\nAsk a question about your lecture: ")

response = query_engine.query(question)


# 8. Display the answer
print("\nANSWER:")
print(response)


# 9. Display source citations with PDF page numbers
print("\nSOURCES:")

for i, source in enumerate(response.source_nodes, start=1):
    page = source.node.metadata.get("page_label", "Unknown")
    filename = source.node.metadata.get("file_name", "Unknown")

    print(f"\nSource {i}: {filename}, Page {page}")
    print(source.node.text[:500])
