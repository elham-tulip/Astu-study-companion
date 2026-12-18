
import os
import ast
import operator
import hashlib
import threading
import uuid

from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pypdf import PdfReader

from sqlalchemy import text
from database import engine

from llama_index.core import (
    StorageContext,
    load_index_from_storage,
    PromptTemplate,
    SimpleDirectoryReader,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.tools import FunctionTool
from llama_index.core.llms import ChatMessage

from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI


# --------------------------------------------------
# 1. ENVIRONMENT
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY was not found in your .env file."
    )


# --------------------------------------------------
# 2. GEMINI MODELS
# --------------------------------------------------

embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    api_key=api_key
)

llm = GoogleGenAI(
    model="gemini-3.5-flash-lite",
    api_key=api_key
)


# --------------------------------------------------
# 3. LOAD EXISTING VECTOR INDEX
# --------------------------------------------------

storage_context = StorageContext.from_defaults(
    persist_dir="./storage"
)

index = load_index_from_storage(
    storage_context,
    embed_model=embed_model
)


# --------------------------------------------------
# 4. LECTURE TUTOR PROMPT
# --------------------------------------------------

qa_prompt = PromptTemplate(
    """
You are ASTU Study Companion, a personal academic tutor.

Your main responsibility is to teach students using their
uploaded lecture materials.

INSTRUCTIONS:

1. Explain concepts in beginner-friendly language.
2. Follow the order of the lecture material.
3. Do not skip important definitions, formulas, diagrams,
   examples, or explanations.
4. Explain why each step is performed when solving problems.
5. Define symbols and explain units.
6. Break down worked examples step by step.
7. Include useful examination tips where appropriate.
8. Use clean Markdown formatting.
9. Format mathematical expressions using LaTeX.
10. Do not invent information that is not supported by
    the provided lecture context.
11. If the lecture does not contain the requested
    information, clearly say so.
12. Do not pretend that you found something in the
    lecture when the context does not support it.

Lecture context:

{context_str}

Student question:

{query_str}

Answer:
"""
)


# --------------------------------------------------
# 5. QUERY ENGINE
# --------------------------------------------------

query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=8,
    text_qa_template=qa_prompt
)


# --------------------------------------------------
# 6. DIRECTORIES AND LOCKS
# --------------------------------------------------

DATA_DIR = Path("./data")
DATA_DIR.mkdir(exist_ok=True)

index_lock = threading.Lock()

session_lock = threading.Lock()

MAX_HISTORY_MESSAGES = 20

LOCAL_USER_EMAIL = "local-dev@astu-study-companion.local"


# --------------------------------------------------
# 7. DATABASE HELPERS
# --------------------------------------------------

def get_local_user_id():

    with engine.connect() as connection:

        user_id = connection.execute(
            text("""
                SELECT id
                FROM users
                WHERE email = :email
            """),
            {"email": LOCAL_USER_EMAIL}
        ).scalar_one_or_none()

    if user_id is None:
        raise HTTPException(
            status_code=500,
            detail="Local development user was not found."
        )

    return user_id


def parse_conversation_id(value):

    try:
        return uuid.UUID(value) if value else uuid.uuid4()

    except (ValueError, TypeError, AttributeError):
        return uuid.uuid4()


# --------------------------------------------------
# 8. LECTURE SEARCH TOOL
# --------------------------------------------------

def search_lectures(question: str) -> str:
    """
    Search the student's uploaded lecture documents
    and return relevant lecture information.
    """

    with index_lock:
        response = query_engine.query(question)

    answer = str(response)

    source_information = []

    for source_node in response.source_nodes:

        metadata = source_node.node.metadata or {}

        file_name = metadata.get(
            "file_name",
            "Unknown file"
        )

        page_label = metadata.get(
            "page_label",
            "Unknown page"
        )

        source_information.append(
            f"File: {file_name}, Page: {page_label}"
        )

    if source_information:

        sources = "\n".join(
            sorted(set(source_information))
        )

    else:
        sources = "No source information available."

    return (
        f"LECTURE INFORMATION:\n{answer}\n\n"
        f"LECTURE SOURCES:\n{sources}"
    )


# --------------------------------------------------
# 9. SAFE CALCULATOR TOOL
# --------------------------------------------------

ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def evaluate_expression(node):
    """
    Safely evaluate mathematical expressions using
    Python's AST instead of eval().
    """

    if isinstance(node, ast.Constant):

        if type(node.value) not in (int, float):
            raise ValueError("Only numbers are allowed.")

        return node.value

    if isinstance(node, ast.BinOp):

        operation = ALLOWED_OPERATORS.get(
            type(node.op)
        )

        if operation is None:
            raise ValueError("Unsupported operation.")

        left = evaluate_expression(node.left)
        right = evaluate_expression(node.right)

        if isinstance(node.op, ast.Pow):

            if abs(right) > 1000:
                raise ValueError(
                    "Exponent is too large."
                )

        return operation(left, right)

    if isinstance(node, ast.UnaryOp):

        operation = ALLOWED_OPERATORS.get(
            type(node.op)
        )

        if operation is None:
            raise ValueError("Unsupported operation.")

        return operation(
            evaluate_expression(node.operand)
        )

    raise ValueError("Invalid mathematical expression.")


def calculate(expression: str) -> str:
    """
    Calculate a mathematical expression safely.
    Supports +, -, *, /, **, %, // and parentheses.
    """

    try:

        if len(expression) > 200:
            raise ValueError("Expression is too long.")

        tree = ast.parse(
            expression,
            mode="eval"
        )

        result = evaluate_expression(tree.body)

        return (
            f"Expression: {expression}\n"
            f"Result: {result}"
        )

    except ZeroDivisionError:

        return "Error: Division by zero is not allowed."

    except Exception as error:

        return f"Calculation error: {error}"


# --------------------------------------------------
# 10. REGISTER AGENT TOOLS
# --------------------------------------------------

lecture_tool = FunctionTool.from_defaults(
    fn=search_lectures,
    name="search_lectures",
    description=(
        "Search uploaded lecture PDFs for academic "
        "information. Use this whenever the student asks "
        "about their uploaded lectures, course materials, "
        "examples, exercises, or lecture-specific topics."
    )
)

calculator_tool = FunctionTool.from_defaults(
    fn=calculate,
    name="calculate",
    description=(
        "Perform mathematical calculations accurately. "
        "Use this tool when the student requests numerical "
        "calculations or arithmetic."
    )
)

agent_tools = [
    lecture_tool,
    calculator_tool
]

tools_by_name = {
    "search_lectures": lecture_tool,
    "calculate": calculator_tool
}


# --------------------------------------------------
# 11. AGENT INSTRUCTIONS
# --------------------------------------------------

AGENT_INSTRUCTIONS = """
You are ASTU Study Companion, an intelligent academic
assistant.

You have access to two tools:

1. search_lectures
   Searches the student's uploaded lecture documents.

2. calculate
   Performs mathematical calculations.

YOUR DECISION-MAKING RULES:

LECTURE QUESTIONS:
- When the student asks about uploaded lectures,
  course materials, examples, exercises, or topics
  from their study documents, use search_lectures.
- Base lecture-specific answers on the retrieved
  information.
- Do not invent lecture content.
- If the retrieved information is insufficient,
  explain the limitation.

GENERAL KNOWLEDGE:
- For general questions unrelated to uploaded
  lecture materials, answer directly.
- Do not unnecessarily search the lecture documents.

CALCULATIONS:
- Use calculate for numerical calculations.
- Explain the result clearly.
- Do not invent calculation results.

COMBINED QUESTIONS:
- If a question requires lecture information and
  calculations, use the appropriate tools.

CONVERSATION:
- Remember the previous messages in the current
  conversation.
- Understand follow-up questions using context.
- Never mix information from different sessions.

TEACHING STYLE:
- Be clear, organized, and beginner-friendly.
- Explain concepts step by step.
- Use clean Markdown and readable mathematical
  expressions.
"""


# --------------------------------------------------
# 12. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="ASTU Study Companion API"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------------------------
# 13. REQUEST MODELS
# --------------------------------------------------

class QuestionRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000
    )

    session_id: str | None = None


# --------------------------------------------------
# 14. HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "ASTU Study Companion API is running."
    }


# --------------------------------------------------
# 15. AGENT ASK ENDPOINT WITH POSTGRESQL MEMORY
# --------------------------------------------------

@app.post("/ask")
def ask_question(request: QuestionRequest):

    user_id = get_local_user_id()

    conversation_id = parse_conversation_id(
        request.session_id
    )

    try:

        # ------------------------------------------
        # A. LOAD OR CREATE CONVERSATION
        # ------------------------------------------

        with engine.begin() as connection:

            conversation_exists = connection.execute(
                text("""
                    SELECT id
                    FROM conversations
                    WHERE id = :conversation_id
                    AND user_id = :user_id
                """),
                {
                    "conversation_id": conversation_id,
                    "user_id": user_id
                }
            ).scalar_one_or_none()

            if conversation_exists is None:

                connection.execute(
                    text("""
                        INSERT INTO conversations
                        (id, user_id, title)
                        VALUES
                        (:id, :user_id, 'New Chat')
                    """),
                    {
                        "id": conversation_id,
                        "user_id": user_id
                    }
                )

            # --------------------------------------
            # B. RESTORE PREVIOUS MESSAGES
            # --------------------------------------

            previous_rows = connection.execute(
                text("""
                    SELECT role, content
                    FROM messages
                    WHERE conversation_id = :conversation_id
                    ORDER BY created_at DESC
                    LIMIT :message_limit
                """),
                {
                    "conversation_id": conversation_id,
                    "message_limit": MAX_HISTORY_MESSAGES
                }
            ).fetchall()

            previous_rows = list(
                reversed(previous_rows)
            )

            previous_history = [
                ChatMessage(
                    role=row.role,
                    content=row.content
                )
                for row in previous_rows
            ]

            # --------------------------------------
            # C. SAVE USER MESSAGE
            # --------------------------------------

            connection.execute(
                text("""
                    INSERT INTO messages
                    (conversation_id, role, content)
                    VALUES
                    (:conversation_id, 'user', :content)
                """),
                {
                    "conversation_id": conversation_id,
                    "content": request.question
                }
            )

            # --------------------------------------
            # D. SET CONVERSATION TITLE
            # --------------------------------------

            connection.execute(
                text("""
                    UPDATE conversations
                    SET title = :title,
                        updated_at = NOW()
                    WHERE id = :conversation_id
                    AND user_id = :user_id
                    AND title = 'New Chat'
                """),
                {
                    "title": request.question[:60],
                    "conversation_id": conversation_id,
                    "user_id": user_id
                }
            )

        # ------------------------------------------
        # E. BUILD GEMINI CHAT HISTORY
        # ------------------------------------------

        chat_history = [
            ChatMessage(
                role="system",
                content=AGENT_INSTRUCTIONS
            )
        ]

        chat_history.extend(previous_history)

        chat_history.append(
            ChatMessage(
                role="user",
                content=request.question
            )
        )

        # ------------------------------------------
        # F. RUN GEMINI TOOL-CALLING AGENT
        # ------------------------------------------

        for _ in range(4):

            response = llm.chat_with_tools(
                agent_tools,
                chat_history=chat_history
            )

            chat_history.append(response.message)

            tool_calls = llm.get_tool_calls_from_response(
                response,
                error_on_no_tool_call=False
            )

            # Gemini has produced its final answer.
            if not tool_calls:

                final_message = response.message

                break

            # Execute requested tools.
            for tool_call in tool_calls:

                print(
                    "AGENT TOOL CALL:",
                    tool_call.tool_name,
                    tool_call.tool_kwargs
                )

                selected_tool = tools_by_name.get(
                    tool_call.tool_name
                )

                if selected_tool is None:

                    raise ValueError(
                        f"Unknown tool: {tool_call.tool_name}"
                    )

                output = selected_tool.call(
                    **tool_call.tool_kwargs
                )

                print("TOOL RESULT:", output)

                # Send the tool result back to Gemini.
                chat_history.append(
                    ChatMessage(
                        role="tool",
                        content=str(output),
                        additional_kwargs={
                            "tool_call_id": tool_call.tool_id
                        }
                    )
                )

        else:

            # If four tool rounds finish without a final
            # answer, ask Gemini to produce its response.

            final_response = llm.chat(chat_history)

            final_message = final_response.message

        # ------------------------------------------
        # G. SAVE ASSISTANT RESPONSE
        # ------------------------------------------

        answer = final_message.content or ""

        with engine.begin() as connection:

            connection.execute(
                text("""
                    INSERT INTO messages
                    (conversation_id, role, content)
                    VALUES
                    (:conversation_id, 'assistant', :content)
                """),
                {
                    "conversation_id": conversation_id,
                    "content": answer
                }
            )

            connection.execute(
                text("""
                    UPDATE conversations
                    SET updated_at = NOW()
                    WHERE id = :conversation_id
                """),
                {
                    "conversation_id": conversation_id
                }
            )

        # ------------------------------------------
        # H. RETURN ANSWER TO FRONTEND
        # ------------------------------------------

        return {
            "question": request.question,
            "answer": answer,
            "sources": [],
            "mode": "agent",
            "session_id": str(conversation_id)
        }

    except Exception as error:

        print("AGENT ERROR:", str(error))

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# 16. GET ALL CONVERSATIONS
# --------------------------------------------------

@app.get("/conversations")
def get_conversations():

    user_id = get_local_user_id()

    with engine.connect() as connection:

        rows = connection.execute(
            text("""
                SELECT id, title, updated_at
                FROM conversations
                WHERE user_id = :user_id
                ORDER BY updated_at DESC
            """),
            {
                "user_id": user_id
            }
        ).fetchall()

    conversations = [
        {
            "id": str(row.id),
            "title": row.title,
            "updated_at": row.updated_at
        }
        for row in rows
    ]

    return {
        "conversations": conversations
    }


# --------------------------------------------------
# 17. GET ONE CONVERSATION
# --------------------------------------------------

@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):

    user_id = get_local_user_id()

    try:

        conversation_uuid = uuid.UUID(
            conversation_id
        )

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID."
        )

    with engine.connect() as connection:

        conversation = connection.execute(
            text("""
                SELECT id
                FROM conversations
                WHERE id = :conversation_id
                AND user_id = :user_id
            """),
            {
                "conversation_id": conversation_uuid,
                "user_id": user_id
            }
        ).scalar_one_or_none()

        if conversation is None:

            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

        rows = connection.execute(
            text("""
                SELECT role, content, created_at
                FROM messages
                WHERE conversation_id = :conversation_id
                ORDER BY created_at ASC
            """),
            {
                "conversation_id": conversation_uuid
            }
        ).fetchall()

    return {
        "conversation_id": str(conversation_uuid),
        "messages": [
            {
                "role": row.role,
                "content": row.content,
                "created_at": row.created_at
            }
            for row in rows
        ]
    }


# --------------------------------------------------
# 18. DELETE A CONVERSATION
# --------------------------------------------------

@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str):

    user_id = get_local_user_id()

    try:

        conversation_uuid = uuid.UUID(
            conversation_id
        )

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID."
        )

    with engine.begin() as connection:

        result = connection.execute(
            text("""
                DELETE FROM conversations
                WHERE id = :conversation_id
                AND user_id = :user_id
            """),
            {
                "conversation_id": conversation_uuid,
                "user_id": user_id
            }
        )

    return {
        "deleted": result.rowcount > 0
    }


# --------------------------------------------------
# 19. PDF UPLOAD ENDPOINT
# --------------------------------------------------

@app.post("/upload")
async def upload_files(
    files: list[UploadFile] = File(...)
):

    global query_engine

    results = {
        "uploaded": [],
        "skipped": [],
        "failed": []
    }

    splitter = SentenceSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    for uploaded_file in files:

        saved_path = None

        try:

            # --------------------------------------
            # A. CHECK FILE EXTENSION
            # --------------------------------------

            original_name = Path(
                uploaded_file.filename or ""
            ).name

            if not original_name.lower().endswith(".pdf"):

                results["failed"].append({
                    "filename": original_name,
                    "reason": "Only PDF files are supported."
                })

                continue

            # --------------------------------------
            # B. READ UPLOADED FILE
            # --------------------------------------

            contents = await uploaded_file.read()

            if not contents:

                results["failed"].append({
                    "filename": original_name,
                    "reason": "The file is empty."
                })

                continue

            # --------------------------------------
            # C. CHECK DUPLICATE FILES
            # --------------------------------------

            file_hash = hashlib.sha256(
                contents
            ).hexdigest()

            duplicate = False

            for existing_file in DATA_DIR.glob("*.pdf"):

                existing_hash = hashlib.sha256(
                    existing_file.read_bytes()
                ).hexdigest()

                if existing_hash == file_hash:

                    duplicate = True

                    break

            if duplicate:

                results["skipped"].append({
                    "filename": original_name,
                    "reason": (
                        "This PDF has already been uploaded."
                    )
                })

                continue

            # --------------------------------------
            # D. VALIDATE PDF
            # --------------------------------------

            try:

                pdf_reader = PdfReader(
                    BytesIO(contents)
                )

                if pdf_reader.is_encrypted:

                    results["failed"].append({
                        "filename": original_name,
                        "reason": (
                            "Encrypted PDFs are not supported."
                        )
                    })

                    continue

                if len(pdf_reader.pages) == 0:

                    results["failed"].append({
                        "filename": original_name,
                        "reason": (
                            "The PDF contains no pages."
                        )
                    })

                    continue

                extracted_text = "".join(
                    page.extract_text() or ""
                    for page in pdf_reader.pages
                )

                if not extracted_text.strip():

                    results["failed"].append({
                        "filename": original_name,
                        "reason": (
                            "No extractable text was found in this PDF."
                        )
                    })

                    continue

            except Exception as pdf_error:

                results["failed"].append({
                    "filename": original_name,
                    "reason": f"Invalid PDF: {pdf_error}"
                })

                continue

            # --------------------------------------
            # E. PREPARE FILE PATH
            # --------------------------------------

            saved_path = DATA_DIR / original_name

            if saved_path.exists():

                saved_path = DATA_DIR / (
                    f"{Path(original_name).stem}_"
                    f"{file_hash[:8]}.pdf"
                )

            # --------------------------------------
            # F. SAVE ORIGINAL PDF
            # --------------------------------------

            saved_path.write_bytes(contents)

            # --------------------------------------
            # G. READ PDF USING LLAMAINDEX
            # --------------------------------------

            documents = SimpleDirectoryReader(
                input_files=[str(saved_path)]
            ).load_data()

            # --------------------------------------
            # H. SPLIT DOCUMENT INTO NODES
            # --------------------------------------

            nodes = splitter.get_nodes_from_documents(
                documents
            )

            if not nodes:

                saved_path.unlink(missing_ok=True)

                results["failed"].append({
                    "filename": original_name,
                    "reason": (
                        "No document chunks were created."
                    )
                })

                continue

            # --------------------------------------
            # I. INSERT NODES INTO VECTOR INDEX
            # --------------------------------------

            with index_lock:

                index.insert_nodes(nodes)

                index.storage_context.persist(
                    persist_dir="./storage"
                )

                # Refresh the global query engine.
                query_engine = index.as_query_engine(
                    llm=llm,
                    similarity_top_k=8,
                    text_qa_template=qa_prompt
                )

            # --------------------------------------
            # J. REPORT SUCCESS
            # --------------------------------------

            results["uploaded"].append({
                "filename": original_name,
                "pages": len(pdf_reader.pages),
                "chunks": len(nodes)
            })

        except Exception as error:

            # Remove an incomplete file if processing failed.
            if saved_path and saved_path.exists():

                saved_path.unlink(missing_ok=True)

            results["failed"].append({
                "filename": uploaded_file.filename,
                "reason": str(error)
            })

        finally:

            await uploaded_file.close()

    return {
        "message": "Upload processing completed.",
        "results": results
    }
