
import { useCallback, useEffect, useRef, useState } from "react";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

import "katex/dist/katex.min.css";
import "./App.css";

const API_URL = "http://localhost:8000";

function createSessionId() {
  return crypto.randomUUID();
}

function getConversationId(conversation) {
  return (
    conversation.conversation_id ||
    conversation.session_id ||
    conversation.id
  );
}

function getConversationTitle(conversation) {
  return conversation.title || conversation.name || "New conversation";
}

function App() {
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [selectedFiles, setSelectedFiles] = useState([]);

  const [isLoading, setIsLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isHistoryLoading, setIsHistoryLoading] = useState(true);
  const [deletingId, setDeletingId] = useState(null);

  const [uploadResult, setUploadResult] = useState("");
  const [error, setError] = useState("");
  const [historyError, setHistoryError] = useState("");

  const [conversations, setConversations] = useState([]);
  const [sessionId, setSessionId] = useState(createSessionId);

  const fileInputRef = useRef(null);
  const chatEndRef = useRef(null);

  const scrollToBottom = useCallback(() => {
    requestAnimationFrame(() => {
      chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
    });
  }, []);

  const loadConversations = useCallback(async () => {
    setIsHistoryLoading(true);
    setHistoryError("");

    try {
      const response = await fetch(`${API_URL}/conversations`);
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Could not load chat history.");
      }

      const items = Array.isArray(data)
        ? data
        : data.conversations || [];

      setConversations(items);
    } catch (err) {
      console.error("History loading error:", err);
      setHistoryError(
        "Chat history is not available yet. The PostgreSQL history endpoints must be enabled in the backend."
      );
    } finally {
      setIsHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    loadConversations();
  }, [loadConversations]);

  const handleFileChange = (event) => {
    const files = Array.from(event.target.files || []);

    const pdfFiles = files.filter(
      (file) =>
        file.type === "application/pdf" ||
        file.name.toLowerCase().endsWith(".pdf")
    );

    if (pdfFiles.length !== files.length) {
      setError("Only PDF files are allowed.");
    } else {
      setError("");
    }

    if (pdfFiles.length > 0) {
      setSelectedFiles((previous) => [...previous, ...pdfFiles]);
    }

    event.target.value = "";
  };

  const removeFile = (indexToRemove) => {
    setSelectedFiles((previous) =>
      previous.filter((_, index) => index !== indexToRemove)
    );
  };

  const handleUpload = async () => {
    if (selectedFiles.length === 0 || isUploading) return;

    setIsUploading(true);
    setError("");
    setUploadResult("Uploading your PDF files...");

    try {
      const formData = new FormData();

      selectedFiles.forEach((file) => {
        formData.append("files", file);
      });

      const response = await fetch(`${API_URL}/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Failed to upload PDF files.");
      }

      const results = data.results || {};
      const uploaded = results.uploaded || [];
      const skipped = results.skipped || [];
      const failed = results.failed || [];

      const parts = [];

      if (uploaded.length) {
        parts.push(`${uploaded.length} PDF file(s) uploaded`);
      }

      if (skipped.length) {
        parts.push(`${skipped.length} file(s) skipped`);
      }

      if (failed.length) {
        parts.push(`${failed.length} file(s) failed`);
      }

      setUploadResult(
        parts.join(". ") || data.message || "Upload completed."
      );

      setSelectedFiles([]);
    } catch (err) {
      console.error("Upload error:", err);
      setError(err.message || "Something went wrong while uploading.");
      setUploadResult("");
    } finally {
      setIsUploading(false);
    }
  };

  const handleSend = async () => {
    const userQuestion = question.trim();

    if (!userQuestion || isLoading) return;

    const userMessage = {
      role: "user",
      content: userQuestion,
    };

    setMessages((previous) => [...previous, userMessage]);
    setQuestion("");
    setError("");
    setUploadResult("");
    setIsLoading(true);

    scrollToBottom();

    try {
      const response = await fetch(`${API_URL}/ask`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question: userQuestion,
          session_id: sessionId,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Failed to get an answer.");
      }

      if (data.session_id) {
        setSessionId(data.session_id);
      }

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: data.answer || "I couldn't generate an answer.",
        },
      ]);

      await loadConversations();
    } catch (err) {
      console.error("Question error:", err);

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: `I couldn't complete that request. ${
            err.message || "Please check that the backend is running."
          }`,
        },
      ]);
    } finally {
      setIsLoading(false);
      scrollToBottom();
    }
  };

  const handleKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSend();
    }
  };

  const handleNewChat = () => {
    setMessages([]);
    setQuestion("");
    setSelectedFiles([]);
    setUploadResult("");
    setError("");
    setSessionId(createSessionId());
  };

  const handleSelectConversation = async (conversationId) => {
    if (!conversationId || isLoading) return;

    setError("");
    setHistoryError("");

    try {
      const response = await fetch(
        `${API_URL}/conversations/${encodeURIComponent(conversationId)}`
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Could not open this conversation.");
      }

      const loadedMessages = (data.messages || []).map((message) => ({
        role: message.role,
        content: message.content,
      }));

      setMessages(loadedMessages);
      setSessionId(conversationId);
      setQuestion("");
      setSelectedFiles([]);
      setUploadResult("");

      scrollToBottom();
    } catch (err) {
      console.error("Conversation loading error:", err);
      setError(err.message || "Could not open this conversation.");
    }
  };

  const handleDeleteConversation = async (conversationId) => {
    if (!conversationId || deletingId) return;

    const confirmed = window.confirm(
      "Delete this conversation and all of its messages? This cannot be undone."
    );

    if (!confirmed) return;

    setDeletingId(conversationId);
    setHistoryError("");

    try {
      const response = await fetch(
        `${API_URL}/conversations/${encodeURIComponent(conversationId)}`,
        {
          method: "DELETE",
        }
      );

      const data =
        response.status === 204 ? {} : await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Could not delete this conversation.");
      }

      setConversations((previous) =>
        previous.filter(
          (conversation) =>
            getConversationId(conversation) !== conversationId
        )
      );

      if (sessionId === conversationId) {
        handleNewChat();
      }
    } catch (err) {
      console.error("Conversation deletion error:", err);

      setHistoryError(
        err.message || "Could not delete the conversation. Please try again."
      );
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="app-container">
      <aside className="history-sidebar">
        <div className="sidebar-heading">
          <div>
            <h2>Study Companion</h2>
            <p>Your conversations</p>
          </div>

          <button
            type="button"
            className="sidebar-new-chat"
            onClick={handleNewChat}
            title="Start a new chat"
            aria-label="Start a new chat"
          >
            +
          </button>
        </div>

        <button
          type="button"
          className="sidebar-create-button"
          onClick={handleNewChat}
        >
          <span>＋</span> New chat
        </button>

        <div className="history-section">
          <p className="history-label">RECENT</p>

          {isHistoryLoading && (
            <p className="history-empty">Loading conversations...</p>
          )}

          {!isHistoryLoading && conversations.length === 0 && (
            <p className="history-empty">
              Your saved conversations will appear here.
            </p>
          )}

          {!isHistoryLoading &&
            conversations.map((conversation) => {
              const conversationId = getConversationId(conversation);
              const isActive = conversationId === sessionId;

              return (
                <div
                  className={`history-item ${isActive ? "active" : ""}`}
                  key={conversationId}
                >
                  <button
                    type="button"
                    className="history-open-button"
                    onClick={() =>
                      handleSelectConversation(conversationId)
                    }
                    title={getConversationTitle(conversation)}
                  >
                    <span className="history-chat-icon">▤</span>

                    <span className="history-title">
                      {getConversationTitle(conversation)}
                    </span>
                  </button>

                  <button
                    type="button"
                    className="history-delete-button"
                    onClick={() =>
                      handleDeleteConversation(conversationId)
                    }
                    disabled={deletingId === conversationId}
                    title="Delete conversation"
                    aria-label={`Delete ${getConversationTitle(conversation)}`}
                  >
                    {deletingId === conversationId ? "…" : "×"}
                  </button>
                </div>
              );
            })}
        </div>

        {historyError && (
          <p className="history-error">{historyError}</p>
        )}

        <div className="sidebar-footer">
          <span className="sidebar-status-dot" />
          <span>ASTU Study Companion</span>
        </div>
      </aside>

      <main className="main-content">
        <header className="top-header">
          <div className="header-left">
            <h1>ASTU Study Companion</h1>
            <p>Your Personal Learning Assistant</p>
          </div>

          <button
            className="new-chat-button"
            onClick={handleNewChat}
            type="button"
          >
            + New Chat
          </button>
        </header>

        <section className="chat-area">
          {messages.length === 0 && (
            <div className="welcome-screen">
              <h2>How can I help you study?</h2>

              <p>
                Ask questions about your uploaded lecture materials and get
                clear explanations.
              </p>

              <div className="suggestion-list">
                <button
                  type="button"
                  onClick={() =>
                    setQuestion(
                      "Explain the main concepts in my uploaded lecture."
                    )
                  }
                >
                  Explain my lecture
                </button>

                <button
                  type="button"
                  onClick={() =>
                    setQuestion("Give me a summary of my uploaded lecture.")
                  }
                >
                  Summarize my lecture
                </button>

                <button
                  type="button"
                  onClick={() =>
                    setQuestion(
                      "Generate practice questions from my lecture."
                    )
                  }
                >
                  Generate practice questions
                </button>
              </div>
            </div>
          )}

          <div className="messages-container">
            {messages.map((message, index) => (
              <div
                className={`message ${message.role}`}
                key={index}
              >
                <div className="message-content">
                  {message.role === "assistant" ? (
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm, remarkMath]}
                      rehypePlugins={[rehypeKatex]}
                    >
                      {message.content}
                    </ReactMarkdown>
                  ) : (
                    <p>{message.content}</p>
                  )}
                </div>
              </div>
            ))}

            {isLoading && (
              <div className="message assistant">
                <div className="message-content loading-message">
                  Thinking...
                </div>
              </div>
            )}

            <div ref={chatEndRef} />
          </div>
        </section>

        <footer className="bottom-input-area">
          <div className="input-wrapper">
            {selectedFiles.length > 0 && (
              <div className="selected-files">
                {selectedFiles.map((file, index) => (
                  <div
                    className="file-chip"
                    key={`${file.name}-${file.size}-${file.lastModified}-${index}`}
                  >
                    <span className="file-icon">PDF</span>
                    <span className="file-name">{file.name}</span>

                    <button
                      type="button"
                      className="remove-file-button"
                      onClick={() => removeFile(index)}
                      aria-label={`Remove ${file.name}`}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            )}

            <div className="question-composer">
              <button
                type="button"
                className="plus-button"
                onClick={() => fileInputRef.current?.click()}
                disabled={isUploading}
                title="Attach PDF files"
                aria-label="Attach PDF files"
              >
                +
              </button>

              <input
                ref={fileInputRef}
                type="file"
                className="file-input"
                accept=".pdf,application/pdf"
                multiple
                onChange={handleFileChange}
              />

              <textarea
                className="question-input"
                placeholder="Ask anything about your lectures..."
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={handleKeyDown}
                rows={1}
              />

              {selectedFiles.length > 0 && (
                <button
                  type="button"
                  className="upload-action"
                  onClick={handleUpload}
                  disabled={isUploading}
                >
                  {isUploading ? "Uploading..." : "Upload"}
                </button>
              )}

              <button
                type="button"
                className="send-button"
                onClick={handleSend}
                disabled={!question.trim() || isLoading}
                aria-label="Send message"
              >
                {isLoading ? "..." : "↑"}
              </button>
            </div>

            {uploadResult && (
              <p className="upload-result">{uploadResult}</p>
            )}

            {error && <p className="error-message">{error}</p>}

            <p className="input-hint">
              ASTU Study Companion can make mistakes. Check important
              information against your lecture.
            </p>
          </div>
        </footer>
      </main>
    </div>
  );
}

export default App;
