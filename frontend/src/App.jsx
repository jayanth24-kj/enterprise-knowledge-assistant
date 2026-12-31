import { useEffect, useMemo, useRef, useState } from "react";
import { useIsAuthenticated, useMsal } from "@azure/msal-react";
import {
  Activity,
  ArrowRight,
  ArrowUp,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  CircleHelp,
  FileText,
  Fingerprint,
  FolderOpen,
  History,
  Library,
  LoaderCircle,
  LogIn,
  LogOut,
  Menu,
  MessageSquare,
  Plus,
  Search,
  Shield,
  ShieldCheck,
  Sparkles,
  UploadCloud,
  RefreshCw,
  Trash2,
  ClipboardList,
  X
} from "lucide-react";
import {
  checkHealth,
  getApiError,
  askDocuments,
  extractDocuments,
  uploadDocument,
  getUploadProgress,
  getDocuments,
  deleteDocument
} from "./lib/api";

const classifications = [
  { value: "public", label: "Public", description: "Available for general access" },
  { value: "internal", label: "Internal", description: "For internal business use" },
  { value: "confidential", label: "Confidential", description: "Sensitive business information" },
  { value: "restricted", label: "Restricted", description: "Highly restricted information" }
];

const suggestions = [
  {
    icon: BookOpen,
    title: "Understand a document",
    description: "Find key information and important details.",
    prompt: "Summarize the key points in my enterprise documents."
  },
  {
    icon: Shield,
    title: "Explore company policies",
    description: "Discover relevant policies and guidelines.",
    prompt: "Find policies related to data security."
  },
  {
    icon: Search,
    title: "Find specific information",
    description: "Search your knowledge base with a question.",
    prompt: "What are the main project requirements?"
  },
  {
    icon: Fingerprint,
    title: "Research securely",
    description: "Retrieve information you are allowed to access.",
    prompt: "What information is available in my authorised documents?"
  }
];


function App() {
  const { instance, accounts } = useMsal();
  const authenticated = useIsAuthenticated();
  const account = accounts[0] || null;

  const [active, setActive] = useState("chat");
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState("5");
  const [results, setResults] = useState([]);
  const [searchInfo, setSearchInfo] = useState(null);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [history, setHistory] = useState([]);
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(false);
  const [mobileNav, setMobileNav] = useState(false);

  const [file, setFile] = useState(null);
  const [classification, setClassification] = useState("internal");
  const [department, setDepartment] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState(null);
  const [uploadError, setUploadError] = useState("");
  const [uploadProgress, setUploadProgress] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [extractionQuery, setExtractionQuery] = useState("");
  const [selectedDocumentId, setSelectedDocumentId] = useState("");
  const [allowExternalExtraction, setAllowExternalExtraction] = useState(false);
  const [extractionResult, setExtractionResult] = useState(null);
  const [extracting, setExtracting] = useState(false);
  const [extractionError, setExtractionError] = useState("");
  const [documents, setDocuments] = useState([]);
  const [documentsLoading, setDocumentsLoading] = useState(false);
  const [documentsError, setDocumentsError] = useState("");
  const [deletingDocumentId, setDeletingDocumentId] = useState("");


  const textareaRef = useRef(null);

  useEffect(() => {
    const uploadId = uploadProgress?.uploadId;
    if (!uploading || !uploadId || !instance || !account) return undefined;

    let cancelled = false;
    let timer;

    async function pollProgress() {
      try {
        const progress = await getUploadProgress(instance, account, uploadId);
        if (cancelled) return;

        setUploadProgress((current) => (
          current?.uploadId === uploadId
            ? { ...current, server: progress }
            : current
        ));

        if (progress.status === "completed" || progress.status === "failed") {
          return;
        }
      } catch {
        // The server may not have received the multipart request yet.
      }

      if (!cancelled) {
        timer = window.setTimeout(pollProgress, 700);
      }
    }

    timer = window.setTimeout(pollProgress, 400);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [uploading, uploadProgress?.uploadId, instance, account]);

  const displayName = useMemo(
    () => account?.name || account?.username || "Signed-in user",
    [account]
  );

  useEffect(() => {
    let alive = true;

    checkHealth()
      .then((data) => {
        if (alive) {
          setHealth(data);
          setHealthError(false);
        }
      })
      .catch(() => {
        if (alive) setHealthError(true);
      });

    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (!authenticated || !account) {
      setDocuments([]);
      setSelectedDocumentId("");
      return;
    }

    if (active === "chat" || active === "extract" || active === "library") {
      refreshDocuments();
    }
  }, [active, authenticated, account, instance]);

  useEffect(() => {
    if (!authenticated || !account) return;

    const timeoutMs = 15 * 60 * 1000;
    const activityKey = `eviden_last_activity_${account.homeAccountId}`;
    let timerId = null;
    let loggingOut = false;

    function logoutForInactivity() {
      if (loggingOut) return;
      loggingOut = true;
      sessionStorage.removeItem(activityKey);

      instance.logoutRedirect({
        account,
        postLogoutRedirectUri: window.location.origin
      }).catch((error) => {
        loggingOut = false;
        console.error("Automatic sign-out failed:", error);
      });
    }

    function scheduleTimeout() {
      if (timerId) window.clearTimeout(timerId);

      const lastActivity = Number(sessionStorage.getItem(activityKey));
      const remaining = timeoutMs - (Date.now() - lastActivity);

      if (!Number.isFinite(lastActivity) || remaining <= 0) {
        logoutForInactivity();
        return;
      }

      timerId = window.setTimeout(logoutForInactivity, remaining);
    }

    if (!sessionStorage.getItem(activityKey)) {
      sessionStorage.setItem(activityKey, String(Date.now()));
    }

    function recordActivity() {
      if (loggingOut) return;
      sessionStorage.setItem(activityKey, String(Date.now()));
      scheduleTimeout();
    }

    const events = ["pointerdown", "keydown", "touchstart", "scroll", "click"];

    events.forEach((eventName) => {
      window.addEventListener(eventName, recordActivity, { passive: true });
    });

    scheduleTimeout();

    return () => {
      if (timerId) window.clearTimeout(timerId);

      events.forEach((eventName) => {
        window.removeEventListener(eventName, recordActivity);
      });
    };
  }, [authenticated, account, instance]);
  function newChat() {
    setActive("chat");
    setQuery("");
    setResults([]);
    setSearchInfo(null);
    setSearchError("");
    setMobileNav(false);
  }

  function chooseHistory(item) {
    setQuery(item);
    setSearchInfo(null);
    setResults([]);
    setSearchError("");
    setActive("chat");
    setMobileNav(false);
    setTimeout(() => textareaRef.current?.focus(), 50);
  }

  function choosePrompt(prompt) {
    setQuery(prompt);
    setSearchError("");
    textareaRef.current?.focus();
  }

  async function signIn() {
    try {
      await instance.loginPopup({
        scopes: ["openid", "profile", "email"]
      });
      setSearchError("");
      setUploadError("");
    } catch (error) {
      console.error("Sign-in failed:", error);
      setSearchError("Microsoft sign-in could not be completed. Please try again.");
    }
  }

  async function signOut() {
    try {
      await instance.logoutPopup({
        account,
        postLogoutRedirectUri: window.location.origin
      });
    } catch (error) {
      console.error("Sign-out failed:", error);
    }
  }

  async function runSearch(event) {
    event?.preventDefault();

    const cleanQuery = query.trim();

    if (!cleanQuery) {
      setSearchError("Enter a question to search your knowledge base.");
      return;
    }

    if (!authenticated || !account) {
      setSearchError("Sign in with your organisation account to continue.");
      return;
    }

    setSearching(true);
    setSearchError("");
    setResults([]);
    setSearchInfo(null);

    try {
      const data = await askDocuments(
        instance,
        account,
        cleanQuery,
        Number(topK),
        selectedDocumentId
      );

      setResults((data.sources || []).map((source) => ({
        ...source,
        content: source.content || ""
      })));
      setSearchInfo(data);
      setHistory((previous) => [
        cleanQuery,
        ...previous.filter((item) => item !== cleanQuery)
      ].slice(0, 8));
    } catch (error) {
      setSearchError(getApiError(error));
    } finally {
      setSearching(false);
    }
  }


  async function runExtraction(event) {
    event?.preventDefault();

    const cleanQuery = extractionQuery.trim();

    if (!cleanQuery) {
      setExtractionError("Describe the information you want to extract.");
      return;
    }

    if (!account) {
      setExtractionError("Sign in before extracting document information.");
      return;
    }

    if (!allowExternalExtraction) {
      setExtractionError(
        "Consent to configured LLM processing is required for automatic field identification."
      );
      return;
    }

    setExtracting(true);
    setExtractionError("");
    setExtractionResult(null);

    try {
      const response = await extractDocuments(
        instance,
        account,
        cleanQuery,
        undefined,
        5,
        allowExternalExtraction,
        selectedDocumentId
      );

      setExtractionResult(response);
    } catch (error) {
      setExtractionError(getApiError(error));
    } finally {
      setExtracting(false);
      setAllowExternalExtraction(false);
    }
  }

  function acceptFile(candidate) {
    setUploadError("");
    setUploadResult(null);

    if (!candidate) return;

    const allowed = [".pdf", ".txt", ".md", ".markdown"];
    const extension = candidate.name.toLowerCase().slice(candidate.name.lastIndexOf("."));

    if (!allowed.includes(extension)) {
      setUploadError("Only PDF, TXT and Markdown files are supported.");
      return;
    }

    if (candidate.size > 25 * 1024 * 1024) {
      setUploadError("The selected file exceeds the 25 MB upload limit.");
      return;
    }

    setFile(candidate);
  }

  async function refreshDocuments() {
    if (!authenticated || !account) return;

    setDocumentsLoading(true);
    setDocumentsError("");

    try {
      const data = await getDocuments(instance, account);
      const nextDocuments = Array.isArray(data?.documents) ? data.documents : [];
      setDocuments(nextDocuments);
      setSelectedDocumentId((current) =>
        current && nextDocuments.some((doc) => doc.document_id === current)
          ? current
          : ""
      );
    } catch (error) {
      setDocumentsError(getApiError(error));
    } finally {
      setDocumentsLoading(false);
    }
  }

  async function runDeleteDocument(document) {
    const confirmed = window.confirm(
      `Delete "${document.source}" from the knowledge library? This cannot be undone.`
    );
    if (!confirmed) return;

    setDeletingDocumentId(document.document_id);
    setDocumentsError("");

    try {
      await deleteDocument(instance, account, document.document_id);
      setDocuments((current) =>
        current.filter((item) => item.document_id !== document.document_id)
      );
      if (selectedDocumentId === document.document_id) {
        setSelectedDocumentId("");
      }
    } catch (error) {
      setDocumentsError(getApiError(error));
    } finally {
      setDeletingDocumentId("");
    }
  }

  async function runUpload(event) {
    event.preventDefault();
    const form = event.currentTarget;

    if (!file) {
      setUploadError("Choose a document to upload.");
      return;
    }

    if (!authenticated || !account) {
      setUploadError("Sign in before uploading documents.");
      return;
    }

    const uploadId = window.crypto.randomUUID();

    setUploading(true);
    setUploadError("");
    setUploadResult(null);
    setUploadProgress({
      uploadId,
      transferPercent: 0,
      server: null
    });

    try {
      const data = await uploadDocument(
        instance,
        account,
        file,
        classification,
        department,
        {
          uploadId,
          onUploadProgress: (percent) => {
            setUploadProgress((current) => (
              current?.uploadId === uploadId
                ? { ...current, transferPercent: percent }
                : current
            ));
          }
        }
      );

      setUploadResult(data);
      setFile(null);
      form.reset();
      await refreshDocuments();
    } catch (error) {
      setUploadError(getApiError(error));
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileNav ? "sidebar-open" : ""}`}>
        <div className="sidebar-brand">
          <div className="brand-symbol" aria-label="EVIDEN logo">
            <svg viewBox="0 0 32 32" width="25" height="25" fill="none" aria-hidden="true">
              <path d="M23.5 6.5H12.2C8.8 6.5 6 9.3 6 12.7v6.6c0 3.4 2.8 6.2 6.2 6.2h11.3" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round"/>
              <path d="M7.2 16H22M12 10.2H23.5M12 21.8H23.5" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round"/>
              <circle cx="24.5" cy="16" r="2.1" fill="currentColor"/>
            </svg>
          </div>
          <div className="brand-text eviden-brand">
            <strong>EVIDEN</strong>
            <small>ENTERPRISE ASSISTANT</small>
          </div>
          <button
            className="mobile-close"
            onClick={() => setMobileNav(false)}
            aria-label="Close navigation"
          >
            <X size={19} />
          </button>
        </div>

        <button className="new-chat-button" onClick={newChat}>
          <Plus size={17} />
          <span>New research</span>
          <span className="new-chat-shortcut">+</span>
        </button>

        <div className="sidebar-section-label">WORKSPACE</div>

        <nav className="sidebar-nav">
          <button
            className={`sidebar-nav-item ${active === "chat" ? "active" : ""}`}
            onClick={() => {
              setActive("chat");
              setMobileNav(false);
            }}
          >
            <MessageSquare size={17} />
            <span>AI Research</span>
          </button>
          <button
            className={`sidebar-nav-item ${active === "extract" ? "active" : ""}`}
            onClick={() => {
              setActive("extract");
              setMobileNav(false);
            }}
          >
            <ClipboardList size={17} />
            <span>Structured Extraction</span>
          </button>
          <button
            className={`sidebar-nav-item ${active === "library" ? "active" : ""}`}
            onClick={() => {
              setActive("library");
              setMobileNav(false);
            }}
          >
            <Library size={17} />
            <span>Document Library</span>
          </button>
        </nav>

        <div className="sidebar-divider" />

        <div className="sidebar-section-label history-heading">
          <span>RECENT RESEARCH</span>
          <History size={13} />
        </div>

        <div className="history-list">
          {history.length ? (
            history.map((item, index) => (
              <button
                className="history-item"
                key={`${item}-${index}`}
                onClick={() => chooseHistory(item)}
                title={item}
              >
                <MessageSquare size={14} />
                <span>{item}</span>
              </button>
            ))
          ) : (
            <div className="history-empty">
              Your recent research will appear here.
            </div>
          )}
        </div>

        <div className="sidebar-bottom">
          <div className="sidebar-security">
            <div className="security-symbol"><ShieldCheck size={17} /></div>
            <div>
              <strong>Private workspace</strong>
              <span>Protected by Entra ID</span>
            </div>
            <span className={`mini-status ${health && !healthError ? "online" : ""}`} />
          </div>

          <div className="sidebar-user">
            {authenticated && account ? (
              <>
                <div className="user-avatar">
                  {displayName.slice(0, 1).toUpperCase()}
                </div>
                <div className="user-details">
                  <strong>{displayName}</strong>
                  <span>Authenticated account</span>
                </div>
                <button
                  className="user-action"
                  title="Sign out"
                  onClick={signOut}
                >
                  <LogOut size={16} />
                </button>
              </>
            ) : (
              <>
                <div className="user-avatar guest-avatar"><Fingerprint size={18} /></div>
                <div className="user-details">
                  <strong>Guest session</strong>
                  <span>Sign in to get started</span>
                </div>
                <button className="user-action" title="Sign in" onClick={signIn}>
                  <LogIn size={16} />
                </button>
              </>
            )}
          </div>
        </div>
      </aside>

      {mobileNav && (
        <button
          className="mobile-backdrop"
          onClick={() => setMobileNav(false)}
          aria-label="Close sidebar"
        />
      )}

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu"
              onClick={() => setMobileNav(true)}
              aria-label="Open navigation"
            >
              <Menu size={20} />
            </button>
            <div className="workspace-select">
              <span className="workspace-dot" />
              <span>Enterprise Workspace</span>
              <ChevronDown size={14} />
            </div>
          </div>

          <div className="topbar-right">
            <div className="connection-label">
              <span className={`connection-dot ${health && !healthError ? "online" : ""}`} />
              {health && !healthError ? "SYSTEM ONLINE" : "SYSTEM STATUS"}
            </div>
            <button className="help-button" title="Help and support">
              <CircleHelp size={17} />
            </button>
            <div className="topbar-avatar">
              {authenticated && account
                ? displayName.slice(0, 1).toUpperCase()
                : <Fingerprint size={18} />}
            </div>
          </div>
        </header>

        <div className={`main-content ${searchInfo ? "has-results" : ""}`}>
          {active === "chat" && (
            <div className="chat-page">
              {!searchInfo ? (
                <>
                  <section className="welcome-section">
                    <div className="welcome-emblem">
                      <div className="emblem-inner">
                        <Sparkles size={30} strokeWidth={1.5} />
                      </div>
                    </div>

                    <div className="welcome-kicker">YOUR ENTERPRISE KNOWLEDGE, CONNECTED</div>

                    <h1>
                      Good to see you.
                      <br />
                      <span>How can I help you?</span>
                    </h1>

                    <p>
                      Find answers, explore documents and uncover knowledge
                      <br className="desktop-break" />
                      across your organisation
                    </p>
                  </section>

                  <form className="chat-composer" onSubmit={runSearch}>
                    <div className="composer-top">
                      <textarea
                        ref={textareaRef}
                        value={query}
                        onChange={(event) => setQuery(event.target.value)}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" && !event.shiftKey) {
                            event.preventDefault();
                            if (!searching) runSearch();
                          }
                        }}
                        placeholder="Ask anything about your enterprise documents..."
                        rows={2}
                        maxLength={4000}
                      />
                    </div>

                    <div className="composer-bottom">
                      <div className="composer-tools">
                        <label className="tool-select">
                          <Search size={15} />
                          <span>Semantic search</span>
                          <ChevronDown size={12} />
                          <select
                            value={topK}
                            onChange={(event) => setTopK(event.target.value)}
                            aria-label="Number of search results"
                          >
                            <option value="3">3 results</option>
                            <option value="5">5 results</option>
                            <option value="10">10 results</option>
                            <option value="20">20 results</option>
                          </select>
                        </label>
                        <label className="tool-select">
                          <FileText size={15} />
                          <span>
                            {selectedDocumentId
                              ? (documents.find((d) => d.document_id === selectedDocumentId)?.source || "Selected doc")
                              : "All documents"}
                          </span>
                          <ChevronDown size={12} />
                          <select
                            value={selectedDocumentId}
                            onChange={(event) => {
                              setSelectedDocumentId(event.target.value);
                              setAllowExternalExtraction(false);
                            }}
                            aria-label="Scope search to a document"
                          >
                            <option value="">All authorized documents</option>
                            {documents.map((doc) => (
                              <option key={doc.document_id} value={doc.document_id}>
                                {doc.source}
                              </option>
                            ))}
                          </select>
                        </label>
                        <span className="composer-divider" />
                        <span className="composer-secure">
                          <ShieldCheck size={14} /> Authorised sources
                        </span>
                      </div>

                      <button
                        className="send-button"
                        type="submit"
                        disabled={searching || !query.trim()}
                        title="Search knowledge"
                      >
                        {searching
                          ? <LoaderCircle size={19} className="spin" />
                          : <ArrowUp size={19} />}
                      </button>
                    </div>
                  </form>

                  {!authenticated && (
                    <div className="signin-prompt">
                      <Shield size={15} />
                      <span>Sign in with Microsoft Entra to search your organisation's documents.</span>
                      <button onClick={signIn}>Sign in <ArrowRight size={13} /></button>
                    </div>
                  )}

                  {searchError && (
                    <div className="alert error-alert">
                      <X size={16} /> {searchError}
                    </div>
                  )}

                  <section className="suggestion-section">
                    <div className="suggestion-heading">
                      <span>GET STARTED WITH AN EXAMPLE</span>
                      <span>EXPLORE WHAT YOU CAN DO</span>
                    </div>
                    <div className="suggestion-grid">
                      {suggestions.map((item, index) => {
                        const Icon = item.icon;
                        return (
                          <button
                            className="suggestion-card"
                            key={item.title}
                            onClick={() => choosePrompt(item.prompt)}
                          >
                            <div className={`suggestion-icon suggestion-icon-${index + 1}`}>
                              <Icon size={18} strokeWidth={1.7} />
                            </div>
                            <div className="suggestion-copy">
                              <strong>{item.title}</strong>
                              <span>{item.description}</span>
                            </div>
                            <ArrowRight size={16} className="suggestion-arrow" />
                          </button>
                        );
                      })}
                    </div>
                  </section>
                </>
              ) : (
                <section className="answer-page">
                  <div className="answer-topline">
                    <span><Sparkles size={14} /> KNOWLEDGE RETRIEVAL</span>
                    <button onClick={newChat}><Plus size={15} /> New research</button>
                  </div>

                  <div className="answer-question">
                    <div className="answer-avatar"><Sparkles size={17} /></div>
                    <div>
                      <span>YOUR QUESTION</span>
                      <h1>{searchInfo.query}</h1>
                    </div>
                  </div>

                  <div className="answer-summary">
                    <div className="answer-summary-icon"><BookOpen size={19} /></div>
                    <div>
                      <strong>
                        {searchInfo.status === "insufficient_evidence"
                          ? "Insufficient supporting evidence"
                          : "AI-generated answer"}
                      </strong>
                      <span>
                        Answer generated from authorized document passages.
                        Retrieval and embeddings remain local.
                      </span>
                      {searchInfo.answer && (
                        <p className="answer-text">
                          {searchInfo.answer.split(/(\[S\d+\])/g).map((part, index) => {
                            const sourceId = part.match(/^\[(S\d+)\]$/)?.[1];
                            const source = searchInfo.sources?.find(
                              (item) => item.source_id === sourceId
                            );

                            return source ? (
                              <a
                                key={`${sourceId}-${index}`}
                                href={`#source-${sourceId}`}
                                title={`View source ${sourceId}`}
                              >
                                {part}
                              </a>
                            ) : (
                              <span key={index}>{part}</span>
                            );
                          })}
                        </p>
                      )}
                    </div>
                  </div>

                  {results.length === 0 ? (
                    <div className="no-results">
                      <Search size={25} />
                      <strong>
                        {searchInfo.status === "insufficient_evidence"
                          ? "No authorised evidence found"
                          : "No supporting sources returned"}
                      </strong>
                      <span>
                        Try another question or upload relevant documents to your knowledge base.
                      </span>
                    </div>
                  ) : (
                    <div className="answer-results">
                      <div className="answer-results-heading">
                        <div>
                          <span>SUPPORTING DOCUMENT EVIDENCE</span>
                          <h2>Answer sources</h2>
                        </div>
                        <span className="source-count">
                          {results.length} SOURCES
                        </span>
                      </div>

                      {results.map((result, index) => (
                        <article
                          className="source-card"
                          id={`source-${result.source_id || result.chunk_id || result.document_id || index}`}
                          key={result.source_id || result.chunk_id || `${result.document_id}-${index}`}
                        >
                          <div className="source-card-header">
                            <div className="source-file-icon">
                              <FileText size={17} />
                            </div>
                            <div className="source-file-name">
                              <strong>{result.source || "Enterprise document"}</strong>
                              <span>
                                {result.file_type?.toUpperCase() || "DOCUMENT"}
                                {result.page_number
                                  ? ` · PAGE ${result.page_number}`
                                  : ""}
                              </span>
                            </div>
                            <div className="source-relevance">
                              {result.score_type === "reranker_logit" ? (
                                <>
                                  <span>RERANKER SCORE</span>
                                  <strong>
                                    {typeof result.relevance_score === "number"
                                      ? result.relevance_score.toFixed(2)
                                      : "—"}
                                  </strong>
                                  {typeof result.cosine_similarity === "number" && (
                                    <span>
                                      SIM {(result.cosine_similarity * 100).toFixed(1)}%
                                    </span>
                                  )}
                                </>
                              ) : result.score_type === "context_continuation" ? (
                                <>
                                  <span>CONTINUATION</span>
                                  <strong>Adjacent</strong>
                                </>
                              ) : result.score_type === "document_scope" ? (
                                <>
                                  <span>DOCUMENT SCOPE</span>
                                  <strong>Selected</strong>
                                </>
                              ) : (
                                <>
                                  <span>EMBEDDING SIMILARITY</span>
                                  <strong>
                                    {typeof result.relevance_score === "number"
                                      ? `${(result.relevance_score * 100).toFixed(1)}%`
                                      : "—"}
                                  </strong>
                                </>
                              )}
                            </div>
                          </div>

                          <p>
                            Citation:{" "}
                            <a href={`#source-${result.source_id || result.chunk_id || result.document_id || index}`}>
                              [{result.source_id || index + 1}]
                            </a>
                            {result.chunk_id ? ` · CHUNK ${result.chunk_id}` : ""}
                          </p>

                          <div className="source-excerpt">
                            <p>{result.content || "No passage text was returned."}</p>
                          </div>
                          <div className="source-footer">
                            <span>DOCUMENT ID: {result.document_id}</span>
                            <span>
                              PASSAGE {String(index + 1).padStart(2, "0")}
                            </span>
                          </div>
                        </article>
                      ))}
                    </div>
                  )}                </section>
              )}

              {searching && (
                <div className="searching-overlay">
                  <div className="searching-spinner"><LoaderCircle size={21} /></div>
                  <div>
                    <strong>Exploring your knowledge</strong>
                    <span>Searching documents you are authorized to access…</span>
                  </div>
                </div>
              )}
            </div>
          )}

          {active === "extract" && (
            <section className="extraction-page">
              <div className="extraction-heading">
                <div className="extraction-eyebrow">
                  <ClipboardList size={14} />
                  DOCUMENT INTELLIGENCE
                </div>

                <h1>Structured Extraction</h1>

                <p>
                  Describe what you need. The assistant identifies the fields
                  and extracts values from your authorized documents.
                </p>
              </div>

              <form className="extraction-panel" onSubmit={runExtraction}>
                <label className="extraction-label" htmlFor="extraction-document-scope">
                  DOCUMENT SCOPE (OPTIONAL)
                </label>
                <select
                  id="extraction-document-scope"
                  className="extraction-query"
                  style={{ minHeight: "auto", padding: "10px 12px", marginBottom: "14px" }}
                  value={selectedDocumentId}
                  onChange={(event) => {
                    setSelectedDocumentId(event.target.value);
                    setAllowExternalExtraction(false);
                    setExtractionError("");
                    setExtractionResult(null);
                  }}
                >
                  <option value="">All authorized documents</option>
                  {documents.map((doc) => (
                    <option key={doc.document_id} value={doc.document_id}>
                      {doc.source}
                    </option>
                  ))}
                </select>

                <label className="extraction-label" htmlFor="extraction-query">
                  WHAT INFORMATION DO YOU NEED?
                </label>

                <textarea
                  id="extraction-query"
                  className="extraction-query"
                  value={extractionQuery}
                  onChange={(event) => {
                    setExtractionQuery(event.target.value);
                    setAllowExternalExtraction(false);
                    setExtractionError("");
                    setExtractionResult(null);
                  }}
                  placeholder="Example: Extract employee name, employee ID, department, joining date and salary."
                  rows={4}
                  maxLength={4000}
                />

                <p className="extraction-instruction-hint">
                  Use plain language. You do not need to define field names,
                  data types or matching aliases.
                </p>

                <label className="extraction-consent">
                  <input
                    type="checkbox"
                    checked={allowExternalExtraction}
                    onChange={(event) => {
                      setAllowExternalExtraction(event.target.checked);
                      setExtractionError("");
                    }}
                  />
                  <span>
                    I consent to sending this instruction and authorized
                    matching passages to the configured LLM provider chain,
                    including enabled fallbacks, for this extraction only.
                  </span>
                </label>

                <div className="extraction-actions">
                  <span>
                    Retrieval remains authorization-filtered; provider
                    processing also requires server-side approval.
                  </span>

                  <button
                    type="submit"
                    className="extraction-submit"
                    disabled={extracting || !extractionQuery.trim()}
                  >
                    {extracting ? "Extracting..." : "Extract information"}
                  </button>
                </div>
              </form>

              {extractionError && (
                <div className="extraction-error" role="alert">
                  {extractionError}
                </div>
              )}

              {extracting && (
                <div className="extraction-loading">
                  Identifying requested fields and checking your authorized
                  documents...
                </div>
              )}

              {extractionResult && (
                <section className="extraction-results">
                  <div className="extraction-results-heading">
                    <div>
                      <div className="extraction-eyebrow">
                        EXTRACTION RESULTS
                      </div>
                      <h2>Extracted information</h2>
                    </div>

                    <span className="extraction-status">
                      {extractionResult.status || "completed"}
                    </span>
                  </div>

                  <div className="extraction-summary">
                    <div>
                      <strong>
                        {Math.min(
                          extractionResult.fields_found ?? 0,
                          extractionResult.fields_count ??
                            extractionResult.fields?.length ??
                            0
                        )}
                      </strong>
                      <span>Fields found</span>
                    </div>

                    <div>
                      <strong>
                        {extractionResult.fields_count ??
                          extractionResult.fields?.length ??
                          0}
                      </strong>
                      <span>Total fields</span>
                    </div>

                    <div>
                      <strong>{extractionResult.results_count ?? 0}</strong>
                      <span>Retrieved passages</span>
                    </div>

                    <div>
                      <strong>
                        {extractionResult.conflicting_fields_count ??
                          extractionResult.conflicting_fields?.length ??
                          0}
                      </strong>
                      <span>Conflicting fields</span>
                    </div>
                  </div>

                  {(extractionResult.conflicting_fields?.length ?? 0) > 0 && (
                    <div className="extraction-conflict-notice">
                      <strong>Conflicting information requires review</strong>
                      <p>
                        Conflicting values were found for:{" "}
                        {extractionResult.conflicting_fields.join(", ")}.
                        Compare the supporting passages before deciding which value
                        is correct.
                      </p>
                    </div>
                  )}

                  <div className="extraction-output">
                    <div className="extraction-output-heading">
                      EXTRACTED FIELDS AND EVIDENCE
                    </div>

                    <div className="extraction-result-list">
                      {(extractionResult.fields ?? []).map((item, index) => (
                        <article
                          className="extraction-result-item"
                          key={`${item.field}-${index}`}
                        >
                          <div className="extraction-result-item-heading">
                            <strong>{item.field}</strong>
                            <span
                              className={`extraction-value-status ${
                                item.status === "conflict"
                                  ? "conflict"
                                  : item.status === "found"
                                    ? "found"
                                    : "missing"
                              }`}
                            >
                              {item.status === "conflict"
                                ? "Conflict detected"
                                : item.status === "found"
                                  ? "Found"
                                  : "Not found"}
                            </span>
                          </div>

                          {item.status === "conflict" ? (
                            <div className="extraction-conflict-values">
                              <p className="extraction-conflict-explanation">
                                Multiple distinct values were found. Review the evidence
                                below instead of treating one value as authoritative.
                              </p>

                              {(item.candidate_values ?? []).map(
                                (candidate, candidateIndex) => (
                                  <div
                                    className="extraction-candidate"
                                    key={`${candidate.value}-${candidateIndex}`}
                                  >
                                    <div className="extraction-candidate-heading">
                                      <strong>{candidate.value}</strong>
                                      <span>
                                        {candidate.evidence_count ??
                                          candidate.evidence?.length ??
                                          0}{" "}
                                        supporting passage(s)
                                      </span>
                                    </div>

                                    {candidate.evidence?.map(
                                      (evidence, evidenceIndex) => (
                                        <div
                                          className="extraction-evidence"
                                          key={`${evidence.document_id}-${evidence.chunk_id}-${evidenceIndex}`}
                                        >
                                          <p>{evidence.text}</p>
                                          <span>
                                            {evidence.source || "Document"}
                                            {" · "}
                                            {evidence.page_number != null
                                              ? `Page ${evidence.page_number}`
                                              : "Page unavailable"}
                                          </span>
                                        </div>
                                      )
                                    )}
                                  </div>
                                )
                              )}
                            </div>
                          ) : (
                            <>
                              <p className="extraction-result-value">
                                {item.value || "No matching value found"}
                              </p>

                              {item.evidence?.map((evidence, evidenceIndex) => (
                                <div
                                  className="extraction-evidence"
                                  key={`${evidence.document_id}-${evidence.chunk_id}-${evidenceIndex}`}
                                >
                                  <p>{evidence.text}</p>
                                  <span>
                                    {evidence.source || "Document"}
                                    {" · "}
                                    {evidence.page_number != null
                                      ? `Page ${evidence.page_number}`
                                      : "Page unavailable"}
                                  </span>
                                </div>
                              ))}
                            </>
                          )}

                          {item.duplicate_evidence_count > 0 && (
                            <p className="extraction-duplicate-note">
                              {item.duplicate_evidence_count} duplicate overlapping
                              evidence passage(s) removed.
                            </p>
                          )}
                        </article>
                      ))}
                    </div>
                  </div>

                  {extractionResult.missing_fields?.length > 0 && (
                    <div className="extraction-missing">
                      <strong>Fields without evidence</strong>
                      <p>{extractionResult.missing_fields.join(", ")}</p>
                    </div>
                  )}

                  <div className="extraction-source-info">
                    Extracted values are based on retrieved document content.
                    Review the supporting evidence before relying on a value.
                  </div>
                </section>
              )}
            </section>
          )}
          {active === "library" && (
            <section className="library-page">
              <div className="library-title-row">
                <div>
                  <div className="library-eyebrow"><Library size={14} /> KNOWLEDGE LIBRARY</div>
                  <h1>Your document library</h1>
                  <p>Bring your enterprise knowledge into a secure, searchable workspace.</p>
                </div>
                <div className="library-title-icon"><FolderOpen size={25} /></div>
              </div>

              <div className="library-content-grid">
                <div className="library-upload-panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Add a document</h2>
                      <p>Upload a source to make its content available for semantic retrieval.</p>
                    </div>
                    <UploadCloud size={21} />
                  </div>

                  <form onSubmit={runUpload}>
                    <div
                      className={`upload-dropzone ${dragging ? "dragging" : ""} ${file ? "file-selected" : ""}`}
                      onDragOver={(event) => {
                        event.preventDefault();
                        setDragging(true);
                      }}
                      onDragLeave={() => setDragging(false)}
                      onDrop={(event) => {
                        event.preventDefault();
                        setDragging(false);
                        acceptFile(event.dataTransfer.files?.[0]);
                      }}
                    >
                      <input
                        id="document-file"
                        type="file"
                        accept=".pdf,.txt,.md,.markdown"
                        onChange={(event) => acceptFile(event.target.files?.[0])}
                      />
                      <div className="upload-drop-icon">
                        {file ? <FileText size={25} /> : <UploadCloud size={25} />}
                      </div>
                      {file ? (
                        <>
                          <strong>{file.name}</strong>
                          <span>{(file.size / 1024 / 1024).toFixed(2)} MB · Ready to upload</span>
                          <button
                            type="button"
                            className="remove-file"
                            onClick={() => setFile(null)}
                          >
                            <X size={13} /> Remove
                          </button>
                        </>
                      ) : (
                        <>
                          <strong>Drop your document here</strong>
                          <span>or <label htmlFor="document-file">browse your computer</label></span>
                          <small>PDF, TXT or Markdown · Maximum 25 MB</small>
                        </>
                      )}
                    </div>

                    <div className="upload-fields">
                      <label className="upload-field">
                        <span>SECURITY CLASSIFICATION</span>
                        <select
                          value={classification}
                          onChange={(event) => setClassification(event.target.value)}
                        >
                          {classifications.map((item) => (
                            <option value={item.value} key={item.value}>{item.label}</option>
                          ))}
                        </select>
                        <small>{classifications.find((item) => item.value === classification)?.description}</small>
                      </label>

                      <label className="upload-field">
                        <span>DEPARTMENT <em>OPTIONAL</em></span>
                        <input
                          value={department}
                          onChange={(event) => setDepartment(event.target.value)}
                          placeholder="e.g. Engineering, Finance"
                          maxLength={200}
                        />
                        <small>Associate this document with a department.</small>
                      </label>
                    </div>

                    {!authenticated && (
                      <div className="alert warning-alert">
                        <Shield size={16} /> Sign in with Microsoft Entra before uploading.
                      </div>
                    )}

                    {uploadError && (
                      <div className="alert error-alert"><X size={16} /> {uploadError}</div>
                    )}

                    {uploading && uploadProgress && (
                      <div className="upload-progress-panel" role="status" aria-live="polite">
                        <div className="upload-progress-heading">
                          <strong>
                            {uploadProgress.transferPercent < 100
                              ? `Uploading file — ${uploadProgress.transferPercent}%`
                              : uploadProgress.server?.message || "Processing document…"}
                          </strong>
                          <span>
                            {uploadProgress.transferPercent < 100
                              ? "File transfer"
                              : uploadProgress.server?.chunks_processed
                                ? `${uploadProgress.server.chunks_processed} chunks persisted`
                                : "Please keep this page open"}
                          </span>
                        </div>
                        <div
                          className={`upload-progress-track ${uploadProgress.transferPercent >= 100 ? "indeterminate" : ""}`}
                          role="progressbar"
                          aria-label="Document upload progress"
                          aria-valuemin="0"
                          aria-valuemax="100"
                          aria-valuenow={uploadProgress.transferPercent}
                        >
                          <span style={{ width: `${uploadProgress.transferPercent}%` }} />
                        </div>
                        <div className="upload-progress-stages">
                          <span className={uploadProgress.transferPercent < 100 ? "current" : "done"}>Upload</span>
                          <span className={["validating", "extracting"].includes(uploadProgress.server?.stage) ? "current" : ["chunking", "indexing", "completed"].includes(uploadProgress.server?.stage) ? "done" : ""}>Extract</span>
                          <span className={uploadProgress.server?.stage === "chunking" ? "current" : ["indexing", "completed"].includes(uploadProgress.server?.stage) ? "done" : ""}>Chunk</span>
                          <span className={uploadProgress.server?.stage === "indexing" ? "current" : uploadProgress.server?.stage === "completed" ? "done" : ""}>Index</span>
                        </div>
                      </div>
                    )}

                    {uploadResult && (
                      <div className="alert success-alert">
                        <CheckCircle2 size={18} />
                        <div>
                          <strong>Document successfully ingested.</strong>
                          <span>
                            {uploadResult.source} · {uploadResult.chunks_created} chunks created ·
                            {" "}{uploadResult.pages_processed} pages processed.
                          </span>
                        </div>
                      </div>
                    )}

                    <div className="upload-submit-row">
                      <span><ShieldCheck size={14} /> Secure server-side processing</span>
                      <button
                        className="upload-submit"
                        type="submit"
                        disabled={uploading || !authenticated || !file}
                      >
                        {uploading
                          ? <LoaderCircle size={16} className="spin" />
                          : <UploadCloud size={16} />}
                        {uploading ? "Processing…" : "Upload document"}
                      </button>
                    </div>
                  </form>
                </div>

                <aside className="library-info-panel">
                  <div className="library-info-block">
                    <span className="info-eyebrow">SUPPORTED FORMATS</span>
                    <div className="format-row">
                      <div><FileText size={17} /><strong>PDF</strong></div>
                      <div><FileText size={17} /><strong>TXT</strong></div>
                      <div><FileText size={17} /><strong>MD</strong></div>
                    </div>
                  </div>

                  <div className="library-info-divider" />

                  <div className="library-info-block">
                    <span className="info-eyebrow">DOCUMENT PROCESSING</span>
                    {[
                      ["01", "File validation"],
                      ["02", "Text extraction"],
                      ["03", "Semantic chunking"],
                      ["04", "Vector indexing"]
                    ].map(([number, label]) => (
                      <div className="processing-step" key={number}>
                        <span>{number}</span><strong>{label}</strong><Check size={14} />
                      </div>
                    ))}
                  </div>

                  <div className="library-security-note">
                    <ShieldCheck size={18} />
                    <div>
                      <strong>Security comes first.</strong>
                      <span>Document permissions are enforced by the backend, not the browser.</span>
                    </div>
                  </div>
                </aside>
              </div>

              <section className="library-documents-panel">
                <div className="library-documents-heading">
                  <div>
                    <h2>Indexed documents</h2>
                    <p>
                      {documents.length} accessible document{documents.length === 1 ? "" : "s"}
                    </p>
                  </div>
                  <button
                    type="button"
                    className="library-refresh-button"
                    onClick={refreshDocuments}
                    disabled={documentsLoading}
                    title="Refresh document list"
                  >
                    <RefreshCw size={15} className={documentsLoading ? "spin" : ""} />
                    Refresh
                  </button>
                </div>

                {documentsError && (
                  <div className="library-documents-error" role="alert">
                    {documentsError}
                  </div>
                )}

                {documentsLoading && documents.length === 0 ? (
                  <div className="library-documents-empty">
                    <LoaderCircle size={19} className="spin" />
                    Loading documents...
                  </div>
                ) : documents.length === 0 ? (
                  <div className="library-documents-empty">
                    <FolderOpen size={22} />
                    <strong>No accessible documents</strong>
                    <span>Upload a PDF, TXT, or Markdown file to get started.</span>
                  </div>
                ) : (
                  <div className="library-documents-list">
                    {documents.map((document) => (
                      <article className="library-document-row" key={document.document_id}>
                        <div className="library-document-icon">
                          <FileText size={19} />
                        </div>
                        <div className="library-document-main">
                          <strong title={document.source}>{document.source}</strong>
                          <span>
                            {(document.file_type || "Document").toUpperCase()}
                            {" · "}{document.chunks_count} chunks
                            {document.pages_processed > 0
                              ? ` · ${document.pages_processed} pages`
                              : ""}
                          </span>
                          {document.department && (
                            <small>{document.department}</small>
                          )}
                        </div>
                        <span className={`library-classification classification-${document.classification}`}>
                          {document.classification}
                        </span>
                        <button
                          type="button"
                          className="library-delete-button"
                          onClick={() => runDeleteDocument(document)}
                          disabled={deletingDocumentId === document.document_id}
                          title="Delete document"
                          aria-label={`Delete ${document.source}`}
                        >
                          {deletingDocumentId === document.document_id
                            ? <LoaderCircle size={16} className="spin" />
                            : <Trash2 size={16} />}
                        </button>
                      </article>
                    ))}
                  </div>
                )}
              </section>
            </section>
          )}

          <footer className="app-footer">
            <span>KNOWLEDGE AI <i /> ENTERPRISE ASSISTANT</span>
            <span><ShieldCheck size={13} /> SECURE KNOWLEDGE ACCESS</span>
          </footer>
        </div>
      </main>
    </div>
  );
}

export default App;
