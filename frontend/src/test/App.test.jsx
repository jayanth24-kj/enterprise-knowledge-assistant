import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createMockAccount, createMockMsalState } from "./mocks/msal";

const msalState = vi.hoisted(() => ({
  authenticated: false,
  accounts: [],
  instance: null
}));

const mockApi = vi.hoisted(() => ({
  checkHealth: vi.fn(),
  getDocuments: vi.fn(),
  deleteDocument: vi.fn(),
  uploadDocument: vi.fn(),
  getUploadProgress: vi.fn(),
  askDocuments: vi.fn(),
  extractDocuments: vi.fn()
}));

vi.mock("@azure/msal-react", () => ({
  useIsAuthenticated: () => msalState.authenticated,
  useMsal: () => ({ instance: msalState.instance, accounts: msalState.accounts })
}));

vi.mock("../lib/api", () => ({
  checkHealth: mockApi.checkHealth,
  getDocuments: mockApi.getDocuments,
  deleteDocument: mockApi.deleteDocument,
  uploadDocument: mockApi.uploadDocument,
  getUploadProgress: mockApi.getUploadProgress,
  askDocuments: mockApi.askDocuments,
  extractDocuments: mockApi.extractDocuments,
  getApiError: (error) => {
    const detail = error?.response?.data?.detail;
    const message = error?.response?.data?.message;
    if (typeof detail === "string") return detail;
    if (typeof message === "string") return message;
    if (error?.code === "ECONNABORTED") return "The request timed out. Please try again.";
    if (!error?.response) return "Cannot connect to the API. Check that the backend is running.";
    return `Request failed with status ${error.response.status}.`;
  }
}));

import App from "../App";

const SAMPLE_DOCS = [
  {
    document_id: "doc-handbook",
    source: "northstar_handbook.pdf",
    file_type: "pdf",
    classification: "internal",
    department: "Operations",
    chunks_count: 300,
    pages_processed: 100
  },
  {
    document_id: "doc-resume",
    source: "candidate_resume.pdf",
    file_type: "pdf",
    classification: "internal",
    department: "",
    chunks_count: 7,
    pages_processed: 1
  }
];

function setMsal(options) {
  const next = createMockMsalState(options);
  msalState.authenticated = next.authenticated;
  msalState.accounts = next.accounts;
  msalState.instance = next.instance;
  return next;
}

describe("App integration", () => {
  beforeEach(() => {
    sessionStorage.clear();
    setMsal({ authenticated: false });
    mockApi.checkHealth.mockResolvedValue({ status: "healthy" });
    mockApi.getDocuments.mockResolvedValue({ documents: SAMPLE_DOCS });
    mockApi.deleteDocument.mockResolvedValue({ deleted: true });
    mockApi.uploadDocument.mockResolvedValue({
      document_id: "doc-new",
      source: "new_policy.pdf",
      chunks_created: 5,
      pages_processed: 2
    });
    mockApi.getUploadProgress.mockResolvedValue({
      status: "completed",
      stage: "completed",
      chunks_processed: 5,
      message: "Completed"
    });
    mockApi.askDocuments.mockResolvedValue({
      status: "answered",
      query: "What is archive retention?",
      answer: "Archive retention is 7 years [S1] and documented in policy [S2]. Unmapped [S99].",
      sources: [
        {
          source_id: "S1",
          document_id: "doc-handbook",
          source: "northstar_handbook.pdf",
          file_type: "pdf",
          chunk_id: "c-7",
          page_number: 7,
          content: "Atlas archive retains completed assessments 7 years.",
          relevance_score: 2.35,
          cosine_similarity: 0.72,
          score_type: "reranker_logit"
        },
        {
          source_id: "S2",
          document_id: "doc-handbook",
          source: "northstar_handbook.pdf",
          file_type: "pdf",
          chunk_id: "c-8",
          page_number: 8,
          content: "Continued policy text.",
          relevance_score: 0,
          score_type: "context_continuation"
        }
      ]
    });
    mockApi.extractDocuments.mockResolvedValue({
      status: "conflict",
      fields_found: 5,
      fields_count: 3,
      results_count: 4,
      conflicting_fields_count: 1,
      conflicting_fields: ["Primary region"],
      missing_fields: ["Wi-Fi password"],
      fields: [
        {
          field: "Archive retention",
          status: "found",
          value: "7 years",
          evidence: [
            {
              document_id: "doc-handbook",
              chunk_id: "c-7",
              source: "northstar_handbook.pdf",
              page_number: 7,
              text: "Retains assessments 7 years."
            }
          ]
        },
        {
          field: "Primary region",
          status: "conflict",
          candidate_values: [
            {
              value: "APAC",
              evidence_count: 1,
              evidence: [
                {
                  document_id: "doc-a",
                  chunk_id: "ca-1",
                  source: "policy_a.txt",
                  page_number: 1,
                  text: "Primary region is APAC."
                }
              ]
            },
            {
              value: "EMEA",
              evidence_count: 1,
              evidence: [
                {
                  document_id: "doc-b",
                  chunk_id: "cb-1",
                  source: "policy_b.md",
                  page_number: null,
                  text: "Primary region is EMEA."
                }
              ]
            }
          ]
        },
        {
          field: "Wi-Fi password",
          status: "not_found",
          value: null,
          evidence: []
        }
      ]
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  describe("Authentication", () => {
    it("shows sign-in prompt when unauthenticated and triggers loginPopup", async () => {
      const user = userEvent.setup();
      render(<App />);

      expect(
        screen.getByText(/Sign in with Microsoft Entra to search your organisation's documents/i)
      ).toBeInTheDocument();
      expect(screen.getByText("Guest session")).toBeInTheDocument();

      await user.click(screen.getByTitle("Sign in"));
      expect(msalState.instance.loginPopup).toHaveBeenCalledWith({
        scopes: ["openid", "profile", "email"]
      });
    });

    it("triggers logoutPopup and clears protected document state on sign-out transition", async () => {
      const user = userEvent.setup();
      const account = createMockAccount({ name: "Jane Analyst" });
      setMsal({ authenticated: true, account });

      const { rerender } = render(<App />);

      await waitFor(() => expect(mockApi.getDocuments).toHaveBeenCalledTimes(1));
      expect(screen.getByText("Jane Analyst")).toBeInTheDocument();

      const scopeSelect = await screen.findByLabelText("Scope search to a document");
      await waitFor(() =>
        expect(within(scopeSelect).getByRole("option", { name: "candidate_resume.pdf" }))
          .toBeInTheDocument()
      );
      await user.selectOptions(scopeSelect, "doc-resume");
      expect(scopeSelect).toHaveValue("doc-resume");

      await user.click(screen.getByTitle("Sign out"));
      expect(msalState.instance.logoutPopup).toHaveBeenCalledWith({
        account,
        postLogoutRedirectUri: window.location.origin
      });

      setMsal({ authenticated: false });
      rerender(<App />);

      const guestSelect = screen.getByLabelText("Scope search to a document");
      expect(guestSelect).toHaveValue("");
      expect(within(guestSelect).getAllByRole("option")).toHaveLength(1);
    });

    it("triggers logoutRedirect after 15 minutes of inactivity and resets on activity", async () => {
      vi.useFakeTimers();
      const account = createMockAccount({ homeAccountId: "idle-acct" });
      setMsal({ authenticated: true, account });

      render(<App />);
      await act(async () => {
        await Promise.resolve();
      });

      await act(async () => {
        vi.advanceTimersByTime(10 * 60 * 1000);
      });
      expect(msalState.instance.logoutRedirect).not.toHaveBeenCalled();

      // Record activity at 10 minutes — extends timeout by another 15 minutes.
      fireEvent.keyDown(window, { key: "a" });
      await act(async () => {
        vi.advanceTimersByTime(10 * 60 * 1000);
      });
      expect(msalState.instance.logoutRedirect).not.toHaveBeenCalled();

      await act(async () => {
        vi.advanceTimersByTime(5 * 60 * 1000 + 100);
      });
      expect(msalState.instance.logoutRedirect).toHaveBeenCalledWith({
        account,
        postLogoutRedirectUri: window.location.origin
      });
    });
  });

  describe("Document library and selection", () => {
    it("loads documents, synchronizes selection across views, and clears stale selection", async () => {
      const user = userEvent.setup();
      setMsal({ authenticated: true });
      render(<App />);

      const chatSelect = await screen.findByLabelText("Scope search to a document");
      await waitFor(() =>
        expect(within(chatSelect).getByRole("option", { name: "candidate_resume.pdf" }))
          .toBeInTheDocument()
      );
      await user.selectOptions(chatSelect, "doc-resume");

      await user.click(screen.getByRole("button", { name: "Structured Extraction" }));
      const extractSelect = await screen.findByLabelText(/DOCUMENT SCOPE/i);
      expect(extractSelect).toHaveValue("doc-resume");

      // Simulate doc-resume being removed externally before refresh on Library view.
      mockApi.getDocuments.mockResolvedValueOnce({ documents: [SAMPLE_DOCS[0]] });
      await user.click(screen.getByRole("button", { name: "Document Library" }));
      await waitFor(() => expect(screen.getByText("northstar_handbook.pdf")).toBeInTheDocument());
      expect(screen.queryByText("candidate_resume.pdf")).not.toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: "Structured Extraction" }));
      expect(screen.getByLabelText(/DOCUMENT SCOPE/i)).toHaveValue("");
    });

    it("renders empty state when user has no accessible documents", async () => {
      const user = userEvent.setup();
      setMsal({ authenticated: true });
      mockApi.getDocuments.mockResolvedValue({ documents: [] });

      render(<App />);
      await user.click(screen.getByRole("button", { name: "Document Library" }));

      expect(await screen.findByText("No accessible documents")).toBeInTheDocument();
    });

    it("respects cancel, deletes on confirm, and surfaces deletion errors", async () => {
      const user = userEvent.setup();
      setMsal({ authenticated: true });
      const confirmSpy = vi.spyOn(window, "confirm");

      render(<App />);
      await user.click(screen.getByRole("button", { name: "Document Library" }));
      await screen.findByText("candidate_resume.pdf");

      // Cancel deletion.
      confirmSpy.mockReturnValueOnce(false);
      await user.click(screen.getByRole("button", { name: "Delete candidate_resume.pdf" }));
      expect(mockApi.deleteDocument).not.toHaveBeenCalled();

      // Deletion error preserves row and displays error alert.
      confirmSpy.mockReturnValueOnce(true);
      mockApi.deleteDocument.mockRejectedValueOnce({
        response: { status: 403, data: { detail: "Forbidden deletion." } }
      });
      await user.click(screen.getByRole("button", { name: "Delete candidate_resume.pdf" }));
      expect(await screen.findByText("Forbidden deletion.")).toBeInTheDocument();
      expect(screen.getByText("candidate_resume.pdf")).toBeInTheDocument();

      // Successful deletion removes row.
      confirmSpy.mockReturnValueOnce(true);
      await user.click(screen.getByRole("button", { name: "Delete candidate_resume.pdf" }));
      await waitFor(() =>
        expect(screen.queryByText("candidate_resume.pdf")).not.toBeInTheDocument()
      );
      expect(mockApi.deleteDocument).toHaveBeenLastCalledWith(
        msalState.instance,
        msalState.accounts[0],
        "doc-resume"
      );
    });
  });

  describe("RAG Q&A", () => {
    it("submits unscoped and scoped questions, renders linked citations and score types", async () => {
      const user = userEvent.setup();
      setMsal({ authenticated: true });
      render(<App />);

      const textarea = screen.getByPlaceholderText(/Ask anything about your enterprise documents/i);
      await user.type(textarea, "What is archive retention?");
      await user.click(screen.getByTitle("Search knowledge"));

      await waitFor(() => expect(mockApi.askDocuments).toHaveBeenCalledTimes(1));
      expect(mockApi.askDocuments).toHaveBeenCalledWith(
        msalState.instance,
        msalState.accounts[0],
        "What is archive retention?",
        5,
        ""
      );

      // [S1] and [S2] link to their source sections; [S99] stays unlinked.
      const s1Links = await screen.findAllByRole("link", { name: "[S1]" });
      const s2Links = screen.getAllByRole("link", { name: "[S2]" });
      expect(s1Links.length).toBeGreaterThanOrEqual(2);
      expect(s2Links.length).toBeGreaterThanOrEqual(2);
      for (const link of s1Links) expect(link).toHaveAttribute("href", "#source-S1");
      for (const link of s2Links) expect(link).toHaveAttribute("href", "#source-S2");
      expect(screen.queryByRole("link", { name: "[S99]" })).not.toBeInTheDocument();
      expect(screen.getByText("[S99]").tagName).toBe("SPAN");
      expect(screen.getByText("RERANKER SCORE")).toBeInTheDocument();
      expect(screen.getByText("2.35")).toBeInTheDocument();
      expect(screen.getByText("SIM 72.0%")).toBeInTheDocument();
      expect(screen.getByText("CONTINUATION")).toBeInTheDocument();

      // Start new research with document scope selected.
      await user.click(screen.getAllByRole("button", { name: /New research/i })[0]);
      const select = await screen.findByLabelText("Scope search to a document");
      await waitFor(() =>
        expect(within(select).getByRole("option", { name: "northstar_handbook.pdf" }))
          .toBeInTheDocument()
      );
      await user.selectOptions(select, "doc-handbook");

      const nextTextarea = screen.getByPlaceholderText(
        /Ask anything about your enterprise documents/i
      );
      // Shift+Enter adds a newline without submitting; Enter submits.
      await user.type(nextTextarea, "Line one{Shift>}{Enter}{/Shift}Line two");
      expect(mockApi.askDocuments).toHaveBeenCalledTimes(1);
      await user.keyboard("{Enter}");

      await waitFor(() => expect(mockApi.askDocuments).toHaveBeenCalledTimes(2));
      expect(mockApi.askDocuments).toHaveBeenLastCalledWith(
        msalState.instance,
        msalState.accounts[0],
        "Line one\nLine two",
        5,
        "doc-handbook"
      );
    });

    it("renders insufficient_evidence abstention and loading/error states", async () => {
      const user = userEvent.setup();
      setMsal({ authenticated: true });
      render(<App />);

      // Loading state + disabled submit while promise is pending.
      let resolveAsk;
      mockApi.askDocuments.mockReturnValueOnce(
        new Promise((resolve) => {
          resolveAsk = resolve;
        })
      );

      const textarea = screen.getByPlaceholderText(/Ask anything about your enterprise documents/i);
      await user.type(textarea, "What is the Wi-Fi password?");
      const submit = screen.getByTitle("Search knowledge");
      await user.click(submit);

      expect(await screen.findByText("Exploring your knowledge")).toBeInTheDocument();
      expect(submit).toBeDisabled();

      await act(async () => {
        resolveAsk({
          status: "insufficient_evidence",
          query: "What is the Wi-Fi password?",
          answer: "No sufficient evidence found.",
          sources: []
        });
      });

      expect(await screen.findByText("Insufficient supporting evidence")).toBeInTheDocument();
      expect(screen.getByText("No authorised evidence found")).toBeInTheDocument();
    });

    it.each([
      [401, "Unauthorized token."],
      [403, "Forbidden document."],
      [500, "Internal failure."]
    ])("renders HTTP %i error message cleanly", async (status, detail) => {
      const user = userEvent.setup();
      setMsal({ authenticated: true });
      mockApi.askDocuments.mockRejectedValueOnce({
        response: { status, data: { detail } }
      });

      render(<App />);
      const textarea = screen.getByPlaceholderText(/Ask anything about your enterprise documents/i);
      await user.type(textarea, "Test error?");
      await user.click(screen.getByTitle("Search knowledge"));

      expect(await screen.findByText(detail)).toBeInTheDocument();
    });
  });

  describe("Structured extraction", () => {
    it("enforces consent, resets consent on query/scope/completion, and renders statuses", async () => {
      const user = userEvent.setup();
      setMsal({ authenticated: true });
      render(<App />);

      await user.click(screen.getByRole("button", { name: "Structured Extraction" }));
      const queryBox = await screen.findByLabelText(/WHAT INFORMATION DO YOU NEED/i);
      const consent = screen.getByRole("checkbox");
      const scope = screen.getByLabelText(/DOCUMENT SCOPE/i);
      const submit = screen.getByRole("button", { name: "Extract information" });

      await user.type(queryBox, "Extract retention and region");
      await user.click(submit);
      expect(mockApi.extractDocuments).not.toHaveBeenCalled();
      expect(screen.getByRole("alert")).toHaveTextContent(/Consent to configured LLM processing/i);

      // Consent resets on query change.
      await user.click(consent);
      expect(consent).toBeChecked();
      await user.type(queryBox, "!");
      expect(consent).not.toBeChecked();

      // Consent resets on document-scope change.
      await waitFor(() =>
        expect(within(scope).getByRole("option", { name: "northstar_handbook.pdf" }))
          .toBeInTheDocument()
      );
      await user.click(consent);
      expect(consent).toBeChecked();
      await user.selectOptions(scope, "doc-handbook");
      expect(consent).not.toBeChecked();

      // Successful extraction forwards consent & scope, renders conflict/found/not_found, caps count.
      await user.click(consent);
      await user.click(submit);

      await waitFor(() => expect(mockApi.extractDocuments).toHaveBeenCalledTimes(1));
      expect(mockApi.extractDocuments).toHaveBeenCalledWith(
        msalState.instance,
        msalState.accounts[0],
        "Extract retention and region!",
        undefined,
        5,
        true,
        "doc-handbook"
      );

      expect(await screen.findByText("Found")).toBeInTheDocument();
      expect(screen.getByText("Conflict detected")).toBeInTheDocument();
      expect(screen.getByText("Not found")).toBeInTheDocument();
      expect(screen.getByText("APAC")).toBeInTheDocument();
      expect(screen.getByText("EMEA")).toBeInTheDocument();
      expect(screen.getByText(/northstar_handbook\.pdf · Page 7/i)).toBeInTheDocument();
      expect(screen.getByText(/policy_b\.md · Page unavailable/i)).toBeInTheDocument();
      expect(screen.getByText("Fields without evidence")).toBeInTheDocument();
      expect(consent).not.toBeChecked();

      // Fields found (5) is capped at total fields (3).
      const fieldsFoundCard = screen.getByText("Fields found").closest("div");
      expect(within(fieldsFoundCard).getByText("3")).toBeInTheDocument();

      // Failed extraction also resets consent and renders error alert.
      mockApi.extractDocuments.mockRejectedValueOnce({
        response: { status: 503, data: { detail: "Provider unavailable." } }
      });
      await user.click(consent);
      await user.click(submit);
      expect(await screen.findByRole("alert")).toHaveTextContent("Provider unavailable.");
      expect(consent).not.toBeChecked();
    });
  });

  describe("Upload and progress polling", () => {
    it("validates supported types and 25 MB size limit client-side", async () => {
      const user = userEvent.setup({ applyAccept: false });
      setMsal({ authenticated: true });
      render(<App />);

      await user.click(screen.getByRole("button", { name: "Document Library" }));
      const fileInput = await screen.findByLabelText(/browse your computer/i);

      await user.upload(fileInput, new File(["a,b"], "bad.csv", { type: "text/csv" }));
      expect(
        await screen.findByText("Only PDF, TXT and Markdown files are supported.")
      ).toBeInTheDocument();

      const oversized = new File(["x"], "huge.pdf", { type: "application/pdf" });
      Object.defineProperty(oversized, "size", { value: 26 * 1024 * 1024 });
      await user.upload(fileInput, oversized);
      expect(
        await screen.findByText("The selected file exceeds the 25 MB upload limit.")
      ).toBeInTheDocument();

      for (const name of ["ok.pdf", "ok.txt", "ok.md"]) {
        await user.upload(fileInput, new File(["hello"], name, { type: "application/octet-stream" }));
        expect(await screen.findByText(name)).toBeInTheDocument();
      }
    });

    it("uploads with UUID, polls progress until completed, and refreshes library", async () => {
      const uuidSpy = vi
        .spyOn(window.crypto, "randomUUID")
        .mockReturnValue("11111111-2222-4333-8444-555555555555");
      let finishUpload;
      mockApi.uploadDocument.mockImplementationOnce(async (_i, _a, _f, _c, _d, options) => {
        options.onUploadProgress?.(100);
        return new Promise((resolve) => {
          finishUpload = resolve;
        });
      });
      mockApi.getUploadProgress
        .mockResolvedValueOnce({
          status: "processing",
          stage: "indexing",
          chunks_processed: 3,
          message: "Indexing chunks"
        })
        .mockResolvedValueOnce({
          status: "completed",
          stage: "completed",
          chunks_processed: 5,
          message: "Completed"
        });

      const user = userEvent.setup();
      setMsal({ authenticated: true });
      render(<App />);

      await user.click(screen.getByRole("button", { name: "Document Library" }));
      const fileInput = await screen.findByLabelText(/browse your computer/i);
      await user.upload(fileInput, new File(["hello"], "new_policy.pdf", { type: "application/pdf" }));
      await user.click(screen.getByRole("button", { name: "Upload document" }));

      expect(uuidSpy).toHaveBeenCalledTimes(1);
      expect(mockApi.uploadDocument.mock.calls[0][5].uploadId).toBe(
        "11111111-2222-4333-8444-555555555555"
      );

      // Wait for progress polling to fetch and complete.
      await waitFor(
        () => expect(mockApi.getUploadProgress).toHaveBeenCalledTimes(2),
        { timeout: 3000 }
      );
      expect(mockApi.getUploadProgress).toHaveBeenCalledWith(
        msalState.instance,
        msalState.accounts[0],
        "11111111-2222-4333-8444-555555555555"
      );

      await act(async () => {
        finishUpload({
          document_id: "doc-new",
          source: "new_policy.pdf",
          chunks_created: 5,
          pages_processed: 2
        });
      });

      expect(await screen.findByText("Document successfully ingested.")).toBeInTheDocument();
      expect(screen.getByText(/new_policy\.pdf · 5 chunks created · 2 pages processed\./)).toBeInTheDocument();
      await waitFor(() => expect(mockApi.getDocuments.mock.calls.length).toBeGreaterThanOrEqual(2));
    });

    it("surfaces upload failure and stops progress polling on unmount", async () => {
      vi.spyOn(window.crypto, "randomUUID").mockReturnValue("22222222-2222-4333-8444-555555555555");
      mockApi.uploadDocument.mockRejectedValueOnce({
        response: { status: 500, data: { detail: "Ingestion failed." } }
      });

      const user = userEvent.setup();
      setMsal({ authenticated: true });
      const { unmount } = render(<App />);

      await user.click(screen.getByRole("button", { name: "Document Library" }));
      const fileInput = await screen.findByLabelText(/browse your computer/i);
      await user.upload(fileInput, new File(["hello"], "broken.pdf", { type: "application/pdf" }));
      await user.click(screen.getByRole("button", { name: "Upload document" }));

      expect(await screen.findByText("Ingestion failed.")).toBeInTheDocument();

      // Verify unmount cancels any scheduled poll timer cleanly.
      const callsBefore = mockApi.getUploadProgress.mock.calls.length;
      unmount();
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 100));
      });
      expect(mockApi.getUploadProgress.mock.calls.length).toBe(callsBefore);
    });
  });

  describe("Health indicator", () => {
    it("displays SYSTEM ONLINE when /health succeeds", async () => {
      render(<App />);
      expect(await screen.findByText("SYSTEM ONLINE")).toBeInTheDocument();
    });

    it("falls back to SYSTEM STATUS when /health fails", async () => {
      mockApi.checkHealth.mockRejectedValueOnce(new Error("Network Error"));
      render(<App />);
      await waitFor(() => expect(mockApi.checkHealth).toHaveBeenCalledTimes(1));
      expect(screen.getByText("SYSTEM STATUS")).toBeInTheDocument();
    });
  });
});
