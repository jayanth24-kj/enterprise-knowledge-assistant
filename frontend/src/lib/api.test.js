import { beforeEach, describe, expect, it, vi } from "vitest";

const { mockClient, mockGetAccessToken } = vi.hoisted(() => ({
  mockClient: {
    get: vi.fn(),
    post: vi.fn(),
    delete: vi.fn()
  },
  mockGetAccessToken: vi.fn()
}));

vi.mock("axios", () => ({
  default: {
    create: vi.fn(() => mockClient)
  }
}));

vi.mock("./auth", () => ({
  getAccessToken: mockGetAccessToken
}));

import {
  askDocuments,
  checkHealth,
  deleteDocument,
  extractDocuments,
  getApiError,
  getDocuments,
  getUploadProgress,
  searchDocuments,
  uploadDocument
} from "./api";

const fakeInstance = { name: "msal-instance" };
const fakeAccount = { homeAccountId: "acct-1" };

describe("api client", () => {
  beforeEach(() => {
    mockGetAccessToken.mockResolvedValue("mock-access-token");
    mockClient.get.mockResolvedValue({ data: {} });
    mockClient.post.mockResolvedValue({ data: {} });
    mockClient.delete.mockResolvedValue({ data: {} });
  });

  describe("getApiError", () => {
    it("returns response detail string when present", () => {
      expect(
        getApiError({ response: { status: 403, data: { detail: "Access denied." } } })
      ).toBe("Access denied.");
    });

    it("returns response message string when detail is absent", () => {
      expect(
        getApiError({ response: { status: 500, data: { message: "Server exploded." } } })
      ).toBe("Server exploded.");
    });

    it("falls back to HTTP status for non-string error payloads", () => {
      expect(getApiError({ response: { status: 403, data: {} } })).toBe(
        "Request failed with status 403."
      );
      expect(getApiError({ response: { status: 500, data: { detail: { code: "E" } } } })).toBe(
        "Request failed with status 500."
      );
    });

    it("returns timeout message on ECONNABORTED", () => {
      expect(getApiError({ code: "ECONNABORTED" })).toBe(
        "The request timed out. Please try again."
      );
    });

    it("returns network connectivity message when response is missing", () => {
      expect(getApiError(new Error("Network Error"))).toBe(
        "Cannot connect to the API. Check that the backend is running."
      );
    });
  });

  describe("uploadDocument", () => {
    it("builds FormData, attaches Bearer token, and reports clamped upload progress", async () => {
      const file = new File(["hello world"], "policy.pdf", { type: "application/pdf" });
      const onUploadProgress = vi.fn();
      mockClient.post.mockImplementation(async (_url, _body, config) => {
        config.onUploadProgress({ loaded: 50, total: 100 });
        config.onUploadProgress({ loaded: 150, total: 100 });
        config.onUploadProgress({ loaded: 10, total: 0 });
        return { data: { document_id: "doc-1", chunks_created: 2 } };
      });

      const result = await uploadDocument(
        fakeInstance,
        fakeAccount,
        file,
        "internal",
        "Engineering",
        { uploadId: "upload-123", onUploadProgress }
      );

      expect(result).toEqual({ document_id: "doc-1", chunks_created: 2 });
      expect(mockGetAccessToken).toHaveBeenCalledWith(fakeInstance, fakeAccount);
      expect(mockClient.post).toHaveBeenCalledTimes(1);

      const [url, body, config] = mockClient.post.mock.calls[0];
      expect(url).toBe("/documents/upload");
      expect(body).toBeInstanceOf(FormData);
      expect(body.get("file")).toBe(file);
      expect(body.get("classification")).toBe("internal");
      expect(body.get("department")).toBe("Engineering");
      expect(body.get("upload_id")).toBe("upload-123");
      expect(config.headers).toEqual({ Authorization: "Bearer mock-access-token" });
      expect(onUploadProgress.mock.calls).toEqual([[50], [100]]);
    });

    it("omits upload_id and defaults department to empty string when omitted", async () => {
      const file = new File(["text"], "notes.txt", { type: "text/plain" });

      await uploadDocument(fakeInstance, fakeAccount, file, "public");

      const [, body] = mockClient.post.mock.calls[0];
      expect(body.get("department")).toBe("");
      expect(body.has("upload_id")).toBe(false);
    });
  });

  describe("document management endpoints", () => {
    it("URL-encodes uploadId in getUploadProgress", async () => {
      mockClient.get.mockResolvedValue({ data: { status: "indexing", chunks_processed: 4 } });

      const result = await getUploadProgress(fakeInstance, fakeAccount, "id/with space?x=1");

      expect(result).toEqual({ status: "indexing", chunks_processed: 4 });
      expect(mockClient.get).toHaveBeenCalledWith(
        "/documents/upload-progress/id%2Fwith%20space%3Fx%3D1",
        { headers: { Authorization: "Bearer mock-access-token" } }
      );
    });

    it("fetches authorized documents with Bearer header", async () => {
      mockClient.get.mockResolvedValue({ data: { documents: [{ document_id: "doc-1" }] } });

      const result = await getDocuments(fakeInstance, fakeAccount);

      expect(result).toEqual({ documents: [{ document_id: "doc-1" }] });
      expect(mockClient.get).toHaveBeenCalledWith("/documents", {
        headers: { Authorization: "Bearer mock-access-token" }
      });
    });

    it("URL-encodes documentId in deleteDocument", async () => {
      mockClient.delete.mockResolvedValue({ data: { deleted: true } });

      const result = await deleteDocument(fakeInstance, fakeAccount, "doc/123?foo=bar");

      expect(result).toEqual({ deleted: true });
      expect(mockClient.delete).toHaveBeenCalledWith("/documents/doc%2F123%3Ffoo%3Dbar", {
        headers: { Authorization: "Bearer mock-access-token" }
      });
    });
  });

  describe("searchDocuments and askDocuments", () => {
    it("omits document_id for unscoped search and includes it when scoped", async () => {
      await searchDocuments(fakeInstance, fakeAccount, "retention", 5);
      await searchDocuments(fakeInstance, fakeAccount, "retention", 3, "doc-42");

      expect(mockClient.post).toHaveBeenNthCalledWith(
        1,
        "/retrieval/search",
        { query: "retention", top_k: 5 },
        {
          headers: {
            Authorization: "Bearer mock-access-token",
            "Content-Type": "application/json"
          }
        }
      );
      expect(mockClient.post).toHaveBeenNthCalledWith(
        2,
        "/retrieval/search",
        { query: "retention", top_k: 3, document_id: "doc-42" },
        {
          headers: {
            Authorization: "Bearer mock-access-token",
            "Content-Type": "application/json"
          }
        }
      );
    });

    it("omits document_id for unscoped ask and includes it when scoped", async () => {
      await askDocuments(fakeInstance, fakeAccount, "What is RPO?", 5);
      await askDocuments(fakeInstance, fakeAccount, "What is RPO?", 10, "doc-99");

      expect(mockClient.post).toHaveBeenNthCalledWith(
        1,
        "/retrieval/ask",
        { query: "What is RPO?", top_k: 5 },
        {
          headers: {
            Authorization: "Bearer mock-access-token",
            "Content-Type": "application/json"
          }
        }
      );
      expect(mockClient.post).toHaveBeenNthCalledWith(
        2,
        "/retrieval/ask",
        { query: "What is RPO?", top_k: 10, document_id: "doc-99" },
        {
          headers: {
            Authorization: "Bearer mock-access-token",
            "Content-Type": "application/json"
          }
        }
      );
    });
  });

  describe("extractDocuments", () => {
    it("sends extraction payload with 300-second timeout, optional fields, and document_id", async () => {
      const fields = [{ name: "Archive retention", value_type: "text" }];

      await extractDocuments(
        fakeInstance,
        fakeAccount,
        "Extract retention",
        fields,
        7,
        true,
        "doc-77"
      );

      expect(mockClient.post).toHaveBeenCalledWith(
        "/retrieval/extract",
        {
          query: "Extract retention",
          top_k: 7,
          allow_external_processing: true,
          fields,
          document_id: "doc-77"
        },
        {
          timeout: 300000,
          headers: {
            Authorization: "Bearer mock-access-token",
            "Content-Type": "application/json"
          }
        }
      );
    });

    it("omits fields and document_id when not provided", async () => {
      await extractDocuments(fakeInstance, fakeAccount, "Extract summary");

      expect(mockClient.post).toHaveBeenCalledWith(
        "/retrieval/extract",
        {
          query: "Extract summary",
          top_k: 5,
          allow_external_processing: false
        },
        {
          timeout: 300000,
          headers: {
            Authorization: "Bearer mock-access-token",
            "Content-Type": "application/json"
          }
        }
      );
    });
  });

  describe("checkHealth", () => {
    it("calls /health with an 8-second timeout and no auth header", async () => {
      mockClient.get.mockResolvedValue({ data: { status: "healthy" } });

      const result = await checkHealth();

      expect(result).toEqual({ status: "healthy" });
      expect(mockClient.get).toHaveBeenCalledWith("/health", { timeout: 8000 });
      expect(mockGetAccessToken).not.toHaveBeenCalled();
    });
  });
});
