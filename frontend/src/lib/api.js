import axios from "axios";
import { getAccessToken } from "./auth";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000",
  timeout: 90000
});

export async function uploadDocument(instance, account, file, classification, department, options = {}) {
  const token = await getAccessToken(instance, account);
  const form = new FormData();

  form.append("file", file);
  form.append("classification", classification);
  form.append("department", department || "");
  if (options.uploadId) {
    form.append("upload_id", options.uploadId);
  }

  const response = await api.post("/documents/upload", form, {
    headers: {
      Authorization: `Bearer ${token}`
    },
    onUploadProgress: (event) => {
      if (event.total && typeof options.onUploadProgress === "function") {
        const percent = Math.min(100, Math.round((event.loaded / event.total) * 100));
        options.onUploadProgress(percent);
      }
    }
  });

  return response.data;
}

export async function getUploadProgress(instance, account, uploadId) {
  const token = await getAccessToken(instance, account);
  const response = await api.get(
    `/documents/upload-progress/${encodeURIComponent(uploadId)}`,
    { headers: { Authorization: `Bearer ${token}` } }
  );
  return response.data;
}

export async function getDocuments(instance, account) {
  const token = await getAccessToken(instance, account);
  const response = await api.get("/documents", {
    headers: { Authorization: `Bearer ${token}` }
  });
  return response.data;
}

export async function deleteDocument(instance, account, documentId) {
  const token = await getAccessToken(instance, account);
  const response = await api.delete(
    `/documents/${encodeURIComponent(documentId)}`,
    { headers: { Authorization: `Bearer ${token}` } }
  );
  return response.data;
}

export async function searchDocuments(instance, account, query, topK = 5, documentId = "") {
  const token = await getAccessToken(instance, account);
  const payload = { query, top_k: topK };
  if (documentId) {
    payload.document_id = documentId;
  }

  const response = await api.post(
    "/retrieval/search",
    payload,
    {
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json"
      }
    }
  );

  return response.data;
}

export async function askDocuments(instance, account, query, topK = 5, documentId = "") {
  const token = await getAccessToken(instance, account);
  const payload = { query, top_k: topK };
  if (documentId) {
    payload.document_id = documentId;
  }

  const response = await api.post(
    "/retrieval/ask",
    payload,
    {
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json"
      }
    }
  );

  return response.data;
}
export async function checkHealth() {
  const response = await api.get("/health", { timeout: 8000 });
  return response.data;
}

export function getApiError(error) {
  const detail = error?.response?.data?.detail;
  const message = error?.response?.data?.message;

  if (typeof detail === "string") return detail;
  if (typeof message === "string") return message;
  if (error?.code === "ECONNABORTED") return "The request timed out. Please try again.";
  if (!error?.response) return "Cannot connect to the API. Check that the backend is running.";

  return `Request failed with status ${error.response.status}.`;
}


export async function extractDocuments(
  instance,
  account,
  query,
  fields,
  topK = 5,
  allowExternalProcessing = false,
  documentId = ""
) {
  const token = await getAccessToken(instance, account);

  const payload = {
    query,
    top_k: topK,
    allow_external_processing: allowExternalProcessing
  };

  if (Array.isArray(fields)) {
    payload.fields = fields;
  }
  if (documentId) {
    payload.document_id = documentId;
  }

  const response = await api.post(
    "/retrieval/extract",
    payload,
    {
      timeout: 300000,
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json"
      }
    }
  );

  return response.data;
}
