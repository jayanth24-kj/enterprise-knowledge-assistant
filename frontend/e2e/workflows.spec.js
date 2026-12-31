import { expect, test } from "@playwright/test";
import { installMockAuth } from "./fixtures/authFixture";

const API_ORIGIN = "http://127.0.0.1:8000";

const INITIAL_DOCS = [
  {
    document_id: "doc-handbook",
    source: "northstar_handbook.pdf",
    file_type: "pdf",
    classification: "internal",
    department: "Operations",
    chunks_count: 300,
    pages_processed: 100
  }
];

test.describe("Authenticated workflows (mocked API & MSAL)", () => {
  test.beforeEach(async ({ page }) => {
    await installMockAuth(page);
    await page.route(`${API_ORIGIN}/health`, (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ status: "healthy" })
      })
    );
  });

  test("Workflow A: uploads a synthetic PDF, shows progress, and refreshes library", async ({
    page
  }) => {
    let documents = [...INITIAL_DOCS];
    let pollCount = 0;

    await page.route(`${API_ORIGIN}/documents`, (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ documents })
      })
    );

    await page.route(`${API_ORIGIN}/documents/upload-progress/**`, (route) => {
      pollCount += 1;
      const payload =
        pollCount === 1
          ? {
              status: "processing",
              stage: "indexing",
              chunks_processed: 2,
              message: "Indexing chunks"
            }
          : {
              status: "completed",
              stage: "completed",
              chunks_processed: 4,
              message: "Completed"
            };
      return route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(payload)
      });
    });

    await page.route(`${API_ORIGIN}/documents/upload`, async (route) => {
      await new Promise((resolve) => setTimeout(resolve, 650));
      const newDoc = {
        document_id: "doc-uploaded",
        source: "synthetic_policy.pdf",
        file_type: "pdf",
        classification: "internal",
        department: "Security",
        chunks_count: 4,
        pages_processed: 2
      };
      documents = [...documents, newDoc];
      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: JSON.stringify({
          document_id: "doc-uploaded",
          source: "synthetic_policy.pdf",
          chunks_created: 4,
          pages_processed: 2
        })
      });
    });

    await page.goto("/");
    await expect(page.getByText("Test Analyst")).toBeVisible();

    await page.getByRole("button", { name: "Document Library" }).click();
    await expect(page.getByText("northstar_handbook.pdf")).toBeVisible();

    await page.locator("#document-file").setInputFiles({
      name: "synthetic_policy.pdf",
      mimeType: "application/pdf",
      buffer: Buffer.from("%PDF-1.4 synthetic policy fixture")
    });
    await expect(page.getByText("synthetic_policy.pdf")).toBeVisible();

    await page.getByRole("button", { name: "Upload document" }).click();
    await expect(page.getByRole("progressbar", { name: "Document upload progress" })).toBeVisible();

    await expect(page.getByText("Document successfully ingested.")).toBeVisible();
    await expect(
      page.getByText("synthetic_policy.pdf · 4 chunks created · 2 pages processed.")
    ).toBeVisible();
    await expect(page.locator(".library-document-row", { hasText: "synthetic_policy.pdf" })).toBeVisible();
    expect(pollCount).toBeGreaterThanOrEqual(1);
  });

  test("Workflow B: scoped RAG Q&A sends document_id, navigates [S1], and handles abstention", async ({
    page
  }) => {
    const capturedPayloads = [];

    await page.route(`${API_ORIGIN}/documents`, (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ documents: INITIAL_DOCS })
      })
    );

    await page.route(`${API_ORIGIN}/retrieval/ask`, async (route) => {
      const payload = route.request().postDataJSON();
      capturedPayloads.push(payload);

      if (payload.query.includes("Wi-Fi")) {
        return route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            status: "insufficient_evidence",
            query: payload.query,
            answer:
              "I couldn't find sufficiently relevant information in the documents you are authorized to access.",
            sources: []
          })
        });
      }

      return route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "answered",
          query: payload.query,
          answer: "Completed supplier assessments are retained 7 years [S1].",
          sources: [
            {
              source_id: "S1",
              document_id: "doc-handbook",
              source: "northstar_handbook.pdf",
              file_type: "pdf",
              chunk_id: "c-7",
              page_number: 7,
              content: "Atlas archive retains completed supplier assessments exactly 7 years.",
              relevance_score: 4.2,
              cosine_similarity: 0.78,
              score_type: "reranker_logit"
            }
          ]
        })
      });
    });

    await page.goto("/");
    const scope = page.getByLabel("Scope search to a document");
    await expect(scope.locator("option", { hasText: "northstar_handbook.pdf" })).toBeAttached();
    await scope.selectOption("doc-handbook");

    await page
      .getByPlaceholder(/Ask anything about your enterprise documents/i)
      .fill("How long are supplier assessments retained?");
    await page.getByTitle("Search knowledge").click();

    await expect(page.getByText(/retained 7 years/i)).toBeVisible();
    expect(capturedPayloads[0]).toEqual({
      query: "How long are supplier assessments retained?",
      top_k: 5,
      document_id: "doc-handbook"
    });

    await page.locator(".answer-text a", { hasText: "[S1]" }).click();
    await expect(page).toHaveURL(/#source-S1$/);
    await expect(page.locator("#source-S1")).toBeVisible();
    await expect(page.getByText("RERANKER SCORE")).toBeVisible();

    // Unanswerable query abstains cleanly.
    await page.locator(".answer-topline button", { hasText: "New research" }).click();
    await page
      .getByPlaceholder(/Ask anything about your enterprise documents/i)
      .fill("What is the corporate Wi-Fi password?");
    await page.getByTitle("Search knowledge").click();

    await expect(page.getByText("Insufficient supporting evidence")).toBeVisible();
    await expect(page.getByText("No authorised evidence found")).toBeVisible();
  });

  test("Workflow C: structured extraction gates consent, shows conflict, and resets consent", async ({
    page
  }) => {
    await page.route(`${API_ORIGIN}/documents`, (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ documents: INITIAL_DOCS })
      })
    );

    let extractCalled = 0;
    await page.route(`${API_ORIGIN}/retrieval/extract`, (route) => {
      extractCalled += 1;
      return route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "conflict",
          fields_found: 0,
          fields_count: 1,
          results_count: 2,
          conflicting_fields_count: 1,
          conflicting_fields: ["Primary region"],
          missing_fields: [],
          fields: [
            {
              field: "Primary region",
              status: "conflict",
              candidate_values: [
                {
                  value: "APAC",
                  evidence_count: 1,
                  evidence: [
                    {
                      document_id: "doc-1",
                      chunk_id: "c-1",
                      source: "policy_alpha.txt",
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
                      document_id: "doc-2",
                      chunk_id: "c-2",
                      source: "policy_beta.md",
                      page_number: null,
                      text: "Primary region is EMEA."
                    }
                  ]
                }
              ]
            }
          ]
        })
      });
    });

    await page.goto("/");
    await page.getByRole("button", { name: "Structured Extraction" }).click();

    await page.getByLabel(/WHAT INFORMATION DO YOU NEED/i).fill("Extract primary region");
    await page.getByRole("button", { name: "Extract information" }).click();

    await expect(page.getByRole("alert")).toContainText(/Consent to configured LLM processing/i);
    expect(extractCalled).toBe(0);

    const consent = page.getByRole("checkbox");
    await consent.check();
    await page.getByRole("button", { name: "Extract information" }).click();

    await expect(page.getByText("Conflict detected")).toBeVisible();
    await expect(page.getByText("APAC", { exact: true })).toBeVisible();
    await expect(page.getByText("EMEA", { exact: true })).toBeVisible();
    await expect(page.getByText("policy_alpha.txt · Page 1")).toBeVisible();
    await expect(consent).not.toBeChecked();
    expect(extractCalled).toBe(1);
  });

  test("Workflow D: handles HTTP 401, 403, 500, and network failures without crashing", async ({
    page
  }) => {
    await page.route(`${API_ORIGIN}/documents`, (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ documents: INITIAL_DOCS })
      })
    );

    const scenarios = [
      {
        label: "401",
        handler: (route) =>
          route.fulfill({
            status: 401,
            contentType: "application/json",
            body: JSON.stringify({ detail: "Token expired." })
          }),
        expected: "Token expired."
      },
      {
        label: "403",
        handler: (route) =>
          route.fulfill({
            status: 403,
            contentType: "application/json",
            body: JSON.stringify({ detail: "Access denied for this document." })
          }),
        expected: "Access denied for this document."
      },
      {
        label: "500",
        handler: (route) =>
          route.fulfill({
            status: 500,
            contentType: "application/json",
            body: JSON.stringify({ detail: "Internal server error." })
          }),
        expected: "Internal server error."
      },
      {
        label: "network",
        handler: (route) => route.abort("failed"),
        expected: "Cannot connect to the API. Check that the backend is running."
      }
    ];

    await page.goto("/");

    for (const scenario of scenarios) {
      await page.unroute(`${API_ORIGIN}/retrieval/ask`);
      await page.route(`${API_ORIGIN}/retrieval/ask`, scenario.handler);

      const box = page.getByPlaceholder(/Ask anything about your enterprise documents/i);
      await box.fill(`Trigger ${scenario.label} error`);
      await page.getByTitle("Search knowledge").click();

      await expect(page.getByText(scenario.expected)).toBeVisible();
    }
  });
});
