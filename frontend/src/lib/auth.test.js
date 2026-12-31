import { beforeEach, describe, expect, it, vi } from "vitest";

class FakeInteractionRequiredAuthError extends Error {
  constructor(message = "interaction required") {
    super(message);
    this.name = "InteractionRequiredAuthError";
  }
}

const mockPublicClientApplication = vi.fn(function MockPCA(config) {
  this.config = config;
});

vi.mock("@azure/msal-browser", () => ({
  PublicClientApplication: mockPublicClientApplication,
  InteractionRequiredAuthError: FakeInteractionRequiredAuthError
}));

async function loadAuthModule() {
  vi.resetModules();
  return import("./auth");
}

describe("auth helper", () => {
  beforeEach(() => {
    vi.stubEnv("VITE_ENTRA_TENANT_ID", "test-tenant-id");
    vi.stubEnv("VITE_ENTRA_CLIENT_ID", "test-frontend-client-id");
    vi.stubEnv("VITE_ENTRA_API_CLIENT_ID", "test-api-client-id");
    vi.stubEnv("VITE_ENTRA_REDIRECT_URI", "http://localhost:5173");
    mockPublicClientApplication.mockClear();
  });

  it("throws when any required Entra environment variable is missing", async () => {
    for (const envKey of [
      "VITE_ENTRA_TENANT_ID",
      "VITE_ENTRA_CLIENT_ID",
      "VITE_ENTRA_API_CLIENT_ID"
    ]) {
      vi.stubEnv(envKey, "");
      await expect(loadAuthModule()).rejects.toThrow(
        "Microsoft Entra environment configuration is incomplete."
      );
      vi.stubEnv(envKey, `restored-${envKey}`);
    }
  });

  it("builds expected apiScopes and MSAL instance configuration", async () => {
    const { apiScopes, msalInstance } = await loadAuthModule();

    expect(apiScopes).toEqual(["api://test-api-client-id/access_as_user"]);
    expect(mockPublicClientApplication).toHaveBeenCalledTimes(1);
    expect(msalInstance.config.auth.clientId).toBe("test-frontend-client-id");
    expect(msalInstance.config.auth.authority).toBe(
      "https://login.microsoftonline.com/test-tenant-id"
    );
    expect(msalInstance.config.cache).toEqual({
      cacheLocation: "sessionStorage",
      storeAuthStateInCookie: false
    });
  });

  it("throws when account is missing", async () => {
    const { getAccessToken } = await loadAuthModule();
    const instance = {
      acquireTokenSilent: vi.fn(),
      acquireTokenPopup: vi.fn()
    };

    await expect(getAccessToken(instance, null)).rejects.toThrow(
      "Sign in before accessing enterprise documents."
    );
    expect(instance.acquireTokenSilent).not.toHaveBeenCalled();
    expect(instance.acquireTokenPopup).not.toHaveBeenCalled();
  });

  it("returns token from acquireTokenSilent without invoking popup", async () => {
    const { getAccessToken, apiScopes } = await loadAuthModule();
    const account = { homeAccountId: "acct-1" };
    const instance = {
      acquireTokenSilent: vi.fn().mockResolvedValue({ accessToken: "silent-token" }),
      acquireTokenPopup: vi.fn()
    };

    const token = await getAccessToken(instance, account);

    expect(token).toBe("silent-token");
    expect(instance.acquireTokenSilent).toHaveBeenCalledWith({
      account,
      scopes: apiScopes
    });
    expect(instance.acquireTokenPopup).not.toHaveBeenCalled();
  });

  it("falls back to acquireTokenPopup on InteractionRequiredAuthError", async () => {
    const { getAccessToken, apiScopes } = await loadAuthModule();
    const account = { homeAccountId: "acct-2" };
    const instance = {
      acquireTokenSilent: vi
        .fn()
        .mockRejectedValue(new FakeInteractionRequiredAuthError()),
      acquireTokenPopup: vi.fn().mockResolvedValue({ accessToken: "popup-token" })
    };

    const token = await getAccessToken(instance, account);

    expect(token).toBe("popup-token");
    expect(instance.acquireTokenPopup).toHaveBeenCalledWith({
      account,
      scopes: apiScopes
    });
  });

  it("propagates non-interaction authentication errors without popup fallback", async () => {
    const { getAccessToken } = await loadAuthModule();
    const account = { homeAccountId: "acct-3" };
    const unexpected = new Error("tenant_unreachable");
    const instance = {
      acquireTokenSilent: vi.fn().mockRejectedValue(unexpected),
      acquireTokenPopup: vi.fn()
    };

    await expect(getAccessToken(instance, account)).rejects.toThrow("tenant_unreachable");
    expect(instance.acquireTokenPopup).not.toHaveBeenCalled();
  });
});
