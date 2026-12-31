import { vi } from "vitest";

export function createMockAccount(overrides = {}) {
  return {
    homeAccountId: "acct-home-1",
    environment: "login.microsoftonline.com",
    tenantId: "test-tenant-id",
    username: "analyst@example.com",
    name: "Test Analyst",
    ...overrides
  };
}

export function createMockMsalInstance(overrides = {}) {
  return {
    loginPopup: vi.fn().mockResolvedValue({}),
    logoutPopup: vi.fn().mockResolvedValue({}),
    logoutRedirect: vi.fn().mockResolvedValue({}),
    acquireTokenSilent: vi.fn().mockResolvedValue({ accessToken: "mock-token" }),
    acquireTokenPopup: vi.fn().mockResolvedValue({ accessToken: "mock-popup-token" }),
    ...overrides
  };
}

export function createMockMsalState({ authenticated = false, account = null, instance } = {}) {
  const activeAccount = authenticated ? account || createMockAccount() : null;
  return {
    authenticated,
    accounts: activeAccount ? [activeAccount] : [],
    instance: instance || createMockMsalInstance()
  };
}
