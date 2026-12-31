export const E2E_ACCOUNT = {
  homeAccountId: "e2e-home-account-1",
  environment: "login.microsoftonline.com",
  tenantId: "e2e-tenant-id",
  username: "analyst@example.com",
  localAccountId: "e2e-local-id-1",
  name: "Test Analyst"
};

const MOCK_AUTH_MODULE = `
const account = ${JSON.stringify(E2E_ACCOUNT)};
const logger = {
  clone: () => logger,
  verbose: () => {},
  verbosePii: () => {},
  info: () => {},
  infoPii: () => {},
  warning: () => {},
  warningPii: () => {},
  error: () => {},
  errorPii: () => {},
  trace: () => {},
  tracePii: () => {},
  isPiiLoggingEnabled: () => false
};

export const apiScopes = ["api://e2e-api/access_as_user"];

export const msalInstance = {
  initialize: async () => {},
  handleRedirectPromise: async () => null,
  initializeWrapperLibrary: () => {},
  addEventCallback: () => "e2e-cb-1",
  removeEventCallback: () => {},
  enableAccountStorageEvents: () => {},
  disableAccountStorageEvents: () => {},
  getAllAccounts: () => [account],
  getActiveAccount: () => account,
  setActiveAccount: () => {},
  getLogger: () => logger,
  setLogger: () => {},
  getConfiguration: () => ({
    auth: {
      clientId: "e2e-frontend-client",
      authority: "https://login.microsoftonline.com/e2e-tenant-id",
      redirectUri: window.location.origin
    },
    cache: { cacheLocation: "sessionStorage", storeAuthStateInCookie: false }
  }),
  getTokenCache: () => ({}),
  acquireTokenSilent: async () => ({ accessToken: "e2e-mock-bearer-token" }),
  acquireTokenPopup: async () => ({ accessToken: "e2e-mock-bearer-token" }),
  loginPopup: async () => ({ account }),
  logoutPopup: async () => {},
  logoutRedirect: async () => {}
};

export async function getAccessToken() {
  return "e2e-mock-bearer-token";
}
`;

export async function installMockAuth(page) {
  await page.route("https://login.microsoftonline.com/**", (route) =>
    route.abort("blockedbyclient")
  );
  await page.route("**/src/lib/auth.js*", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/javascript",
      body: MOCK_AUTH_MODULE
    })
  );
  await page.addInitScript((homeAccountId) => {
    window.sessionStorage.setItem(
      `eviden_last_activity_${homeAccountId}`,
      String(Date.now())
    );
  }, E2E_ACCOUNT.homeAccountId);
}
