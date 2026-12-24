import {
  PublicClientApplication,
  InteractionRequiredAuthError
} from "@azure/msal-browser";

const tenantId = import.meta.env.VITE_ENTRA_TENANT_ID;
const clientId = import.meta.env.VITE_ENTRA_CLIENT_ID;
const apiClientId = import.meta.env.VITE_ENTRA_API_CLIENT_ID;

if (!tenantId || !clientId || !apiClientId) {
  throw new Error("Microsoft Entra environment configuration is incomplete.");
}

export const apiScopes = [
  `api://${apiClientId}/access_as_user`
];

export const msalInstance = new PublicClientApplication({
  auth: {
    clientId,
    authority: `https://login.microsoftonline.com/${tenantId}`,
    redirectUri:
      import.meta.env.VITE_ENTRA_REDIRECT_URI || window.location.origin,
    postLogoutRedirectUri: window.location.origin
  },
  cache: {
    cacheLocation: "sessionStorage",
    storeAuthStateInCookie: false
  }
});

export async function getAccessToken(instance, account) {
  if (!account) {
    throw new Error("Sign in before accessing enterprise documents.");
  }

  const request = {
    account,
    scopes: apiScopes
  };

  try {
    const result = await instance.acquireTokenSilent(request);
    return result.accessToken;
  } catch (error) {
    if (error instanceof InteractionRequiredAuthError) {
      const result = await instance.acquireTokenPopup(request);
      return result.accessToken;
    }
    throw error;
  }
}
