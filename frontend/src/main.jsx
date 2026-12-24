import React from "react";
import ReactDOM from "react-dom/client";
import { MsalProvider } from "@azure/msal-react";
import { msalInstance } from "./lib/auth";
import App from "./App";
import "./index.css";

async function bootstrap() {
  await msalInstance.initialize();
  await msalInstance.handleRedirectPromise();

  ReactDOM.createRoot(document.getElementById("root")).render(
    <React.StrictMode>
      <MsalProvider instance={msalInstance}>
        <App />
      </MsalProvider>
    </React.StrictMode>
  );
}

bootstrap().catch((error) => {
  console.error("Application initialization failed:", error);

  document.getElementById("root").innerHTML =
    '<main style="padding:40px;font-family:sans-serif;color:#e5e7eb;background:#090d18;min-height:100vh"><h2>Application initialization failed</h2><p>Check the frontend configuration and refresh.</p></main>';
});
