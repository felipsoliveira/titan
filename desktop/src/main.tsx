import React from "react";
import ReactDOM from "react-dom/client";

import App from "./App";
import { Splash } from "./components/Splash";
import "./styles.css";

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <App />
    <Splash />
  </React.StrictMode>,
);
