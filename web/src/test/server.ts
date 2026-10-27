import { HttpResponse, http } from "msw";
import { setupServer } from "msw/node";
import { HOST } from "./fixtures";

// Lowest-priority default: the alerts empty state asks how many hosts report.
export const server = setupServer(
  http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
);
