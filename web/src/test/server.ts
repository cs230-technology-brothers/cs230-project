import { HttpResponse, http } from "msw";
import { setupServer } from "msw/node";
import { HOST, OVERVIEW, alertPage } from "./fixtures";

// Lowest-priority defaults: the alerts empty state asks how many hosts report; the detection page lists groups; the header bell polls alerts and `/` lands on the overview.
export const server = setupServer(
  http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
  http.get("/api/v1/alerts", () => HttpResponse.json(alertPage([], 0))),
  http.get("/api/v1/overview", () => HttpResponse.json(OVERVIEW)),
  http.get("/api/v1/host-groups", () => HttpResponse.json({ items: [] })),
);
