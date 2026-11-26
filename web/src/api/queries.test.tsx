import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
import { HttpResponse, http } from "msw";
import { describe, expect, it, vi } from "vitest";
import { RelTime } from "../components/bits";
import { showInvisible } from "../lib/redact";
import { HOST } from "../test/fixtures";
import { server } from "../test/server";
import { livePollMs, SESSION_POLL_MS, useHosts } from "./queries";

describe("live polling", () => {
  it("polls what hangs off a session only while it has not ended", () => {
    expect(livePollMs(null)).toBe(SESSION_POLL_MS);
    expect(livePollMs("2026-10-25T12:00:00Z")).toBe(false);
    expect(livePollMs(undefined)).toBe(false); // not loaded yet
  });
});

describe("hosts", () => {
  it("pages through every host, not the first 200", async () => {
    const asked: (string | null)[] = [];
    server.use(
      http.get("/api/v1/hosts", ({ request }) => {
        const after = new URL(request.url).searchParams.get("after");
        asked.push(after);
        return HttpResponse.json(
          after === null
            ? { items: [{ ...HOST, id: "a" }], next_cursor: "c1" }
            : { items: [{ ...HOST, id: "b" }], next_cursor: null },
        );
      }),
    );
    function Count() {
      const q = useHosts();
      return <p>{q.data ? `${q.data.items.length} hosts` : "loading"}</p>;
    }
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <Count />
      </QueryClientProvider>,
    );
    await waitFor(() => {
      expect(screen.getByText("2 hosts")).toBeInTheDocument();
    });
    expect(asked).toEqual([null, "c1"]);
  });
});

describe("command text", () => {
  it("shows bidi and invisible format characters as visible escapes", () => {
    expect(showInvisible("ls \u202Egpj.txt")).toBe("ls <U+202E>gpj.txt");
    expect(showInvisible("a\u2066b\u2069\u200Bc\u0007")).toBe(
      "a<U+2066>b<U+2069><U+200B>c<U+0007>",
    );
    expect(showInvisible("tab\there, plain ünïcode ✓")).toBe("tab\there, plain ünïcode ✓");
  });
});

describe("relative times", () => {
  it("move on with a shared clock instead of freezing at the first render", () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval", "Date"] });
    try {
      const iso = new Date(Date.now() - 5 * 60_000).toISOString();
      render(<RelTime iso={iso} />);
      expect(screen.getByText(/^5 min ago$/)).toBeInTheDocument();
      act(() => {
        vi.advanceTimersByTime(10 * 60_000);
      });
      expect(screen.getByText(/^15 min ago$/)).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });
});
