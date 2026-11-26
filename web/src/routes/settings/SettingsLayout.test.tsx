import { screen, within } from "@testing-library/react";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { signedIn } from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

describe("settings layout", () => {
  it("sends the old /model address to Settings → Model", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/model/releases", () => HttpResponse.json({ items: [] })),
    );
    const { container } = renderApp("/model");
    expect(await screen.findByRole("heading", { name: "Model", level: 1 })).toBeInTheDocument();
    const sub = screen.getByRole("navigation", { name: "Settings sections" });
    expect(within(sub).getByRole("link", { name: "Model" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(
      within(sub)
        .getAllByRole("link")
        .map((l) => l.textContent),
    ).toEqual(["Detection", "Host groups", "Suppressions", "Notifications", "Model"]);
    const primary = screen.getByRole("navigation", { name: "Primary" });
    expect(within(primary).getByRole("link", { name: "Settings" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});
