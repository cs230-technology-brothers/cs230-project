import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { HOST, signedIn } from "../test/fixtures";
import { renderApp } from "../test/render";
import { server } from "../test/server";

const SECRET = "rge_enroll_s3cr3t_value";
const SILENT = {
  ...HOST,
  id: "h2",
  name: "lab-vm-2",
  health: {
    status: "silent" as const,
    conditions: [{ code: "silent" as const, message: "No contact for 2 h" }],
  },
};

describe("hosts", () => {
  it("shows health as a label with its condition, and no admin actions for an analyst", async () => {
    server.use(
      ...signedIn("analyst"),
      http.get("/api/v1/hosts", () =>
        HttpResponse.json({ items: [HOST, SILENT], next_cursor: null }),
      ),
    );
    const { container } = renderApp("/hosts");
    const row = (await screen.findByRole("rowheader", { name: "lab-vm-2" })).closest("tr")!;
    expect(within(row).getByText("Silent")).toBeInTheDocument();
    expect(within(row).getByText("No contact for 2 h")).toBeInTheDocument();
    expect(screen.getByText(/1 need attention/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add host" })).not.toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("lets an admin add a host and shows the enrollment token once", async () => {
    let body: unknown;
    let csrf: string | null = null;
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
      http.post("/api/v1/hosts", async ({ request }) => {
        body = await request.json();
        csrf = request.headers.get("x-csrf-token");
        return HttpResponse.json(
          { enrollment_token: SECRET, expires_at: "2099-01-01T00:00:00Z", host_id: "h9" },
          { status: 201 },
        );
      }),
    );
    const { container } = renderApp("/hosts");
    await userEvent.click(await screen.findByRole("button", { name: "Add host" }));
    await userEvent.type(screen.getByLabelText("Host name"), "lab-vm-9");
    await userEvent.click(screen.getByRole("button", { name: "Add host and issue token" }));

    const reveal = await screen.findByRole("region", { name: "Enrollment token for lab-vm-9" });
    expect(within(reveal).getByLabelText("Enrollment token")).toHaveValue(SECRET);
    expect(reveal).toHaveTextContent("Shown once.");
    expect(body).toEqual({ name: "lab-vm-9" });
    expect(csrf).toBe("csrf-1");
    expect(await axe(container)).toHaveNoViolations();

    await userEvent.click(within(reveal).getByRole("button", { name: "Done, hide it" }));
    expect(screen.queryByDisplayValue(SECRET)).not.toBeInTheDocument();
  });

  it("states an empty fleet", async () => {
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [], next_cursor: null })),
    );
    renderApp("/hosts");
    expect(
      await screen.findByText("No hosts enrolled yet. Add one to issue its enrollment token."),
    ).toBeInTheDocument();
  });

  it("shows the cause and a retry when the server fails", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/hosts", () => HttpResponse.json({ error: "boom" }, { status: 503 })),
    );
    renderApp("/hosts");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("the server returned 503");
    expect(within(alert).getByRole("button", { name: "Retry" })).toBeInTheDocument();
  });
});
