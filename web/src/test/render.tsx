import { QueryClient } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { AppRoutes, Providers } from "../App";
import type { Session } from "../auth/session";

export const SESSION: Session = {
  user: { id: "u1", email: "ana@lab.example", role: "analyst" },
  must_change_password: false,
  csrf_token: "csrf-1",
  expires_at: "2026-10-26T00:00:00Z",
  idle_expires_at: "2026-10-25T02:00:00Z",
};

export function renderApp(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const view = render(
    <Providers client={client}>
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </Providers>,
  );
  return { ...view, client };
}
