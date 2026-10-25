import { useEffect, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router";
import { setUnauthenticatedHandler } from "./api/client";
import { PublicOnly, RequireSession } from "./auth/guards";
import { endSession } from "./auth/session";
import { ChangePasswordPage } from "./routes/ChangePasswordPage";
import { LoginPage } from "./routes/LoginPage";
import { NotFound, Placeholder } from "./routes/Placeholder";

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: 1, refetchOnWindowFocus: true },
    },
  });
}

/** Any 401 from the api (expired, revoked or guessed-out session) signs the user out in the UI. */
export function Providers({ client, children }: { client: QueryClient; children: ReactNode }) {
  useEffect(() => {
    setUnauthenticatedHandler(() => {
      endSession(client);
    });
    return () => {
      setUnauthenticatedHandler(null);
    };
  }, [client]);
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<PublicOnly />}>
        <Route path="/login" element={<LoginPage />} />
      </Route>
      <Route element={<RequireSession />}>
        <Route index element={<Navigate to="/alerts" replace />} />
        <Route path="/alerts" element={<Placeholder title="Alerts" />} />
        <Route path="/sessions" element={<Placeholder title="Sessions" />} />
        <Route path="/hosts" element={<Placeholder title="Hosts" />} />
        <Route path="/model" element={<Placeholder title="Model" />} />
        <Route path="/password" element={<ChangePasswordPage />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}

const queryClient = createQueryClient();

export function App() {
  return (
    <Providers client={queryClient}>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </Providers>
  );
}
