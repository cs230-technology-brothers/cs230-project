import { useEffect, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router";
import { setUnauthenticatedHandler } from "./api/client";
import { PublicOnly, RequireSession } from "./auth/guards";
import { endSession } from "./auth/session";
import { AlertDetailPage } from "./routes/AlertDetailPage";
import { AlertsPage } from "./routes/AlertsPage";
import { ChangePasswordPage } from "./routes/ChangePasswordPage";
import { HostsPage } from "./routes/HostsPage";
import { LoginPage } from "./routes/LoginPage";
import { OverviewPage } from "./routes/OverviewPage";
import { NotFound } from "./routes/Placeholder";
import { SessionDetailPage } from "./routes/SessionDetailPage";
import { SessionsPage } from "./routes/SessionsPage";
import { GroupsPage } from "./routes/settings/GroupsPage";
import { NotificationsPage } from "./routes/settings/NotificationsPage";
import { SuppressionsPage } from "./routes/settings/SuppressionsPage";
import { DetectionPage } from "./routes/settings/DetectionPage";
import { ModelPage } from "./routes/settings/ModelPage";
import { SettingsLayout } from "./routes/settings/SettingsLayout";
import { UsersPage } from "./routes/settings/UsersPage";
import { AuditPage } from "./routes/settings/AuditPage";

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
        <Route index element={<Navigate to="/overview" replace />} />
        <Route path="/overview" element={<OverviewPage />} />
        <Route path="/alerts" element={<AlertsPage />} />
        <Route path="/alerts/:id" element={<AlertDetailPage />} />
        <Route path="/sessions" element={<SessionsPage />} />
        <Route path="/sessions/:id" element={<SessionDetailPage />} />
        <Route path="/hosts" element={<HostsPage />} />
        <Route path="/model" element={<Navigate to="/settings/model" replace />} />
        <Route path="/settings" element={<SettingsLayout />}>
          <Route index element={<Navigate to="detection" replace />} />
          <Route path="detection" element={<DetectionPage />} />
          <Route path="groups" element={<GroupsPage />} />
          <Route path="suppressions" element={<SuppressionsPage />} />
          <Route path="notifications" element={<NotificationsPage />} />
          <Route path="model" element={<ModelPage />} />
          <Route path="users" element={<UsersPage />} />
          <Route path="audit" element={<AuditPage />} />
        </Route>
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
