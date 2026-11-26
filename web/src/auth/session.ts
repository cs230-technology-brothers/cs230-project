import {
  queryOptions,
  useMutation,
  useQuery,
  useQueryClient,
  type QueryClient,
} from "@tanstack/react-query";
import { ApiError, api, errorCode, setCsrfToken } from "../api/client";
import type { components } from "../api/schema";

export type Session = components["schemas"]["SessionOut"];

export const sessionKey = ["auth", "session"] as const; // not ["session", …]: those are the session detail queries

async function fetchSession(): Promise<Session | null> {
  const { data, response } = await api.GET("/api/v1/auth/session");
  if (response.status === 401) {
    setCsrfToken(null);
    return null;
  }
  if (data === undefined) throw new ApiError(response.status, undefined);
  setCsrfToken(data.csrf_token);
  return data;
}

export const sessionQuery = queryOptions({
  queryKey: sessionKey,
  queryFn: fetchSession,
  staleTime: 30_000,
});

/** `undefined` while the first request is in flight, `null` when signed out. */
export function useSession() {
  const query = useQuery(sessionQuery);
  return { session: query.data, isError: query.isError, refetch: query.refetch };
}

function adopt(queryClient: QueryClient, session: Session): void {
  setCsrfToken(session.csrf_token);
  queryClient.setQueryData(sessionKey, session);
}

/** Drops the session and everything cached for the previous user. */
export function endSession(queryClient: QueryClient): void {
  setCsrfToken(null);
  // clear() would detach the mounted session observers, so keep the session query and drop the rest.
  queryClient.removeQueries({
    predicate: (query) =>
      query.queryKey[0] !== sessionKey[0] || query.queryKey[1] !== sessionKey[1],
  });
  queryClient.setQueryData(sessionKey, null);
}

export function useLogin() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async (body: { email: string; password: string }) => {
      const { data, response, error } = await api.POST("/api/v1/auth/login", { body });
      if (data === undefined) throw new ApiError(response.status, errorCode(error));
      return data;
    },
    onSuccess: (session) => {
      adopt(queryClient, session);
    },
  });
}

export function useChangePassword() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async (body: { current_password: string; new_password: string }) => {
      const { data, response, error } = await api.POST("/api/v1/auth/password", { body });
      if (data === undefined) throw new ApiError(response.status, errorCode(error));
      return data;
    },
    onSuccess: (session) => {
      adopt(queryClient, session);
    },
  });
}

export function useLogout() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async () => {
      const { response } = await api.POST("/api/v1/auth/logout");
      // A 401 means the session was already gone, which is the state we want.
      if (!response.ok && response.status !== 401) throw new ApiError(response.status, undefined);
    },
    // The client session ends only once the server has ended it (or says it is already gone): after a failed
    // request the cookie is still valid, and showing the login page would be a sign-out that did not happen.
    onSuccess: () => {
      endSession(queryClient);
    },
  });
}
