import {
  keepPreviousData,
  queryOptions,
  useInfiniteQuery,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { ApiError, api, errorCode } from "./client";
import type { components } from "./schema";

export type S = components["schemas"];
export type AlertStatus = S["AlertItem"]["status"];
export type Severity = S["AlertItem"]["severity"];
export type Verdict = NonNullable<S["SessionSummary"]["verdict"]>;

type Result<T> = { data?: T; error?: unknown; response: Response };

/** Unwraps an openapi-fetch result, turning any non-2xx answer into an ApiError with the server's code. */
async function must<T>(call: Promise<Result<T>>): Promise<T> {
  const { data, error, response } = await call;
  if (data === undefined) throw new ApiError(response.status, errorCode(error));
  return data;
}

export const ALERT_POLL_MS = 10_000;

export const modelQuery = queryOptions({
  queryKey: ["model"],
  queryFn: () => must(api.GET("/api/v1/model")),
  refetchInterval: 30_000,
});

export function useModel() {
  return useQuery(modelQuery);
}

export function useReleases() {
  return useQuery({
    queryKey: ["model", "releases"],
    queryFn: () => must(api.GET("/api/v1/model/releases")),
  });
}

export const ALERT_PAGE = 200;

/** Polling refetches every loaded page, so "Load more" rows stay live too. */
export function useAlerts(status: AlertStatus[] | null) {
  return useInfiniteQuery({
    queryKey: ["alerts", status ?? "all"],
    queryFn: ({ pageParam }) =>
      must(
        api.GET("/api/v1/alerts", {
          params: { query: { status: status ?? undefined, limit: ALERT_PAGE, cursor: pageParam } },
        }),
      ),
    initialPageParam: null as string | null,
    getNextPageParam: (last) => last.next_cursor,
    refetchInterval: ALERT_POLL_MS,
    placeholderData: keepPreviousData,
  });
}

export function useAlert(id: string) {
  return useQuery({
    queryKey: ["alert", id],
    queryFn: () =>
      must(api.GET("/api/v1/alerts/{alert_id}", { params: { path: { alert_id: id } } })),
    refetchInterval: ALERT_POLL_MS,
  });
}

export type SessionFilters = {
  host?: string;
  verdict?: "agent" | "human" | "mixed" | "none";
  has_alert?: boolean;
  min_severity?: Severity;
};

export function useSessions(filters: SessionFilters) {
  return useInfiniteQuery({
    queryKey: ["sessions", filters],
    queryFn: ({ pageParam }) =>
      must(
        api.GET("/api/v1/sessions", {
          params: { query: { ...filters, limit: 100, cursor: pageParam } },
        }),
      ),
    initialPageParam: null as string | null,
    getNextPageParam: (last) => last.next_cursor,
    placeholderData: keepPreviousData,
  });
}

export function useSessionDetail(id: number) {
  return useQuery({
    queryKey: ["session", id],
    queryFn: () => must(api.GET("/api/v1/sessions/{id}", { params: { path: { id } } })),
    enabled: Number.isSafeInteger(id) && id > 0,
  });
}

export const EVENT_PAGE = 500;

/** Every command's band and trace point, never any text: the session strip and the Technical details chart. */
export function useStrip(id: number) {
  return useQuery({
    queryKey: ["strip", id],
    queryFn: () => must(api.GET("/api/v1/sessions/{id}/strip", { params: { path: { id } } })),
    enabled: Number.isSafeInteger(id) && id > 0,
  });
}

export const SCORED_KINDS: S["EventItem"]["kind"][] = ["typed_line", "shell_c"];

/** `withExec` adds child `execve` argv, which is context only and never scored. */
export function useEvents(id: number, withExec: boolean) {
  return useInfiniteQuery({
    queryKey: ["events", id, withExec],
    queryFn: ({ pageParam }) =>
      must(
        api.GET("/api/v1/sessions/{id}/events", {
          params: {
            path: { id },
            query: {
              after_seq: pageParam,
              limit: EVENT_PAGE,
              kind: withExec ? undefined : SCORED_KINDS,
            },
          },
        }),
      ),
    initialPageParam: -1,
    getNextPageParam: (last) => last.next_after_seq ?? undefined,
    enabled: Number.isSafeInteger(id) && id > 0,
  });
}

export function useHosts(enabled = true) {
  return useQuery({
    queryKey: ["hosts"],
    queryFn: () => must(api.GET("/api/v1/hosts", { params: { query: { limit: 200 } } })),
    refetchInterval: 30_000,
    enabled,
  });
}

export function useSensorPackages() {
  return useQuery({
    queryKey: ["sensor-packages"],
    queryFn: () => must(api.GET("/api/v1/sensor/package")),
  });
}

/** Triage calls answer the new AlertDetail; it replaces the cached one and stales the lists. */
function useAlertMutation<V>(id: string, call: (v: V) => Promise<S["AlertDetail"]>) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: call,
    onSuccess: (detail) => {
      qc.setQueryData(["alert", id], detail);
      void qc.invalidateQueries({ queryKey: ["alerts"] });
      void qc.invalidateQueries({ queryKey: ["sessions"] });
      void qc.invalidateQueries({ queryKey: ["session", detail.session.id] });
    },
  });
}

export function useSetStatus(id: string) {
  return useAlertMutation(id, (status: "triaged" | "closed") =>
    must(
      api.PATCH("/api/v1/alerts/{alert_id}", {
        params: { path: { alert_id: id } },
        body: { status },
      }),
    ),
  );
}

export function useSetVerdict(id: string) {
  return useAlertMutation(id, (verdict: Verdict) =>
    must(
      api.POST("/api/v1/alerts/{alert_id}/verdict", {
        params: { path: { alert_id: id } },
        body: { verdict },
      }),
    ),
  );
}

export function useAddNote(id: string) {
  return useAlertMutation(id, (note: string) =>
    must(
      api.POST("/api/v1/alerts/{alert_id}/notes", {
        params: { path: { alert_id: id } },
        body: { note },
      }),
    ),
  );
}

// Enrollment answers carry a one-time secret: callers copy it into component state and reset the mutation, so it
// never stays in the query or mutation cache.
export function useCreateHost() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (name: string) => must(api.POST("/api/v1/hosts", { body: { name } })),
    gcTime: 0,
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["hosts"] }),
  });
}

export function useIssueEnrollment() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (hostId: string) =>
      must(
        api.POST("/api/v1/hosts/{host_id}/enrollment-tokens", {
          params: { path: { host_id: hostId } },
        }),
      ),
    gcTime: 0,
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["hosts"] }),
  });
}

export function useRevokeHost() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (hostId: string) =>
      must(api.POST("/api/v1/hosts/{host_id}/revoke", { params: { path: { host_id: hostId } } })),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["hosts"] }),
  });
}
