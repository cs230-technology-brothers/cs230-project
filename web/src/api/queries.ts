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
export type AssigneeFilter = "me" | "none";

export function useAlerts(
  status: AlertStatus[] | null,
  severity: Severity | null,
  q: string,
  assignee: AssigneeFilter | null = null,
) {
  return useInfiniteQuery({
    queryKey: ["alerts", status ?? "all", severity, q, assignee],
    queryFn: ({ pageParam }) =>
      must(
        api.GET("/api/v1/alerts", {
          params: {
            query: {
              status: status ?? undefined,
              severity: severity ? [severity] : undefined,
              q: q || undefined,
              assignee: assignee ?? undefined,
              limit: ALERT_PAGE,
              cursor: pageParam,
            },
          },
        }),
      ),
    initialPageParam: null as string | null,
    getNextPageParam: (last) => last.next_cursor,
    refetchInterval: ALERT_POLL_MS,
    placeholderData: keepPreviousData,
  });
}

/** The header bell: the global `new` count from a one-row page, kept apart from the queue's own pages. It polls
 *  unattended, so it says so: the server then does not count it as activity for the idle timeout. */
export function useNewAlertCount() {
  return useQuery({
    queryKey: ["alerts", "new-count"],
    queryFn: () =>
      must(
        api.GET("/api/v1/alerts", {
          params: { query: { status: ["new"], limit: 1 } },
          headers: { "X-Rogue-Background": "1" },
        }),
      ),
    select: (page) => page.new_count,
    refetchInterval: ALERT_POLL_MS,
  });
}

export const OVERVIEW_POLL_MS = 30_000;

export function useOverview(days: 14 | 30, includeTest: boolean) {
  return useQuery({
    queryKey: ["overview", days, includeTest],
    queryFn: () =>
      must(api.GET("/api/v1/overview", { params: { query: { days, include_test: includeTest } } })),
    refetchInterval: OVERVIEW_POLL_MS,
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
  band?: "ai_like" | "unclear" | "human_like" | "too_short";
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

export const SESSION_POLL_MS = 10_000;
const HOST_PAGES_MAX = 50; // 10,000 hosts; a lab is far below it

/** Poll while a session is running (`ended_at` null); an ended one, or one not loaded yet, does not change. */
export function livePollMs(endedAt: string | null | undefined): number | false {
  return endedAt === null ? SESSION_POLL_MS : false;
}

/** The interval for what hangs off a session: it follows the session cached by `useSessionDetail`. */
function useLivePoll(id: number) {
  const qc = useQueryClient();
  return () => livePollMs(qc.getQueryData<{ ended_at: string | null }>(["session", id])?.ended_at);
}

export function useSessionDetail(id: number) {
  return useQuery({
    queryKey: ["session", id],
    queryFn: () => must(api.GET("/api/v1/sessions/{id}", { params: { path: { id } } })),
    enabled: Number.isSafeInteger(id) && id > 0,
    refetchInterval: (query) => livePollMs(query.state.data?.ended_at),
  });
}

export const EVENT_PAGE = 500;

/** Every command's band and trace point, never any text: the session strip and the Technical details chart. */
export function useStrip(id: number) {
  const refetchInterval = useLivePoll(id);
  return useQuery({
    queryKey: ["strip", id],
    queryFn: () => must(api.GET("/api/v1/sessions/{id}/strip", { params: { path: { id } } })),
    enabled: Number.isSafeInteger(id) && id > 0,
    refetchInterval,
  });
}

export const SCORED_KINDS: S["EventItem"]["kind"][] = ["typed_line", "shell_c"];

/** `withExec` adds child `execve` argv, which is context only and never scored. */
export function useEvents(id: number, withExec: boolean) {
  const refetchInterval = useLivePoll(id);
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
    refetchInterval,
  });
}

export function useHosts(enabled = true) {
  return useQuery({
    queryKey: ["hosts"],
    queryFn: async (): Promise<S["HostPage"]> => {
      // Every page: the tiles, the counts and the host pickers all need the whole fleet, not the first 200.
      const items: S["Host"][] = [];
      let after: string | undefined;
      for (let page = 0; page < HOST_PAGES_MAX; page++) {
        const got = await must(
          api.GET("/api/v1/hosts", { params: { query: { limit: 200, after } } }),
        );
        items.push(...got.items);
        if (got.next_cursor === null) return { items, next_cursor: null };
        after = got.next_cursor;
      }
      return { items, next_cursor: after ?? null };
    },
    refetchInterval: 30_000,
    enabled,
  });
}

/** One host, polled every `pollMs` until `until` holds for it; the wizard watches it for the sensor. */
export function useHost(
  id: string | null,
  pollMs: number | false = 30_000,
  until?: (h: S["Host"]) => boolean,
) {
  return useQuery({
    queryKey: ["host", id],
    queryFn: () =>
      must(api.GET("/api/v1/hosts/{host_id}", { params: { path: { host_id: id ?? "" } } })),
    enabled: id !== null,
    refetchInterval: (query) => (query.state.data && until?.(query.state.data) ? false : pollMs),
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
    // A poll of this alert that is already on its way would land after the triage result and put the old state back.
    onMutate: () => qc.cancelQueries({ queryKey: ["alert", id] }),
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

export type Assignable = S["AssignableUser"];

/** Active users, id and email only: open to any analyst, unlike the admin user list. */
export function useAssignable() {
  return useQuery({
    queryKey: ["users", "assignable"],
    queryFn: () => must(api.GET("/api/v1/users/assignable")),
    select: (d) => d.items,
    staleTime: 60_000,
  });
}

export function useSetAssignee(id: string) {
  return useAlertMutation(id, (userId: string | null) =>
    must(
      api.PUT("/api/v1/alerts/{alert_id}/assignee", {
        params: { path: { alert_id: id } },
        body: { user_id: userId },
      }),
    ),
  );
}

export type BulkBody = S["BulkStartReview"] | S["BulkClose"] | S["BulkAssign"];

/** The 409 of a bulk request: nothing was applied; `failures` names every alert that could not take the action. */
export class BulkFailedError extends ApiError {
  constructor(readonly failures: S["BulkFailure"][]) {
    super(409, "bulk_failed");
  }
}

export function useBulkTriage() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (body: BulkBody) => {
      const { data, error, response } = await api.POST("/api/v1/alerts/bulk", { body });
      if (data !== undefined) return data;
      if (response.status === 409 && error !== undefined && "failures" in error)
        throw new BulkFailedError(error.failures);
      throw new ApiError(response.status, errorCode(error));
    },
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["alerts"] });
      void qc.invalidateQueries({ queryKey: ["alert"] });
      void qc.invalidateQueries({ queryKey: ["sessions"] });
      void qc.invalidateQueries({ queryKey: ["session"] });
      void qc.invalidateQueries({ queryKey: ["overview"] });
    },
  });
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

// Detection policy (Settings → Detection). A 422 about the policy keeps its body, so the form can show each reason.
export type PolicyValues = S["PolicyValues"];
export type PresetName = S["PresetInfo"]["name"];

export class PolicyRejectedError extends ApiError {
  constructor(
    status: number,
    readonly rejected: S["PolicyRejected"],
  ) {
    super(status, rejected.error);
    this.name = "PolicyRejectedError";
  }
}

function isRejected(body: unknown): body is S["PolicyRejected"] {
  return typeof body === "object" && body !== null && "errors" in body && "error" in body;
}

async function mustPolicy<T>(call: Promise<Result<T>>): Promise<T> {
  const { data, error, response } = await call;
  if (data !== undefined) return data;
  if (response.status === 422 && isRejected(error)) throw new PolicyRejectedError(422, error);
  throw new ApiError(response.status, errorCode(error));
}

/** `groupId` null is the global policy; otherwise that group's override, or the global one it inherits. */
export type Scope = string | null;

export function usePolicy(groupId: Scope = null) {
  return useQuery({
    queryKey: ["detection", "policy", groupId ?? "global"],
    queryFn: () =>
      must(
        api.GET("/api/v1/detection/policy", {
          params: { query: groupId ? { group_id: groupId } : {} },
        }),
      ),
  });
}

export function usePolicyHistory(groupId: Scope = null) {
  return useQuery({
    queryKey: ["detection", "history", groupId ?? "global"],
    queryFn: () =>
      must(
        api.GET("/api/v1/detection/policy/history", {
          params: { query: groupId ? { group_id: groupId } : {} },
        }),
      ),
  });
}

export type PolicyChoice = { preset: PresetName } | { values: PolicyValues };

/** Stateless: never changes the policy. Invalid values answer 200 with `valid: false`. */
export function usePolicyPreview(groupId: Scope = null) {
  return useMutation({
    mutationFn: ({ choice, days }: { choice: PolicyChoice; days: number }) =>
      must(
        api.POST("/api/v1/detection/policy/preview", {
          body: {
            ...("preset" in choice ? { preset: choice.preset } : { values: choice.values }),
            days,
            ...(groupId ? { group_id: groupId } : {}),
          },
        }),
      ),
  });
}

function usePolicyChange<V>(call: (v: V) => Promise<S["ActivePolicy"]>) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: call,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["detection"] });
      void qc.invalidateQueries({ queryKey: groupsKey });
    },
  });
}

export function useSavePolicy(groupId: Scope = null) {
  return usePolicyChange(
    (v: {
      choice: PolicyChoice;
      note: string;
      acknowledged: string[];
      confirmation?: string | undefined;
    }) =>
      mustPolicy(
        api.POST("/api/v1/detection/policy", {
          body: {
            ...("preset" in v.choice ? { preset: v.choice.preset } : { values: v.choice.values }),
            note: v.note,
            acknowledged_warnings: v.acknowledged,
            confirmation: v.confirmation ?? null,
            ...(groupId ? { group_id: groupId } : {}),
          },
        }),
      ),
  );
}

export function useRestorePolicy() {
  return usePolicyChange((v: { id: number; note: string }) =>
    mustPolicy(
      api.POST("/api/v1/detection/policy/{policy_id}/restore", {
        params: { path: { policy_id: v.id } },
        body: { note: v.note },
      }),
    ),
  );
}

// Host groups (Settings → Host groups). A group change can move hosts and their detection setting, so it stales both.
export const groupsKey = ["host-groups"] as const;

export function useGroups() {
  return useQuery({
    queryKey: groupsKey,
    queryFn: () => must(api.GET("/api/v1/host-groups")),
  });
}

function useGroupChange<V, R>(call: (v: V) => Promise<R>) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: call,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: groupsKey });
      void qc.invalidateQueries({ queryKey: ["hosts"] });
      void qc.invalidateQueries({ queryKey: ["host"] });
      void qc.invalidateQueries({ queryKey: ["detection"] });
    },
  });
}

export function useCreateGroup() {
  return useGroupChange((body: { name: string; description: string }) =>
    must(api.POST("/api/v1/host-groups", { body })),
  );
}

export function useUpdateGroup() {
  return useGroupChange((v: { id: string; name: string; description: string }) =>
    must(
      api.PATCH("/api/v1/host-groups/{group_id}", {
        params: { path: { group_id: v.id } },
        body: { name: v.name, description: v.description },
      }),
    ),
  );
}

export function useDeleteGroup() {
  return useGroupChange(async (id: string) => {
    const { error, response } = await api.DELETE("/api/v1/host-groups/{group_id}", {
      params: { path: { group_id: id } },
    });
    if (!response.ok) throw new ApiError(response.status, errorCode(error));
  });
}

export function useSetHostGroup() {
  return useGroupChange((v: { hostId: string; groupId: string | null }) =>
    must(
      api.PUT("/api/v1/hosts/{host_id}/group", {
        params: { path: { host_id: v.hostId } },
        body: { group_id: v.groupId },
      }),
    ),
  );
}

/** Back to the global policy for a group's hosts; answers the global ActivePolicy. */
export function useRemoveOverride() {
  return usePolicyChange((v: { groupId: string; note: string }) =>
    mustPolicy(
      api.POST("/api/v1/detection/policy/inherit", {
        body: { group_id: v.groupId, note: v.note },
      }),
    ),
  );
}

// Suppression rules (Settings → Suppressions). A change shifts what the overview counts and what sessions show.
export const suppressionsKey = ["suppressions"] as const;
export type SuppressionRule = S["rogue_server__api__suppressions__schema__Rule"];
export type SuppressionCreate = S["rogue_server__api__suppressions__schema__CreateRule"];
export type SuppressionUpdate = S["rogue_server__api__suppressions__schema__UpdateRule"];
export type SuppressionConditions = Omit<
  S["rogue_server__api__suppressions__schema__PreviewRequest"],
  "days"
>;

export function useSuppressions() {
  return useQuery({
    queryKey: suppressionsKey,
    queryFn: () => must(api.GET("/api/v1/suppressions")),
  });
}

function useSuppressionChange<V, R>(call: (v: V) => Promise<R>) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: call,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: suppressionsKey });
      void qc.invalidateQueries({ queryKey: ["overview"] });
    },
  });
}

export function useCreateSuppression() {
  return useSuppressionChange((body: SuppressionCreate) =>
    must(api.POST("/api/v1/suppressions", { body })),
  );
}

export function useUpdateSuppression() {
  return useSuppressionChange((v: { id: string; body: SuppressionUpdate }) =>
    must(
      api.PATCH("/api/v1/suppressions/{rule_id}", {
        params: { path: { rule_id: v.id } },
        body: v.body,
      }),
    ),
  );
}

export function useDeleteSuppression() {
  return useSuppressionChange(async (id: string) => {
    const { error, response } = await api.DELETE("/api/v1/suppressions/{rule_id}", {
      params: { path: { rule_id: id } },
    });
    if (!response.ok) throw new ApiError(response.status, errorCode(error));
  });
}

/** Stateless: which sessions of the last `days` would match these conditions now. */
export function useSuppressionPreview() {
  return useMutation({
    mutationFn: (v: SuppressionConditions & { days: number }) =>
      must(api.POST("/api/v1/suppressions/preview", { body: v })),
  });
}

// Email notifications (Settings → Notifications).
export type NotifyRule = S["rogue_server__api__notifications__schema__Rule"];
export type NotifyCreate = S["rogue_server__api__notifications__schema__CreateRule"];
export type NotifyUpdate = S["rogue_server__api__notifications__schema__UpdateRule"];
export type NotifyDelivery = S["Delivery"];
const notifyKey = ["notifications"] as const;
const DELIVERY_PAGE = 20;

export function useNotifyStatus() {
  return useQuery({
    queryKey: [...notifyKey, "status"],
    queryFn: () => must(api.GET("/api/v1/notifications/status")),
    refetchInterval: ALERT_POLL_MS,
  });
}

export function useNotifyRules() {
  return useQuery({
    queryKey: [...notifyKey, "rules"],
    queryFn: () => must(api.GET("/api/v1/notifications/rules")),
  });
}

export function useDeliveries() {
  return useInfiniteQuery({
    queryKey: [...notifyKey, "deliveries"],
    queryFn: ({ pageParam }) =>
      must(
        api.GET("/api/v1/notifications/deliveries", {
          params: { query: { limit: DELIVERY_PAGE, cursor: pageParam } },
        }),
      ),
    initialPageParam: null as string | null,
    getNextPageParam: (last) => last.next_cursor,
    refetchInterval: ALERT_POLL_MS,
  });
}

function useNotifyChange<V, R>(call: (v: V) => Promise<R>) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: call,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: notifyKey });
    },
  });
}

export function useCreateNotifyRule() {
  return useNotifyChange((body: NotifyCreate) =>
    must(api.POST("/api/v1/notifications/rules", { body })),
  );
}

export function useUpdateNotifyRule() {
  return useNotifyChange((v: { id: string; body: NotifyUpdate }) =>
    must(
      api.PATCH("/api/v1/notifications/rules/{rule_id}", {
        params: { path: { rule_id: v.id } },
        body: v.body,
      }),
    ),
  );
}

export function useDeleteNotifyRule() {
  return useNotifyChange(async (id: string) => {
    const { error, response } = await api.DELETE("/api/v1/notifications/rules/{rule_id}", {
      params: { path: { rule_id: id } },
    });
    if (!response.ok) throw new ApiError(response.status, errorCode(error));
  });
}

export function useSendTestEmail() {
  return useNotifyChange((recipient: string) =>
    must(api.POST("/api/v1/notifications/test", { body: { recipient } })),
  );
}

// Users (Settings → Users, admin only). Create and reset answer a one-time temporary password: callers copy it into
// component state and reset the mutation, so it never stays in the cache (gcTime 0).
export type UserItem = S["UserItem"];
export type UserWithPassword = S["UserWithPassword"];
export type Role = UserItem["role"];
const usersKey = ["users"] as const;

export function useUsers(enabled: boolean) {
  return useQuery({
    queryKey: usersKey,
    queryFn: () => must(api.GET("/api/v1/users")),
    enabled,
  });
}

function useUserChange<V, R>(call: (v: V) => Promise<R>) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: call,
    gcTime: 0,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: usersKey });
      void qc.invalidateQueries({ queryKey: ["audit"] });
    },
  });
}

export function useCreateUser() {
  return useUserChange((body: { email: string; role: Role }) =>
    must(api.POST("/api/v1/users", { body })),
  );
}

export function useUpdateUser() {
  return useUserChange((v: { id: string; body: { role?: Role; disabled?: boolean } }) =>
    must(
      api.PATCH("/api/v1/users/{user_id}", { params: { path: { user_id: v.id } }, body: v.body }),
    ),
  );
}

export function useResetPassword() {
  return useUserChange((id: string) =>
    must(api.POST("/api/v1/users/{user_id}/reset-password", { params: { path: { user_id: id } } })),
  );
}

export function useUnlockUser() {
  return useUserChange((id: string) =>
    must(api.POST("/api/v1/users/{user_id}/unlock", { params: { path: { user_id: id } } })),
  );
}

// Audit log (Settings → Audit log, admin only).
export type AuditItem = S["AuditItem"];
export type AuditFilters = {
  actor?: string;
  action?: string;
  since?: string;
  until?: string;
};
const AUDIT_PAGE = 50;

export function useAudit(filters: AuditFilters, enabled: boolean) {
  return useInfiniteQuery({
    queryKey: ["audit", filters],
    queryFn: ({ pageParam }) =>
      must(
        api.GET("/api/v1/audit", {
          params: { query: { ...filters, limit: AUDIT_PAGE, cursor: pageParam } },
        }),
      ),
    initialPageParam: null as string | null,
    getNextPageParam: (last) => last.next_cursor,
    enabled,
  });
}
