import type { components } from "./schema";

export type Schemas = components["schemas"];
export type Level = Schemas["LiveFuserOutput"]["level"];
export type Table = Schemas["Table"];

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly detail: Schemas["ErrorDetail"] | null,
  ) {
    super(detail?.code ?? `HTTP ${status}`);
  }
}

/** status 0: the server cannot be reached at all. */
export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(0, null);
  }
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null);
    const detail = body && typeof body === "object" && "detail" in body ? body.detail : null;
    // The development proxy answers 500 without a body when the server is down.
    throw new ApiError(
      response.status === 500 && !detail ? 0 : response.status,
      detail && typeof detail === "object" ? (detail as Schemas["ErrorDetail"]) : null,
    );
  }
  return (response.status === 204 ? undefined : await response.json()) as T;
}

export const post = <T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> =>
  api<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  });

export const q = encodeURIComponent;

/** Rows of a results table as objects. */
export function records(table: Table | null | undefined): Record<string, number | string | boolean | null>[] {
  return (table?.rows ?? []).map((row) =>
    Object.fromEntries((table?.columns ?? []).map((c, i) => [c, row[i] ?? null])),
  );
}

export const asNumber = (v: unknown): number => (typeof v === "number" ? v : NaN);
