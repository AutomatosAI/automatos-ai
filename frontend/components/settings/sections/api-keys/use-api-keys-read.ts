"use client";

/**
 * PRD-293 US-409 — what Settings → API keys reads and changes through `apiClient`: the workspace's keys
 * (`GET /api/api-keys`: name, prefix, type, scopes, dates; never a key's value) and revoking one
 * (`DELETE /api/api-keys/{id}`). The list is read under its own key, so the head's Create button and the
 * section's rows reload the same list after a change.
 */
import { useCallback } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";

import type { SdkApiKey } from "@/components/settings/api-keys/api-key-types";
import { apiClient } from "@/lib/api-client";

export const API_KEYS_READ_KEY = ["settings", "api-keys"] as const;

const UNREADABLE_ANSWER = "The key list answered in a form this page cannot read.";

/** The list as the route answers it; anything but a list is a failed read, never an empty list. */
export function keysOf(answer: unknown): SdkApiKey[] {
  if (!Array.isArray(answer)) throw new Error(UNREADABLE_ANSWER);
  return answer as SdkApiKey[];
}

export function useApiKeysRead() {
  return useQuery({
    queryKey: API_KEYS_READ_KEY,
    queryFn: async () => keysOf(await apiClient.request<unknown>("/api/api-keys")),
    refetchOnWindowFocus: false,
  });
}

/** Reads the list again: after a key is made, revoked or its models changed. */
export function useReloadKeys(): () => Promise<void> {
  const client = useQueryClient();
  return useCallback(() => client.invalidateQueries({ queryKey: API_KEYS_READ_KEY }), [client]);
}

/** Revokes one key; rejects with the server's refusal. */
export async function revokeKey(id: string): Promise<void> {
  await apiClient.request(`/api/api-keys/${encodeURIComponent(id)}`, { method: "DELETE" });
}
