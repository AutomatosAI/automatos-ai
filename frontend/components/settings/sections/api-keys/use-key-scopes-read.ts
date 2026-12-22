"use client";

/**
 * PRD-299 US-204 — what the create-key form offers a server key, read through `apiClient` from
 * `GET /api/api-keys/scopes` (orchestrator/services/key_scope_choices.py): its scopes by category with their words,
 * the actions each opens over MCP, the "read everything" and "read and write" choices, and whether this install's
 * MCP route is on. The form keeps no scope list of its own, so it cannot drift from the server's.
 *
 * Read under a key of its own, apart from the key list's (`API_KEYS_READ_KEY`), so reloading the list after a key is
 * made does not read the scopes again.
 */
import { useQuery } from "@tanstack/react-query";

import type { KeyScopeChoices } from "@/components/settings/api-keys/api-key-types";
import { apiClient } from "@/lib/api-client";

export const KEY_SCOPES_PATH = "/api/api-keys/scopes";
export const KEY_SCOPES_READ_KEY = ["settings", "api-key-scopes"] as const;

const UNREADABLE_ANSWER = "The scope list answered in a form this page cannot read.";

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The answer as the route gives it; anything without its three parts is a failed read, never an empty list. */
export function scopeChoicesOf(answer: unknown): KeyScopeChoices {
  if (!isObject(answer) || !Array.isArray(answer.categories) || !Array.isArray(answer.presets) || !isObject(answer.mcp)) {
    throw new Error(UNREADABLE_ANSWER);
  }
  return answer as unknown as KeyScopeChoices;
}

/** The scope route's answer; read only while `enabled` (the create box is open). */
export function useKeyScopesRead(enabled: boolean = true) {
  return useQuery({
    queryKey: KEY_SCOPES_READ_KEY,
    enabled,
    queryFn: async () => scopeChoicesOf(await apiClient.request<unknown>(KEY_SCOPES_PATH)),
    refetchOnWindowFocus: false,
  });
}

/** What the form needs of the read: the answer once it is in, and whether it failed. */
export interface KeyScopesRead {
  readonly data: KeyScopeChoices | undefined;
  readonly isError: boolean;
}
