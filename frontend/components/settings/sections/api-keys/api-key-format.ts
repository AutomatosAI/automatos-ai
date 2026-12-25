/**
 * PRD-293 US-409 — how a key's facts are written on Settings → API keys: dates, "last used" and the key's state.
 */
import type { SdkApiKey } from "@/components/settings/api-keys/api-key-types";
import { formatRelative } from "@/lib/format-relative";
import { KEY_ACTIVE, KEY_EXPIRED, KEY_REVOKED } from "./copy";

/** A key's state: the word, and the token its dot is drawn in (the word says it; the colour supports it). */
export interface KeyStatus {
  readonly label: string;
  readonly dot: string;
}

/** A key's date as "Jan 5, 2026" in the viewer's locale, or "--" when there is none. */
export function formatDate(iso: string | null): string {
  if (!iso) return "--";
  const d = new Date(iso);
  return d.toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

/** How long ago a key was used, as every "time ago" in the app reads, or "Never". */
export function lastUsed(iso: string | null): string {
  return iso ? formatRelative(iso) : "Never";
}

/** True when the key has an expiry date and it has passed. */
function isExpired(expiresAt: string | null): boolean {
  if (!expiresAt) return false;
  return new Date(expiresAt) < new Date();
}

/** A key still in use: not revoked and not past its expiry. */
export function isUsable(key: Pick<SdkApiKey, "is_active" | "expires_at">): boolean {
  return key.is_active && !isExpired(key.expires_at);
}

/** Revoked when inactive, Expired past its date, else Active. */
export function getKeyStatus(key: SdkApiKey): KeyStatus {
  if (!key.is_active) return { label: KEY_REVOKED, dot: "bg-destructive" };
  if (isExpired(key.expires_at)) return { label: KEY_EXPIRED, dot: "bg-warning" };
  return { label: KEY_ACTIVE, dot: "bg-success" };
}
