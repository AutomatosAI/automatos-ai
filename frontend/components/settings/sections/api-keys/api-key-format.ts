/**
 * PRD-293 US-409 — how a key's facts are written on Settings → API keys: dates, "last used" and the key's state.
 */
import type { SdkApiKey } from "@/components/settings/api-keys/api-key-types";
import { KEY_ACTIVE, KEY_EXPIRED, KEY_REVOKED } from "./copy";

/** A key's state: the word, and the token its dot is drawn in (the word says it; the colour supports it). */
export interface KeyStatus {
  readonly label: string;
  readonly dot: string;
}

const MS_PER_MINUTE = 60_000;
const MINUTES_PER_HOUR = 60;
const HOURS_PER_DAY = 24;
/** After this many days "last used" is written as a date. */
const RELATIVE_DAYS = 30;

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

/** How long ago a key was used ("5m ago", "3d ago"), its date after 30 days, or "Never". */
export function formatRelative(iso: string | null): string {
  if (!iso) return "Never";
  const diffMin = Math.floor((Date.now() - new Date(iso).getTime()) / MS_PER_MINUTE);
  if (diffMin < 1) return "Just now";
  if (diffMin < MINUTES_PER_HOUR) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / MINUTES_PER_HOUR);
  if (diffHr < HOURS_PER_DAY) return `${diffHr}h ago`;
  const diffDays = Math.floor(diffHr / HOURS_PER_DAY);
  if (diffDays < RELATIVE_DAYS) return `${diffDays}d ago`;
  return formatDate(iso);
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
