/** PRD-293 US-409 — the words of Settings → API keys. */
import type { ConfirmWords } from "@/components/settings/parts/confirm-with-tick";

/** The head's one action. */
export const CREATE_KEY = "Create API key";

export const KEYS_TITLE = "Keys";
export const KEYS_LINE =
  "A public key is for the widget in a web page; a server key is for your product’s own backend.";
export const EMPTY_TITLE = "No API keys yet";
export const EMPTY_LINE = "Create a key to embed the widget or to call Automatos from your backend.";
/** Under the empty line, for a person who may make a key: where the one Create button is. */
export const EMPTY_WHERE = "Use Create API key at the top of this section.";

/** What keeps working while the list could not be read. */
export const FAILED_DETAIL = "Every key keeps working as it is.";

export const SERVER_KEY = "Server key";
export const PUBLIC_KEY = "Public key";
export const KEY_ACTIVE = "Active";
export const KEY_EXPIRED = "Expired";
export const KEY_REVOKED = "Revoked";
export const SCOPES_LABEL = "Scopes";
export const MODELS_LABEL = "Models";

export function madeLine(date: string): string {
  return `Made ${date}`;
}

export function lastUsedLine(relative: string): string {
  return `Last used: ${relative}`;
}

/** Up to this many scopes are named on a row; past it, the first two and "+N more". */
export const SCOPES_SHOWN = 3;
export const SCOPES_NAMED_WHEN_MORE = 2;

export function moreScopes(count: number): string {
  return `+${count} more`;
}

export const REVOKE = "Revoke";
export const KEY_REVOKED_TOAST = "API key revoked";

export function revokeLabel(name: string): string {
  return `Revoke ${name}`;
}

/** The revoke confirm: what stops, and the box to tick. */
export function revokeWords(name: string): ConfirmWords {
  return {
    title: `Revoke ${name}?`,
    intro: "Revoking this key:",
    changes: [
      "Any app or site that uses it loses access at once.",
      "It cannot be used again. Make a new key to replace it.",
    ],
    note: "This cannot be undone.",
    tickLabel: "I understand that whatever uses this key stops working.",
    confirmLabel: "Revoke key",
  };
}

/** The side column. */
export const FACTS_TITLE = "In use";
export const SHOWN_ONCE_TITLE = "Shown once";
export const SHOWN_ONCE_LINE =
  "A key’s value is shown once, when it is made. After that only its first characters are shown here; a lost key is revoked and made again.";

function plural(count: number, one: string): string {
  return count === 1 ? `1 ${one}` : `${count} ${one}s`;
}

/** "3 keys in use: 2 server, 1 public." or "No key in use." */
export function inUseLine(server: number, publicKeys: number): string {
  const total = server + publicKeys;
  if (total === 0) return "No key in use.";
  return `${plural(total, "key")} in use: ${server} server, ${publicKeys} public.`;
}

/** "1 key revoked or expired." Null when there is none. */
export function stoppedLine(count: number): string | null {
  return count === 0 ? null : `${plural(count, "key")} revoked or expired.`;
}
