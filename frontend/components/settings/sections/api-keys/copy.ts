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

/** PRD-299 US-204 — the create form's server-key scopes, read from `GET /api/api-keys/scopes`. */
export const SERVER_SCOPES_TITLE = "Server key only";
export const SERVER_SCOPES_LINE = "For your own backend. Tick each one this key needs: Select All leaves these out.";
export const SCOPES_READING = "Reading the scopes a server key may be given…";
export const SCOPES_FAILED = "The scopes a server key may be given could not be read. Close this box and open it again to retry.";

/** PRD-299 US-204 / PRD-302 US-302-12 — "Connect an AI client or CLI": a server key with mcp:connect, and the scopes it is given by category. */
export const CONNECT_TITLE = "Connect an AI client or CLI";
export const CONNECT_LINE =
  "Gives this key mcp:connect, so an AI client or the Automatos CLI can work this workspace over MCP. It may call only the actions the scopes below open.";
export const CONNECT_SERVER_OFF =
  "The MCP server is off on this install: an admin turns it on with MCP_SERVER_ENABLED. You can still make the key now.";
export const PRESET_READ_EVERYTHING = "Read everything";
export const PRESET_READ_AND_WRITE = "Read and write";
export const WAITS_FOR_A_PERSON = "Waits for a person to approve it.";
export const DESTRUCTIVE_ACTION = "Cannot be undone.";

/** "Opens 4 actions", under each scope of the connect section. */
export function opensLine(count: number): string {
  return count === 1 ? "Opens 1 action" : `Opens ${count} actions`;
}

/** The accessible name of a scope's box in the connect section, apart from the same scope's box above it. */
export function connectScopeLabel(label: string): string {
  return `${label}, for the AI client`;
}

/** PRD-299 US-204 — on a server key's row: what an AI client holding the key may call over MCP. */
export const KEY_CALLS_TITLE = "What an AI client may call with this key";
export const KEY_CALLS_READING = "Reading what this key’s scopes open…";
export const KEY_CALLS_FAILED = "What this key’s scopes open could not be read. Close this and open it again to retry.";
export const KEY_CALLS_NOTHING = "This key can connect, and its scopes open no action there.";
export const KEY_CALLS_SERVER_OFF =
  "The MCP server is off on this install: no client connects until an admin turns it on with MCP_SERVER_ENABLED.";

/** "This key holds no mcp:connect, so no AI client can connect with it." */
export function keyCannotConnect(scope: string): string {
  return `This key holds no ${scope}, so no AI client can connect with it.`;
}

/** PRD-299 US-204 / PRD-302 US-302-12 — what the client is given once a key with mcp:connect is made. */
export const CLIENT_ADDRESS_LABEL = "Address to give the client";
export const CLIENT_JSON_LABEL = "For a client set up with a JSON file";
export const CLIENT_COMMAND_LABEL = "For Claude Code";
export const CLIENT_LINES_NOTE = "The JSON and Claude Code blocks above hold this key: keep them where only you can read them.";
export const CLIENT_CLI_LABEL = "For Automatos CLI";
export const CLIENT_CLI_NOTE =
  "Install with brew install automatosai/tap/automatos (or pipx install automatos-cli). Paste the key above at the hidden prompt. For CI pipelines, set AUTOMATOS_URL and AUTOMATOS_API_KEY from your CI secret store.";
export const COPY = "Copy";

export function copyLabel(what: string): string {
  return `Copy: ${what}`;
}
