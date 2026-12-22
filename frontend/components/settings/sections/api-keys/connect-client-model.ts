/**
 * PRD-299 US-204 / PRD-302 US-302-12 — the create form's "Connect an AI client or CLI", as pure functions of the
 * scope route's answer (`GET /api/api-keys/scopes`): which scopes the form offers a server key beyond the common ones,
 * which the connect section shows by category, a preset's scopes, and what the client/CLI is given once the key is made.
 */
import {
  COMMON_PERMISSIONS,
  type KeyScopeAction,
  type KeyScopeCategory,
  type KeyScopeChoice,
  type KeyScopeChoices,
  type KeyScopePresetId,
  type Permission,
} from "@/components/settings/api-keys/api-key-types";
import { apiFileUrl } from "@/lib/api-file-url";
import { apiClient } from "@/lib/api-client";

const COMMON_SCOPES: ReadonlySet<Permission> = new Set(COMMON_PERMISSIONS.map((option) => option.value));

/** The name a client lists this server under, in the MCP paste blocks. */
export const MCP_SERVER_NAME = "automatos";
/** Spaces per level in the JSON paste block. */
const JSON_INDENT = 2;

function everyScope(choices: KeyScopeChoices): KeyScopeChoice[] {
  return choices.categories.flatMap((category) => category.scopes);
}

/** The scopes a server key is offered beyond the common ones, less mcp:connect (the connect section's own). */
export function serverOnlyScopes(choices: KeyScopeChoices): KeyScopeChoice[] {
  return everyScope(choices).filter((choice) => !COMMON_SCOPES.has(choice.scope) && choice.scope !== choices.mcp.scope);
}

/** A preset's scopes, in the route's order; none for a preset the answer does not hold. */
export function presetScopes(choices: KeyScopeChoices, id: KeyScopePresetId): Permission[] {
  return choices.presets.find((preset) => preset.id === id)?.scopes ?? [];
}

function inAPreset(choices: KeyScopeChoices): ReadonlySet<Permission> {
  return new Set(choices.presets.flatMap((preset) => preset.scopes));
}

/**
 * The categories the connect section shows: each with the scopes that open something over MCP, or that a preset
 * holds. mcp:connect itself is the section's own switch, never a row.
 */
export function connectCategories(choices: KeyScopeChoices): KeyScopeCategory[] {
  const preset = inAPreset(choices);
  const shown = (choice: KeyScopeChoice) =>
    choice.scope !== choices.mcp.scope && (choice.actions.length + choice.tools.length > 0 || preset.has(choice.scope));
  return choices.categories
    .map((category) => ({ ...category, scopes: category.scopes.filter(shown) }))
    .filter((category) => category.scopes.length > 0);
}

/**
 * The ticked scopes after a preset: every scope the connect section shows is set to the preset's choice, mcp:connect
 * is ticked, and any other scope stays as it was. A new set; `ticked` is not changed.
 */
export function withPreset(
  ticked: ReadonlySet<Permission>,
  choices: KeyScopeChoices,
  id: KeyScopePresetId,
): Set<Permission> {
  const section = new Set(connectCategories(choices).flatMap((category) => category.scopes.map((c) => c.scope)));
  const kept = Array.from(ticked).filter((scope) => !section.has(scope));
  return new Set([...kept, choices.mcp.scope, ...presetScopes(choices, id)]);
}

/** The word after a label's category ("Read" of "Tasks: Read"); the whole label when it has none. */
export function scopeWord(label: string): string {
  const word = label.split(":")[1]?.trim();
  return word || label;
}

/** Everything one scope opens over MCP: its actions, then the route's own tools. */
export function opensOverMcp(choice: KeyScopeChoice) {
  return [...choice.actions, ...choice.tools];
}

/**
 * What a client holding a key with these scopes may call over MCP: null when the key holds no mcp:connect (it cannot
 * connect at all), else every action and route tool its scopes open, each once, in the route's order.
 */
export function offeredOverMcp(permissions: readonly Permission[], choices: KeyScopeChoices): KeyScopeAction[] | null {
  if (!permissions.includes(choices.mcp.scope)) return null;
  const held = new Set(permissions);
  const opened = everyScope(choices).filter((choice) => held.has(choice.scope)).flatMap(opensOverMcp);
  return Array.from(new Map(opened.map((action) => [action.name, action] as const)).values());
}

/**
 * The address to give the client: this install's API origin, the way apiClient reaches it (lib/api-base-url.ts;
 * the page's own origin in enterprise), plus the MCP route's path. Null when the path is not one on the API.
 */
export function mcpAddress(path: string): string | null {
  return apiFileUrl(apiClient.getBaseUrl(), path);
}

/** Where a key with mcp:connect connects: the MCP route's full address, and whether the install has it on. */
export interface ConnectTarget {
  readonly address: string;
  readonly enabled: boolean;
}

/** The connect target for a key just made with these scopes; null when it holds no mcp:connect or the route is unknown. */
export function connectTargetOf(
  permissions: readonly Permission[],
  mcp: KeyScopeChoices["mcp"] | undefined,
): ConnectTarget | null {
  if (!mcp || !permissions.includes(mcp.scope)) return null;
  const address = mcpAddress(mcp.path);
  return address ? { address, enabled: mcp.enabled } : null;
}

/** What a client or CLI is given: a JSON block and Claude Code command (with key), plus a shell-history-safe CLI login command (without key). */
export interface ConnectLines {
  readonly json: string;
  readonly command: string;
  readonly cliCommand: string;
}

/** Escape characters that have special meaning inside shell double quotes, stripping CR/LF. */
function shellDoubleQuoteValue(value: string): string {
  return value.replace(/[\r\n]/g, "").replace(/([\\"$`])/g, "\\$1");
}

export function connectLines(address: string, key: string): ConnectLines {
  const authorization = `Bearer ${key}`;
  const safeAddress = shellDoubleQuoteValue(address);
  const safeAuthorization = shellDoubleQuoteValue(authorization);
  const config = {
    mcpServers: {
      [MCP_SERVER_NAME]: { type: "http", url: address, headers: { Authorization: authorization } },
    },
  };
  return {
    json: JSON.stringify(config, null, JSON_INDENT),
    // The address is quoted as the header is, so a shell reads it as one word whatever the install's address holds.
    command: `claude mcp add --transport http ${MCP_SERVER_NAME} "${safeAddress}" --header "Authorization: ${safeAuthorization}"`,
    // PRD-302 D5 / US-302-12: never put the server key into shell history; login prompts with hidden input.
    cliCommand: `automatos auth login --url "${safeAddress}"`,
  };
}
