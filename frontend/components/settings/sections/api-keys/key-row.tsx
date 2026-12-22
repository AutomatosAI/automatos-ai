"use client";

/**
 * PRD-293 US-409 — one key in the list: its name, type and state; its prefix (never its value), when it was made
 * and last used; its scopes; for a server key, how many models its requests may name, with "Edit allowed models"
 * (PRD-287 US-408); for a server key in use, what an AI client may call with it over MCP, on request (PRD-299
 * US-204); and Revoke while it is active. A reader sees the same facts and no control that changes anything.
 */
import { Pencil } from "lucide-react";

import type { Permission, SdkApiKey } from "@/components/settings/api-keys/api-key-types";
import { FOCUS_RING, StateChip } from "@/components/settings/parts/chips";
import { cn } from "@/lib/utils";
import { formatDate, formatRelative, getKeyStatus } from "./api-key-format";
import {
  MODELS_LABEL, PUBLIC_KEY, SCOPES_LABEL, SCOPES_NAMED_WHEN_MORE, SCOPES_SHOWN, SERVER_KEY,
  lastUsedLine, madeLine, moreScopes,
} from "./copy";
import { KeyMcpActions } from "./key-mcp-actions";
import { EDIT_KEY_MODELS, keyModelsText } from "./key-models-copy";
import { RevokeKeyButton } from "./revoke-key-button";

const FACT_LINE = "m-0 flex flex-wrap items-center gap-x-3 gap-y-1 text-[12.5px] leading-normal text-muted-foreground";
const SCOPE_CHIP = "rounded-md border border-border bg-secondary px-1.5 py-px font-mono text-[11px] text-foreground";

/** Up to three scopes; more than three shows the first two and "+N more". */
function ScopeChips({ permissions }: { readonly permissions: readonly Permission[] }) {
  const named = permissions.length <= SCOPES_SHOWN ? permissions : permissions.slice(0, SCOPES_NAMED_WHEN_MORE);
  const hidden = permissions.length - named.length;
  return (
    <p className={FACT_LINE} data-testid="key-scopes">
      <span>{SCOPES_LABEL}</span>
      {named.map((scope) => <span key={scope} className={SCOPE_CHIP}>{scope}</span>)}
      {hidden > 0 && <span className={SCOPE_CHIP}>{moreScopes(hidden)}</span>}
    </p>
  );
}

interface ModelsProps {
  readonly apiKey: SdkApiKey;
  /** Set only for a person who may change keys. */
  readonly onEditModels?: (key: SdkApiKey) => void;
}

/** How many models a server key's requests may name ("Not used" on a public key), and its edit button. */
function KeyModels({ apiKey: key, onEditModels }: ModelsProps) {
  const editable = !!onEditModels && key.key_type === "server" && key.is_active;
  return (
    <p className={FACT_LINE}>
      <span>{MODELS_LABEL}</span>
      <span className="inline-flex items-center gap-1 text-foreground" data-testid="key-models">
        <span>{keyModelsText(key)}</span>
        {editable && (
          <button
            type="button"
            className={cn("inline-flex h-7 w-7 items-center justify-center rounded-md text-muted-foreground hover:bg-secondary hover:text-foreground", FOCUS_RING)}
            onClick={() => onEditModels?.(key)}
            title={EDIT_KEY_MODELS}
            aria-label={`${EDIT_KEY_MODELS}: ${key.name}`}
          >
            <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        )}
      </span>
    </p>
  );
}

function StatusWord({ apiKey }: { readonly apiKey: SdkApiKey }) {
  const status = getKeyStatus(apiKey);
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-[12.5px] font-medium text-foreground" data-testid="key-status">
      <span aria-hidden="true" className={cn("h-[7px] w-[7px] rounded-full", status.dot)} />
      {status.label}
    </span>
  );
}

export interface KeyRowProps extends ModelsProps {
  readonly readOnly: boolean;
  readonly onRevoked: () => Promise<void>;
}

export function KeyRow({ apiKey: key, readOnly, onEditModels, onRevoked }: KeyRowProps) {
  return (
    <div className="flex flex-wrap items-start gap-x-4 gap-y-3 py-4" data-testid={`api-key-${key.id}`}>
      <div className="flex min-w-0 flex-1 flex-col gap-1.5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-medium text-foreground">{key.name}</span>
          <StateChip tone={key.key_type === "server" ? "info" : "resting"}>
            {key.key_type === "server" ? SERVER_KEY : PUBLIC_KEY}
          </StateChip>
          <StatusWord apiKey={key} />
        </div>
        <p className={FACT_LINE}>
          <code className="font-mono text-foreground" data-testid="key-prefix">{key.key_prefix}</code>
          <span>{madeLine(formatDate(key.created_at))}</span>
          <span>{lastUsedLine(formatRelative(key.last_used_at))}</span>
        </p>
        <ScopeChips permissions={key.permissions} />
        <KeyModels apiKey={key} onEditModels={readOnly ? undefined : onEditModels} />
        {key.key_type === "server" && key.is_active && <KeyMcpActions apiKey={key} />}
      </div>
      {!readOnly && key.is_active && <RevokeKeyButton apiKey={key} onRevoked={onRevoked} />}
    </div>
  );
}
