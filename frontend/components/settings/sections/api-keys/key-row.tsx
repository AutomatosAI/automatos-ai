"use client";

/**
 * PRD-293 US-409, PRD-315 1.16 — one key in the list, on one line: its name, type and state, its prefix (never its
 * value), when it was last used, and Revoke while it is active. The name opens the rest under it: when it was made;
 * its scopes; for a server key, how many models its requests may name, with "Edit allowed models" (PRD-287 US-408);
 * and for a server key in use, what an AI client may call with it over MCP, on request (PRD-299 US-204). A reader
 * sees the same facts and no control that changes anything.
 */
import { useId, useState } from "react";
import { ChevronDown, ChevronRight, Pencil } from "lucide-react";

import type { Permission, SdkApiKey } from "@/components/settings/api-keys/api-key-types";
import { FOCUS_RING, StateChip, TOUCH_TARGET } from "@/components/settings/parts/chips";
import { COVERS_HEADER } from "@/components/settings/parts/settings-card";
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

interface KeyLineProps {
  readonly apiKey: SdkApiKey;
  readonly open: boolean;
  readonly detailId: string;
  readonly onToggle: () => void;
}

/** The key's line. The name's button covers all of it; the prefix stays above the button, so it can be selected. */
function KeyLine({ apiKey: key, open, detailId, onToggle }: KeyLineProps) {
  const Chevron = open ? ChevronDown : ChevronRight;
  return (
    <div className="relative flex min-w-0 flex-1 flex-wrap items-center gap-x-3 gap-y-1">
      <button
        type="button" aria-expanded={open} aria-controls={detailId} onClick={onToggle}
        className={cn("inline-flex min-w-0 items-center gap-2 bg-transparent p-0 text-left text-sm font-medium text-foreground", TOUCH_TARGET, COVERS_HEADER)}
      >
        <Chevron className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
        <span className="min-w-0 break-words">{key.name}</span>
      </button>
      <StateChip tone={key.key_type === "server" ? "info" : "resting"}>
        {key.key_type === "server" ? SERVER_KEY : PUBLIC_KEY}
      </StateChip>
      <StatusWord apiKey={key} />
      <code className="relative z-[1] font-mono text-[12.5px] text-foreground" data-testid="key-prefix">{key.key_prefix}</code>
      <span className="text-[12.5px] text-muted-foreground">{lastUsedLine(formatRelative(key.last_used_at))}</span>
    </div>
  );
}

export function KeyRow({ apiKey: key, readOnly, onEditModels, onRevoked }: KeyRowProps) {
  const [open, setOpen] = useState(false);
  const detailId = useId();
  return (
    <div className="flex flex-col gap-2 py-3" data-testid={`api-key-${key.id}`}>
      <div className="flex items-center gap-4">
        <KeyLine apiKey={key} open={open} detailId={detailId} onToggle={() => setOpen((was) => !was)} />
        {!readOnly && key.is_active && <RevokeKeyButton apiKey={key} onRevoked={onRevoked} />}
      </div>
      <div id={detailId} hidden={!open} className={cn("flex-col gap-1.5 pl-6", open ? "flex" : "hidden")} data-testid="key-detail">
        <p className={FACT_LINE}>{madeLine(formatDate(key.created_at))}</p>
        <ScopeChips permissions={key.permissions} />
        <KeyModels apiKey={key} onEditModels={readOnly ? undefined : onEditModels} />
        {key.key_type === "server" && key.is_active && <KeyMcpActions apiKey={key} />}
      </div>
    </div>
  );
}
