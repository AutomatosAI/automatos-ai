"use client";

/**
 * PRD-299 US-204 — on a server key's row: what an AI client holding this key may call over MCP. Closed until asked,
 * and nothing is read until then. Opened, it reads the scope route's answer (`GET /api/api-keys/scopes`) and lists
 * the actions and route tools the key's own scopes open, or says the key cannot connect (it holds no mcp:connect).
 * The row keeps no list of its own.
 */
import { useId, useState } from "react";

import type { KeyScopeChoices, SdkApiKey } from "@/components/settings/api-keys/api-key-types";
import { FOCUS_RING, TOUCH_TARGET } from "@/components/shared/fold/chips";
import { cn } from "@/lib/utils";
import { offeredOverMcp } from "./connect-client-model";
import {
  KEY_CALLS_FAILED, KEY_CALLS_NOTHING, KEY_CALLS_READING, KEY_CALLS_SERVER_OFF, KEY_CALLS_TITLE,
  keyCannotConnect, opensLine,
} from "./copy";
import { McpActionItem } from "./mcp-action-item";
import { useKeyScopesRead } from "./use-key-scopes-read";

const LINE = "m-0 text-[12.5px] leading-normal text-muted-foreground";
/** A text button, as the section's other text buttons are drawn (components/shared/fold/chips.tsx). */
const TEXT_BUTTON = cn(
  "self-start rounded-sm text-[12.5px] font-medium leading-tight text-foreground underline underline-offset-[3px] hover:text-muted-foreground",
  FOCUS_RING,
  TOUCH_TARGET,
);

/** The key's actions from the route's answer, or the sentence that says why there is none. */
function KeyCalls({ apiKey, choices }: { readonly apiKey: SdkApiKey; readonly choices: KeyScopeChoices }) {
  const offered = offeredOverMcp(apiKey.permissions, choices);
  if (offered === null) return <p className={LINE}>{keyCannotConnect(choices.mcp.scope)}</p>;
  return (
    <>
      {!choices.mcp.enabled && <p className={LINE} data-testid="key-mcp-server-off">{KEY_CALLS_SERVER_OFF}</p>}
      {offered.length === 0 ? (
        <p className={LINE}>{KEY_CALLS_NOTHING}</p>
      ) : (
        <>
          <p className={LINE}>{opensLine(offered.length)}</p>
          <ul className="m-0 list-none space-y-1.5 p-0 text-xs text-muted-foreground">
            {offered.map((action) => <McpActionItem key={action.name} action={action} />)}
          </ul>
        </>
      )}
    </>
  );
}

/** What is shown once it is open: the read in progress, the read failed, or the key's calls. */
function OpenedCalls({ apiKey }: { readonly apiKey: SdkApiKey }) {
  const scopes = useKeyScopesRead();
  if (scopes.isError) return <p className={LINE} role="alert">{KEY_CALLS_FAILED}</p>;
  if (!scopes.data) return <p className={LINE}>{KEY_CALLS_READING}</p>;
  return <KeyCalls apiKey={apiKey} choices={scopes.data} />;
}

export function KeyMcpActions({ apiKey }: { readonly apiKey: SdkApiKey }) {
  const [open, setOpen] = useState(false);
  const panelId = useId();
  return (
    <div className="flex flex-col gap-1.5" data-testid="key-mcp-actions">
      <button
        type="button"
        className={TEXT_BUTTON}
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => setOpen((was) => !was)}
      >
        {KEY_CALLS_TITLE}
      </button>
      {open && (
        <div id={panelId} className="flex flex-col gap-1.5">
          <OpenedCalls apiKey={apiKey} />
        </div>
      )}
    </div>
  );
}
