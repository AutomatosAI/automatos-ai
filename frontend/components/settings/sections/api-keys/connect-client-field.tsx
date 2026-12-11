"use client";

/**
 * PRD-299 US-204 — "Connect an AI client" in the create-key form, for a server key. Its box ticks mcp:connect; once
 * ticked, the scopes an AI client may be given show by category (read, write and the rest, each a box of its own),
 * with "Read everything" and "Read and write", and under each scope how many actions it opens over MCP, the list on
 * demand (an action that waits for a person says so). Everything shown is the scope route's answer
 * (`GET /api/api-keys/scopes`). While the install has the MCP route off the box says so, and the key can still be made.
 */
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import type {
  KeyScopeAction,
  KeyScopeCategory,
  KeyScopeChoice,
  KeyScopeChoices,
  KeyScopePresetId,
} from "@/components/settings/api-keys/api-key-types";
import { connectCategories, opensOverMcp, scopeWord, withPreset } from "./connect-client-model";
import {
  CONNECT_LINE, CONNECT_SERVER_OFF, CONNECT_TITLE, DESTRUCTIVE_ACTION, PRESET_READ_AND_WRITE, PRESET_READ_EVERYTHING,
  WAITS_FOR_A_PERSON, connectScopeLabel, opensLine,
} from "./copy";
import type { CreateKeyForm } from "./use-create-key";
import type { KeyScopesRead } from "./use-key-scopes-read";

const CONNECT_ID = "connect-ai-client";
const PRESETS: readonly { id: KeyScopePresetId; label: string }[] = [
  { id: "read_everything", label: PRESET_READ_EVERYTHING },
  { id: "read_and_write", label: PRESET_READ_AND_WRITE },
];

interface ChoicesProps {
  form: CreateKeyForm;
  choices: KeyScopeChoices;
}

function ActionItem({ action }: { action: KeyScopeAction }) {
  return (
    <li data-testid={`mcp-action-${action.name}`}>
      <code className="font-mono text-foreground">{action.name}</code>
      {action.description && <span className="block">{action.description}</span>}
      {action.level === "destructive" && <span className="block">{DESTRUCTIVE_ACTION}</span>}
      {action.waits_for_a_person && <span className="block">{WAITS_FOR_A_PERSON}</span>}
    </li>
  );
}

/** One scope's box, its description, and what it opens over MCP: the count, the list on demand. */
function ConnectScope({ form, choice }: { form: CreateKeyForm; choice: KeyScopeChoice }) {
  const id = `connect-${choice.scope}`;
  const opens = opensOverMcp(choice);
  return (
    <div className="space-y-1" data-testid={`connect-scope-${choice.scope}`}>
      <div className="flex items-start space-x-2">
        <Checkbox
          id={id}
          aria-label={connectScopeLabel(choice.label)}
          checked={form.formPermissions.has(choice.scope)}
          onCheckedChange={() => form.togglePermission(choice.scope)}
        />
        <div className="space-y-1">
          <Label htmlFor={id} className="text-sm font-normal cursor-pointer">{scopeWord(choice.label)}</Label>
          <p className="text-xs text-muted-foreground">{choice.description}</p>
        </div>
      </div>
      {opens.length > 0 && (
        <details className="pl-6 text-xs text-muted-foreground">
          <summary className="cursor-pointer">{opensLine(opens.length)}</summary>
          <ul className="mt-1 space-y-1.5">
            {opens.map((action) => <ActionItem key={action.name} action={action} />)}
          </ul>
        </details>
      )}
    </div>
  );
}

function CategoryRow({ form, category }: { form: CreateKeyForm; category: KeyScopeCategory }) {
  return (
    <div className="space-y-2 border-t border-border pt-2" data-testid={`connect-category-${category.category}`}>
      <p className="text-sm font-medium">{category.label}</p>
      {category.scopes.map((choice) => <ConnectScope key={choice.scope} form={form} choice={choice} />)}
    </div>
  );
}

/** The two presets, then each category the connect section shows. */
function ConnectScopes({ form, choices }: ChoicesProps) {
  const apply = (id: KeyScopePresetId) => form.setFormPermissions((ticked) => withPreset(ticked, choices, id));
  return (
    <div className="space-y-3">
      <div className="flex gap-2">
        {PRESETS.map((preset) => (
          <Button
            key={preset.id} type="button" variant="outline" size="sm" className="h-7 text-xs"
            onClick={() => apply(preset.id)}
          >
            {preset.label}
          </Button>
        ))}
      </div>
      {connectCategories(choices).map((category) => (
        <CategoryRow key={category.category} form={form} category={category} />
      ))}
    </div>
  );
}

function ConnectSwitch({ form, choices }: ChoicesProps) {
  return (
    <div className="flex items-start space-x-2">
      <Checkbox
        id={CONNECT_ID}
        aria-describedby={`${CONNECT_ID}-hint`}
        checked={form.formPermissions.has(choices.mcp.scope)}
        onCheckedChange={() => form.togglePermission(choices.mcp.scope)}
      />
      <div className="space-y-1">
        <Label htmlFor={CONNECT_ID} className="text-sm font-medium cursor-pointer">{CONNECT_TITLE}</Label>
        <p id={`${CONNECT_ID}-hint`} className="text-xs text-muted-foreground">{CONNECT_LINE}</p>
      </div>
    </div>
  );
}

/**
 * "Connect an AI client": shown for a server key once the scope route has answered (the server-key scopes above say
 * while it is read, or that it failed); its scopes once its box is ticked.
 */
export function ConnectClientField({ form, scopes }: { form: CreateKeyForm; scopes: KeyScopesRead }) {
  const choices = scopes.data;
  if (!choices) return null;
  return (
    <div className="space-y-3 rounded-md border border-border p-3" data-testid="connect-client">
      <ConnectSwitch form={form} choices={choices} />
      {!choices.mcp.enabled && (
        <p className="text-xs text-muted-foreground" data-testid="mcp-server-off">{CONNECT_SERVER_OFF}</p>
      )}
      {form.formPermissions.has(choices.mcp.scope) && <ConnectScopes form={form} choices={choices} />}
    </div>
  );
}
