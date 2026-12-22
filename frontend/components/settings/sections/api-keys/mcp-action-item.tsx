/**
 * PRD-299 US-204 — one action (or one of the MCP route's own tools) a scope opens to a key over MCP: its name, the
 * first sentence of what it does, and whether it cannot be undone or waits for a person. Drawn the same in the
 * create form and on a key's row.
 */
import type { KeyScopeAction } from "@/components/settings/api-keys/api-key-types";
import { DESTRUCTIVE_ACTION, WAITS_FOR_A_PERSON } from "./copy";

export function McpActionItem({ action }: { readonly action: KeyScopeAction }) {
  return (
    <li data-testid={`mcp-action-${action.name}`}>
      <code className="font-mono text-foreground">{action.name}</code>
      {action.description && <span className="block">{action.description}</span>}
      {action.level === "destructive" && <span className="block">{DESTRUCTIVE_ACTION}</span>}
      {action.waits_for_a_person && <span className="block">{WAITS_FOR_A_PERSON}</span>}
    </li>
  );
}
