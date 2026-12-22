"use client";

/**
 * PRD-299 US-204 / PRD-302 US-302-12 — under a new key that holds mcp:connect, what its AI client or CLI is given:
 * the address of this install's MCP route, paste-ready MCP blocks (JSON and `claude mcp add`, each with the key),
 * and a shell-history-safe `automatos auth login --url` command (without the key), each with a copy button.
 * Shown inside the "API Key Created" box, so it goes when the key's value does.
 */
import { CopyButton } from "@/components/settings/api-keys/copy-button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  CLIENT_ADDRESS_LABEL, CLIENT_CLI_LABEL, CLIENT_CLI_NOTE, CLIENT_COMMAND_LABEL, CLIENT_JSON_LABEL,
  CLIENT_LINES_NOTE, CONNECT_SERVER_OFF, CONNECT_TITLE, copyLabel,
} from "./copy";
import { connectLines, type ConnectTarget } from "./connect-client-model";

const BLOCK = "m-0 max-h-48 flex-1 overflow-auto whitespace-pre rounded-md border border-border bg-secondary p-2 font-mono text-xs text-foreground";

interface ConnectClientLinesProps extends ConnectTarget {
  /** The new key's value, put into the MCP JSON and Claude Code blocks (never the CLI login command). */
  readonly secret: string;
}

function Block({ label, text, testId }: { readonly label: string; readonly text: string; readonly testId: string }) {
  return (
    <div className="space-y-1">
      <p className="text-xs font-medium text-foreground">{label}</p>
      <div className="flex items-start gap-2">
        <pre className={BLOCK} data-testid={testId}>{text}</pre>
        <CopyButton text={text} label={copyLabel(label)} />
      </div>
    </div>
  );
}

export function ConnectClientLines({ address, enabled, secret }: ConnectClientLinesProps) {
  const lines = connectLines(address, secret);
  return (
    <section className="space-y-3 rounded-md border border-border p-3" aria-label={CONNECT_TITLE} data-testid="connect-client-lines">
      <p className="text-sm font-medium">{CONNECT_TITLE}</p>
      {!enabled && <p className="text-xs text-muted-foreground" data-testid="mcp-server-off">{CONNECT_SERVER_OFF}</p>}
      <div className="space-y-1">
        <Label htmlFor="mcp-address" className="text-xs">{CLIENT_ADDRESS_LABEL}</Label>
        <div className="flex items-center gap-2">
          <Input id="mcp-address" readOnly value={address} className="font-mono text-xs" />
          <CopyButton text={address} label={copyLabel(CLIENT_ADDRESS_LABEL)} />
        </div>
      </div>
      <Block label={CLIENT_JSON_LABEL} text={lines.json} testId="mcp-json" />
      <Block label={CLIENT_COMMAND_LABEL} text={lines.command} testId="mcp-command" />
      <p className="text-xs text-muted-foreground">{CLIENT_LINES_NOTE}</p>
      <Block label={CLIENT_CLI_LABEL} text={lines.cliCommand} testId="cli-command" />
      <p className="text-xs text-muted-foreground" data-testid="cli-command-note">{CLIENT_CLI_NOTE}</p>
    </section>
  );
}
