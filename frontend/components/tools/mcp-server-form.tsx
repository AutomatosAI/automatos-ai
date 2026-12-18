'use client'

import type { Credential } from '@/lib/api/credentials'

import { McpReadOnlyTools } from './mcp-read-only-tools'

export const AGENTS_LABEL = 'Agents that may use this server (agent IDs, comma-separated)'
export const AGENTS_HELP =
  "Saving gives each listed agent this server's tools, and takes them from an agent you remove from the list."

interface Props {
  slug: string
  displayName: string
  endpointUrl: string
  credentialId: number | null
  credentials: readonly Credential[]
  allowToolsInput: string
  agentsInput: string
  trustHints: boolean
  readOnlyTools: readonly string[]
  busy: boolean
  onSlugChange: (v: string) => void
  onDisplayNameChange: (v: string) => void
  onEndpointUrlChange: (v: string) => void
  onCredentialIdChange: (v: number | null) => void
  onAllowToolsChange: (v: string) => void
  onAgentsChange: (v: string) => void
  onTrustHintsChange: (v: boolean) => void
  onReadOnlyToolsChange: (v: string[]) => void
  onSave: () => void
}

export function McpServerForm({
  slug,
  displayName,
  endpointUrl,
  credentialId,
  credentials,
  allowToolsInput,
  agentsInput,
  trustHints,
  readOnlyTools,
  busy,
  onSlugChange,
  onDisplayNameChange,
  onEndpointUrlChange,
  onCredentialIdChange,
  onAllowToolsChange,
  onAgentsChange,
  onTrustHintsChange,
  onReadOnlyToolsChange,
  onSave,
}: Props) {
  return (
    <div className="space-y-3 rounded-lg border border-border bg-background p-4">
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="space-y-1 text-xs">
          <span className="font-medium">Server Slug</span>
          <input
            type="text"
            value={slug}
            onChange={(e) => onSlugChange(e.target.value)}
            placeholder="e.g. githubmcp"
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium">Display Name</span>
          <input
            type="text"
            value={displayName}
            onChange={(e) => onDisplayNameChange(e.target.value)}
            placeholder="GitHub MCP Server"
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="block space-y-1 text-xs">
          <span className="font-medium">HTTPS Endpoint URL</span>
          <input
            type="url"
            value={endpointUrl}
            onChange={(e) => onEndpointUrlChange(e.target.value)}
            placeholder="https://mcp.internal.corp/mcp"
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>
        <label className="block space-y-1 text-xs">
          <span className="font-medium">Credential (optional, from Credential Store)</span>
          <select
            aria-label="MCP Server Credential"
            value={credentialId ?? ''}
            onChange={(e) => onCredentialIdChange(e.target.value ? Number(e.target.value) : null)}
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          >
            <option value="">None (unauthenticated)</option>
            {credentials.map((cred) => (
              <option key={cred.id} value={cred.id}>
                {cred.name} ({cred.source_kind === 'aws_secrets_manager' ? 'AWS Vault' : cred.source_kind === 'azure_key_vault' ? 'Azure Vault' : 'Encrypted'})
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="space-y-1 text-xs">
          <span className="font-medium">Pinned allow_tools (comma-separated)</span>
          <input
            type="text"
            value={allowToolsInput}
            onChange={(e) => onAllowToolsChange(e.target.value)}
            placeholder="list_issues, get_pull_request"
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium">{AGENTS_LABEL}</span>
          <input
            type="text"
            value={agentsInput}
            onChange={(e) => onAgentsChange(e.target.value)}
            placeholder="1, 2"
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          />
          <span className="block text-muted-foreground">{AGENTS_HELP}</span>
        </label>
      </div>
      <McpReadOnlyTools allowToolsInput={allowToolsInput} readOnlyTools={readOnlyTools} onChange={onReadOnlyToolsChange} />
      <label className="flex items-center gap-2 text-xs">
        <input type="checkbox" checked={trustHints} onChange={(e) => onTrustHintsChange(e.target.checked)} />
        <span>Trust remote readOnlyHint annotations (admin-verified server only)</span>
      </label>
      <button
        type="button"
        disabled={busy}
        onClick={onSave}
        className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground disabled:opacity-50"
      >
        {busy ? 'Saving…' : 'Register MCP Server'}
      </button>
    </div>
  )
}
