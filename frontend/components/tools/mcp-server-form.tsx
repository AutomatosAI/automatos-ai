'use client'

import { Lock } from 'lucide-react'

import type { Credential } from '@/lib/api/credentials'

import { McpAgentsField } from './mcp-agents-field'
import { parseAgentIdsInput, type McpWorkspaceAgent } from './mcp-connector-types'
import { McpReadOnlyTools } from './mcp-read-only-tools'

interface Props {
  slug: string
  displayName: string
  endpointUrl: string
  credentialId: number | null
  credentials: readonly Credential[]
  agents?: readonly McpWorkspaceAgent[]
  allowToolsInput: string
  agentsInput: string
  trustHints: boolean
  readOnlyTools: readonly string[]
  /** The form holds a saved server, opened by its card's Edit: its slug is kept. */
  editing?: boolean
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
  onCancel?: () => void
}

export function McpServerForm({
  slug,
  displayName,
  endpointUrl,
  credentialId,
  credentials,
  agents = [],
  allowToolsInput,
  agentsInput,
  trustHints,
  readOnlyTools,
  editing = false,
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
  onCancel,
}: Props) {
  const hasInvalidAgents = parseAgentIdsInput(agentsInput).invalidTokens.length > 0

  return (
    <div className="space-y-3 rounded-lg border border-border bg-background p-4">
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="space-y-1 text-xs">
          <span className="font-medium">Server Slug</span>
          <div className="relative">
            <input
              type="text"
              value={slug}
              onChange={(e) => onSlugChange(e.target.value)}
              readOnly={editing}
              aria-readonly={editing}
              placeholder="e.g. githubmcp"
              className={
                editing
                  ? 'w-full cursor-not-allowed rounded-md border border-border bg-muted px-2 py-1.5 pr-7 font-mono text-xs text-muted-foreground focus:outline-none'
                  : 'w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs'
              }
            />
            {editing && (
              <Lock
                aria-hidden="true"
                className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground"
              />
            )}
          </div>
          {editing && <span className="block text-muted-foreground">Slug cannot be changed while editing</span>}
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
        <McpAgentsField agentsInput={agentsInput} agents={agents} onChange={onAgentsChange} />
      </div>
      <McpReadOnlyTools allowToolsInput={allowToolsInput} readOnlyTools={readOnlyTools} onChange={onReadOnlyToolsChange} />
      <label className="flex items-center gap-2 text-xs">
        <input type="checkbox" checked={trustHints} onChange={(e) => onTrustHintsChange(e.target.checked)} />
        <span>Trust remote readOnlyHint annotations (admin-verified server only)</span>
      </label>
      <div className="flex items-center gap-2 pt-1">
        <button
          type="button"
          disabled={busy || hasInvalidAgents}
          onClick={onSave}
          className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground disabled:cursor-not-allowed disabled:opacity-50"
        >
          {busy ? 'Saving…' : editing ? 'Save changes' : 'Register MCP Server'}
        </button>
        {onCancel && (
          <button
            type="button"
            disabled={busy}
            onClick={onCancel}
            className="rounded-md border border-border bg-background px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted disabled:opacity-50"
          >
            Cancel
          </button>
        )}
      </div>
    </div>
  )
}
