'use client'

/**
 * Remote & In-VPC MCP Servers (MCP-Out) section for `/tools` (PRD-295 Wave 2 · S2.2).
 */
import { Plus, Server } from 'lucide-react'

import { McpServerForm } from './mcp-server-form'
import { McpServerList } from './mcp-server-list'
import { useMcpConnectors } from './use-mcp-connectors'

export type { McpServerView, McpToolPreview } from './mcp-connector-types'

export function McpConnectorsSection() {
  const state = useMcpConnectors()
  if (state.available !== true) return null

  return (
    <section aria-label="MCP Servers" className="space-y-4 rounded-xl border border-border bg-card p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <Server className="h-4 w-4 text-primary" />
            Remote &amp; In-VPC MCP Servers
          </h2>
          <p className="text-xs text-muted-foreground">
            Streamable HTTP MCP-Out connectors with DNS pinning, icon stripping, allow-lists, and fail-closed risk classification.
          </p>
        </div>
        <button
          type="button"
          onClick={state.toggleAddForm}
          className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90"
        >
          <Plus className="h-3.5 w-3.5" />
          {state.showForm ? 'Close' : 'Add MCP Server'}
        </button>
      </div>

      {state.statusMsg && (
        <div role="status" className="rounded-md bg-muted px-3 py-2 text-xs text-foreground">
          {state.statusMsg}
        </div>
      )}

      {state.showForm && (
        <McpServerForm
          slug={state.slug}
          displayName={state.displayName}
          endpointUrl={state.endpointUrl}
          credentialId={state.credentialId}
          credentials={state.credentials}
          agents={state.agents}
          allowToolsInput={state.allowToolsInput}
          agentsInput={state.agentsInput}
          trustHints={state.trustHints}
          readOnlyTools={state.readOnlyTools}
          editing={state.editing !== null}
          busy={state.busy}
          onSlugChange={state.setSlug}
          onDisplayNameChange={state.setDisplayName}
          onEndpointUrlChange={state.setEndpointUrl}
          onCredentialIdChange={state.setCredentialId}
          onAllowToolsChange={state.setAllowToolsInput}
          onAgentsChange={state.setAgentsInput}
          onTrustHintsChange={state.setTrustHints}
          onReadOnlyToolsChange={state.setReadOnlyTools}
          onSave={() => void state.handleSave()}
          onCancel={state.resetForm}
        />
      )}

      <McpServerList
        servers={state.servers}
        busy={state.busy}
        onEdit={state.startEdit}
        onRefreshTools={(name) => void state.handleRefreshTools(name)}
        onRemove={(name) => void state.handleRemove(name)}
      />
    </section>
  )
}
