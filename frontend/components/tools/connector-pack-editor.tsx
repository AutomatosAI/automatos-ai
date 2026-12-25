'use client'

import { useEffect, useRef, useState } from 'react'

import type { ConnectorConnectionView, InstalledPackView } from './connector-types'
import { ConnectorWorkflowsField } from './connector-workflows-field'
import { McpAgentsField } from './mcp-agents-field'
import { parseAgentIdsInput, type McpWorkspaceAgent } from './mcp-connector-types'
import { OpenApiImportWizard } from './openapi-wizard-steps'

interface Props {
  connections: ConnectorConnectionView[]
  /** All active pack-compatible workspace connections for the OpenAPI wizard (any supported driver). */
  wizardConnections?: ConnectorConnectionView[]
  agents?: readonly McpWorkspaceAgent[]
  editingPack?: InstalledPackView | null
  packJson: string
  selectedCredId: string
  agentIdsInput: string
  workflows?: boolean
  busy: boolean
  onPackJsonChange: (value: string) => void
  onSelectedCredChange: (value: string) => void
  onAgentIdsChange: (value: string) => void
  onWorkflowsChange?: (value: boolean) => void
  onInstall: () => void
  onCancel: () => void
}

function agentsSaveWillAdd(
  editingPack: InstalledPackView | null | undefined,
  agentIdsInput: string,
  agents: readonly McpWorkspaceAgent[],
): string[] {
  if (!editingPack) return []
  const { ids } = parseAgentIdsInput(agentIdsInput)
  const alreadyReaching = new Set(
    (editingPack.agent_details ?? []).filter((a) => a.reaching).map((a) => a.id),
  )
  const namesById = new Map<number, string>()
  for (const a of agents) namesById.set(a.id, a.name)
  for (const a of editingPack.agent_details ?? []) namesById.set(a.id, a.name)
  return ids
    .filter((id) => !alreadyReaching.has(id))
    .map((id) => namesById.get(id) ?? `Agent #${id}`)
}

export function ConnectorPackEditor({
  connections,
  wizardConnections,
  agents = [],
  editingPack = null,
  packJson,
  selectedCredId,
  agentIdsInput,
  workflows = false,
  busy,
  onPackJsonChange,
  onSelectedCredChange,
  onAgentIdsChange,
  onWorkflowsChange,
  onInstall,
  onCancel,
}: Props) {
  const { invalidTokens } = parseAgentIdsInput(agentIdsInput)
  const willAdd = agentsSaveWillAdd(editingPack, agentIdsInput, agents)
  const [advancedOpen, setAdvancedOpen] = useState(() => Boolean(editingPack || packJson.trim()))
  const [wizardResetKey, setWizardResetKey] = useState(0)
  const lastWizardPackRef = useRef<string | null>(null)

  useEffect(() => {
    if (editingPack) {
      setAdvancedOpen(true)
      return
    }
    if (packJson.trim() && packJson !== lastWizardPackRef.current) {
      setAdvancedOpen(true)
      if (lastWizardPackRef.current !== null) {
        lastWizardPackRef.current = null
        setWizardResetKey((k) => k + 1)
      }
    }
  }, [editingPack, packJson])

  const handleWizardPackReady = (json: string) => {
    lastWizardPackRef.current = json
    onPackJsonChange(json)
  }

  return (
    <div className="space-y-3 rounded-lg border border-border bg-background p-4" data-testid="connector-pack-editor">
      {editingPack ? (
        <div className="text-xs font-medium text-foreground">
          Editing connector: {editingPack.title}
        </div>
      ) : (
        <OpenApiImportWizard
          key={wizardResetKey}
          connections={wizardConnections ?? connections}
          agents={agents}
          selectedCredId={selectedCredId}
          agentIdsInput={agentIdsInput}
          busy={busy}
          onSelectedCredChange={onSelectedCredChange}
          onAgentIdsChange={onAgentIdsChange}
          onPackReady={handleWizardPackReady}
          onInstall={onInstall}
          onCancel={onCancel}
        />
      )}
      <div className="rounded-md border border-border/60 p-3" data-testid="connector-advanced-json">
        <button
          type="button"
          aria-expanded={advancedOpen}
          onClick={() => setAdvancedOpen((prev) => !prev)}
          className="cursor-pointer text-xs font-medium text-muted-foreground hover:text-foreground"
        >
          {advancedOpen ? '▾' : '▸'} Advanced: Pack JSON (v1 or v2)
        </button>
        {advancedOpen && (
          <div className="mt-3 space-y-3">
            <label className="block space-y-1 text-xs">
              <span className="font-medium">Connection Credential</span>
              <select
                aria-label="Connection Credential"
                value={selectedCredId}
                onChange={(e) => onSelectedCredChange(e.target.value)}
                className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
              >
                <option value="">Select a credential…</option>
                {connections.map((c) => (
                  <option key={c.id} value={String(c.id)}>
                    {c.name} ({c.driver})
                  </option>
                ))}
              </select>
            </label>
            <McpAgentsField
              agentsInput={agentIdsInput}
              agents={agents}
              onChange={onAgentIdsChange}
              label="Agents that may use this connector"
              help="Saving gives each listed agent this connector's tools, and takes them from an agent you remove."
              emptyWarning="No agents listed: no agent can use this connector until you add one."
            />
            {onWorkflowsChange && <ConnectorWorkflowsField packJson={packJson} checked={workflows} onChange={onWorkflowsChange} />}
            {willAdd.length > 0 && (
              <p role="status" data-testid="connector-save-will-add" className="text-xs font-medium text-warning">
                Save will grant this connector to: {willAdd.join(', ')}.
              </p>
            )}
            <label className="block space-y-1 text-xs">
              <span className="font-medium">Pack JSON (v1 or v2)</span>
              <textarea
                aria-label="Pack JSON"
                rows={8}
                value={packJson}
                onChange={(e) => onPackJsonChange(e.target.value)}
                placeholder='{"schema": "automatos-partner-pack/v2", ...}'
                className="w-full rounded-md border border-border bg-background p-2 font-mono text-xs"
              />
            </label>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={busy || invalidTokens.length > 0}
                onClick={onInstall}
                className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground disabled:opacity-50"
              >
                {busy ? 'Saving…' : editingPack ? 'Save changes' : 'Save & Install Pack'}
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={onCancel}
                className="rounded-md border border-border px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted disabled:opacity-50"
              >
                Cancel
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
