'use client'

/**
 * PRD-295 Wave 1 · S1.3 — Custom connectors on `/tools` (`#custom-connectors`): the connector packs this workspace
 * added and the connections (saved sign-ins) they use. Hidden while `PARTNER_TOOLS_ENABLED` is off (404) and for
 * someone who may not manage the workspace.
 *
 * PRD-315 4.3 to 4.5: a folding card. Closed, it says how many it holds. The page's Add menu opens both forms; each
 * list has its own button for its form only while it is empty.
 */
import { ExternalLink } from 'lucide-react'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { ConnectorConnectionsList } from './connector-connections-list'
import { ConnectorCredentialForm } from './connector-credential-form'
import { ConnectorInstalledPacks, isCompatiblePackConnection } from './connector-installed-packs'
import { ConnectorPackEditor } from './connector-pack-editor'
import { buildGitHubAppManifest, type InstalledPackView } from './connector-types'
import { DEVELOPER_BLOCKS } from './developer-block-ids'
import {
  CONNECTORS_LINE, CONNECTORS_TITLE, CREATE_GITHUB_APP, CREATE_GITHUB_APP_LINE, connectorsSummary,
} from './developer-copy'
import { BlockBody, FormFrame, LoadFailedBlock, StatusLine } from './developer-parts'
import type { CustomConnectorsState } from './use-custom-connectors'
import { ADD_FORMS } from './use-show-form'

export { buildGitHubAppManifest } from './connector-types'
export type { ConnectorConnectionView, InstalledPackView, StarterPackView } from './connector-types'

interface CustomConnectorsSectionProps {
  readonly state: CustomConnectorsState
  readonly opening: CardOpening
  readonly onAddConnector: () => void
  readonly onAddConnection: () => void
}

type StateOnly = Pick<CustomConnectorsSectionProps, 'state'>

function ConnectionForm({ state }: StateOnly) {
  return (
    <FormFrame id={ADD_FORMS.connection}>
      <ConnectorCredentialForm
        onCancel={() => state.setShowNewConnection(false)}
        onCreated={async (createdName) => {
          state.setShowNewConnection(false)
          state.setStatusMsg(`Saved connection "${createdName}".`)
          await state.refresh()
        }}
      />
    </FormFrame>
  )
}

/** Leaves for GitHub with the app's permissions filled in; what GitHub gives back is saved as a connection. */
function GitHubAppLink() {
  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:3000'
  return (
    <form
      action="https://github.com/settings/apps/new" method="post" target="_blank" rel="noreferrer"
      className="flex flex-wrap items-center gap-x-3 gap-y-1.5"
    >
      <input type="hidden" name="manifest" value={buildGitHubAppManifest(origin)} />
      <button
        type="submit"
        className="inline-flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-muted"
      >
        <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
        {CREATE_GITHUB_APP}
      </button>
      <span className="text-xs text-muted-foreground">{CREATE_GITHUB_APP_LINE}</span>
    </form>
  )
}

function StarterPacks({ state }: StateOnly) {
  if (state.starters.length === 0) return null
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <span className="text-muted-foreground">Starters:</span>
      {state.starters.map((starter) => (
        <button
          key={starter.id}
          type="button"
          onClick={() => state.loadStarter(starter)}
          className="rounded-full border border-border px-2.5 py-0.5 hover:bg-muted"
        >
          Load {starter.title}
        </button>
      ))}
    </div>
  )
}

function declaredPackForFilter(packJson: string): Pick<InstalledPackView, 'schema' | 'auth_driver' | 'pack'> | null {
  try {
    const parsed = JSON.parse(packJson)
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null
    const rec = parsed as Record<string, unknown>
    const schema = typeof rec.schema === 'string' ? rec.schema : undefined
    const authDriver = typeof rec.auth_driver === 'string' && rec.auth_driver.trim() ? rec.auth_driver.trim() : undefined
    return { schema, auth_driver: authDriver, pack: rec }
  } catch {
    return null
  }
}

function ConnectorForm({ state }: StateOnly) {
  const declared = declaredPackForFilter(state.packJson)
  const wizardConnections = state.connections.filter(
    (c) => c.pack_compatible !== false && (c.health !== 'disabled' || String(c.id) === state.selectedCredId),
  )
  const activeConnections = state.connections.filter((c) => {
    if (String(c.id) === state.selectedCredId) return c.pack_compatible !== false
    if (declared) return isCompatiblePackConnection(c, declared)
    return c.pack_compatible !== false && c.health !== 'disabled'
  })
  return (
    <FormFrame id={ADD_FORMS.connector}>
      <ConnectorPackEditor
        connections={activeConnections}
        wizardConnections={wizardConnections}
        agents={state.agents}
        editingPack={state.editingPack}
        packJson={state.packJson}
        selectedCredId={state.selectedCredId}
        agentIdsInput={state.agentIdsInput}
        workflows={state.workflows}
        busy={state.busy}
        onPackJsonChange={state.setPackJson}
        onSelectedCredChange={state.setSelectedCredId}
        onAgentIdsChange={state.setAgentIdsInput}
        onWorkflowsChange={state.setWorkflows}
        onInstall={() => void state.handleInstall()}
        onCancel={state.cancelEditor}
      />
    </FormFrame>
  )
}

export function CustomConnectorsSection({ state, opening, onAddConnector, onAddConnection }: CustomConnectorsSectionProps) {
  if (state.available !== true) return null
  const formOpen = state.showEditor || state.showNewConnection
  const summary = state.loadError ? 'Could not be loaded' : connectorsSummary(state.packs, state.connections)
  return (
    <SettingsCard
      id={DEVELOPER_BLOCKS.connectors} testId="custom-connectors-section" title={CONNECTORS_TITLE} description={CONNECTORS_LINE}
      summary={summary} unsaved={formOpen && !opening.open} {...opening}
    >
      <BlockBody>
        {state.loadError ? (
          <LoadFailedBlock onRetry={() => void state.refresh()} message={state.loadError} testId="custom-connectors-load-error" />
        ) : (
          <>
            <StatusLine message={state.statusMsg} />
            {state.showNewConnection && <ConnectionForm state={state} />}
            <ConnectorConnectionsList
              connections={state.connections}
              testingId={state.testingCredId}
              onTest={(conn) => void state.handleTestConnection(conn)}
              onAdd={state.showNewConnection ? null : onAddConnection}
            />
            <GitHubAppLink />
            <StarterPacks state={state} />
            {state.showEditor && <ConnectorForm state={state} />}
            <ConnectorInstalledPacks
              packs={state.packs}
              connections={state.connections}
              busy={state.busy}
              dryRunArgs={state.dryRunArgs}
              onDryRunArgsChange={state.setDryRunArgs}
              onDryRun={(p) => void state.handleDryRun(p)}
              onEdit={state.startEdit}
              onAttachCredential={state.handleAttachCredential}
              onRemove={state.handleRemove}
              onAdd={state.showEditor ? null : onAddConnector}
            />
            {state.dryRunOutput && (
              <pre className="max-h-60 overflow-auto rounded-lg border border-border bg-muted/50 p-3 font-mono text-[11px] whitespace-pre-wrap">
                {state.dryRunOutput}
              </pre>
            )}
          </>
        )}
      </BlockBody>
    </SettingsCard>
  )
}
