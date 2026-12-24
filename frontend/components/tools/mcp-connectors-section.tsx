'use client'

/**
 * PRD-295 Wave 2 · S2.2 — MCP servers on `/tools` (`#mcp-servers`): the servers whose tools this workspace gives its
 * agents. Hidden when the route is not there or the person may not use it.
 *
 * PRD-315 4.3 to 4.5: a folding card. Closed, it says how many servers and tools it holds. The page's Add menu opens
 * the form; the block has its own button for it only while it is empty.
 */
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { DEVELOPER_BLOCKS } from './developer-block-ids'
import { ADD_SERVER, NO_SERVERS, SERVERS_LINE, SERVERS_TITLE, serversSummary } from './developer-copy'
import { BlockBody, FormFrame, LoadFailedBlock, NoneYet, StatusLine } from './developer-parts'
import { McpServerForm } from './mcp-server-form'
import { McpServerList } from './mcp-server-list'
import type { McpConnectorsState } from './use-mcp-connectors'
import { ADD_FORMS } from './use-show-form'

export type { McpServerView, McpToolPreview } from './mcp-connector-types'

interface McpConnectorsSectionProps {
  readonly state: McpConnectorsState
  readonly opening: CardOpening
  readonly onAdd: () => void
}

function ServerForm({ state }: Pick<McpConnectorsSectionProps, 'state'>) {
  return (
    <FormFrame id={ADD_FORMS.server}>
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
    </FormFrame>
  )
}

export function McpConnectorsSection({ state, opening, onAdd }: McpConnectorsSectionProps) {
  if (state.available !== true) return null
  const summary = state.loadError ? 'Could not be loaded' : serversSummary(state.servers)
  return (
    <SettingsCard
      id={DEVELOPER_BLOCKS.servers} testId="mcp-servers-section" title={SERVERS_TITLE} description={SERVERS_LINE}
      summary={summary} unsaved={state.showForm && !opening.open} {...opening}
    >
      <BlockBody>
        {state.loadError ? (
          <LoadFailedBlock onRetry={() => void state.refresh()} message={state.loadError} testId="mcp-servers-load-error" />
        ) : (
          <>
            <StatusLine message={state.statusMsg} />
            {state.showForm && <ServerForm state={state} />}
            {state.servers.length === 0 ? (
              <NoneYet text={NO_SERVERS} action={ADD_SERVER} onAdd={state.showForm ? null : onAdd} />
            ) : (
              <McpServerList
                servers={state.servers}
                busy={state.busy}
                onEdit={state.startEdit}
                onRefreshTools={(name) => void state.handleRefreshTools(name)}
                onRemove={state.handleRemove}
              />
            )}
          </>
        )}
      </BlockBody>
    </SettingsCard>
  )
}
