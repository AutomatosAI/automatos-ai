'use client'

/**
 * Custom Connectors & Plane 1 Connections section for `/tools` (PRD-295 Wave 1 · S1.3).
 *
 * Quietly hides when `PARTNER_TOOLS_ENABLED` is off (404) or caller lacks manage rights.
 */
import { ExternalLink, KeyRound, Plug, Plus } from 'lucide-react'

import { ConnectorConnectionsList } from './connector-connections-list'
import { ConnectorCredentialForm } from './connector-credential-form'
import { ConnectorInstalledPacks } from './connector-installed-packs'
import { ConnectorPackEditor } from './connector-pack-editor'
import { buildGitHubAppManifest } from './connector-types'
import { useCustomConnectors } from './use-custom-connectors'

export { buildGitHubAppManifest } from './connector-types'
export type { ConnectorConnectionView, InstalledPackView, StarterPackView } from './connector-types'

export function CustomConnectorsSection({ enabled }: { enabled?: boolean | null } = {}) {
  const state = useCustomConnectors(enabled)
  if (state.available !== true) return null

  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:3000'

  return (
    <section aria-label="Custom Connectors" className="space-y-4 rounded-xl border border-border bg-card p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <Plug className="h-4 w-4 text-primary" />
            Custom Connectors &amp; Direct Auth
          </h2>
          <p className="text-xs text-muted-foreground">
            Declarative HTTP packs (v1/v2) and in-core GitHub App / OAuth2 connections running inside your boundary.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <form action="https://github.com/settings/apps/new" method="post" target="_blank" rel="noreferrer">
            <input type="hidden" name="manifest" value={buildGitHubAppManifest(origin)} />
            <button
              type="submit"
              title="Opens GitHub App creation with recommended permissions; save App ID, Installation ID, and PEM in Credentials."
              className="inline-flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-muted"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              Open GitHub App Manifest Form
            </button>
          </form>
          <button
            type="button"
            onClick={() => state.setShowNewConnection((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-muted"
          >
            <KeyRound className="h-3.5 w-3.5" />
            {state.showNewConnection ? 'Close Form' : 'New Connection'}
          </button>
          <button
            type="button"
            onClick={() => state.setShowEditor((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90"
          >
            <Plus className="h-3.5 w-3.5" />
            {state.showEditor ? 'Close Editor' : 'Install Pack'}
          </button>
        </div>
      </div>

      {state.statusMsg && (
        <div role="status" className="rounded-md bg-muted px-3 py-2 text-xs text-foreground">
          {state.statusMsg}
        </div>
      )}

      {state.showNewConnection && (
        <ConnectorCredentialForm
          onCancel={() => state.setShowNewConnection(false)}
          onCreated={async (createdName) => {
            state.setShowNewConnection(false)
            state.setStatusMsg(`Saved connection "${createdName}".`)
            await state.refresh()
          }}
        />
      )}

      <ConnectorConnectionsList
        connections={state.connections}
        testingId={state.testingCredId}
        onTest={(conn) => void state.handleTestConnection(conn)}
      />

      {state.starters.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-muted-foreground">Starters:</span>
          {state.starters.map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => {
                state.setPackJson(JSON.stringify(s.pack, null, 2))
                state.setShowEditor(true)
                state.setStatusMsg(`Loaded starter pack "${s.title}" (${s.schema}).`)
              }}
              className="rounded-full border border-border px-2.5 py-0.5 hover:bg-muted"
            >
              Load {s.title}
            </button>
          ))}
        </div>
      )}

      {state.showEditor && (
        <ConnectorPackEditor
          connections={state.connections.filter((c) => c.pack_compatible !== false)}
          packJson={state.packJson}
          selectedCredId={state.selectedCredId}
          agentIdsInput={state.agentIdsInput}
          busy={state.busy}
          onPackJsonChange={state.setPackJson}
          onSelectedCredChange={state.setSelectedCredId}
          onAgentIdsChange={state.setAgentIdsInput}
          onInstall={() => void state.handleInstall()}
        />
      )}

      <ConnectorInstalledPacks
        packs={state.packs}
        busy={state.busy}
        dryRunArgs={state.dryRunArgs}
        onDryRunArgsChange={state.setDryRunArgs}
        onDryRun={(p) => void state.handleDryRun(p)}
        onRemove={(name) => void state.handleRemove(name)}
      />

      {state.dryRunOutput && (
        <pre className="max-h-60 overflow-auto rounded-lg border border-border bg-muted/50 p-3 font-mono text-[11px] whitespace-pre-wrap">
          {state.dryRunOutput}
        </pre>
      )}
    </section>
  )
}
