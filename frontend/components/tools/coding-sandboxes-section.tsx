'use client'

/**
 * PRD-296 Wave 4 — Coding sandboxes on `/tools` (`#coding-sandboxes`): whether this install can run them, the
 * workspace's sessions with their Destroy, which asks first, and the recent branch checks. Hidden when the route is
 * not there or the person may not use it.
 *
 * PRD-315 4.3: a folding card. Closed, it says how many are running.
 */
import { RefreshCw } from 'lucide-react'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { AuditTrail, DestroyQuestion, SessionsTable, StatusTile, formatTtl } from './coding-sandboxes-parts'
import { SANDBOXES_LINE, SANDBOXES_TITLE, sandboxesSummary } from './developer-copy'
import { BlockBody, LoadFailedBlock, StatusLine } from './developer-parts'
import { sandboxesReady } from './sandbox-types'
import type { SandboxStatusView } from './sandbox-types'
import type { CodingSandboxesState } from './use-coding-sandboxes'
import { DEVELOPER_BLOCKS } from './developer-block-ids'

interface CodingSandboxesSectionProps {
  readonly state: CodingSandboxesState
  readonly opening: CardOpening
}

function ReadinessTiles({ status }: { readonly status: SandboxStatusView }) {
  const ready = sandboxesReady(status)
  const driverLabel = status.registered_drivers.join(', ') || status.default_driver || 'None registered'
  const imagesLabel = status.allowed_images.length > 0 ? status.allowed_images.join(', ') : 'Enforced by the runner'
  const policyDetail =
    status.policy_plane_mode === 'on' ? 'Enforcing all tool approvals' : 'Sandbox tools always ask for approval'
  return (
    <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
      <StatusTile label="Sandbox Runtime" value={ready ? driverLabel : 'Not ready'} ok={ready} detail={`Edition: ${status.edition}`} />
      <StatusTile label="Policy Plane" value={status.policy_plane_mode.toUpperCase()} ok detail={policyDetail} />
      <StatusTile
        label="Git Branch-Guard Proxy"
        value={status.git_proxy_configured ? 'Configured' : 'Not configured'}
        ok={status.git_proxy_configured}
        detail="Protected branches blocked (403)"
      />
      <StatusTile
        label="Quotas & Images"
        value={`Max ${status.max_concurrent_per_workspace} · TTL ${formatTtl(status.max_ttl_seconds)}`}
        ok
        detail={imagesLabel}
      />
    </div>
  )
}

function ListControls({ state }: Pick<CodingSandboxesSectionProps, 'state'>) {
  return (
    <div className="flex flex-wrap items-center justify-end gap-2">
      <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
        <input
          type="checkbox"
          checked={state.includeInactive}
          onChange={(e) => state.setIncludeInactive(e.target.checked)}
          className="rounded border-border"
        />
        Show ended
      </label>
      <button
        type="button"
        onClick={() => void state.refresh()}
        disabled={state.loading}
        className="inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1.5 text-xs font-medium hover:bg-muted disabled:opacity-50"
      >
        <RefreshCw className={`h-3.5 w-3.5 ${state.loading ? 'animate-spin' : ''}`} />
        Refresh
      </button>
    </div>
  )
}

export function CodingSandboxesSection({ state, opening }: CodingSandboxesSectionProps) {
  const { status, includeInactive, loadError } = state
  if (!status && !loadError) return null
  const summary = status ? sandboxesSummary(status, sandboxesReady(status)) : 'Could not be loaded'
  return (
    <SettingsCard
      id={DEVELOPER_BLOCKS.sandboxes} testId="coding-sandboxes-section" title={SANDBOXES_TITLE} description={SANDBOXES_LINE}
      summary={summary} {...opening}
    >
      <BlockBody>
        {!status ? (
          <LoadFailedBlock onRetry={() => void state.refresh()} message={loadError ?? undefined} testId="coding-sandboxes-load-error" />
        ) : (
          <>
            <ListControls state={state} />
            <StatusLine message={state.notice} />
            <ReadinessTiles status={status} />
            <div className="space-y-2">
              <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                {includeInactive ? `Recent Sessions (${status.sessions.length})` : `Active Sandboxes (${status.sessions.length})`}
              </h3>
              <SessionsTable sessions={status.sessions} onAskDestroy={state.setConfirmingId} />
            </div>
            <DestroyQuestion
              session={status.sessions.find((session) => session.session_id === state.confirmingId)}
              onClose={() => state.setConfirmingId(null)}
              onDestroy={state.handleDestroy}
            />
            <AuditTrail audits={status.recent_audits} />
          </>
        )}
      </BlockBody>
    </SettingsCard>
  )
}
