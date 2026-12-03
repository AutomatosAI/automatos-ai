'use client'

/**
 * PRD-288 Wave 1 (US-106) — one module: its name, version, publisher and description, a badge for its
 * state, "Not reviewed" for a package no signing key verified, why it is allowed (PRD-290 §5.1), the
 * reason of each state that is false, and the one action its state offers (§4.5), for a workspace manager
 * only; for them also each copy of the module's agents and Playbooks with a newer default (PRD-290 US-103,
 * `NewerDefaults`). The classes are the
 * installed themes row's (themes/installed-row.tsx).
 */
import { Badge } from '@/components/ui/badge'
import {
  CORE_VERSION_UNKNOWN,
  NOT_REVIEWED,
  READ_ONLY_WORKS,
  SCOPES_CHANGED,
  STATE_BADGE_VARIANTS,
  STATE_LABELS,
  allowedBasisSentence,
  falseReasons,
  installRequestedSentence,
  scopesChanged,
} from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

import { ModuleAction } from './module-action'
import { ModuleData, keepsRecords } from './module-data'
import { NewerDefaults } from './newer-defaults'

function RowBadges({ row }: { row: ModuleRow }) {
  return (
    <div className="flex flex-wrap gap-1.5">
      <Badge variant={STATE_BADGE_VARIANTS[row.state]} data-testid="module-state">
        {STATE_LABELS[row.state]}
      </Badge>
      {!row.reviewed && <Badge variant="secondary">{NOT_REVIEWED}</Badge>}
    </div>
  )
}

/** The sentences under the badges: why it is allowed, each false state's reason, then what the row's state adds. */
function RowNotes({ row }: { row: ModuleRow }) {
  const allowedBy = allowedBasisSentence(row)
  return (
    <>
      {allowedBy && (
        <p className="text-xs text-muted-foreground" data-testid="module-allowed-basis">
          {allowedBy}
        </p>
      )}
      {falseReasons(row).map((reason, index) => (
        <p key={index} className="text-xs text-muted-foreground" data-testid="module-reason">
          {reason}
        </p>
      ))}
      {row.state === 'read_only' && <p className="text-xs text-muted-foreground">{READ_ONLY_WORKS}</p>}
      {row.install_request && (
        <p className="text-xs text-muted-foreground" data-testid="module-install-request">
          {installRequestedSentence(row.install_request)}
        </p>
      )}
      {scopesChanged(row) && (
        <p className="text-xs text-destructive" data-testid="module-scopes-changed">
          {SCOPES_CHANGED}
        </p>
      )}
      {!row.core_version.known && <p className="text-xs text-muted-foreground">{CORE_VERSION_UNKNOWN}</p>}
    </>
  )
}

interface ModuleRowItemProps {
  readonly row: ModuleRow
  readonly canManage: boolean
  readonly onKeyMinted: (secret: string) => void
}

export function ModuleRowItem({ row, canManage, onKeyMinted }: ModuleRowItemProps) {
  return (
    <li className="space-y-3 rounded-xl border border-border/50 px-4 py-3" data-testid={`module-${row.id}`}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 space-y-1">
          <p className="font-medium text-foreground">
            {row.name} <span className="text-xs text-muted-foreground">{row.version}</span>
          </p>
          <p className="truncate text-xs text-muted-foreground">{row.publisher}</p>
          <p className="text-sm text-muted-foreground">{row.description}</p>
          <RowBadges row={row} />
          <RowNotes row={row} />
        </div>
        {canManage && <ModuleAction row={row} onKeyMinted={onKeyMinted} />}
      </div>
      {canManage && keepsRecords(row) && <ModuleData row={row} />}
      {canManage && <NewerDefaults row={row} />}
    </li>
  )
}
