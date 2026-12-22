'use client'

/**
 * PlaybookActions: the buttons for one Playbook in the Studio library, the
 * same five the Classic library's card carries (Details, the latest run, Edit,
 * Delete, Run). Used by the card's footer and by the list view's row.
 */

import type { MouseEvent, ReactNode } from 'react'
import { ExternalLink, Pencil, Trash2 } from 'lucide-react'

import type { PlaybookLike } from './playbook-card'

/** What each button does with its Playbook. */
export interface PlaybookActionHandlers {
  onDetails: (playbook: PlaybookLike) => void
  onLatestRun: (playbook: PlaybookLike) => void
  onEdit: (playbook: PlaybookLike) => void
  onDelete: (playbook: PlaybookLike) => void
  onRun: (playbook: PlaybookLike) => void
}

interface PlaybookActionsProps {
  playbook: PlaybookLike
  handlers: PlaybookActionHandlers
}

const ICON_SIZE = { width: 13, height: 13 }

/** How many times a Playbook has run, by whichever count the API sent. */
export function runCountOf(playbook: PlaybookLike): number {
  return playbook.use_count ?? playbook.execution_count ?? 0
}

/** A click handler that acts on the Playbook and stops there, never reaching the card or the row. */
function pressFor(playbook: PlaybookLike, handler: (playbook: PlaybookLike) => void) {
  return (event: MouseEvent<HTMLButtonElement>) => {
    event.stopPropagation()
    handler(playbook)
  }
}

interface IconActionProps {
  label: string
  title: string
  danger?: boolean
  onClick: (event: MouseEvent<HTMLButtonElement>) => void
  children: ReactNode
}

/** One square icon button, named for the Playbook it acts on. */
function IconAction({ label, title, danger = false, onClick, children }: IconActionProps) {
  return (
    <button
      type="button"
      className={`pb-act-icon${danger ? ' pb-act-icon--danger' : ''}`}
      title={title}
      aria-label={label}
      onClick={onClick}
    >
      {children}
    </button>
  )
}

/**
 * The action buttons for one Playbook. The latest-run button shows only once
 * it has run; Edit and Delete never show for a system Playbook.
 */
export function PlaybookActions({ playbook, handlers }: PlaybookActionsProps) {
  const name = playbook.name || 'Untitled playbook'
  const press = (handler: (p: PlaybookLike) => void) => pressFor(playbook, handler)

  return (
    <div className="pb-actions">
      <button
        type="button"
        className="pb-act-text"
        title="Details"
        aria-label={`Details of ${name}`}
        onClick={press(handlers.onDetails)}
      >
        Details
      </button>
      <div className="pb-act-end">
        {runCountOf(playbook) > 0 && (
          <IconAction label={`Latest run of ${name}`} title="View latest run" onClick={press(handlers.onLatestRun)}>
            <ExternalLink style={ICON_SIZE} />
          </IconAction>
        )}
        {!playbook.is_system && (
          <>
            <IconAction label={`Edit ${name}`} title="Edit" onClick={press(handlers.onEdit)}>
              <Pencil style={ICON_SIZE} />
            </IconAction>
            <IconAction label={`Delete ${name}`} title="Delete" danger onClick={press(handlers.onDelete)}>
              <Trash2 style={ICON_SIZE} />
            </IconAction>
          </>
        )}
        <button
          type="button"
          className="l-btn l-btn--p pb-act-run"
          title="Run"
          aria-label={`Run ${name}`}
          onClick={press(handlers.onRun)}
        >
          Run
        </button>
      </div>
    </div>
  )
}
