'use client'

/**
 * PRD-288 §4.5, PRD-290 §5.1 — what a module's state means in this workspace, one sentence a line: why it is
 * allowed, the reason of the first state that is false, what still works while it is read-only, an open install
 * request, a key whose access changed in a newer version, and a version need that could not be checked.
 */
import {
  CORE_VERSION_UNKNOWN,
  READ_ONLY_WORKS,
  SCOPES_CHANGED,
  allowedBasisSentence,
  falseReasons,
  installRequestedSentence,
  packsWaitingCredentialSentence,
  scopesChanged,
} from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

import { NOTHING_TO_ADD } from './copy'

interface Note {
  readonly text: string
  readonly testId?: string
  readonly warning?: boolean
}

/** The notes of a module's state, in the order a person reads them. */
function notesOf(row: ModuleRow): readonly Note[] {
  const allowedBy = allowedBasisSentence(row)
  const waitingPacks = packsWaitingCredentialSentence(row.packs_waiting_credential)
  return [
    ...(allowedBy ? [{ text: allowedBy, testId: 'module-allowed-basis' }] : []),
    ...falseReasons(row).map((reason) => ({ text: reason, testId: 'module-reason' })),
    ...(row.state === 'read_only' ? [{ text: READ_ONLY_WORKS }] : []),
    ...(waitingPacks ? [{ text: waitingPacks, testId: 'module-packs-waiting-credential', warning: true }] : []),
    ...(row.install_request
      ? [{ text: installRequestedSentence(row.install_request), testId: 'module-install-request' }]
      : []),
    ...(scopesChanged(row) ? [{ text: SCOPES_CHANGED, testId: 'module-scopes-changed', warning: true }] : []),
    ...(row.core_version.known ? [] : [{ text: CORE_VERSION_UNKNOWN }]),
  ]
}

export function ModuleNotes({ row }: { readonly row: ModuleRow }) {
  const notes = notesOf(row)
  if (notes.length === 0) {
    return <p className="m-0 py-4 text-[13px] text-muted-foreground">{NOTHING_TO_ADD}</p>
  }
  return (
    <ul className="m-0 flex list-none flex-col gap-2 p-0 py-4">
      {notes.map((note) => (
        <li
          key={note.text}
          data-testid={note.testId}
          className={note.warning ? 'text-[13px] font-medium text-destructive' : 'text-[13px] text-foreground'}
        >
          {note.text}
        </li>
      ))}
    </ul>
  )
}
