'use client'

/**
 * PRD-293 US-407, D17 / PRD-309 D4 — Delete asks once, with a box to tick, and says what uses the credential.
 * If the server returns `409 Conflict` with `{ detail: { message, used_by } }`, the dialog surfaces the exact
 * references and message, and confirming again sends `DELETE /api/credentials/{id}?force=true`. Both go through
 * step-up (`useCredentialRequests`).
 */
import { useState } from 'react'

import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { Button } from '@/components/ui/button'
import { DESTRUCTIVE_OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import { ConfirmWithTick, type ConfirmWords } from '@/components/settings/parts/confirm-with-tick'
import { DangerAction } from '@/components/settings/parts/danger-action'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import type { ApiHttpError } from '@/lib/api-client'
import type { CredentialUse } from '@/lib/api/credentials'

import {
  DELETE, DELETE_CHANGES, DELETE_CONFIRM, DELETE_INTRO, DELETE_LINE, DELETE_NOTE, DELETE_TICK, DELETE_TITLE,
  deleteTitle, usedByChange,
} from './copy'
import type { CredentialRow } from './credential-model'
import { useCredentialRequests } from '@/components/shared/credentials/use-credential-requests'
import { useRefreshCredentials } from './use-credentials'

interface DeleteConflict {
  readonly message: string
  readonly usedBy: readonly CredentialUse[]
}

function parseDeleteConflict(error: unknown): DeleteConflict | null {
  if (!(error instanceof Error)) return null
  const { status, body } = error as ApiHttpError
  if (status !== 409 || !body || typeof body !== 'object') return null
  const detail = (body as Record<string, unknown>).detail
  if (!detail || typeof detail !== 'object') return null
  const rec = detail as Record<string, unknown>
  const message = typeof rec.message === 'string' && rec.message.trim()
    ? rec.message.trim()
    : 'This credential is still in use. Confirm again to detach active references and delete it.'
  const usedBy = Array.isArray(rec.used_by) ? (rec.used_by as CredentialUse[]) : []
  return { message, usedBy }
}

const DATABASE_CASCADE_CHANGE =
  'Permanently deletes the database source and its metrics, dimensions, saved query templates, training examples, benchmark results and query history.'
const TELEMETRY_DETACH_CHANGE =
  'Detaches the telemetry datasource and blanks only the dashboard tiles that use it.'
const SSH_ADVISORY_CHANGE =
  'Agents may use this credential with the SSH tool, which will stop working.'

export function deleteWordsOf(
  row: Pick<CredentialRow, 'name' | 'used_by'>,
  conflict?: DeleteConflict | null,
): ConfirmWords {
  const resolvedUses = conflict?.usedBy.length ? conflict.usedBy : (row.used_by ?? [])
  const hasSshAdvisory = resolvedUses.some((use) => use.kind === 'ssh_tool')
  const uses = resolvedUses.filter((use) => use.kind !== 'ssh_tool').map((use) => use.name)
  const hasDatabase = resolvedUses.some((use) => use.kind === 'database_knowledge')
  const hasTelemetry = resolvedUses.some((use) => use.kind === 'telemetry_datasource')
  const changes: string[] = []
  if (uses.length > 0) changes.push(usedByChange(uses))
  if (hasSshAdvisory) changes.push(SSH_ADVISORY_CHANGE)
  if (hasDatabase) changes.push(DATABASE_CASCADE_CHANGE)
  if (hasTelemetry) changes.push(TELEMETRY_DETACH_CHANGE)
  changes.push(...DELETE_CHANGES)
  return {
    title: deleteTitle(row.name),
    intro: DELETE_INTRO,
    changes,
    note: DELETE_NOTE,
    tickLabel: DELETE_TICK,
    confirmLabel: conflict ? 'Detach and delete' : DELETE_CONFIRM,
  }
}

function useDeleteRequest(
  id: number,
  conflict: DeleteConflict | null,
  setConflict: (next: DeleteConflict | null) => void,
  onDeleted?: () => void,
) {
  const refresh = useRefreshCredentials()
  const { remove } = useCredentialRequests()
  return async () => {
    try {
      if (conflict) {
        await remove(id, { force: true })
      } else {
        await remove(id)
      }
      setConflict(null)
      await refresh()
      onDeleted?.()
    } catch (err) {
      const parsed = parseDeleteConflict(err)
      if (parsed) {
        setConflict(parsed)
        throw new DraftRefusal(parsed.message)
      }
      throw err
    }
  }
}

/** The list row's Delete. */
export function DeleteButton({ row }: { readonly row: CredentialRow }) {
  const [open, setOpen] = useState(false)
  const [conflict, setConflict] = useState<DeleteConflict | null>(null)
  const save = useInstantSave()
  const remove = useDeleteRequest(row.id, conflict, setConflict)
  const confirmed = async () => {
    if (await save.run(remove)) setOpen(false)
  }
  return (
    <>
      <Button
        type="button"
        variant="outline"
        className={DESTRUCTIVE_OUTLINE_BUTTON}
        onClick={() => { save.reset(); setConflict(null); setOpen(true) }}
        aria-label={`${DELETE} ${row.name}`}
      >
        {DELETE}
      </Button>
      <ConfirmWithTick
        open={open}
        words={deleteWordsOf(row, conflict)}
        busy={save.phase === 'saving'}
        refused={save.refused}
        onConfirm={() => { void confirmed() }}
        onCancel={() => { setConflict(null); setOpen(false) }}
      />
    </>
  )
}

/** The opened credential's danger block; `onDeleted` takes the person back to the list. */
export function DeleteDanger({ row, onDeleted }: { readonly row: CredentialRow; readonly onDeleted: () => void }) {
  const [conflict, setConflict] = useState<DeleteConflict | null>(null)
  const remove = useDeleteRequest(row.id, conflict, setConflict, onDeleted)
  return (
    <DangerAction
      title={DELETE_TITLE}
      description={DELETE_LINE}
      actionLabel={DELETE}
      confirm={deleteWordsOf(row, conflict)}
      onConfirm={remove}
      onOpen={() => setConflict(null)}
      testId="credential-delete"
    />
  )
}
