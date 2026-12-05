'use client'

/**
 * PRD-293 US-407, D17 — Delete asks once, with a box to tick, and says what uses the credential where the read
 * says. It is a button on a list row, and a `DangerAction` at the foot of an opened credential's side column.
 * Both send today's `DELETE /api/credentials/{id}` and read the list again.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { DESTRUCTIVE_OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { ConfirmWithTick, type ConfirmWords } from '@/components/settings/parts/confirm-with-tick'
import { DangerAction } from '@/components/settings/parts/danger-action'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { deleteCredential } from '@/lib/api/credentials'

import {
  DELETE, DELETE_CHANGES, DELETE_CONFIRM, DELETE_INTRO, DELETE_LINE, DELETE_NOTE, DELETE_TICK, DELETE_TITLE,
  deleteTitle, usedByChange,
} from './copy'
import type { CredentialRow } from './credential-model'
import { useRefreshCredentials } from './use-credentials'

export function deleteWordsOf(row: Pick<CredentialRow, 'name' | 'used_by'>): ConfirmWords {
  const uses = (row.used_by ?? []).map((use) => use.name)
  return {
    title: deleteTitle(row.name),
    intro: DELETE_INTRO,
    changes: uses.length > 0 ? [usedByChange(uses), ...DELETE_CHANGES] : DELETE_CHANGES,
    note: DELETE_NOTE,
    tickLabel: DELETE_TICK,
    confirmLabel: DELETE_CONFIRM,
  }
}

function useDeleteRequest(id: number, onDeleted?: () => void) {
  const refresh = useRefreshCredentials()
  return async () => {
    await deleteCredential(id)
    await refresh()
    onDeleted?.()
  }
}

/** The list row's Delete. */
export function DeleteButton({ row }: { readonly row: CredentialRow }) {
  const [open, setOpen] = useState(false)
  const save = useInstantSave()
  const remove = useDeleteRequest(row.id)
  const confirmed = async () => {
    if (await save.run(remove)) setOpen(false)
  }
  return (
    <>
      <Button type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON} onClick={() => { save.reset(); setOpen(true) }} aria-label={`${DELETE} ${row.name}`}>
        {DELETE}
      </Button>
      <ConfirmWithTick
        open={open} words={deleteWordsOf(row)} busy={save.phase === 'saving'} refused={save.refused}
        onConfirm={() => { void confirmed() }} onCancel={() => setOpen(false)}
      />
    </>
  )
}

/** The opened credential's danger block; `onDeleted` takes the person back to the list. */
export function DeleteDanger({ row, onDeleted }: { readonly row: CredentialRow; readonly onDeleted: () => void }) {
  const remove = useDeleteRequest(row.id, onDeleted)
  return (
    <DangerAction
      title={DELETE_TITLE} description={DELETE_LINE} actionLabel={DELETE}
      confirm={deleteWordsOf(row)} onConfirm={remove} testId="credential-delete"
    />
  )
}
