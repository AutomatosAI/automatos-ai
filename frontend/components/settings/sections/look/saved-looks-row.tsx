'use client'

/**
 * PRD-301 §4.8 (US-304) — *Your saved looks* in You › Look, after the presets: each look the person saved, in small,
 * with Apply, Rename and Delete.
 *
 * - **Apply** puts the saved look in the draft (it becomes the person's fields, diffed against the workspace look
 *   like any edit, stored by Save). A group the workspace locked stays the workspace's, and a note says which.
 * - **Rename** and **Delete** change the saved list at once (PUT mine with the new list, the person's fields as the
 *   server has them); Delete asks first. Neither touches the draft.
 *
 * A reader sees the looks and changes none. Closed, the card says how many there are.
 */
import { useEffect, useState } from 'react'

import { DESTRUCTIVE_OUTLINE_BUTTON, OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import {
  AlertDialog, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import type { SavedStudioLook } from '@/lib/studio-look/contract'
import { applyLook, lockedGroups } from '@/lib/studio-look/draft'
import { renamedSavedLook, withoutSavedLook } from '@/lib/studio-look/saved-looks'
import {
  APPLY, CANCEL, DELETE, DELETE_LINE, GROUP_TITLES, RENAME, RENAME_CONFIRM, RENAME_TITLE, SAVED_EMPTY, SAVED_LINE,
  SAVED_LOOK_NOT_CHANGED, SAVED_TITLE, applyLabel, deleteLabel, deleteTitle, lockedNotApplied, renameLabel, renameLine,
  savedCount,
} from './copy'
import { useLookEditor } from './look-editor'
import { NameDialog } from './name-dialog'
import { Sample } from './presets-row'
import { useSaveSavedLooks } from './use-saved-looks'

/** The card's id among the editor's cards. */
export const SAVED_LOOKS_CARD = 'saved'

/** The saved look a dialog is open for, and which dialog. */
interface Pending {
  readonly kind: 'rename' | 'delete'
  readonly saved: SavedStudioLook
}

interface SavedLookItemProps {
  readonly saved: SavedStudioLook
  readonly readOnly: boolean
  readonly onApply: () => void
  readonly onOpen: (kind: Pending['kind']) => void
}

function SavedLookItem({ saved, readOnly, onApply, onOpen }: SavedLookItemProps) {
  const { state } = useLookEditor()
  return (
    <li className="flex w-[200px] shrink-0 flex-col gap-2 rounded-lg border border-border bg-card p-3" data-testid="saved-look">
      <Sample look={saved.look} fonts={state.fonts} />
      <span className="break-words text-[13.5px] font-semibold leading-snug text-foreground">{saved.name}</span>
      {!readOnly && (
        <span className="flex flex-wrap gap-1.5">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} aria-label={applyLabel(saved.name)} onClick={onApply}>
            {APPLY}
          </Button>
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} aria-label={renameLabel(saved.name)} onClick={() => onOpen('rename')}>
            {RENAME}
          </Button>
          <Button
            type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON} aria-label={deleteLabel(saved.name)}
            onClick={() => onOpen('delete')}
          >
            {DELETE}
          </Button>
        </span>
      )}
    </li>
  )
}

function DeleteDialog({ pending, onClose }: { readonly pending: Pending | null; readonly onClose: () => void }) {
  const { state } = useLookEditor()
  const saveSaved = useSaveSavedLooks()
  const action = useInstantSave()
  const target = pending?.kind === 'delete' ? pending.saved : null
  const targetId = target?.id ?? null
  const { reset } = action
  useEffect(() => {
    if (targetId !== null) reset()
  }, [targetId, reset])
  const confirm = async () => {
    if (target === null) return
    if (await action.run(() => saveSaved(withoutSavedLook(state.mine.saved, target.id)), SAVED_LOOK_NOT_CHANGED)) onClose()
  }
  return (
    <AlertDialog open={target !== null} onOpenChange={(next) => { if (!next) onClose() }}>
      <AlertDialogContent data-testid="saved-look-delete-dialog">
        <AlertDialogHeader>
          <AlertDialogTitle className="text-[19px] font-medium leading-tight">{deleteTitle(target?.name ?? '')}</AlertDialogTitle>
          <AlertDialogDescription className="text-sm text-foreground">{DELETE_LINE}</AlertDialogDescription>
        </AlertDialogHeader>
        {action.refused && <p role="alert" className="m-0 text-[12.5px] text-destructive">{action.refused}</p>}
        <AlertDialogFooter className="gap-2">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onClose}>{CANCEL}</Button>
          <Button
            type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON} disabled={action.phase === 'saving'}
            onClick={() => { void confirm() }}
          >
            {DELETE}
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}

function RenameDialog({ pending, onClose }: { readonly pending: Pending | null; readonly onClose: () => void }) {
  const { state } = useLookEditor()
  const saveSaved = useSaveSavedLooks()
  const target = pending?.kind === 'rename' ? pending.saved : null
  return (
    <NameDialog
      open={target !== null} title={RENAME_TITLE} line={renameLine(target?.name ?? '')} confirmLabel={RENAME_CONFIRM}
      startName={target?.name ?? ''} testId="saved-look-rename-dialog" onClose={onClose}
      onConfirm={(name) => (target === null ? Promise.resolve() : saveSaved(renamedSavedLook(state.mine.saved, target.id, name)))}
    />
  )
}

export function SavedLooksRow({ opening }: { readonly opening: CardOpening }) {
  const editor = useLookEditor()
  const [pending, setPending] = useState<Pending | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const { saved } = editor.state.mine
  const apply = (look: SavedStudioLook['look']) => {
    const locked = lockedGroups(editor.draft)
    editor.update((now) => applyLook(now, look))
    setNote(locked.length === 0 ? null : lockedNotApplied(locked.map((group) => GROUP_TITLES[group])))
  }
  const close = () => setPending(null)
  return (
    <SettingsCard title={SAVED_TITLE} description={SAVED_LINE} summary={savedCount(saved.length)} testId="look-saved" {...opening}>
      {saved.length === 0 && <p className="m-0 py-3 text-[13px] text-muted-foreground" data-testid="saved-looks-empty">{SAVED_EMPTY}</p>}
      {saved.length > 0 && (
        <ul className="m-0 flex list-none gap-3 overflow-x-auto p-0 py-3" aria-label={SAVED_TITLE}>
          {saved.map((each) => (
            <SavedLookItem
              key={each.id} saved={each} readOnly={editor.readOnly}
              onApply={() => apply(each.look)} onOpen={(kind) => setPending({ kind, saved: each })}
            />
          ))}
        </ul>
      )}
      {note && <p role="status" className="m-0 pb-3 text-[12.5px] text-muted-foreground" data-testid="saved-look-locked-note">{note}</p>}
      <RenameDialog pending={pending} onClose={close} />
      <DeleteDialog pending={pending} onClose={close} />
    </SettingsCard>
  )
}
