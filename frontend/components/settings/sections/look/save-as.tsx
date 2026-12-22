'use client'

/**
 * PRD-301 §4.8 (US-304) — *Save as…* in the head of You › Look: names the look as the person sees it now (the
 * draft, every group, the workspace's where it locked one) and adds it to their saved looks, stored at once. Their
 * look itself, saved or not, does not change. With MAX_SAVED_LOOKS saved, the dialog says the list is full.
 */
import { useState } from 'react'

import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { Button } from '@/components/ui/button'
import { MAX_SAVED_LOOKS, isFull, withSavedLook } from '@/lib/studio-look/saved-looks'
import { SAVE_AS, SAVE_AS_CONFIRM, SAVE_AS_LINE, SAVE_AS_TITLE, savedFull } from './copy'
import { useLookEditor } from './look-editor'
import { NameDialog } from './name-dialog'
import { useSaveSavedLooks } from './use-saved-looks'

export function SaveAsButton() {
  const editor = useLookEditor()
  const saveSaved = useSaveSavedLooks()
  const [open, setOpen] = useState(false)
  const { saved } = editor.state.mine
  return (
    <>
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} data-testid="look-save-as" onClick={() => setOpen(true)}>
        {SAVE_AS}
      </Button>
      <NameDialog
        open={open} title={SAVE_AS_TITLE} line={SAVE_AS_LINE} confirmLabel={SAVE_AS_CONFIRM} testId="look-save-as-dialog"
        blocked={isFull(saved) ? savedFull(MAX_SAVED_LOOKS) : null}
        onConfirm={(name) => saveSaved(withSavedLook(saved, name, editor.draft.look))}
        onClose={() => setOpen(false)}
      />
    </>
  )
}
