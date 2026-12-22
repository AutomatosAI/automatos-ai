'use client'

/** PRD-316 §4.2 — add an approval key: name it, make it, use it once, then the lines the Executor needs. */
import { useId, useState } from 'react'

import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/settings/parts/chips'
import { CANCEL } from '@/components/settings/parts/parts-copy'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { CopyLine } from '@/components/settings/sections/session-mode/copy-line'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import type { ApproverKeys } from '@/lib/api/changes'

import {
  ADDED_LINE, ADDED_TITLE, ADD_KEY, CONFIRM_IT, CONFIRM_LINE, DONE, LINES_LABEL, MAKE_IT, MAKE_LINE, NAME_HINT, NAME_LABEL,
  NAME_MAX, configLines,
} from './approval-keys-copy'
import { useNewApprovalKey } from './use-new-approval-key'

interface AddApprovalKeyDialogProps {
  readonly mine: ApproverKeys
  readonly readAt: number
  readonly onClose: () => void
}

export function AddApprovalKeyDialog({ mine, readAt, onClose }: AddApprovalKeyDialogProps) {
  const { made, added, save, make, confirm } = useNewApprovalKey(mine, readAt)
  const [name, setName] = useState('')
  const field = useId()
  const next = () => void (made === null ? make(name) : confirm())
  const line = made === null ? MAKE_LINE : CONFIRM_LINE
  return (
    <Dialog open onOpenChange={(open) => { if (!open) onClose() }}>
      <DialogContent size="md">
        <DialogHeader>
          <DialogTitle>{added ? ADDED_TITLE : ADD_KEY}</DialogTitle>
          <DialogDescription>{added ? ADDED_LINE : line}</DialogDescription>
        </DialogHeader>
        {added && <CopyLine value={configLines(added, mine.site)} label={LINES_LABEL} />}
        {!added && made === null && (
          <div className="space-y-1.5">
            <Label htmlFor={field}>{NAME_LABEL}</Label>
            <Input id={field} value={name} maxLength={NAME_MAX} autoComplete="off" aria-describedby={`${field}-hint`} onChange={(event) => setName(event.target.value)} />
            <p id={`${field}-hint`} className="m-0 text-xs text-muted-foreground">{NAME_HINT}</p>
          </div>
        )}
        <RefusedLine save={save} />
        <DialogFooter className="gap-2">
          {added ? <Button type="button" className={PART_BUTTON} onClick={onClose}>{DONE}</Button> : (
            <>
              <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onClose}>{CANCEL}</Button>
              <Button type="button" className={PART_BUTTON} disabled={save.phase === 'saving'} onClick={next}>
                {made === null ? MAKE_IT : CONFIRM_IT}
              </Button>
            </>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
