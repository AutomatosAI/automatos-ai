'use client'

/** PRD-316 §4.2 — removing an approval key asks first, and says what is left to do outside Automatos. */
import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/settings/parts/chips'
import { CANCEL } from '@/components/settings/parts/parts-copy'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useRemoveApproverKey } from '@/hooks/use-changes'
import type { ApproverKey } from '@/lib/api/changes'

import { REMOVE_EFFECT, REMOVE_FAILED, REMOVE_KEY, removeTitle } from './approval-keys-copy'

export function RemoveApprovalKeyDialog({ target, onClose }: { readonly target: ApproverKey; readonly onClose: () => void }) {
  const remove = useRemoveApproverKey()
  const save = useInstantSave()
  const confirm = async () => {
    if (await save.run(async () => { await remove.mutateAsync(target.id) }, REMOVE_FAILED)) onClose()
  }
  return (
    <Dialog open onOpenChange={(open) => { if (!open) onClose() }}>
      <DialogContent className="sm:max-w-sm">
        <DialogHeader>
          <DialogTitle>{removeTitle(target.name)}</DialogTitle>
          <DialogDescription>{REMOVE_EFFECT}</DialogDescription>
        </DialogHeader>
        <RefusedLine save={save} />
        <DialogFooter className="gap-2">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onClose}>{CANCEL}</Button>
          <Button type="button" variant="destructive" className={PART_BUTTON} disabled={save.phase === 'saving'} onClick={() => void confirm()}>
            {REMOVE_KEY}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
