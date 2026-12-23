'use client'

/**
 * PRD-293 US-407 — Disconnect (a channel on a served platform) or Remove (one on a platform no longer served)
 * asks once, then sends today's request, `DELETE /api/channels/{id}`, as an action made at once. On success the
 * box closes and the list is read again; a refusal keeps the box open and says why. When something is left to do
 * on the platform (PRD-314: Slack did not confirm the disconnect), the server's words stay up until dismissed.
 */
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import {
  Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle,
} from '@/components/ui/dialog'
import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/settings/parts/chips'
import { CANCEL } from '@/components/settings/parts/parts-copy'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'

import { DISCONNECT, DISCONNECT_BODY, REMOVE, REMOVE_BODY, disconnectTitle, removeTitle } from './copy'
import type { ChannelActions } from './use-channels'

export interface RemoveChannelDialogProps {
  readonly open: boolean
  readonly channelId: string
  readonly name: string
  /** The channel's platform is still served: "Disconnect"; else "Remove". */
  readonly served: boolean
  readonly actions: ChannelActions
  readonly onClose: () => void
  /** After the channel is gone. */
  readonly onRemoved?: () => void
}

export function RemoveChannelDialog({ open, channelId, name, served, actions, onClose, onRemoved }: RemoveChannelDialogProps) {
  const save = useInstantSave()
  const close = () => {
    save.reset()
    onClose()
  }
  const confirm = async () => {
    const removed = await save.run(async () => {
      const answer = await actions.remove.mutateAsync(channelId)
      if (answer?.notice) toast.warning(answer.notice, { duration: Infinity, closeButton: true })
    })
    if (!removed) return
    close()
    onRemoved?.()
  }
  const word = served ? DISCONNECT : REMOVE
  return (
    <Dialog open={open} onOpenChange={(next) => { if (!next) close() }}>
      <DialogContent className="sm:max-w-sm" data-testid="remove-channel-dialog">
        <DialogHeader>
          <DialogTitle>{served ? disconnectTitle(name) : removeTitle(name)}</DialogTitle>
          <DialogDescription>{served ? DISCONNECT_BODY : REMOVE_BODY}</DialogDescription>
        </DialogHeader>
        <RefusedLine save={save} />
        <DialogFooter className="gap-2">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={close}>{CANCEL}</Button>
          <Button type="button" variant="destructive" className={PART_BUTTON} disabled={save.phase === 'saving'} onClick={() => { void confirm() }}>
            {word}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
