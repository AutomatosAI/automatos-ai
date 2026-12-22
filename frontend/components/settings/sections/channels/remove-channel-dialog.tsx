'use client'

/**
 * PRD-293 US-407 — Disconnect (a channel on a served platform) or Remove (one on a platform no longer served)
 * asks once, then sends today's request, `DELETE /api/channels/{id}`, as an action made at once. On success the
 * box closes and the list is read again; a refusal keeps the box open and says why. When something is left to do
 * on the platform (PRD-314: Slack did not confirm the disconnect), the server's words stay up until dismissed.
 */
import { toast } from 'sonner'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { NOT_SAVED_FALLBACK } from '@/components/settings/parts/parts-copy'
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
    if (!removed) throw new Error(NOT_SAVED_FALLBACK)
    onRemoved?.()
  }
  return (
    <DeleteConfirmation
      open={open} onOpenChange={(next) => { if (!next) close() }} title={served ? disconnectTitle(name) : removeTitle(name)}
      description={served ? DISCONNECT_BODY : REMOVE_BODY} confirmLabel={served ? DISCONNECT : REMOVE}
      testId="remove-channel-dialog" onConfirm={confirm}
    >
      <RefusedLine save={save} />
    </DeleteConfirmation>
  )
}
