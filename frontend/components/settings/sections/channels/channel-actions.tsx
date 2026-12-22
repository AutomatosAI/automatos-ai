'use client'

/**
 * PRD-293 US-407 — a stored channel's actions, for a workspace manager only: Test (`POST /api/channels/{id}/test`,
 * which re-checks the connection) on a served platform, and Disconnect, or Remove for a platform no longer
 * served, which ask first. An editor or a viewer is never given this part.
 */
import { useState } from 'react'
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { DESTRUCTIVE_OUTLINE_BUTTON, OUTLINE_BUTTON } from '@/components/settings/parts/chips'

import { AddToSlack } from './add-to-slack'
import { testChannel } from './channel-commands'
import { DISCONNECT, REMOVE, TEST } from './copy'
import { RemoveChannelDialog } from './remove-channel-dialog'
import { useChannelActions } from './use-channels'

export interface ChannelActionsProps {
  readonly channelId: string
  readonly name: string
  readonly served: boolean
  /** PRD-314: Add to Slack is offered, to connect the channel again. */
  readonly addToSlack?: boolean
  /** Whether there is a connection to test: not once the app was removed in Slack. */
  readonly testable?: boolean
  readonly onRemoved?: () => void
}

export function ChannelActionButtons({ channelId, name, served, addToSlack = false, testable = true, onRemoved }: ChannelActionsProps) {
  const actions = useChannelActions()
  const [asking, setAsking] = useState(false)
  const testing = actions.test.isLoading && actions.test.variables === channelId
  return (
    <div className="flex flex-wrap gap-2">
      {addToSlack && <AddToSlack />}
      {served && testable && (
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={testing} onClick={() => { void testChannel(actions, channelId) }}>
          {testing && <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />}
          {TEST}
        </Button>
      )}
      <Button type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON} onClick={() => setAsking(true)}>
        {served ? DISCONNECT : REMOVE}
      </Button>
      <RemoveChannelDialog
        open={asking} channelId={channelId} name={name} served={served} actions={actions}
        onClose={() => setAsking(false)} onRemoved={onRemoved}
      />
    </div>
  )
}
