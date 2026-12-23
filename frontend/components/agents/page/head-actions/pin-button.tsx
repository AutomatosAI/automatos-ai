'use client'

/**
 * PRD-291 §4.2 — Pin to Chat or Unpin from Chat, through today's pinned-agents hook (kept in the browser,
 * per workspace). With six agents pinned and this one not among them, the button is off and says why.
 */
import { Pin, PinOff } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { useWorkspace } from '@/components/workspace-provider'
import { MAX_PINNED, usePinnedAgents } from '@/hooks/use-pinned-agents'
import { PIN_FULL, PIN_FULL_SENTENCE, PIN_TO_CHAT, UNPIN_FROM_CHAT } from './head-actions-copy'

const PIN_FULL_ID = 'agent-pin-full'

/** Whether pinning is refused: the list is full and this agent is not on it. */
export function pinIsFull(pinnedIds: readonly number[], agentId: number): boolean {
  return !pinnedIds.includes(agentId) && pinnedIds.length >= MAX_PINNED
}

export function PinButton({ agentId }: { readonly agentId: number }) {
  const { workspace } = useWorkspace()
  const { pinnedIds, pin, unpin } = usePinnedAgents(workspace?.id?.toString() ?? '')
  const pinned = pinnedIds.includes(agentId)
  const full = pinIsFull(pinnedIds, agentId)
  const Icon = pinned ? PinOff : Pin
  return (
    <span title={full ? PIN_FULL : undefined} className="inline-flex">
      <Button type="button" variant="outline" data-testid="agent-pin" disabled={full}
        aria-describedby={full ? PIN_FULL_ID : undefined}
        onClick={() => (pinned ? unpin(agentId) : pin(agentId))}>
        <Icon className="mr-2 h-4 w-4" aria-hidden="true" />
        {pinned ? UNPIN_FROM_CHAT : PIN_TO_CHAT}
      </Button>
      {full && <span id={PIN_FULL_ID} className="sr-only">{PIN_FULL_SENTENCE}</span>}
    </span>
  )
}
