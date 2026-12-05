'use client'

/**
 * PRD-293 US-209, US-407 — a channel's state as the list shape draws a state: a dot and the word. The word says
 * it; the dot's colour only supports it.
 */
import type { ChannelState } from '@/components/settings/channels/channel-types'
import { cn } from '@/lib/utils'

import { STATE_WORDS } from './copy'

const DOT_TONES: Readonly<Record<ChannelState, string>> = {
  connected: 'bg-success',
  not_connected: 'bg-muted-foreground',
  error: 'bg-destructive',
}

export function ChannelStateWord({ state }: { readonly state: ChannelState }) {
  return (
    <span data-testid="channel-state" className="inline-flex items-center gap-1.5 whitespace-nowrap text-[12.5px] font-medium text-foreground">
      <span aria-hidden="true" className={cn('h-[7px] w-[7px] rounded-full', DOT_TONES[state] ?? DOT_TONES.not_connected)} />
      {STATE_WORDS[state] ?? STATE_WORDS.not_connected}
    </span>
  )
}
