'use client'

/**
 * PRD-293 US-112: the workspace's stored channels whose platform the server no longer serves.
 * Each is shown, said in words to be no longer available, and can be removed; nothing removes it unasked.
 */
import { Trash2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import type { ConnectedChannel } from './channel-types'
import type { ChannelActions } from './use-channels'
import { NO_LONGER_AVAILABLE_TEXT, storedPlatformName } from './channel-platforms'
import { REMOVE_CONFIRM_TEXT, removeChannel } from './channel-commands'
import { DESTRUCTIVE_BUTTON_CLASS } from './connected-channel-body'

export function UnavailableChannels({ channels, actions }: { channels: ConnectedChannel[]; actions: ChannelActions }) {
  if (channels.length === 0) return null
  return (
    <section className="space-y-2" aria-label="Channels no longer available">
      <h3 className="text-sm font-medium">Connected channels no longer available</h3>
      <ul className="space-y-2">
        {channels.map((channel) => (
          <li
            key={channel.id}
            data-testid={`unavailable-channel-${channel.id}`}
            className="flex items-center justify-between gap-3 rounded-md border border-border/30 px-3 py-2"
          >
            <div className="min-w-0">
              <p className="text-sm">{storedPlatformName(channel.platform)}</p>
              <p className="text-xs text-muted-foreground">{NO_LONGER_AVAILABLE_TEXT}</p>
            </div>
            <Button
              size="sm"
              variant="outline"
              className={DESTRUCTIVE_BUTTON_CLASS}
              onClick={() => removeChannel(actions, channel.id, REMOVE_CONFIRM_TEXT)}
            >
              <Trash2 className="h-3 w-3 mr-1" /> Remove
            </Button>
          </li>
        ))}
      </ul>
    </section>
  )
}
