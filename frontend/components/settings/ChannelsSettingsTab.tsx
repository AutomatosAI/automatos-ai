'use client'

/**
 * Settings → Channels (PRD-293 US-112): one card per platform the server serves
 * (`GET /api/channels/platforms`), then any stored channel whose platform is no longer served.
 * The data layer is `channels/use-channels.ts`.
 */
import { Loader2, RotateCw } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { connectedOn, noLongerAvailable } from './channels/channel-platforms'
import { ChannelPlatformCard } from './channels/channel-platform-card'
import { UnavailableChannels } from './channels/unavailable-channels'
import { useChannelActions, useChannelPlatforms, useConnectedChannels } from './channels/use-channels'

export const CHANNELS_LOAD_FAILED_TEXT = 'Channels could not be loaded.'

function ChannelsLoadFailed({ onRetry }: { onRetry: () => void }) {
  return (
    <div role="alert" className="flex items-center gap-3 p-8 text-sm">
      <span className="text-[hsl(var(--destructive))]">{CHANNELS_LOAD_FAILED_TEXT}</span>
      <Button size="sm" variant="outline" onClick={onRetry}>
        <RotateCw className="h-3 w-3 mr-1" /> Retry
      </Button>
    </div>
  )
}

export function ChannelsSettingsTab() {
  const platforms = useChannelPlatforms()
  const channels = useConnectedChannels()
  const actions = useChannelActions()

  if (platforms.isError || channels.isError) {
    return (
      <ChannelsLoadFailed
        onRetry={() => {
          void platforms.refetch()
          void channels.refetch()
        }}
      />
    )
  }
  if (!platforms.data || !channels.data) {
    return <div className="flex items-center gap-2 p-8"><Loader2 className="h-4 w-4 animate-spin" /> Loading channels...</div>
  }

  const served = platforms.data
  const stored = channels.data
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
        {served.map((platform) => (
          <ChannelPlatformCard
            key={platform.platform}
            platform={platform}
            connected={connectedOn(stored, platform.platform)}
            actions={actions}
          />
        ))}
      </div>
      <UnavailableChannels channels={noLongerAvailable(stored, served)} actions={actions} />
    </div>
  )
}
