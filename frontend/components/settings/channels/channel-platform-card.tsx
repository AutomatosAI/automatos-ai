'use client'

/** PRD-293 US-112: one card per platform the server serves: its channel when connected, else its connect form. */
import { CheckCircle2, XCircle } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import type { ChannelPlatform, ConnectedChannel } from './channel-types'
import type { ChannelActions } from './use-channels'
import { platformMark } from './channel-platforms'
import { ChannelConnectForm } from './channel-connect-form'
import { ConnectedChannelBody } from './connected-channel-body'

function StatusBadge({ channel }: { channel: ConnectedChannel | undefined }) {
  if (!channel) return <Badge variant="outline">Not connected</Badge>
  const active = channel.status === 'active'
  return (
    <Badge variant={active ? 'default' : 'secondary'}>
      {active ? <CheckCircle2 className="h-3 w-3 mr-1" /> : <XCircle className="h-3 w-3 mr-1" />}
      {channel.status}
    </Badge>
  )
}

interface ChannelPlatformCardProps {
  platform: ChannelPlatform
  connected: ConnectedChannel | undefined
  actions: ChannelActions
}

export function ChannelPlatformCard({ platform, connected, actions }: ChannelPlatformCardProps) {
  return (
    <Card
      data-testid={`channel-card-${platform.platform}`}
      className="glass-card card-glow hover:border-primary/20 transition-all duration-300 flex flex-col"
    >
      <CardHeader className="pb-3">
        <div className="flex items-center justify-between">
          <CardTitle className="text-base flex items-center gap-2">
            <span className="text-xl">{platformMark(platform)}</span> {platform.display_name}
          </CardTitle>
          <StatusBadge channel={connected} />
        </div>
      </CardHeader>
      <CardContent className="flex flex-col flex-1 pt-0">
        {connected ? (
          <ConnectedChannelBody channel={connected} actions={actions} />
        ) : (
          <ChannelConnectForm platform={platform} actions={actions} />
        )}
      </CardContent>
    </Card>
  )
}
