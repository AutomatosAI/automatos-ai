'use client'

import Link from 'next/link'
import { MessageSquare } from 'lucide-react'

import { EmptyState } from '@/components/shared/empty-state'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { useChannelActivity } from '@/hooks/use-unified-analytics'
import { settingsSectionHref } from '@/lib/settings/sections'
import { FiguresFailed } from './read-failed'

const CHANNELS = ['web', 'telegram', 'slack', 'discord', 'webhook'] as const

function ChannelBody() {
  const { data, isLoading, refetch } = useChannelActivity()
  if (isLoading) return <Skeleton className="h-16 w-full rounded-lg" />
  if (!data) return <FiguresFailed what="Channel messages" onRetry={() => { void refetch() }} />
  if (CHANNELS.every((channel) => !data[channel])) {
    return (
      <EmptyState
        icon={MessageSquare}
        title="No channel messages yet"
        description="Connect a chat app such as Slack or Telegram, and its messages are counted here."
        action={<Button size="sm" asChild><Link href={settingsSectionHref('channels')}>Connect a channel</Link></Button>}
      />
    )
  }
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
      {CHANNELS.map((channel) => (
        <div key={channel} className="text-center p-3 rounded-lg bg-muted/50">
          <p className="text-lg font-bold">{data[channel] ?? 0}</p>
          <p className="text-xs text-muted-foreground capitalize">{channel}</p>
        </div>
      ))}
    </div>
  )
}

/** Messages by channel (PRD-55), or the way to connect one when there are none. */
export function ChannelActivity() {
  return (
    <Card className="border-border/40 bg-card/50 backdrop-blur-sm">
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><MessageSquare className="h-5 w-5" aria-hidden="true" /> Channel Activity</CardTitle>
      </CardHeader>
      <CardContent><ChannelBody /></CardContent>
    </Card>
  )
}
