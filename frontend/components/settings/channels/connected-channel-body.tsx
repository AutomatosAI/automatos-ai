'use client'

/** PRD-293 US-112: a connected channel on its platform's card: activity, address, last error, Test and Disconnect. */
import { Loader2, MessageSquare, Trash2, Zap } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import type { ConnectedChannel } from './channel-types'
import type { ChannelActions } from './use-channels'
import { DISCONNECT_CONFIRM_TEXT, removeChannel, testChannel } from './channel-commands'

export const DESTRUCTIVE_BUTTON_CLASS =
  'text-[hsl(var(--destructive))] hover:text-[hsl(var(--destructive))] hover:bg-[hsl(var(--destructive))]/10 hover:border-[hsl(var(--destructive))]/30'

function WebhookAddress({ address }: { address: string }) {
  return (
    <div className="text-xs">
      <Label className="text-[10px] uppercase text-muted-foreground">Webhook URL</Label>
      <div className="flex items-center gap-1 mt-1">
        <Input readOnly value={address} className="text-[11px] font-mono h-7" onClick={(e) => (e.target as HTMLInputElement).select()} />
        <Button
          size="sm"
          variant="ghost"
          title="Copy"
          onClick={() => {
            navigator.clipboard.writeText(address)
            toast.success('Webhook URL copied')
          }}
        >
          Copy
        </Button>
      </div>
    </div>
  )
}

export function ConnectedChannelBody({ channel, actions }: { channel: ConnectedChannel; actions: ChannelActions }) {
  const testing = actions.test.isLoading && actions.test.variables === channel.id
  return (
    <>
      <div className="space-y-2 flex-1">
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <MessageSquare className="h-3 w-3 shrink-0" />
          <span>{channel.message_count} messages</span>
          {channel.mode && <span>· {channel.mode}</span>}
          {channel.last_activity_at && <span>· {new Date(channel.last_activity_at).toLocaleDateString()}</span>}
        </div>
        {channel.webhook_url && <WebhookAddress address={channel.webhook_url} />}
        {channel.last_error && <p className="text-xs text-[hsl(var(--destructive))]">{channel.last_error}</p>}
      </div>
      <div className="flex gap-2 mt-4 pt-3 border-t border-border/30">
        <Button size="sm" variant="outline" onClick={() => testChannel(actions, channel.id)} disabled={testing}>
          {testing ? <Loader2 className="h-3 w-3 animate-spin mr-1" /> : <Zap className="h-3 w-3 mr-1" />}
          Test
        </Button>
        <Button
          size="sm"
          variant="outline"
          className={DESTRUCTIVE_BUTTON_CLASS}
          onClick={() => removeChannel(actions, channel.id, DISCONNECT_CONFIRM_TEXT)}
        >
          <Trash2 className="h-3 w-3 mr-1" /> Disconnect
        </Button>
      </div>
    </>
  )
}
