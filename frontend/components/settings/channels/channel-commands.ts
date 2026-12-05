/**
 * PRD-293 US-112: what the Channels screen tells the person after connect, remove and test.
 * The data calls live in `use-channels.ts`; these wrap them with the confirm and the toasts.
 */
import { toast } from 'sonner'
import type { ChannelActions } from './use-channels'
import type { ChannelMode, ChannelPlatform, ChannelVerify } from './channel-types'

export const DISCONNECT_CONFIRM_TEXT = 'Disconnect this channel?'
export const REMOVE_CONFIRM_TEXT = 'Remove this channel? Its stored settings are deleted.'

function errorText(err: unknown, fallback: string): string {
  return err instanceof Error && err.message ? err.message : fallback
}

function whoVerified(verify: ChannelVerify | undefined): string | null {
  return verify?.bot_name ?? verify?.team?.name ?? null
}

/** Connect; true when the server took the connection (its verify may still have failed). */
export async function connectChannel(
  actions: ChannelActions,
  platform: ChannelPlatform,
  config: Record<string, string>,
  mode: ChannelMode,
): Promise<boolean> {
  const name = platform.display_name
  try {
    const answer = await actions.connect.mutateAsync({ platform: platform.platform, config, mode })
    const verify = answer?.test
    if (verify?.status === 'error') {
      toast.error(`${name}: ${verify.detail ?? 'verify failed'}`)
    } else {
      const who = whoVerified(verify)
      toast.success(who ? `${name} connected — ${who}` : `${name} connected`)
    }
    return true
  } catch (err) {
    toast.error(errorText(err, 'Failed to connect channel'))
    return false
  }
}

/** Ask, then delete the stored channel. */
export async function removeChannel(actions: ChannelActions, channelId: string, question: string): Promise<void> {
  if (!window.confirm(question)) return
  try {
    await actions.remove.mutateAsync(channelId)
    toast.success('Channel removed')
  } catch (err) {
    toast.error(errorText(err, 'Failed to remove channel'))
  }
}

export async function testChannel(actions: ChannelActions, channelId: string): Promise<void> {
  try {
    const verify = await actions.test.mutateAsync(channelId)
    if (verify.status === 'connected') {
      const who = whoVerified(verify)
      toast.success(who ? `Connection successful — ${who}` : 'Connection successful')
    } else {
      toast.error(`Test failed: ${verify.detail || 'Unknown error'}`)
    }
  } catch (err) {
    toast.error(errorText(err, 'Test failed'))
  }
}
