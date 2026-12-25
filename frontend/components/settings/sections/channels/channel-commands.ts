/**
 * PRD-293 US-112, US-407: what Settings → Channels says after connect, Start and Test. The data calls live in
 * `use-channels.ts`; these wrap them with their toasts. A refused connect is thrown back to the form, which
 * says why under it and keeps what was typed.
 */
import { toast } from 'sonner'

import type {
  ChannelMode, ChannelPlatform, ChannelVerify, ConnectChannelAnswer,
} from '@/components/settings/channels/channel-types'

import { STARTED, START_FAILED, TEST_FAILED_FALLBACK, TEST_OK, UNKNOWN_ERROR, VERIFY_FAILED, connectedToast } from './copy'
import type { ChannelActions } from './use-channels'

function errorText(err: unknown, fallback: string): string {
  return err instanceof Error && err.message ? err.message : fallback
}

function whoVerified(verify: ChannelVerify | undefined): string | null {
  return verify?.bot_name ?? verify?.team?.name ?? null
}

/**
 * Connect; the server's answer once it took the connection (its verify may still have failed, which the toast
 * says). A refusal rejects, with the server's error.
 */
export async function connectChannel(
  actions: ChannelActions,
  platform: ChannelPlatform,
  config: Readonly<Record<string, string>>,
  mode: ChannelMode,
): Promise<ConnectChannelAnswer> {
  const name = platform.display_name
  const answer = await actions.connect.mutateAsync({ platform: platform.platform, config: { ...config }, mode })
  const verify = answer?.test
  if (verify?.status === 'error') {
    toast.error(`${name}: ${verify.detail ?? VERIFY_FAILED}`)
  } else {
    toast.success(connectedToast(name, whoVerified(verify)))
  }
  return answer
}

export async function startChannel(actions: ChannelActions, channelId: string): Promise<void> {
  try {
    await actions.start.mutateAsync(channelId)
    toast.success(STARTED)
  } catch (err) {
    toast.error(errorText(err, START_FAILED))
  }
}

export async function testChannel(actions: ChannelActions, channelId: string): Promise<void> {
  try {
    const verify = await actions.test.mutateAsync(channelId)
    if (verify.status === 'connected') {
      const who = whoVerified(verify)
      toast.success(who ? `${TEST_OK} — ${who}` : TEST_OK)
    } else {
      toast.error(`${TEST_FAILED_FALLBACK}: ${verify.detail || UNKNOWN_ERROR}`)
    }
  } catch (err) {
    toast.error(errorText(err, TEST_FAILED_FALLBACK))
  }
}
