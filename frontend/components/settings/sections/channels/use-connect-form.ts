'use client'

/**
 * PRD-293 US-112, US-407 — the state of a platform's connect form: what was typed (kept only here, sent once,
 * never drawn back), the connection mode, which required fields were left empty, and the connect itself.
 *
 * Connect sends today's request (`POST /api/channels` with the platform, the typed fields and the mode). Once
 * the server took the connection, the typed values are forgotten and the new channel is opened in place; a
 * refusal keeps everything typed and the form says why (the server's own sentence for a 4xx).
 */
import { useCallback, useState } from 'react'
import { useRouter } from 'next/navigation'

import { useInstantSave, type InstantSave } from '@/components/settings/parts/use-instant-save'
import type { ChannelMode, ChannelPlatform } from '@/components/settings/channels/channel-types'

import { connectChannel } from './channel-commands'
import { openChannelHref } from './channel-list-row'
import { defaultModeFor, missingRequired } from './channel-platforms'
import { requiredMessage } from './copy'
import { useChannelActions } from './use-channels'

export interface ConnectForm {
  readonly config: Readonly<Record<string, string>>
  readonly mode: ChannelMode
  readonly invalid: readonly string[]
  /** The sentence naming the required fields left empty; null when none is. */
  readonly missingLine: string | null
  readonly connecting: InstantSave
  setMode(mode: ChannelMode): void
  update(key: string, value: string): void
  submit(): Promise<void>
}

export function useConnectForm(platform: ChannelPlatform): ConnectForm {
  const actions = useChannelActions()
  const router = useRouter()
  const connecting = useInstantSave()
  const [config, setConfig] = useState<Readonly<Record<string, string>>>({})
  const [mode, setMode] = useState<ChannelMode>(() => defaultModeFor(platform))
  const [invalid, setInvalid] = useState<readonly string[]>([])

  const update = useCallback((key: string, value: string) => {
    setConfig((previous) => ({ ...previous, [key]: value }))
    setInvalid((previous) => previous.filter((invalidKey) => invalidKey !== key))
  }, [])

  const submit = async () => {
    const missing = missingRequired(platform, config)
    setInvalid(missing.map((field) => field.key))
    if (missing.length > 0) return
    await connecting.run(async () => {
      const answer = await connectChannel(actions, platform, config, mode)
      setConfig({})
      router.replace(openChannelHref(answer.id))
    })
  }

  const labels = platform.required_config.filter((field) => invalid.includes(field.key)).map((field) => field.label)
  const missingLine = labels.length > 0 ? requiredMessage(labels) : null
  return { config, mode, invalid, missingLine, connecting, setMode, update, submit }
}
