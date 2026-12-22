'use client'

/**
 * PRD-293 US-409 — under the callback's "Send to": what the chosen channel needs (a Slack channel, a Telegram
 * chat, a webhook address), and a word when the chosen chat platform has no connection or is not active, with
 * the way to Settings → Channels.
 */
import Link from 'next/link'

import { SettingRow } from '@/components/settings/parts/setting-row'
import { Input } from '@/components/ui/input'
import { PLATFORM_LABEL } from '@/lib/channels/types'
import type { CallbackDestination } from '@/lib/sites/types'
import {
  ACTIVATE_IT, CONNECT_FIRST, CONNECT_ONE, SLACK_CHANNEL_LABEL, SLACK_CHANNEL_PLACEHOLDER, TELEGRAM_CHAT_HELP,
  TELEGRAM_CHAT_LABEL, TELEGRAM_CHAT_PLACEHOLDER, WEBHOOK_LABEL, WEBHOOK_PLACEHOLDER, WEBHOOK_PROBLEM, channelInState,
  noChannel,
} from './copy'
import { CHANNELS_HREF } from './site-address'
import { webhookGiven } from './site-model'
import type { DestinationChoice } from './site-model'

const INPUT_CLASS = 'h-9 w-[260px] rounded-lg'
const ACTIVE = 'active'

type Field = 'channel_id' | 'chat_id' | 'webhook_url'

const TARGET: Readonly<Partial<Record<DestinationChoice, { field: Field; label: string; placeholder: string; help?: string }>>> = {
  slack: { field: 'channel_id', label: SLACK_CHANNEL_LABEL, placeholder: SLACK_CHANNEL_PLACEHOLDER },
  telegram: { field: 'chat_id', label: TELEGRAM_CHAT_LABEL, placeholder: TELEGRAM_CHAT_PLACEHOLDER, help: TELEGRAM_CHAT_HELP },
  webhook: { field: 'webhook_url', label: WEBHOOK_LABEL, placeholder: WEBHOOK_PLACEHOLDER },
}

function fieldPatch(field: Field, value: string): Partial<CallbackDestination> {
  if (field === 'channel_id') return { channel_id: value }
  if (field === 'chat_id') return { chat_id: value }
  return { webhook_url: value }
}

export interface ChannelNoticeProps {
  readonly choice: DestinationChoice
  /** The chosen platform's connection state; undefined when it has none. */
  readonly state: string | undefined
}

/** The word under "Send to" when the chosen chat platform cannot deliver yet. */
export function ChannelNotice({ choice, state }: ChannelNoticeProps) {
  if (choice === 'off' || choice === 'webhook' || state === ACTIVE) return null
  const label = PLATFORM_LABEL[choice] ?? choice
  const link = 'text-foreground underline underline-offset-[3px] hover:text-muted-foreground'
  if (state === undefined) {
    return (
      <p className="m-0 text-[12.5px] text-destructive" data-testid="callback-channel-notice">
        {noChannel(label)} <Link href={CHANNELS_HREF} className={link}>{CONNECT_ONE}</Link>{CONNECT_FIRST}
      </p>
    )
  }
  return (
    <p className="m-0 text-[12.5px] text-foreground" data-testid="callback-channel-notice">
      {channelInState(label, state)} <Link href={CHANNELS_HREF} className={link}>{ACTIVATE_IT}</Link>.
    </p>
  )
}

export interface CallbackTargetRowProps {
  readonly destinations: readonly CallbackDestination[]
  readonly saved: readonly CallbackDestination[]
  readonly readOnly: boolean
  readonly onPatch: (patch: Partial<CallbackDestination>) => void
}

/** The chosen channel's own field, when it has one. */
export function CallbackTargetRow({ destinations, saved, readOnly, onPatch }: CallbackTargetRowProps) {
  const current = (readOnly ? saved : destinations)[0]
  const target = current ? TARGET[current.platform] : undefined
  if (!current || !target) return null
  return (
    <SettingRow
      label={target.label} help={target.help} readOnly={readOnly} value={current[target.field]} testId={`callback-${target.field}`}
      control={(ids) => (
        <Input id={ids.controlId} type={target.field === 'webhook_url' ? 'url' : 'text'} className={INPUT_CLASS}
          placeholder={target.placeholder} value={current[target.field] ?? ''} aria-describedby={ids.helpId}
          onChange={(event) => onPatch(fieldPatch(target.field, event.target.value))} />
      )}
    >
      {!readOnly && !webhookGiven(destinations) && (
        <p role="alert" className="m-0 text-[12.5px] leading-normal text-destructive">{WEBHOOK_PROBLEM}</p>
      )}
    </SettingRow>
  )
}
