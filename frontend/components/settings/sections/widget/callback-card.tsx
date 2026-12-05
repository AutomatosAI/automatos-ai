'use client'

/**
 * PRD-293 US-409 — a site's callback handoff: the switch saves at once; where a request goes (off, a connected
 * chat channel, a webhook) and what that channel needs are saved with the section's Save. A chat platform with
 * no connection cannot be chosen; one that is not active can, with a word on it. Read-only, each value is text.
 */
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import { Button } from '@/components/ui/button'
import { PLATFORM_LABEL } from '@/lib/channels/types'
import type { CallbackDestination, Site } from '@/lib/sites/types'
import { RETRY } from '@/components/shared/page/page-copy'
import {
  CALLBACK_LINE, CALLBACK_SWITCH, CALLBACK_TITLE, CHANNELS_FAILED, CHOICE_HELP, NOT_CONNECTED_SUFFIX, SEND_TO,
  SEND_TO_OFF, SEND_TO_WEBHOOK,
} from './copy'
import { CallbackTargetRow, ChannelNotice } from './callback-target-rows'
import { CHAT_PLATFORMS, callbackOf, choiceOf, destinationsFor, withDestinationPatch } from './site-model'
import type { DestinationChoice } from './site-model'
import type { CallbackChannels } from './use-callback-channels'

const SELECT_CLASS = 'h-9 w-[260px] rounded-lg border border-input bg-background px-3 text-sm text-foreground'

function platformWords(platform: string, state: string | undefined): string {
  const label = PLATFORM_LABEL[platform] ?? platform
  if (state === undefined) return `${label}${NOT_CONNECTED_SUFFIX}`
  return state === 'active' ? label : `${label} — ${state}`
}

function choiceWords(choice: DestinationChoice, channels: CallbackChannels): string {
  if (choice === 'off') return SEND_TO_OFF
  if (choice === 'webhook') return SEND_TO_WEBHOOK
  return platformWords(choice, channels.states.get(choice))
}

function ChannelsFailed({ onRetry }: { readonly onRetry: () => void }) {
  return (
    <div role="alert" className="flex flex-wrap items-center gap-3 text-[12.5px] text-destructive">
      <span>{CHANNELS_FAILED}</span>
      <Button type="button" variant="outline" size="sm" onClick={onRetry}>{RETRY}</Button>
    </div>
  )
}

export interface CallbackCardProps {
  readonly site: Site
  /** The unsaved destination; undefined when nothing changed. */
  readonly edits: readonly CallbackDestination[] | undefined
  readonly channels: CallbackChannels
  readonly readOnly: boolean
  readonly onEdit: (destinations: readonly CallbackDestination[]) => void
  /** Saves the switch at once; rejects when refused. */
  readonly onSaveEnabled: (enabled: boolean) => Promise<void>
}

export function CallbackCard({ site, edits, channels, readOnly, onEdit, onSaveEnabled }: CallbackCardProps) {
  const saved = callbackOf(site)
  const destinations = edits ?? saved.destinations
  const choice = choiceOf(readOnly ? saved.destinations : destinations)
  return (
    <SettingsCard alwaysOpen title={CALLBACK_TITLE} description={CALLBACK_LINE} unsaved={edits !== undefined} testId="callback-card">
      <SwitchRow label={CALLBACK_SWITCH} checked={saved.enabled} readOnly={readOnly} onSave={onSaveEnabled} testId="callback-enabled" />
      <SettingRow
        label={SEND_TO} help={CHOICE_HELP[choice]} readOnly={readOnly} value={choiceWords(choice, channels)} testId="callback-send-to"
        control={(ids) => (
          <select id={ids.controlId} className={SELECT_CLASS} value={choice} aria-describedby={ids.helpId}
            onChange={(event) => onEdit(destinationsFor(event.target.value as DestinationChoice, destinations))}>
            <option value="off">{SEND_TO_OFF}</option>
            {CHAT_PLATFORMS.map((platform) => (
              <option key={platform} value={platform} disabled={!channels.states.has(platform)}>
                {platformWords(platform, channels.states.get(platform))}
              </option>
            ))}
            <option value="webhook">{SEND_TO_WEBHOOK}</option>
          </select>
        )}
      >
        {!readOnly && channels.failed && <ChannelsFailed onRetry={channels.retry} />}
        {!readOnly && channels.ready && <ChannelNotice choice={choice} state={channels.states.get(choice)} />}
      </SettingRow>
      <CallbackTargetRow destinations={destinations} saved={saved.destinations} readOnly={readOnly}
        onPatch={(patch) => onEdit(withDestinationPatch(destinations, patch))} />
    </SettingsCard>
  )
}
