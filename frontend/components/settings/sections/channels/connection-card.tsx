'use client'

/**
 * PRD-293 §4.7, US-407 — the Connection card of an opened channel. Each field its platform requires is a secret
 * row (`SecretField`): "Set", and when and by whom where the server recorded it; its value never comes back to
 * the browser. No request replaces one field of a stored channel, so the row offers no Replace: the channel is
 * disconnected and connected again. Then its connection mode, the address the platform sends messages to (with
 * Copy; the server gives it to managers only) and the last error, cleaned of every secret by the server.
 */
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SecretField } from '@/components/settings/parts/secret-field'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { ChannelPlatform, ConnectedChannel } from '@/components/settings/channels/channel-types'

import { modeHint, modeName } from './channel-platforms'
import {
  CONNECTION_TITLE, COPIED, COPY, LAST_ERROR_LABEL, MODE_LABEL, SECRET_HELP, WEBHOOK_URL_LABEL, connectionLine,
  webhookUrlHelp,
} from './copy'
import { SLACK_APP_LABEL, SLACK_APP_VALUE } from './slack-connect'

/** A stored channel's secret is drawn read-only, so its save is never called. */
const KEEPS_STORED_VALUE = (): Promise<void> => Promise.resolve()

function WebhookAddress({ address, readOnly }: { readonly address: string; readonly readOnly: boolean }) {
  const copy = () => {
    void navigator.clipboard.writeText(address)
    toast.success(COPIED)
  }
  return (
    <div className="flex flex-wrap items-center gap-2">
      <code className="break-all rounded-md bg-secondary/60 px-2 py-1 font-mono text-[12.5px] text-foreground">{address}</code>
      {!readOnly && <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={copy}>{COPY}</Button>}
    </div>
  )
}

export interface ConnectionCardProps {
  readonly channel: ConnectedChannel
  /** The served platform; undefined for a platform no longer served (its fields are not known). */
  readonly platform: ChannelPlatform | undefined
  readonly name: string
  readonly readOnly: boolean
}

export function ConnectionCard({ channel, platform, name, readOnly }: ConnectionCardProps) {
  return (
    <SettingsCard alwaysOpen title={CONNECTION_TITLE} description={connectionLine(name)} testId="channel-connection">
      {channel.shared_app && <SettingRow label={SLACK_APP_LABEL} readOnly value={SLACK_APP_VALUE} testId="channel-slack-app" />}
      {(channel.shared_app ? [] : platform?.required_config ?? []).map((field) => (
        <SecretField
          key={field.key} label={field.label} help={SECRET_HELP} isSet readOnly
          setAt={channel.set_at} setBy={channel.set_by_name} onSave={KEEPS_STORED_VALUE} testId={`channel-secret-${field.key}`}
        />
      ))}
      <SettingRow label={MODE_LABEL} help={modeHint(channel.mode)} readOnly value={modeName(channel.mode)} testId="channel-mode" />
      {channel.webhook_url && (
        <SettingRow label={WEBHOOK_URL_LABEL} help={webhookUrlHelp(name)} testId="channel-webhook-url">
          <WebhookAddress address={channel.webhook_url} readOnly={readOnly} />
        </SettingRow>
      )}
      {channel.last_error && (
        <SettingRow label={LAST_ERROR_LABEL} readOnly value={channel.last_error} testId="channel-last-error" />
      )}
    </SettingsCard>
  )
}
