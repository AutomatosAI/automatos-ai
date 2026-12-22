'use client'

/**
 * PRD-293 US-112, US-407 — a served platform with no channel, opened in place (`?open=<platform>`): its head,
 * then its Connection card, the connect form drawn from the fields its driver declares, with Connect. On the
 * local edition a platform that cannot poll says inbound messages need a public URL. The side column links to
 * the platform's setup guide where the screen knows one. A reader sees the form's rows as text and no Connect.
 */
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { PART_BUTTON } from '@/components/settings/parts/chips'
import { SideCard } from '@/components/settings/parts/section-frame'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { ChannelConfigField, ChannelPlatform } from '@/components/settings/channels/channel-types'

import { AddToSlackCard } from './add-to-slack'
import { needsPublicUrlLocally, platformHelpLink } from './channel-platforms'
import { ChannelStateWord } from './channel-state-word'
import { FieldRow, ModeRow } from './connect-fields'
import {
  CONNECT, CONNECTING, CONNECTION_TITLE, CONNECT_LINE, NOT_CONNECTED_LINE, SETUP_GUIDE_LINK, SETUP_GUIDE_TITLE, connectionLine,
  publicUrlNote, setupGuideLine,
} from './copy'
import { OpenHead } from './open-head'
import { SIDE_LINE_CLASS } from './side-parts'
import { OWN_APP_LINE } from './slack-connect'
import { useConnectForm, type ConnectForm } from './use-connect-form'

export interface ConnectOpenProps {
  readonly platform: ChannelPlatform
  readonly readOnly: boolean
}

function ConnectFoot({ form }: { readonly form: ConnectForm }) {
  const busy = form.connecting.phase === 'saving'
  return (
    <div className="flex flex-col gap-2 py-4">
      <div className="flex">
        <Button type="button" className={PART_BUTTON} disabled={busy} onClick={() => { void form.submit() }}>
          {busy && <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />}
          {busy ? CONNECTING : CONNECT}
        </Button>
      </div>
      {form.missingLine && <p role="alert" className="m-0 text-[12.5px] text-destructive">{form.missingLine}</p>}
      <RefusedLine save={form.connecting} />
    </div>
  )
}

function ConnectCard({ platform, readOnly }: ConnectOpenProps) {
  const form = useConnectForm(platform)
  const fieldRow = (optional: boolean) => (field: ChannelConfigField) => (
    <FieldRow
      key={field.key} field={field} optional={optional} value={form.config[field.key] ?? ''} readOnly={readOnly}
      invalid={form.invalid.includes(field.key)} onChange={(value) => form.update(field.key, value)}
    />
  )
  return (
    <SettingsCard alwaysOpen title={CONNECTION_TITLE} description={connectionLine(platform.display_name)} testId="connect-form">
      <ModeRow platform={platform} mode={form.mode} readOnly={readOnly} onChange={form.setMode} />
      {needsPublicUrlLocally(platform) && (
        <p className="m-0 py-3 text-[12.5px] leading-normal text-muted-foreground" data-testid={`public-url-note-${platform.platform}`}>
          {publicUrlNote(platform.display_name)}
        </p>
      )}
      {platform.required_config.map(fieldRow(false))}
      {platform.optional_config.map(fieldRow(true))}
      {!readOnly && <ConnectFoot form={form} />}
    </SettingsCard>
  )
}

export function ConnectOpen({ platform, readOnly }: ConnectOpenProps) {
  const oneClick = Boolean(platform.one_click) && !readOnly
  return (
    <div className="flex flex-col gap-4" data-testid={`connect-open-${platform.platform}`}>
      <OpenHead name={platform.display_name} line={oneClick ? NOT_CONNECTED_LINE : CONNECT_LINE} state={<ChannelStateWord state="not_connected" />} />
      {oneClick && <AddToSlackCard />}
      {oneClick && <p className={SIDE_LINE_CLASS}>{OWN_APP_LINE}</p>}
      <ConnectCard platform={platform} readOnly={readOnly} />
    </div>
  )
}

export function ConnectOpenSide({ platform }: { readonly platform: ChannelPlatform }) {
  const link = platformHelpLink(platform.platform)
  if (!link) return null
  return (
    <SideCard title={SETUP_GUIDE_TITLE} testId="connect-setup-guide">
      <p className={SIDE_LINE_CLASS}>{setupGuideLine(platform.display_name)}</p>
      <a href={link} target="_blank" rel="noreferrer" className="w-fit text-[13px] font-medium text-foreground underline underline-offset-[3px] hover:text-muted-foreground">
        {SETUP_GUIDE_LINK}
      </a>
    </SideCard>
  )
}
