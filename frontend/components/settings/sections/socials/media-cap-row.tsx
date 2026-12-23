'use client'

/**
 * PRD-315 — the most a workspace's paid media tools may spend on Socials in a month, with what is spent so far:
 * typed, and saved with the section's Save. Drawn only while Socials is on; what was typed is the card's to keep, so
 * turning Socials off and on again does not lose it. Its read is its own: while it is out, or failed (with Retry),
 * the row says so and the rest of the card stays in use. A reader sees the amount as text.
 */
import type { Dispatch, SetStateAction } from 'react'

import { SettingRow } from '@/components/settings/parts/setting-row'
import type { RowIds } from '@/components/settings/parts/setting-row'
import { WHO_CAN_CHANGE } from '@/components/settings/sections/auto/copy'
import { resetsLine } from '@/components/settings/sections/limits/budget/copy'
import { SPEND_PREFIX, dollars } from '@/components/settings/sections/limits/copy'
import { WORKSPACE_CATEGORY, settingAnchor } from '@/components/settings/shell/settings-register'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { Input } from '@/components/ui/input'
import type { SocialMediaToolsResponse } from '@/lib/brand-style-types'
import {
  MEDIA_CAP_FAILED, MEDIA_CAP_HELP, MEDIA_CAP_LABEL, MEDIA_CAP_LOADING, MEDIA_CAP_NOT_LOADED, MEDIA_CAP_UNIT,
  MEDIA_CAP_UNREADABLE, NOT_A_CAP, SOCIALS_AREA_ID, spentLine,
} from './copy'
import { mediaCapForm } from './media-cap'
import { useMediaCap } from './use-media-cap'
import type { MediaCap } from './use-media-cap'

export const MEDIA_CAP_ANCHOR = settingAnchor(WORKSPACE_CATEGORY, 'socials.media_monthly_cap_usd')
const TEST_ID = 'socials-media-cap'
const NOTE_CLASS = 'm-0 text-[12.5px] leading-normal text-muted-foreground'
const PROBLEM_CLASS = 'm-0 text-[12.5px] leading-normal text-foreground'

export interface MediaCapRowProps {
  readonly readOnly: boolean
  /** What was typed and is not saved; null for nothing. */
  readonly typed: string | null
  readonly setTyped: Dispatch<SetStateAction<string | null>>
}

interface CapFormProps extends MediaCapRowProps {
  readonly tools: SocialMediaToolsResponse
  readonly onSave: MediaCap['save']
}

function useCapForm({ tools, readOnly, typed, setTyped, onSave }: CapFormProps) {
  const form = mediaCapForm(tools.caps, typed)
  const wrong = form.dirty && form.amount === undefined
  const save = async () => {
    if (form.amount === undefined) return
    const sent = typed
    await onSave(form.amount)
    // What was typed while the save was out stays, unsaved.
    setTyped((now) => (now === sent ? null : now))
  }
  useDraftPart({
    id: SOCIALS_AREA_ID, area: SOCIALS_AREA_ID, label: MEDIA_CAP_LABEL, dirty: form.dirty && !readOnly,
    blocked: wrong ? NOT_A_CAP : null, save, discard: () => setTyped(null),
  })
  return { text: form.text, wrong }
}

function CapForm(props: CapFormProps) {
  const { tools: { caps, spend }, readOnly, setTyped } = props
  const { text, wrong } = useCapForm(props)
  const control = (ids: RowIds) => (
    <span className="inline-flex items-center gap-2">
      <span className="text-[13px] text-muted-foreground">{SPEND_PREFIX}</span>
      <Input
        id={ids.controlId} value={text} inputMode="decimal" aria-describedby={ids.helpId}
        aria-invalid={wrong || undefined} onChange={(event) => setTyped(event.target.value)}
        className="h-9 w-28 rounded-lg font-mono text-[13.5px]"
      />
      <span className="whitespace-nowrap text-[12.5px] text-muted-foreground">{MEDIA_CAP_UNIT}</span>
    </span>
  )
  return (
    <SettingRow
      label={MEDIA_CAP_LABEL} help={MEDIA_CAP_HELP} testId={TEST_ID} id={MEDIA_CAP_ANCHOR} control={control}
      readOnly={readOnly} value={`${dollars(caps.monthly_usd)} ${MEDIA_CAP_UNIT}`}
      lockedReason={readOnly ? WHO_CAN_CHANGE : undefined}
    >
      {wrong && <p role="alert" className={PROBLEM_CLASS}>{NOT_A_CAP}</p>}
      {caps.problem !== null && <p className={PROBLEM_CLASS} data-testid="socials-media-cap-problem">{MEDIA_CAP_UNREADABLE}</p>}
      <p className={NOTE_CLASS} data-testid="socials-media-spent">
        {spentLine(dollars(spend.month_usd), dollars(caps.monthly_usd))} {resetsLine(spend.period_end)}
      </p>
    </SettingRow>
  )
}

export function MediaCapRow(props: MediaCapRowProps) {
  const { read, tools, save } = useMediaCap()
  if (tools) return <CapForm {...props} tools={tools} onSave={save} />
  const failed = read.state === 'failed'
  return (
    <SettingRow
      label={MEDIA_CAP_LABEL} help={MEDIA_CAP_HELP} testId={TEST_ID} id={MEDIA_CAP_ANCHOR}
      readOnly value={failed ? MEDIA_CAP_NOT_LOADED : MEDIA_CAP_LOADING}
    >
      {failed && <LoadFailed message={MEDIA_CAP_FAILED} onRetry={read.retry} testId="socials-media-cap-failed" />}
    </SettingRow>
  )
}
