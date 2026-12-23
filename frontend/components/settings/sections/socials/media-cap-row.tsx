'use client'

/**
 * PRD-315 — the most a workspace's paid media tools may spend on Socials in a month, with what is spent so far:
 * typed, and saved with the section's Save (./use-media-cap.ts). Drawn only while Socials is on. Its read is its
 * own: while it is out, or failed (with Retry), the row says so and the rest of the card stays in use. A reader
 * sees the amount as text.
 */
import { useId } from 'react'

import { SettingRow } from '@/components/settings/parts/setting-row'
import type { RowIds } from '@/components/settings/parts/setting-row'
import { WHO_CAN_CHANGE } from '@/components/settings/sections/auto/copy'
import { resetsLine } from '@/components/settings/sections/limits/budget/copy'
import { SPEND_PREFIX, dollars } from '@/components/settings/sections/limits/copy'
import { WORKSPACE_CATEGORY, settingAnchor } from '@/components/settings/shell/settings-register'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { Input } from '@/components/ui/input'
import type { SocialMediaToolsResponse } from '@/lib/brand-style-types'
import {
  MEDIA_CAP_FAILED, MEDIA_CAP_HELP, MEDIA_CAP_LABEL, MEDIA_CAP_LOADING, MEDIA_CAP_NOT_LOADED, MEDIA_CAP_UNIT,
  MEDIA_CAP_UNREADABLE, NOT_A_CAP, spentLine,
} from './copy'
import type { MediaCapDraft } from './use-media-cap'

export const MEDIA_CAP_ANCHOR = settingAnchor(WORKSPACE_CATEGORY, 'socials.media_monthly_cap_usd')
const NOTE_CLASS = 'm-0 text-[12.5px] leading-normal text-muted-foreground'
const PROBLEM_CLASS = 'm-0 text-[12.5px] leading-normal text-foreground'

interface CapBoxProps {
  readonly cap: MediaCapDraft
  readonly ids: RowIds
  /** The id of the sentence that says what an amount is. */
  readonly errorId: string
}

function CapBox({ cap, ids, errorId }: CapBoxProps) {
  return (
    <span className="inline-flex items-center gap-2">
      <span className="text-[13px] text-muted-foreground">{SPEND_PREFIX}</span>
      <Input
        id={ids.controlId} value={cap.text} inputMode="decimal" aria-invalid={cap.wrong || undefined}
        aria-describedby={cap.wrong ? `${ids.helpId} ${errorId}` : ids.helpId}
        onChange={(event) => cap.type(event.target.value)} className="h-9 w-28 rounded-lg font-mono text-[13.5px]"
      />
      <span className="whitespace-nowrap text-[12.5px] text-muted-foreground">{MEDIA_CAP_UNIT}</span>
    </span>
  )
}

/** Under the row once it is read: a saved amount that cannot be read, and this month's spend. */
function SpendLines({ tools: { caps, spend } }: { readonly tools: SocialMediaToolsResponse }) {
  return (
    <>
      {caps.problem !== null && <p className={PROBLEM_CLASS} data-testid="socials-media-cap-problem">{MEDIA_CAP_UNREADABLE}</p>}
      <p className={NOTE_CLASS} data-testid="socials-media-spent">
        {spentLine(dollars(spend.month_usd), dollars(caps.monthly_usd))} {resetsLine(spend.period_end)}
      </p>
    </>
  )
}

/** The row's value as words: the amount, or how its read stands. */
function valueOf({ read, tools }: MediaCapDraft): string {
  if (tools) return `${dollars(tools.caps.monthly_usd)} ${MEDIA_CAP_UNIT}`
  return read.state === 'failed' ? MEDIA_CAP_NOT_LOADED : MEDIA_CAP_LOADING
}

export interface MediaCapRowProps {
  readonly cap: MediaCapDraft
  readonly readOnly: boolean
}

export function MediaCapRow({ cap, readOnly }: MediaCapRowProps) {
  const errorId = useId()
  const { read, tools, wrong } = cap
  return (
    <SettingRow
      label={MEDIA_CAP_LABEL} help={MEDIA_CAP_HELP} testId="socials-media-cap" id={MEDIA_CAP_ANCHOR}
      readOnly={readOnly || !tools} value={valueOf(cap)} lockedReason={readOnly ? WHO_CAN_CHANGE : undefined}
      control={(ids) => <CapBox cap={cap} ids={ids} errorId={errorId} />}
    >
      {read.state === 'failed' && <LoadFailed message={MEDIA_CAP_FAILED} onRetry={read.retry} testId="socials-media-cap-failed" />}
      {wrong && <p id={errorId} role="alert" className={PROBLEM_CLASS}>{NOT_A_CAP}</p>}
      {tools && <SpendLines tools={tools} />}
    </SettingRow>
  )
}
