'use client'

/**
 * PRD-293 US-408 — the side column of Settings → Voice: who decides whether Auto Live can be used; this month's
 * minutes against the workspace's cap, the longest a call may last and the voice, where one is chosen (facts the
 * one read answers; nothing here takes part in Save); and, for the operator once the install's rows are read, the
 * reset of the install's Auto Live settings at its foot. The reset asks first, lists every setting it changes and
 * needs the box ticked (US-108); with nothing to change it waits. It never clears a key.
 */
import type { ConfirmWords } from '@/components/settings/parts/confirm-with-tick'
import { DangerAction } from '@/components/settings/parts/danger-action'
import { rowsReset } from '@/components/settings/parts/rows-reset'
import { SideCard } from '@/components/settings/parts/section-frame'
import { WORKSPACE_CATEGORY, settingAnchor } from '@/components/settings/shell/settings-register'
import type { VoiceSettingsRead } from '@/lib/voice/live/settings-read'
import {
  MONTH_TITLE, RESET_ACTION, RESET_CONFIRM, RESET_CONFIRM_TITLE, RESET_NOTE, RESET_TICK, RESET_TITLE,
  WHO_DECIDES_OPERATOR, WHO_DECIDES_TITLE, WHO_DECIDES_WORKSPACE, longestCallLine, minutesLine, resetIntro,
  resetLine, voiceLine,
} from './copy'
import { installRowLabel } from './install-rows'
import type { InstallVoice } from './use-install-voice'

const LINE_CLASS = 'm-0 text-[13px] leading-normal text-muted-foreground'
const MINUTES_ANCHOR = settingAnchor(WORKSPACE_CATEGORY, 'voice_live.monthly_cap_minutes')
const VOICE_ANCHOR = settingAnchor(WORKSPACE_CATEGORY, 'voice_live.retell_voice_id')

function resetWords(changes: readonly string[]): ConfirmWords {
  return {
    title: RESET_CONFIRM_TITLE,
    intro: resetIntro(changes.length),
    changes,
    note: RESET_NOTE,
    tickLabel: RESET_TICK,
    confirmLabel: RESET_CONFIRM,
  }
}

function InstallReset({ install }: { readonly install: InstallVoice }) {
  if (install.rows.state !== 'ready') return null
  const changes = rowsReset(install.rows.rows).map(installRowLabel)
  return (
    <DangerAction
      title={RESET_TITLE}
      description={resetLine(changes.length)}
      actionLabel={RESET_ACTION}
      confirm={resetWords(changes)}
      onConfirm={install.reset}
      disabled={changes.length === 0}
      testId="voice-install-reset"
    />
  )
}

/** A search result for the minutes, or for the voice, lands on its line; on the call's line while no voice is chosen. */
function MonthFacts({ voice }: { readonly voice: VoiceSettingsRead }) {
  const chosen = voice.retell_voice_id
  return (
    <SideCard title={MONTH_TITLE} testId="voice-month">
      <p id={MINUTES_ANCHOR} className="m-0 text-[13.5px] font-medium text-foreground">{minutesLine(voice.used_minutes, voice.cap_minutes)}</p>
      <p id={chosen ? undefined : VOICE_ANCHOR} className={LINE_CLASS}>{longestCallLine(voice.max_call_minutes)}</p>
      {chosen && <p id={VOICE_ANCHOR} className={LINE_CLASS}>{voiceLine(chosen)}</p>}
    </SideCard>
  )
}

export interface VoiceSideProps {
  readonly voice: VoiceSettingsRead
  /** The install's part; null when the person is not the operator. */
  readonly install: InstallVoice | null
}

export function VoiceSide({ voice, install }: VoiceSideProps) {
  return (
    <>
      <SideCard title={WHO_DECIDES_TITLE} testId="voice-who-decides">
        <p className={LINE_CLASS}>{install ? WHO_DECIDES_OPERATOR : WHO_DECIDES_WORKSPACE}</p>
      </SideCard>
      <MonthFacts voice={voice} />
      {install && <InstallReset install={install} />}
    </>
  )
}
