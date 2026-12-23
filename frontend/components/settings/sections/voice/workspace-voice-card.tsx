'use client'

/**
 * PRD-293 US-408 — the workspace's Auto Live card: one switch, saved at once. While the install has Auto Live off
 * the switch is locked, reads Off and says the operator switched it off (§4.5, §4.9); while the workspace's plan
 * has no Auto Live it is locked with the plan's sentence; a workspace cannot turn on what either has not. An
 * editor or a viewer reads the state as words, with who can change it (D29, §4.10).
 */
import { LOCKED_BY_OPERATOR } from '@/components/settings/parts/parts-copy'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import { WORKSPACE_CATEGORY, settingAnchor } from '@/components/settings/shell/settings-register'
import { LIVE_REASON_SENTENCES } from '@/lib/voice/live/refusal'
import type { VoiceSettingsRead } from '@/lib/voice/live/settings-read'
import {
  ASK_A_MANAGER, WORKSPACE_CARD_LINE, WORKSPACE_CARD_TITLE, WORKSPACE_SWITCH_LABEL, workspaceSwitchHelp,
} from './copy'
import { PLAN_REASON } from './use-voice-read'

export interface WorkspaceVoiceCardProps {
  readonly voice: VoiceSettingsRead
  readonly readOnly: boolean
  /** Saves the switch; rejects when refused. */
  readonly onSave: (next: boolean) => Promise<void>
}

/** Why the row cannot be changed here: the install's lock first, then the plan, then the person's role. */
function lockedReasonOf(voice: VoiceSettingsRead, planAllows: boolean, readOnly: boolean): string | undefined {
  if (!voice.platform_enabled) return LOCKED_BY_OPERATOR
  if (!planAllows) return LIVE_REASON_SENTENCES[PLAN_REASON]
  return readOnly ? ASK_A_MANAGER : undefined
}

export function WorkspaceVoiceCard({ voice, readOnly, onSave }: WorkspaceVoiceCardProps) {
  const planAllows = voice.reason !== PLAN_REASON
  const on = voice.platform_enabled && planAllows && voice.workspace_enabled
  return (
    <SettingsCard alwaysOpen title={WORKSPACE_CARD_TITLE} description={WORKSPACE_CARD_LINE} testId="voice-workspace-card">
      <SwitchRow
        label={WORKSPACE_SWITCH_LABEL}
        help={workspaceSwitchHelp(on)}
        checked={on}
        onSave={onSave}
        readOnly={readOnly}
        lockedReason={lockedReasonOf(voice, planAllows, readOnly)}
        testId="voice-workspace-switch"
        id={settingAnchor(WORKSPACE_CATEGORY, 'voice_live.enabled')}
      />
    </SettingsCard>
  )
}
