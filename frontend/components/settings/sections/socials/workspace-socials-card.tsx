'use client'

/**
 * PRD-293 US-408 — the workspace's Socials card: one switch, saved at once. While the install has Socials off,
 * the switch is locked, reads Off and says the operator switched it off (§4.5, §4.9); a workspace cannot turn on
 * what the install has not. An editor or a viewer reads the state as words, with who can change it (D29, §4.10).
 */
import { LOCKED_BY_OPERATOR } from '@/components/settings/parts/parts-copy'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import { WORKSPACE_CATEGORY, settingAnchor } from '@/components/settings/shell/settings-register'
import {
  ASK_A_MANAGER, WORKSPACE_CARD_LINE, WORKSPACE_CARD_TITLE, WORKSPACE_SWITCH_LABEL, workspaceSwitchHelp,
} from './copy'

export interface WorkspaceSocialsCardProps {
  /** The install has Socials on. */
  readonly available: boolean
  /** Socials is on for this workspace. */
  readonly enabled: boolean
  readonly readOnly: boolean
  /** Saves the switch; rejects when refused. */
  readonly onSave: (next: boolean) => Promise<void>
}

/** Why the row cannot be changed here: the install's lock first, then the person's role; none when it can. */
function lockedReasonOf(available: boolean, readOnly: boolean): string | undefined {
  if (!available) return LOCKED_BY_OPERATOR
  return readOnly ? ASK_A_MANAGER : undefined
}

export function WorkspaceSocialsCard({ available, enabled, readOnly, onSave }: WorkspaceSocialsCardProps) {
  return (
    <SettingsCard alwaysOpen title={WORKSPACE_CARD_TITLE} description={WORKSPACE_CARD_LINE} testId="socials-workspace-card">
      <SwitchRow
        label={WORKSPACE_SWITCH_LABEL}
        help={workspaceSwitchHelp(enabled)}
        checked={enabled}
        onSave={onSave}
        readOnly={readOnly}
        lockedReason={lockedReasonOf(available, readOnly)}
        testId="socials-workspace-switch"
        id={settingAnchor(WORKSPACE_CATEGORY, 'socials.enabled')}
      />
    </SettingsCard>
  )
}
