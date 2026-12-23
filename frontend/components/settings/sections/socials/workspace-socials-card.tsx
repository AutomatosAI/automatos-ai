'use client'

/**
 * PRD-293 US-408, PRD-315 — the workspace's Socials card: its switch and the series approval switch, each saved at
 * once, and the monthly media cap, saved with the section's Save. The last two are drawn while Socials is on; while
 * it is off one line says where they are. While the install has Socials off, the switch is locked, reads Off and
 * says the operator switched it off (§4.5, §4.9); a workspace cannot turn on what the install has not. An editor or
 * a viewer reads the state as words, with who can change it (D29, §4.10).
 */
import { useState } from 'react'

import { LOCKED_BY_OPERATOR } from '@/components/settings/parts/parts-copy'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import { WHO_CAN_CHANGE } from '@/components/settings/sections/auto/copy'
import { WORKSPACE_CATEGORY, settingAnchor } from '@/components/settings/shell/settings-register'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import {
  ASK_A_MANAGER, SERIES_LABEL, SOCIALS_AREA_ID, SOCIALS_OFF_LINE, WORKSPACE_CARD_LINE, WORKSPACE_CARD_TITLE,
  WORKSPACE_SWITCH_LABEL, seriesHelp, workspaceSwitchHelp,
} from './copy'
import { MEDIA_CAP_ANCHOR, MediaCapRow } from './media-cap-row'
import type { MediaCapRowProps } from './media-cap-row'
import type { WorkspaceSocials } from './use-workspace-socials'

const SERIES_ANCHOR = settingAnchor(WORKSPACE_CATEGORY, 'socials.series_approval')
/** The rows drawn only while Socials is on. */
const ANCHORS_WHILE_ON = [SERIES_ANCHOR, MEDIA_CAP_ANCHOR] as const

export interface WorkspaceSocialsCardProps {
  readonly socials: WorkspaceSocials
  readonly readOnly: boolean
}

/** Why the switch cannot be changed here: the install's lock first, then the person's role; none when it can. */
function lockedReasonOf(available: boolean, readOnly: boolean): string | undefined {
  if (!available) return LOCKED_BY_OPERATOR
  return readOnly ? ASK_A_MANAGER : undefined
}

function RowsWhileOn({ socials, readOnly, typed, setTyped }: WorkspaceSocialsCardProps & MediaCapRowProps) {
  return (
    <>
      <SwitchRow
        label={SERIES_LABEL}
        help={seriesHelp(socials.seriesApproval)}
        checked={socials.seriesApproval}
        onSave={socials.saveSeriesApproval}
        readOnly={readOnly}
        lockedReason={readOnly ? WHO_CAN_CHANGE : undefined}
        testId="socials-series-switch"
        id={SERIES_ANCHOR}
      />
      <MediaCapRow readOnly={readOnly} typed={typed} setTyped={setTyped} />
    </>
  )
}

/** While Socials is off: where its other settings are. A search result for one of them lands here. */
function OffLine() {
  return (
    <p className="m-0 py-4 text-[12.5px] leading-normal text-muted-foreground" data-testid="socials-off-line">
      {ANCHORS_WHILE_ON.map((anchor) => <span key={anchor} id={anchor} />)}
      {SOCIALS_OFF_LINE}
    </p>
  )
}

export function WorkspaceSocialsCard({ socials, readOnly }: WorkspaceSocialsCardProps) {
  const { available, enabled } = socials
  const [typedCap, setTypedCap] = useState<string | null>(null)
  const unsaved = useDraft().dirtyAreas.includes(SOCIALS_AREA_ID)
  return (
    <SettingsCard
      alwaysOpen title={WORKSPACE_CARD_TITLE} description={WORKSPACE_CARD_LINE} unsaved={unsaved}
      testId="socials-workspace-card"
    >
      <SwitchRow
        label={WORKSPACE_SWITCH_LABEL}
        help={workspaceSwitchHelp(enabled)}
        checked={enabled}
        onSave={socials.save}
        readOnly={readOnly}
        lockedReason={lockedReasonOf(available, readOnly)}
        testId="socials-workspace-switch"
        id={settingAnchor(WORKSPACE_CATEGORY, 'socials.enabled')}
      />
      {enabled
        ? <RowsWhileOn socials={socials} readOnly={readOnly} typed={typedCap} setTyped={setTypedCap} />
        : <OffLine />}
    </SettingsCard>
  )
}
