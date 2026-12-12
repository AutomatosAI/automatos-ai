'use client'

/**
 * PRD-301 §4.3, §4.7 (US-302) — one group of the look as a card that opens and closes, with what the layers do to
 * it:
 * - In Workspace look, Colours, Fonts and Shape carry a **Lock** row: a switch that takes part in the section's
 *   Save (a reader reads it as words). Locked, members keep the workspace's values for the group.
 * - In You › Look, a group the workspace locked is drawn read-only, with "Set by your workspace".
 * The card says *Unsaved* while the draft differs from the read in this group (or in its lock).
 */
import type { ReactNode } from 'react'

import { StateChip } from '@/components/settings/parts/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { Switch } from '@/components/ui/switch'
import type { LockableGroup } from '@/lib/studio-look/contract'
import { setLock } from '@/lib/studio-look/draft'
import type { LookGroup } from '@/lib/studio-look/draft-compare'
import { GROUP_LINES, GROUP_TITLES, LOCK_LABEL, LOCKED_WORD, SET_BY_WORKSPACE, UNLOCKED_WORD, lockHelp } from './copy'
import { isLockedForMe, useLookEditor } from './look-editor'

function LockRow({ group }: { readonly group: LockableGroup }) {
  const editor = useLookEditor()
  const locked = editor.draft.locks[group]
  return (
    <SettingRow
      label={LOCK_LABEL} help={lockHelp(group)} readOnly={editor.readOnly} value={locked ? LOCKED_WORD : UNLOCKED_WORD}
      testId={`look-lock-${group}`}
      control={(ids) => (
        <>
          <span className="text-[12.5px] font-medium text-foreground">{locked ? LOCKED_WORD : UNLOCKED_WORD}</span>
          <Switch
            id={ids.controlId} aria-describedby={ids.helpId} checked={locked}
            onCheckedChange={(next) => editor.update((now) => setLock(now, group, next))}
          />
        </>
      )}
    />
  )
}

function SetByWorkspace() {
  return (
    <div className="flex pt-2" data-testid="look-set-by-workspace">
      <StateChip tone="info">{SET_BY_WORKSPACE}</StateChip>
    </div>
  )
}

export interface GroupCardProps {
  readonly group: LookGroup
  readonly opening: CardOpening
  /** The card's line, where the layer says something else (Density and motion in Workspace look). */
  readonly description?: string
  readonly summary?: ReactNode
  readonly children: ReactNode
}

export function GroupCard({ group, opening, description, summary, children }: GroupCardProps) {
  const editor = useLookEditor()
  const lockable = group !== 'density' && editor.layer === 'workspace'
  return (
    <SettingsCard
      title={GROUP_TITLES[group]} description={description ?? GROUP_LINES[group]} unsaved={editor.unsaved.includes(group)}
      summary={summary} testId={`look-group-${group}`} {...opening}
    >
      {isLockedForMe(editor, group) && <SetByWorkspace />}
      {lockable && <LockRow group={group as LockableGroup} />}
      {children}
    </SettingsCard>
  )
}
