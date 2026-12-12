'use client'

/**
 * PRD-301 §4.1, §4.7, D8, D9 (US-302) — Density and motion: compact, standard or roomy controls; full, reduced or
 * no motion. Always the person's own: never locked. In Workspace look they are the workspace's default, which a
 * member may change for themselves.
 */
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { Choice } from '@/components/settings/sections/auto/controls'
import { DENSITIES, MOTIONS } from '@/lib/studio-look/contract'
import type { Density, Motion } from '@/lib/studio-look/contract'
import { setDensity, setMotion } from '@/lib/studio-look/draft'
import { DENSITY_LABEL, DENSITY_LABELS, DENSITY_WORKSPACE_LINE, MOTION_LABEL, MOTION_LABELS } from './copy'
import { GroupCard } from './group-card'
import { isGroupReadOnly, useLookEditor } from './look-editor'

const DENSITY_OPTIONS = DENSITIES.map((density) => ({ value: density, label: DENSITY_LABELS[density] }))
const MOTION_OPTIONS = MOTIONS.map((motion) => ({ value: motion, label: MOTION_LABELS[motion] }))

export function DensityCard({ opening }: { readonly opening: CardOpening }) {
  const editor = useLookEditor()
  const readOnly = isGroupReadOnly(editor, 'density')
  const { density, motion } = editor.draft.look
  return (
    <GroupCard
      group="density" opening={opening} summary={`${DENSITY_LABELS[density]}, ${MOTION_LABELS[motion]}`}
      description={editor.layer === 'workspace' ? DENSITY_WORKSPACE_LINE : undefined}
    >
      <SettingRow
        label={DENSITY_LABEL} readOnly={readOnly} value={DENSITY_LABELS[density]} testId="look-density"
        control={(ids) => (
          <Choice ids={ids} options={DENSITY_OPTIONS} value={density}
            onChange={(next) => editor.update((now) => setDensity(now, next as Density))} />
        )}
      />
      <SettingRow
        label={MOTION_LABEL} readOnly={readOnly} value={MOTION_LABELS[motion]} testId="look-motion"
        control={(ids) => (
          <Choice ids={ids} options={MOTION_OPTIONS} value={motion}
            onChange={(next) => editor.update((now) => setMotion(now, next as Motion))} />
        )}
      />
    </GroupCard>
  )
}
