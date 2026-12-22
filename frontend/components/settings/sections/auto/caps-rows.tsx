'use client'

/**
 * PRD-293 US-404 (PRD-268 §6.9) — the limits on Auto acting on its own: the seven caps the settings route takes,
 * each at its value with the range the server accepts (a whole number no looser than the platform's, and the
 * shortest gap no longer than the longest). They are one part of the section's draft: Save sends only the caps
 * that changed; a value out of range holds the save and says so; a refused save keeps what was typed, to fix.
 * A reader sees each cap as text.
 */
import { useState } from 'react'

import { SettingRow } from '@/components/settings/parts/setting-row'
import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import { WORKSPACE_CATEGORY, settingAnchor } from '@/components/settings/shell/settings-register'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { useChangeProactiveSettings } from '@/hooks/use-proactive-settings'
import { CAP_NAMES, capBounds, capFits, capValues, changedCaps } from '@/lib/proactive/settings'
import type { CapDraft, CapName, ProactiveSettings } from '@/lib/proactive/settings'
import { NumberControl } from './controls'
import { CAPS_PART_LABEL, CAP_COPY, WHO_CAN_CHANGE, capRefusal, outOfRangeLine, rangeLine } from './copy'

const CAPS_PART_ID = 'proactive-caps'
const ACTING_AREA = 'acting'
const NO_DRAFT: CapDraft = {}

type Values = Readonly<Record<CapName, string>>

/** The first cap that does not fit, as the Save bar says it; null when every cap fits. */
function firstMisfit(values: Values, settings: ProactiveSettings): string | null {
  const name = CAP_NAMES.find((cap) => !capFits(cap, values, settings))
  return name ? capRefusal(CAP_COPY[name].label, capBounds(name, values, settings)) : null
}

interface CapRowProps {
  readonly name: CapName
  readonly values: Values
  readonly settings: ProactiveSettings
  readonly readOnly: boolean
  readonly onChange: (name: CapName, value: string) => void
}

function CapRow({ name, values, settings, readOnly, onChange }: CapRowProps) {
  const bounds = capBounds(name, values, settings)
  const fits = capFits(name, values, settings)
  const { label, note } = CAP_COPY[name]
  const help = fits ? [note, rangeLine(bounds)].filter(Boolean).join(' ') : outOfRangeLine(bounds)
  return (
    <SettingRow
      label={label} keyName={name} readOnly={readOnly} value={String(settings.caps[name])} testId={`proactive-cap-${name}`}
      lockedReason={readOnly ? WHO_CAN_CHANGE : undefined} id={settingAnchor(WORKSPACE_CATEGORY, `proactive.caps.${name}`)}
      help={<span className={fits ? undefined : 'text-destructive'}>{help}</span>}
      control={(ids) => <NumberControl ids={ids} value={values[name]} invalid={!fits} onChange={(next) => onChange(name, next)} />}
    />
  )
}

export function CapsRows({ settings, readOnly }: { readonly settings: ProactiveSettings; readonly readOnly: boolean }) {
  const change = useChangeProactiveSettings()
  const [draft, setDraft] = useState<CapDraft>(NO_DRAFT)
  const values = capValues(settings.caps, draft)
  const dirty = CAP_NAMES.some((name) => values[name] !== String(settings.caps[name]))
  useDraftPart({
    id: CAPS_PART_ID,
    area: dirty ? [ACTING_AREA] : [],
    label: CAPS_PART_LABEL,
    dirty,
    save: async () => {
      const misfit = firstMisfit(values, settings)
      if (misfit) throw new DraftRefusal(misfit)
      const sent = draft
      await change.mutateAsync({ caps: changedCaps(values, settings.caps) })
      setDraft((now) => editsSinceSave(now, sent))
    },
    discard: () => setDraft(NO_DRAFT),
  })
  const edit = (name: CapName, value: string) => setDraft((typed) => ({ ...typed, [name]: value }))
  return (
    <>
      {CAP_NAMES.map((name) => (
        <CapRow key={name} name={name} values={values} settings={settings} readOnly={readOnly} onChange={edit} />
      ))}
    </>
  )
}
