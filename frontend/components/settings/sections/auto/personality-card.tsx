'use client'

/**
 * PRD-293 US-404 (PRD-55) — Auto's personality, as before: its mode (with the custom soul prompt when the mode is
 * Custom, and its rough size), its communication style, what it does when its heartbeat finds something, and the
 * channel it sends approvals to. Every edit waits for Save; a new soul is saved with the personality it belongs to.
 *
 * PRD-307 — for someone who may change it, "Versions and tests" opens the history, the test cases and the drafts of
 * what Auto's personality says. It starts with a soul typed here and not saved yet; while a ready personality waits for
 * Save, it waits too. After a version went live there, both rows are read again.
 */
import { useQueryClient } from '@tanstack/react-query'

import { PRESET_NOTE } from '@/components/prompts/copy'
import { VersionsAndTests } from '@/components/prompts/versions-and-tests'
import { ORCHESTRATOR_KEY } from '@/components/settings/models/use-default-model'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import {
  COMMUNICATION_STYLES, PERSONALITY_PRESETS, PROACTIVE_LEVELS,
} from '@/components/settings/orchestrator-settings-config'
import { AUTO_TARGET } from '@/lib/api/workspace-prompts'
import type { AutoSettingPath } from '@/lib/settings/auto-settings'
import { AutoCard } from './auto-card'
import { AutoRow, useAutoForm, useShown } from './auto-form-context'
import { AreaControl, Choice, SelectControl } from './controls'
import type { ChoiceOption } from './controls'
import { HELP, SOUL_PLACEHOLDER, soulSizeLine } from './copy'
import { channelLabel, useChannelOptions } from './use-channel-options'

type Presets = Readonly<Record<string, { readonly label: string; readonly description: string }>>

const CUSTOM = 'custom'
/** The two settings Auto's own words are in. */
const WORDS_PATHS: readonly AutoSettingPath[] = ['personality_mode', 'custom_soul']

function optionsOf(presets: Presets, withDescription = false): readonly ChoiceOption[] {
  return Object.entries(presets).map(([value, preset]) => ({
    value, label: withDescription ? `${preset.label} — ${preset.description}` : preset.label,
  }))
}

function labelIn(presets: Presets, value: string): string {
  return presets[value]?.label ?? value
}

function text(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

function SoulRow() {
  const form = useAutoForm()
  const soul = text(useShown('custom_soul'))
  return (
    <AutoRow
      path="custom_soul" help={HELP.customSoul} value={soul || null}
      control={(ids) => (
        <AreaControl ids={ids} value={soul} placeholder={SOUL_PLACEHOLDER} onChange={(next) => form.edit('custom_soul', next)} />
      )}
    >
      <span className="text-xs text-muted-foreground">{soulSizeLine(soul)}</span>
    </AutoRow>
  )
}

function PersonalityVersions({ mode }: { readonly mode: string }) {
  const form = useAutoForm()
  const client = useQueryClient()
  const soul = text(useShown('custom_soul'))
  const changed = WORDS_PATHS.some((path) => path in form.edits)
  const typed = changed && mode === CUSTOM && soul.trim() ? soul : null
  if (form.readOnly) return null
  const readAgain = () => {
    form.forget(WORDS_PATHS)
    void client.invalidateQueries({ queryKey: [...ORCHESTRATOR_KEY] })
  }
  return (
    <VersionsAndTests
      className="py-3" kind="agent_persona" target={AUTO_TARGET} unsavedWords={typed} held={changed && typed === null}
      note={mode === CUSTOM ? undefined : PRESET_NOTE} onChanged={readAgain}
    />
  )
}

function ChannelRow() {
  const form = useAutoForm()
  const channel = text(useShown('preferred_channel'))
  const options = useChannelOptions(!form.readOnly, channel)
  return (
    <AutoRow
      path="preferred_channel" help={HELP.channel} value={channel ? channelLabel(channel) : null}
      control={(ids) => (
        <SelectControl ids={ids} options={options} value={channel} onChange={(next) => form.edit('preferred_channel', next)} />
      )}
    />
  )
}

export function PersonalityCard({ opening }: { readonly opening: CardOpening }) {
  const form = useAutoForm()
  const mode = text(useShown('personality_mode'))
  const style = text(useShown('communication_style'))
  const proactive = text(useShown('proactive_level'))
  const summary = `${labelIn(PERSONALITY_PRESETS, mode)} · ${labelIn(COMMUNICATION_STYLES, style)}`
  return (
    <AutoCard id="personality" opening={opening} summary={summary}>
      <AutoRow
        path="personality_mode" help={PERSONALITY_PRESETS[mode]?.description ?? HELP.personality}
        value={labelIn(PERSONALITY_PRESETS, mode)}
        control={(ids) => (
          <Choice ids={ids} options={optionsOf(PERSONALITY_PRESETS)} value={mode} onChange={(next) => form.edit('personality_mode', next)} />
        )}
      />
      {mode === CUSTOM && <SoulRow />}
      <PersonalityVersions mode={mode} />
      <AutoRow
        path="communication_style" help={COMMUNICATION_STYLES[style]?.description ?? HELP.communication}
        value={labelIn(COMMUNICATION_STYLES, style)}
        control={(ids) => (
          <Choice ids={ids} options={optionsOf(COMMUNICATION_STYLES)} value={style} onChange={(next) => form.edit('communication_style', next)} />
        )}
      />
      <AutoRow
        path="proactive_level" help={HELP.proactive} value={labelIn(PROACTIVE_LEVELS, proactive)}
        control={(ids) => (
          <SelectControl ids={ids} options={optionsOf(PROACTIVE_LEVELS, true)} value={proactive} onChange={(next) => form.edit('proactive_level', next)} />
        )}
      />
      <ChannelRow />
    </AutoCard>
  )
}
