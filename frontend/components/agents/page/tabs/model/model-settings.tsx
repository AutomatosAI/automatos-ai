'use client'

/**
 * PRD-291 §4.4 — an API agent's five model settings. PRD-315 6.5: Temperature and Max output tokens have a card
 * each, and the Advanced card holds Top P, Frequency penalty and Presence penalty. The cards start closed, each
 * saying its value in one line. Each change goes to the page's settings form (`setModelConfig`); the page's Save
 * sends the model_config. A viewer reads the values as text. A session agent never gets here (D18).
 *
 * §4.9a: they are the Model tab's side column, at least 22rem wide: a row keeps its label and value on one
 * line, wrapping rather than overflowing when the label is long, and the track on its own line below.
 */
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardState } from '@/components/shared/fold/use-card-state'
import { InlineHelp } from '@/components/ui/help-tooltip'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import type { AgentModelConfig } from '../../draft/settings-draft'
import { ADVANCED_CARD } from './model-cards'
import { ADVANCED_LINE, ADVANCED_TITLE } from './model-copy'
import {
  ADVANCED_SETTINGS, OWN_CARD_SETTINGS, advancedLine, formatSetting, settingLine, settingValue, type ModelSetting,
} from './model-settings-model'
import { ReadOnlyValue } from '@/components/shared/page/page-parts'

interface SettingValueProps {
  readonly config: AgentModelConfig
  readonly canEdit: boolean
  readonly onChange: (key: string, value: unknown) => void
}

export interface ModelSettingsProps extends SettingValueProps {
  readonly cards: Pick<CardState, 'bind'>
  /** The cards that hold an edit not yet saved. */
  readonly unsaved: ReadonlySet<string>
}

interface SettingRowProps extends SettingValueProps {
  readonly setting: ModelSetting
  /** The card is the setting's own and carries its name. */
  readonly named?: boolean
}

function SettingRow({ setting, config, canEdit, onChange, named = false }: SettingRowProps) {
  const value = settingValue(config, setting)
  const id = `model-setting-${setting.key}`
  if (!canEdit) return <ReadOnlyValue label={setting.label} value={formatSetting(value, setting)} testId={id} />
  const help = <InlineHelp id={setting.helpId} size="sm" />
  return (
    <div className="min-w-0 space-y-2" data-testid={id}>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
        {named ? help : <Label htmlFor={id} className="flex min-w-0 items-center gap-1">{setting.label} {help}</Label>}
        <span className="text-sm text-muted-foreground">{formatSetting(value, setting)}</span>
      </div>
      <Slider
        id={id}
        aria-label={setting.label}
        value={[value]}
        onValueChange={([next]) => onChange(setting.key, next)}
        min={setting.min}
        max={setting.max}
        step={setting.step}
        className="w-full"
      />
    </div>
  )
}

export function ModelSettings({ cards, unsaved, ...row }: ModelSettingsProps) {
  return (
    <div className="flex flex-col gap-3" data-testid="model-settings">
      {OWN_CARD_SETTINGS.map((setting) => (
        <SettingsCard
          key={setting.key} title={setting.label} description={setting.hint} summary={settingLine(row.config, setting)}
          unsaved={unsaved.has(setting.key)} testId={`model-card-${setting.key}`} {...cards.bind(setting.key)}
        >
          <div className="pb-2"><SettingRow setting={setting} named {...row} /></div>
        </SettingsCard>
      ))}
      <SettingsCard
        title={ADVANCED_TITLE} description={ADVANCED_LINE} summary={advancedLine(row.config)}
        unsaved={unsaved.has(ADVANCED_CARD)} testId="model-card-advanced" {...cards.bind(ADVANCED_CARD)}
      >
        <div className="space-y-4 pb-2">
          {ADVANCED_SETTINGS.map((setting) => <SettingRow key={setting.key} setting={setting} {...row} />)}
        </div>
      </SettingsCard>
    </div>
  )
}
