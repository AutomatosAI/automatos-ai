'use client'

/**
 * PRD-291 §4.4 — an API agent's five model settings: Temperature, Max output tokens, then under Advanced
 * Top P, Frequency penalty and Presence penalty. Each change goes to the page's settings form
 * (`setModelConfig`); the page's Save sends the model_config. A viewer reads the values as text.
 * A session agent never gets here (D18).
 *
 * §4.9a: they are the Model tab's side column, at least 22rem wide: a row keeps its label and value on one
 * line, wrapping rather than overflowing when the label is long, and the track on its own line below.
 */
import { InlineHelp } from '@/components/ui/help-tooltip'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import type { AgentModelConfig } from '../../draft/settings-draft'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { ADVANCED_TITLE } from './model-copy'
import { MODEL_SETTINGS, formatSetting, settingValue, type ModelSetting } from './model-settings-model'
import { ReadOnlyValue } from '@/components/shared/page/page-parts'

export interface ModelSettingsProps {
  readonly config: AgentModelConfig
  readonly canEdit: boolean
  readonly onChange: (key: string, value: unknown) => void
}

interface SettingRowProps extends ModelSettingsProps {
  readonly setting: ModelSetting
}

function SettingRow({ setting, config, canEdit, onChange }: SettingRowProps) {
  const value = settingValue(config, setting)
  const id = `model-setting-${setting.key}`
  if (!canEdit) return <ReadOnlyValue label={setting.label} value={formatSetting(value, setting)} testId={id} />
  return (
    <div className="min-w-0 space-y-2" data-testid={id}>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
        <Label htmlFor={id} className="flex min-w-0 items-center gap-1">
          {setting.label} <InlineHelp id={setting.helpId} size="sm" />
        </Label>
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
      {setting.hint && <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{setting.hint}</p>}
    </div>
  )
}

export function ModelSettings(props: ModelSettingsProps) {
  const basic = MODEL_SETTINGS.filter((setting) => !setting.advanced)
  const advanced = MODEL_SETTINGS.filter((setting) => setting.advanced)
  return (
    <div className="space-y-6" data-testid="model-settings">
      {basic.map((setting) => <SettingRow key={setting.key} setting={setting} {...props} />)}
      <div className="space-y-4 border-t border-border/50 pt-4">
        <h4 className="text-sm font-medium text-foreground">{ADVANCED_TITLE}</h4>
        {advanced.map((setting) => <SettingRow key={setting.key} setting={setting} {...props} />)}
      </div>
    </div>
  )
}
