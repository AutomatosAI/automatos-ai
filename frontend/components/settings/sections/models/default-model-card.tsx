'use client'

/**
 * PRD-293 US-405 (PRD-287 §4.5, D23) — the default model: the model Auto runs on in this workspace, drawn with the
 * closed model field, saved at once. While it differs from the install's default the row says Changed, with Reset
 * to the install's default. An owner or admin changes it; anyone else reads it, with who can change it.
 *
 * The install's model policy may restrict the models on offer (US-216): the field offers only the models allowed,
 * and the row says why under it.
 *
 * It is the one place on the page to change the model Auto runs on here (PRD-315 1.5): it is always open, and the
 * lines elsewhere that name that model link to it (`#model-default`).
 */
import { ModelField } from '@/components/models/model-field'
import { ChangedMark } from '@/components/settings/parts/chips'
import { RefusedLine, SavedWord } from '@/components/settings/parts/save-status'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { LoadFailed } from '@/components/shared/page/page-parts'
import type { ModelPolicy } from '@/lib/api/model-policy'
import { MODELS_DEFAULT_ANCHOR } from '@/lib/settings/models-links'
import {
  DEFAULT_DESCRIPTION, DEFAULT_FAILED, DEFAULT_LABEL, DEFAULT_TITLE, FOLLOWS_DEFAULT, LOADING_DEFAULT, MANAGERS_ONLY,
} from './copy'
import { lockOf } from './policy-locks'
import { useAutoModel } from './use-auto-model'
import type { AutoModel } from './use-auto-model'

const NOTE_CLASS = 'm-0 py-4 text-[13px] leading-normal text-muted-foreground'

interface RowProps {
  readonly model: AutoModel
  readonly readOnly: boolean
  readonly policy: ModelPolicy
}

function DefaultModelRow({ model, readOnly, policy }: RowProps) {
  const save = useInstantSave()
  const { installDefault } = model
  const restricted = lockOf(policy, 'model') ?? lockOf(policy, 'provider')
  const shown = model.route?.model_id ?? FOLLOWS_DEFAULT
  return (
    <SettingRow
      label={DEFAULT_LABEL} readOnly={readOnly} value={shown} testId="default-model-row"
      lockedReason={readOnly ? MANAGERS_ONLY : undefined}
      marks={!readOnly && !model.follows && installDefault ? (
        <ChangedMark label={DEFAULT_LABEL} onReset={() => { void save.run(() => model.save(installDefault)) }} />
      ) : <SavedWord save={save} />}
      control={(
        <ModelField
          label={DEFAULT_LABEL} purpose="auto" followsInstallDefault={model.follows} disabled={save.phase === 'saving'}
          value={{ model_id: model.route?.model_id ?? null, provider: model.route?.provider ?? null }}
          onChange={(modelId, provider) => { void save.run(() => model.save({ model_id: modelId, provider })) }}
        />
      )}
    >
      {restricted && <p className="m-0 text-xs text-muted-foreground" data-testid="default-model-restricted">{restricted}</p>}
      <RefusedLine save={save} />
    </SettingRow>
  )
}

function DefaultModelBody({ readOnly, policy }: Omit<RowProps, 'model'>) {
  const model = useAutoModel()
  if (model.state === 'loading') return <p role="status" className={NOTE_CLASS}>{LOADING_DEFAULT}</p>
  if (model.state === 'failed') {
    return <div className="py-4"><LoadFailed message={DEFAULT_FAILED} onRetry={model.retry} testId="default-model-failed" /></div>
  }
  return <DefaultModelRow model={model} readOnly={readOnly} policy={policy} />
}

export function DefaultModelCard({ readOnly, policy }: Omit<RowProps, 'model'>) {
  return (
    <SettingsCard alwaysOpen id={MODELS_DEFAULT_ANCHOR} title={DEFAULT_TITLE} description={DEFAULT_DESCRIPTION} testId="default-model">
      <DefaultModelBody readOnly={readOnly} policy={policy} />
    </SettingsCard>
  )
}
