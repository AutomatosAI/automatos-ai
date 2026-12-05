'use client'

/**
 * PRD-293 US-405 (PRD-287 §4.4) — the install's three tiers, each a card "For the whole install": the platform
 * default for Auto and the system model (the model, then temperature and max tokens), and embeddings (provider,
 * model, dimensions, chunk size, cache folder). A tier's model is the closed model field, so only a model the
 * catalogue lists is saved; a pick writes the tier's `model` and `provider` rows together.
 *
 * Every row says where its value comes from; a row the environment holds is locked with that reason. Edits wait
 * for the section's Save; the card says Unsaved meanwhile, and Changed while a row is set here.
 */
import { ModelField } from '@/components/models/model-field'
import type { ModelPurpose } from '@/components/models/model-types'
import { LOCKED_BY_ENVIRONMENT } from '@/components/settings/parts/parts-copy'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { InstallCard } from '@/components/settings/parts/settings-card'
import { SourceChip } from '@/components/settings/parts/source-chip'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import type { SystemSetting } from '@/lib/api/system-settings'
import { INSTALL_AREA_LABELS, INSTALL_ROW_MISSING, TIER_DESCRIPTIONS, TIER_MODEL_LABEL } from './copy'
import {
  EMBEDDING_KEYS, MODEL_KEY, PROVIDER_KEY, TIER_VALUE_KEYS, lockedByEnvironment, rowOf, valueSourceOf,
} from './install-rows'
import type { ModelCategory, TierCategory } from './install-rows'
import { InstallValueRow } from './install-value-row'
import { useCardDraft } from './use-card-draft'
import type { CardDraft } from './use-card-draft'
import type { InstallModels } from './use-install-models'

const PURPOSES: Readonly<Record<TierCategory, ModelPurpose>> = { orchestrator_llm: 'auto', system_llm: 'list' }
const NOTE_CLASS = 'm-0 py-4 text-[13px] leading-normal text-muted-foreground'

interface TierRowsProps {
  readonly category: ModelCategory
  readonly rows: readonly SystemSetting[]
  readonly draft: CardDraft
  readonly install: InstallModels
}

function TierModelRow({ category, rows, draft, install }: TierRowsProps & { readonly category: TierCategory }) {
  const reset = useInstantSave()
  const model = rowOf(rows, MODEL_KEY)
  const provider = rowOf(rows, PROVIDER_KEY)
  if (!model || !provider) return null
  const locked = lockedByEnvironment(model) || lockedByEnvironment(provider)
  const resetBoth = async () => {
    await install.resetRow(category, MODEL_KEY)
    await install.resetRow(category, PROVIDER_KEY)
  }
  return (
    <SettingRow
      label={TIER_MODEL_LABEL} help={model.help ?? undefined} keyName={MODEL_KEY} readOnly={locked}
      value={draft.valueOf(model)} lockedReason={locked ? LOCKED_BY_ENVIRONMENT : undefined}
      testId={`install-row-${category}-${MODEL_KEY}`}
      marks={<SourceChip source={valueSourceOf(model)} label={TIER_MODEL_LABEL}
        onReset={locked ? undefined : () => { void reset.run(resetBoth) }} />}
      control={(
        <ModelField label={TIER_MODEL_LABEL} purpose={PURPOSES[category]}
          value={{ model_id: draft.valueOf(model), provider: draft.valueOf(provider) }}
          onChange={(modelId, serving) => { draft.set(MODEL_KEY, modelId); draft.set(PROVIDER_KEY, serving) }} />
      )}
    >
      <RefusedLine save={reset} />
    </SettingRow>
  )
}

function ValueRows({ category, rows, draft, install, keys }: TierRowsProps & { readonly keys: readonly string[] }) {
  return (
    <>
      {keys.map((key) => rowOf(rows, key)).filter((row): row is SystemSetting => row !== undefined).map((row) => (
        <InstallValueRow key={row.key} row={row} value={draft.valueOf(row)} onChange={(next) => draft.set(row.key, next)}
          onReset={() => install.resetRow(category, row.key)} />
      ))}
    </>
  )
}

function CardRows(props: TierRowsProps) {
  const { category, rows } = props
  if (rows.length === 0) return <p className={NOTE_CLASS} data-testid="install-row-missing">{INSTALL_ROW_MISSING}</p>
  if (category === 'embeddings') return <ValueRows {...props} keys={EMBEDDING_KEYS} />
  return (
    <>
      <TierModelRow {...props} category={category} />
      <ValueRows {...props} keys={TIER_VALUE_KEYS} />
    </>
  )
}

export interface TierCardProps {
  readonly category: ModelCategory
  readonly rows: readonly SystemSetting[]
  readonly install: InstallModels
}

/** The keys a card draws; reranking's rows sit in the embeddings category but have their own card. */
function shownKeys(category: ModelCategory): readonly string[] {
  return category === 'embeddings' ? EMBEDDING_KEYS : [MODEL_KEY, PROVIDER_KEY, ...TIER_VALUE_KEYS]
}

export function TierCard({ category, rows, install }: TierCardProps) {
  const label = INSTALL_AREA_LABELS[category]
  const shown = rows.filter((row) => shownKeys(category).includes(row.key))
  const draft = useCardDraft({ area: category, label, rows: shown, saveRows: install.saveRows })
  const { dirtyAreas } = useDraft()
  return (
    <InstallCard
      alwaysOpen title={label} description={TIER_DESCRIPTIONS[category]} testId={`install-card-${category}`}
      unsaved={dirtyAreas.includes(category)} changed={shown.some((row) => valueSourceOf(row) === 'set_here')}
    >
      <CardRows category={category} rows={shown} draft={draft} install={install} />
    </InstallCard>
  )
}
