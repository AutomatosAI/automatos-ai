'use client'

/**
 * PRD-293 US-405 (PRD-287 §4.4) — the install's three tiers, each a card "For the whole install": the platform
 * default for Auto and the system model (the model, then temperature and max tokens), and embeddings (provider,
 * model, dimensions, chunk size, cache folder). A tier's model is the closed model field, so only a model the
 * catalogue lists is saved; a pick writes the tier's `model` and `provider` rows together.
 *
 * Every row says where its value comes from; a row the environment holds is locked with that reason. Under the
 * install's model lock each card says so, as the old tier card did, and the embeddings card holds its provider and
 * model at the lock's, locked with the reason. Edits wait for the section's Save; the card says Unsaved meanwhile,
 * and Changed while a row is set here. Closed, a card says the provider, the model and one more value (PRD-315 1.1).
 *
 * The platform default is a different value from this workspace's Default model, so it is changed here and its line
 * says so, with a link to the other card (PRD-315 1.5).
 */
import type { ReactNode } from 'react'

import { ModelField } from '@/components/models/model-field'
import type { ModelPurpose } from '@/components/models/model-types'
import { ModelPolicyNotice } from '@/components/settings/ModelPolicyNotice'
import { LOCKED_BY_ENVIRONMENT } from '@/components/settings/parts/parts-copy'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { InstallCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { SourceChip } from '@/components/settings/parts/source-chip'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import type { ModelPolicy } from '@/lib/api/model-policy'
import type { SystemSetting } from '@/lib/api/system-settings'
import { MODELS_DEFAULT_ANCHOR } from '@/lib/settings/models-links'
import {
  DEFAULT_TITLE, INSTALL_AREA_LABELS, INSTALL_ROW_MISSING, NOT_THE_DEFAULT_MODEL, TIER_DESCRIPTIONS, TIER_MODEL_LABEL,
} from './copy'
import {
  EMBEDDING_KEYS, MODEL_KEY, PROVIDER_KEY, TIER_VALUE_KEYS, lockedByEnvironment, rowOf, valueSourceOf,
} from './install-rows'
import type { ModelCategory, TierCategory } from './install-rows'
import { tierSummary } from './install-summaries'
import { InstallValueRow } from './install-value-row'
import { embeddingRowLocks } from './policy-locks'
import type { RowLock } from './policy-locks'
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
  /** The rows the install's model lock holds, by key. */
  readonly locks: Readonly<Record<string, RowLock>>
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
  // One row for the tier's two settings: a link to its provider lands on the row too.
  return (
    <div id={settingAnchor(category, PROVIDER_KEY)}>
      <SettingRow
        id={settingAnchor(category, MODEL_KEY)}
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
    </div>
  )
}

function ValueRows({ category, rows, draft, install, keys, locks }: TierRowsProps & { readonly keys: readonly string[] }) {
  return (
    <>
      {keys.map((key) => rowOf(rows, key)).filter((row): row is SystemSetting => row !== undefined).map((row) => (
        <InstallValueRow key={row.key} row={row} value={draft.valueOf(row)} onChange={(next) => draft.set(row.key, next)}
          onReset={() => install.resetRow(category, row.key)} lock={locks[row.key]} />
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
  readonly policy: ModelPolicy
  readonly opening: CardOpening
}

const NO_LOCKS: Readonly<Record<string, RowLock>> = {}

/** The keys a card draws; reranking's rows sit in the embeddings category but have their own card. */
function shownKeys(category: ModelCategory): readonly string[] {
  return category === 'embeddings' ? EMBEDDING_KEYS : [MODEL_KEY, PROVIDER_KEY, ...TIER_VALUE_KEYS]
}

/** The card's line; the platform default's also says where this workspace's own model is changed. */
function tierLine(category: ModelCategory): ReactNode {
  if (category !== 'orchestrator_llm') return TIER_DESCRIPTIONS[category]
  return (
    <>
      {TIER_DESCRIPTIONS[category]} {NOT_THE_DEFAULT_MODEL}{' '}
      {/* Above the header's button, which covers the whole header. */}
      <a href={`#${MODELS_DEFAULT_ANCHOR}`} className="relative z-10 font-medium text-foreground underline underline-offset-2">{DEFAULT_TITLE}</a>.
    </>
  )
}

export function TierCard({ category, rows, install, policy, opening }: TierCardProps) {
  const label = INSTALL_AREA_LABELS[category]
  const shown = rows.filter((row) => shownKeys(category).includes(row.key))
  const draft = useCardDraft({ area: category, label, rows: shown, saveRows: install.saveRows })
  const { dirtyAreas } = useDraft()
  const locks = category === 'embeddings' ? embeddingRowLocks(policy) : NO_LOCKS
  const inUse = (row: SystemSetting) => locks[row.key]?.value ?? draft.valueOf(row)
  return (
    <InstallCard
      title={label} description={tierLine(category)} summary={tierSummary(category, shown, inUse)} {...opening}
      testId={`install-card-${category}`}
      unsaved={dirtyAreas.includes(category)} changed={shown.some((row) => valueSourceOf(row) === 'set_here')}
    >
      <ModelPolicyNotice locked={policy.locked} policy={policy} className="my-3" />
      <CardRows category={category} rows={shown} draft={draft} install={install} locks={locks} />
    </InstallCard>
  )
}
