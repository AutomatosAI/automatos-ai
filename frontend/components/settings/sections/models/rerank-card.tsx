'use client'

/**
 * PRD-293 US-405, US-111 — Reranking, "For the whole install": one switch (`embeddings.rerank_enabled`, on by
 * default) saved at once and marked as set here, the rerank model (saved with the section's Save), and the install's Cohere key, saved on
 * its own through the install's key route and used on the next call. The key is Set or Not set, never shown.
 *
 * Whether the install holds the key is its own read: when it failed, only the key's row says so, with Retry.
 * Closed, the card says the switch, the model and whether the key is set, and "Unsaved" for a key typed and not saved.
 */
import { LOCKED_BY_ENVIRONMENT } from '@/components/settings/parts/parts-copy'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { SecretField } from '@/components/settings/parts/secret-field'
import { InstallCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { SourceChip } from '@/components/settings/parts/source-chip'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import type { PlatformKeyStatus } from '@/components/settings/api-keys-types'
import type { SystemSetting } from '@/lib/api/system-settings'
import {
  COHERE_KEY_FAILED, COHERE_KEY_HELP, COHERE_KEY_LABEL, INSTALL_AREA_LABELS, RERANK_DESCRIPTION, RERANK_HELP,
} from './copy'
import {
  RERANK_ENABLED_KEY, RERANK_MODEL_KEY, isOn, lockedByEnvironment, rowLabel, rowOf, storedSwitch, valueSourceOf,
} from './install-rows'
import { rerankSummary } from './install-summaries'
import { InstallValueRow } from './install-value-row'
import { useCardDraft } from './use-card-draft'
import { COHERE_PROVIDER } from './use-install-key-writes'
import type { InstallKeyWrites } from './use-install-key-writes'
import type { InstallModels } from './use-install-models'
import { useTypedReport } from './use-unsaved-parts'
import type { UnsavedParts } from './use-unsaved-parts'

const RERANK_AREA = 'reranking'

export interface RerankCardProps {
  /** The `embeddings` category's rows. */
  readonly rows: readonly SystemSetting[]
  readonly install: InstallModels
  readonly installKeys: PlatformKeyStatus['platform_keys']
  readonly installKeysFailed: boolean
  readonly retryInstallKeys: () => void
  readonly keys: InstallKeyWrites
  readonly typed: UnsavedParts
  readonly opening: CardOpening
}

function RerankSwitch({ row, install }: { readonly row: SystemSetting; readonly install: InstallModels }) {
  const reset = useInstantSave()
  const locked = lockedByEnvironment(row)
  const label = rowLabel(row)
  return (
    <>
      <SwitchRow
        id={settingAnchor(row.category, row.key)} label={label} help={row.help ?? RERANK_HELP} checked={isOn(row)}
        testId="rerank-switch"
        lockedReason={locked ? LOCKED_BY_ENVIRONMENT : undefined}
        marks={<SourceChip source={valueSourceOf(row)} label={label}
          onReset={locked ? undefined : () => { void reset.run(() => install.resetRow('embeddings', RERANK_ENABLED_KEY)) }} />}
        onSave={(next) => install.saveRows([{ id: row.id, value: storedSwitch(next), set_here: true }])}
      />
      <RefusedLine save={reset} />
    </>
  )
}

function CohereKey(props: Pick<RerankCardProps, 'installKeys' | 'installKeysFailed' | 'retryInstallKeys' | 'keys' | 'typed'>) {
  const onTyped = useTypedReport(props.typed.report, COHERE_PROVIDER)
  if (props.installKeysFailed) {
    return (
      <div className="py-4">
        <LoadFailed message={COHERE_KEY_FAILED} onRetry={props.retryInstallKeys} testId="cohere-key-failed" />
      </div>
    )
  }
  return (
    <SecretField
      label={COHERE_KEY_LABEL} help={COHERE_KEY_HELP} isSet={props.installKeys[COHERE_PROVIDER]?.configured === true}
      onSave={(value) => props.keys.save(COHERE_PROVIDER, value)} onRemove={() => props.keys.remove(COHERE_PROVIDER)} onTyped={onTyped}
      testId="cohere-key"
    />
  )
}

export function RerankCard(props: RerankCardProps) {
  const { rows, install } = props
  const enabled = rowOf(rows, RERANK_ENABLED_KEY)
  const model = rowOf(rows, RERANK_MODEL_KEY)
  const shown = model ? [model] : []
  const draft = useCardDraft({ area: RERANK_AREA, label: INSTALL_AREA_LABELS.reranking, rows: shown, saveRows: install.saveRows })
  const { dirtyAreas } = useDraft()
  return (
    <InstallCard
      title={INSTALL_AREA_LABELS.reranking} description={RERANK_DESCRIPTION} testId="install-card-reranking"
      summary={rerankSummary({ rows, valueOf: draft.valueOf, installKeys: props.installKeys, installKeysFailed: props.installKeysFailed })}
      unsaved={dirtyAreas.includes(RERANK_AREA) || props.typed.unsaved.includes(COHERE_PROVIDER)} {...props.opening}
    >
      {enabled && <RerankSwitch row={enabled} install={install} />}
      {model && (
        <InstallValueRow row={model} value={draft.valueOf(model)} onChange={(next) => draft.set(model.key, next)}
          onReset={() => install.resetRow('embeddings', RERANK_MODEL_KEY)} />
      )}
      <CohereKey {...props} />
    </InstallCard>
  )
}
