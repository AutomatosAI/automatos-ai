'use client'

/**
 * PRD-293 US-405, §4.9, PRD-315 D1 — the operator's cards on Settings → Models, in one folded group at the foot of the
 * page, "For the whole install": the three tiers (the platform default for Auto, the system model, embeddings),
 * reranking, the install's provider keys, the model lists and the install's Azure deployments, each a folded card.
 * Closed, the group says which model Auto starts on and how many provider keys are set, or what did not load.
 *
 * The operator's right is the install's, not a workspace role, so these cards are never drawn read-only, also for
 * an operator who only reads this workspace. The tiers and reranking need the install's rows: while that read is
 * out the cards say so; when it failed, only they say so, with Retry, and the workspace's cards stay.
 */
import type { PlatformKeyStatus } from '@/components/settings/api-keys-types'
import type { ModelsSummaryAnswer } from '@/components/settings/models/models-summary'
import { FOR_THE_WHOLE_INSTALL } from '@/components/settings/parts/parts-copy'
import { InstallCard, SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardState } from '@/components/settings/parts/use-card-state'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { useProviderRegistry } from '@/hooks/use-provider-registry'
import type { ModelPolicy } from '@/lib/api/model-policy'
import { INSTALL_CARD_TITLE, INSTALL_GROUP_LINE, INSTALL_LOADING, INSTALL_ROWS_FAILED } from './copy'
import { InstallKeysCard } from './install-keys-card'
import { installSummary } from './install-summaries'
import { InstallAzureCard, ModelListsCard } from './model-lists-card'
import { INSTALL_GROUP, INSTALL_PARTS } from './models-cards'
import { NestedCards } from './nested-cards'
import { RerankCard } from './rerank-card'
import { TierCard } from './tier-card'
import { useInstallKeyWrites } from './use-install-key-writes'
import type { InstallKeyWrites } from './use-install-key-writes'
import type { InstallModels } from './use-install-models'
import { useUnsavedParts } from './use-unsaved-parts'
import type { UnsavedParts } from './use-unsaved-parts'

const NOTE_CLASS = 'm-0 py-4 text-[13px] leading-normal text-muted-foreground'

export interface InstallCardsProps {
  readonly install: InstallModels
  readonly policy: ModelPolicy
  readonly installKeys: PlatformKeyStatus['platform_keys']
  readonly installKeysFailed: boolean
  readonly retryInstallKeys: () => void
  readonly summary: ModelsSummaryAnswer | null
  readonly cards: CardState
}

type RowCardsProps = Omit<InstallCardsProps, 'summary'> & { readonly keys: InstallKeyWrites; readonly typed: UnsavedParts }

function RowCards({ install, policy, cards, ...rerank }: RowCardsProps) {
  const { rows } = install
  if (rows.state !== 'ready') {
    return (
      <InstallCard alwaysOpen title={INSTALL_CARD_TITLE} testId="install-rows-card">
        {rows.state === 'loading'
          ? <p role="status" className={NOTE_CLASS} data-testid="install-rows-loading">{INSTALL_LOADING}</p>
          : <div className="py-4"><LoadFailed message={INSTALL_ROWS_FAILED} onRetry={rows.retry} testId="install-rows-failed" /></div>}
      </InstallCard>
    )
  }
  const tier = { install, policy }
  return (
    <>
      <TierCard category="orchestrator_llm" rows={rows.rows.orchestrator_llm} opening={cards.bind(INSTALL_PARTS.orchestrator_llm)} {...tier} />
      <TierCard category="system_llm" rows={rows.rows.system_llm} opening={cards.bind(INSTALL_PARTS.system_llm)} {...tier} />
      <TierCard category="embeddings" rows={rows.rows.embeddings} opening={cards.bind(INSTALL_PARTS.embeddings)} {...tier} />
      <RerankCard rows={rows.rows.embeddings} install={install} opening={cards.bind(INSTALL_PARTS.reranking)} {...rerank} />
    </>
  )
}

export function InstallCards({ summary, ...props }: InstallCardsProps) {
  const { policy, installKeys, installKeysFailed, retryInstallKeys, cards } = props
  const registry = useProviderRegistry()
  const keys = useInstallKeyWrites()
  const typed = useUnsavedParts()
  const { dirtyAreas } = useDraft()
  return (
    <SettingsCard
      title={FOR_THE_WHOLE_INSTALL} description={INSTALL_GROUP_LINE} testId="install-group"
      summary={installSummary({ rows: props.install.rows, registry, installKeys, installKeysFailed })}
      unsaved={dirtyAreas.length > 0 || typed.unsaved.length > 0} {...cards.bind(INSTALL_GROUP)}
    >
      <NestedCards>
        <RowCards {...props} keys={keys} typed={typed} />
        <InstallKeysCard policy={policy} registry={registry} installKeys={installKeys} failed={installKeysFailed}
          retry={retryInstallKeys} keys={keys} typed={typed} opening={cards.bind(INSTALL_PARTS.keys)} />
        <ModelListsCard answer={summary} opening={cards.bind(INSTALL_PARTS.lists)} />
        <InstallAzureCard typed={typed} opening={cards.bind(INSTALL_PARTS.azure)} />
      </NestedCards>
    </SettingsCard>
  )
}
