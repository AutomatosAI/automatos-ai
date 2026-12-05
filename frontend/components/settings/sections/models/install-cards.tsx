'use client'

/**
 * PRD-293 US-405, §4.9 — the operator's cards on Settings → Models, each "For the whole install", drawn after the
 * workspace's cards: the three tiers (the platform default for Auto, the system model, embeddings), reranking,
 * the install's provider keys, the model lists and the install's Azure deployments.
 *
 * The operator's right is the install's, not a workspace role, so these cards are never drawn read-only, also for
 * an operator who only reads this workspace. The tiers and reranking need the install's rows: while that read is
 * out the cards say so; when it failed, only they say so, with Retry, and the workspace's cards stay.
 */
import type { PlatformKeyStatus } from '@/components/settings/api-keys-types'
import type { ModelsSummaryAnswer } from '@/components/settings/models/models-summary'
import { InstallCard } from '@/components/settings/parts/settings-card'
import { LoadFailed } from '@/components/shared/page/page-parts'
import type { ModelPolicy } from '@/lib/api/model-policy'
import { INSTALL_CARD_TITLE, INSTALL_LOADING, INSTALL_ROWS_FAILED } from './copy'
import { InstallKeysCard } from './install-keys-card'
import { InstallAzureCard, ModelListsCard } from './model-lists-card'
import { RerankCard } from './rerank-card'
import { TierCard } from './tier-card'
import { useInstallKeyWrites } from './use-install-key-writes'
import type { InstallModels } from './use-install-models'

const NOTE_CLASS = 'm-0 py-4 text-[13px] leading-normal text-muted-foreground'

export interface InstallCardsProps {
  readonly install: InstallModels
  readonly policy: ModelPolicy
  readonly installKeys: PlatformKeyStatus['platform_keys']
  readonly installKeysFailed: boolean
  readonly retryInstallKeys: () => void
  readonly summary: ModelsSummaryAnswer | null
}

function RowCards({ install, policy, ...keyRead }: Omit<InstallCardsProps, 'summary'>) {
  const keys = useInstallKeyWrites()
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
  return (
    <>
      <TierCard category="orchestrator_llm" rows={rows.rows.orchestrator_llm} install={install} policy={policy} />
      <TierCard category="system_llm" rows={rows.rows.system_llm} install={install} policy={policy} />
      <TierCard category="embeddings" rows={rows.rows.embeddings} install={install} policy={policy} />
      <RerankCard
        rows={rows.rows.embeddings} install={install} keys={keys} installKeys={keyRead.installKeys}
        installKeysFailed={keyRead.installKeysFailed} retryInstallKeys={keyRead.retryInstallKeys}
      />
    </>
  )
}

export function InstallCards(props: InstallCardsProps) {
  const keys = useInstallKeyWrites()
  return (
    <>
      <RowCards install={props.install} policy={props.policy} installKeys={props.installKeys} installKeysFailed={props.installKeysFailed}
        retryInstallKeys={props.retryInstallKeys} />
      <InstallKeysCard policy={props.policy} installKeys={props.installKeys} failed={props.installKeysFailed}
        retry={props.retryInstallKeys} keys={keys} />
      <ModelListsCard answer={props.summary} />
      <InstallAzureCard />
    </>
  )
}
