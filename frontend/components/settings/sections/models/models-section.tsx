'use client'

/**
 * PRD-293 US-405 — Settings → Models (Workspace). Top to bottom:
 *
 * 1. the agents that cannot run, drawn only when there are any, each with its reason and its fix;
 * 2. the default model, the model Auto runs on (`#model-default`);
 * 3. the workspace's own providers, one card each: the workspace's key (a secret, saved on its own), the fields it
 *    carries, "Use my key", the key's check, your own server's models and Azure's deployments;
 * 4. "Add a provider": the providers the workspace does not use yet, each the same card inside it;
 * 5. the limit to chosen models (`#model-limit`);
 * 6. every model the popup lists, to read and search (`?model=` opens one for an owner or admin; a reader is not
 *    taken into a model's details by a link, as they can open none from the list either);
 * 7. for the operator, one group "For the whole install": the three tiers, reranking, the install's keys, the
 *    model lists and the install's Azure deployments.
 *
 * The first two stay open: one is an alarm, the other the setting most people come for. Every other card starts
 * closed with one line saying what it holds, and stays as the person left it in this browser (PRD-315 1.1, 1.10).
 *
 * The section's first read is the workspace's keys, its "use my key" switches and the model policy: its loading
 * shape, or its failed card with Retry and no form. Owners and admins change the workspace's part; editors and
 * viewers read every row with who can change it, and get no buttons and no Save bar (D29). The operator's cards
 * are the install's, a right separate from the workspace role, so an operator who only reads this workspace still
 * uses them. Only the install's rows take part in Save; every key, switch and the default model save on their own.
 */
import { useMemo } from 'react'
import { useSearchParams } from 'next/navigation'

import { CannotRunSection } from '@/components/settings/models/agents/cannot-run-section'
import { AllModelsSection } from '@/components/settings/models/all-models-section'
import { usableCount } from '@/components/settings/models/models-summary'
import { useModelsSummary } from '@/components/settings/models/use-models-summary'
import type { ModelsSummary } from '@/components/settings/models/use-models-summary'
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { OpenCloseAll } from '@/components/settings/parts/settings-card'
import { useCardState } from '@/components/settings/parts/use-card-state'
import type { CardState } from '@/components/settings/parts/use-card-state'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { useProviderRegistry } from '@/hooks/use-provider-registry'
import { MODELS_MODEL_PARAM } from '@/lib/settings/models-links'
import { INSTALL_AREA_LABELS, SUMMARY_FAILED, modelsFromProviders } from './copy'
import { DefaultModelCard } from './default-model-card'
import { InstallCards } from './install-cards'
import { LimitCard } from './limit-card'
import { ALL_MODELS_CARD, LIMIT_CARD, MODELS_CARDS, modelsCardIds } from './models-cards'
import { ModelsSide } from './models-side'
import { ProviderCards } from './provider-cards'
import { useInstallModels } from './use-install-models'
import type { InstallModels } from './use-install-models'
import { useModelsRead } from './use-models-read'

/** The operator's cards whose rows take part in Save, one area each. */
const INSTALL_AREAS: readonly DraftArea[] = Object.entries(INSTALL_AREA_LABELS).map(([id, label]) => ({ id, label }))
const LOADING_CARDS: LoadingCards = { main: 3, side: 3 }
const OPERATOR_LOADING_CARDS: LoadingCards = { main: 6, side: 4 }

interface ModelsFrameProps {
  readonly readOnly: boolean
  /** The operator's writes; null when the person is not the operator. */
  readonly install: InstallModels | null
}

/** The section's cards, closed until the person opens them, kept as they were left. */
function useModelsCards(runsTheInstall: boolean): CardState {
  const registry = useProviderRegistry()
  const ids = useMemo(() => modelsCardIds(registry, runsTheInstall), [registry, runsTheInstall])
  return useCardState(ids, 'closed', MODELS_CARDS)
}

/** The closed line of All models: "513 models from 4 providers", or that it could not be read. */
function allModelsLine({ answer, failed }: ModelsSummary): string | undefined {
  if (!answer) return failed ? SUMMARY_FAILED : undefined
  const { models, providers } = usableCount(answer)
  return modelsFromProviders(models, providers)
}

function ModelsFrame({ readOnly, install }: ModelsFrameProps) {
  const cards = useModelsCards(install !== null)
  const models = useModelsRead()
  const summary = useModelsSummary()
  const asked = useSearchParams()?.get(MODELS_MODEL_PARAM) ?? null
  const linkedModel = readOnly ? null : asked
  const { keys, policy } = models
  const ready = models.read.state === 'ready' && keys !== undefined && policy !== undefined
  const main = ready ? (
    <>
      <CannotRunSection canMove={!readOnly} canManage={!readOnly} />
      <DefaultModelCard readOnly={readOnly} policy={policy} />
      <OpenCloseAll cards={cards} />
      <ProviderCards keys={keys} policy={policy} ownKeyOn={models.ownKeyOn} installKeys={models.installKeys}
        groups={summary.answer?.provider_groups ?? null} settled={!summary.loading} readOnly={readOnly} cards={cards} />
      <LimitCard readOnly={readOnly} summary={summary.answer} opening={cards.bind(LIMIT_CARD)} />
      <AllModelsSection linkedModel={linkedModel} summary={allModelsLine(summary)} opening={cards.bind(ALL_MODELS_CARD)} />
      {install && (
        <InstallCards install={install} policy={policy} cards={cards} installKeys={models.installKeys}
          installKeysFailed={models.installKeysFailed} retryInstallKeys={models.retryInstallKeys} summary={summary.answer} />
      )}
    </>
  ) : null
  return (
    <SectionFrame
      section="models"
      areas={install ? INSTALL_AREAS : undefined}
      readOnly={readOnly && !install}
      read={models.read}
      loadingCards={install ? OPERATOR_LOADING_CARDS : LOADING_CARDS}
      main={main}
      side={ready ? <ModelsSide summary={summary} install={install} /> : null}
    />
  )
}

/** The operator's view: the install's rows are read only here, as their route is the operator's. */
function OperatorModels({ readOnly }: { readonly readOnly: boolean }) {
  const install = useInstallModels()
  return <ModelsFrame readOnly={readOnly} install={install} />
}

export function ModelsSection({ isOperator, readOnly }: SectionBodyProps) {
  return isOperator ? <OperatorModels readOnly={readOnly} /> : <ModelsFrame readOnly={readOnly} install={null} />
}
