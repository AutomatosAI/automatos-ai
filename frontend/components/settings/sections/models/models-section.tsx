'use client'

/**
 * PRD-293 US-405 — Settings → Models (Workspace). Top to bottom:
 *
 * 1. the agents that cannot run, drawn only when there are any, each with its reason and its fix;
 * 2. the default model, the model Auto runs on;
 * 3. one card per provider: the workspace's key (a secret, saved on its own), the fields it carries, "Use my key",
 *    the key's check, your own server's models and Azure's deployments;
 * 4. the limit to chosen models (`#model-limit`);
 * 5. every model the popup lists, to read and search (`?model=` opens one for an owner or admin; a reader is not
 *    taken into a model's details by a link, as they can open none from the list either);
 * 6. for the operator, the cards "For the whole install": the three tiers, reranking, the install's keys, the
 *    model lists and the install's Azure deployments.
 *
 * The section's first read is the workspace's keys, its "use my key" switches and the model policy: its loading
 * shape, or its failed card with Retry and no form. Owners and admins change the workspace's part; editors and
 * viewers read every row with who can change it, and get no buttons and no Save bar (D29). The operator's cards
 * are the install's, a right separate from the workspace role, so an operator who only reads this workspace still
 * uses them. Only the install's rows take part in Save; every key, switch and the default model save on their own.
 */
import { useSearchParams } from 'next/navigation'

import { CannotRunSection } from '@/components/settings/models/agents/cannot-run-section'
import { AllModelsSection } from '@/components/settings/models/all-models-section'
import { useModelsSummary } from '@/components/settings/models/use-models-summary'
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { MODELS_MODEL_PARAM } from '@/lib/settings/models-links'
import { INSTALL_AREA_LABELS } from './copy'
import { DefaultModelCard } from './default-model-card'
import { InstallCards } from './install-cards'
import { LimitCard } from './limit-card'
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

function ModelsFrame({ readOnly, install }: ModelsFrameProps) {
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
      <ProviderCards keys={keys} policy={policy} ownKeyOn={models.ownKeyOn} installKeys={models.installKeys}
        groups={summary.answer?.provider_groups ?? null} readOnly={readOnly} />
      <LimitCard readOnly={readOnly} summary={summary.answer} />
      <AllModelsSection linkedModel={linkedModel} />
      {install && (
        <InstallCards install={install} policy={policy} installKeys={models.installKeys}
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
