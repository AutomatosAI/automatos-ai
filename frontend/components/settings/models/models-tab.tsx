'use client'

/**
 * PRD-287 §4.5 — Settings → Models (the Model keys tab before it, D3). Top to bottom, as built in Wave 3:
 *
 * 1. the header: how many models from how many providers; for a system admin, when the list was last
 *    updated and **Update list** (`models-header.tsx`);
 * 2. the agents that cannot run, drawn only when there are any: each one's reason and its fix, and the agents
 *    running through a fallback (Wave 4, US-405; `agents/cannot-run-section.tsx`);
 * 3. the default model: the model Auto runs on (D23), the same setting as Auto's settings (`default-model-card.tsx`);
 * 4. the providers, one block each, with keys, who pays, Replace, Azure's deployments and your own model
 *    server's models (`../ApiKeysSettingsTab.tsx`);
 * 5. the limit: "Limit this workspace to chosen models" and its list (Wave 4, US-401; `limit/limit-section.tsx`);
 * 6. all models: the popup's list to read and search; `?model=` opens one (`all-models-section.tsx`), except for a
 *    person Settings shows the section to read-only (PRD-293 D29), who can open no model's details from the list.
 */
import { useSearchParams } from 'next/navigation'

import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { useWorkspace } from '@/components/workspace-provider'
import { useSystemRoleOptional } from '@/contexts/role-context'
import { MODELS_MODEL_PARAM } from '@/lib/settings/models-links'
import { ApiKeysSettingsTab } from '../ApiKeysSettingsTab'
import { canChangeAgents } from './agents/agent-permission'
import { CannotRunSection } from './agents/cannot-run-section'
import { AllModelsSection } from './all-models-section'
import { DefaultModelCard } from './default-model-card'
import { LimitSection } from './limit/limit-section'
import { ModelsHeader, providerLabels } from './models-header'
import { isSyncing, useCatalogSync } from './use-catalog-sync'
import { useModelsSummary } from './use-models-summary'

interface ModelsTabProps {
  /** Settings shows this section to the person read-only: a `?model=` link opens nothing. */
  readonly readOnly?: boolean
}

export function ModelsTab({ readOnly = false }: ModelsTabProps) {
  const { workspace, isLoading } = useWorkspace()
  const canManage = isWorkspaceManager(workspace?.role)
  const isSystemAdmin = useSystemRoleOptional()?.isAdmin ?? false
  const addressedModel = useSearchParams()?.get(MODELS_MODEL_PARAM) ?? null
  const linkedModel = readOnly ? null : addressedModel
  const summary = useModelsSummary()
  const sync = useCatalogSync()
  const syncable = summary.answer?.syncable ?? []
  const syncing = syncable.filter((provider) => isSyncing(sync, provider))
  const labels = providerLabels(summary.answer)

  return (
    <div className="space-y-6" data-testid="models-tab">
      <ModelsHeader summary={summary} isSystemAdmin={isSystemAdmin} sync={sync} />
      <CannotRunSection canMove={canChangeAgents(workspace?.role)} canManage={canManage} />
      <DefaultModelCard canChange={canManage} />
      <ApiKeysSettingsTab
        groups={summary.answer?.provider_groups ?? null}
        syncable={syncable}
        syncing={syncing}
        onSync={(provider, label) => sync.mutate({ providers: [provider], labels: { ...labels, [provider]: label } })}
        canManage={canManage}
        roleKnown={!isLoading}
        isSystemAdmin={isSystemAdmin}
      />
      <LimitSection canManage={canManage} />
      <AllModelsSection linkedModel={linkedModel} />
    </div>
  )
}
