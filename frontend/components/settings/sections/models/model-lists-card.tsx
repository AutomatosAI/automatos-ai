'use client'

/**
 * PRD-293 US-405 (PRD-287 R10, US-307) — two cards "For the whole install":
 *
 * - **Model lists**: when the lists were last updated, Update list for every provider that has one, and for each
 *   on its own (`POST /api/marketplace/llm/sync/{provider}`, one after another; a provider that failed is named
 *   with the server's sentence).
 * - **This install's Azure deployments**: named, changed and removed here; the server refuses a write, in its own
 *   sentence, while the install cannot call Azure itself.
 *
 * Closed, the first says when the lists were last updated and the second how many deployments are named.
 */
import { useCallback } from 'react'

import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { InstallCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { AzureDeployments } from '@/components/settings/models/azure/azure-deployments'
import {
  DEPLOYMENTS_FAILED, INSTALL_DEPLOYMENTS, INSTALL_DEPLOYMENTS_DESCRIPTION, LOADING_DEPLOYMENTS,
} from '@/components/settings/models/azure/deployment-copy'
import { useAzureDeployments } from '@/components/settings/models/azure/use-azure-deployments'
import { lastUpdated, readableTime } from '@/components/settings/models/models-summary'
import type { ModelsSummaryAnswer } from '@/components/settings/models/models-summary'
import { isSyncing, useCatalogSync } from '@/components/settings/models/use-catalog-sync'
import { Button } from '@/components/ui/button'
import {
  ALL_LISTS_LABEL, LIST_NEVER_UPDATED, MODEL_LISTS_DESCRIPTION, MODEL_LISTS_TITLE, NO_LIST_TO_UPDATE, UPDATE_LIST,
  UPDATING_LIST, deploymentsNamedLine, listUpdatedAt, updateListFor,
} from './copy'
import { INSTALL_PARTS } from './models-cards'
import { providerLabelsOf } from './provider-facts'
import type { UnsavedParts } from './use-unsaved-parts'

type CatalogSync = ReturnType<typeof useCatalogSync>

interface ListRowProps {
  readonly label: string
  readonly help: string | null
  readonly providers: readonly string[]
  readonly labels: Record<string, string>
  readonly sync: CatalogSync
  readonly busy: boolean
  readonly testId: string
}

function ListRow({ label, help, providers, labels, sync, busy, testId }: ListRowProps) {
  return (
    <SettingRow
      label={label} help={help ?? undefined} testId={testId}
      control={(
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} aria-label={updateListFor(label)}
          disabled={sync.isLoading || providers.length === 0} onClick={() => sync.mutate({ providers, labels })}>
          {busy ? UPDATING_LIST : UPDATE_LIST}
        </Button>
      )}
    />
  )
}

export interface ModelListsCardProps {
  readonly answer: ModelsSummaryAnswer | null
  readonly opening: CardOpening
}

export function ModelListsCard({ answer, opening }: ModelListsCardProps) {
  const sync = useCatalogSync()
  const providers = answer?.syncable ?? []
  const labels = providerLabelsOf(answer)
  const when = lastUpdated(answer?.last_synced)
  const updated = when ? listUpdatedAt(readableTime(when)) : LIST_NEVER_UPDATED
  return (
    <InstallCard title={MODEL_LISTS_TITLE} description={MODEL_LISTS_DESCRIPTION} summary={updated} testId="model-lists-card" {...opening}>
      <ListRow
        label={ALL_LISTS_LABEL} help={updated}
        providers={providers} labels={labels} sync={sync} busy={sync.isLoading} testId="model-list-all"
      />
      {providers.length === 0 && <p className="m-0 py-3 text-[13px] text-muted-foreground">{NO_LIST_TO_UPDATE}</p>}
      {providers.map((provider) => (
        <ListRow
          key={provider} label={labels[provider] ?? provider} help={null} providers={[provider]} labels={labels}
          sync={sync} busy={isSyncing(sync, provider)} testId={`model-list-${provider}`}
        />
      ))}
    </InstallCard>
  )
}

/** The install's deployments; the card carries their title and line, so the list inside repeats neither (PRD-315 1.8). */
export function InstallAzureCard({ typed, opening }: { readonly typed: UnsavedParts; readonly opening: CardOpening }) {
  const { list } = useAzureDeployments('install')
  const { report } = typed
  const onTyped = useCallback((holds: boolean) => report(INSTALL_PARTS.azure, holds), [report])
  const named = list.data ? deploymentsNamedLine(list.data.length) : list.isError ? DEPLOYMENTS_FAILED : LOADING_DEPLOYMENTS
  return (
    <InstallCard
      title={INSTALL_DEPLOYMENTS} description={INSTALL_DEPLOYMENTS_DESCRIPTION} summary={named} testId="install-azure-card"
      unsaved={typed.unsaved.includes(INSTALL_PARTS.azure)} {...opening}
    >
      <div className="py-3">
        <AzureDeployments scope="install" writable onTyped={onTyped} />
      </div>
    </InstallCard>
  )
}
