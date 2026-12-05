'use client'

/**
 * PRD-293 US-405 (PRD-287 R10, US-307) — two cards "For the whole install":
 *
 * - **Model lists**: when the lists were last updated, Update list for every provider that has one, and for each
 *   on its own (`POST /api/marketplace/llm/sync/{provider}`, one after another; a provider that failed is named
 *   with the server's sentence).
 * - **This install's Azure deployments**: named, changed and removed here; the server refuses a write, in its own
 *   sentence, while the install cannot call Azure itself.
 */
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { InstallCard } from '@/components/settings/parts/settings-card'
import { AzureDeployments } from '@/components/settings/models/azure/azure-deployments'
import {
  INSTALL_DEPLOYMENTS, INSTALL_DEPLOYMENTS_DESCRIPTION,
} from '@/components/settings/models/azure/deployment-copy'
import { lastUpdated, readableTime } from '@/components/settings/models/models-summary'
import type { ModelsSummaryAnswer } from '@/components/settings/models/models-summary'
import { isSyncing, useCatalogSync } from '@/components/settings/models/use-catalog-sync'
import { Button } from '@/components/ui/button'
import {
  ALL_LISTS_LABEL, LIST_NEVER_UPDATED, MODEL_LISTS_DESCRIPTION, MODEL_LISTS_TITLE, NO_LIST_TO_UPDATE, UPDATE_LIST,
  UPDATING_LIST, listUpdatedAt, updateListFor,
} from './copy'
import { providerLabelsOf } from './provider-facts'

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

export function ModelListsCard({ answer }: { readonly answer: ModelsSummaryAnswer | null }) {
  const sync = useCatalogSync()
  const providers = answer?.syncable ?? []
  const labels = providerLabelsOf(answer)
  const when = lastUpdated(answer?.last_synced)
  return (
    <InstallCard alwaysOpen title={MODEL_LISTS_TITLE} description={MODEL_LISTS_DESCRIPTION} testId="model-lists-card">
      <ListRow
        label={ALL_LISTS_LABEL} help={when ? listUpdatedAt(readableTime(when)) : LIST_NEVER_UPDATED}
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

export function InstallAzureCard() {
  return (
    <InstallCard alwaysOpen title={INSTALL_DEPLOYMENTS} description={INSTALL_DEPLOYMENTS_DESCRIPTION} testId="install-azure-card">
      <AzureDeployments scope="install" title={INSTALL_DEPLOYMENTS} description={INSTALL_DEPLOYMENTS_DESCRIPTION} writable />
    </InstallCard>
  )
}
