'use client'

/**
 * PRD-309 Wave 2 — Telemetry datasources on `/tools` (`#telemetry-datasources`): the workspace's Prometheus and Loki
 * connections, bound to Credential Store entries (Local Encrypted, AWS Secrets Manager, Azure Key Vault) or to the
 * cluster's own proxy with one press.
 *
 * PRD-315 4.3, 4.4: a folding card. Closed, it says how many it holds. The page's Add menu opens the form; the block
 * has its own button for it only while it is empty, and only for someone who may add one (every member sees the list).
 */
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { DEVELOPER_BLOCKS } from './developer-block-ids'
import {
  ADD_DATASOURCE, DATASOURCES_LINE, DATASOURCES_TITLE, DATASOURCE_USED_LINE, DELETE_DATASOURCE_LINE, NO_DATASOURCES,
  datasourcesSummary, deleteDatasourceTitle, deleteUsedDatasourceTitle,
} from './developer-copy'
import { BlockBody, FormFrame, NoneYet, StatusLine } from './developer-parts'
import { TelemetryDatasourceForm } from './telemetry-datasource-form'
import { ClusterQuickConnectCard, DependentDashboards, TelemetryDatasourceRow } from './telemetry-datasource-cards'
import { ADD_FORMS } from './use-show-form'
import type { TelemetryDatasourcesState } from './use-telemetry-datasources'

interface TelemetryDatasourcesSectionProps {
  readonly state: TelemetryDatasourcesState
  readonly opening: CardOpening
  /** Null for someone who may not add a datasource. */
  readonly onAdd: (() => void) | null
}

type StateOnly = Pick<TelemetryDatasourcesSectionProps, 'state'>

/**
 * Delete asks first, and asks again when dashboards read the datasource, with their names. One dialog for both
 * questions: the second takes the place of the first, and closing it leaves the focus where the Delete was.
 */
function DeleteQuestions({ state: s }: StateOnly) {
  const conflict = s.deleteConflict
  const target = conflict?.datasource ?? s.datasources.find((d) => d.id === s.pendingDeleteId)
  if (!target) return null
  const close = () => {
    s.setPendingDeleteId(null)
    if (conflict) s.setDeleteConflict(null)
  }
  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && close()}
      title={conflict ? deleteUsedDatasourceTitle(target.name, conflict.dependentDashboards.length) : deleteDatasourceTitle(target.name)}
      description={conflict ? DATASOURCE_USED_LINE : DELETE_DATASOURCE_LINE}
      onConfirm={() => s.handleDelete(target, conflict !== null)}
    >
      {conflict && <DependentDashboards dashboards={conflict.dependentDashboards} />}
    </DeleteConfirmation>
  )
}

function DatasourceForm({ state: s }: StateOnly) {
  return (
    <FormFrame id={ADD_FORMS.datasource}>
      <TelemetryDatasourceForm
        key={s.editing?.id ?? 'new'}
        editing={s.editing}
        values={s.form}
        credentials={s.credentials}
        clusterDefaults={s.clusterDefaults}
        busy={s.busy}
        onChange={(patch) => s.setForm((prev) => ({ ...prev, ...patch }))}
        onCredentialCreated={(cred) => s.setCredentials((prev) => [cred, ...prev])}
        onSubmit={() => void s.handleSave()}
        onCancel={() => { s.setShowForm(false); s.setEditing(null) }}
      />
    </FormFrame>
  )
}

function DatasourceList({ state: s }: StateOnly) {
  return (
    <ul className="m-0 list-none space-y-2 p-0">
      {s.datasources.map((ds) => (
        <TelemetryDatasourceRow
          key={ds.id}
          ds={ds}
          test={s.testResults[ds.id]}
          busy={s.busy}
          onTest={() => void s.handleTest(ds)}
          onEdit={() => s.openForm(ds)}
          onDelete={() => { s.setDeleteConflict(null); s.setPendingDeleteId(ds.id) }}
        />
      ))}
    </ul>
  )
}

export function TelemetryDatasourcesSection({ state, opening, onAdd }: TelemetryDatasourcesSectionProps) {
  if (state.available !== true) return null
  const { datasources, clusterDefaults, showForm } = state
  const clusterReady = clusterDefaults?.available === true && !datasources.some((d) => d.auth_mode === 'cluster_proxy')
  return (
    <SettingsCard
      id={DEVELOPER_BLOCKS.datasources} testId="telemetry-datasources-section" title={DATASOURCES_TITLE}
      description={DATASOURCES_LINE} summary={datasourcesSummary(datasources, clusterReady)}
      unsaved={showForm && !opening.open} {...opening}
    >
      <BlockBody>
        {clusterReady && clusterDefaults && (
          <ClusterQuickConnectCard
            defaults={clusterDefaults}
            busy={state.busy}
            onConnect={() => void state.handleOneClickClusterConnect()}
          />
        )}
        <StatusLine message={state.statusMsg} />
        <DeleteQuestions state={state} />
        {showForm && <DatasourceForm state={state} />}
        {datasources.length === 0 ? (
          <NoneYet text={NO_DATASOURCES} action={ADD_DATASOURCE} onAdd={showForm ? null : onAdd} />
        ) : (
          <DatasourceList state={state} />
        )}
      </BlockBody>
    </SettingsCard>
  )
}
