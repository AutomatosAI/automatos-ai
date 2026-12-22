'use client'

/**
 * Tools & Integrations
 * ====================
 *
 * PRD-286 Wave 2: the one place apps are found, connected and disconnected (the catalogue left
 * the Marketplace). Top to bottom, in both styles: the head (with Sync for system admins), the
 * no-key card, one search box, Needs connecting (only when something is), Your apps,
 * and All apps. Clicking an app opens its details popup; `/tools?app=<slug>` opens it too.
 *
 * PRD-244 W5c (two styles): Classic draws PageHeader; Studio draws the editorial head
 * and the cc-toolbar. State, sections and popups are shared. Each section is its own file
 * in this folder; this file only puts the page together.
 */
import { Suspense, useCallback } from 'react'
import { motion } from 'framer-motion'
import { Grid3X3, List } from 'lucide-react'

import { SearchInput } from '@/components/shared/search-input'
import { ViewToggle } from '@/components/shared/view-toggle'
import { useIntegrationsStatus } from '@/hooks/use-tools-api'
import { NeedsConnectingSection, YourAppsSection } from './app-sections'
import type { AppView } from './app-view'
import { CatalogueSection } from './catalogue-section'
import { CodingSandboxesSection } from './coding-sandboxes-section'
import { CustomConnectorsSection } from './custom-connectors-section'
import { McpConnectorsSection } from './mcp-connectors-section'
import { TelemetryDatasourcesSection } from './telemetry-datasources-section'
import { SEARCH_APPS } from './copy'
import { DisconnectDialog } from './disconnect-dialog'
import { IntegrationsDisabledCard } from './integrations-disabled-card' // PRD-233 S2: honest no-key state
import { LinkedAppOpener } from './linked-app-opener'
import { ToolDetailsModal } from './tool-details-modal'
import { SortControl } from './sort-control'
import type { ToolsVariant } from './sort-control'
import { ClassicToolsHead, StudioToolsHead } from './tools-header'
import { useAppDialogs, useAppLists, useToolsControls } from './use-tools-page'
import type { AppDialogs, AppLists, ToolsControls } from './use-tools-page'
import { useCanConnectApps, useToolsConnect } from './use-tools-connect'
import type { ConnectPermission } from './use-tools-connect'

interface ToolsDashboardProps {
  variant?: ToolsVariant
}

interface ToolsPageModel {
  readonly controls: ToolsControls
  readonly lists: AppLists
  readonly dialogs: AppDialogs
  readonly permission: ConnectPermission
  readonly connecting: string | null
  readonly onConnect: (app: AppView) => void
}

function useToolsPageModel(): ToolsPageModel {
  const controls = useToolsControls()
  const lists = useAppLists(controls)
  const dialogs = useAppDialogs()
  const permission = useCanConnectApps()
  const { connecting, connect } = useToolsConnect()
  const onConnect = useCallback((app: AppView) => connect(app.name, app.displayName), [connect])
  return { controls, lists, dialogs, permission, connecting, onConnect }
}

/** Needs connecting, Your apps and All apps: the same in both styles; the sort of Your apps in its heading. */
function ToolsSections({
  model,
  variant,
  editionDisabled,
  composioDisabled,
  partnerToolsEnabled,
}: {
  model: ToolsPageModel
  variant: ToolsVariant
  editionDisabled: boolean
  composioDisabled: boolean
  partnerToolsEnabled?: boolean | null
}) {
  const { controls, lists, dialogs, permission, connecting, onConnect } = model
  const connect = { permission, connecting, onConnect }
  const hideEmptyCatalogue =
    composioDisabled &&
    !lists.catalogueLoading &&
    controls.search.trim() === '' &&
    controls.category === null &&
    (lists.catalogueTotal ?? 0) === 0 &&
    lists.catalogue.length === 0
  return (
    <div className="space-y-8 pb-24">
      {!editionDisabled && (
        <>
          <NeedsConnectingSection apps={lists.needed} viewMode={controls.viewMode} onOpen={dialogs.openDetails} {...connect} />
          <YourAppsSection
            apps={lists.connected}
            viewMode={controls.viewMode}
            loading={lists.workspaceLoading}
            searching={controls.search.trim() !== ''}
            onOpen={dialogs.openDetails}
            sort={<SortControl variant={variant} sortBy={controls.sortBy} onSort={controls.setSortBy} />}
          />
        </>
      )}
      <CustomConnectorsSection enabled={partnerToolsEnabled} />
      <McpConnectorsSection />
      <TelemetryDatasourcesSection />
      <CodingSandboxesSection />
      {!editionDisabled && !hideEmptyCatalogue && (
        <CatalogueSection
          apps={lists.catalogue}
          total={lists.catalogueTotal}
          loading={lists.catalogueLoading}
          fetching={lists.catalogueFetching}
          hasMore={lists.hasMore}
          onMore={lists.loadMore}
          categories={lists.categories}
          category={controls.category}
          onCategory={controls.setCategory}
          viewMode={controls.viewMode}
          onOpen={dialogs.openDetails}
          {...connect}
        />
      )}
    </div>
  )
}

/** The details popup (kept current as the app connects), the Disconnect confirmation and `?app=`. */
function ToolsModals({ model }: { model: ToolsPageModel }) {
  const { lists, dialogs, permission, connecting, onConnect } = model
  const shown = dialogs.details ? lists.find(dialogs.details.name) ?? dialogs.details : null
  return (
    <>
      <ToolDetailsModal
        app={shown}
        onClose={dialogs.closeDetails}
        permission={permission}
        connecting={connecting}
        onConnect={onConnect}
        onDisconnect={dialogs.askDisconnect}
      />
      <DisconnectDialog app={dialogs.disconnecting} onClose={dialogs.closeDisconnect} />
      <Suspense fallback={null}>
        <LinkedAppOpener find={lists.find} ready={!lists.workspaceLoading} open={dialogs.openDetails} />
      </Suspense>
    </>
  )
}

function ClassicToolbar({ controls, fetching }: { controls: ToolsControls; fetching: boolean }) {
  return (
    <div className="w-full grid grid-cols-1 lg:grid-cols-[minmax(0,1fr),auto] gap-3 items-center">
      <SearchInput value={controls.search} onChange={controls.setSearch} placeholder={SEARCH_APPS} loading={fetching} />
      <ViewToggle value={controls.viewMode} onChange={controls.setViewMode} className="justify-self-end" />
    </div>
  )
}

export function ToolsDashboard({ variant = 'classic' }: ToolsDashboardProps = {}) {
  const model = useToolsPageModel()
  const { controls, lists } = model
  const integrationsQuery = useIntegrationsStatus()
  const integrationsStatus = integrationsQuery.data
  const editionDisabled = integrationsStatus?.edition_disabled === true
  const composioDisabled = integrationsStatus?.available === false
  const partnerToolsEnabled = integrationsQuery.isLoading ? null : integrationsStatus?.partner_tools_enabled
  const body = (
    <ToolsSections
      model={model}
      variant={variant}
      editionDisabled={editionDisabled}
      composioDisabled={composioDisabled}
      partnerToolsEnabled={partnerToolsEnabled}
    />
  )
  const modals = <ToolsModals model={model} />

  if (variant === 'studio') {
    return (
      <div className="cc-page">
        <StudioToolsHead />
        {/* PRD-233 S2: no Composio key ⇒ say so instead of an empty grid */}
        <IntegrationsDisabledCard status={integrationsStatus} />
        {!editionDisabled && (
          <div className="cc-toolbar">
            <SearchInput value={controls.search} onChange={controls.setSearch} placeholder={SEARCH_APPS} loading={lists.catalogueFetching} className="flex-1 cc-search" />
            <div className="cc-seg" role="group" aria-label="View">
              <button type="button" className={controls.viewMode === 'grid' ? 'on' : ''} onClick={() => controls.setViewMode('grid')} aria-label="Grid view">
                <Grid3X3 style={{ width: 11, height: 11 }} /> Grid
              </button>
              <button type="button" className={controls.viewMode === 'list' ? 'on' : ''} onClick={() => controls.setViewMode('list')} aria-label="List view">
                <List style={{ width: 11, height: 11 }} /> List
              </button>
            </div>
          </div>
        )}
        {body}
        {modals}
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <ClassicToolsHead />
      {/* PRD-233 S2: no Composio key ⇒ say so instead of an empty grid */}
      <IntegrationsDisabledCard status={integrationsStatus} />
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, delay: 0.2 }} className="space-y-6">
        {!editionDisabled && <ClassicToolbar controls={controls} fetching={lists.catalogueFetching} />}
        {body}
      </motion.div>
      {modals}
    </div>
  )
}
