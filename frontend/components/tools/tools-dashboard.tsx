'use client'

/**
 * Tools & Integrations
 * ====================
 *
 * PRD-286 Wave 2: the one place apps are found, connected and disconnected (the catalogue left
 * the Marketplace). PRD-315 4.3, top to bottom, in both styles: the head (with Add, and Sync for system admins), the
 * no-key card, one search box, a row for what waits for a sign-in (only when something does), Your apps, All apps,
 * and the folded developer blocks. Clicking an app opens its details popup; `/tools?app=<slug>` opens it too.
 *
 * PRD-244 W5c (two styles): Classic draws PageHeader; Studio draws the editorial head
 * and the cc-toolbar. State, sections and popups are shared. Each section is its own file
 * in this folder; this file only puts the page together.
 */
import { Suspense, useCallback, useState } from 'react'
import { motion } from 'framer-motion'
import { Grid3X3, List } from 'lucide-react'

import { SearchInput } from '@/components/shared/search-input'
import { ViewToggle } from '@/components/shared/view-toggle'
import { useIntegrationsStatus } from '@/hooks/use-tools-api'
import { AddMenu, addItemsOf } from './add-menu'
import type { AddItem } from './add-menu'
import type { AppView } from './app-view'
import { ALL_APPS_ID, CatalogueSection } from './catalogue-section'
import { ConnectCallbackNotice } from './connect-callback-notice'
import { SEARCH_APPS } from './copy'
import { DeveloperBlocks } from './developer-blocks'
import { DisconnectDialog } from './disconnect-dialog'
import { FollowHash } from './follow-hash'
import { IntegrationsDisabledCard } from './integrations-disabled-card' // PRD-233 S2: honest no-key state
import { LinkedAppOpener } from './linked-app-opener'
import { NeedsConnectingSection } from './needs-connecting-section'
import { PostConnectAgentsDialog } from './post-connect-agents-dialog'
import { ToolDetailsModal } from './tool-details-modal'
import { SortControl } from './sort-control'
import type { ToolsVariant } from './sort-control'
import { ClassicToolsHead, StudioToolsHead } from './tools-header'
import { useDeveloperBlocks } from './use-developer-blocks'
import type { DeveloperBlocksState } from './use-developer-blocks'
import { useAppDialogs, useAppLists, useToolsControls } from './use-tools-page'
import type { AppDialogs, AppLists, ToolsControls } from './use-tools-page'
import { useCanConnectApps, useToolsConnect } from './use-tools-connect'
import type { ConnectPermission } from './use-tools-connect'
import { YourAppsSection } from './your-apps-section'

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
  readonly integrations: ReturnType<typeof useIntegrationsStatus>['data']
  /** This edition connects apps: false hides the search, the row and both app lists. */
  readonly appsShown: boolean
  readonly catalogueShown: boolean
  readonly developer: DeveloperBlocksState
  readonly addItems: readonly AddItem[]
  readonly justConnected: { readonly appName: string; readonly label: string } | null
  readonly clearJustConnected: () => void
}

/** With no search and no category, the catalogue holds nothing at all. */
function catalogueIsEmpty({ search, category }: ToolsControls, lists: AppLists): boolean {
  const unfiltered = search.trim() === '' && category === null
  return unfiltered && !lists.catalogueLoading && !lists.catalogueError && (lists.catalogueTotal ?? 0) === 0 && lists.catalogue.length === 0
}

/** "Connect an app": to All apps, and the keyboard with it. The search box is above it, out of view by then. */
function goToAllApps() {
  const allApps = document.getElementById(ALL_APPS_ID)
  allApps?.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
  allApps?.focus({ preventScroll: true })
}

function useToolsPageModel(): ToolsPageModel {
  const controls = useToolsControls()
  const lists = useAppLists(controls)
  const dialogs = useAppDialogs()
  const permission = useCanConnectApps()
  const [justConnected, setJustConnected] = useState<{ readonly appName: string; readonly label: string } | null>(null)
  const onAppConnected = useCallback((appName: string, label: string) => {
    setJustConnected({ appName, label })
  }, [])
  const clearJustConnected = useCallback(() => setJustConnected(null), [])
  const { connecting, connect } = useToolsConnect(onAppConnected)
  const onConnect = useCallback((app: AppView) => connect(app.name, app.displayName), [connect])
  const integrationsQuery = useIntegrationsStatus()
  const integrations = integrationsQuery.data
  const appsShown = integrations?.edition_disabled !== true
  const catalogueShown = appsShown && !(integrations?.available === false && catalogueIsEmpty(controls, lists))
  const developer = useDeveloperBlocks(integrationsQuery.isLoading ? null : integrations?.partner_tools_enabled)
  const canManage = permission === 'yes'
  const addItems = addItemsOf({
    canConnect: canManage && catalogueShown, canManage, developer, onConnectApp: goToAllApps,
  })
  return {
    controls, lists, dialogs, permission, connecting, onConnect, integrations, appsShown, catalogueShown,
    developer, addItems, justConnected, clearJustConnected,
  }
}

/** The row of what waits for a sign-in, Your apps, All apps and the developer blocks: the same in both styles. */
function ToolsSections({ model, variant }: { model: ToolsPageModel; variant: ToolsVariant }) {
  const { controls, lists, dialogs, permission, connecting, onConnect, appsShown, developer } = model
  const connect = { permission, connecting, onConnect }
  return (
    <div className="space-y-8">
      {appsShown && (
        <>
          <NeedsConnectingSection apps={lists.needed} onOpen={dialogs.openDetails} {...connect} />
          <YourAppsSection
            apps={lists.connected}
            viewMode={controls.viewMode}
            loading={lists.workspaceLoading}
            error={lists.workspaceError}
            onRetry={lists.retryWorkspace}
            searching={controls.search.trim() !== ''}
            onOpen={dialogs.openDetails}
            sort={<SortControl variant={variant} sortBy={controls.sortBy} onSort={controls.setSortBy} />}
          />
        </>
      )}
      {model.catalogueShown && (
        <CatalogueSection
          apps={lists.catalogue}
          total={lists.catalogueTotal}
          loading={lists.catalogueLoading}
          error={lists.catalogueError}
          onRetry={lists.retryCatalogue}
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
      <DeveloperBlocks developer={developer} canManage={permission === 'yes'} />
      <FollowHash ready={developer.settled && (!appsShown || (!lists.workspaceLoading && !lists.catalogueLoading))} />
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
      {permission === 'yes' && (
        <PostConnectAgentsDialog
          target={model.justConnected}
          connectedApp={model.justConnected ? lists.find(model.justConnected.appName) : undefined}
          onClose={model.clearJustConnected}
        />
      )}
      <Suspense fallback={null}>
        <LinkedAppOpener find={lists.find} ready={!lists.workspaceLoading} open={dialogs.openDetails} />
        <ConnectCallbackNotice find={lists.find} ready={!lists.workspaceLoading} />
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
  const { controls, lists, integrations, appsShown } = model
  const add = <AddMenu items={model.addItems} />
  const body = <ToolsSections model={model} variant={variant} />
  const modals = <ToolsModals model={model} />

  if (variant === 'studio') {
    return (
      <div className="cc-page">
        <StudioToolsHead add={add} />
        {/* PRD-233 S2: no Composio key ⇒ say so instead of an empty grid */}
        <IntegrationsDisabledCard status={integrations} />
        {appsShown && (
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
      <ClassicToolsHead add={add} />
      {/* PRD-233 S2: no Composio key ⇒ say so instead of an empty grid */}
      <IntegrationsDisabledCard status={integrations} />
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, delay: 0.2 }} className="space-y-6">
        {appsShown && <ClassicToolbar controls={controls} fetching={lists.catalogueFetching} />}
        {body}
      </motion.div>
      {modals}
    </div>
  )
}
