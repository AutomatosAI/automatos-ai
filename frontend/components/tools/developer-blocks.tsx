'use client'

/**
 * PRD-315 4.3 — the developer blocks at the foot of Tools & Integrations: custom connectors, MCP servers, telemetry
 * datasources and coding sandboxes, each a folding card with what it holds in one line. A block hides itself when the
 * install has no such route or the person may not use it, so the heading is drawn only when one of them is.
 */
import { OpenCloseAll } from '@/components/shared/fold/settings-card'
import { SectionHeading } from './app-grid'
import { CodingSandboxesSection } from './coding-sandboxes-section'
import { CustomConnectorsSection } from './custom-connectors-section'
import { DEVELOPER_TITLE } from './developer-copy'
import { McpConnectorsSection } from './mcp-connectors-section'
import { TelemetryDatasourcesSection } from './telemetry-datasources-section'
import type { DeveloperBlocksState } from './use-developer-blocks'

interface DeveloperBlocksProps {
  readonly developer: DeveloperBlocksState
  /** An owner or admin: every member sees the telemetry datasources, these may add one. */
  readonly canManage: boolean
}

export function DeveloperBlocks({ developer, canManage }: DeveloperBlocksProps) {
  if (!developer.anyShown) return null
  const { connectors, servers, datasources, sandboxes, openings, add } = developer
  return (
    <section className="space-y-4" data-testid="developer-blocks" aria-label={DEVELOPER_TITLE}>
      <SectionHeading title={DEVELOPER_TITLE} actions={<OpenCloseAll cards={developer.cards} />} />
      {/* The Classic page scrolls under a sticky header: a card a link goes to stops below it. */}
      <div className="space-y-3 [&>section]:scroll-mt-20">
        <CustomConnectorsSection
          state={connectors} opening={openings.connectors} onAddConnector={add.connector} onAddConnection={add.connection}
        />
        <McpConnectorsSection state={servers} opening={openings.servers} onAdd={add.server} />
        <TelemetryDatasourcesSection state={datasources} opening={openings.datasources} onAdd={canManage ? add.datasource : null} canManage={canManage} />
        <CodingSandboxesSection state={sandboxes} opening={openings.sandboxes} />
      </div>
    </section>
  )
}
