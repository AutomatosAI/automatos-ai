'use client'

/**
 * PRD-315 4.3, 4.4 — the developer blocks of Tools & Integrations: the state of each, which are open, and the
 * functions the page's Add menu calls. The page holds them, not the blocks: the menu needs to know which blocks this
 * person and this install have, and to open a form inside a block that is closed.
 *
 * The blocks start closed and come back as they were left. One with a fault starts open, under a card id of its own
 * for those faults: closing it is remembered for these, and a new fault opens it again (the way Installed themes does
 * in Settings).
 */
import { useMemo, useRef } from 'react'

import { useCardState } from '@/components/shared/fold/use-card-state'
import type { CardOpening, CardsStart } from '@/components/shared/fold/use-card-state'
import { DEVELOPER_BLOCKS } from './developer-block-ids'
import { faultyConnections, faultyDatasources, failedSandboxes, serversWithoutAgents } from './developer-faults'
import { useCodingSandboxes } from './use-coding-sandboxes'
import { useCustomConnectors } from './use-custom-connectors'
import { useMcpConnectors } from './use-mcp-connectors'
import { ADD_FORMS, useShowForm } from './use-show-form'
import type { AddForm } from './use-show-form'
import { useTelemetryDatasources } from './use-telemetry-datasources'

/** Kept in this browser as `automatos-open-cards.tools`. */
export const KEPT_AS = 'tools'
const FAULT_MARK = ':fault:'

/** The block's card in memory: its own name, or one for the faults it holds. */
function cardIdOf(block: string, faults: readonly string[]): string {
  return faults.length > 0 ? `${block}${FAULT_MARK}${[...faults].sort().join('+')}` : block
}

function startOf(cardId: string): CardsStart {
  return cardId.includes(FAULT_MARK) ? 'open' : 'closed'
}

/**
 * The card id for this visit, set when the block is first drawn: null while it is not. It then stays, so putting a
 * fault right in an open card does not swap it for one that starts closed. A block that reads for another workspace
 * starts again: its faults are that workspace's.
 */
function useCardIdOfVisit(block: string, reading: boolean, shown: boolean, faults: readonly string[]): string | null {
  const first = useRef<string | null>(null)
  if (reading) first.current = null
  else if (shown && first.current === null) first.current = cardIdOf(block, faults)
  return shown ? first.current : null
}

const NOT_SHOWN: CardOpening = { open: false, onOpenChange: () => {} }

export function useDeveloperBlocks(partnerToolsEnabled: boolean | null | undefined) {
  const connectors = useCustomConnectors(partnerToolsEnabled)
  const servers = useMcpConnectors()
  const datasources = useTelemetryDatasources()
  const sandboxes = useCodingSandboxes()
  const showForm = useShowForm()

  const connectorsFaults = connectors.loadError ? ['load-error'] : faultyConnections(connectors.connections)
  const serversFaults = servers.loadError ? ['load-error'] : serversWithoutAgents(servers.servers)
  const datasourcesFaults = datasources.loadError ? ['load-error'] : faultyDatasources(datasources.datasources)
  const sandboxesFaults = sandboxes.loadError ? ['load-error'] : failedSandboxes(sandboxes.status?.sessions ?? [])

  const connectorsCard = useCardIdOfVisit(DEVELOPER_BLOCKS.connectors, connectors.available === null, connectors.available === true, connectorsFaults)
  const serversCard = useCardIdOfVisit(DEVELOPER_BLOCKS.servers, servers.available === null, servers.available === true, serversFaults)
  const datasourcesCard = useCardIdOfVisit(
    DEVELOPER_BLOCKS.datasources, datasources.available === null, datasources.available === true, datasourcesFaults,
  )
  const sandboxesCard = useCardIdOfVisit(
    DEVELOPER_BLOCKS.sandboxes, !sandboxes.settled, sandboxes.status !== null || sandboxes.loadError !== null, sandboxesFaults,
  )
  const shown = useMemo(
    () => [connectorsCard, serversCard, datasourcesCard, sandboxesCard].filter((id): id is string => id !== null),
    [connectorsCard, serversCard, datasourcesCard, sandboxesCard],
  )
  const cards = useCardState(shown, startOf, KEPT_AS)
  const opening = (id: string | null) => (id === null ? NOT_SHOWN : cards.bind(id))

  /** Opens the block, then the form in it, then goes to the form. */
  const addIn = (cardId: string | null, openForm: () => void, form: AddForm) => () => {
    if (cardId !== null) cards.setOpen(cardId, true)
    openForm()
    showForm(form)
  }

  return {
    connectors, servers, datasources, sandboxes, cards,
    /** At least one block is drawn for this person on this install. */
    anyShown: shown.length > 0,
    /** Every block has read its data, and is drawn or stays hidden. */
    settled: connectors.available !== null && servers.available !== null && datasources.available !== null && sandboxes.settled,
    openings: {
      connectors: opening(connectorsCard), servers: opening(serversCard),
      datasources: opening(datasourcesCard), sandboxes: opening(sandboxesCard),
    },
    add: {
      connector: addIn(connectorsCard, connectors.openAddForm, ADD_FORMS.connector),
      connectorWithName: (name: string) => {
        if (connectorsCard !== null) cards.setOpen(connectorsCard, true)
        connectors.openAddForm(name)
        showForm(ADD_FORMS.connector)
      },
      connection: addIn(connectorsCard, () => connectors.setShowNewConnection(true), ADD_FORMS.connection),
      server: addIn(serversCard, servers.openAddForm, ADD_FORMS.server),
      datasource: addIn(datasourcesCard, datasources.openAddForm, ADD_FORMS.datasource),
    },
  }
}

export type DeveloperBlocksState = ReturnType<typeof useDeveloperBlocks>
