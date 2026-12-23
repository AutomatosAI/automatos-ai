/**
 * PRD-315 4.3, 4.4 — draws the whole Tools & Integrations page in one style, and reads its developer blocks as a
 * person does: by the block's title, its one line and whether it is open. The test file mocks the api client.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'

import { CONNECTORS_TITLE, DATASOURCES_TITLE, SANDBOXES_TITLE, SERVERS_TITLE } from '../developer-copy'
import type { ToolsVariant } from '../sort-control'
import { ToolsDashboard } from '../tools-dashboard'
import { blockTestId } from './tools-world'

export const STYLES = ['studio', 'classic'] as const

const TITLES = { connectors: CONNECTORS_TITLE, servers: SERVERS_TITLE, datasources: DATASOURCES_TITLE, sandboxes: SANDBOXES_TITLE } as const
export type Block = keyof typeof TITLES
/** In the order the page draws them. */
export const BLOCKS: readonly Block[] = ['connectors', 'servers', 'datasources', 'sandboxes']

export function drawTools(variant: ToolsVariant) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(<ToolsDashboard variant={variant} />, { wrapper })
}

export const blockOf = (block: Block) => screen.getByTestId(blockTestId(block))

/** Waits for each block to be drawn. */
export async function blocksDrawn(blocks: readonly Block[] = BLOCKS): Promise<void> {
  for (const block of blocks) await screen.findByTestId(blockTestId(block))
}

export const headerOf = (block: Block) => within(blockOf(block)).getByRole('button', { name: new RegExp(`^${TITLES[block]}`) })
export const isOpen = (block: Block) => headerOf(block).getAttribute('aria-expanded') === 'true'
export const openBlocks = () => BLOCKS.filter((block) => isOpen(block))
/** The one line of a closed block. */
export const summaryOf = (block: Block) => within(blockOf(block)).getByTestId('card-summary').textContent

/** Opens the page's Add menu, as someone at a keyboard does. */
export async function openAddMenu(): Promise<HTMLElement> {
  fireEvent.keyDown(await screen.findByTestId('tools-add'), { key: 'Enter' })
  return screen.findByRole('menu')
}

export async function chooseFromAdd(label: string): Promise<void> {
  const menu = await openAddMenu()
  fireEvent.click(within(menu).getByRole('menuitem', { name: new RegExp(`^${label}`) }))
}
