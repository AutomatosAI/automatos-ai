/**
 * PRD-291 US-103, US-105, US-108, PRD-315 6.4 — the Capabilities tab: what the agent has first and the rest in a
 * card that starts closed, with counts, Open all and Close all, kept in this browser; the Skills filter searches
 * every skill, folded or not; long lists show their first rows; the empty state links to the Marketplace; a failed
 * read says so. What a press and Save do is in capabilities-save.test.tsx.
 */
import type { ReactNode } from 'react'
import { act, cleanup, fireEvent, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  canEdit: true,
  refetch: vi.fn(),
  routes: {} as Record<string, unknown>,
  api: { get: vi.fn(), put: vi.fn(), post: vi.fn(), delete: vi.fn() },
}))

vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/lib/api-client', () => ({ apiClient: world.api }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'ws-1' }, canEdit: world.canEdit }) }))
vi.mock('../../../agent-page-context', () => ({
  useAgentPage: () => ({ agentId: 12, canEdit: world.canEdit, refetch: world.refetch }),
}))
vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  return {
    default: forwardRef<HTMLAnchorElement, { href: string; children: ReactNode }>(function Link({ href, children, ...rest }, ref) {
      return <a ref={ref} href={href} {...rest}>{children}</a>
    }),
  }
})

import { EMPTY_PLUGINS_TITLE, PLUGINS_FAILED } from '../capabilities-copy'
import {
  AGENT_SKILLS_PATH, FAIL, answer, isUnsaved, openAll, press, renderTab, resetWorld, row, saveAll, switchOf,
} from './capabilities-stand-in'

beforeEach(() => resetWorld(world))
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  vi.restoreAllMocks()
})

const filterBox = () => screen.getByRole('searchbox', { name: 'Filter skills' })
const typeFilter = (value: string) => fireEvent.change(filterBox(), { target: { value } })
const cardButton = (testId: string) => within(screen.getByTestId(testId)).getByRole('button', { expanded: false })

/** A workspace of `total` skills, "Skill 001" and so on, with the first `on` of them on for the agent. */
function manySkills(total: number, on: number) {
  const items = Array.from({ length: total }, (_, index) => ({
    skill_id: index + 1, name: `Skill ${String(index + 1).padStart(3, '0')}`, estimated_tokens: 10,
  }))
  answer(world, {
    '/api/workspaces/ws-1/skills': { items },
    [AGENT_SKILLS_PATH]: { data: items.slice(0, on).map(({ skill_id }) => ({ id: skill_id })) },
  })
}

const tilesIn = (testId: string) => within(screen.getByTestId(testId)).getAllByTestId('capability-row')

describe('CapabilitiesTab, plugins', () => {
  it('shows each row as the popup did, with the estimate of the ones that are on', async () => {
    await renderTab()
    openAll()
    expect(switchOf('Invoice reader')).toHaveAttribute('aria-checked', 'true')
    expect(switchOf('Converter')).toHaveAttribute('aria-checked', 'false')
    expect(within(row('Invoice reader')).getByText('Verified')).toBeInTheDocument()
    expect(within(row('Invoice reader')).getByText('3 skills · 2 commands · ~1,200 tokens')).toBeInTheDocument()
    expect(screen.getAllByTestId('capability-estimate')[0]).toHaveTextContent('~1,200 tokens')
  })

  it('links to the Skills page at its own address, not an old ?tab= link (PRD-291 §4.10)', async () => {
    await renderTab()
    expect(screen.getByRole('link', { name: 'Skills' })).toHaveAttribute('href', '/agents/skills')
  })

  it('shows the empty state with a link to the Marketplace', async () => {
    answer(world, { '/api/workspaces/ws-1/plugins': { items: [] } })
    await renderTab()
    expect(screen.getByText(EMPTY_PLUGINS_TITLE)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Browse Marketplace' })).toHaveAttribute('href', '/marketplace')
    expect(screen.queryByTestId('other-capabilities')).toBeNull()
  })

  it('says the list did not load, never that it is empty, and reads again on Retry', async () => {
    answer(world, { '/api/agents/12/plugins': FAIL })
    await renderTab()
    expect(screen.getByText(PLUGINS_FAILED)).toBeInTheDocument()
    expect(screen.queryByText(EMPTY_PLUGINS_TITLE)).toBeNull()
    answer(world)
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Retry' })) })
    expect(switchOf('Invoice reader')).toBeInTheDocument()
  })
})

describe('CapabilitiesTab, what the agent has comes first (PRD-315 6.4)', () => {
  it('shows what is on, and keeps the rest in closed cards that say how many they hold', async () => {
    await renderTab()
    expect(screen.getByTestId('capability-count')).toHaveTextContent('1 on of 2')
    expect(screen.getByTestId('skill-count')).toHaveTextContent('1 on of 3')
    expect(switchOf('Invoice reader')).toBeVisible()
    expect(switchOf('Approval policy')).toBeVisible()
    expect(screen.getByText('Converter')).not.toBeVisible()
    expect(screen.getByText('Brand voice')).not.toBeVisible()
    expect(within(screen.getByTestId('other-capabilities')).getByTestId('card-summary')).toHaveTextContent('1 not on')
    expect(within(screen.getByTestId('other-skills')).getByTestId('card-summary')).toHaveTextContent('2 not on')
  })

  it('opens and closes both cards at once, or one on its own, and remembers it in this browser', async () => {
    const first = await renderTab()
    openAll()
    expect(screen.getByText('Converter')).toBeVisible()
    expect(screen.getByText('Brand voice')).toBeVisible()
    fireEvent.click(screen.getByRole('button', { name: 'Close all' }))
    expect(screen.getByText('Brand voice')).not.toBeVisible()
    fireEvent.click(cardButton('other-skills'))
    first.unmount()

    await renderTab()
    expect(screen.getByText('Brand voice')).toBeVisible()
    expect(screen.getByText('Converter')).not.toBeVisible()
  })

  it('says so when nothing is on, and draws no card and no Open all when everything is', async () => {
    answer(world, { '/api/agents/12/plugins': { items: [] } })
    const first = await renderTab()
    expect(screen.getByText('This agent has no plugin on.')).toBeInTheDocument()
    first.unmount()

    answer(world, {
      '/api/agents/12/plugins': { items: [{ plugin_id: 'a1' }, { plugin_id: 'b2' }] },
      [AGENT_SKILLS_PATH]: { data: [{ id: 7 }, { id: 8 }, { id: 9 }] },
    })
    await renderTab()
    expect(screen.queryByTestId('other-capabilities')).toBeNull()
    expect(screen.queryByTestId('other-skills')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Open all' })).toBeNull()
  })

  it('shows the first 12 of the skills that are on and the first 24 of the rest, then more of each', async () => {
    manySkills(117, 14)
    await renderTab()
    openAll()
    expect(screen.getByTestId('skill-count')).toHaveTextContent('14 on of 117')
    expect(tilesIn('tile-grid')).toHaveLength(12)
    expect(tilesIn('tile-grid-others')).toHaveLength(24)
    const [moreOn, moreOthers] = screen.getAllByRole('button', { name: 'Show more' })
    expect(screen.getByText('12 of 14 shown')).toBeInTheDocument()
    expect(screen.getByText('24 of 103 shown')).toBeInTheDocument()
    fireEvent.click(moreOthers)
    expect(tilesIn('tile-grid-others')).toHaveLength(48)
    fireEvent.click(moreOn)
    expect(tilesIn('tile-grid')).toHaveLength(14)
  })

  it('keeps a pressed row where it is until Save, and says on the closed card that something waits in it', async () => {
    await renderTab()
    openAll()
    press('Brand voice')
    expect(within(screen.getByTestId('tile-grid-others')).getByText('Brand voice')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Close all' }))
    const card = screen.getByTestId('other-skills')
    expect(within(card).getByTestId('card-summary')).toHaveTextContent('1 not on, 1 switched on and not saved')
    expect(within(within(card).getByRole('button', { name: /^Other skills/ })).getByText('Unsaved')).toBeInTheDocument()
    expect(screen.getByTestId('skill-count')).toHaveTextContent('2 on of 3')

    await saveAll()
    expect(within(screen.getByTestId('tile-grid')).getByText('Brand voice')).toBeVisible()
    expect(within(card).getByTestId('card-summary')).toHaveTextContent(/^1 not on$/)
  })
})

describe('CapabilitiesTab, layout (PRD-291 §4.9a)', () => {
  it('puts the plugins in the side, the skills in the main, and the side first in the document', async () => {
    await renderTab()
    const side = screen.getByTestId('tab-side')
    const main = screen.getByTestId('tab-main')
    expect(within(side).getByText('Invoice reader')).toBeInTheDocument()
    expect(within(side).queryByText('Brand voice')).toBeNull()
    expect(within(main).getByText('Brand voice')).toBeInTheDocument()
    expect(within(main).queryByText('Invoice reader')).toBeNull()
    expect(side.compareDocumentPosition(main) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('holds the side to 22rem beside the skills, which are 15rem tiles', async () => {
    await renderTab()
    const side = screen.getByTestId('tab-side')
    expect(side).toHaveClass('basis-[22rem]')
    expect(side).not.toHaveClass('basis-[28rem]')
    expect(within(screen.getByTestId('tab-main')).getByTestId('tile-grid').style.gridTemplateColumns)
      .toBe('repeat(auto-fill, minmax(min(100%, 15rem), 1fr))')
  })

  it('draws the skills as a tile grid, keeps the footnote after both, and has no 720px cap', async () => {
    await renderTab()
    expect(within(screen.getByTestId('tab-main')).getByTestId('tile-grid').tagName).toBe('UL')
    const footnote = screen.getByRole('link', { name: 'Skills' }).closest('p') as HTMLElement
    expect(footnote).toHaveTextContent('Switches change the agent when you press Save.')
    expect(screen.getByTestId('tab-columns').compareDocumentPosition(footnote) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(screen.getByTestId('agent-tab-capabilities').outerHTML).not.toContain('max-w-[720px]')
  })
})

describe('CapabilitiesTab, the Skills filter (D31)', () => {
  it('finds a skill in the closed card, and says how many are shown of how many', async () => {
    await renderTab()
    expect(screen.getByText('Brand voice')).not.toBeVisible()
    typeFilter('  BRAND ')
    expect(screen.queryByText('Approval policy')).toBeNull()
    expect(switchOf('Brand voice')).toBeVisible()
    expect(screen.getByTestId('skill-count')).toHaveTextContent('1 of 3')
    expect(screen.getByTestId('capability-count')).toHaveTextContent('1 on of 2') // the filter is the skills' alone
    typeFilter('')
    expect(screen.getByText('Brand voice')).not.toBeVisible()
  })

  it('finds a skill past the first rows of a long list', async () => {
    manySkills(117, 2)
    await renderTab()
    typeFilter('Skill 11')
    expect(tilesIn('tile-grid')).toHaveLength(8) // 110 to 117
    expect(switchOf('Skill 117')).toBeVisible()
  })

  it('says so on one line when nothing matches, and the plugins are not touched', async () => {
    await renderTab()
    typeFilter('zzz')
    expect(screen.getByText('No skill matches.')).toBeInTheDocument()
    expect(screen.getByTestId('skill-count')).toHaveTextContent('0 of 3')
    expect(screen.getByText('Invoice reader')).toBeInTheDocument()
  })

  it('"On only" shows the skills that are on and changes nothing', async () => {
    await renderTab()
    fireEvent.click(screen.getByRole('switch', { name: 'On only' }))
    expect(screen.getByText('Approval policy')).toBeInTheDocument()
    expect(screen.queryByText('Brand voice')).toBeNull()
    expect(screen.getByTestId('skill-count')).toHaveTextContent('1 of 3')
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
  })

  it('takes a press while a filter is active, and Save sends it', async () => {
    await renderTab()
    typeFilter('brand')
    press('Brand voice')
    expect(isUnsaved('Brand voice')).toBe(true)
    await saveAll()
    expect(world.api.post).toHaveBeenCalledWith(AGENT_SKILLS_PATH, [8])
  })

  it('keeps the same box, and what was typed, as the list under it changes', async () => {
    await renderTab()
    const box = filterBox()
    box.focus()
    typeFilter('brand')
    typeFilter('')
    expect(filterBox()).toBe(box)
    expect(document.activeElement).toBe(box)
  })

  it('"On only" holds a skill just switched off, with focus on its switch, until it is saved', async () => {
    await renderTab()
    fireEvent.click(screen.getByRole('switch', { name: 'On only' }))
    const approval = switchOf('Approval policy')
    approval.focus()
    press('Approval policy')
    expect(within(row('Approval policy')).getByTestId('capability-word')).toHaveTextContent('Off')
    expect(isUnsaved('Approval policy')).toBe(true)
    expect(switchOf('Approval policy')).toBe(approval)
    expect(document.activeElement).toBe(approval)
    await saveAll()
    expect(screen.queryByText('Approval policy')).toBeNull()
  })
})

describe('CapabilitiesTab, counts and skill tiles', () => {
  it('announces each count as a status, under its own test id', async () => {
    await renderTab()
    const plugins = screen.getByTestId('capability-count')
    const skills = screen.getByTestId('skill-count')
    expect(plugins).not.toBe(skills)
    expect(plugins).toHaveAttribute('role', 'status')
    expect(skills).toHaveAttribute('role', 'status')
  })

  it('draws a skill tile with the same foot row before and after a press', async () => {
    await renderTab()
    openAll()
    const foot = within(row('Brand voice')).getByTestId('capability-foot')
    expect(foot.children).toHaveLength(2)
    expect(foot.firstElementChild).toHaveTextContent('')
    expect(within(foot).getByRole('switch', { name: 'Brand voice' })).toBeInTheDocument()
    press('Brand voice')
    expect(within(row('Brand voice')).getByTestId('capability-foot')).toBe(foot)
    expect(foot.children).toHaveLength(2)
    expect(foot.firstElementChild).toHaveTextContent('Unsaved')
    expect(within(foot).getByTestId('capability-word')).toHaveTextContent('On')
  })

  it('has no foot row on a plugin row', async () => {
    await renderTab()
    expect(within(row('Converter')).queryByTestId('capability-foot')).toBeNull()
  })
})
