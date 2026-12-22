/**
 * PRD-315 2.8 and 2.29 — each agent on the org chart is a link to its page, for a mouse and a keyboard alike; the
 * chart opens at a readable size, fills the height of the page, and draws its controls in the theme's colours.
 */
import type { ComponentType, ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const chart = vi.hoisted(() => ({ setViewport: vi.fn(), setCenter: vi.fn(), getZoom: () => 1, getNode: vi.fn() }))
const answer = vi.hoisted(() => ({ current: {} as Record<string, unknown> }))

vi.mock('@/lib/api-client', () => ({ apiClient: { request: async () => answer.current } }))
vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  return {
    default: forwardRef<HTMLAnchorElement, { href: string; children: ReactNode }>(function Link({ href, children, ...rest }, ref) {
      return <a ref={ref} href={href} {...rest}>{children}</a>
    }),
  }
})
vi.mock('reactflow/dist/style.css', () => ({}))
vi.mock('reactflow', async () => {
  const { useEffect, useState } = await import('react')
  type FlowNode = { id: string; type: string; data: unknown }
  type FlowProps = {
    nodes: FlowNode[]
    nodeTypes: Record<string, ComponentType<{ data: unknown }>>
    onInit?: (instance: unknown) => void
    nodesFocusable?: boolean
    children?: ReactNode
  }
  function Flow({ nodes, nodeTypes, onInit, nodesFocusable, children }: FlowProps) {
    useEffect(() => { onInit?.(chart) }, [onInit])
    return (
      <div data-testid="flow" data-focusable={String(nodesFocusable)}>
        {nodes.map((node) => {
          const Card = nodeTypes[node.type]
          return <div key={node.id} className="react-flow__node" data-id={node.id}><Card data={node.data} /></div>
        })}
        {children}
      </div>
    )
  }
  const keptState = (initial: unknown) => {
    const [value, setValue] = useState(initial)
    return [value, setValue, () => {}]
  }
  return {
    default: Flow,
    Background: () => null,
    Controls: ({ className }: { className?: string }) => <div data-testid="flow-controls" className={className} />,
    MiniMap: ({ className, maskColor }: { className?: string; maskColor?: string }) => (
      <div data-testid="flow-map" className={className} data-mask={maskColor} />
    ),
    Handle: () => null,
    MarkerType: { ArrowClosed: 'arrowclosed' },
    Position: { Top: 'top', Bottom: 'bottom' },
    useNodesState: keptState,
    useEdgesState: keptState,
  }
})

import { OrgChartTab } from '../org-chart-tab'
import { READABLE_ZOOM } from '../org-chart-view'

function node(id: number, name: string, extra: Record<string, unknown> = {}) {
  return {
    id, name, job_title: null, team: null, status: 'active', model: null, skills: [], tools_count: 0,
    reports_to_id: null, direct_reports_count: 0, ...extra,
  }
}

function draw() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}><OrgChartTab /></QueryClientProvider>)
}

beforeEach(() => {
  chart.setViewport.mockClear()
  chart.setCenter.mockClear()
  vi.spyOn(Element.prototype, 'clientWidth', 'get').mockReturnValue(1150)
  vi.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(600)
  const reports = Array.from({ length: 20 }, (_, i) => node(i + 2, `Agent ${i + 2}`, { team: i < 2 ? 'Finance' : 'Support' }))
  answer.current = {
    success: true,
    nodes: [node(1, 'Lead', { job_title: 'Chief', is_system_agent: true, model: 'anthropic/claude-opus-4.6' }), ...reports],
    edges: reports.map((agent) => ({ from: 1, to: agent.id })),
    teams: ['Finance', 'Support'],
  }
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the org chart', () => {
  it("makes each agent a link to the agent's page, and leaves no second tab stop around it", async () => {
    draw()
    expect(await screen.findByRole('link', { name: 'Lead, Chief' })).toHaveAttribute('href', '/agents/1')
    expect(screen.getByRole('link', { name: 'Agent 7' })).toHaveAttribute('href', '/agents/7')
    expect(screen.getAllByRole('link')).toHaveLength(21)
    expect(screen.getByTestId('flow')).toHaveAttribute('data-focusable', 'false')
  })

  it('opens a chart too wide to read whole at a readable size', async () => {
    draw()
    await waitFor(() => expect(chart.setViewport).toHaveBeenCalled())
    expect(chart.setViewport.mock.lastCall?.[0].zoom).toBe(READABLE_ZOOM)
  })

  it('opens again on what the team filter leaves', async () => {
    draw()
    fireEvent.click(await screen.findByRole('button', { name: 'Finance' }))
    await waitFor(() => expect(screen.getAllByRole('link')).toHaveLength(2))
    expect(chart.setViewport.mock.lastCall?.[0].zoom).toBe(1)
  })

  it('takes the height left on the page', async () => {
    draw()
    const frame = await screen.findByTestId('org-chart-frame')
    expect(frame.className).toContain('h-[calc(100dvh-18rem)]')
    expect(frame.getAttribute('style')).toBeNull()
  })

  it("draws the zoom buttons and the small map in the theme's colours", async () => {
    draw()
    expect((await screen.findByTestId('flow-controls')).className).toContain('[&>button]:!bg-card')
    expect(screen.getByTestId('flow-map').className).toContain('!bg-card')
    expect(screen.getByTestId('flow-map').dataset.mask).toContain('var(--muted)')
  })

  it('names the model an agent runs on in full', async () => {
    draw()
    expect(await screen.findByText('claude-opus-4.6')).toBeInTheDocument()
  })
})
