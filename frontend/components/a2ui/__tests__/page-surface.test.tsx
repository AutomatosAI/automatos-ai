/**
 * PRD-300 US-208: the worked example of docs/dashboards/_index.md as written before D23 (a title Heading and a row of
 * Columns, as a dashboard stored before parts had a width still is), drawn from its stored message with a data model
 * by the A2UI React renderer on core's catalogue. Small test implementations (./test-implementations.tsx) draw
 * plain text. Nothing is mocked: the library's processor checks every message. Its first frame is empty and the
 * next one fills, so each assertion waits for what it reads (`findBy…`).
 */
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { pagesCatalog } from '@/lib/a2ui/catalog'
import { FIGURES_REFUSED, SURFACE_REFUSED } from '@/lib/dashboards/labels'
import type { PageMessage } from '@/lib/dashboards/types'
import { SURFACE_ID, WORKED_DOCUMENT, dataMessage, readMessage } from '@/lib/dashboards/__tests__/fixtures'
import { PageSurface } from '../page-surface'
import { TEST_IMPLEMENTATIONS } from './test-implementations'

const catalog = pagesCatalog(TEST_IMPLEMENTATIONS)

function withComponents(components: PageMessage['createSurface']['components']): PageMessage {
  return { version: '1.0', createSurface: { ...readMessage(42).createSurface, components } }
}

describe('PageSurface (PRD-300 US-208)', () => {
  it('draws the worked example and reads the figure in its tile', async () => {
    render(<PageSurface catalog={catalog} messages={[readMessage(42)]} />)

    expect(await screen.findByText('Orders since Monday: 42')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Orders and tasks this week' })).toBeInTheDocument()
    expect(screen.getByText('Tasks by status: Tasks')).toBeInTheDocument()
    expect(screen.getByText('Latest orders: 2 rows')).toBeInTheDocument()
  })

  it('changes the figure when the /data message changes it', async () => {
    const onProblem = vi.fn()
    const messages = [readMessage(42)]
    const view = render(<PageSurface catalog={catalog} messages={messages} onProblem={onProblem} />)
    await screen.findByText('Orders since Monday: 42')

    view.rerender(<PageSurface catalog={catalog} messages={messages} data={dataMessage(57)} onProblem={onProblem} />)

    expect(await screen.findByText('Orders since Monday: 57')).toBeInTheDocument()
    expect(onProblem).not.toHaveBeenCalled()
  })

  it('leaves alone a /data message for another surface', async () => {
    const other = { ...dataMessage(57), updateDataModel: { ...dataMessage(57).updateDataModel, surfaceId: 'dashboard_other' } }
    const messages = [readMessage(42)]
    const view = render(<PageSurface catalog={catalog} messages={messages} />)
    await screen.findByText('Orders since Monday: 42')

    view.rerender(<PageSurface catalog={catalog} messages={messages} data={other} />)

    expect(await screen.findByText('Orders since Monday: 42')).toBeInTheDocument()
  })

  it('reports a message with an unknown component and draws nothing of it', async () => {
    const onProblem = vi.fn()
    const unknown = withComponents([
      { id: 'root', component: 'Stack', children: ['title', 'gauge'] },
      { id: 'title', component: 'Heading', text: 'A page with a gauge' },
      { id: 'gauge', component: 'Gauge', label: 'Speed' },
    ])

    render(<PageSurface catalog={catalog} messages={[unknown]} onProblem={onProblem} />)

    await waitFor(() => expect(onProblem).toHaveBeenCalledWith(SURFACE_REFUSED))
    expect(screen.queryByText('A page with a gauge')).not.toBeInTheDocument()
  })

  it('reports a /data message the library refuses and stops drawing the page', async () => {
    const onProblem = vi.fn()
    const messages = [readMessage(42)]
    const refused = { ...dataMessage(57), updateDataModel: { ...dataMessage(57).updateDataModel, path: 'feeds/~2' } }
    const view = render(<PageSurface catalog={catalog} messages={messages} onProblem={onProblem} />)
    await screen.findByText('Orders since Monday: 42')

    view.rerender(<PageSurface catalog={catalog} messages={messages} data={refused} onProblem={onProblem} />)

    await waitFor(() => expect(onProblem).toHaveBeenCalledWith(FIGURES_REFUSED))
    expect(screen.queryByText('Orders since Monday: 42')).not.toBeInTheDocument()
  })

  it('draws a new version of the same surface', async () => {
    const view = render(<PageSurface catalog={catalog} messages={[readMessage(42)]} />)
    await screen.findByText('Orders since Monday: 42')
    const renamed = withComponents(
      WORKED_DOCUMENT.createSurface.components.map((component) =>
        component.id === 'title' ? { ...component, text: 'This week, renamed' } : component,
      ),
    )

    view.rerender(<PageSurface catalog={catalog} messages={[renamed]} />)

    expect(await screen.findByRole('heading', { name: 'This week, renamed' })).toBeInTheDocument()
    expect(renamed.createSurface.surfaceId).toBe(SURFACE_ID)
  })

  it('hands the host the action a component raises: its event, its context and the component', async () => {
    const onAction = vi.fn()
    const page = withComponents([
      { id: 'root', component: 'Stack', children: ['go'] },
      { id: 'go', component: 'Button', label: 'Open the incident', action: { event: { name: 'open_page', context: { page: 'incident' } } } },
    ])
    render(<PageSurface catalog={catalog} messages={[page]} onAction={onAction} />)

    fireEvent.click(await screen.findByRole('button', { name: 'Open the incident' }))

    await waitFor(() => expect(onAction).toHaveBeenCalledTimes(1))
    expect(onAction).toHaveBeenCalledWith({ name: 'open_page', context: { page: 'incident' }, sourceComponentId: 'go' })
  })

  it('tells the latest listener, without drawing the page again', async () => {
    const first = vi.fn()
    const latest = vi.fn()
    const page = withComponents([
      { id: 'root', component: 'Stack', children: ['close'] },
      { id: 'close', component: 'Button', label: 'Close', action: { event: { name: 'record_action', context: { action: 'close' } } } },
    ])
    const messages = [page]
    const view = render(<PageSurface catalog={catalog} messages={messages} onAction={first} />)
    const button = await screen.findByRole('button', { name: 'Close' })

    view.rerender(<PageSurface catalog={catalog} messages={messages} onAction={latest} />)
    fireEvent.click(screen.getByRole('button', { name: 'Close' }))

    await waitFor(() => expect(latest).toHaveBeenCalledWith({ name: 'record_action', context: { action: 'close' }, sourceComponentId: 'close' }))
    expect(first).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Close' })).toBe(button)
  })

  it('draws nothing while there is no message', () => {
    const { container } = render(<PageSurface catalog={catalog} messages={[]} />)

    expect(container).toBeEmptyDOMElement()
  })
})
