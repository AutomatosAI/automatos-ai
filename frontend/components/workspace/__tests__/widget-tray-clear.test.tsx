/** PRD-315 8.5: Clear asks in the page and says how many widgets it closes. */
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it } from 'vitest'

import type { Widget } from '@/components/widgets/types'
import { useWorkspaceStore } from '@/stores/workspace-store'

import { WidgetTray } from '../WidgetTray'

const widget = (id: string) => ({ id, type: 'document', title: `Report ${id}`, data: {} }) as unknown as Widget
const held = () => useWorkspaceStore.getState().widgetIds
const answer = async (name: string) => fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name }))

beforeEach(() => {
  localStorage.clear()
  useWorkspaceStore.setState({ widgets: { a: widget('a'), b: widget('b') }, widgetIds: ['a', 'b'], isWidgetTrayOpen: false })
})

describe('Clear on the widget tray', () => {
  it('asks how many, and clears them once it is answered', async () => {
    render(<WidgetTray />)
    fireEvent.click(screen.getByRole('button', { name: 'Clear' }))
    expect(await screen.findByRole('alertdialog')).toHaveTextContent('Clear all 2 widgets?')
    expect(held()).toEqual(['a', 'b'])

    await answer('Clear')
    await waitFor(() => expect(held()).toEqual([]))
  })

  it('keeps them on Cancel', async () => {
    render(<WidgetTray />)
    fireEvent.click(screen.getByRole('button', { name: 'Clear' }))
    await answer('Cancel')
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(held()).toEqual(['a', 'b'])
  })
})
