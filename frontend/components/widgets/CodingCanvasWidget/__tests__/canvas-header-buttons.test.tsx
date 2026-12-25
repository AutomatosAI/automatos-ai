/** The Canvas's header: Refresh reads the tree on screen again, and there is no settings button that changes nothing. */
import type { ReactNode } from 'react'
import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

vi.mock('../../../workspace/WorkspaceExplorer', () => ({
  WorkspaceExplorer: ({ refreshKey }: { refreshKey?: number }) => <p data-testid="explorer">{refreshKey}</p>,
}))
vi.mock('@/components/ui/resizable', () => {
  const Box = ({ children }: { children?: ReactNode }) => <div>{children}</div>
  return { ResizablePanelGroup: Box, ResizablePanel: Box, ResizableHandle: () => null }
})
vi.mock('../RootPicker', () => ({ RootPicker: () => null }))
vi.mock('../CanvasTerminals', () => ({ CanvasTerminals: () => null }))
vi.mock('../CanvasSessionPanel', () => ({ CanvasSessionPanel: () => null }))
vi.mock('../useCanvasSdk', () => ({ useCanvasSdkAvailable: () => false }))
vi.mock('../useCanvasSession', () => ({
  useCanvasSession: () => ({ external: false, treeRefreshTick: 0, ui: { turns: [] } }),
}))
vi.mock('@/hooks/use-cli-host-health', () => ({ useCliHostHealth: () => ({ data: undefined }) }))

import { CodingCanvasWidget } from '../index'

it('asks the explorer to read its tree again on Refresh, and offers no settings', () => {
  render(
    <CodingCanvasWidget
      id="w1"
      title="Code Canvas"
      data={{ workspaceId: 'ws-1' }}
      metadata={{ source: { type: 'user', name: 'You' }, createdAt: new Date(0) }}
    />
  )
  expect(screen.getByTestId('explorer')).toHaveTextContent('0')

  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
  expect(screen.getByTestId('explorer')).toHaveTextContent('1')
  expect(screen.queryByRole('button', { name: 'Widget settings' })).toBeNull()
})
