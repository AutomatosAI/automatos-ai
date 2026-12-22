/**
 * PRD-315 5.2 — Code, a mode in the message box's menu: choosing it opens the code canvas once, choosing it again
 * brings that canvas forward, and its chip closes it and nothing else on the canvas.
 */
import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { toastError } = vi.hoisted(() => ({ toastError: vi.fn() }))
vi.mock('sonner', () => ({ toast: { error: toastError, success: vi.fn() } }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: vi.fn() } }))

import { useWorkspaceStore } from '@/stores/workspace-store'
import { useCodeCanvas, type CodeCanvasLink } from '../use-code-canvas'

const NO_LINK: CodeCanvasLink = {}
const NOTE = {
  type: 'document' as const,
  title: 'Notes',
  data: { filename: 'notes.md', content: 'Hello' },
  metadata: { source: { type: 'user' as const, name: 'test' }, createdAt: new Date(0) },
  state: 'ready' as const,
  createdAt: new Date(0).toISOString(),
}

const openTypes = () => Object.values(useWorkspaceStore.getState().widgets).map((widget) => widget.type)

beforeEach(() => {
  window.localStorage.clear()
  toastError.mockReset()
  act(() => useWorkspaceStore.getState().clearWidgets())
})

describe('the code canvas beside the chat', () => {
  it('opens on the workspace folder once, and comes forward when chosen again', () => {
    const { result } = renderHook(() => useCodeCanvas('ws-1', 'chat-1', NO_LINK))
    expect(result.current.root).toBeNull()
    act(() => result.current.open())
    const [canvasId] = useWorkspaceStore.getState().widgetIds
    expect(openTypes()).toEqual(['coding_canvas'])
    expect(result.current.root).not.toBeNull()

    act(() => {
      useWorkspaceStore.getState().addWidget(NOTE)
    })
    act(() => result.current.open())
    expect(openTypes()).toEqual(['coding_canvas', 'document'])
    expect(useWorkspaceStore.getState().activeWidgetId).toBe(canvasId)
  })

  it('closes the code canvas and leaves the rest of the canvas', () => {
    const { result } = renderHook(() => useCodeCanvas('ws-1', 'chat-1', NO_LINK))
    act(() => {
      result.current.open()
      useWorkspaceStore.getState().addWidget(NOTE)
    })
    act(() => result.current.close())
    expect(openTypes()).toEqual(['document'])
    expect(result.current.root).toBeNull()
  })

  it('opens the folder a link names, once', () => {
    const link: CodeCanvasLink = { root: 'projects/site' }
    const { result, rerender } = renderHook(() => useCodeCanvas('ws-1', 'chat-1', link))
    expect(result.current.root).toContain('projects/site')
    act(() => result.current.close())
    rerender()
    expect(openTypes()).toEqual([])
  })

  it('says so when there is no workspace to open', () => {
    const { result } = renderHook(() => useCodeCanvas(undefined, 'chat-1', NO_LINK))
    act(() => result.current.open())
    expect(openTypes()).toEqual([])
    expect(toastError).toHaveBeenCalledOnce()
  })
})
