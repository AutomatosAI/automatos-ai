/** A terminal closed while it is still connecting leaves no shell running on the host. */
import { render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn() }))
const terminals = vi.hoisted(() => ({ made: 0 }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/hooks/use-cli-host-health', () => ({
  useCliHostHealth: () => ({ data: { online_hosts: [{ id: 'host-1' }] } }),
}))
vi.mock('@xterm/xterm', () => ({
  Terminal: class {
    cols = 80
    rows = 24
    constructor() { terminals.made += 1 }
    loadAddon() {}
    open() {}
    reset() {}
    dispose() {}
    focus() {}
    onData() {}
    onResize() {}
  },
}))
vi.mock('@xterm/addon-fit', () => ({ FitAddon: class { fit() {} } }))
vi.mock('@xterm/xterm/css/xterm.css', () => ({}))

import { CanvasTerminal } from '../CanvasTerminal'

class FakeSocket {
  static OPEN = 1
  static made: FakeSocket[] = []
  readyState = 0
  binaryType = ''
  onopen: (() => void) | null = null
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  close = vi.fn()
  send = vi.fn()
  constructor() { FakeSocket.made.push(this) }
}

const GRANT = { ws_url: 'ws://127.0.0.1:1/terminal?token=t', cwd: '/work', task_id: null, expires_at: '' }

beforeEach(() => {
  FakeSocket.made = []
  terminals.made = 0
  api.request.mockReset().mockResolvedValue(GRANT)
  vi.stubGlobal('WebSocket', FakeSocket)
})
afterEach(() => vi.unstubAllGlobals())

it('closes a socket that opens after the terminal was closed', async () => {
  const { unmount } = render(<CanvasTerminal autoOpen shell />)
  await waitFor(() => expect(FakeSocket.made).toHaveLength(1))
  unmount()

  FakeSocket.made[0].onopen?.()
  await waitFor(() => expect(FakeSocket.made[0].close).toHaveBeenCalledTimes(1))
  expect(FakeSocket.made[0].send).not.toHaveBeenCalled()
})

it('never connects when it was closed before the host answered', async () => {
  let grant: (value: typeof GRANT) => void = () => {}
  api.request.mockReturnValueOnce(new Promise((resolve) => { grant = resolve }))
  const { unmount } = render(<CanvasTerminal autoOpen shell />)
  await waitFor(() => expect(api.request).toHaveBeenCalledTimes(1))
  unmount()

  grant(GRANT)
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(FakeSocket.made).toHaveLength(0)
  expect(terminals.made).toBe(0)
})
