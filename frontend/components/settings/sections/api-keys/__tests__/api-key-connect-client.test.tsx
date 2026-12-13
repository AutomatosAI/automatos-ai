/**
 * PRD-299 US-204 / PRD-302 US-302-12 — "Connect an AI client or CLI" on Settings › API keys.
 *
 * - The create box reads what a server key may be given from `GET /api/api-keys/scopes` through `apiClient`, and
 *   draws the scopes from that answer (no list of its own).
 * - Ticking "Connect an AI client or CLI" gives the key mcp:connect and shows the scopes by category, each with what it
 *   opens over MCP: a count, the list on demand, an action that waits for a person saying so.
 * - "Read everything" and "Read and write" tick their scopes and mcp:connect, and Create Key sends exactly them.
 * - While the install has the MCP route off the box says so in one sentence, and the key is still made.
 * - Once a key with mcp:connect is made, the box that shows it once also shows the address of this install's MCP
 *   route, two MCP paste blocks with the key, and a shell-history-safe CLI login command without the key; a key without
 *   mcp:connect gets none of them.
 *
 * `apiClient` is a double; step-up is a pass-through (its flow is api-keys-step-up.test.tsx's). The Radix
 * `<Select>` is a native `<select>`.
 */
import React from 'react'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), post: vi.fn(), getBaseUrl: vi.fn() }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@/lib/theme-host/api', () => ({
  useStepUp: (action: (...args: unknown[]) => unknown) => action,
  themeErrorMessage: (error: unknown) => (error instanceof Error ? error.message : String(error)),
}))

type WrapperProps = { children?: React.ReactNode }
vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, children }: WrapperProps & { value: string; onValueChange: (v: string) => void }) => (
    <select value={value} onChange={(e) => onValueChange(e.target.value)}>
      {children}
    </select>
  ),
  SelectTrigger: ({ children }: WrapperProps) => <>{children}</>,
  SelectValue: () => null,
  SelectContent: ({ children }: WrapperProps) => <>{children}</>,
  SelectItem: ({ value, children }: WrapperProps & { value: string }) => <option value={value}>{children}</option>,
}))

import type { KeyScopeChoices } from '@/components/settings/api-keys/api-key-types'
import { COPY_REFUSED } from '@/components/settings/api-keys/copy-button'
import { ApiKeysHeadAction } from '../api-keys-head-action'
import { connectLines } from '../connect-client-model'
import {
  CLIENT_CLI_LABEL, CLIENT_CLI_NOTE, CONNECT_SERVER_OFF, CONNECT_TITLE, CREATE_KEY, PRESET_READ_AND_WRITE,
  PRESET_READ_EVERYTHING, WAITS_FOR_A_PERSON, connectScopeLabel, copyLabel, opensLine,
} from '../copy'
import { KEY_SCOPES_URL, scopeChoices } from './key-scopes-fixture'

const API_BASE = 'https://api.example.test'
const ADDRESS = `${API_BASE}/api/v1/mcp`
const SECRET = 'ak_srv_made-in-the-test'
const READ_EVERYTHING = ['mcp:connect', 'agents:read', 'tasks:read', 'approvals:read']
const READ_AND_WRITE = ['mcp:connect', 'agents:read', 'agents:chat', 'agents:write', 'tasks:read', 'tasks:write', 'approvals:read']

function answer(choices: KeyScopeChoices = scopeChoices()) {
  api.request.mockImplementation(async (url: string) => (url === KEY_SCOPES_URL ? choices : []))
}

function created(permissions: string[]) {
  api.post.mockResolvedValue({
    id: 'k1', name: 'Client', key: SECRET, key_type: 'server', permissions, created_at: null,
  })
}

/** The head action, its create box opened and named. */
async function openCreate() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ApiKeysHeadAction isOperator={false} readOnly={false} />
    </QueryClientProvider>,
  )
  fireEvent.click(screen.getByRole('button', { name: CREATE_KEY }))
  fireEvent.change(await screen.findByLabelText(/^Name/), { target: { value: 'Client' } })
  await screen.findByLabelText(CONNECT_TITLE)
}

const box = (label: string) => screen.getByLabelText(label)
const connectBox = (label: string) => screen.getByRole('checkbox', { name: connectScopeLabel(label) })
const sentScopes = () => (api.post.mock.calls[0][1] as { permissions: string[] }).permissions

function createKey() {
  fireEvent.click(screen.getByRole('button', { name: 'Create Key' }))
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
  api.request.mockReset()
  api.post.mockReset()
  api.getBaseUrl.mockReset()
  api.getBaseUrl.mockReturnValue(API_BASE)
  toast.success.mockReset()
  toast.error.mockReset()
  answer()
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('the create box reads its scopes from the route', () => {
  it('asks GET /api/api-keys/scopes once it is open, and draws the scopes it answers', async () => {
    await openCreate()

    expect(api.request).toHaveBeenCalledWith(KEY_SCOPES_URL)
    expect(box('Agents: Write')).toHaveAttribute('aria-checked', 'false')
    expect(box('Approvals: Read')).toBeInTheDocument()
  })

  it('shows no scope until the connect box is ticked, then each category the route gives', async () => {
    await openCreate()
    expect(screen.queryByTestId('connect-category-tasks')).toBeNull()

    fireEvent.click(box(CONNECT_TITLE))

    expect(box(CONNECT_TITLE)).toHaveAttribute('aria-checked', 'true')
    for (const category of ['agents', 'tasks', 'approvals']) {
      expect(screen.getByTestId(`connect-category-${category}`)).toBeInTheDocument()
    }
    expect(screen.queryByTestId('connect-category-reports')).toBeNull()
    expect(screen.queryByTestId('connect-category-mcp')).toBeNull()
  })
})

describe('what each scope opens over MCP', () => {
  it('a count, the list closed until asked, and an action that waits for a person says so', async () => {
    await openCreate()
    fireEvent.click(box(CONNECT_TITLE))

    const writes = screen.getByTestId('connect-scope-agents:write')
    const details = writes.querySelector('details') as HTMLDetailsElement
    expect(details.open).toBe(false)
    expect(within(writes).getByText(opensLine(3))).toBeInTheDocument()
    expect(within(writes).getByTestId('mcp-action-platform_delete_agent')).toHaveTextContent(WAITS_FOR_A_PERSON)
    expect(within(writes).getByTestId('mcp-action-platform_configure_agent_heartbeat')).toHaveTextContent(WAITS_FOR_A_PERSON)
    expect(within(writes).getByTestId('mcp-action-platform_create_agent')).not.toHaveTextContent(WAITS_FOR_A_PERSON)
    expect(within(screen.getByTestId('connect-scope-tasks:read')).getByText(opensLine(1))).toBeInTheDocument()
  })
})

describe('the two presets', () => {
  it('"Read everything" ticks its scopes and mcp:connect, and Create Key sends exactly them', async () => {
    created(READ_EVERYTHING)
    await openCreate()
    fireEvent.click(box(CONNECT_TITLE))

    fireEvent.click(screen.getByRole('button', { name: PRESET_READ_EVERYTHING }))

    expect(connectBox('Tasks: Read')).toHaveAttribute('aria-checked', 'true')
    expect(connectBox('Tasks: Write')).toHaveAttribute('aria-checked', 'false')
    expect(box('Tasks: Read')).toHaveAttribute('aria-checked', 'true')
    createKey()
    await waitFor(() => expect(api.post).toHaveBeenCalled())
    expect([...sentScopes()].sort()).toEqual([...READ_EVERYTHING].sort())
  })

  it('"Read and write" ticks the writes too; "Read everything" after it takes them back', async () => {
    created(READ_AND_WRITE)
    await openCreate()
    fireEvent.click(box(CONNECT_TITLE))

    fireEvent.click(screen.getByRole('button', { name: PRESET_READ_AND_WRITE }))
    expect(connectBox('Agents: Write')).toHaveAttribute('aria-checked', 'true')
    expect(connectBox('Agents: Chat')).toHaveAttribute('aria-checked', 'true')

    fireEvent.click(screen.getByRole('button', { name: PRESET_READ_EVERYTHING }))
    expect(connectBox('Agents: Write')).toHaveAttribute('aria-checked', 'false')

    fireEvent.click(screen.getByRole('button', { name: PRESET_READ_AND_WRITE }))
    createKey()
    await waitFor(() => expect(api.post).toHaveBeenCalled())
    expect([...sentScopes()].sort()).toEqual([...READ_AND_WRITE].sort())
  })
})

describe('the MCP route switched off on this install', () => {
  it('says so in one sentence, and the key is still made', async () => {
    answer(scopeChoices(false))
    created(['mcp:connect', 'tasks:read'])
    await openCreate()

    expect(screen.getByTestId('mcp-server-off')).toHaveTextContent(CONNECT_SERVER_OFF)
    fireEvent.click(box(CONNECT_TITLE))
    fireEvent.click(connectBox('Tasks: Read'))
    createKey()

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith('API key created'))
    expect([...sentScopes()].sort()).toEqual(['mcp:connect', 'tasks:read'])
    expect(await screen.findByTestId('connect-client-lines')).toHaveTextContent(CONNECT_SERVER_OFF)
  })

  it('is not mentioned while the route is on', async () => {
    await openCreate()
    expect(screen.queryByTestId('mcp-server-off')).toBeNull()
  })
})

describe('once a key with mcp:connect is made', () => {
  it('shows the address, MCP paste blocks with key, and shell-history-safe CLI login command without key', async () => {
    created(READ_EVERYTHING)
    await openCreate()
    expect(CONNECT_TITLE).toBe('Connect an AI client or CLI')
    fireEvent.click(box(CONNECT_TITLE))
    fireEvent.click(screen.getByRole('button', { name: PRESET_READ_EVERYTHING }))
    createKey()

    const lines = await screen.findByTestId('connect-client-lines')
    expect(lines).toHaveAttribute('aria-label', 'Connect an AI client or CLI')
    expect(within(lines).getByText('Connect an AI client or CLI')).toBeInTheDocument()
    expect(screen.getByDisplayValue(SECRET)).toBeInTheDocument()
    expect(within(lines).getByDisplayValue(ADDRESS)).toBeInTheDocument()
    expect(JSON.parse(within(lines).getByTestId('mcp-json').textContent ?? '')).toEqual({
      mcpServers: { automatos: { type: 'http', url: ADDRESS, headers: { Authorization: `Bearer ${SECRET}` } } },
    })
    expect(within(lines).getByTestId('mcp-command')).toHaveTextContent(
      `claude mcp add --transport http automatos "${ADDRESS}" --header "Authorization: Bearer ${SECRET}"`,
    )
    const cliCommand = within(lines).getByTestId('cli-command').textContent ?? ''
    expect(cliCommand).toBe(`automatos auth login --url "${ADDRESS}"`)
    expect(cliCommand).not.toContain(SECRET)
    expect(within(lines).getByTestId('cli-command-note')).toHaveTextContent(CLIENT_CLI_NOTE)
    expect(within(lines).getByTestId('cli-command-note')).toHaveTextContent('brew install automatosai/tap/automatos')
    expect(within(lines).getByTestId('cli-command-note')).toHaveTextContent('AUTOMATOS_URL')
    expect(within(lines).getByTestId('cli-command-note')).toHaveTextContent('AUTOMATOS_API_KEY')
    expect(within(lines).getAllByRole('button', { name: /^Copy: / })).toHaveLength(4)
    expect(screen.queryByTestId('mcp-server-off')).toBeNull()
  })

  it('copies the keyless CLI login command via its copy button and escapes shell metacharacters', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    try {
      created(READ_EVERYTHING)
      await openCreate()
      fireEvent.click(box(CONNECT_TITLE))
      createKey()

      const lines = await screen.findByTestId('connect-client-lines')
      fireEvent.click(within(lines).getByRole('button', { name: copyLabel(CLIENT_CLI_LABEL) }))
      await waitFor(() => expect(writeText).toHaveBeenCalledWith(`automatos auth login --url "${ADDRESS}"`))
      expect(writeText.mock.calls[0][0]).not.toContain(SECRET)
    } finally {
      Reflect.deleteProperty(navigator, 'clipboard')
    }

    const escaped = connectLines('https://api.example.test/$(id)`echo`"x"\n', SECRET)
    expect(escaped.cliCommand).toBe('automatos auth login --url "https://api.example.test/\\$(id)\\`echo\\`\\"x\\""')
    expect(escaped.cliCommand).not.toContain(SECRET)
    expect(escaped.cliCommand).not.toContain('\n')
  })

  it('a copy the browser refuses says so', async () => {
    const writeText = vi.fn().mockRejectedValue(new Error('denied'))
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    try {
      created(READ_EVERYTHING)
      await openCreate()
      fireEvent.click(box(CONNECT_TITLE))
      createKey()

      const lines = await screen.findByTestId('connect-client-lines')
      fireEvent.click(within(lines).getAllByRole('button', { name: /^Copy: / })[0])
      await waitFor(() => expect(toast.error).toHaveBeenCalledWith(COPY_REFUSED))
      expect(writeText).toHaveBeenCalledWith(ADDRESS)
    } finally {
      Reflect.deleteProperty(navigator, 'clipboard')
    }
  })

  it('a key without mcp:connect gets its value only', async () => {
    created(['tasks:read'])
    await openCreate()
    fireEvent.click(box('Tasks: Read'))
    createKey()

    expect(await screen.findByDisplayValue(SECRET)).toBeInTheDocument()
    expect(screen.queryByTestId('connect-client-lines')).toBeNull()
  })
})
