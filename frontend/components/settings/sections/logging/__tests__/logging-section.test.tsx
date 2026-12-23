/**
 * PRD-293 US-410, US-203, US-102, D24 — Settings → Logging on the section frame: the level and the format are its
 * only rows, whatever else the list carries; the level is changed and saved with the section's Save (only when a
 * person changed it, marked `set_here`) and says it applies within about a minute; the format is read-only with
 * its running value and the reason; Reset is offered on a level set here only; a locked level cannot be edited; the
 * leave question is asked with an unsaved change; a failed first read shows the failed card with Retry.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const system = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(), bulkUpdateSettings: vi.fn(), resetSetting: vi.fn(),
}))
vi.mock('@/lib/api/system-settings', () => system)
vi.mock('@/lib/api-client', () => ({ apiClient: { request: vi.fn() } }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/logging',
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, disabled, children }: {
    value?: string; onValueChange: (value: string) => void; disabled?: boolean; children?: ReactNode
  }) => (
    <select data-testid="select" value={value} disabled={disabled} onChange={(event) => onValueChange(event.target.value)}>
      {children}
    </select>
  ),
  SelectTrigger: ({ children }: { children?: ReactNode }) => <>{children}</>,
  SelectValue: () => null,
  SelectContent: ({ children }: { children?: ReactNode }) => <>{children}</>,
  SelectItem: ({ value, children }: { value: string; children?: ReactNode }) => <option value={value}>{children}</option>,
}))

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { LOCKED_BY_ENVIRONMENT } from '@/components/settings/parts/parts-copy'
import { category, refusal, row } from '../../limits/__tests__/rows-fixture'
import { FORMAT_REASON } from '../copy'
import { LoggingSection } from '../logging-section'

const LEVEL = (extra = {}) => row(10, 'system_logging', 'log_level', 'INFO', extra)
const FORMAT = (extra = {}) => row(11, 'system_logging', 'log_format', 'json', { source: 'environment', locked: true, ...extra })

function answer(level = LEVEL(), format = FORMAT()) {
  system.getSettingsByCategory.mockResolvedValue([category('system_logging', [level, format])])
}

function renderSection() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <LoggingSection isOperator readOnly={false} />
      <a href="/settings/about">About</a>
    </QueryClientProvider>,
  )
}

const picker = () => screen.findByTestId('select') as Promise<HTMLSelectElement>
const saveBar = () => screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)

beforeEach(() => {
  Object.values(system).forEach((fn) => fn.mockReset())
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Logging, the level', () => {
  it('draws the level with its source and says a change applies within about a minute', async () => {
    answer()
    renderSection()
    expect((await picker()).value).toBe('INFO')
    expect(screen.getByTestId('log-level-row')).toHaveTextContent('within about a minute')
    expect(within(screen.getByTestId('log-level-row')).getByTestId('source-chip-default')).toBeInTheDocument()
    expect(saveBar()).toBeNull()
  })

  it('sends only the level when it changed, then reads again', async () => {
    answer()
    system.bulkUpdateSettings.mockResolvedValue({ message: 'ok', settings: [] })
    renderSection()
    fireEvent.change(await picker(), { target: { value: 'WARNING' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(system.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 10, value: 'WARNING', set_here: true }])
    await waitFor(() => expect(system.getSettingsByCategory).toHaveBeenCalledTimes(2))
  })

  it('choosing back the level a default row shows sends it, so it becomes Set here', async () => {
    answer()
    system.bulkUpdateSettings.mockResolvedValue({ message: 'ok', settings: [] })
    renderSection()
    fireEvent.change(await picker(), { target: { value: 'WARNING' } })
    fireEvent.change(await picker(), { target: { value: 'INFO' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(system.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 10, value: 'INFO', set_here: true }])
  })

  it('choosing back the level a row set here holds is no change', async () => {
    answer(LEVEL({ value: 'DEBUG', source: 'here' }))
    renderSection()
    fireEvent.change(await picker(), { target: { value: 'WARNING' } })
    fireEvent.change(await picker(), { target: { value: 'DEBUG' } })
    expect(saveBar()).toBeNull()
  })

  it('shows the server’s sentence when the save is refused and keeps the choice', async () => {
    answer()
    system.bulkUpdateSettings.mockRejectedValue(refusal(409, 'Set by the environment. Locked for this install.'))
    renderSection()
    fireEvent.change(await picker(), { target: { value: 'DEBUG' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(within(saveBar() as HTMLElement).getByRole('alert')).toHaveTextContent('Locked for this install.')
    expect((await picker()).value).toBe('DEBUG')
  })

  it('asks before leaving the section with an unsaved change', async () => {
    answer()
    renderSection()
    fireEvent.change(await picker(), { target: { value: 'ERROR' } })
    fireEvent.click(screen.getByText('About'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
  })

  it('offers Reset on a level set here, and not on a default level', async () => {
    answer(LEVEL({ value: 'DEBUG', source: 'here' }))
    system.resetSetting.mockResolvedValue({ message: 'ok', settings: [] })
    renderSection()
    fireEvent.click(await screen.findByRole('button', { name: 'Reset Log level' }))
    fireEvent.click(screen.getByRole('checkbox'))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Reset' })) })
    expect(system.resetSetting).toHaveBeenCalledWith('system_logging', 'log_level')
    cleanup()
    answer()
    renderSection()
    await picker()
    expect(screen.queryByRole('button', { name: 'Reset Log level' })).toBeNull()
  })

  it('draws a level the install’s lock holds as the locked row, not editable', async () => {
    answer(LEVEL({ value: 'WARNING', source: 'environment', locked: true }))
    renderSection()
    expect((await picker()).disabled).toBe(true)
    expect(within(screen.getByTestId('log-level-row')).getByText(LOCKED_BY_ENVIRONMENT)).toBeInTheDocument()
  })
})

describe('Settings → Logging, its rows', () => {
  it('draws the level and the format only, even when the list still carries the removed rows', async () => {
    system.getSettingsByCategory.mockResolvedValue([category('system_logging', [
      LEVEL(), FORMAT(), row(12, 'system_logging', 'log_file_path', '/var/log/app.log'),
      row(13, 'system_logging', 'log_max_size', '100'), row(14, 'system_logging', 'log_async', 'true'),
    ])])
    renderSection()
    await picker()
    const card = screen.getByTestId('logging-card')
    expect(within(card).getByTestId('log-level-row')).toBeInTheDocument()
    expect(within(card).getByTestId('log-format-row')).toBeInTheDocument()
    for (const gone of [/log_file_path/, /log_max_size/, /log_async/, /file path/i, /max log file size/i, /async logging/i]) {
      expect(screen.queryByText(gone)).toBeNull()
    }
  })
})

describe('Settings → Logging, the format', () => {
  it('is read-only: its running value, its source and the reason, and no control', async () => {
    answer()
    renderSection()
    await picker()
    const format = screen.getByTestId('log-format-row')
    expect(within(format).getByTestId('setting-row-value')).toHaveTextContent('JSON')
    expect(within(format).getByText(FORMAT_REASON)).toBeInTheDocument()
    expect(within(format).getByTestId('source-chip-environment')).toBeInTheDocument()
    expect(within(format).queryByRole('combobox')).toBeNull()
    expect(screen.getAllByTestId('select')).toHaveLength(1)
  })
})

describe('Settings → Logging, the format with no value', () => {
  it('reads Text, the default, and names no structured format', async () => {
    answer(LEVEL(), FORMAT({ value: null, default_value: null, source: 'default', locked: false }))
    renderSection()
    await picker()
    expect(within(screen.getByTestId('log-format-row')).getByTestId('setting-row-value')).toHaveTextContent('Text')
    expect(screen.queryByText(/structured/i)).toBeNull()
  })
})

describe('Settings → Logging, a failed read', () => {
  it('shows the failed card with Retry and no form; Retry reads again', async () => {
    system.getSettingsByCategory.mockRejectedValue(new Error('offline'))
    renderSection()
    expect(await screen.findByText('Logging did not load')).toBeInTheDocument()
    expect(screen.queryByTestId('logging-card')).toBeNull()
    expect(saveBar()).toBeNull()
    answer()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('logging-card')).toBeInTheDocument()
  })
})

describe('Settings → Logging, choosing while a save is out', () => {
  it('keeps a level chosen during the save, unsaved, and clears only what was sent', async () => {
    answer()
    let finish: () => void = () => undefined
    system.bulkUpdateSettings.mockReturnValue(new Promise((resolve) => { finish = () => resolve({ message: 'ok', settings: [] }) }))
    renderSection()
    fireEvent.change(await picker(), { target: { value: 'WARNING' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    fireEvent.change(await picker(), { target: { value: 'ERROR' } })
    await act(async () => { finish() })
    await waitFor(() => expect(system.getSettingsByCategory).toHaveBeenCalledTimes(2))
    expect((await picker()).value).toBe('ERROR')
    expect(saveBar()).not.toBeNull()
  })
})
