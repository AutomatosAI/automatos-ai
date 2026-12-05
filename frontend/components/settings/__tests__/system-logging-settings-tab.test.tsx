/**
 * PRD-293 US-102, US-203: the Logging screen keeps the level and the format only. The format is `text` (the
 * default) or `json`; a row only the environment sets, or one the install's lock holds, is shown read-only with
 * the server's reason.
 *
 * In its own file: the System Settings shell test replaces this component
 * with an empty one, so the real one cannot be rendered there.
 */
import React from 'react'
import { describe, it, expect, vi, afterEach } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

interface MockSelectProps {
  value?: string
  onValueChange: (value: string) => void
  disabled?: boolean
  children?: React.ReactNode
}

vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, disabled, children }: MockSelectProps) => (
    <select data-testid="select" value={value} disabled={disabled} onChange={(e) => onValueChange(e.target.value)}>
      {children}
    </select>
  ),
  SelectTrigger: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
  SelectValue: () => null,
  SelectContent: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
  SelectItem: ({ value, children }: { value: string; children?: React.ReactNode }) => <option value={value}>{children}</option>,
}))

import SystemLoggingSettingsTab, {
  ENVIRONMENT_ONLY_REASON, LOCKED_REASON, LOG_FORMATS, readOnlyReason,
} from '../SystemLoggingSettingsTab'
import type { SystemSetting } from '@/lib/api/system-settings'

afterEach(() => {
  cleanup()
})

function row(key: string, value: string | null, extra: Partial<SystemSetting> = {}): SystemSetting {
  return {
    id: key,
    category: 'system_logging',
    key,
    value,
    default_value: value,
    value_type: 'string',
    description: null,
    is_sensitive: false,
    is_required: false,
    ...extra,
  } as unknown as SystemSetting
}

function renderTab(settings: SystemSetting[]) {
  render(<SystemLoggingSettingsTab settings={settings} onSave={vi.fn()} saving={false} onReset={vi.fn()} />)
}

function selects(): HTMLSelectElement[] {
  return screen.queryAllByTestId('select') as HTMLSelectElement[]
}

describe('SystemLoggingSettingsTab (PRD-293 US-102)', () => {
  it('shows the level and the format and none of the removed fields', () => {
    renderTab([
      row('log_level', 'INFO'),
      row('log_format', 'json'),
      row('log_file_path', '/var/log/app.log'),
      row('log_max_size', '100'),
      row('log_async', 'true'),
    ])

    expect(screen.getByText('Log Level')).toBeTruthy()
    expect(screen.getByText('Log Format')).toBeTruthy()
    for (const gone of [/log file path/i, /max log file size/i, /backup count/i, /rotation interval/i,
      /retention days/i, /compress old logs/i, /buffer size/i, /flush interval/i, /async logging/i, /queue size/i]) {
      expect(screen.queryByText(gone)).toBeNull()
    }
  })
})

describe('the log format (PRD-293 US-203)', () => {
  it('offers text or json, text by default, and no structured format', () => {
    renderTab([row('log_level', 'INFO'), row('log_format', null, { default_value: null })])

    expect(LOG_FORMATS).toEqual(['text', 'json'])
    const format = selects()[1]
    expect(Array.from(format.options).map((option) => option.value)).toEqual(['text', 'json'])
    expect(format.value).toBe('text')
    expect(screen.queryByText(/structured/i)).toBeNull()
  })

  it('is read-only with the server\'s reason when only the environment sets it', () => {
    renderTab([
      row('log_level', 'INFO', { source: 'default', locked: false }),
      row('log_format', 'json', { source: 'environment', locked: true }),
    ])

    expect(screen.getByTestId('log-format-read-only')).toHaveTextContent('JSON')
    expect(screen.getByText(ENVIRONMENT_ONLY_REASON)).toBeInTheDocument()
    expect(selects()).toHaveLength(1)
    expect(selects()[0].disabled).toBe(false)
  })

  it('shows the level read-only with the lock\'s reason when the install\'s lock holds it', () => {
    renderTab([
      row('log_level', 'WARNING', { source: 'environment', locked: true }),
      row('log_format', 'text', { source: 'environment', locked: true }),
    ])

    expect(selects()[0].disabled).toBe(true)
    expect(selects()[0].value).toBe('WARNING')
    expect(screen.getByText(LOCKED_REASON)).toBeInTheDocument()
  })

  it('gives no reason for a row a screen may change', () => {
    expect(readOnlyReason(row('log_level', 'INFO', { locked: false }))).toBeNull()
    expect(readOnlyReason(undefined)).toBeNull()
    expect(readOnlyReason(row('log_format', 'text', { locked: true }))).toBe(ENVIRONMENT_ONLY_REASON)
    expect(readOnlyReason(row('log_level', 'INFO', { locked: true }))).toBe(LOCKED_REASON)
  })
})
