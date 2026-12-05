/**
 * PRD-293 US-202: the Limits screen's two request limits, under the names of what they limit, each in requests a
 * minute: whole numbers, 30 or more. A row the install's lock holds is read-only with the server's reason.
 *
 * In its own file: the shell's install-bodies test replaces this component with a stand-in.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import APIRateLimitingSettingsTab, { LOCKED_REASON, MIN_REQUESTS_PER_MINUTE } from '../APIRateLimitingSettingsTab'
import type { SystemSetting } from '@/lib/api/system-settings'

afterEach(cleanup)

function row(key: string, value: string, extra: Partial<SystemSetting> = {}): SystemSetting {
  return {
    id: 1,
    category: 'api_rate_limiting',
    key,
    value,
    default_value: value,
    value_type: 'number',
    description: null,
    is_sensitive: false,
    is_required: false,
    ...extra,
  } as unknown as SystemSetting
}

const ROWS = [row('requests_per_minute', '60'), row('server_key_requests_per_minute', '600')]

function field(label: string): HTMLInputElement {
  return screen.getByLabelText(label) as HTMLInputElement
}

describe('APIRateLimitingSettingsTab (PRD-293 US-202)', () => {
  it('shows the two limits in requests a minute, whole numbers from 30, and no window', () => {
    render(<APIRateLimitingSettingsTab settings={ROWS} onSave={vi.fn()} saving={false} onReset={vi.fn()} />)

    for (const [label, value] of [['Requests a minute', '60'], ['Requests a minute for one server key', '600']]) {
      const input = field(label)
      expect(input.value).toBe(value)
      expect(input.min).toBe(String(MIN_REQUESTS_PER_MINUTE))
      expect(input.step).toBe('1')
      expect(input.disabled).toBe(false)
    }
    expect(MIN_REQUESTS_PER_MINUTE).toBe(30)
    expect(screen.queryByText(/per window/i)).toBeNull()
    expect(screen.queryByText(/window duration/i)).toBeNull()
  })

  it('saves the values under the new names', () => {
    const onSave = vi.fn()
    render(<APIRateLimitingSettingsTab settings={ROWS} onSave={onSave} saving={false} onReset={vi.fn()} />)

    fireEvent.change(field('Requests a minute'), { target: { value: '120' } })
    fireEvent.click(screen.getByRole('button', { name: /save changes/i }))

    expect(onSave).toHaveBeenCalledWith({ requests_per_minute: '120', server_key_requests_per_minute: '600' })
  })

  it("shows a limit the install's lock holds read-only, with the server's reason", () => {
    const rows = [row('requests_per_minute', '200', { source: 'environment', locked: true }), ROWS[1]]
    render(<APIRateLimitingSettingsTab settings={rows} onSave={vi.fn()} saving={false} onReset={vi.fn()} />)

    expect(field('Requests a minute').disabled).toBe(true)
    expect(field('Requests a minute').value).toBe('200')
    expect(field('Requests a minute for one server key').disabled).toBe(false)
    expect(screen.getAllByText(LOCKED_REASON)).toHaveLength(1)
  })
})
