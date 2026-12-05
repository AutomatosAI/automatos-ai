/**
 * PRD-293 US-102: the Logging screen keeps the level and the format only.
 *
 * In its own file: the System Settings shell test replaces this component
 * with an empty one, so the real one cannot be rendered there.
 */
import React from 'react'
import { describe, it, expect, vi, afterEach } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

import SystemLoggingSettingsTab from '../SystemLoggingSettingsTab'
import type { SystemSetting } from '@/lib/api/system-settings'

afterEach(() => {
  cleanup()
})

function row(key: string, value: string): SystemSetting {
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
  } as unknown as SystemSetting
}

describe('SystemLoggingSettingsTab (PRD-293 US-102)', () => {
  it('shows the level and the format and none of the removed fields', () => {
    const settings = [
      row('log_level', 'INFO'),
      row('log_format', 'json'),
      row('log_file_path', '/var/log/app.log'),
      row('log_max_size', '100'),
      row('log_async', 'true'),
    ]
    render(<SystemLoggingSettingsTab settings={settings} onSave={vi.fn()} saving={false} onReset={vi.fn()} />)

    expect(screen.getByText('Log Level')).toBeTruthy()
    expect(screen.getByText('Log Format')).toBeTruthy()
    for (const gone of [/log file path/i, /max log file size/i, /backup count/i, /rotation interval/i,
      /retention days/i, /compress old logs/i, /buffer size/i, /flush interval/i, /async logging/i, /queue size/i]) {
      expect(screen.queryByText(gone)).toBeNull()
    }
  })
})
