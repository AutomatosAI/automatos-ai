/**
 * Rows as the dials branch's `GET /api/system-settings/by-category` answers them: `source` (`default`, `here`,
 * `environment`) and `locked` on every row.
 */
import type { SystemSetting, SystemSettingsByCategory } from '@/lib/api/system-settings'

export function row(
  id: number, category: string, key: string, value: string, extra: Partial<SystemSetting> = {},
): SystemSetting {
  return {
    id, category, key, value, default_value: value, value_type: 'string', description: null, is_sensitive: false,
    is_required: false, source: 'default', locked: false, set_at: null, ...extra,
  } as unknown as SystemSetting
}

export function category(name: string, settings: SystemSetting[]): SystemSettingsByCategory {
  return { category: name, settings, total_count: settings.length }
}

export function refusal(status: number, message: string): Error {
  return Object.assign(new Error(message), { status })
}
