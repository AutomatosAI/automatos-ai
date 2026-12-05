/**
 * System Logging Settings Tab Component
 * =====================================
 *
 * The level and the format (PRD-293 US-203). The format is `text` (the default) or `json`; it is chosen when each
 * process starts (LOG_FORMAT), so its row is locked and shown read-only with the server's reason, as is any row
 * the environment holds while the install's lock is on.
 */

import React, { useState } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Save, RotateCcw, FileText } from 'lucide-react'
import { SystemSetting } from '@/lib/api/system-settings'

export const LOG_FORMATS = ['text', 'json'] as const
export const DEFAULT_LOG_FORMAT = 'text'
const LOG_FORMAT_LABELS: Record<string, string> = { text: 'Text', json: 'JSON' }
/** The server's words for a refused write: a setting only the environment sets, and one the lock holds. */
export const ENVIRONMENT_ONLY_REASON = 'Set by the environment.'
export const LOCKED_REASON = 'Set by the environment. Locked for this install.'
// Settings only the environment sets (the register's changed_by "environment").
const ENVIRONMENT_ONLY_KEYS: ReadonlySet<string> = new Set(['log_format'])

/** Why a row is read-only, in the server's words; null when it may be changed here. */
export function readOnlyReason(setting: SystemSetting | undefined): string | null {
  if (!setting?.locked) return null
  return ENVIRONMENT_ONLY_KEYS.has(setting.key) ? ENVIRONMENT_ONLY_REASON : LOCKED_REASON
}

interface SystemLoggingSettingsTabProps {
  settings: SystemSetting[]
  onSave: (updates: Record<string, string>) => void
  saving: boolean
  onReset: () => void
}

export default function SystemLoggingSettingsTab({
  settings,
  onSave,
  saving,
  onReset
}: SystemLoggingSettingsTabProps) {
  const [formData, setFormData] = useState<Record<string, string>>({})

  React.useEffect(() => {
    const initialData: Record<string, string> = {}
    settings.forEach(setting => {
      // Use saved value if it exists, otherwise use default, but don't treat empty string as falsy
      initialData[setting.key] = setting.value !== null && setting.value !== undefined
        ? setting.value
        : (setting.default_value || '')
    })
    setFormData(initialData)
  }, [settings])

  const reasonFor = (key: string) => readOnlyReason(settings.find((setting) => setting.key === key))
  const levelReason = reasonFor('log_level')
  const formatReason = reasonFor('log_format')
  const format = formData.log_format || DEFAULT_LOG_FORMAT

  const handleInputChange = (key: string, value: string) => {
    setFormData(prev => ({ ...prev, [key]: value }))
  }

  const handleSave = () => {
    onSave(formData)
  }

  const handleReset = () => {
    const defaultData: Record<string, string> = {}
    settings.forEach(setting => {
      defaultData[setting.key] = setting.default_value || ''
    })
    setFormData(defaultData)
    onReset()
  }

  return (
    <div className="space-y-6">
      {/* Logging Configuration */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <FileText className="h-5 w-5" />
            Logging Configuration
          </CardTitle>
          <CardDescription>
            Configure system-wide logging behavior and output
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-2">
              <Label htmlFor="log_level">Log Level</Label>
              <Select
                value={formData.log_level || 'INFO'}
                onValueChange={(value) => handleInputChange('log_level', value)}
                disabled={levelReason !== null}
              >
                <SelectTrigger id="log_level">
                  <SelectValue placeholder="Select log level" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="DEBUG">DEBUG</SelectItem>
                  <SelectItem value="INFO">INFO</SelectItem>
                  <SelectItem value="WARNING">WARNING</SelectItem>
                  <SelectItem value="ERROR">ERROR</SelectItem>
                  <SelectItem value="CRITICAL">CRITICAL</SelectItem>
                </SelectContent>
              </Select>
              {levelReason && <p className="text-xs text-muted-foreground">{levelReason}</p>}
            </div>

            <div className="space-y-2">
              <Label htmlFor="log_format">Log Format</Label>
              {formatReason ? (
                <>
                  <p id="log_format" data-testid="log-format-read-only" className="text-sm">
                    {LOG_FORMAT_LABELS[format] ?? format}
                  </p>
                  <p className="text-xs text-muted-foreground">{formatReason}</p>
                </>
              ) : (
                <Select value={format} onValueChange={(value) => handleInputChange('log_format', value)}>
                  <SelectTrigger id="log_format">
                    <SelectValue placeholder="Select log format" />
                  </SelectTrigger>
                  <SelectContent>
                    {LOG_FORMATS.map((option) => (
                      <SelectItem key={option} value={option}>{LOG_FORMAT_LABELS[option]}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Actions */}
      <div className="flex justify-end gap-2">
        <Button variant="outline" onClick={handleReset} disabled={saving}>
          <RotateCcw className="h-4 w-4 mr-2" />
          Reset to Defaults
        </Button>
        <Button onClick={handleSave} disabled={saving}>
          <Save className="h-4 w-4 mr-2" />
          Save Changes
        </Button>
      </div>
    </div>
  )
}
