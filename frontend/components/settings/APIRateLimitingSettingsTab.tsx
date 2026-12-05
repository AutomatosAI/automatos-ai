/**
 * API Rate Limiting Settings Tab Component
 * ========================================
 *
 * The two request limits, each in requests a minute (PRD-293 US-202): from one address, and for one server key.
 * Whole numbers, 30 or more; the server refuses less (422) and its sentence is shown. A row the environment holds
 * (`locked`) is shown read-only with the server's reason.
 */

import React, { useState } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Save, RotateCcw, Shield } from 'lucide-react'
import { SystemSetting } from '@/lib/api/system-settings'

/** The lowest value either limit takes (core/auth/request_limits.py MIN_REQUESTS_PER_MINUTE). */
export const MIN_REQUESTS_PER_MINUTE = 30
const MAX_REQUESTS_PER_MINUTE = 10000
/** The server's words for a row the environment holds while the install's lock is on. */
export const LOCKED_REASON = 'Set by the environment. Locked for this install.'

const LIMIT_FIELDS = [
  { key: 'requests_per_minute', label: 'Requests a minute', placeholder: '60',
    help: 'Requests a minute from one address, on each route.' },
  { key: 'server_key_requests_per_minute', label: 'Requests a minute for one server key', placeholder: '600',
    help: "Requests a minute any one server key may make. A key's own limit can only be lower." },
] as const

interface APIRateLimitingSettingsTabProps {
  settings: SystemSetting[]
  onSave: (updates: Record<string, string>) => void
  saving: boolean
  onReset: () => void
}

export default function APIRateLimitingSettingsTab({
  settings,
  onSave,
  saving,
  onReset
}: APIRateLimitingSettingsTabProps) {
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

  const locked = (key: string) => settings.some((setting) => setting.key === key && setting.locked === true)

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
      {/* Rate Limiting Configuration */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Shield className="h-5 w-5" />
            Rate Limiting Configuration
          </CardTitle>
          <CardDescription>
            Configure API rate limiting to prevent abuse and ensure fair usage
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {LIMIT_FIELDS.map((field) => (
              <div key={field.key} className="space-y-2">
                <Label htmlFor={field.key}>{field.label}</Label>
                <Input
                  id={field.key}
                  type="number"
                  min={MIN_REQUESTS_PER_MINUTE}
                  max={MAX_REQUESTS_PER_MINUTE}
                  step={1}
                  value={formData[field.key] || ''}
                  onChange={(e) => handleInputChange(field.key, e.target.value)}
                  placeholder={field.placeholder}
                  disabled={locked(field.key)}
                />
                <p className="text-xs text-muted-foreground">
                  {locked(field.key) ? LOCKED_REASON : `${field.help} At least ${MIN_REQUESTS_PER_MINUTE}.`}
                </p>
              </div>
            ))}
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
