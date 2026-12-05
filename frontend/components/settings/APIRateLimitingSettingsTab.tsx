/**
 * API Rate Limiting Settings Tab Component
 * ========================================
 *
 * Manages API rate limiting configuration: requests per window and the window length.
 */

import React, { useState } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Save, RotateCcw, Shield } from 'lucide-react'
import { SystemSetting } from '@/lib/api/system-settings'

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
            <div className="space-y-2">
              <Label htmlFor="requests_per_window">Requests per Window</Label>
              <Input
                id="requests_per_window"
                type="number"
                min="1"
                max="10000"
                value={formData.requests_per_window || ''}
                onChange={(e) => handleInputChange('requests_per_window', e.target.value)}
                placeholder="100"
              />
              <p className="text-xs text-muted-foreground">
                Maximum requests allowed per time window
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="window_seconds">Window Duration (seconds)</Label>
              <Input
                id="window_seconds"
                type="number"
                min="1"
                max="3600"
                value={formData.window_seconds || ''}
                onChange={(e) => handleInputChange('window_seconds', e.target.value)}
                placeholder="60"
              />
              <p className="text-xs text-muted-foreground">
                Time window for rate limiting
              </p>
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
