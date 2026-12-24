'use client'

import * as React from 'react'
import { useFormContext } from 'react-hook-form'
import { Play, Clock, Webhook, Copy, Check } from 'lucide-react'
import { Label } from '@/components/ui/label'
import { InlineHelp } from '@/components/ui/help-tooltip'
import { Input } from '@/components/ui/input'
import { Button } from '@/components/ui/button'
import { Switch } from '@/components/ui/switch'
import { apiAddressShown } from '@/lib/api-address-shown'
import type { PlaybookFormValues } from './create-playbook-modal'
import { scheduleInWords } from './schedule-words'

const SCHEDULE_TYPES = [
  { value: 'manual', label: 'Manual', icon: Play, description: 'Run on demand with a button click' },
  { value: 'cron', label: 'Scheduled', icon: Clock, description: 'Run on a cron schedule' },
  { value: 'trigger', label: 'Triggered', icon: Webhook, description: 'Run via webhook or external event' },
] as const

const CRON_QUICK_PICKS = [
  { label: 'Every hour', value: '0 * * * *' },
  { label: 'Daily at 9am', value: '0 9 * * *' },
  { label: 'Weekdays at 9am', value: '0 9 * * 1-5' },
  { label: 'Weekly on Monday', value: '0 9 * * 1' },
  { label: 'Custom', value: '' },
]

/** The server reads a timer of exactly five fields (orchestrator/services/schedule_util.py). */
const CRON_FIELD_COUNT = 5
const ANY_ZONE = 'UTC'

/**
 * A timer in words; null for one that has none. Its time is on the Playbook's own clock, so the zone is named only
 * when it is known: a new Playbook gets its zone from the workspace as it is saved.
 */
function timerInWords(cron: string, zone?: string): string | null {
  const words = zone ? scheduleInWords(cron, zone) : scheduleInWords(cron, ANY_ZONE, ANY_ZONE)
  return words === cron ? null : words
}

/** What the typed cron expression means, or that it cannot be one. */
function CronPreview({ expression, zone, timerOn }: { expression: string; zone?: string; timerOn: boolean }) {
  const cron = expression.trim()
  if (!cron) return null
  if (cron.split(/\s+/).length !== CRON_FIELD_COUNT) {
    return (
      <div className="p-2.5 rounded-xl bg-[hsl(var(--destructive))]/10 border border-[hsl(var(--destructive))]/20 text-xs text-[hsl(var(--destructive))]">
        Invalid cron expression: it needs five parts
      </div>
    )
  }
  const words = timerInWords(cron, zone)
  if (!timerOn || words === null) return null
  return (
    <div className="p-4 rounded-xl bg-secondary/30 border border-border/20">
      <div className="flex items-center gap-2 text-xs text-muted-foreground mb-2">
        <Clock className="w-3.5 h-3.5" />
        <span>When it runs</span>
      </div>
      <p className="text-xs text-muted-foreground/80">{words}</p>
    </div>
  )
}

/** PRD-319 US-103: whether the timer runs; off keeps its time. */
function TimerSwitch({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }) {
  return (
    <div className="flex items-center justify-between gap-3">
      <div>
        <Label htmlFor="playbook-timer-on" className="text-sm">Timer is on</Label>
        {!on && <p className="text-xs text-muted-foreground">Off: it does not run by itself. Its time is kept.</p>}
      </div>
      <Switch id="playbook-timer-on" checked={on} onCheckedChange={onChange} />
    </div>
  )
}

interface PlaybookScheduleConfigProps {
  webhookId?: string
}

export function PlaybookScheduleConfig({ webhookId }: PlaybookScheduleConfigProps) {
  const methods = useFormContext<PlaybookFormValues>()
  const scheduleConfig = methods.watch('schedule_config')
  const [copied, setCopied] = React.useState(false)
  const [cronQuick, setCronQuick] = React.useState('')

  const apiBaseUrl = apiAddressShown()

  const updateSchedule = (field: keyof PlaybookFormValues['schedule_config'], value: unknown) => {
    methods.setValue('schedule_config', { ...scheduleConfig, [field]: value })
  }

  const webhookUrl = webhookId
    ? `${apiBaseUrl}/api/webhooks/recipe/${webhookId}`
    : null

  const handleCopyWebhook = () => {
    if (!webhookUrl) return
    navigator.clipboard.writeText(webhookUrl)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  const handleQuickPick = (value: string) => {
    setCronQuick(value)
    if (value) {
      updateSchedule('cron_expression', value)
    }
  }

  const timerOn = scheduleConfig.enabled !== false

  return (
    <div className="space-y-4">
      {/* Schedule Type Selection */}
      <div className="glass-card rounded-2xl p-5 space-y-4 border border-border/20">
        <h4 className="text-sm font-semibold text-muted-foreground uppercase tracking-wider flex items-center gap-2">
          <span className="text-base">📅</span> Execution Type
        </h4>
        <div className="grid grid-cols-3 gap-3">
          {SCHEDULE_TYPES.map((st) => {
            const Icon = st.icon
            return (
              <button
                key={st.value}
                type="button"
                onClick={() => updateSchedule('type', st.value)}
                className={`p-4 rounded-xl border text-left text-sm transition-all duration-220 ${
                  scheduleConfig.type === st.value
                    ? 'border-primary bg-primary/10 text-foreground'
                    : 'border-border/30 bg-secondary/50 text-muted-foreground hover:border-border/60'
                }`}
              >
                <div className="flex items-center gap-2 font-medium">
                  <Icon className="w-4 h-4" />
                  {st.label}
                </div>
                <div className="text-xs mt-1.5 opacity-70">{st.description}</div>
              </button>
            )
          })}
        </div>
      </div>

      {/* Manual Mode */}
      {scheduleConfig.type === 'manual' && (
        <div className="glass-card rounded-2xl p-5 space-y-4 border border-border/20">
          <h4 className="text-sm font-semibold text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <span className="text-base">▶</span> Manual Execution
          </h4>
          <p className="text-sm text-muted-foreground">
            This Playbook runs only when you start it: with Run on its page, or through the API.
          </p>
          <div className="p-4 rounded-xl bg-secondary/30 border border-border/20">
            <div className="flex items-center gap-2 text-xs text-muted-foreground mb-2">
              <Play className="w-3.5 h-3.5" />
              <span>Test Run</span>
            </div>
            <p className="text-xs text-muted-foreground/70">
              After saving, you can test this Playbook from its page with the Run button.
            </p>
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled
              className="mt-3 text-xs opacity-60"
            >
              <Play className="w-3 h-3 mr-1.5" />
              Test Run (Save first)
            </Button>
          </div>
        </div>
      )}

      {/* Scheduled (Cron) Mode */}
      {scheduleConfig.type === 'cron' && (
        <div className="glass-card rounded-2xl p-5 space-y-4 border border-border/20">
          <h4 className="text-sm font-semibold text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <span className="text-base">🕐</span> Schedule Configuration
          </h4>

          <TimerSwitch on={timerOn} onChange={(on) => updateSchedule('enabled', on)} />

          {/* Quick Picks */}
          <div>
            <Label className="text-xs text-muted-foreground">Quick Picks</Label>
            <select
              value={cronQuick}
              onChange={(e) => handleQuickPick(e.target.value)}
              className="w-full mt-1 bg-secondary/50 rounded-xl border border-border/30 px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-primary/50 appearance-none cursor-pointer"
            >
              <option value="">Select a schedule...</option>
              {CRON_QUICK_PICKS.map((pick) => (
                <option key={pick.label} value={pick.value}>
                  {pick.label}{pick.value ? ` (${pick.value})` : ''}
                </option>
              ))}
            </select>
          </div>

          {/* Cron Expression */}
          <div>
            <Label className="text-xs text-muted-foreground flex items-center gap-1">Cron Expression <InlineHelp id="recipes.schedule.cron_expression" size="sm" /></Label>
            <Input
              value={scheduleConfig.cron_expression || ''}
              onChange={(e) => {
                updateSchedule('cron_expression', e.target.value)
                setCronQuick('')
              }}
              placeholder="0 9 * * 1-5"
              className="mt-1 bg-secondary/50 rounded-xl font-mono"
            />
            <div className="flex items-center gap-4 text-xs text-muted-foreground/60 mt-1">
              <span>minute</span>
              <span>hour</span>
              <span>day(month)</span>
              <span>month</span>
              <span>day(week)</span>
            </div>
          </div>

          <CronPreview expression={scheduleConfig.cron_expression || ''} zone={scheduleConfig.timezone} timerOn={timerOn} />
        </div>
      )}

      {/* Triggered (Webhook) Mode */}
      {scheduleConfig.type === 'trigger' && (
        <div className="space-y-4">
          {/* Webhook URL */}
          <div className="glass-card rounded-2xl p-5 space-y-4 border border-border/20">
            <h4 className="text-sm font-semibold text-muted-foreground uppercase tracking-wider flex items-center gap-2">
              <span className="text-base">🔗</span> Webhook URL
            </h4>

            {webhookUrl ? (
              <>
                <div className="flex items-center gap-2">
                  <div className="flex-1 relative">
                    <Input
                      readOnly
                      value={webhookUrl}
                      className="bg-secondary/50 rounded-xl font-mono text-xs pr-10"
                    />
                  </div>
                  <Button aria-label="Copy webhook URL"
                    type="button"
                    variant="outline"
                    size="icon"
                    onClick={handleCopyWebhook}
                    className={`shrink-0 rounded-xl transition-all duration-220 ${
                      copied
                        ? 'border-[hsl(var(--success))] text-[hsl(var(--success))]'
                        : 'border-primary/50 hover:border-primary hover:shadow-[0_0_12px_hsl(var(--primary)/0.3)]'
                    }`}
                  >
                    {copied ? <Check className="w-4 h-4" aria-hidden="true" /> : <Copy className="w-4 h-4" aria-hidden="true" />}
                  </Button>
                </div>
                <p className="text-xs text-muted-foreground/60">
                  Configure this URL as a webhook in your external service (GitHub, Jira, Slack, etc.).
                  The request body will be passed as input data to the Playbook.
                </p>
              </>
            ) : (
              <div className="p-4 rounded-xl bg-secondary/30 border border-border/20 text-center">
                <Webhook className="w-6 h-6 mx-auto mb-2 text-muted-foreground/40" />
                <p className="text-sm text-muted-foreground/70">
                  Save the Playbook to generate a webhook URL
                </p>
                <p className="text-xs text-muted-foreground/50 mt-1">
                  A unique, persistent URL will be created when this playbook is saved.
                </p>
              </div>
            )}
          </div>

          {/* POST Example */}
          <div className="glass-card rounded-2xl p-5 space-y-4 border border-border/20">
            <h4 className="text-sm font-semibold text-muted-foreground uppercase tracking-wider flex items-center gap-2">
              <span className="text-base">⚡</span> Usage
            </h4>
            <div className="p-4 rounded-xl bg-secondary/30 border border-border/20 space-y-2">
              <p className="text-xs text-muted-foreground">
                Send a POST request to trigger this playbook. The JSON body is passed as input data.
              </p>
              <div className="font-mono text-xs text-muted-foreground/80 bg-secondary/50 rounded-lg p-3">
                <span className="text-primary">POST</span> {webhookUrl || `{webhook_url}`}
                <br />
                <span className="text-muted-foreground/50">Content-Type:</span> application/json
                <br />
                <span className="text-muted-foreground/50">Body:</span> {'{ "your_input": "data" }'}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
