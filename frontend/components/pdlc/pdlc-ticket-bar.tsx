'use client'

import { useState, type FormEvent } from 'react'
import { useRouter } from 'next/navigation'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { startTicketToMerge, type PdlcApp, type PdlcChangeProof } from '@/lib/api/pdlc'

export interface PdlcTicketBarProps {
  apps: readonly PdlcApp[]
  onStarted?: (proof: PdlcChangeProof) => void
}

function extractTicketError(err: unknown): string {
  if (err && typeof err === 'object') {
    const rec = err as { body?: unknown; detail?: unknown; message?: string }
    const detail =
      rec.body && typeof rec.body === 'object' && 'detail' in rec.body
        ? (rec.body as { detail: unknown }).detail
        : rec.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (detail && typeof detail === 'object' && 'message' in detail) {
      const msg = (detail as { message: unknown }).message
      if (typeof msg === 'string' && msg.trim()) return msg
    }
    if (typeof rec.message === 'string' && rec.message.trim()) return rec.message
  }
  return 'Could not start ticket-to-merge workflow.'
}

function parseTicketId(raw: string): number | null {
  const clean = raw.trim().replace(/^#/, '')
  if (!/^\d+$/.test(clean)) return null
  const num = Number(clean)
  return Number.isSafeInteger(num) && num >= 1 ? num : null
}

/** Pick a connected app and enter a board ticket ID/number to start "Take a ticket to a merge". */
export function PdlcTicketBar({ apps, onStarted }: PdlcTicketBarProps) {
  const router = useRouter()
  const [selectedAppId, setSelectedAppId] = useState('')
  const [ticketInput, setTicketInput] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const resolvedAppId = selectedAppId || (apps.length === 1 ? apps[0].id : '')

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    if (!resolvedAppId) {
      setError('Select a connected app first.')
      return
    }
    const ticketId = parseTicketId(ticketInput)
    if (ticketId === null) {
      setError('Enter a valid positive ticket ID or number (e.g. 42 or #42).')
      return
    }
    setSubmitting(true)
    setError(null)
    try {
      const proof = await startTicketToMerge({ app_id: resolvedAppId, ticket_id: ticketId })
      setTicketInput('')
      onStarted?.(proof)
      router.push(`/pdlc/changes/${encodeURIComponent(proof.run_id)}`)
    } catch (err) {
      setError(extractTicketError(err))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <form
      onSubmit={(e) => void handleSubmit(e)}
      aria-label="Take a ticket to a merge"
      className="rounded-xl border border-border bg-card p-4 space-y-3"
    >
      <div className="space-y-1">
        <h2 className="text-base font-semibold text-foreground">Take a ticket to a merge</h2>
        <p className="text-xs text-muted-foreground">
          Agree on acceptance criteria, code in an isolated sandbox, run blind verification, and prove the PR.
        </p>
      </div>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-[minmax(180px,1fr)_130px_auto] sm:items-end">
        <div className="min-w-0 space-y-1">
          <Label htmlFor="pdlc-ticket-app">App</Label>
          <select
            id="pdlc-ticket-app"
            className="h-10 w-full min-w-0 rounded-md border border-input bg-background px-3 text-sm text-foreground"
            value={resolvedAppId}
            onChange={(e) => setSelectedAppId(e.target.value)}
            disabled={submitting || apps.length === 0}
          >
            {apps.length !== 1 && <option value="">Select a connected app</option>}
            {apps.map((app) => (
              <option key={app.id} value={app.id}>
                {app.name} ({app.repository})
              </option>
            ))}
          </select>
        </div>
        <div className="min-w-0 space-y-1">
          <Label htmlFor="pdlc-ticket-id">Ticket ID</Label>
          <Input
            id="pdlc-ticket-id"
            className="w-full min-w-0"
            inputMode="numeric"
            placeholder="42 or #42"
            value={ticketInput}
            onChange={(e) => setTicketInput(e.target.value)}
            disabled={submitting || apps.length === 0}
          />
        </div>
        <Button type="submit" className="shrink-0" disabled={submitting || apps.length === 0}>
          {submitting ? 'Starting...' : 'Start from ticket'}
        </Button>
      </div>
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
    </form>
  )
}
