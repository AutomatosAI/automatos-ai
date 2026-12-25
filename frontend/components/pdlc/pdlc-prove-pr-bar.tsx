'use client'

import { useState, type FormEvent } from 'react'
import { useRouter } from 'next/navigation'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { startProvePr, type PdlcApp, type PdlcChangeProof } from '@/lib/api/pdlc'

export interface PdlcProvePrBarProps {
  apps: readonly PdlcApp[]
  onStarted?: (proof: PdlcChangeProof) => void
}

function extractDetailMessage(detail: unknown): string | null {
  if (typeof detail === 'string' && detail.trim()) return detail
  if (detail && typeof detail === 'object' && 'message' in detail) {
    const msg = (detail as { message: unknown }).message
    if (typeof msg === 'string' && msg.trim()) return msg
  }
  return null
}

function errorMessage(err: unknown): string {
  if (err && typeof err === 'object') {
    const record = err as { body?: unknown; detail?: unknown; message?: string }
    if (record.body && typeof record.body === 'object' && 'detail' in record.body) {
      const fromBody = extractDetailMessage((record.body as { detail: unknown }).detail)
      if (fromBody) return fromBody
    }
    const fromDetail = extractDetailMessage(record.detail)
    if (fromDetail) return fromDetail
    if (typeof record.message === 'string' && record.message.trim()) return record.message
  }
  return 'Could not start pull request proof.'
}

/** Paste a GitHub PR URL to start a "Prove a pull request" workflow run. */
export function PdlcProvePrBar({ apps, onStarted }: PdlcProvePrBarProps) {
  const router = useRouter()
  const [prUrl, setPrUrl] = useState('')
  const [appId, setAppId] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    const trimmed = prUrl.trim()
    if (!trimmed) {
      setError('Paste a GitHub pull request URL first.')
      return
    }
    setSubmitting(true)
    setError(null)
    try {
      const proof = await startProvePr({ pr_url: trimmed, app_id: appId || undefined })
      setPrUrl('')
      onStarted?.(proof)
      router.push(`/pdlc/changes/${encodeURIComponent(proof.run_id)}`)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <form
      onSubmit={(e) => void handleSubmit(e)}
      aria-label="Prove a pull request"
      className="rounded-xl border border-border bg-card p-4 space-y-3"
    >
      <div className="space-y-1">
        <h2 className="text-base font-semibold text-foreground">Prove a pull request</h2>
        <p className="text-xs text-muted-foreground">
          Run the app&apos;s checks in a clean sandbox, evaluate risk from the diff, and route required approvals.
        </p>
      </div>
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
        <div className="flex-1 space-y-1">
          <Label htmlFor="pdlc-pr-url">Pull request URL</Label>
          <Input
            id="pdlc-pr-url"
            type="url"
            placeholder="https://github.com/owner/repo/pull/123"
            value={prUrl}
            onChange={(e) => setPrUrl(e.target.value)}
            disabled={submitting}
          />
        </div>
        {apps.length > 1 && (
          <div className="w-full sm:w-52 space-y-1">
            <Label htmlFor="pdlc-pr-app">App (optional)</Label>
            <select
              id="pdlc-pr-app"
              className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm text-foreground"
              value={appId}
              onChange={(e) => setAppId(e.target.value)}
              disabled={submitting}
            >
              <option value="">Auto-match by repo</option>
              {apps.map((app) => (
                <option key={app.id} value={app.id}>
                  {app.name} ({app.folder})
                </option>
              ))}
            </select>
          </div>
        )}
        <Button type="submit" disabled={submitting}>
          {submitting ? 'Starting...' : 'Prove PR'}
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
