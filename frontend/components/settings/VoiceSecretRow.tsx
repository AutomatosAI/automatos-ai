/**
 * One Voice secret (the Retell API key or the webhook signing key), PRD-293 §4.7 (D32).
 *
 * The server never sends a secret's value: the row says Set or Not set, and when and
 * by whom. Replace opens an empty field with its own Save key; Remove asks once.
 * Neither takes part in the section's Save.
 */

import React, { useState } from 'react'
import { toast } from 'sonner'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { removeSecret, saveSecret, type SystemSetting } from '@/lib/api/system-settings'

interface VoiceSecretRowProps {
  row: SystemSetting
  label: string
  hint: string
  /** The row as the server now answers it, after a save or a removal. */
  onChanged: (row: SystemSetting) => void
}

type Mode = 'idle' | 'replacing' | 'removing'

const DATE_FORMAT: Intl.DateTimeFormatOptions = { day: 'numeric', month: 'short', year: 'numeric' }

function whenAndWho(row: SystemSetting): string | null {
  if (!row.is_set || !row.set_at) return null
  const when = new Date(row.set_at).toLocaleDateString(undefined, DATE_FORMAT)
  return row.set_by_name ? `Set ${when} by ${row.set_by_name}` : `Set ${when}`
}

export default function VoiceSecretRow({ row, label, hint, onChanged }: VoiceSecretRowProps) {
  const [mode, setMode] = useState<Mode>('idle')
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)
  const inputId = `voice-${row.key}`
  const detail = whenAndWho(row)

  const close = () => {
    setMode('idle')
    setDraft('')
  }

  const run = async (action: () => Promise<SystemSetting | undefined>, fallback: SystemSetting, done: string) => {
    setBusy(true)
    try {
      onChanged((await action()) ?? fallback)
      close()
      toast.success(done)
    } catch {
      toast.error(`Could not change the ${label.toLowerCase()}`)
    } finally {
      setBusy(false)
    }
  }

  const saveKey = () =>
    run(() => saveSecret(row.id, draft.trim()), { ...row, is_set: true }, `${label} saved`)
  const removeKey = () =>
    run(() => removeSecret(row.id), { ...row, is_set: false, set_at: null, set_by_name: null }, `${label} removed`)

  return (
    <div className="rounded-xl border border-border/50 px-4 py-3 space-y-2">
      <div className="flex items-center justify-between gap-2">
        <div>
          <Label htmlFor={inputId} className="font-medium">
            {label}
          </Label>
          <div className="flex items-center gap-2 mt-0.5">
            <Badge variant={row.is_set ? 'default' : 'secondary'}>{row.is_set ? 'Set' : 'Not set'}</Badge>
            {detail && <span className="text-xs text-muted-foreground">{detail}</span>}
          </div>
        </div>
        {mode === 'idle' && (
          <div className="flex items-center gap-2">
            <Button variant="outline" size="sm" onClick={() => setMode('replacing')}>
              Replace
            </Button>
            {row.is_set && (
              <Button variant="outline" size="sm" onClick={() => setMode('removing')}>
                Remove
              </Button>
            )}
          </div>
        )}
      </div>

      {mode === 'replacing' && (
        <div className="flex items-center gap-2">
          <Input
            id={inputId}
            type="password"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            className="font-mono"
            autoComplete="off"
            aria-label={`New ${label.toLowerCase()}`}
          />
          <Button size="sm" onClick={saveKey} disabled={busy || draft.trim().length === 0}>
            Save key
          </Button>
          <Button variant="outline" size="sm" onClick={close} disabled={busy}>
            Cancel
          </Button>
        </div>
      )}

      {mode === 'removing' && (
        <div className="flex items-center justify-between gap-2">
          <p className="text-sm">Remove the {label.toLowerCase()}? Auto Live cannot work without it.</p>
          <div className="flex items-center gap-2">
            <Button variant="destructive" size="sm" onClick={removeKey} disabled={busy}>
              Remove key
            </Button>
            <Button variant="outline" size="sm" onClick={close} disabled={busy}>
              Cancel
            </Button>
          </div>
        </div>
      )}

      <p className="text-xs text-muted-foreground">{hint}</p>
    </div>
  )
}
