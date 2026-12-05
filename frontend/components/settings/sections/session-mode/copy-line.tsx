'use client'

/**
 * A command or a few lines to run, in mono, with a button that copies them: a tick for a moment after, or a toast
 * that says to copy them by hand when the browser refuses.
 */
import { useState } from 'react'
import { Check, Copy } from 'lucide-react'
import { toast } from 'sonner'

import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { Button } from '@/components/ui/button'
import { COPY_FAILED } from './copy'

const COPIED_SHOWN_MS = 1_500

function CopyButton({ value, label }: { readonly value: string; readonly label: string }) {
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value)
      setCopied(true)
      setTimeout(() => setCopied(false), COPIED_SHOWN_MS)
    } catch (error) {
      console.warn('[settings] the clipboard refused the copy', error)
      toast.error(COPY_FAILED)
    }
  }
  const Icon = copied ? Check : Copy
  return (
    <Button type="button" variant="outline" size="sm" className={OUTLINE_BUTTON} aria-label={label} onClick={() => { void copy() }}>
      <Icon className="h-3.5 w-3.5" aria-hidden="true" />
    </Button>
  )
}

export interface CopyLineProps {
  readonly value: string
  /** The copy button's name. */
  readonly label: string
  readonly testId?: string
}

export function CopyLine({ value, label, testId }: CopyLineProps) {
  return (
    <div className="flex items-start gap-2">
      <code data-testid={testId} className="min-w-0 flex-1 overflow-x-auto whitespace-pre rounded bg-muted px-3 py-2 font-mono text-xs text-foreground">
        {value}
      </code>
      <CopyButton value={value} label={label} />
    </div>
  )
}
