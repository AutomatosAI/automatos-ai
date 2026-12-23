'use client'

/**
 * PRD-293 US-407 — what a save or a create says about the connection made through the integration platform: the
 * install address to finish (with Copy and Open), or the reason there is no live connection, in words.
 */
import { Input } from '@/components/ui/input'
import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'

import type { BridgeNote } from './credential-commands'
import { COPY_URL, FINISH_LINE, FINISH_TITLE, INSTALL_URL_LABEL, OPEN_URL } from './copy'

export function BridgeNoteView({ note }: { readonly note: BridgeNote }) {
  if (note.message) {
    return <p role="status" className="m-0 text-[13px] leading-normal text-foreground" data-testid="bridge-note">{note.message}</p>
  }
  const url = note.installUrl ?? ''
  return (
    <div className="flex flex-col gap-2 rounded-lg border border-primary/30 bg-primary/5 p-4" data-testid="bridge-note">
      <h3 className="m-0 text-sm font-semibold text-foreground">{FINISH_TITLE}</h3>
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">{FINISH_LINE}</p>
      <div className="flex flex-wrap items-center gap-2">
        <Input readOnly value={url} aria-label={INSTALL_URL_LABEL} className="min-w-0 flex-1 font-mono text-xs" onFocus={(event) => event.currentTarget.select()} />
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={() => { void navigator.clipboard?.writeText(url) }}>
          {COPY_URL}
        </Button>
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={() => window.open(url, '_blank', 'noopener,noreferrer')}>
          {OPEN_URL}
        </Button>
      </div>
    </div>
  )
}
