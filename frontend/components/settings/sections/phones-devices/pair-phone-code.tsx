'use client'

/**
 * PRD-266 US-005c, US-019a, US-019c — a live pairing code in "Pair a phone": the QR image of its pairing link
 * (pair-phone-qr.tsx), the code exactly as the server returns it (XXXX-XXXX, with its hyphen), its ten-minute
 * countdown, and the pairing link, the universal link `<web address>/go/pair?api=<API address>&code=<code>`, as
 * text. The code and the link each have a copy button. Once the code has expired it says to get a new one.
 *
 * A browser that reaches the install over plain http on the LAN is not a secure context and has no
 * navigator.clipboard, so Copy can fail there: it then says to select the text, which stays on screen.
 */
import { useState } from 'react'
import { Check, Copy } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import type { PairingCode } from '@/hooks/use-mobile-devices'
import { copyToClipboard } from '@/lib/utils'

import {
  CODE_COPY_REFUSED, CODE_EXPIRED, COPY_CODE, COPY_LINK, COPY_REFUSED, LINK_LINE, SCAN_LINE, expiresIn,
} from './copy'
import { PairPhoneQr } from './pair-phone-qr'

const SECONDS_PER_MINUTE = 60
const COPIED_FOR_MS = 1500

type CopyState = 'idle' | 'copied' | 'refused'

/** Seconds as m:ss, the way a countdown reads (600 → "10:00", 65 → "1:05"). */
export function formatCountdown(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds))
  const rest = String(whole % SECONDS_PER_MINUTE).padStart(2, '0')
  return `${Math.floor(whole / SECONDS_PER_MINUTE)}:${rest}`
}

/** Copy `text`; 'refused' where the browser has no clipboard (plain http on the LAN). */
function useCopy(text: string): { readonly copy: CopyState; readonly onCopy: () => Promise<void> } {
  const [copy, setCopy] = useState<CopyState>('idle')
  const onCopy = async () => {
    const copied = await copyToClipboard(text)
    setCopy(copied ? 'copied' : 'refused')
    if (copied) setTimeout(() => setCopy('idle'), COPIED_FOR_MS)
  }
  return { copy, onCopy }
}

function CopyButton({ copy, onCopy, label }: { readonly copy: CopyState; readonly onCopy: () => void; readonly label: string }) {
  return (
    <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onCopy} aria-label={label}>
      {copy === 'copied' ? <Check className="h-3.5 w-3.5" aria-hidden="true" /> : <Copy className="h-3.5 w-3.5" aria-hidden="true" />}
    </Button>
  )
}

function PairingCodeLine({ code }: { readonly code: string }) {
  const { copy, onCopy } = useCopy(code)
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center gap-3">
        <p className="m-0 font-mono text-2xl font-semibold tracking-widest text-foreground" data-testid="pairing-code">{code}</p>
        <CopyButton copy={copy} onCopy={onCopy} label={COPY_CODE} />
      </div>
      {copy === 'refused' && <p role="status" className="m-0 text-xs text-muted-foreground">{CODE_COPY_REFUSED}</p>}
    </div>
  )
}

function PairingLink({ link }: { readonly link: string }) {
  const { copy, onCopy } = useCopy(link)
  return (
    <div className="flex flex-col gap-1">
      <p className="m-0 text-xs text-muted-foreground">{LINK_LINE}</p>
      <div className="flex items-center gap-2">
        <code className="flex-1 select-all break-all rounded-md bg-muted px-3 py-2 font-mono text-xs text-foreground" data-testid="pairing-link">
          {link}
        </code>
        <CopyButton copy={copy} onCopy={onCopy} label={COPY_LINK} />
      </div>
      {copy === 'refused' && <p role="status" className="m-0 text-xs text-muted-foreground">{COPY_REFUSED}</p>}
    </div>
  )
}

export function LiveCode({ pairing, secondsLeft }: { readonly pairing: PairingCode; readonly secondsLeft: number }) {
  if (secondsLeft <= 0) return <p className="m-0 text-sm text-muted-foreground">{CODE_EXPIRED}</p>
  return (
    <div className="flex flex-wrap items-start gap-4 text-sm">
      <PairPhoneQr payload={pairing.qr_payload} />
      <div className="flex min-w-0 flex-1 basis-64 flex-col gap-3">
        <p className="m-0 text-muted-foreground">{SCAN_LINE}</p>
        <PairingCodeLine code={pairing.code} />
        <p className="m-0 text-xs text-muted-foreground" data-testid="pairing-countdown">{expiresIn(formatCountdown(secondsLeft))}</p>
        <PairingLink link={pairing.qr_payload} />
      </div>
    </div>
  )
}
