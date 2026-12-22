'use client'

/**
 * PRD-293 US-409 — Send test, in the side column: it fires a dummy callback through the site's saved destination
 * (`POST /api/sites/{id}/callback/test`) and lists each destination's result in words. It waits, saying why,
 * while the callback has unsaved changes, is off, or has no destination.
 */
import { useState } from 'react'

import { SideCard } from '@/components/settings/parts/section-frame'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { Button } from '@/components/ui/button'
import { PLATFORM_LABEL } from '@/lib/channels/types'
import { sendCallbackTest } from '@/lib/sites/api'
import type { CallbackTestDestinationResult, CallbackTestResponse } from '@/lib/sites/api'
import type { Site } from '@/lib/sites/types'
import {
  DELIVERED, NOT_DELIVERED, SEND_TEST, SENDING_TEST, TEST_LINE, TEST_NOTHING_TRIED, TEST_PICK_DESTINATION,
  TEST_NOT_SENT, TEST_SAVE_FIRST, TEST_TITLE, TEST_TURN_ON, testDispatched,
} from './copy'
import { messageOf } from './refusal'
import { callbackOf } from './site-model'

function waitReason(site: Site, unsaved: boolean): string | null {
  const saved = callbackOf(site)
  if (unsaved) return TEST_SAVE_FIRST
  if (!saved.enabled) return TEST_TURN_ON
  return saved.destinations.length === 0 ? TEST_PICK_DESTINATION : null
}

function resultLine(result: CallbackTestDestinationResult): string {
  const where = PLATFORM_LABEL[result.platform ?? result.destination_type] ?? result.platform ?? result.destination_type
  const target = result.target ? ` → ${result.target}` : ''
  const error = result.error ? ` — ${result.error}` : ''
  return `${result.success ? DELIVERED : NOT_DELIVERED}: ${where}${target} (${result.latency_ms}ms)${error}`
}

function TestResult({ result }: { readonly result: CallbackTestResponse }) {
  return (
    <div className="flex flex-col gap-1 text-[12.5px]" data-testid="callback-test-result">
      <p className="m-0 font-medium text-foreground">{testDispatched(result.request_id)}</p>
      {result.results.length === 0
        ? <p className="m-0 text-muted-foreground">{TEST_NOTHING_TRIED}</p>
        : result.results.map((line, index) => (
          <p key={index} className={line.success ? 'm-0 text-foreground' : 'm-0 text-destructive'}>{resultLine(line)}</p>
        ))}
    </div>
  )
}

export function CallbackTestCard({ site, unsaved }: { readonly site: Site; readonly unsaved: boolean }) {
  const [sending, setSending] = useState(false)
  const [result, setResult] = useState<CallbackTestResponse | null>(null)
  const [refused, setRefused] = useState<string | null>(null)
  const reason = waitReason(site, unsaved)
  const send = async () => {
    setSending(true)
    setResult(null)
    setRefused(null)
    try {
      setResult(await sendCallbackTest(site.id))
    } catch (error) {
      setRefused(messageOf(error, TEST_NOT_SENT))
    } finally {
      setSending(false)
    }
  }
  return (
    <SideCard title={TEST_TITLE} testId="callback-test">
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">{reason ?? TEST_LINE}</p>
      <div className="flex">
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={sending || reason !== null} onClick={() => { void send() }}>
          {sending ? SENDING_TEST : SEND_TEST}
        </Button>
      </div>
      {refused && <p role="alert" className="m-0 text-[12.5px] text-destructive">{refused}</p>}
      {result && <TestResult result={result} />}
    </SideCard>
  )
}
