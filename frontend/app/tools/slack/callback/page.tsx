'use client'

/**
 * PRD-314: where Slack returns after Allow or Cancel. The same path is the redirect address in the Slack app's
 * manifest and in `orchestrator/channels/slack_app/oauth.py` (`CALLBACK_PATH`). What it does is
 * `useSlackReturn`; this draws the wait, and a failure with a way on.
 */
import Link from 'next/link'
import { Loader2 } from 'lucide-react'

import { AddToSlack } from '@/components/settings/sections/channels/add-to-slack'
import {
  BACK_TO_CHANNELS, CONNECTING_LINE, CONNECTING_TITLE, NOT_CONNECTED_TITLE, TRY_AGAIN,
} from '@/components/settings/sections/channels/slack-connect'
import { useSlackReturn } from '@/components/settings/sections/channels/use-slack-return'
import { Button } from '@/components/ui/button'
import { settingsSectionHref } from '@/lib/settings/sections'

const FRAME = 'flex min-h-screen flex-col items-center justify-center gap-4 bg-background p-6 text-center text-foreground'
const LINE = 'm-0 max-w-[52ch] text-sm leading-normal text-muted-foreground'

export default function SlackCallbackPage() {
  const { result, resend } = useSlackReturn()
  if (result.phase === 'working') {
    return (
      <div className={FRAME} role="status">
        <Loader2 className="h-10 w-10 animate-spin text-muted-foreground" aria-hidden="true" />
        <h1 className="m-0 text-xl font-semibold">{CONNECTING_TITLE}</h1>
        <p className={LINE}>{CONNECTING_LINE}</p>
      </div>
    )
  }
  return (
    <div className={FRAME}>
      <h1 className="m-0 text-xl font-semibold">{NOT_CONNECTED_TITLE}</h1>
      <p role="alert" className={LINE}>{result.message}</p>
      <div className="flex flex-wrap items-start justify-center gap-3">
        {result.canResend ? <Button type="button" onClick={resend}>{TRY_AGAIN}</Button> : <AddToSlack />}
        <Button asChild variant="outline"><Link href={settingsSectionHref('channels')}>{BACK_TO_CHANNELS}</Link></Button>
      </div>
    </div>
  )
}
