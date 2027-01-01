'use client'

import { useCallback, useEffect, useState } from 'react'
import Link from 'next/link'
import { useRouter } from 'next/navigation'

import { LoadFailedNote, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import type { PdlcModuleStatus } from '@/lib/api/pdlc'
import { getPdlcHome, type PdlcHome } from '@/lib/api/pdlc-words'
import { movedPdlcAddress, PDLC_HREF } from '@/lib/pdlc/old-links'
import { useCanActPdlc } from '../pdlc-change-proof-helpers'
import { ConnectAnother, EveryDay, UnderApps, waitingWords } from './every-day'
import { ExampleHome } from './example-home'
import { FirstVisit } from './first-visit'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { ChecksOffNote, FRONT_BUTTON, FrontColumn, useTitleFocus, ViewOnlyLine } from './front-parts'
import { useAskAgain, useAskOnReturn, useLoaded } from './use-loaded'

/** Follows an address of the old page (`?tab=`, `?open=connect`, `#blueprints-<app>`) to the page it is now. */
function useMovedAddress(): boolean {
  const router = useRouter()
  const [moving, setMoving] = useState(false)
  useEffect(() => {
    const follow = () => {
      const next = movedPdlcAddress(window.location.search, window.location.hash)
      if (next === null) return
      setMoving(true)
      router.replace(next as never)
    }
    follow()
    window.addEventListener('hashchange', follow)
    return () => window.removeEventListener('hashchange', follow)
  }, [router])
  return moving
}

function StartButtons() {
  return (
    <>
      <Button asChild className={FRONT_BUTTON}><Link href={PDLC_HREF.check}>Check a change</Link></Button>
      <Button asChild variant="outline" className={FRONT_BUTTON}><Link href={PDLC_HREF.build}>Build something new</Link></Button>
    </>
  )
}

function SetUp({ home, status }: { readonly home: PdlcHome; readonly status: PdlcModuleStatus }) {
  const canAct = useCanActPdlc()
  const checksOn = status.sandboxes_enabled !== false
  return (
    <>
      <FrontHeader title="Apps" lede={waitingWords(home.waiting_total)} actions={canAct && checksOn ? <StartButtons /> : undefined} />
      {!canAct && <ViewOnlyLine />}
      <ChecksOffNote enabled={status.sandboxes_enabled} />
      <EveryDay home={home} besideApps={canAct ? <ConnectAnother /> : undefined} underApps={<UnderApps />} />
    </>
  )
}

export interface PdlcHomePageProps {
  readonly status: PdlcModuleStatus
  /** How often a page with something running asks again. */
  readonly pollMs?: number
}

/** `/pdlc`: what to do first when there is no app, and what waits for you when there is. */
export function PdlcHomePage({ status, pollMs }: PdlcHomePageProps) {
  const moving = useMovedAddress()
  const canAct = useCanActPdlc()
  const load = useCallback(() => getPdlcHome(), [])
  const { data: home, error, loading, reload } = useLoaded(load, 'Could not load your apps.')
  const [example, setExample] = useState(false)
  const column = useTitleFocus(example)
  const running = home !== null && (home.checking.length > 0 || home.apps.some((app) => app.state === 'checking'))
  useAskAgain(running, reload, pollMs)
  useAskOnReturn(() => void reload())

  if (moving) return <LoadingState variant="page" label="Opening the page this moved to" />
  const failed = <LoadFailedNote error={error} loading={loading} onRetry={() => void reload()} />
  if (!home) {
    return (
      <FrontColumn>
        <FrontHeader title="Apps" />
        {failed}
        {loading && <LoadingState label="Loading your apps" />}
      </FrontColumn>
    )
  }
  // An app may be gone while a change of it still waits for someone.
  const setUp = home.apps.length > 0 || home.waiting_total > 0 || home.checking.length > 0
  return (
    <div ref={column}>
      <FrontColumn>
        {error && failed}
        {setUp && <SetUp home={home} status={status} />}
        {!setUp && example && <ExampleHome onBack={() => setExample(false)} />}
        {!setUp && !example && (
          <FirstVisit canAct={canAct} sandboxesEnabled={status.sandboxes_enabled} onSeeExample={() => setExample(true)} />
        )}
      </FrontColumn>
    </div>
  )
}
