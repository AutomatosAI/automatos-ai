'use client'

import { useCallback, useState } from 'react'
import Link from 'next/link'

import { LoadFailedNote, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { listPdlcChanges, type PdlcApp, type PdlcChangeSummary } from '@/lib/api/pdlc'
import { listPdlcOpenChanges, type PdlcChangeWords, type PdlcHome, type PdlcOpenChange } from '@/lib/api/pdlc-words'
import { changedWords, dayWords } from '@/lib/pdlc/day-words'
import { PDLC_HREF, pdlcChangeHref } from '@/lib/pdlc/old-links'
import { cn } from '@/lib/utils'
import { ChangeRow } from './every-day'
import { ClosedPart, FRONT_BUTTON, FRONT_LINK, FRONT_LIST, FrontSection } from './front-parts'
import { useLoaded } from './use-loaded'

/** How far back "Earlier checks" looks: the most the server gives at once. */
const EARLIER_MAX = 100

function checkHref(appId: string, pull: number): string {
  return `${PDLC_HREF.check}?${new URLSearchParams({ app: appId, change: String(pull) }).toString()}`
}

function UncheckedRow({ app, change, canCheck }: { readonly app: PdlcApp; readonly change: PdlcOpenChange; readonly canCheck: boolean }) {
  const about = [change.made_by && `Made by ${change.made_by}`, changedWords(change.updated_at)].filter(Boolean).join('. ')
  return (
    <li className="flex flex-wrap items-center gap-x-6 gap-y-4 px-4 py-[22px] sm:px-6">
      <div className="min-w-0 flex-[1_1_260px] break-words sm:flex-[1_1_380px]">
        <p className="text-lg font-semibold leading-snug">{change.title}</p>
        <p className="mt-0.5">Not checked yet.</p>
        {about && <p className="mt-1.5 text-sm text-muted-foreground">{about}.</p>}
      </div>
      {canCheck && (
        <Button asChild variant="outline" className={cn(FRONT_BUTTON, 'w-full sm:w-auto')}>
          <Link href={checkHref(app.id, change.pull) as never}>Check it<span className="sr-only">: {change.title}</span></Link>
        </Button>
      )}
    </li>
  )
}

/** This app's changes on the front page: what waits for this person, then what is being checked. */
function ofThisApp(home: PdlcHome | null, appId: string): readonly PdlcChangeWords[] {
  return [...(home?.waiting ?? []), ...(home?.checking ?? [])].filter((change) => change.app?.id === appId)
}

/** Every change of the app that is not in yet: those the front page knows, then the rest of what GitHub has open. */
interface AppChangesProps {
  readonly app: PdlcApp
  readonly home: PdlcHome | null
  readonly canCheck: boolean
  /** The page's one loud button is another one now. */
  readonly quiet: boolean
}

export function AppChanges({ app, home, canCheck, quiet }: AppChangesProps) {
  const load = useCallback(() => listPdlcOpenChanges(app.id), [app.id])
  const { data, error, loading, reload } = useLoaded(load, 'Could not load the changes from GitHub.')
  const known = ofThisApp(home, app.id)
  const mine = new Set((home?.waiting ?? []).map((change) => change.run_id))
  const shown = new Set(known.map((change) => change.run_id))
  // This list asked GitHub, the front page didn't: what it says about the same check is the newer word.
  const fresh = new Map((data?.items ?? []).flatMap((change) => (change.last_check ? [[change.last_check.run_id, change.last_check] as const] : [])))
  const others = (data?.items ?? []).filter((change) => !change.last_check || !shown.has(change.last_check.run_id))
  return (
    <FrontSection title="Its changes">
      {known.length + others.length > 0 && (
        <ul className={FRONT_LIST}>
          {known.map((change) => <ChangeRow key={change.run_id} change={fresh.get(change.run_id) ?? change} quiet={quiet || !mine.has(change.run_id)} />)}
          {others.map((change) => (change.last_check
            ? <ChangeRow key={change.pull} change={change.last_check} quiet />
            : <UncheckedRow key={change.pull} app={app} change={change} canCheck={canCheck} />))}
        </ul>
      )}
      <LoadFailedNote error={error} loading={loading} onRetry={() => void reload()} />
      {!data && loading && <LoadingState label="Loading the changes" />}
      {data && known.length + others.length === 0 && <p className="text-muted-foreground">No change is waiting to go in.</p>}
      <EarlierChecks app={app} />
    </FrontSection>
  )
}

/** Two apps can be in one repository: the server says whose a check is. One without its words is known by the repository. */
function isOfApp(item: PdlcChangeSummary, app: PdlcApp): boolean {
  return item.in_words?.app ? item.in_words.app.id === app.id : item.repo?.toLowerCase() === app.repository.toLowerCase()
}

function EarlierRow({ item }: { readonly item: PdlcChangeSummary }) {
  const words = item.in_words
  return (
    <li className="flex flex-wrap gap-x-3 break-words">
      <Link href={pdlcChangeHref(item.run_id) as never} className={cn(FRONT_LINK, 'min-w-0')}>{words?.what || item.about || item.title}</Link>
      {words && <span>{words.headline}</span>}
      <span className="text-muted-foreground">{dayWords(words?.at ?? item.started_at)}</span>
    </li>
  )
}

function EarlierList({ app }: { readonly app: PdlcApp }) {
  const load = useCallback(() => listPdlcChanges(EARLIER_MAX), [])
  const { data, error, loading, reload } = useLoaded(load, 'Could not load the earlier checks.')
  const items = (data?.items ?? []).filter((item) => isOfApp(item, app))
  return (
    <>
      <LoadFailedNote error={error} loading={loading} onRetry={() => void reload()} />
      {!data && loading && <LoadingState label="Loading the earlier checks" />}
      {data && items.length === 0 && <p className="text-muted-foreground">There is none yet.</p>}
      <ul className="flex flex-col gap-2">
        {items.map((item) => <EarlierRow key={item.run_id} item={item} />)}
      </ul>
    </>
  )
}

/** Every check there was, closed: asked for only by someone who looks for one. */
function EarlierChecks({ app }: { readonly app: PdlcApp }) {
  const [opened, setOpened] = useState(false)
  return (
    <ClosedPart title="Earlier checks" level={3} onOpen={() => setOpened(true)}>
      {opened && <EarlierList app={app} />}
    </ClosedPart>
  )
}
