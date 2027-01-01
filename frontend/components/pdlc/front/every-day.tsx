'use client'

import type { ReactNode } from 'react'
import Link from 'next/link'

import { Button } from '@/components/ui/button'
import type { PdlcAppWords, PdlcChangeWords, PdlcFinishedWords, PdlcHome } from '@/lib/api/pdlc-words'
import { PDLC_HREF } from '@/lib/pdlc/old-links'
import { cn } from '@/lib/utils'
import { AppStateIcon, FRONT_BUTTON, FRONT_LINK, FRONT_LIST, FrontSection, QuietLink, VerdictIcon, verdictText } from './front-parts'
import { appSentence, finishedSentence } from './plain-app'

function changeName(change: PdlcChangeWords): string {
  return change.app ? `${change.app.name}: ${change.what}` : change.what
}

/** Where a row's button and links go. The example draws the same page with nothing to press. */
export interface EveryDayLinks {
  readonly button: (href: string, label: string, about: string, quiet: boolean) => ReactNode
  readonly link: (href: string, label: string, className?: string) => ReactNode
}

export const REAL_LINKS: EveryDayLinks = {
  button: (href, label, about, quiet) => (
    <Button asChild variant={quiet ? 'outline' : 'default'} className={cn(FRONT_BUTTON, 'w-full sm:w-auto')}>
      <Link href={href}>
        {label}
        <span className="sr-only">: {about}</span>
      </Link>
    </Button>
  ),
  link: (href, label, className) => (
    <Link href={href} className={cn(FRONT_LINK, className)}>{label}</Link>
  ),
}

interface RowLook {
  readonly links?: EveryDayLinks
  /** Nothing has to be done by this person: its button only looks. */
  readonly quiet?: boolean
}

export function ChangeRow({ change, links = REAL_LINKS, quiet = false }: RowLook & { readonly change: PdlcChangeWords }) {
  return (
    <li className="flex flex-wrap items-center gap-x-6 gap-y-4 px-4 py-[22px] sm:px-6">
      <div className="flex min-w-0 flex-[1_1_260px] gap-3.5 sm:flex-[1_1_380px]">
        <VerdictIcon verdict={change.verdict} />
        <div className="min-w-0 break-words">
          <p className={cn('text-lg font-semibold leading-snug', verdictText(change.verdict))}>{change.headline}</p>
          {change.why && <p className="mt-0.5">{change.why}</p>}
          <p className="mt-1.5 text-sm text-muted-foreground">{changeName(change)}</p>
        </div>
      </div>
      {links.button(change.href, change.action, changeName(change), quiet)}
    </li>
  )
}

export function ChangeRows({ title, changes, links, quiet }: RowLook & { readonly title: string; readonly changes: readonly PdlcChangeWords[] }) {
  if (changes.length === 0) return null
  return (
    <FrontSection title={title}>
      <ul className={FRONT_LIST}>
        {changes.map((change) => <ChangeRow key={change.run_id} change={change} links={links} quiet={quiet} />)}
      </ul>
    </FrontSection>
  )
}

function AppRows({ apps, links }: { readonly apps: readonly PdlcAppWords[]; readonly links: EveryDayLinks }) {
  return (
    <ul className={FRONT_LIST}>
      {apps.map((app) => (
        <li key={app.id} className="flex flex-wrap items-center gap-x-5 gap-y-1.5 px-4 py-4 sm:px-6">
          {links.link(app.href, app.name, 'min-w-0 flex-[1_1_200px] break-words text-base font-medium')}
          <span className="flex min-w-0 flex-[2_1_240px] items-center gap-2 text-muted-foreground sm:flex-[2_1_300px]">
            <AppStateIcon state={app.state} />
            <span className="min-w-0">{appSentence(app)}</span>
          </span>
        </li>
      ))}
    </ul>
  )
}

function FinishedThisWeek({ finished, links }: { readonly finished: readonly PdlcFinishedWords[]; readonly links: EveryDayLinks }) {
  if (finished.length === 0) return null
  return (
    <FrontSection title="Finished this week">
      <ul className="flex flex-col gap-2.5">
        {finished.map((item) => (
          <li key={`${item.href} ${item.at ?? ''} ${item.text}`} className="text-muted-foreground">
            {links.link(item.href, finishedSentence(item), 'no-underline hover:underline hover:text-foreground')}
          </li>
        ))}
      </ul>
    </FrontSection>
  )
}

/** "2 changes are waiting for you." */
export function waitingWords(total: number): string {
  if (total <= 0) return 'Nothing is waiting for you.'
  return total === 1 ? '1 change is waiting for you.' : `${total} changes are waiting for you.`
}

export interface EveryDayProps {
  readonly home: PdlcHome
  readonly links?: EveryDayLinks
  /** Drawn beside the title of the apps: "Connect another app", for who may. */
  readonly besideApps?: ReactNode
  /** Drawn under the list of apps. */
  readonly underApps?: ReactNode
}

/** The front page once there is an app: what waits for this person, then their apps, then what is done. */
export function EveryDay({ home, links = REAL_LINKS, besideApps, underApps }: EveryDayProps) {
  const more = home.waiting_total - home.waiting.length
  return (
    <>
      <div className="flex flex-col gap-3 empty:hidden">
        <ChangeRows title="Waiting for you" changes={home.waiting} links={links} />
        {home.waiting.length > 0 && more > 0 && (
          <p className="text-sm text-muted-foreground">
            {more === 1 ? 'And 1 more. It appears' : `And ${more} more. They appear`} here as you finish these.
          </p>
        )}
      </div>
      <ChangeRows title="Happening now" changes={home.checking} links={links} quiet />
      <FrontSection title="Your apps" action={besideApps}>
        {home.apps.length > 0
          ? <AppRows apps={home.apps} links={links} />
          : <p className="text-muted-foreground">No app is connected.</p>}
        {underApps}
      </FrontSection>
      <FinishedThisWeek finished={home.finished} links={links} />
    </>
  )
}

/** Another app, for who may connect one. */
export function ConnectAnother() {
  return <Button asChild variant="outline" className={FRONT_BUTTON}><Link href={PDLC_HREF.connect}>Connect another app</Link></Button>
}

/** Under the apps: the settings, quietly, for everyone. */
export function UnderApps() {
  return <QuietLink href={PDLC_HREF.settings}>Who approves, and your GitHub name</QuietLink>
}
