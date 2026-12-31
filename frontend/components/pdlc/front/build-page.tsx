'use client'

import { useCallback, useEffect, useState, type FormEvent } from 'react'
import Link from 'next/link'

import { ErrorNote, LoadFailedNote, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { apiClient } from '@/lib/api-client'
import { listPdlcApps, type PdlcApp, type PdlcModuleStatus } from '@/lib/api/pdlc'
import { ticketHref } from '@/lib/ticket-links'
import { ticketNumber } from '@/lib/ticket-number'
import { useCanActPdlc } from '../pdlc-change-proof-helpers'
import { AppChoice, NoAppYet, UntestedNote, usePickedApp } from './app-choice'
import { ChoiceList } from './choice-list'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { ChecksOffNote, ClosedPart, FRONT_BUTTON, FRONT_LINK, FrontColumn, SaidLine, ViewOnlyLine } from './front-parts'
import { useBuild, type BuildState, type OpenTicket } from './use-build'
import { useLoaded } from './use-loaded'

const TICKETS_SHOWN = 50
const SEARCH_WAIT_MS = 300
const OPEN_STATUSES = 'inbox,assigned,in_progress,review,blocked'

/** Open tickets, newest first. A step of a mission has no number of its own and can't be built by itself. */
async function openTickets(search: string): Promise<readonly OpenTicket[]> {
  const query = new URLSearchParams({ status: OPEN_STATUSES, view: 'card', limit: String(TICKETS_SHOWN) })
  if (search) query.set('search', search)
  const answer = await apiClient.request<{ tasks?: OpenTicket[] }>(`/api/v1/tasks?${query.toString()}`)
  return (answer.tasks ?? []).filter((ticket) => typeof ticket.workspace_seq === 'number')
}

/** `value`, once typing has stopped for a moment. */
function useSettled(value: string): string {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), SEARCH_WAIT_MS)
    return () => clearTimeout(timer)
  }, [value])
  return settled
}

/** What was typed is a ticket now: it can be tried again without making another, or left on the board. */
function SavedTicket({ build }: { readonly build: BuildState }) {
  if (!build.made || build.busy) return null
  return (
    <p className="text-sm">
      What you wrote is saved as{' '}
      <Link href={ticketHref(build.made.id) as never} className={FRONT_LINK}>ticket {ticketNumber(build.made) ?? build.made.title}</Link>.{' '}
      <button type="button" className={FRONT_LINK} onClick={build.forget}>Write something else instead</button>
    </p>
  )
}

/** Why nothing can be built in this app now; null when something can. */
function whyNotIn(app: PdlcApp | null): string | null {
  if (!app) return 'Pick an app first.'
  return app.check_command ? null : `Someone has to say how ${app.name} is tested first.`
}

function Describe({ app, build }: { readonly app: PdlcApp | null; readonly build: BuildState }) {
  const [text, setText] = useState('')
  const [missing, setMissing] = useState<string | null>(null)
  const submit = (event: FormEvent) => {
    event.preventDefault()
    const lacks = !text.trim() ? 'Write what you want first.' : whyNotIn(app)
    setMissing(lacks)
    if (app && !lacks) void build.fromText(app.id, text)
  }
  return (
    <form onSubmit={submit} className="flex flex-col gap-3.5">
      <label htmlFor="pdlc-build-text" className="font-serif text-[22px] font-medium leading-tight">What do you want?</label>
      <Textarea
        id="pdlc-build-text"
        rows={5}
        value={text}
        // Saved as a ticket already: what is sent on a second try is that ticket, so the words stay as they are.
        readOnly={build.busy || build.made !== null}
        onChange={(event) => { setText(event.target.value); setMissing(null) }}
        placeholder="Customers can choose a delivery day when they order. If a day is full, it is greyed out."
        aria-describedby="pdlc-build-help"
        className="rounded-lg bg-card px-4 py-3 text-base"
      />
      <p id="pdlc-build-help" className="text-sm text-muted-foreground">
        Say who it is for and how you will know that it works. You agree what &ldquo;done&rdquo; means before the work starts, and someone approves the result before it goes live.
      </p>
      <Button type="submit" className={`${FRONT_BUTTON} self-start`} disabled={build.busy}>
        {build.busy ? 'Starting…' : build.made ? 'Try to start it again' : 'Start'}
      </Button>
      {missing && <p role="alert" className="text-sm text-destructive">{missing}</p>}
      <ErrorNote error={build.error} className="text-sm" />
      <SavedTicket build={build} />
    </form>
  )
}

function TicketPicker({ app, build }: { readonly app: PdlcApp | null; readonly build: BuildState }) {
  const [search, setSearch] = useState('')
  const [picked, setPicked] = useState<OpenTicket | null>(null)
  const [missing, setMissing] = useState<string | null>(null)
  const start = () => {
    const lacks = !picked ? 'Pick a ticket first.' : whyNotIn(app)
    setMissing(lacks)
    if (app && picked && !lacks) void build.fromTicket(app.id, picked)
  }
  const asked = useSettled(search.trim())
  const load = useCallback(() => openTickets(asked), [asked])
  const { data, error, loading, reload } = useLoaded(load, 'Could not load the tickets.')
  return (
    <div className="flex flex-col gap-3.5">
      <label htmlFor="pdlc-build-search">Find a ticket by its title or number</label>
      <Input id="pdlc-build-search" type="search" value={search} onChange={(event) => { setSearch(event.target.value); setPicked(null) }} className="h-12 rounded-lg bg-card px-4 text-base" />
      <LoadFailedNote error={error} loading={loading} onRetry={() => void reload()} />
      {!data && loading && <LoadingState label="Loading the tickets" />}
      <SaidLine className="text-muted-foreground">
        {data?.length === 0 ? (asked ? 'No open ticket matches that.' : 'There is no open ticket.') : null}
      </SaidLine>
      {data && data.length > 0 && (
        <ChoiceList
          legend="Open tickets"
          name="pdlc-ticket"
          choices={data.map((ticket) => ({ id: String(ticket.id), label: ticket.title, aside: ticketNumber(ticket) }))}
          picked={picked ? String(picked.id) : null}
          onPick={(id) => { setPicked(data.find((ticket) => String(ticket.id) === id) ?? null); setMissing(null) }}
          disabled={build.busy}
        />
      )}
      {data?.length === TICKETS_SHOWN && <p className="text-sm text-muted-foreground">These are the newest {TICKETS_SHOWN}. Search to find an older one.</p>}
      <Button type="button" variant="outline" className={`${FRONT_BUTTON} self-start`} disabled={build.busy} onClick={start}>
        {build.busy ? 'Starting…' : 'Build this ticket'}
      </Button>
      {missing && <p role="alert" className="text-sm text-destructive">{missing}</p>}
      <ErrorNote error={build.error} className="text-sm" />
    </div>
  )
}

/** Drawn when it is opened: the tickets are asked for only by someone who wants one. */
function PickTicket({ app }: { readonly app: PdlcApp | null }) {
  const [opened, setOpened] = useState(false)
  const build = useBuild()
  return (
    <ClosedPart title="Or pick a ticket you already have" onOpen={() => setOpened(true)}>
      {opened && <TicketPicker app={app} build={build} />}
    </ClosedPart>
  )
}

function Build({ apps }: { readonly apps: readonly PdlcApp[] }) {
  const { app, pick } = usePickedApp(apps)
  const build = useBuild()
  return (
    <>
      <AppChoice apps={apps} app={app} onPick={pick} disabled={build.busy} />
      {app && <UntestedNote app={app}>so nothing can be built in it.</UntestedNote>}
      <Describe app={app} build={build} />
      <PickTicket app={app} />
    </>
  )
}

/** `/pdlc/build`: say what you want, or pick a ticket, and have it built. */
export function PdlcBuildPage({ status }: { readonly status: PdlcModuleStatus }) {
  const canAct = useCanActPdlc()
  const canBuild = canAct && status.sandboxes_enabled !== false
  const load = useCallback(() => listPdlcApps(), [])
  const { data, error, loading, reload } = useLoaded(canBuild ? load : null, 'Could not load your apps.')
  return (
    <FrontColumn>
      <FrontHeader back title="Build something new" lede="Describe it, or point to a ticket. You approve it before it goes live." />
      {!canAct && <ViewOnlyLine />}
      <ChecksOffNote enabled={status.sandboxes_enabled} />
      <LoadFailedNote error={error} loading={loading} onRetry={() => void reload()} />
      {!data && loading && <LoadingState label="Loading your apps" />}
      {data && (data.items.length === 0 ? <NoAppYet canAct={canAct} /> : <Build apps={data.items} />)}
    </FrontColumn>
  )
}
