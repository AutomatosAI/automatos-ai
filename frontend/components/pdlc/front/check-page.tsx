'use client'

import { useCallback, useId, useState, type FormEvent } from 'react'
import { useRouter } from 'next/navigation'

import { ErrorNote, LoadFailedNote, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { listPdlcApps, startProvePr, type PdlcApp, type PdlcModuleStatus, type ProvePrRequest } from '@/lib/api/pdlc'
import { listPdlcOpenChanges, type PdlcOpenChange } from '@/lib/api/pdlc-words'
import { errorText, type ErrorText } from '@/lib/error-text'
import { changedWords } from '@/lib/pdlc/day-words'
import { pdlcChangeHref } from '@/lib/pdlc/old-links'
import { useCanActPdlc } from '../pdlc-change-proof-helpers'
import { AppChoice, NoAppYet, UntestedNote, usePickedApp } from './app-choice'
import { ChoiceList } from './choice-list'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { ChecksOffNote, ClosedPart, FRONT_BUTTON, FrontColumn, FrontSection, ViewOnlyLine } from './front-parts'
import { useLoaded } from './use-loaded'

const NO_ANSWER = 'The check did not start.'

function useStartCheck() {
  const router = useRouter()
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState<ErrorText | null>(null)
  const start = async (body: ProvePrRequest) => {
    setStarting(true)
    setError(null)
    try {
      const run = await startProvePr(body)
      router.push(pdlcChangeHref(run.run_id) as never)
    } catch (err) {
      setError(errorText(err, NO_ANSWER))
      setStarting(false)
    }
  }
  return { starting, error, start }
}

type StartCheck = ReturnType<typeof useStartCheck>

/** "Made by Sam. Changed yesterday. Last check: Safe to release." */
function aboutChange(change: PdlcOpenChange): string {
  const changed = changedWords(change.updated_at)
  return [
    change.made_by ? `Made by ${change.made_by}.` : null,
    changed ? `${changed}.` : null,
    change.last_check ? `Last check: ${change.last_check.headline}.` : null,
  ].filter(Boolean).join(' ')
}

/** The change a link asks for (`/pdlc/check?app=<id>&change=<number>`), when there is one. */
function askedChange(): number | null {
  const asked = Number(new URLSearchParams(window.location.search).get('change'))
  return Number.isInteger(asked) && asked > 0 ? asked : null
}

function OpenChanges({ app, check }: { readonly app: PdlcApp; readonly check: StartCheck }) {
  const load = useCallback(() => listPdlcOpenChanges(app.id), [app.id])
  const { data, error, loading, reload } = useLoaded(load, `Could not load the changes of ${app.name}.`)
  const [picked, setPicked] = useState<number | null>(askedChange)
  const items = data?.items ?? []
  // Until someone says how it is tested, its changes can be read here, but a check would only be refused.
  const testable = Boolean(app.check_command)
  const change = items.find((one) => one.pull === picked) ?? (items.length === 1 ? items[0] : null)

  return (
    <FrontSection title="Which change?">
      <LoadFailedNote error={error} loading={loading} onRetry={() => void reload()} />
      {!data && loading && <LoadingState label="Loading the changes" />}
      {data && items.length === 0 && <p className="text-muted-foreground">{app.name} has no change waiting to go in.</p>}
      {items.length > 0 && (
        <>
          <ChoiceList
            legend={`Changes of ${app.name}`}
            name="pdlc-change"
            choices={items.map((one) => ({ id: String(one.pull), label: one.title, under: aboutChange(one) }))}
            picked={change ? String(change.pull) : null}
            onPick={(id) => setPicked(Number(id))}
            disabled={check.starting || !testable}
          />
          {testable && (
            <Button
              type="button"
              className={`${FRONT_BUTTON} self-start`}
              disabled={check.starting || change === null}
              onClick={() => { if (change) void check.start({ app_id: app.id, repo: app.repository, pull: change.pull }) }}
            >
              {check.starting ? 'Starting…' : 'Check this change'}
            </Button>
          )}
        </>
      )}
    </FrontSection>
  )
}

function PasteLink({ app, check }: { readonly app: PdlcApp | null; readonly check: StartCheck }) {
  const id = useId()
  const [link, setLink] = useState('')
  const submit = (event: FormEvent) => {
    event.preventDefault()
    const address = link.trim()
    // The link says which repository it is in. The app is named only when it is that one: two apps can share it.
    const sameApp = app !== null && address.toLowerCase().includes(`/${app.repository.toLowerCase()}/`)
    void check.start({ pr_url: address, ...(sameApp ? { app_id: app.id } : {}) })
  }
  return (
    <ClosedPart title="Or paste a link to the change">
      <form onSubmit={submit} className="flex flex-col gap-2">
        <label htmlFor={id}>The link to it on GitHub</label>
        <div className="flex flex-wrap gap-2.5">
          <Input
            id={id}
            type="url"
            required
            value={link}
            onChange={(event) => setLink(event.target.value)}
            placeholder="https://github.com/northwind/customer-portal/pull/17"
            className="h-12 min-w-0 flex-[1_1_220px] rounded-lg bg-card px-4 text-base"
          />
          <Button type="submit" variant="outline" className={FRONT_BUTTON} disabled={check.starting || !link.trim()}>
            {check.starting ? 'Starting…' : 'Check it'}
          </Button>
        </div>
      </form>
    </ClosedPart>
  )
}

function PickAndCheck({ apps }: { readonly apps: readonly PdlcApp[] }) {
  const { app, pick } = usePickedApp(apps)
  const check = useStartCheck()
  return (
    <>
      <AppChoice apps={apps} app={app} onPick={pick} disabled={check.starting} />
      {app && <UntestedNote app={app}>so a check can&apos;t say whether a change is safe.</UntestedNote>}
      {app && <OpenChanges key={app.id} app={app} check={check} />}
      <ErrorNote error={check.error} className="text-sm" />
      {apps.some((one) => one.check_command) && <PasteLink app={app} check={check} />}
    </>
  )
}

/** `/pdlc/check`: pick an app, pick one of its changes, and find out whether it is safe to release. */
export function PdlcCheckPage({ status }: { readonly status: PdlcModuleStatus }) {
  const canAct = useCanActPdlc()
  const canCheck = canAct && status.sandboxes_enabled !== false
  const load = useCallback(() => listPdlcApps(), [])
  const { data, error, loading, reload } = useLoaded(canCheck ? load : null, 'Could not load your apps.')
  return (
    <FrontColumn>
      <FrontHeader back title="Check a change" lede="Find out whether a change is safe to release, in one sentence." />
      {!canAct && <ViewOnlyLine />}
      <ChecksOffNote enabled={status.sandboxes_enabled} />
      <LoadFailedNote error={error} loading={loading} onRetry={() => void reload()} />
      {!data && loading && <LoadingState label="Loading your apps" />}
      {data && (data.items.length === 0 ? <NoAppYet canAct={canAct} /> : <PickAndCheck apps={data.items} />)}
    </FrontColumn>
  )
}
