'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import Link from 'next/link'
import { useRouter } from 'next/navigation'

import { ErrorNote, LoadFailedNote, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { getPdlcApp, getPdlcProtection, type PdlcApp, type PdlcModuleStatus } from '@/lib/api/pdlc'
import { getPdlcHome, type PdlcAppWords, type PdlcHome } from '@/lib/api/pdlc-words'
import { useScrollToHash } from '@/hooks/use-scroll-to-hash'
import { PDLC_HREF, pdlcAppHref } from '@/lib/pdlc/old-links'
import { PdlcAppDetails } from '../pdlc-app-details'
import { PdlcBlueprintPanel } from '../pdlc-blueprint-panel'
import { useCanActPdlc, useCanManagePdlc } from '../pdlc-change-proof-helpers'
import { PdlcEnvironmentsPanel } from '../pdlc-environments-panel'
import { AppChanges } from './app-changes'
import { ConfirmTesting } from './confirm-testing'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { AppStateIcon, ChecksOffNote, ClosedPart, EngineersPart, FRONT_BUTTON, FrontColumn, FrontSection, ViewOnlyLine } from './front-parts'
import { appSentence } from './plain-app'
import { useFirstCheck, type CheckRun, type FirstCheck } from './use-first-check'
import { useAskAgain, useLoaded } from './use-loaded'

/** The first check the address names (`?check=<run>&commit=<version>`): the connect page started it. */
function startedCheck(): CheckRun | null {
  const query = new URLSearchParams(window.location.search)
  const runId = query.get('check')
  return runId ? { runId, commit: query.get('commit') ?? undefined } : null
}

/** Watches a check the connect page started. Its name leaves the address, so an old link never asks for it again. */
function useFollowed(appId: string, check: FirstCheck): void {
  const router = useRouter()
  const [followed] = useState(startedCheck)
  const begun = useRef(false)
  const { start } = check
  useEffect(() => {
    if (!followed || begun.current) return
    begun.current = true
    void start({ run: followed })
    router.replace(`${pdlcAppHref(appId)}${window.location.hash}` as never)
  }, [followed, start, router, appId])
}

function FirstCheckPart({ app, words, check, canRun }: { readonly app: PdlcApp; readonly words: PdlcAppWords | null; readonly check: FirstCheck; readonly canRun: boolean }) {
  const offered = canRun && !check.running && !check.left && words?.state === 'not_checked' && Boolean(app.check_command)
  return (
    <div className="flex flex-col gap-3 empty:hidden">
      {check.running && <p role="status">The check of {app.name} is running. It can take a few minutes, and you can leave this page.</p>}
      {check.finished && <p role="status">The check of {app.name} is finished.</p>}
      <ErrorNote error={check.error} className="text-sm" />
      {check.left && !check.running && (
        <div className="flex flex-wrap items-center gap-4">
          <p>The check was still running when we last looked.</p>
          <Button type="button" variant="outline" className={FRONT_BUTTON} onClick={() => { if (check.left) void check.start({ run: check.left }) }}>Look again</Button>
        </div>
      )}
      {offered && (
        <Button type="button" className={`${FRONT_BUTTON} self-start`} onClick={() => void check.start()}>Run the first check</Button>
      )}
    </div>
  )
}

function StartButtons({ appId }: { readonly appId: string }) {
  const query = `?${new URLSearchParams({ app: appId }).toString()}`
  return (
    <>
      <Button asChild className={FRONT_BUTTON}><Link href={`${PDLC_HREF.check}${query}` as never}>Check a change</Link></Button>
      <Button asChild variant="outline" className={FRONT_BUTTON}><Link href={`${PDLC_HREF.build}${query}` as never}>Build something new</Link></Button>
    </>
  )
}

interface AppSetupProps {
  readonly app: PdlcApp
  readonly check: FirstCheck
  readonly onChanged: () => void
  readonly editing: boolean
  readonly onEditing: (editing: boolean) => void
  readonly pollMs?: number
}

function AppSetup({ app, check, onChanged, editing, onEditing, pollMs }: AppSetupProps) {
  const canAct = useCanActPdlc()
  const canManage = useCanManagePdlc()
  const load = useCallback(() => getPdlcProtection(app.id), [app.id])
  const protection = useLoaded(load, 'Could not read the branch protection.')
  return (
    <FrontSection title="How it is set up">
      <ClosedPart title="Where it runs" level={3}>
        <PdlcEnvironmentsPanel appId={app.id} appName={app.name} canManage={canManage} />
      </ClosedPart>
      <ClosedPart title="Automations that go with it" level={3}>
        <PdlcBlueprintPanel appId={app.id} appName={app.name} canManage={canManage} />
      </ClosedPart>
      <EngineersPart level={3} open={editing}>
        <PdlcAppDetails
          app={app}
          protection={protection.data}
          protectionError={protection.error}
          protectionLoading={protection.loading}
          onRetryProtection={() => void protection.reload()}
          check={check}
          canAct={canAct}
          canManage={canManage}
          editing={editing}
          onEditing={onEditing}
          pollMs={pollMs}
          onChanged={onChanged}
        />
      </EngineersPart>
    </FrontSection>
  )
}

interface AppData {
  readonly app: PdlcApp
  readonly home: PdlcHome | null
}

/** The app itself has to load. What the front page says about it may be missing: then the page says so on its own line. */
function useAppData(appId: string) {
  const loadApp = useCallback(() => getPdlcApp(appId), [appId])
  const loadHome = useCallback(() => getPdlcHome(), [])
  const app = useLoaded(loadApp, 'Could not load this app.')
  const home = useLoaded(loadHome, 'Could not load how this app is doing.')
  return { app, home }
}

function AppView({ data, status, reload, homeNote, pollMs }: { readonly data: AppData; readonly status: PdlcModuleStatus; readonly reload: () => void; readonly homeNote: React.ReactNode; readonly pollMs?: number }) {
  const { app, home } = data
  const canAct = useCanActPdlc()
  const canManage = useCanManagePdlc()
  const checksOn = status.sandboxes_enabled !== false
  const check = useFirstCheck(app.id, reload, pollMs)
  const [editing, setEditing] = useState(false)
  const words = home?.apps.find((one) => one.id === app.id) ?? null
  useFollowed(app.id, check)
  useScrollToHash(true)
  return (
    <FrontColumn>
      <FrontHeader
        back
        title={app.name}
        lede={words ? <span className="inline-flex items-center gap-2"><AppStateIcon state={words.state} />{appSentence(words)}</span> : undefined}
        actions={canAct ? <StartButtons appId={app.id} /> : undefined}
      />
      {homeNote}
      {!canAct && <ViewOnlyLine />}
      <ChecksOffNote enabled={status.sandboxes_enabled} />
      <ConfirmTesting
        app={app}
        canManage={canManage}
        onConfirmed={(runnable) => { reload(); if (runnable && checksOn) void check.start() }}
        onEdit={() => setEditing(true)}
      />
      <FirstCheckPart app={app} words={words} check={check} canRun={canAct && checksOn} />
      <AppChanges app={app} home={home} canAct={canAct} />
      <AppSetup app={app} check={check} onChanged={reload} editing={editing} onEditing={setEditing} pollMs={pollMs} />
    </FrontColumn>
  )
}

export interface PdlcAppPageProps {
  readonly appId: string
  readonly status: PdlcModuleStatus
  /** How often a check that runs here is asked about. */
  readonly pollMs?: number
}

/** `/pdlc/apps/<id>`: how one app is doing, its changes, and how it is set up. */
export function PdlcAppPage({ appId, status, pollMs }: PdlcAppPageProps) {
  const { app, home } = useAppData(appId)
  useAskAgain(home.data?.apps.find((one) => one.id === appId)?.state === 'checking', home.reload)
  const reload = () => {
    void app.reload()
    void home.reload()
  }
  if (!app.data) {
    return (
      <FrontColumn>
        <FrontHeader back title="App" />
        <LoadFailedNote error={app.error} loading={app.loading} onRetry={() => void app.reload()} />
        {app.loading && <LoadingState label="Loading this app" />}
      </FrontColumn>
    )
  }
  const homeNote = <LoadFailedNote error={app.error ?? home.error} loading={home.loading || app.loading} onRetry={reload} />
  return <AppView key={app.data.id} data={{ app: app.data, home: home.data }} status={status} reload={reload} homeNote={homeNote} pollMs={pollMs} />
}
