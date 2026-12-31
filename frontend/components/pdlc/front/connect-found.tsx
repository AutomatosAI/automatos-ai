'use client'

import type { ReactNode } from 'react'

import { ErrorNote, LoadFailedNote, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import type { GithubRepo } from '@/lib/api/pdlc-words'
import { pdlcAppHref } from '@/lib/pdlc/old-links'
import { cn } from '@/lib/utils'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { EngineersPart, FRONT_BUTTON, FRONT_LIST, QuietLink } from './front-parts'
import { approvalWords, readableAppName } from './plain-app'
import { downloadsPackages, needsMirror, useConnect, useFound, type Found } from './use-connect'

const WAITS_FOR_ADMIN = 'A workspace admin has to confirm this before the first check can run.'

/** How an app is tested, in words, and what is missing before it can be. */
export function howTested(found: Found, canManage: boolean): string {
  if (!found.detected.check_command) return 'We could not work out how. Someone who knows the code can fill it in on the app’s page.'
  return [
    'We run the tests your team already wrote.',
    downloadsPackages(found) ? 'To do that, we download the software packages it uses from the internet.' : null,
    needsMirror(found) ? 'It needs software packages from outside. Someone who knows the code has to say where they come from first.' : null,
    canManage ? null : WAITS_FOR_ADMIN,
  ].filter(Boolean).join(' ')
}

function Row({ term, children }: { readonly term: string; readonly children: ReactNode }) {
  return (
    <div className="flex flex-wrap gap-x-6 gap-y-1 px-4 py-4 sm:px-6">
      <dt className="flex-[1_1_140px] text-muted-foreground sm:max-w-[200px]">{term}</dt>
      <dd className="min-w-0 flex-[3_1_240px] break-words">{children}</dd>
    </div>
  )
}

function FoundRows({ found, canManage }: { readonly found: Found; readonly canManage: boolean }) {
  return (
    <dl className={FRONT_LIST}>
      <Row term="App">{found.name}</Row>
      <Row term="How we test it">{howTested(found, canManage)}</Row>
      <Row term="Who approves">{found.policy ? approvalWords(found.policy) : 'We could not read this just now. You can see it under Apps, in “Who approves”.'}</Row>
      <Row term="Where it runs">Not set up yet. You only need this to release from here.</Row>
    </dl>
  )
}

function Technical({ found }: { readonly found: Found }) {
  const { detected } = found
  const facts: readonly (readonly [string, string | null | undefined])[] = [
    ['Repository', detected.repository],
    ['Branch', detected.branch],
    ['Folder', detected.folder],
    ['Setup', detected.setup_command],
    ['Checks', detected.check_command],
    ['Test report', detected.junit_report_path],
    ['Image', detected.sandbox_image],
    ['Time limit', detected.timeout_seconds ? `${detected.timeout_seconds} seconds` : null],
  ]
  return (
    <EngineersPart>
      <dl className="space-y-1 break-words font-mono text-[13px] leading-relaxed text-muted-foreground">
        {facts.map(([term, value]) => (
          <div key={term}>
            <dt className="inline">{term}: </dt>
            <dd className="inline">{value || 'not found'}</dd>
          </div>
        ))}
      </dl>
      {(detected.notes ?? []).map((note) => <p key={note} className="text-sm text-muted-foreground">{note}</p>)}
      <p className="text-sm text-muted-foreground">You can change all of this on the app&apos;s page, under Edit.</p>
    </EngineersPart>
  )
}

export interface ConnectFoundProps {
  readonly repo: GithubRepo
  readonly canManage: boolean
  /** False when checks are switched off on this installation. */
  readonly checksOn: boolean
  readonly onBack: () => void
}

/** Step two: what we found, in words, and one button. */
export function ConnectFound({ repo, canManage, checksOn, onBack }: ConnectFoundProps) {
  const { data: found, error, loading, reload } = useFound(repo)
  const withCheck = canManage && checksOn && Boolean(found?.detected.check_command) && !(found && needsMirror(found))
  const connect = useConnect(canManage, withCheck)
  const label = connect.app ? 'Try the first check again' : withCheck ? 'Connect and run the first check' : 'Connect this app'

  return (
    <>
      <FrontHeader back title="Here is what we found" lede="Check that it looks right. You can change any of it later." />
      <LoadFailedNote error={error} loading={loading} onRetry={() => void reload()} />
      {!found && loading && <LoadingState label={`Looking at ${readableAppName(repo.name)}`} />}
      {found && <FoundRows found={found} canManage={canManage} />}
      {found && <Technical found={found} />}
      <ErrorNote error={connect.error} className="text-sm" />
      {connect.app && !connect.busy && <QuietLink href={pdlcAppHref(connect.app.id)}>Open {connect.app.name}</QuietLink>}
      <div className="flex flex-wrap gap-2.5">
        {found && (
          <Button type="button" className={cn(FRONT_BUTTON, 'w-full sm:w-auto')} disabled={connect.busy} onClick={() => void connect.connect(found)}>
            {connect.busy ? 'Connecting…' : label}
          </Button>
        )}
        {!connect.app && (
          <Button type="button" variant="outline" className={cn(FRONT_BUTTON, 'w-full sm:w-auto')} disabled={connect.busy} onClick={onBack}>Back</Button>
        )}
      </div>
    </>
  )
}
