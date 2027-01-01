'use client'

import { useMemo, useState, type ReactNode } from 'react'
import { Check } from 'lucide-react'
import Link from 'next/link'

import { ConnectAppCard } from '@/components/onboarding/connect-app-card'
import { LoadFailedNote, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import type { GithubRepo } from '@/lib/api/pdlc-words'
import { changedWords } from '@/lib/pdlc/day-words'
import { ChoiceList } from './choice-list'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { FRONT_BUTTON, FRONT_LINK, SaidLine } from './front-parts'
import { readableAppName } from './plain-app'
import type { GithubRepos } from './use-github-repos'

/** A list this short is read faster than it is searched. */
const SEARCH_FROM = 8

/** Two repositories can have one name under two owners: then the owner is said too. */
function labelsOf(repos: readonly GithubRepo[]): ReadonlyMap<string, string> {
  const times = new Map<string, number>()
  for (const repo of repos) {
    const name = readableAppName(repo.name)
    times.set(name, (times.get(name) ?? 0) + 1)
  }
  return new Map(repos.map((repo) => {
    const name = readableAppName(repo.name)
    return [repo.full_name, (times.get(name) ?? 0) > 1 ? `${name} (${repo.full_name.split('/')[0]})` : name]
  }))
}

function matches(repo: GithubRepo, search: string): boolean {
  const wanted = search.trim().toLowerCase()
  return !wanted || repo.full_name.toLowerCase().includes(wanted) || readableAppName(repo.name).toLowerCase().includes(wanted)
}

const SIGN_IN = 'Sign in to GitHub first, so that we can show you your apps.'
const NOT_SIGNED_IN = "This workspace is not signed in to GitHub yet, so we can't show you its apps."

/** GitHub first: without it there is no list to pick from. The card has the button, or says whom to ask for it. */
export function SignInFirst({ canManage, onConnected, note }: { readonly canManage: boolean; readonly onConnected: () => void; readonly note: ReactNode }) {
  return (
    <>
      <FrontHeader back title="Connect an app" lede={canManage ? SIGN_IN : NOT_SIGNED_IN} />
      {note}
      <ConnectAppCard appName="GITHUB" displayName="GitHub" onConnected={onConnected} />
      {canManage && (
        <p className="text-sm text-muted-foreground">
          Does your organisation connect GitHub another way? <Link href="/tools" className={FRONT_LINK}>Open Tools</Link> to see how, then come back here.
        </p>
      )}
    </>
  )
}

export interface PickRepoProps {
  readonly github: GithubRepos
  readonly picked: GithubRepo | null
  readonly onPick: (repo: GithubRepo) => void
  readonly onNext: () => void
  /** The repositories (in lower case) that are an app here already. */
  readonly connected: ReadonlySet<string>
  /** What to know before starting, drawn under the head. */
  readonly note: ReactNode
}

/** What the list lacks, if anything. The line it is said in is there before there is a list. */
function noRepos(github: GithubRepos, shown: number): string | null {
  if (!github.answered || shown > 0) return null
  const none = github.repos.length === 0 ? 'Your GitHub account can see no apps.' : 'No app here matches that.'
  return github.more ? `${none} There may be more: show them below.` : none
}

function RepoList({ github, picked, onPick, connected, shown }: Omit<PickRepoProps, 'onNext' | 'note'> & { readonly shown: readonly GithubRepo[] }) {
  const labels = useMemo(() => labelsOf(github.repos), [github.repos])
  return (
    <ChoiceList
      legend="Apps in your GitHub account"
      name="pdlc-repo"
      choices={shown.map((repo) => {
        const already = connected.has(repo.full_name.toLowerCase())
        return {
          id: repo.full_name,
          label: labels.get(repo.full_name) ?? repo.full_name,
          aside: already ? 'Connected already' : changedWords(repo.updated_at),
          disabled: already,
        }
      })}
      picked={picked?.full_name ?? null}
      onPick={(id) => {
        const repo = github.repos.find((one) => one.full_name === id)
        if (repo) onPick(repo)
      }}
    />
  )
}

/** Step one: one choice from the list GitHub gives. */
export function PickRepo({ github, picked, onPick, onNext, connected, note }: PickRepoProps) {
  const [search, setSearch] = useState('')
  const shown = github.repos.filter((repo) => matches(repo, search))
  const searchable = github.repos.length >= SEARCH_FROM || github.more
  return (
    <>
      <FrontHeader back title="Connect an app" lede="Pick one of the apps that your GitHub account can see." />
      {note}
      {github.answered && (
        <p className="flex flex-wrap items-center gap-2">
          <Check className="h-[18px] w-[18px] text-success" aria-hidden="true" />
          <span>Signed in to GitHub{github.account && <> as <strong className="font-semibold">{github.account}</strong></>}</span>
        </p>
      )}
      {searchable && (
        <div className="flex flex-col gap-2">
          <label htmlFor="pdlc-repo-search">Find an app by its name</label>
          <Input id="pdlc-repo-search" type="search" value={search} onChange={(event) => setSearch(event.target.value)} className="h-12 rounded-lg bg-card px-4 text-base" />
        </div>
      )}
      {shown.length > 0 && <RepoList github={github} picked={picked} onPick={onPick} connected={connected} shown={shown} />}
      <SaidLine className="text-muted-foreground">{noRepos(github, shown.length)}</SaidLine>
      <LoadFailedNote error={github.error} loading={github.loading} onRetry={github.reload} />
      {github.loading && !github.error && <LoadingState variant={github.answered ? 'inline' : 'list'} label="Loading your apps from GitHub" />}
      {github.more && !github.error && !github.loading && (
        <button type="button" onClick={github.loadMore} className={`${FRONT_LINK} min-h-[44px] self-start`}>Show more apps</button>
      )}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
        <Button type="button" className={FRONT_BUTTON} disabled={!picked} onClick={onNext}>Continue</Button>
        <p className="min-w-0 flex-[1_1_220px] text-sm text-muted-foreground">Can&apos;t see your app? Ask its owner to give you access on GitHub.</p>
      </div>
    </>
  )
}
