'use client'

import { useCallback, useEffect, useRef, useState } from 'react'

import { listGithubRepos, type GithubRepo } from '@/lib/api/pdlc-words'
import { errorText, type ErrorText } from '@/lib/error-text'

/** What the server answers when the workspace has not signed in to GitHub. */
const NOT_CONNECTED_STATUS = 424

export interface GithubRepos {
  readonly repos: readonly GithubRepo[]
  readonly account: string | null
  readonly notConnected: boolean
  readonly error: ErrorText | null
  readonly loading: boolean
  /** The first page has been answered. */
  readonly answered: boolean
  /** GitHub has more than are here. */
  readonly more: boolean
  readonly loadMore: () => void
  readonly reload: () => void
}

/** The repositories the workspace's GitHub account can see, a page at a time. */
export function useGithubRepos(workspaceId: string | null): GithubRepos {
  const [repos, setRepos] = useState<readonly GithubRepo[]>([])
  const [account, setAccount] = useState<string | null>(null)
  const [notConnected, setNotConnected] = useState(false)
  const [error, setError] = useState<ErrorText | null>(null)
  const [loading, setLoading] = useState(workspaceId !== null)
  const [lastPage, setLastPage] = useState(0)
  const [more, setMore] = useState(false)
  const generation = useRef(0)

  const load = useCallback(async (page: number) => {
    if (workspaceId === null) return
    const mine = ++generation.current
    setLoading(true)
    setError(null)
    try {
      const answer = await listGithubRepos(workspaceId, page)
      if (mine !== generation.current) return
      setRepos((before) => (page === 1 ? answer.repos : [...before, ...answer.repos]))
      setAccount((before) => answer.account ?? before)
      setMore(answer.repos.length > 0 && answer.repos.length >= answer.per_page)
      setLastPage(page)
      setNotConnected(false)
    } catch (err) {
      if (mine !== generation.current) return
      if ((err as { status?: number } | null)?.status === NOT_CONNECTED_STATUS) setNotConnected(true)
      else setError(errorText(err, 'Could not load your apps from GitHub.'))
    } finally {
      if (mine === generation.current) setLoading(false)
    }
  }, [workspaceId])

  useEffect(() => {
    void load(1)
    return () => {
      generation.current += 1
    }
  }, [load])

  return {
    repos,
    account,
    notConnected,
    error,
    loading,
    answered: lastPage > 0,
    more,
    loadMore: () => void load(lastPage + 1),
    reload: () => void load(lastPage === 0 ? 1 : lastPage + 1),
  }
}
