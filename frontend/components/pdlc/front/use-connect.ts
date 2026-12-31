'use client'

import { useCallback, useState } from 'react'
import { useRouter } from 'next/navigation'

import {
  createPdlcApp,
  detectPdlcApp,
  getPdlcApprovalPolicy,
  runPdlcBaseline,
  type PdlcApp,
  type PdlcAppDetectResult,
  type PdlcApprovalPolicy,
} from '@/lib/api/pdlc'
import type { GithubRepo } from '@/lib/api/pdlc-words'
import { isEnterprise } from '@/lib/edition-name'
import { errorText, type ErrorText } from '@/lib/error-text'
import { pdlcAppHref } from '@/lib/pdlc/old-links'
import { detectedAppBody } from '../pdlc-app-editor'
import { readableAppName } from './plain-app'
import { useLoaded, type Loaded } from './use-loaded'

/** What we found about the picked app, before anything is saved. */
export interface Found {
  readonly name: string
  /** The one that was looked at. The answer does not repeat it. */
  readonly branch: string
  readonly detected: PdlcAppDetectResult
  /** Null when who approves could not be read: the page says where to see it instead. */
  readonly policy: PdlcApprovalPolicy | null
}

/** The test needs packages from the internet, and this edition doesn't let a workspace ask for them directly. */
export function needsMirror(found: Found): boolean {
  return Boolean(found.detected.needs_packages) && isEnterprise
}

export function downloadsPackages(found: Found): boolean {
  return Boolean(found.detected.needs_packages) && !isEnterprise
}

export function useFound(repo: GithubRepo | null): Loaded<Found> {
  const name = repo?.full_name ?? null
  const branch = repo?.default_branch || 'main'
  const load = useCallback(async (): Promise<Found> => {
    const [detected, policy] = await Promise.all([
      detectPdlcApp({ repository: name ?? '', branch, folder: '.' }),
      getPdlcApprovalPolicy().catch(() => null),
    ])
    return { name: readableAppName(detected.name || name || ''), branch, detected, policy }
  }, [name, branch])
  return useLoaded(name ? load : null, 'We could not look at this app on GitHub.')
}

export interface ConnectState {
  readonly busy: boolean
  readonly error: ErrorText | null
  /** Saved already. If its first check then didn't start, a second try starts only that. */
  readonly app: PdlcApp | null
  readonly connect: (found: Found) => Promise<void>
}

/** The first check of an app, going on: the app's page follows it from here. */
export function followFirstCheckHref(appId: string, run: { readonly run_id: string; readonly commit?: string }): string {
  const query = new URLSearchParams({ check: run.run_id, ...(run.commit ? { commit: run.commit } : {}) })
  return `${pdlcAppHref(appId)}?${query.toString()}`
}

/** Saves the app and starts its first check, then opens the app's page. `withCheck` false: it only saves. */
export function useConnect(canManage: boolean, withCheck: boolean): ConnectState {
  const router = useRouter()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<ErrorText | null>(null)
  const [app, setApp] = useState<PdlcApp | null>(null)

  const save = async (found: Found): Promise<PdlcApp> => {
    if (app) return app
    const body = detectedAppBody(found.detected, found.name, found.branch, canManage)
    const saved = await createPdlcApp(canManage && downloadsPackages(found) ? { ...body, allow_public_registries: true } : body)
    setApp(saved)
    return saved
  }

  const connect = async (found: Found) => {
    setBusy(true)
    setError(null)
    let failed = `${found.name} was not connected.`
    try {
      const saved = await save(found)
      if (!withCheck) {
        router.push(pdlcAppHref(saved.id) as never)
        return
      }
      failed = `${saved.name} is connected, but its first check did not start.`
      const run = await runPdlcBaseline(saved.id, {})
      router.push((run.status === 'running' ? followFirstCheckHref(saved.id, run) : pdlcAppHref(saved.id)) as never)
    } catch (err) {
      setError(errorText(err, failed))
      setBusy(false)
    }
  }

  return { busy, error, app, connect }
}
