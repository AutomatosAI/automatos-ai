'use client'

import { useEffect, useMemo, useState } from 'react'
import { useRouter } from 'next/navigation'

import { useWorkspaceOptional } from '@/components/workspace-provider'
import { listPdlcApps, type PdlcModuleStatus } from '@/lib/api/pdlc'
import type { GithubRepo } from '@/lib/api/pdlc-words'
import { pdlcAppHref } from '@/lib/pdlc/old-links'
import { PdlcAppEditor } from '../pdlc-app-editor'
import { useCanActPdlc, useCanManagePdlc } from '../pdlc-change-proof-helpers'
import { ConnectFound } from './connect-found'
import { PickRepo, SignInFirst } from './connect-pick'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { ChecksOffNote, EngineersPart, FrontColumn, useTitleFocus, ViewOnlyLine } from './front-parts'
import { useGithubRepos } from './use-github-repos'

/** The repositories that are an app here already. Only a hint: without it, the server still refuses a second one. */
function useConnectedRepos(): ReadonlySet<string> {
  const [names, setNames] = useState<readonly string[]>([])
  useEffect(() => {
    let gone = false
    listPdlcApps()
      .then((answer) => {
        if (!gone) setNames(answer.items.filter((app) => app.folder === '.').map((app) => app.repository.toLowerCase()))
      })
      .catch(() => undefined)
    return () => {
      gone = true
    }
  }, [])
  return useMemo(() => new Set(names), [names])
}

/** Said before someone starts, not refused at the end: what an editor can do here, and what waits for an admin. Only with a
 * list to pick from: before that, an editor's one next step is to have GitHub connected. */
function AdminNeeded({ canManage }: { readonly canManage: boolean }) {
  if (canManage) return null
  return (
    <p role="note" className="rounded-[10px] border border-info/50 bg-info/10 px-4 py-3">
      You can connect an app. Before its first check can run, an owner or admin has to confirm how it is tested.
    </p>
  )
}

/** Every field, for an engineer who would rather type the repository and its commands. */
function FullForm({ canManage }: { readonly canManage: boolean }) {
  const router = useRouter()
  const [round, setRound] = useState(0)
  return (
    <EngineersPart>
      <p className="text-sm text-muted-foreground">Type the repository yourself, or an app in a folder of one, and set every field.</p>
      <PdlcAppEditor
        key={round}
        existing={null}
        canManage={canManage}
        onSaved={(app) => router.push(pdlcAppHref(app.id) as never)}
        onCancel={() => setRound((before) => before + 1)}
      />
    </EngineersPart>
  )
}

function Connect({ status }: { readonly status: PdlcModuleStatus }) {
  const canManage = useCanManagePdlc()
  const workspaceId = useWorkspaceOptional()?.workspace?.id ?? null
  const github = useGithubRepos(workspaceId)
  const connected = useConnectedRepos()
  const [picked, setPicked] = useState<GithubRepo | null>(null)
  const [step, setStep] = useState<'pick' | 'found'>('pick')
  const page = useTitleFocus(step)
  const checksOff = <ChecksOffNote enabled={status.sandboxes_enabled} />

  return (
    <div ref={page}>
      <FrontColumn>
        {step === 'found' && picked ? (
          <ConnectFound repo={picked} canManage={canManage} checksOn={status.sandboxes_enabled !== false} onBack={() => setStep('pick')} />
        ) : (
          <>
            {github.notConnected
              ? <SignInFirst canManage={canManage} onConnected={github.reload} note={checksOff} />
              : <PickRepo github={github} picked={picked} onPick={setPicked} onNext={() => setStep('found')} connected={connected} note={<><AdminNeeded canManage={canManage} />{checksOff}</>} />}
            <FullForm canManage={canManage} />
          </>
        )}
      </FrontColumn>
    </div>
  )
}

/** `/pdlc/connect`: pick your app from GitHub, see what we found, and connect it. One choice and one button. */
export function PdlcConnectPage({ status }: { readonly status: PdlcModuleStatus }) {
  const canAct = useCanActPdlc()
  if (canAct) return <Connect status={status} />
  return (
    <FrontColumn>
      <FrontHeader back title="Connect an app" />
      <ViewOnlyLine />
    </FrontColumn>
  )
}
