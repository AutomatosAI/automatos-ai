'use client'

import { useState, type ReactNode } from 'react'

import type { PdlcApp } from '@/lib/api/pdlc'
import { pdlcAppHref, PDLC_HREF } from '@/lib/pdlc/old-links'
import { ChoiceList } from './choice-list'
import { FrontSection, QuietLink } from './front-parts'

/** The app a link asks for (`/pdlc/check?app=<id>`), when there is one. */
function askedFor(): string | null {
  return new URLSearchParams(window.location.search).get('app')
}

/** The app being worked with: the one the address names, else the only one there is, until someone picks another. */
export function usePickedApp(apps: readonly PdlcApp[] | null): { readonly app: PdlcApp | null; readonly pick: (id: string) => void } {
  const [picked, setPicked] = useState<string | null>(askedFor)
  const app = apps?.find((one) => one.id === picked) ?? (apps?.length === 1 ? apps[0] : null)
  return { app, pick: setPicked }
}

export function AppChoice({ apps, app, onPick, disabled }: { readonly apps: readonly PdlcApp[]; readonly app: PdlcApp | null; readonly onPick: (id: string) => void; readonly disabled?: boolean }) {
  if (apps.length === 1) return <p>App: <strong className="font-semibold">{apps[0].name}</strong></p>
  return (
    <FrontSection title="Which app?">
      <ChoiceList
        legend="Your apps"
        name="pdlc-app"
        choices={apps.map((one) => ({ id: one.id, label: one.name }))}
        picked={app?.id ?? null}
        onPick={onPick}
        disabled={disabled}
      />
    </FrontSection>
  )
}

/** There is nothing to work with before an app is connected. */
export function NoAppYet({ canAct }: { readonly canAct: boolean }) {
  return (
    <div className="flex flex-col gap-1">
      <p>There is no app yet. Connect one first.</p>
      {canAct && <QuietLink href={PDLC_HREF.connect}>Connect an app</QuietLink>}
    </div>
  )
}

/** Nothing can be tested before someone with the right to has said how. `children` ends the sentence: what can't be done. */
export function UntestedNote({ app, children }: { readonly app: PdlcApp; readonly children: ReactNode }) {
  if (app.check_command) return null
  return (
    <div className="flex flex-col rounded-[10px] border border-warning/50 bg-warning/10 px-4 py-3">
      <p>Nobody has said how {app.name} is tested yet, {children}</p>
      <QuietLink href={pdlcAppHref(app.id)}>Open {app.name} to set that up</QuietLink>
    </div>
  )
}
