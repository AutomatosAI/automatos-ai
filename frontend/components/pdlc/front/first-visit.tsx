'use client'

import { useState, type FormEvent } from 'react'
import Link from 'next/link'
import { useRouter } from 'next/navigation'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { leaveWordsForAuto } from '@/lib/chat/words-for-auto'
import { PDLC_HREF } from '@/lib/pdlc/old-links'
import { useChatSessionStore } from '@/stores/chat-session-store'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { ChecksOffNote, FRONT_BUTTON, FRONT_LINK } from './front-parts'

function ConnectCard({ canAct }: { readonly canAct: boolean }) {
  return (
    <section aria-label="Connect an app" className="flex flex-wrap items-center justify-between gap-5 rounded-[10px] border border-muted-foreground/60 bg-card p-5 sm:p-7">
      <div className="flex min-w-0 flex-[1_1_240px] flex-col gap-1.5 sm:flex-[1_1_340px]">
        <h2 className="font-serif text-[26px] font-medium leading-tight">Connect an app</h2>
        <p className="text-muted-foreground">
          Sign in to GitHub and pick your app from a list. We work out how to test it. Nothing in your app changes.
        </p>
      </div>
      {canAct ? (
        <Button asChild className={FRONT_BUTTON}>
          <Link href={PDLC_HREF.connect}>Connect an app</Link>
        </Button>
      ) : (
        <p className="text-sm">Ask an owner or admin for editor access to connect one.</p>
      )}
    </section>
  )
}

function LaterCard({ title, words }: { readonly title: string; readonly words: string }) {
  return (
    <div className="flex flex-col gap-1.5 rounded-[10px] border border-border p-[22px]">
      <h2 className="font-serif text-[21px] font-medium leading-tight">{title}</h2>
      <p className="text-muted-foreground">{words}</p>
      <p className="mt-2 text-sm">Connect an app first.</p>
    </div>
  )
}

/** What is typed goes to the chat box of a new conversation, where the person reads it again and sends it. */
function AskAuto() {
  const router = useRouter()
  const [words, setWords] = useState('')
  const [missing, setMissing] = useState(false)

  const ask = (event: FormEvent) => {
    event.preventDefault()
    if (!words.trim()) {
      setMissing(true)
      return
    }
    leaveWordsForAuto(words)
    useChatSessionStore.getState().newDraft()
    router.push('/chat')
  }

  return (
    <form onSubmit={ask} className="flex flex-col gap-2.5">
      <label htmlFor="pdlc-ask-auto" className="font-serif text-[22px] font-medium leading-tight">Or say it in your own words</label>
      <div className="flex flex-wrap items-center gap-2.5">
        <Input
          id="pdlc-ask-auto"
          value={words}
          onChange={(event) => { setWords(event.target.value); setMissing(false) }}
          placeholder="When a shipment arrives, email the ops team"
          aria-describedby={missing ? 'pdlc-ask-auto-missing' : undefined}
          aria-invalid={missing || undefined}
          className="h-12 min-w-0 flex-[1_1_220px] rounded-lg bg-card px-4 text-base sm:flex-[1_1_320px]"
        />
        <Button type="submit" variant="outline" className={FRONT_BUTTON}>Ask Auto</Button>
      </div>
      {missing && <p id="pdlc-ask-auto-missing" role="alert" className="text-sm text-destructive">Write what you want first.</p>}
    </form>
  )
}

export interface FirstVisitProps {
  readonly canAct: boolean
  readonly sandboxesEnabled: boolean | undefined
  readonly onSeeExample: () => void
}

/** The front page before there is an app: one thing to do, and what it leads to. */
export function FirstVisit({ canAct, sandboxesEnabled, onSeeExample }: FirstVisitProps) {
  return (
    <>
      <FrontHeader
        title="What would you like to do?"
        lede="Automatos checks changes to your software before customers see them, and helps you release them safely."
      />
      <ChecksOffNote enabled={sandboxesEnabled} />
      <ConnectCard canAct={canAct} />
      <section aria-label="After that" className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,260px),1fr))] gap-4">
        <LaterCard title="Check a change" words="Find out whether a change is safe to release, in one sentence." />
        <LaterCard title="Build something new" words="Describe it, or point to a ticket. You approve it before it goes live." />
      </section>
      <AskAuto />
      <p className="text-sm text-muted-foreground">
        Not the right person to connect an app?{' '}
        <button type="button" onClick={onSeeExample} className={`${FRONT_LINK} text-foreground`}>
          See what it looks like when it is set up
        </button>
      </p>
    </>
  )
}
