'use client'

import { useMemo } from 'react'
import Link from 'next/link'
import { CheckCircle2, XCircle } from 'lucide-react'

import { LoadFailedNote, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { ExportAtifButton } from '@/components/trajectories/export-atif-button'
import type { PdlcChangeProof, PdlcModuleStatus } from '@/lib/api/pdlc'
import type { PdlcChangeInWords, PdlcCheckedWords } from '@/lib/api/pdlc-words'
import { useScrollToHash } from '@/hooks/use-scroll-to-hash'
import { dayAndTimeWords } from '@/lib/pdlc/day-words'
import { PDLC_HREF } from '@/lib/pdlc/old-links'
import { cn } from '@/lib/utils'
import { PdlcChangeDetails } from '../pdlc-change-details'
import { filledProof } from '../pdlc-old-records'
import { useCanActPdlc } from '../pdlc-change-proof-helpers'
import { ChangeActions } from './change-actions'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { CheckedIcon, ChecksOffNote, ClosedPart, EngineersPart, FRONT_BUTTON, FRONT_CARD, FRONT_LINK, FRONT_LIST, FrontColumn, FrontSection, NewTabLink, useTitleFocus, VerdictIcon, verdictBox, ViewOnlyLine } from './front-parts'
import { useChange, type ChangeDecision, type ChangeState } from './use-change'

/** "Customer Portal. Made by Sam, checked today at 09:41." When it was made isn't known, so no time stands next to that. */
function whoAndWhen(words: PdlcChangeInWords): string {
  const when = dayAndTimeWords(words.at)
  const made = words.made_by ? `Made by ${words.made_by}` : null
  const isChecked = words.verdict === 'safe' || words.verdict === 'not_yet'
  const checked = when && (made ? `${made}, checked ${when}` : `Checked ${when}`)
  const about = isChecked && checked ? [checked] : [made, when && `Last update ${when}`]
  return [words.app?.name, ...about].filter(Boolean).map((part) => `${part}.`).join(' ')
}

interface PlainProps {
  readonly words: PdlcChangeInWords
  readonly proof: PdlcChangeProof
  readonly state: ChangeState
  readonly checksOn: boolean
}

function Result({ words, proof, state, checksOn }: PlainProps) {
  const canAct = useCanActPdlc()
  return (
    <section aria-label="Result" className={cn('flex flex-col gap-[18px] rounded-[10px] border p-5 sm:p-7', verdictBox(words.verdict))}>
      <div className="flex gap-3 sm:gap-4">
        <VerdictIcon verdict={words.verdict} className="h-7 w-7 sm:h-[34px] sm:w-[34px]" />
        <div className="min-w-0">
          <h2 className="font-serif text-2xl font-medium leading-tight sm:text-[28px]">{words.headline}</h2>
          {words.why && <p className="mt-1.5 text-base sm:text-[17px]">{words.why}</p>}
        </div>
      </div>
      {canAct && <ChangeActions key={words.run_id} words={words} proof={proof} acts={state.acts} checksOn={checksOn} />}
      {canAct && words.check_again.may && <ChecksOffNote enabled={checksOn} />}
      {words.on_github && (
        <NewTabLink href={words.on_github.href} className={cn(FRONT_LINK, 'inline-flex min-h-[32px] items-center self-start')}>{words.on_github.label}</NewTabLink>
      )}
      {words.newest && <Link href={words.newest.href as never} className={cn(FRONT_LINK, 'inline-flex min-h-[32px] items-center self-start')}>{words.newest.label}</Link>}
      {words.ticket && <Link href={words.ticket.href as never} className={cn(FRONT_LINK, 'inline-flex min-h-[32px] items-center self-start')}>{words.ticket.label}</Link>}
      <div className="pt-1"><ExportAtifButton kind="pdlc-change" targetId={words.run_id} /></div>
    </section>
  )
}

function CheckedRow({ item }: { readonly item: PdlcCheckedWords }) {
  return (
    <li className="flex gap-3.5 px-4 py-[18px] sm:px-6">
      <CheckedIcon state={item.state} />
      <div className="min-w-0 break-words">
        <p className="font-semibold">{item.text}</p>
        {item.items.map((line) => <p key={line} className="mt-0.5 text-muted-foreground">{line}</p>)}
      </div>
    </li>
  )
}

function NextSteps({ steps }: { readonly steps: readonly string[] }) {
  if (steps.length === 0) return null
  return (
    <FrontSection title="What happens next">
      <ol className="flex list-decimal flex-col gap-1.5 pl-[22px]">
        {steps.map((step, index) => (
          <li key={step} className={index === 0 ? 'font-semibold' : 'text-muted-foreground'}>{step}</li>
        ))}
      </ol>
    </FrontSection>
  )
}

/** Right after someone answers: that it is saved, and what the server says happens now. */
function Decided({ decision, onClose }: { readonly decision: ChangeDecision; readonly onClose: () => void }) {
  const approved = decision.saidYes
  const onGithub = approved ? decision.words?.on_github ?? null : null
  const Icon = approved ? CheckCircle2 : XCircle
  return (
    <div className="flex flex-col gap-5 pt-6">
      <Icon className={cn('h-14 w-14', approved ? 'text-success' : 'text-muted-foreground')} strokeWidth={1.4} aria-hidden="true" />
      <FrontHeader title={decision.title} lede={decision.words?.why || 'Your answer is saved.'} />
      <NextSteps steps={decision.words?.next ?? []} />
      <div className="flex flex-col gap-2.5 sm:flex-row">
        {onGithub && (
          <Button asChild variant="outline" className={FRONT_BUTTON}><NewTabLink href={onGithub.href}>{onGithub.label}</NewTabLink></Button>
        )}
        <Button asChild className={FRONT_BUTTON}><Link href={PDLC_HREF.apps}>Back to Apps</Link></Button>
        <Button type="button" variant="outline" className={FRONT_BUTTON} onClick={onClose}>See this change</Button>
      </div>
    </div>
  )
}

/** What someone is asked to agree to before anything is built. The rest of the page can't stand in for reading it. */
function Plan({ proof }: { readonly proof: PdlcChangeProof }) {
  const agreement = proof.agreement
  if (!agreement?.pending_card || (!agreement.acceptance_criteria && !agreement.plan)) return null
  return (
    <FrontSection title="The plan">
      {agreement.acceptance_criteria && (
        <div className={cn(FRONT_CARD, 'px-4 py-[18px] sm:px-6')}>
          <h3 className="!font-sans text-[15px] font-semibold tracking-normal">It is done when</h3>
          <p className="mt-1 whitespace-pre-wrap break-words">{agreement.acceptance_criteria}</p>
        </div>
      )}
      {agreement.plan && (
        <ClosedPart title="How we would build it" level={3}>
          <p className="whitespace-pre-wrap break-words">{agreement.plan}</p>
        </ClosedPart>
      )}
    </FrontSection>
  )
}

function PlainPart(props: PlainProps) {
  const { words, proof } = props
  return (
    <>
      <Result {...props} />
      <Plan proof={proof} />
      {words.checked.length > 0 && (
        <FrontSection title="What we checked">
          <ul className={FRONT_LIST}>{words.checked.map((item) => <CheckedRow key={item.key} item={item} />)}</ul>
        </FrontSection>
      )}
      <NextSteps steps={words.next} />
    </>
  )
}

function Change({ proof: recorded, state, checksOn }: { readonly proof: PdlcChangeProof; readonly state: ChangeState; readonly checksOn: boolean }) {
  const proof = useMemo(() => filledProof(recorded), [recorded])
  const canAct = useCanActPdlc()
  const words = proof.in_words ?? null
  const { decision } = state
  const page = useTitleFocus(`${decision?.title ?? ''} ${words?.send_back.sent_at ?? ''}`)
  useScrollToHash(decision === null)
  return (
    <div ref={page}>
      {decision ? (
        <FrontColumn><Decided decision={decision} onClose={state.closeDecision} /></FrontColumn>
      ) : (
        <FrontColumn className="max-sm:pb-56">
          <FrontHeader back title={words?.what || proof.about || proof.title} lede={words ? whoAndWhen(words) : undefined} />
          {!canAct && <ViewOnlyLine />}
          <LoadFailedNote error={state.loadError} loading={state.loading} onRetry={() => void state.reload()} />
          {words
            ? <PlainPart words={words} proof={proof} state={state} checksOn={checksOn} />
            : <p>There is no summary of this change. Everything that was recorded is below.</p>}
          <EngineersPart open={!words}>
            <PdlcChangeDetails proof={proof} onRefresh={() => void state.reload()} />
          </EngineersPart>
        </FrontColumn>
      )}
    </div>
  )
}

export interface PdlcChangePageProps {
  readonly runId: string
  /** Whether checks are switched on here. Without it, the server says so when one is asked for. */
  readonly status?: PdlcModuleStatus
  /** How often the page asks again while the check runs. */
  readonly pollMs?: number
}

/** `/pdlc/changes/<run>`: one sentence about a change, what you can do about it, and everything else underneath. */
export function PdlcChangePage({ runId, status, pollMs }: PdlcChangePageProps) {
  const state = useChange(runId, pollMs)
  const checksOn = status?.sandboxes_enabled !== false
  const { proof, decision } = state
  return (
    <>
      {/* The result is said aloud when it is there, and again when a check that runs while the page is open ends. */}
      <p role="status" className="sr-only">{decision ? '' : proof?.in_words?.headline}</p>
      {proof ? <Change proof={proof} state={state} checksOn={checksOn} /> : (
        <FrontColumn>
          <FrontHeader back title="Change" />
          <LoadFailedNote error={state.loadError} loading={state.loading} onRetry={() => void state.reload()} />
          {state.loading && <LoadingState label="Loading this change" />}
        </FrontColumn>
      )}
    </>
  )
}
