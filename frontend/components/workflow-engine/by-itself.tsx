'use client'

import { useCanAct } from '@/components/command-center/use-can-act'
import { CopyButton } from '@/components/settings/api-keys/copy-button'
import { Button } from '@/components/ui/button'
import { useTurnOff, useTurnOn } from '@/hooks/use-workflows-api'
import { apiClient } from '@/lib/api-client'
import type { ByItself, Workflow } from '@/types/workflows'
import { failureOf, sayTime } from './say'

function Copied({ label, text }: { label: string; text: string }) {
  return (
    <div className="flex items-center gap-2">
      <p className="min-w-0 flex-1 text-sm">
        <span className="block text-muted-foreground">{label}</span>
        <code className="block break-all text-foreground">{text}</code>
      </p>
      <CopyButton text={text} label={`Copy: ${label}`} />
    </div>
  )
}

/** What the other system needs. The secret is there only right after somebody turned it on. */
function SignedCall({ address, secret }: { address: string; secret: string | null }) {
  return (
    <div className="space-y-2 rounded-lg border border-border p-3">
      <Copied label="The other system sends a POST to" text={`${apiClient.getBaseUrl() || window.location.origin}${address}`} />
      {secret && <Copied label="It signs each call with this secret. Copy it now: it is not shown again" text={secret} />}
      <p className="text-sm text-muted-foreground">Calls are signed as the open Standard Webhooks scheme says. Turning it off ends this address. To get a new secret, turn it off and on again, and give the other system the new address too.</p>
    </div>
  )
}

function howItStands({ on, problem, turned_on_by, turned_on_at, next }: ByItself): string {
  if (problem) return problem
  if (!on) return 'Off. It runs only when a person starts it.'
  return `On since ${sayTime(turned_on_at ?? '')}, in the name of ${turned_on_by}.${next ? ` The next time is ${sayTime(next)}.` : ''}`
}

/** PRD-320 US-402 and US-403: what starts it when no person does, and turning that on and off. */
export function StartsByItself({ workflow, itself }: { workflow: Workflow; itself: ByItself }) {
  const canAct = useCanAct()
  const turnOn = useTurnOn(workflow.id)
  const turnOff = useTurnOff(workflow.id)
  const { last_problem: last, address, can_turn_on, can_turn_off, why_not } = itself
  const failed = turnOn.error ?? turnOff.error
  return (
    <section aria-label="What starts it by itself" className="space-y-3 rounded-xl border border-border bg-card p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1 space-y-1 text-sm">
          <h3 className="font-semibold text-foreground">{itself.says}</h3>
          <p className={itself.problem ? 'text-destructive' : 'text-foreground'}>{howItStands(itself)}</p>
          {last && !itself.problem && <p className="break-words text-destructive">It started nothing at {sayTime(last.at)}: {last.why}</p>}
          {itself.lost.map((one) => <p key={one.why} className="break-words text-destructive">{one.why} ({sayTime(one.at)})</p>)}
          {canAct && can_turn_on && itself.problem && itself.sort === 'webhook' && <p className="text-foreground">Turning it on again gives a new address and a new secret. Give the other system both.</p>}
          {canAct && can_turn_on && <p className="text-muted-foreground">Its runs start in your name, so somebody else has to approve what they change.</p>}
          {canAct && !can_turn_on && !can_turn_off && why_not && <p className="text-muted-foreground">{why_not}</p>}
        </div>
        {canAct && (
          <div className="flex gap-2">
            {can_turn_off && <Button variant="outline" disabled={turnOff.isLoading} onClick={() => turnOff.mutate(undefined, { onSuccess: turnOn.reset })}>{turnOff.isLoading ? 'Turning off…' : 'Turn off'}</Button>}
            {can_turn_on && <Button disabled={turnOn.isLoading} onClick={() => turnOn.mutate()}>{turnOn.isLoading ? 'Turning on…' : 'Turn on'}</Button>}
          </div>
        )}
      </div>
      {address && itself.on && <SignedCall address={address} secret={turnOn.data?.address === address ? turnOn.data.secret : null} />}
      {failed != null && <p role="alert" className="text-sm text-destructive">{failureOf(failed)}</p>}
    </section>
  )
}
