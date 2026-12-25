'use client'

/** PRD-320 US-304: standing rules. An admin says yes ahead to one kind of change, until a day. None is on until somebody turns it on. */
import { useState } from 'react'

import { useCanAct } from '@/components/command-center/use-can-act'
import { Button } from '@/components/ui/button'
import { useStandingRules, useTurnRuleOff } from '@/hooks/use-workflows-api'
import type { StandingRule } from '@/types/workflows'
import { NewRuleDialog } from './new-rule-dialog'
import { failureOf, sayTime } from './say'

const howItStands = (rule: StandingRule) =>
  rule.on && rule.counts_for_nothing ? `On, but it counts for nothing: ${rule.counts_for_nothing}` : rule.on ? `On until ${sayTime(rule.ends_at)}` : rule.turned_off_by ? `Turned off by ${rule.turned_off_by} at ${sayTime(rule.turned_off_at ?? rule.ends_at)}` : `Ended at ${sayTime(rule.ends_at)}`

function Rule({ rule, may }: { rule: StandingRule; may: boolean }) {
  const turnOff = useTurnRuleOff()
  return (
    <li className="space-y-1 rounded-xl border border-border bg-card p-4 text-sm">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <p className="min-w-0 break-words font-medium text-foreground">{rule.name}</p>
        {may && rule.on && (
          <Button size="sm" variant="outline" aria-label={`Turn off ${rule.name}`} disabled={turnOff.isLoading} onClick={() => turnOff.mutate(rule.id)}>
            {turnOff.isLoading ? 'Turning off…' : 'Turn off'}
          </Button>
        )}
      </div>
      <p className="break-words text-foreground">Says yes to: {rule.covers}</p>
      <p className="break-words text-muted-foreground">{howItStands(rule)}. Turned on by {rule.turned_on_by} at {sayTime(rule.turned_on_at)}, because: {rule.reason}</p>
      {turnOff.isError && <p role="alert" className="text-destructive">{failureOf(turnOff.error)}</p>}
    </li>
  )
}

export function StandingRules() {
  const canAct = useCanAct()
  const { data, isError } = useStandingRules()
  const [making, setMaking] = useState(false)
  if (isError) return <p role="alert" className="text-sm text-destructive">The standing rules could not be loaded. Try again shortly.</p>
  const may = canAct && data?.may === true
  if (!data || (data.rules.length === 0 && !may)) return null
  return (
    <section aria-label="Standing rules" className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-foreground">Standing rules</h3>
        {may && <Button size="sm" variant="outline" onClick={() => setMaking(true)}>Turn one on</Button>}
      </div>
      <p className="text-sm text-muted-foreground">
        A yes that an admin gives ahead, to one kind of small change and until a day. It counts only where a workflow asks for it by name. Turning it off stops every run that has not made its change yet.
      </p>
      {data.rules.length > 0 && <ul className="space-y-2">{data.rules.map((rule) => <Rule key={rule.id} rule={rule} may={may} />)}</ul>}
      {making && <NewRuleDialog checks={data.checks} onClose={() => setMaking(false)} />}
    </section>
  )
}
