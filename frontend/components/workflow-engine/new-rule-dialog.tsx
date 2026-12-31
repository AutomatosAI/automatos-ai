'use client'

import { useId, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { useTurnRuleOn } from '@/hooks/use-workflows-api'
import type { StandingRules, WantedFact } from '@/types/workflows'
import { read, type Typed } from './fact-form'
import { ErrorNote, type ErrorNoteText } from '@/components/shared'
import { failureOf } from './say'

type Checks = StandingRules['checks']
const SELECT = 'h-10 w-full rounded-md border border-input bg-background px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'
const MONTH_DAYS = 30

const linesOf = (typed = '') => typed.split('\n').map((line) => line.trim()).filter(Boolean)
/** A day as its field takes it, ``days`` from now. */
function dayFromNow(days: number): string {
  const day = new Date()
  day.setDate(day.getDate() + days)
  return `${day.getFullYear()}-${String(day.getMonth() + 1).padStart(2, '0')}-${String(day.getDate()).padStart(2, '0')}`
}

/** The values that are typed for each input, each of its own kind. An input that is left empty may be anything. */
export const scopeOf = (takes: WantedFact[], typed: Typed): Record<string, unknown[]> =>
  Object.fromEntries(takes.filter(({ name }) => linesOf(typed[name]).length > 0).map(({ name, label, kind }) => [name, linesOf(typed[name]).map((line) => read(line, kind, label))]))

function Scope({ takes, typed, onChange }: { takes: WantedFact[]; typed: Typed; onChange: (typed: Typed) => void }) {
  const form = useId()
  return (
    <fieldset className="space-y-3">
      <legend className="text-sm font-medium text-foreground">What it covers</legend>
      <p className="text-sm text-muted-foreground">Write one value on each line. An input that you leave empty may be anything, so fill in at least the ones that keep this small.</p>
      {takes.map(({ name, label }) => (
        <div key={name} className="space-y-1.5">
          <Label htmlFor={`${form}-${name}`} className="first-letter:uppercase">{label}</Label>
          <Textarea id={`${form}-${name}`} rows={2} placeholder="Anything" value={typed[name] ?? ''} onChange={(event) => onChange({ ...typed, [name]: event.target.value })} />
        </div>
      ))}
    </fieldset>
  )
}

export function NewRuleDialog({ checks, onClose }: { checks: Checks; onClose: () => void }) {
  const form = useId()
  const turnOn = useTurnRuleOn()
  const [name, setName] = useState('')
  const [chosen, setChosen] = useState('')
  const [typed, setTyped] = useState<Typed>({})
  const [reason, setReason] = useState('')
  const [until, setUntil] = useState(dayFromNow(MONTH_DAYS))
  const [wrong, setWrong] = useState<ErrorNoteText | null>(null)
  const takes = checks.find((one) => one.name === chosen)?.takes ?? []
  const ready = name.trim() !== '' && reason.trim() !== '' && until !== '' && takes.some((one) => linesOf(typed[one.name]).length > 0)

  const save = () => {
    setWrong(null)
    try {
      turnOn.mutate({ name: name.trim(), check: chosen, only_for: scopeOf(takes, typed), reason: reason.trim(), ends_at: new Date(`${until}T23:59:59`).toISOString() }, { onSuccess: onClose })
    } catch (problem) {
      setWrong(failureOf(problem))
    }
  }

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[92vh] max-w-lg overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Turn on a standing rule</DialogTitle>
          <DialogDescription>From now until the day you choose, this says yes in your name to every change that it covers. Nobody is asked again.</DialogDescription>
        </DialogHeader>
        <div className="space-y-4">
          <div className="space-y-1.5">
            <Label htmlFor={`${form}-name`}>Name</Label>
            <Input id={`${form}-name`} value={name} placeholder="small-fixes" onChange={(event) => setName(event.target.value)} />
            <p className="text-xs text-muted-foreground">Small letters, numbers and dashes. A workflow asks for the rule by this name.</p>
          </div>
          <div className="space-y-1.5">
            <Label htmlFor={`${form}-check`}>The change it says yes to</Label>
            <select id={`${form}-check`} className={SELECT} value={chosen} onChange={(event) => { setChosen(event.target.value); setTyped({}) }}>
              <option value="" disabled>Choose…</option>
              {checks.map((one) => <option key={one.name} value={one.name}>{one.title}</option>)}
            </select>
          </div>
          {takes.length > 0 && <Scope takes={takes} typed={typed} onChange={setTyped} />}
          <div className="space-y-1.5">
            <Label htmlFor={`${form}-until`}>Until the end of</Label>
            <Input id={`${form}-until`} type="date" min={dayFromNow(0)} value={until} onChange={(event) => setUntil(event.target.value)} />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor={`${form}-reason`}>Why nobody has to be asked each time</Label>
            <Textarea id={`${form}-reason`} rows={2} value={reason} onChange={(event) => setReason(event.target.value)} />
          </div>
        </div>
        <ErrorNote error={wrong ?? failureOf(turnOn.error)} className="text-sm" />
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>Cancel</Button>
          <Button disabled={!ready || turnOn.isLoading} onClick={save}>{turnOn.isLoading ? 'Turning on…' : 'Turn it on'}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
