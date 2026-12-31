'use client'

/** PRD-320: a form for the values a workflow asks for, each of its own kind. Nothing is guessed: a number has to be one. */
import { useId } from 'react'

import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import type { Kind, WantedFact } from '@/types/workflows'
import { WrongValue } from './say'

/** What is typed, by the name of the value. */
export type Typed = Record<string, string>

const SELECT = 'h-10 w-full rounded-md border border-input bg-background px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'
const ANSWERS = ['yes', 'no']

/** The choices of ``one_of``, or null for any other kind. */
const choicesOf = (kind: Kind) =>
  typeof kind === 'object' && 'one_of' in kind && Array.isArray(kind.one_of) ? (kind.one_of as Array<string | number | boolean>) : null
/** What a ``list_of`` is a list of, or null for any other kind. */
const itemOf = (kind: Kind) => (typeof kind === 'object' && 'list_of' in kind ? (kind.list_of as Kind) : null)

/** A moment as its field takes it, in the person's own time zone. */
export function localTime(iso: string): string {
  const when = new Date(iso)
  return Number.isNaN(when.getTime()) ? '' : new Date(when.getTime() - when.getTimezoneOffset() * 60_000).toISOString().slice(0, 16)
}

/** A value that is known already, as its field takes it: ``read`` the other way round. */
export function typedOf(value: unknown, kind: Kind): string {
  if (value === null || value === undefined) return ''
  if (kind === 'yes/no') return value === true ? 'yes' : 'no'
  if (kind === 'time') return localTime(String(value))
  if (typeof kind === 'string' || choicesOf(kind)) return String(value)
  return typeof itemOf(kind) === 'string' && Array.isArray(value) ? value.join('\n') : JSON.stringify(value)
}

/** ``typed`` as a value of this kind. Throws a sentence for the person when it is not one. */
export function read(typed: string, kind: Kind, label: string): unknown {
  if (kind === 'text') return typed
  if (kind === 'number') {
    const number = Number(typed)
    if (typed.trim() === '' || !Number.isFinite(number)) throw new WrongValue(`${label} has to be a number.`)
    return number
  }
  if (kind === 'yes/no') {
    const said = typed.trim().toLowerCase()
    if (!ANSWERS.includes(said)) throw new WrongValue(`${label} is yes or no.`)
    return said === 'yes'
  }
  if (kind === 'time') {
    const time = new Date(typed)
    if (Number.isNaN(time.getTime())) throw new WrongValue(`${label} has to be a date and time.`)
    return time.toISOString()
  }
  const choices = choicesOf(kind)
  if (choices) {
    const chosen = choices.find((one) => String(one) === typed)
    if (chosen === undefined) throw new WrongValue(`${label} is one of: ${choices.join(', ')}.`)
    return chosen
  }
  const item = itemOf(kind)
  if (item && typeof item === 'string') return typed.split('\n').filter((line) => line.trim() !== '').map((line) => read(line.trim(), item, label))
  try {
    return JSON.parse(typed)
  } catch {
    throw new WrongValue(`${label} is not valid JSON.`)
  }
}

export function readAll(wanted: WantedFact[], typed: Typed): Record<string, unknown> {
  return Object.fromEntries(wanted.map(({ name, label, kind }) => [name, read(typed[name] ?? '', kind, label)]))
}

export const isFilled = (wanted: WantedFact[], typed: Typed) => wanted.every(({ name }) => (typed[name] ?? '').trim() !== '')

function Field({ id, wanted, value, onChange }: { id: string; wanted: WantedFact; value: string; onChange: (value: string) => void }) {
  const { kind } = wanted
  const choices = kind === 'yes/no' ? ANSWERS : choicesOf(kind)?.map(String)
  if (choices) {
    return (
      <select id={id} className={SELECT} value={value} onChange={(event) => onChange(event.target.value)}>
        <option value="">Choose…</option>
        {choices.map((one) => <option key={one} value={one}>{one}</option>)}
      </select>
    )
  }
  if (typeof kind === 'object') return <Textarea id={id} rows={3} value={value} onChange={(event) => onChange(event.target.value)} />
  const type = { number: 'number', time: 'datetime-local' }[kind as string] ?? 'text'
  return <Input id={id} type={type} step="any" value={value} onChange={(event) => onChange(event.target.value)} />
}

function hintOf({ kind, says }: WantedFact): string {
  if (kind === 'time') return 'In your own time zone'
  const item = itemOf(kind)
  if (item && typeof item === 'string') return `One on each line: ${item}`
  return typeof kind === 'object' && !choicesOf(kind) ? `As JSON: ${says}` : ''
}

export function FactForm({ wanted, typed, onChange }: { wanted: WantedFact[]; typed: Typed; onChange: (typed: Typed) => void }) {
  const form = useId()
  return (
    <div className="space-y-3">
      {wanted.map((one) => {
        const id = `${form}-${one.name}`
        const hint = hintOf(one)
        return (
          <div key={one.name} className="space-y-1.5">
            <Label htmlFor={id} className="first-letter:uppercase">{one.label}</Label>
            <Field id={id} wanted={one} value={typed[one.name] ?? ''} onChange={(value) => onChange({ ...typed, [one.name]: value })} />
            {hint && <p className="text-xs text-muted-foreground">{hint}</p>}
          </div>
        )
      })}
    </div>
  )
}
