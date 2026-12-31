'use client'

import { useId, useState, type FormEvent } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { useEditValues, type GivenEdits } from '@/hooks/use-workflows-api'
import { isEnterprise } from '@/lib/edition-name'
import type { Draft, Editable } from '@/types/workflows'
import { localTime } from './fact-form'
import { ErrorNote } from '@/components/shared'
import { failureOf } from './say'

const SELECT = 'h-10 rounded-md border border-input bg-background px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'
const UNITS = { s: 'seconds', m: 'minutes', h: 'hours', d: 'days' }
const ROLES = { 'role:owner': 'An owner', 'role:admin': 'An owner or admin', 'role:editor': 'An owner, admin or editor', 'role:viewer': 'Anyone in the workspace' }
const PERSON = 'person:'
const GROUP = 'group:'
/** The ways that name somebody, with what their field asks for. A group is of an organisation's own sign-in. */
const NAMED: Record<string, { says: string; field: string; type: string }> = { [PERSON]: { says: 'One person, by email', field: 'Their email', type: 'email' }, [GROUP]: { says: 'A group of your organisation', field: 'Its name', type: 'text' } }
const sortOf = (value: string): string => Object.keys(NAMED).find((sort) => value.startsWith(sort)) ?? value

interface FieldProps {
  id: string
  value: string
  onChange: (value: string) => void
}

/** A length such as ``4h``: how many, and of what. */
function Length({ id, value, onChange }: FieldProps) {
  const [count, unit] = [value.slice(0, -1), value.slice(-1)]
  return (
    <div className="flex gap-2">
      <Input id={id} type="number" min={1} step={1} value={count} onChange={(event) => onChange(event.target.value + unit)} />
      <select aria-label="Of what" className={SELECT} value={unit} onChange={(event) => onChange(count + event.target.value)}>
        {Object.entries(UNITS).map(([sign, name]) => <option key={sign} value={sign}>{name}</option>)}
      </select>
    </div>
  )
}

/** Anyone with a role, one person by their email, or anyone in a group. */
function Who({ id, value, onChange }: FieldProps) {
  const sort = sortOf(value)
  const named: { field: string; type: string } | undefined = NAMED[sort]
  return (
    <div className="space-y-2">
      <select id={id} className={`${SELECT} w-full`} value={sort} onChange={(event) => onChange(event.target.value)}>
        {Object.entries(ROLES).map(([role, says]) => <option key={role} value={role}>{says}</option>)}
        {Object.entries(NAMED).map(([way, { says }]) => (way !== GROUP || isEnterprise || way === sort) && <option key={way} value={way}>{says}</option>)}
      </select>
      {named && <Input aria-label={named.field} type={named.type} value={value.slice(sort.length)} onChange={(event) => onChange(sort + event.target.value)} />}
    </div>
  )
}

function BooleanToggle({
  id,
  label,
  value,
  invert,
  locked,
  lockReason,
  onChange,
}: {
  id: string
  label: string
  value: string
  invert?: boolean
  locked?: boolean
  lockReason?: string | null
  onChange: (value: string) => void
}) {
  const rawBool = value === 'true'
  const checked = invert ? !rawBool : rawBool
  const handleToggle = (nextChecked: boolean) => {
    const nextRaw = invert ? !nextChecked : nextChecked
    onChange(nextRaw ? 'true' : 'false')
  }
  return (
    <div className="space-y-1 rounded-md border border-border bg-muted/30 p-3">
      <label
        htmlFor={id}
        className={`flex items-start gap-2.5 text-sm text-foreground ${locked ? 'cursor-not-allowed opacity-80' : 'cursor-pointer'}`}
      >
        <input
          id={id}
          type="checkbox"
          checked={checked}
          disabled={Boolean(locked)}
          onChange={(event) => handleToggle(event.target.checked)}
          className="mt-0.5 h-4 w-4 rounded border-input accent-primary disabled:cursor-not-allowed disabled:opacity-60"
        />
        <span>{label}</span>
      </label>
      {locked && lockReason && (
        <p className="pl-6 text-xs text-muted-foreground">{lockReason}</p>
      )}
    </div>
  )
}

function Field({ kind, ...field }: FieldProps & { kind: Editable['kind'] }) {
  if (kind === 'length') return <Length {...field} />
  if (kind === 'who') return <Who {...field} />
  const type = { number: 'number', time: 'datetime-local' }[kind as string] ?? 'text'
  return <Input id={field.id} type={type} step="any" value={field.value} onChange={(event) => field.onChange(event.target.value)} />
}

const shown = ({ kind, value }: Editable): string => (kind === 'time' ? localTime(String(value)) : String(value))

function read(kind: Editable['kind'], typed: string): string | number | boolean {
  if (kind === 'boolean') return typed === 'true'
  if (kind === 'number') return Number(typed)
  return kind === 'time' ? new Date(typed).toISOString() : typed.trim()
}

/** A field that was emptied. Its value may still have a sign that the field does not show. */
const isBlank = (kind: Editable['kind'], typed: string): boolean => (
  kind !== 'boolean' && (['', PERSON, GROUP].includes(typed.trim()) || (kind === 'length' && !/^\d/.test(typed)))
)

export interface EditValuesProps {
  /** What the values belong to, as its card says it. */
  title: string
  edits: Editable[]
  /** The version or the draft that is on the screen. */
  from: Omit<GivenEdits, 'edits'>
  onMade: (draft: Draft) => void
  onClose: () => void
}

/** Change a step's values. The rest of the file stays as it is, and nothing is saved until the person has seen what it changes. */
export function EditValues({ title, edits, from, onMade, onClose }: EditValuesProps) {
  const form = useId()
  const [typed, setTyped] = useState(() => edits.map(shown))
  const make = useEditValues()
  const changed = edits.flatMap((one, at) => (typed[at] === shown(one) ? [] : [{ path: one.path, kind: one.kind, typed: typed[at] }]))
  const submit = (event: FormEvent) => {
    event.preventDefault()
    make.mutate({ ...from, edits: changed.map((one) => ({ path: one.path, value: read(one.kind, one.typed) })) }, { onSuccess: onMade })
  }
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[92vh] overflow-y-auto">
        <form onSubmit={submit} className="space-y-4">
          <DialogHeader>
            <DialogTitle>Change “{title}”</DialogTitle>
            <DialogDescription>You see what it changes before you save it. For anything else, ask Auto.</DialogDescription>
          </DialogHeader>
          {edits.map((one, at) => (
            <div key={one.path.join('.')} className="space-y-1.5">
              {one.kind === 'boolean' ? (
                <BooleanToggle
                  id={`${form}-${at}`}
                  label={one.label}
                  value={typed[at]}
                  invert={one.invert}
                  locked={one.locked}
                  lockReason={one.lock_reason}
                  onChange={(value) => setTyped(typed.map((old, spot) => (spot === at ? value : old)))}
                />
              ) : (
                <>
                  <Label htmlFor={`${form}-${at}`}>{one.label}</Label>
                  <Field id={`${form}-${at}`} kind={one.kind} value={typed[at]} onChange={(value) => setTyped(typed.map((old, spot) => (spot === at ? value : old)))} />
                </>
              )}
            </div>
          ))}
          <ErrorNote error={failureOf(make.error)} className="text-sm" />
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose}>Cancel</Button>
            <Button type="submit" disabled={changed.length === 0 || changed.some((one) => isBlank(one.kind, one.typed)) || make.isLoading}>
              {make.isLoading ? 'Looking…' : 'See what changes'}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
