'use client'

import { useState, type FormEvent } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { useNameStandIn } from '@/hooks/use-workflows-api'
import { ErrorNote } from '@/components/shared'
import { failureOf } from './say'

/** An owner or admin lets someone else answer for a named person who is away. */
export function StandIn({ run, card, people }: { run: string; card: number; people: Array<{ id: number; name: string }> }) {
  const name = useNameStandIn(run)
  const [person, setPerson] = useState('')
  const [reason, setReason] = useState('')
  const submit = (event: FormEvent) => {
    event.preventDefault()
    name.mutate({ card, person: Number(person), reason: reason.trim() })
  }
  return (
    <details className="text-sm">
      <summary className="cursor-pointer text-muted-foreground hover:text-foreground">Are they away? Name someone to answer in their place</summary>
      <form onSubmit={submit} className="mt-2 flex flex-wrap gap-2">
        <select
          aria-label="Who answers in their place" className="h-10 rounded-md border border-input bg-background px-2" value={person}
          onChange={(event) => setPerson(event.target.value)}
        >
          <option value="">Choose a person…</option>
          {people.map((one) => <option key={one.id} value={one.id}>{one.name}</option>)}
        </select>
        <Input aria-label="Why" placeholder="Why" className="w-56" value={reason} onChange={(event) => setReason(event.target.value)} />
        <Button type="submit" variant="outline" disabled={!person || !reason.trim() || name.isLoading}>Name them</Button>
      </form>
      <ErrorNote error={failureOf(name.error)} className="mt-2" />
    </details>
  )
}
