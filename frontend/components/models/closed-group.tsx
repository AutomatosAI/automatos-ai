'use client'

/**
 * PRD-287 §4.4 — what a provider with no working key says: the server's reason, what a key would
 * add, and for an owner or admin **Add a key**; anyone else reads "Ask an owner or admin to add a
 * key". While the role is not known neither shows, so an owner never reads the ask line first.
 * Where the install keeps keys to itself, the server's reason says who sets them, and nothing more.
 * Inside Settings the reason does not send the person to Settings (./reason-words.ts).
 */
import { KeyRound } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { ADD_A_KEY, ASK_FOR_A_KEY, addKeyFor, groupKeyRefused, keyWouldAdd } from './model-copy'
import type { ModelGroup } from './group-models'
import { KEY_REFUSED } from './model-types'
import type { PickMode } from './pick-mode'
import { reasonWords } from './reason-words'
import type { KeyPermission } from './use-key-permission'

interface KeyControlProps {
  group: ModelGroup
  permission: KeyPermission
  onAddKey: (group: ModelGroup) => void
}

function KeyControl({ group, permission, onAddKey }: KeyControlProps) {
  if (permission === 'yes') {
    return (
      <Button type="button" size="sm" variant="outline" className="rounded-full" onClick={() => onAddKey(group)} aria-label={addKeyFor(group.label)}>
        <KeyRound className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
        {ADD_A_KEY}
      </Button>
    )
  }
  if (permission === 'no') {
    return <span className="text-xs text-muted-foreground" data-testid="ask-for-a-key">{ASK_FOR_A_KEY}</span>
  }
  if (permission === 'unknown') return <span className="invisible inline-flex h-9 min-w-[6rem]" aria-hidden="true" data-testid="key-control-pending" />
  return null
}

export interface ClosedGroupInfoProps extends KeyControlProps {
  mode: PickMode
}

export function ClosedGroupInfo({ group, permission, onAddKey, mode }: ClosedGroupInfoProps) {
  const info = group.info
  const refused = info?.key_state === KEY_REFUSED
  const keyOffered = permission !== 'install'
  return (
    <div className="space-y-2 rounded-2xl border border-border/30 bg-secondary/20 p-3 text-sm" data-testid="closed-group-info">
      {info?.reason && <p className="text-muted-foreground">{reasonWords(info.reason, mode, permission)}</p>}
      {refused && <p className="text-warning">{groupKeyRefused(group.label)}</p>}
      {keyOffered && <p className="text-muted-foreground">{keyWouldAdd(info?.models_a_key_would_add ?? 0)}</p>}
      <KeyControl group={group} permission={permission} onAddKey={onAddKey} />
    </div>
  )
}
