'use client'

/**
 * PRD-291 §4.3 — Tags as a list: each tag a chip with ×, and a box that adds what is typed on Enter, a comma
 * or leaving the box. Pasting "a, b, c" adds three. Backspace in an empty box removes the last tag.
 */
import { useState } from 'react'
import type { KeyboardEvent } from 'react'
import { X } from 'lucide-react'

import { TAGS_PLACEHOLDER, removeTagLabel } from './general-copy'
import { addTags, addsTag, removeTagAt } from './general-model'

export interface TagsFieldProps {
  readonly id: string
  readonly describedBy: string
  readonly tags: readonly string[]
  onChange(tags: string[]): void
}

export function TagsField({ id, describedBy, tags, onChange }: TagsFieldProps) {
  const [typed, setTyped] = useState('')
  const commit = () => {
    if (!typed.trim()) return
    onChange(addTags(tags, typed))
    setTyped('')
  }
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (addsTag(event.key)) {
      event.preventDefault()
      commit()
    } else if (event.key === 'Backspace' && typed === '' && tags.length > 0) {
      onChange(removeTagAt(tags, tags.length - 1))
    }
  }
  return (
    <div className="flex min-h-[38px] w-full flex-wrap items-center gap-1.5 rounded-md border border-input bg-secondary px-1.5 py-1">
      {tags.map((tag, index) => (
        <span key={`${tag}-${index}`} className="inline-flex h-[26px] items-center gap-1.5 rounded-full bg-muted px-2.5 text-xs text-foreground">
          {tag}
          <button
            type="button"
            aria-label={removeTagLabel(tag)}
            className="text-muted-foreground hover:text-foreground"
            onClick={() => onChange(removeTagAt(tags, index))}
          >
            <X className="h-3 w-3" aria-hidden="true" />
          </button>
        </span>
      ))}
      <input
        id={id}
        aria-describedby={describedBy}
        value={typed}
        placeholder={TAGS_PLACEHOLDER}
        onChange={(event) => setTyped(event.target.value)}
        onKeyDown={onKeyDown}
        onBlur={commit}
        className="min-w-[80px] flex-1 bg-transparent px-1 text-[13px] text-foreground outline-none placeholder:text-muted-foreground"
      />
    </div>
  )
}

/** The tags as a viewer reads them. */
export function TagsText({ tags }: { tags: readonly string[] }) {
  return (
    <span className="flex flex-wrap gap-1.5">
      {tags.map((tag, index) => (
        <span key={`${tag}-${index}`} className="inline-flex h-6 items-center rounded-full bg-muted px-2.5 text-xs">{tag}</span>
      ))}
    </span>
  )
}
