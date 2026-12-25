'use client'

import type { LucideIcon } from 'lucide-react'

import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'

interface HeadButtonProps {
  readonly icon: LucideIcon
  readonly label: string
  /** The label while the action is in flight. */
  readonly busyLabel?: string
  readonly busy?: boolean
  readonly disabled?: boolean
  readonly title?: string
  readonly onClick: () => void
}

/** The Knowledge Base head's main button. */
export function HeadButton({ icon: Icon, label, busyLabel, busy = false, disabled = false, title, onClick }: HeadButtonProps) {
  return (
    <Button type="button" className={TOUCH_TARGET} onClick={onClick} disabled={busy || disabled} title={title}>
      <Icon className={`w-4 h-4 mr-2 ${busy ? 'animate-spin' : ''}`} aria-hidden="true" />
      {busy ? busyLabel : label}
    </Button>
  )
}
