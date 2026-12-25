'use client'

import { Button } from '@/components/ui/button'

/** In a conversation's place when it could not be read: its tab stays, and Retry reads it again. */
export function ChatNotLoaded({ onRetry }: { readonly onRetry: () => void }) {
  return (
    <div role="alert" className="flex h-full flex-1 flex-col items-center justify-center gap-3 p-4 text-center text-sm text-muted-foreground">
      <p>This chat could not be loaded.</p>
      <Button type="button" variant="outline" size="sm" onClick={onRetry}>
        Retry
      </Button>
    </div>
  )
}
