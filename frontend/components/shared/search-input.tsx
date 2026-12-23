'use client'

import { forwardRef } from 'react'
import { Search, Loader2 } from 'lucide-react'
import { Input } from '@/components/ui/input'
import { cn } from '@/lib/utils'

export interface SearchInputProps {
  value: string
  onChange: (value: string) => void
  placeholder?: string
  loading?: boolean
  className?: string
  /** The input's accessible name, where no visible label names it. */
  ariaLabel?: string
}

const SearchInput = forwardRef<HTMLInputElement, SearchInputProps>(
  ({ value, onChange, placeholder = 'Search...', loading = false, className, ariaLabel }, ref) => {
    return (
      <div className={cn('relative w-full', className)}>
        {/* PRD-315 2.18: always above the field and its fill; a click goes through to the field. */}
        <Search aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 z-10 -translate-y-1/2 text-muted-foreground w-4 h-4" />
        <Input
          ref={ref}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
          aria-label={ariaLabel}
          className="pl-10 pr-9 rounded-full bg-secondary/50 border-secondary focus-visible:border-primary/50 focus-visible:shadow-[0_0_12px_hsla(var(--primary)/0.15)]"
        />
        {loading && (
          <Loader2 className="pointer-events-none absolute right-3 top-1/2 z-10 -translate-y-1/2 w-4 h-4 animate-spin text-muted-foreground" />
        )}
      </div>
    )
  }
)
SearchInput.displayName = 'SearchInput'

export { SearchInput }
