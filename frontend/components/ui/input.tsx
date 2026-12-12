import * as React from "react"

import { cn } from "@/lib/utils"

export interface InputProps
  extends React.InputHTMLAttributes<HTMLInputElement> {}

const Input = React.forwardRef<HTMLInputElement, InputProps>(
  ({ className, type, ...props }, ref) => {
    return (
      <input
        type={type}
        className={cn(
          "flex h-[calc(2.5rem*var(--look-space,1))] w-full rounded-2xl border border-border/50 bg-background/50 px-[calc(0.75rem*var(--look-space,1))] py-[calc(0.5rem*var(--look-space,1))] text-sm ring-offset-background backdrop-blur supports-[backdrop-filter]:bg-background/40 file:border-0 file:bg-transparent file:text-sm file:font-medium placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:border-primary/50 focus-visible:shadow-[0_0_12px_hsla(var(--primary)/0.15)] disabled:cursor-not-allowed disabled:opacity-50",
          className
        )}
        ref={ref}
        {...props}
      />
    )
  }
)
Input.displayName = "Input"

export { Input }