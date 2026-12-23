import * as React from "react"
import { Slot } from "@radix-ui/react-slot"
import { cva, type VariantProps } from "class-variance-authority"

import { cn } from "@/lib/utils"

const buttonVariants = cva(
  "inline-flex items-center justify-center whitespace-nowrap rounded-2xl text-sm font-medium ring-offset-background transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:pointer-events-none disabled:opacity-50",
  {
    variants: {
      variant: {
        default: "bg-primary text-primary-foreground hover:bg-primary/90",
        destructive:
          "bg-destructive text-destructive-foreground hover:bg-destructive/90",
        outline:
          "border border-border/50 bg-background/50 backdrop-blur supports-[backdrop-filter]:bg-background/40 hover:border-primary/30 hover:bg-primary/5 hover:text-foreground",
        secondary:
          "bg-secondary/50 text-secondary-foreground backdrop-blur supports-[backdrop-filter]:bg-secondary/40 hover:bg-secondary/70",
        ghost: "hover:bg-primary/5 hover:text-foreground",
        link: "text-primary underline-offset-4 hover:underline",
      },
      size: {
        default: "h-[calc(2.5rem*var(--look-space,1))] px-[calc(1rem*var(--look-space,1))] py-[calc(0.5rem*var(--look-space,1))]",
        sm: "h-[calc(2.25rem*var(--look-space,1))] rounded-xl px-[calc(0.75rem*var(--look-space,1))]",
        lg: "h-[calc(2.75rem*var(--look-space,1))] rounded-xl px-[calc(2rem*var(--look-space,1))]",
        icon: "h-[calc(2.5rem*var(--look-space,1))] w-[calc(2.5rem*var(--look-space,1))]",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
)

type ButtonBaseProps = React.ButtonHTMLAttributes<HTMLButtonElement> &
  Omit<VariantProps<typeof buttonVariants>, "size"> & {
    asChild?: boolean
    /** Optional screen-reader-only label rendered as `<span className="sr-only">`. */
    srLabel?: string
  }

type IconButtonAccessibleName =
  | { "aria-label": string; "aria-labelledby"?: string; srLabel?: string }
  | { "aria-label"?: string; "aria-labelledby": string; srLabel?: string }
  | { "aria-label"?: string; "aria-labelledby"?: string; srLabel: string }

export type ButtonProps =
  | (ButtonBaseProps & {
      size?: Exclude<VariantProps<typeof buttonVariants>["size"], "icon">
    })
  | (ButtonBaseProps & {
      size?: VariantProps<typeof buttonVariants>["size"]
    } & IconButtonAccessibleName)

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild = false, srLabel, children, ...props }, ref) => {
    if (asChild) {
      return (
        <Slot
          className={cn(buttonVariants({ variant, size, className }))}
          ref={ref}
          {...props}
        >
          {children}
        </Slot>
      )
    }
    return (
      <button
        className={cn(buttonVariants({ variant, size, className }))}
        ref={ref}
        {...props}
      >
        {children}
        {srLabel ? <span className="sr-only">{srLabel}</span> : null}
      </button>
    )
  }
)
Button.displayName = "Button"

export { Button, buttonVariants }