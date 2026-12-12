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

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild = false, ...props }, ref) => {
    const Comp = asChild ? Slot : "button"
    return (
      <Comp
        className={cn(buttonVariants({ variant, size, className }))}
        ref={ref}
        {...props}
      />
    )
  }
)
Button.displayName = "Button"

export { Button, buttonVariants }