/**
 * The app's select (components/ui/select.tsx) as a native <select>, for the editor's tests: Radix's listbox needs
 * pointer capture and scrollIntoView, which jsdom does not implement (as components/rooms/__tests__ mocks it). A
 * group's options stay in their order; a group's label is the select's own, so it is not drawn here.
 */
import type { ReactNode } from 'react'

interface SelectProps {
  readonly value: string
  readonly onValueChange: (value: string) => void
  readonly children: ReactNode
}

const Through = ({ children }: { children: ReactNode }) => <>{children}</>

export const NATIVE_SELECT = {
  Select: ({ value, onValueChange, children }: SelectProps) => (
    <select value={value} onChange={(event) => onValueChange(event.target.value)}>
      {children}
    </select>
  ),
  SelectTrigger: Through,
  SelectValue: () => null,
  SelectContent: Through,
  SelectGroup: Through,
  SelectLabel: () => null,
  SelectItem: ({ value, children }: { value: string; children: ReactNode }) => <option value={value}>{children}</option>,
}
