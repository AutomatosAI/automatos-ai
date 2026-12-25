'use client'

import { useId } from 'react'

/** The titles of the checks that the pack offers to workflows. */
export function checksOf(packJson: string): string[] {
  try {
    const tools: Array<{ operations?: Array<{ check?: { title?: unknown } }> }> = JSON.parse(packJson)?.tools ?? []
    return tools.flatMap((tool) => tool.operations ?? []).flatMap(({ check }) => (typeof check?.title === 'string' ? [check.title] : []))
  } catch {
    return [] // The JSON is still being typed.
  }
}

interface Props {
  packJson: string
  checked: boolean
  onChange: (value: boolean) => void
}

/** Whether workflows may use this pack. Shown only for a pack that offers them something. */
export function ConnectorWorkflowsField({ packJson, checked, onChange }: Props) {
  const help = useId()
  const checks = checksOf(packJson)
  if (checks.length === 0) return null
  return (
    <label className="flex min-h-9 items-start gap-2 text-xs">
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} aria-describedby={help} className="mt-0.5" />
      <span className="space-y-0.5">
        <span className="block font-medium">Workflows may use this connector</span>
        <span id={help} className="block text-muted-foreground">
          Anyone who can edit workflows can then use its key for: {checks.join(', ')}.
        </span>
      </span>
    </label>
  )
}
