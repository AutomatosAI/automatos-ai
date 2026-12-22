'use client'

/** PRD-294 §4.8 — one fact in a side card: a small label above its value. */
export function FactRow({ label, value, testId }: { readonly label: string; readonly value: string; readonly testId?: string }) {
  return (
    <div className="flex flex-col gap-0.5" data-testid={testId}>
      <dt className="text-[12px] text-muted-foreground">{label}</dt>
      <dd className="m-0 text-[13.5px] font-medium text-foreground">{value}</dd>
    </div>
  )
}
