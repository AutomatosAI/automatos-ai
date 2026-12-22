/**
 * Rows read a part at a time, each once. A row added at the top between two parts moves the rest down by one, so the
 * next part starts with the last row of the one before (PRD-315 3.4, 3.8).
 */
export function withoutRepeats<Row extends { readonly id: string | number }>(rows: readonly Row[]): Row[] {
  const seen = new Set<string | number>()
  return rows.filter((row) => {
    if (seen.has(row.id)) return false
    seen.add(row.id)
    return true
  })
}
