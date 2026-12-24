/** A query's rows as CSV text, with the first row's columns as the header line. */

const NEEDS_QUOTES = /[",\r\n]/

/** Only a missing value is an empty cell; 0 and false are values. A JSON column is written as JSON. */
function cellText(value: unknown): string {
  if (value === null || value === undefined) return ''
  return typeof value === 'object' ? JSON.stringify(value) : String(value)
}

function csvCell(value: unknown): string {
  const text = cellText(value)
  return NEEDS_QUOTES.test(text) ? `"${text.replace(/"/g, '""')}"` : text
}

export function csvOf(rows: ReadonlyArray<Readonly<Record<string, unknown>>>): string {
  if (rows.length === 0) return ''
  const columns = Object.keys(rows[0])
  return [columns, ...rows.map((row) => columns.map((column) => row[column]))]
    .map((cells) => cells.map(csvCell).join(','))
    .join('\n')
}
