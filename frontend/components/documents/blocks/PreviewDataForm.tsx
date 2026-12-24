'use client'

import React, { useEffect, useRef, useState } from 'react'
import { Braces, Palette } from 'lucide-react'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { FieldHelp } from '@/components/ui/help-tooltip'
import { fieldLabel, getDataField, setDataField } from './templateFields'
import type { ListField } from './types'

interface PreviewDataFormProps {
  // The data.* names the template references (prefix stripped).
  fields: string[]
  // The data.* LIST fields (data_table blocks) — edited as JSON rows (PRD-243).
  listFields?: ListField[]
  // The `data` object (what generate_document's `data` carries).
  data: Record<string, any>
  onChange: (data: Record<string, any>) => void
  // Catalog chips with no value on file (brand/company/user) → send the author to the Brand Kit.
  missingOnFile: string[]
  onOpenBrandKit: () => void
  title?: string
}

const LONG_VALUE = 80
const LONG_FIELD = /summary|body|details|content|notes|appendix/i

// One value. Long ones get a taller box, and the box never changes kind while the person
// is typing in it: swapping it would take the cursor away in the middle of a word.
function TextFieldEditor({ field, value, onChange }: { field: string; value: string; onChange: (value: string) => void }) {
  const [whileTyping, setWhileTyping] = useState<boolean | null>(null)
  const long = whileTyping ?? (value.length > LONG_VALUE || LONG_FIELD.test(field))
  const box = {
    value,
    onChange: (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => onChange(e.target.value),
    onFocus: () => setWhileTyping(long),
    onBlur: () => setWhileTyping(null),
    'aria-label': fieldLabel(field),
  }
  return (
    <div className={long ? 'sm:col-span-2' : ''}>
      <Label className="text-xs">
        {fieldLabel(field)} <span className="font-mono text-[10px] text-muted-foreground">data.{field}</span>
      </Label>
      {long ? <Textarea {...box} className="min-h-[64px] text-sm" /> : <Input {...box} />}
    </div>
  )
}

// A list field's rows, edited as JSON. The form around it has one input per data.* chip, so
// an author sees exactly the contract an agent must fill (PRD-242 S5).
function ListFieldEditor({
  field,
  columns,
  data,
  onChange,
}: {
  field: ListField
  columns: string[]
  data: Record<string, any>
  onChange: (data: Record<string, any>) => void
}) {
  const current = data[field.field]
  const rows = Array.isArray(current) ? current : []
  const incoming = JSON.stringify(rows)
  const [text, setText] = useState(() => JSON.stringify(rows, null, 2))
  const [error, setError] = useState<string | null>(null)
  // What this editor last emitted. When the parent's value differs from it, the change
  // came from outside (the dialog seeding sample rows after mount, "Change layout") and
  // the textarea must follow; the author's own keystrokes never get reformatted.
  const emitted = useRef(incoming)
  useEffect(() => {
    if (incoming !== emitted.current) {
      emitted.current = incoming
      setText(JSON.stringify(rows, null, 2))
      setError(null)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [incoming])
  const example = `{ ${columns.map((c) => `"${c}": "…"`).join(', ')} }`
  const apply = (next: string) => {
    setText(next)
    try {
      const parsed = JSON.parse(next)
      if (!Array.isArray(parsed)) {
        setError('Must be a JSON list of rows')
        return
      }
      setError(null)
      emitted.current = JSON.stringify(parsed)
      onChange({ ...data, [field.field]: parsed })
    } catch (e: any) {
      setError(e?.message || 'Invalid JSON')
    }
  }
  return (
    <div className="sm:col-span-2">
      <Label className="text-xs">
        {fieldLabel(field.field)} <span className="font-mono text-[10px] text-muted-foreground">data.{field.field}[]</span>
      </Label>
      <Textarea value={text} onChange={(e) => apply(e.target.value)} className="min-h-[96px] font-mono text-xs" aria-label={`Rows for ${field.field}`} />
      <p className={`mt-1 text-[11px] ${error ? 'text-destructive' : 'text-muted-foreground'}`}>
        {error ? error : `A list of rows; each row: ${example}`}
      </p>
    </div>
  )
}

export function PreviewDataForm({
  fields,
  listFields = [],
  data,
  onChange,
  missingOnFile,
  onOpenBrandKit,
  title = 'Fill-in fields',
}: PreviewDataFormProps) {
  const [advanced, setAdvanced] = useState(false)
  const [jsonText, setJsonText] = useState(() => JSON.stringify(data, null, 2))
  const [jsonError, setJsonError] = useState<string | null>(null)

  const openAdvanced = () => {
    setJsonText(JSON.stringify(data, null, 2))
    setJsonError(null)
    setAdvanced(true)
  }

  const applyJson = (text: string) => {
    setJsonText(text)
    try {
      const parsed = JSON.parse(text)
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        setJsonError('Must be a JSON object')
        return
      }
      setJsonError(null)
      onChange(parsed)
    } catch (e: any) {
      setJsonError(e?.message || 'Invalid JSON')
    }
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <Label className="flex items-center text-xs text-muted-foreground">
          {title}
          <FieldHelp id="deliverables.templates.editor.fill_in_fields" />
        </Label>
        <Button type="button" variant="ghost" size="sm" className="h-7 gap-1.5 text-xs" onClick={advanced ? () => setAdvanced(false) : openAdvanced}>
          <Braces className="h-3.5 w-3.5" /> {advanced ? 'Form view' : 'JSON view'}
        </Button>
      </div>

      {missingOnFile.length > 0 && (
        <Alert className="border-warning/40 bg-warning/5 py-2">
          <AlertDescription className="flex flex-wrap items-center gap-2 text-xs">
            <span>
              Not on file yet: <span className="font-mono">{missingOnFile.join(', ')}</span> — a document with these chips is blocked until they are filled.
            </span>
            <Button type="button" size="sm" variant="outline" className="h-6 gap-1 text-xs" onClick={onOpenBrandKit}>
              <Palette className="h-3 w-3" /> Open Brand Kit
            </Button>
          </AlertDescription>
        </Alert>
      )}

      {advanced ? (
        <div className="space-y-1">
          <Textarea
            value={jsonText}
            onChange={(e) => applyJson(e.target.value)}
            className="min-h-[120px] font-mono text-xs"
            aria-label="Preview data as JSON"
          />
          {jsonError ? (
            <p className="text-xs text-destructive">{jsonError}</p>
          ) : (
            <p className="text-xs text-muted-foreground">This is the object an agent passes as <code>data</code> to generate_document.</p>
          )}
        </div>
      ) : fields.length === 0 && listFields.length === 0 ? (
        <p className="text-xs text-muted-foreground">
          This template has no <code>data.*</code> chips — add one with “Insert variable → data” to create a fill-in field.
        </p>
      ) : (
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {fields.filter((f) => !listFields.some((lf) => lf.field === f)).map((field) => (
            <TextFieldEditor
              key={field}
              field={field}
              value={getDataField(data, field)}
              onChange={(value) => onChange(setDataField(data, field, value))}
            />
          ))}
          {listFields.map((lf) => (
            <ListFieldEditor key={lf.field} field={lf} columns={lf.columns} data={data} onChange={onChange} />
          ))}
        </div>
      )}
    </div>
  )
}
