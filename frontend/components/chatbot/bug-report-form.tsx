'use client'

/** The Report Bug tab of Auto's floating panel: the form, then how the report went. Its state is use-bug-report.ts. */
import { motion } from 'framer-motion'
import { AlertCircle, CheckCircle2, ImageIcon, Trash2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Textarea } from '@/components/ui/textarea'

import type { BugReport } from './use-bug-report'

const SEVERITIES = ['Critical', 'Major', 'Minor']
const CATEGORIES = ['UI Bug', 'Data Issue', 'Performance', 'Other']

interface ChoiceProps {
  readonly id: string
  readonly label: string
  readonly options: readonly string[]
  readonly value: string
  readonly onChange: (value: string) => void
  readonly disabled: boolean
}

function Choice({ id, label, options, value, onChange, disabled }: ChoiceProps) {
  return (
    <div className="space-y-1">
      <Label htmlFor={id} className="text-xs">{label}</Label>
      <Select value={value} onValueChange={onChange} disabled={disabled}>
        <SelectTrigger id={id} className="text-sm">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {options.map((option) => <SelectItem key={option} value={option}>{option}</SelectItem>)}
        </SelectContent>
      </Select>
    </div>
  )
}

function Screenshot({ image, onRemove }: { readonly image: string | null; readonly onRemove: () => void }) {
  return (
    <div className="space-y-1">
      <Label className="text-xs">Screenshot</Label>
      {image ? (
        <div className="relative rounded-lg overflow-hidden border border-border">
          <img src={image} alt="Screenshot preview" className="w-full max-h-32 object-contain bg-black/5" />
          <Button aria-label="Remove screenshot"
            type="button"
            variant="ghost"
            size="sm"
            onClick={onRemove}
            className="absolute top-1 right-1 h-6 w-6 p-0 bg-black/50 hover:bg-black/70 text-white rounded-full"
          >
            <Trash2 className="w-3 h-3" aria-hidden="true" />
          </Button>
        </div>
      ) : (
        <div className="flex items-center gap-2 p-3 rounded-lg border border-dashed border-border text-muted-foreground text-xs">
          <ImageIcon className="w-4 h-4 shrink-0" />
          <span>Paste a screenshot (Ctrl+V / Cmd+V)</span>
        </div>
      )}
    </div>
  )
}

function Submitting() {
  return (
    <span className="flex items-center gap-2">
      <motion.div
        animate={{ rotate: 360 }}
        transition={{ repeat: Infinity, duration: 1, ease: 'linear' }}
        className="w-4 h-4 border-2 border-white border-t-transparent rounded-full"
      />
      Submitting...
    </span>
  )
}

function ReportFields({ report }: { readonly report: BugReport }) {
  const { fields, change, errorMessage } = report
  const sending = report.stage.name === 'loading'
  return (
    <form onSubmit={report.submit} className="space-y-3" onPaste={report.pasteScreenshot}>
      <div className="space-y-1">
        <Label htmlFor="bug-title" className="text-xs">Title</Label>
        <Input
          id="bug-title"
          value={fields.title}
          onChange={(e) => change({ title: e.target.value })}
          placeholder="Brief summary of the issue"
          required
          disabled={sending}
          className="text-sm"
        />
      </div>

      <div className="space-y-1">
        <Label htmlFor="bug-desc" className="text-xs">Description</Label>
        <Textarea
          id="bug-desc"
          value={fields.description}
          onChange={(e) => change({ description: e.target.value })}
          placeholder="What happened? Steps to reproduce..."
          required
          disabled={sending}
          className="text-sm min-h-[80px] resize-none"
        />
      </div>

      <div className="grid grid-cols-2 gap-2">
        <Choice id="chat-widget-severity" label="Severity" options={SEVERITIES} disabled={sending}
          value={fields.severity} onChange={(severity) => change({ severity })} />
        <Choice id="chat-widget-category" label="Category" options={CATEGORIES} disabled={sending}
          value={fields.category} onChange={(category) => change({ category })} />
      </div>

      <Screenshot image={fields.screenshot} onRemove={() => change({ screenshot: null })} />

      {errorMessage && !sending && <p className="text-xs text-destructive">{errorMessage}</p>}

      <Button
        type="submit"
        disabled={sending || !fields.title.trim() || !fields.description.trim()}
        className="w-full bg-primary hover:bg-primary/90 text-primary-foreground"
      >
        {sending ? <Submitting /> : 'Submit Bug Report'}
      </Button>
    </form>
  )
}

function ReportSent({ issueKey, url, onAnother }: { readonly issueKey: string; readonly url: string; readonly onAnother: () => void }) {
  return (
    <div className="flex flex-col items-center py-6 space-y-3">
      <CheckCircle2 className="w-12 h-12 text-success" />
      <p className="font-medium text-foreground">Bug report created!</p>
      {issueKey && url && (
        <a href={url} target="_blank" rel="noopener noreferrer" className="text-sm text-primary hover:text-primary/80 underline">
          {issueKey}
        </a>
      )}
      {issueKey && !url && <span className="text-sm text-muted-foreground">{issueKey}</span>}
      <Button variant="outline" size="sm" onClick={onAnother}>
        Submit another
      </Button>
    </div>
  )
}

export function BugReportForm({ report }: { readonly report: BugReport }) {
  const { stage } = report
  if (stage.name === 'success') {
    return <ReportSent issueKey={stage.key} url={stage.url} onAnother={report.startOver} />
  }
  if (stage.name === 'error') {
    return (
      <div className="flex flex-col items-center py-6 space-y-3">
        <AlertCircle className="w-12 h-12 text-destructive" />
        <p className="font-medium text-foreground">Something went wrong</p>
        <p className="text-xs text-muted-foreground text-center">{report.errorMessage}</p>
        <Button variant="outline" size="sm" onClick={report.tryAgain}>
          Try again
        </Button>
      </div>
    )
  }
  return <ReportFields report={report} />
}
