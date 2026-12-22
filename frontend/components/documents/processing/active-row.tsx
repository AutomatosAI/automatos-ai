'use client'

import type { LucideIcon } from 'lucide-react'
import { Brain, Calculator, Image, Table, Zap } from 'lucide-react'
import { motion } from 'framer-motion'

import { Badge } from '@/components/ui/badge'
import { Card, CardContent } from '@/components/ui/card'
import type { ProcessingDocument } from '@/hooks/use-processing-queue-api'
import { dateValue } from '@/lib/dashboards/format'

import { LiveProgressBar } from './live-progress-bar'
import { ProcessingSteps } from './processing-steps'

const STEPS = ['Upload', 'Extract', 'Multimodal', 'Chunk', 'Embed', 'Store', 'Complete']
const MULTIMODAL_STEP = 'multimodal_extraction'
const ROW_DELAY_S = 0.05

/** A document being processed: its name, and how far it is where the queue says. */
export type ActiveDocument = Pick<ProcessingDocument, 'filename'> & Partial<ProcessingDocument>

function Extracted({ icon: Icon, tone, label, count = 0 }: { icon: LucideIcon; tone: string; label: string; count?: number }) {
  return (
    <div className="flex items-center gap-2 p-2 rounded-lg bg-secondary/30">
      <Icon className={`w-4 h-4 ${tone}`} />
      <span className="text-xs">{label}: {count}</span>
    </div>
  )
}

function MultimodalStatus({ document }: { document: ActiveDocument }) {
  if (document.current_step !== MULTIMODAL_STEP && !document.multimodal_status) return null
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2">
        <Brain className="w-4 h-4 text-agent" />
        <span className="text-sm font-medium">Multimodal Extraction</span>
      </div>
      <div className="grid grid-cols-3 gap-3">
        <Extracted icon={Table} tone="text-info" label="Tables" count={document.extracted_tables} />
        <Extracted icon={Calculator} tone="text-success" label="Formulas" count={document.extracted_formulas} />
        <Extracted icon={Image} tone="text-warning" label="Images" count={document.extracted_images} />
      </div>
    </div>
  )
}

export function ActiveRow({ document, index }: { document: ActiveDocument; index: number }) {
  const { progress, current_step: step, started_at: started } = document
  return (
    <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: index * ROW_DELAY_S }}>
      <Card className="glass-card">
        <CardContent className="p-4 space-y-4">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              <Zap className="w-8 h-8 shrink-0 text-info animate-pulse" />
              <div className="min-w-0">
                <h4 className="font-medium break-words">{document.filename}</h4>
                <p className="text-sm text-muted-foreground">
                  {started ? `Processing • Started ${dateValue(started, true)}` : 'Processing'}
                </p>
              </div>
            </div>
            <Badge variant="outline" className="text-info border-info">Processing</Badge>
          </div>
          {progress !== undefined && (
            <LiveProgressBar progress={progress} step={document.step_name} eta_seconds={document.eta_seconds} />
          )}
          {step !== undefined && <ProcessingSteps steps={STEPS} currentStep={step} />}
          <MultimodalStatus document={document} />
        </CardContent>
      </Card>
    </motion.div>
  )
}
