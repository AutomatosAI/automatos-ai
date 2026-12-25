'use client'

import * as React from 'react'
import { ChefHat, Settings, Cpu, Calendar, ChevronLeft, ChevronRight, Save, Loader2 } from 'lucide-react'
import { motion } from 'framer-motion'
import { useForm, FormProvider } from 'react-hook-form'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { PlaybookInputBuilder } from './playbook-input-builder'
import { PlaybookStepBuilder } from './playbook-step-builder'
import { PlaybookExecutionConfig } from './playbook-execution-config'
import { PlaybookScheduleConfig } from './playbook-schedule-config'
import { PlaybookPreviewPanel } from './playbook-preview-panel'
import { useStepVersions } from './playbook-step-versions'
import { usePlaybookForm } from '@/hooks/use-playbook-form'
import type { ReviewGate } from './review-gate/types'

const STEPS = [
  { id: 'basic', label: 'Basic Configuration', icon: ChefHat },
  { id: 'steps', label: 'Steps & Agents', icon: Cpu },
  { id: 'execution', label: 'Execution Settings', icon: Settings },
  { id: 'schedule', label: 'Scheduling & Triggers', icon: Calendar },
] as const

type StepId = (typeof STEPS)[number]['id']

export interface PlaybookFormValues {
  name: string
  description: string
  inputs: string
  outputs: string
  steps: Array<{
    step_id: string
    order: number
    agent_id: string
    prompt_template: string
    pass_to?: string
    error_handling: string
    pre_exec?: string
    /** As loaded: set only on a step that is not an agent step (`generate_document`); a new step has none. */
    type?: string
    /** PRD-298: absent when the step has no review gate. */
    review_gate?: ReviewGate
  }>
  execution_config: {
    mode: string
    max_retries: number
    timeout_per_step: number
    total_timeout: number
    auto_learning: boolean
    parallel_limit: number
    memory_isolation: string
  }
  schedule_config: {
    type: string
    cron_expression: string
    trigger_config: Record<string, unknown>
    webhook_id?: string
    /** False while the timer is off; absent means on. */
    enabled?: boolean
    /** The stored timer's zone, to say its times with; the editor does not change it. */
    timezone?: string
  }
}

/** One step as the Playbook form holds it. */
export type PlaybookFormStep = PlaybookFormValues['steps'][number]

/** What a new Playbook starts from. */
const BLANK_PLAYBOOK: PlaybookFormValues = {
  name: '',
  description: '',
  inputs: '{}',
  outputs: '{}',
  steps: [],
  execution_config: {
    mode: 'sequential',
    max_retries: 3,
    timeout_per_step: 120000,
    total_timeout: 600000,
    auto_learning: true,
    parallel_limit: 5,
    memory_isolation: 'shared',
  },
  schedule_config: {
    type: 'manual',
    cron_expression: '',
    trigger_config: {},
  },
}

interface CreatePlaybookModalProps {
  open: boolean
  onClose: () => void
  /** Told of each save. `staysOpen`: the editor stays up to show a new webhook address, so the caller keeps it open. */
  onSave?: (data: PlaybookFormValues, staysOpen?: boolean) => void
  initialData?: PlaybookFormValues
  recipeId?: string
  /** The stored Playbook's number, which its steps' versions are kept under (PRD-307). */
  playbookRowId?: number
  /** Called as the editor closes when a step's version went live in it: the stored Playbook changed without its Save. */
  onStepsChanged?: () => void
}

/** Whether the editor opened on a Playbook that already showed its webhook address. */
function hadAddress(initialData?: PlaybookFormValues): boolean {
  return initialData?.schedule_config.type === 'trigger' && !!initialData.schedule_config.webhook_id
}

/** The last step's button: save, update, or, once a new address is showing, Done. */
function saveLabel({ isSubmitting, hasSaved, isDone }: { isSubmitting: boolean; hasSaved: boolean; isDone: boolean }) {
  if (isSubmitting) return hasSaved ? 'Updating...' : 'Saving...'
  if (isDone) return 'Done'
  return hasSaved ? 'Update Playbook' : 'Save Playbook'
}

export function CreatePlaybookModal({
  open, onClose, onSave, initialData, recipeId, playbookRowId, onStepsChanged,
}: CreatePlaybookModalProps) {
  const [currentStep, setCurrentStep] = React.useState(0)
  const [inputsValid, setInputsValid] = React.useState(true)
  const { isSubmitting, lastSavedWebhookId, submitPlaybook, updatePlaybook } = usePlaybookForm(open)
  const isEditMode = !!recipeId
  /** The values as saved with a new webhook address; while the form still holds them, the button is Done. */
  const [savedValues, setSavedValues] = React.useState<string | null>(null)

  const methods = useForm<PlaybookFormValues>({ defaultValues: BLANK_PLAYBOOK })

  const stepVersions = useStepVersions({ playbookRowId, initialData, methods })
  const currentStepId = STEPS[currentStep].id

  // Watch form values to trigger re-renders
  const watchedName = methods.watch('name')
  const watchedSteps = methods.watch('steps')
  const watchedInputs = methods.watch('inputs')
  const watchedSchedule = methods.watch('schedule_config')
  const hasTrigger = !!(watchedSchedule?.trigger_config && Object.keys(watchedSchedule.trigger_config).length > 0)

  // Populate form when initialData is provided (edit mode)
  React.useEffect(() => {
    if (initialData && open) {
      methods.reset(initialData)
    }
  }, [initialData, open, methods])

  const canGoNext = React.useMemo(() => {
    const values = methods.getValues()
    switch (currentStepId) {
      case 'basic':
        return values.name.trim().length >= 3 && inputsValid
      case 'steps':
        return (
          values.steps.length > 0 &&
          values.steps.every((s) => s.agent_id)
        )
      case 'execution':
        return true
      case 'schedule':
        return true
      default:
        return false
    }
  }, [currentStepId, methods, inputsValid, watchedName, watchedSteps, watchedInputs])

  const handleNext = () => {
    if (currentStep < STEPS.length - 1) {
      setCurrentStep(currentStep + 1)
    }
  }

  const handleBack = () => {
    if (currentStep > 0) {
      setCurrentStep(currentStep - 1)
    }
  }

  const isDone = savedValues !== null && savedValues === JSON.stringify(methods.watch())
  const hasSaved = isEditMode || savedValues !== null

  const handleSave = async () => {
    if (isDone) return handleClose()
    const data = methods.getValues()
    const saved = (webhookId?: string) => {
      const addressIsNew = data.schedule_config.type === 'trigger' && !!webhookId && !hadAddress(initialData)
      onSave?.(data, addressIsNew)
      if (addressIsNew) setSavedValues(JSON.stringify(data))
      else handleClose()
    }
    if (isEditMode && recipeId) await updatePlaybook(recipeId, data, saved)
    else await submitPlaybook(data, saved)
  }

  const handleClose = () => {
    setCurrentStep(0)
    setSavedValues(null)
    // To the blank form by name: a bare reset goes back to the last Playbook that was edited.
    methods.reset(BLANK_PLAYBOOK)
    onClose()
    if (stepVersions.changed) onStepsChanged?.()
  }

  const isLastStep = currentStep === STEPS.length - 1

  return (
    <Dialog open={open} onOpenChange={handleClose}>
      <DialogContent size="xl">
        <DialogHeader className="border-b border-border/30 pb-4 flex-shrink-0">
          <DialogTitle className="flex items-center space-x-2">
            <ChefHat className="w-6 h-6 text-primary" />
            <span>{isEditMode ? 'Edit' : 'Create'} <span className="gradient-text">Playbook</span></span>
          </DialogTitle>
        </DialogHeader>

        <FormProvider {...methods}>
          <div className="flex gap-6">
            {/* Left: Form Content */}
            <div className="flex-1 min-w-0">
              {/* Step Tabs */}
              <Tabs value={currentStepId} className="space-y-6">
                <TabsList className="grid w-full grid-cols-4 bg-secondary/50">
                  {STEPS.map((step, index) => {
                    const Icon = step.icon
                    return (
                      <TabsTrigger
                        key={step.id}
                        value={step.id}
                        disabled={index > currentStep}
                        onClick={() => {
                          if (index <= currentStep) {
                            setCurrentStep(index)
                          }
                        }}
                        className="text-xs sm:text-sm gap-1.5"
                      >
                        <Icon className="w-3.5 h-3.5 hidden sm:block" />
                        <span className="hidden md:inline">{step.label}</span>
                        <span className="md:hidden">{index + 1}. {step.id === 'basic' ? 'Basic' : step.id === 'steps' ? 'Steps' : step.id === 'execution' ? 'Config' : 'Schedule'}</span>
                      </TabsTrigger>
                    )
                  })}
                </TabsList>

                {/* Step 1: Basic Configuration */}
                <TabsContent value="basic">
                  <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.3 }}
                    className="space-y-4"
                  >
                    <div className="glass-card rounded-2xl p-6 space-y-4">
                      <h3 className="text-sm font-semibold text-muted-foreground uppercase tracking-wider">Basic Information</h3>
                      <div>
                        <Label htmlFor="playbook-name">
                          Playbook Name <span className="text-red-400">*</span>
                        </Label>
                        <Input
                          id="playbook-name"
                          {...methods.register('name', { required: true, minLength: 3 })}
                          placeholder="My Playbook"
                          className="bg-secondary/50 rounded-2xl"
                        />
                        {watchedName.length > 0 && watchedName.length < 3 && (
                          <p className="text-xs text-[hsl(var(--destructive))] mt-1">Name must be at least 3 characters</p>
                        )}
                      </div>
                      <div>
                        <Label htmlFor="playbook-description">Description</Label>
                        <Textarea
                          id="playbook-description"
                          {...methods.register('description')}
                          placeholder="Describe what this Playbook does..."
                          className="bg-secondary/50 rounded-2xl min-h-[80px]"
                        />
                      </div>
                    </div>

                    <div className="glass-card rounded-2xl p-6 space-y-4">
                      <PlaybookInputBuilder
                        value={watchedInputs}
                        onChange={(val) => methods.setValue('inputs', val)}
                        onValidation={(valid) => setInputsValid(valid)}
                        hasTrigger={hasTrigger}
                      />
                    </div>
                  </motion.div>
                </TabsContent>

                {/* Step 2: Workflow Steps & Agents */}
                <TabsContent value="steps">
                  <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.3 }}
                    className="space-y-4"
                  >
                    <div className="glass-card rounded-2xl p-6">
                      <PlaybookStepBuilder versions={stepVersions.source} />
                    </div>
                  </motion.div>
                </TabsContent>

                {/* Step 3: Execution Settings */}
                <TabsContent value="execution">
                  <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.3 }}
                    className="space-y-4"
                  >
                    <PlaybookExecutionConfig />
                  </motion.div>
                </TabsContent>

                {/* Step 4: Scheduling & Triggers */}
                <TabsContent value="schedule">
                  <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.3 }}
                    className="space-y-4"
                  >
                    <PlaybookScheduleConfig webhookId={lastSavedWebhookId || (initialData?.schedule_config?.webhook_id as string | undefined)} />
                  </motion.div>
                </TabsContent>
              </Tabs>

              {/* Navigation Footer */}
              <div className="flex justify-between items-center mt-8 pt-6 border-t border-border/30">
                <Button variant="outline" onClick={handleClose}>
                  Cancel
                </Button>

                <div className="text-sm text-muted-foreground">
                  Step {currentStep + 1} of {STEPS.length}
                </div>

                <div className="flex gap-2">
                  {currentStep > 0 && (
                    <motion.div whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.98 }}>
                      <Button variant="outline" onClick={handleBack}>
                        <ChevronLeft className="w-4 h-4 mr-1" />
                        Back
                      </Button>
                    </motion.div>
                  )}

                  {!isLastStep ? (
                    <motion.div whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.98 }}>
                      <Button
                        variant="outline"
                        onClick={handleNext}
                        disabled={!canGoNext}
                      >
                        Next
                        <ChevronRight className="w-4 h-4 ml-1" />
                      </Button>
                    </motion.div>
                  ) : (
                    <motion.div whileHover={{ scale: isSubmitting ? 1 : 1.05 }} whileTap={{ scale: isSubmitting ? 1 : 0.95 }}>
                      <Button
                        onClick={handleSave}
                        disabled={isSubmitting}
                      >
                        {isSubmitting ? (
                          <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                        ) : (
                          <Save className="w-4 h-4 mr-2" />
                        )}
                        {saveLabel({ isSubmitting, hasSaved, isDone })}
                      </Button>
                    </motion.div>
                  )}
                </div>
              </div>
            </div>

            {/* Right: Preview Panel */}
            <div className="hidden lg:block w-72 flex-shrink-0 border-l border-border/20 pl-6 overflow-y-auto max-h-[calc(90vh-8rem)]">
              <PlaybookPreviewPanel />
            </div>
          </div>
        </FormProvider>
      </DialogContent>
    </Dialog>
  )
}
