'use client'

/**
 * PRD-293 §4.2 — the System Settings container's sub-tabs, each mounted alone (§4.11: the container is gone).
 * Logging, Rate Limiting and Composio are the Platform sections Logging, Limits and Blocked actions. System &
 * Embeddings and the install's provider keys are Models' card "For the whole install"; the install's Voice and
 * Socials sub-tabs are those sections' cards (§4.9), and "Add a module" is Modules'. Each reads its own rows
 * (./use-system-settings.ts) and shows the read's failure with Retry, never an empty form. Prompts and Icons read
 * for themselves.
 */
import type { ComponentType, ReactNode } from 'react'
import { AlertCircle, Loader2 } from 'lucide-react'

import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import APIRateLimitingSettingsTab from '@/components/settings/APIRateLimitingSettingsTab'
import BackendAPIKeysSettingsTab from '@/components/settings/BackendAPIKeysSettingsTab'
import ComposioDenyListTab from '@/components/settings/ComposioDenyListTab'
import LLMModelsSettingsTab from '@/components/settings/LLMModelsSettingsTab'
import { AddModule } from '@/components/settings/modules/add-module'
import SocialsSettingsTab from '@/components/settings/SocialsSettingsTab'
import SystemLoggingSettingsTab from '@/components/settings/SystemLoggingSettingsTab'
import VoiceLiveArmingTab from '@/components/settings/VoiceLiveArmingTab'
import type { SettingsSectionId } from '@/lib/settings/sections'

import { FOR_THE_WHOLE_INSTALL, INSTALL_CARD_LINE } from './settings-copy'
import { categoryProps, useSystemSettings } from './use-system-settings'
import type { SystemSettingsState } from './use-system-settings'

const LOADING_INSTALL_SETTINGS = 'Loading system settings...'

/** The rows' read, then `children` with them; the read's failure with Retry in their place. */
function SystemSettingsBody({ children }: { readonly children: (state: SystemSettingsState) => ReactNode }) {
  const state = useSystemSettings()
  if (state.loading) {
    return (
      <div className="flex items-center justify-center p-8" role="status">
        <Loader2 className="h-8 w-8 animate-spin" aria-hidden="true" />
        <span className="ml-2">{LOADING_INSTALL_SETTINGS}</span>
      </div>
    )
  }
  if (state.error) {
    return (
      <Alert variant="destructive">
        <AlertCircle className="h-4 w-4" />
        <AlertDescription>
          {state.error}
          <Button variant="outline" size="sm" className="ml-2" onClick={() => void state.reload()}>
            Retry
          </Button>
        </AlertDescription>
      </Alert>
    )
  }
  return <>{children(state)}</>
}

/** §4.9: the operator's card on a workspace section, marked as applying to the whole install. */
export function InstallCard({ children }: { readonly children: ReactNode }) {
  return (
    <section
      aria-label={FOR_THE_WHOLE_INSTALL}
      data-testid="settings-install-card"
      className="space-y-4 rounded-lg border border-info/40 p-5"
    >
      <div className="space-y-1">
        <span className="inline-flex rounded-full bg-info/10 px-2.5 py-0.5 text-xs font-medium text-foreground">
          {FOR_THE_WHOLE_INSTALL}
        </span>
        <p className="text-sm text-muted-foreground">{INSTALL_CARD_LINE}</p>
      </div>
      {children}
    </section>
  )
}

export function LimitsBody() {
  return (
    <SystemSettingsBody>
      {(state) => <APIRateLimitingSettingsTab {...categoryProps(state, 'api_rate_limiting')} />}
    </SystemSettingsBody>
  )
}

export function LoggingBody() {
  return (
    <SystemSettingsBody>
      {(state) => <SystemLoggingSettingsTab {...categoryProps(state, 'system_logging')} />}
    </SystemSettingsBody>
  )
}

export function BlockedActionsBody() {
  return (
    <SystemSettingsBody>{(state) => <ComposioDenyListTab {...categoryProps(state, 'composio')} />}</SystemSettingsBody>
  )
}

/** Models' install card: System & Embeddings, then the install's provider keys. */
export function ModelsInstallCard() {
  return (
    <InstallCard>
      <SystemSettingsBody>
        {(state) => {
          const system = categoryProps(state, 'system_llm')
          const embeddings = categoryProps(state, 'embeddings')
          return (
            <LLMModelsSettingsTab
              systemSettings={system.settings}
              embeddingsSettings={embeddings.settings}
              onSaveSystem={system.onSave}
              onSaveEmbeddings={embeddings.onSave}
              onResetSystem={system.onReset}
              onResetEmbeddings={embeddings.onReset}
              saving={state.saving}
            />
          )
        }}
      </SystemSettingsBody>
      <BackendAPIKeysSettingsTab />
    </InstallCard>
  )
}

export function VoiceInstallCard() {
  return (
    <InstallCard>
      <SystemSettingsBody>{(state) => <VoiceLiveArmingTab {...categoryProps(state, 'voice')} />}</SystemSettingsBody>
    </InstallCard>
  )
}

export function SocialsInstallCard() {
  return (
    <InstallCard>
      <SystemSettingsBody>{(state) => <SocialsSettingsTab {...categoryProps(state, 'socials')} />}</SystemSettingsBody>
    </InstallCard>
  )
}

/** Modules' install card: adding a module's package, which reaches every workspace (PRD-288 D24). */
function ModulesInstallCard() {
  return (
    <InstallCard>
      <AddModule />
    </InstallCard>
  )
}

const INSTALL_CARDS: Partial<Readonly<Record<SettingsSectionId, ComponentType>>> = {
  models: ModelsInstallCard,
  modules: ModulesInstallCard,
  voice: VoiceInstallCard,
  socials: SocialsInstallCard,
}

/**
 * §4.1, §4.9: the open section's card "For the whole install", for the operator only, or nothing. What the operator
 * may do here follows from being the operator, never from the role in the open workspace, so the shell draws it
 * outside the read-only part of the section.
 */
export function SectionInstallCard({ id, isOperator }: { readonly id: SettingsSectionId; readonly isOperator: boolean }) {
  const Card = isOperator ? INSTALL_CARDS[id] : undefined
  return Card ? <Card /> : null
}
