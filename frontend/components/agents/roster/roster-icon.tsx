'use client'

/**
 * The Roster's agent icon and model chip, moved unchanged from `agent-roster.tsx`: the host's icon for the
 * agent's category when it has one, else a plain icon by category or type, in that category's colour.
 */
import type { LucideIcon } from 'lucide-react'
import {
  BarChart3, Bot, Calculator, Cloud, Headphones, PenTool, Share2, Shield, ShoppingBag, Terminal, UserCircle,
  Users, Wrench, Zap,
} from 'lucide-react'

import { PremiumIcon } from '@/components/shared'
import type { PageAgent } from '../page/agent-page-types'

const CATEGORY_ICONS: Readonly<Record<string, LucideIcon>> = {
  'Personal Assistant': UserCircle,
  'Customer Support': Headphones,
  DevOps: Terminal,
  'Social Media': Share2,
  Accounting: Calculator,
  'E-commerce': ShoppingBag,
  'Content Creation': PenTool,
  HR: Users,
  'Data Analysis': BarChart3,
  Custom: Bot,
  specialized: Bot,
  general: Wrench,
}

const TYPE_ICONS: Readonly<Record<string, LucideIcon>> = {
  code_architect: Terminal,
  security_expert: Shield,
  performance_optimizer: Zap,
  data_analyst: BarChart3,
  infrastructure_manager: Cloud,
  custom: Bot,
  devops: Terminal,
  support: Headphones,
  assistant: UserCircle,
}

const CATEGORY_COLOURS: Readonly<Record<string, string>> = {
  'Personal Assistant': 'text-[hsl(var(--info))]',
  'Customer Support': 'text-[hsl(var(--success))]',
  DevOps: 'text-[hsl(var(--agent))]',
  'Social Media': 'text-primary',
  Accounting: 'text-[hsl(var(--warning))]',
  'E-commerce': 'text-[hsl(var(--info))]',
  'Content Creation': 'text-[hsl(var(--agent))]',
  HR: 'text-[hsl(var(--success))]',
  'Data Analysis': 'text-[hsl(var(--destructive))]',
  Custom: 'text-primary',
}

const TYPE_COLOURS: Readonly<Record<string, string>> = {
  code_architect: 'text-[hsl(var(--agent))]',
  security_expert: 'text-[hsl(var(--destructive))]',
  performance_optimizer: 'text-[hsl(var(--warning))]',
  data_analyst: 'text-[hsl(var(--destructive))]',
  infrastructure_manager: 'text-[hsl(var(--info))]',
  custom: 'text-primary',
  devops: 'text-[hsl(var(--agent))]',
  support: 'text-[hsl(var(--success))]',
  assistant: 'text-[hsl(var(--info))]',
}

const DEFAULT_COLOUR = 'text-primary'

const MODEL_NAMES: Readonly<Record<string, string>> = {
  'gpt-4': 'GPT-4',
  'gpt-4-turbo': 'GPT-4 Turbo',
  'gpt-4-turbo-preview': 'GPT-4 Turbo',
  'gpt-3.5-turbo': 'GPT-3.5',
  'claude-3-opus-20240229': 'Claude 3 Opus',
  'claude-3-sonnet-20240229': 'Claude 3 Sonnet',
  'claude-3-haiku-20240307': 'Claude 3 Haiku',
}
const MODEL_FALLBACK = 'GPT-4'

export type ProviderTone = 'purple' | 'success' | 'info' | 'warning' | 'primary'

const PROVIDER_TONES: Readonly<Record<string, ProviderTone>> = {
  anthropic: 'purple',
  openai: 'success',
  google: 'info',
  azure: 'info',
  huggingface: 'warning',
  aws_bedrock: 'primary',
  bedrock: 'primary',
}

/** The icon mappings key an agent is known by: its marketplace category, its stored category, or its type. */
export type IconMappings = Readonly<Record<string, string>>

function text(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

/** The host's icon name for this agent, or null for the plain icon. */
export function premiumIconOf(agent: PageAgent, mappings: IconMappings): string | null {
  const category = text(agent.configuration?.category)
  return agent.premium_icon
    || mappings[agent.marketplace_category ?? '']
    || mappings[category]
    || mappings[agent.agent_type]
    || null
}

function iconColourOf(agent: PageAgent): string {
  const category = agent.marketplace_category ?? ''
  return CATEGORY_COLOURS[category] ?? TYPE_COLOURS[agent.agent_type] ?? DEFAULT_COLOUR
}

function plainIconOf(agent: PageAgent): LucideIcon {
  const category = agent.marketplace_category ?? ''
  return CATEGORY_ICONS[category] ?? TYPE_ICONS[agent.agent_type] ?? Bot
}

/** The stored model's short name ("Claude 3 Opus"), as the Roster has always shown it. */
export function modelNameOf(agent: PageAgent): string {
  const modelId = text(agent.agent_model_config?.model_id)
  if (!modelId) return MODEL_FALLBACK
  return MODEL_NAMES[modelId] ?? modelId.split('-')[0].toUpperCase()
}

export function providerToneOf(agent: PageAgent): ProviderTone {
  return PROVIDER_TONES[text(agent.agent_model_config?.provider).toLowerCase()] ?? 'info'
}

export interface RosterIconProps {
  readonly agent: PageAgent
  readonly mappings: IconMappings
  /** The host icon's pixels: 36 on a list row, 40 on a card. */
  readonly size: number
  /** The plain icon's size classes: `w-8 h-8` on a list row, `w-10 h-10` on a card. */
  readonly plainSize: string
}

export function RosterIcon({ agent, mappings, size, plainSize }: RosterIconProps) {
  const colour = iconColourOf(agent)
  const premium = premiumIconOf(agent, mappings)
  if (premium) return <PremiumIcon name={premium} size={size} className={`shrink-0 ${colour}`} />
  const Plain = plainIconOf(agent)
  return <Plain className={`${plainSize} shrink-0 ${colour}`} aria-hidden="true" />
}
