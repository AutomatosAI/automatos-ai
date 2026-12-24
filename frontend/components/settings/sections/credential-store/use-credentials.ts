'use client'

/**
 * PRD-293 US-407 — the reads behind Settings → Credentials.
 *
 * - `useCredentialList`: every stored credential of the workspace (`GET /api/credentials/`, read page by page).
 *   A read that fails, or answers something that is not a list, is an error and never an empty list.
 * - `useCredentialTypes`: the types a credential can be added as (`GET /api/credentials/types`); the list draws
 *   a type's logo from it, and the add form its choices.
 * - `useCredentialDetail`: one credential's type and non-secret values. The read answers every value, secrets
 *   included; the secrets are dropped inside the query function, so only their names (which are set) are kept.
 */
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { useWorkspace } from '@/hooks/use-workspace'
import type { ApiHttpError } from '@/lib/api-client'
import {
  getCredential, getCredentialType, listCredentialTypes,
  type CredentialType,
} from '@/lib/api/credentials'
import { listAllCredentials } from '@/lib/api/list-all-credentials'

import { plainValues, setSecretNames, type CredentialRow, type CredentialWithData } from './credential-model'

const ROOT = ['credential-store'] as const

const listKey = (workspaceId: string | null) => [...ROOT, 'list', workspaceId] as const
const detailKey = (workspaceId: string | null, id: number) => [...ROOT, 'detail', workspaceId, id] as const
const typesKey = (workspaceId: string | null) => [...ROOT, 'types', workspaceId] as const

async function readAll(): Promise<CredentialRow[]> {
  return (await listAllCredentials({ active_only: true })) as CredentialRow[]
}

export function useCredentialList() {
  const { workspaceId } = useWorkspace()
  return useQuery<CredentialRow[], ApiHttpError>({ queryKey: listKey(workspaceId), queryFn: readAll, retry: false })
}

export function useCredentialTypes() {
  const { workspaceId, loading: workspaceLoading, error: workspaceError } = useWorkspace()
  return useQuery<CredentialType[], ApiHttpError>({
    queryKey: typesKey(workspaceId),
    enabled: !workspaceLoading,
    queryFn: async () => {
      if (workspaceError) throw new Error(workspaceError)
      if (!workspaceId) throw new Error('No active workspace found')
      const types = await listCredentialTypes({ active_only: true })
      if (!Array.isArray(types)) throw new Error('Unexpected answer from the credential types')
      return types
    },
    retry: false,
  })
}

export interface CredentialDetail {
  readonly type: CredentialType
  /** Non-secret values only (returned server-side under PRD-309 D3). */
  readonly values: Readonly<Record<string, unknown>>
  /** The names of the secret fields that hold a value. */
  readonly secretsSet: readonly string[]
  /** Storage/source kind (internal_encrypted | aws_secrets_manager | azure_key_vault). */
  readonly sourceKind: string
  /** Non-secret external vault reference metadata when sourceKind != internal_encrypted. */
  readonly externalSourceConfig: Readonly<Record<string, unknown>> | null
  /** Server-computed workspace resources referencing this credential. */
  readonly usedBy?: readonly { readonly kind?: string; readonly id?: string; readonly name: string; readonly href?: string | null }[]
}

async function readDetail(id: number): Promise<CredentialDetail> {
  const full = (await getCredential(id)) as CredentialWithData
  const type = await getCredentialType(full.credential_type_id)
  const hasServerSplit = full.plain_fields !== undefined || full.secrets_set !== undefined
  const data = full.credential_data ?? {}
  return {
    type,
    values: hasServerSplit ? (full.plain_fields ?? {}) : plainValues(type.schema_definition, data),
    secretsSet: hasServerSplit ? (full.secrets_set ?? []) : setSecretNames(type.schema_definition, data),
    sourceKind: full.source_kind ?? 'internal_encrypted',
    externalSourceConfig: full.external_source_config ?? null,
    usedBy: full.used_by,
  }
}

export function useCredentialDetail(id: number) {
  const { workspaceId } = useWorkspace()
  return useQuery<CredentialDetail, ApiHttpError>({ queryKey: detailKey(workspaceId, id), queryFn: () => readDetail(id), retry: false })
}

/** Reads the list and the opened credential again after a change. */
export function useRefreshCredentials() {
  const client = useQueryClient()
  return () => client.invalidateQueries({ queryKey: ROOT })
}
