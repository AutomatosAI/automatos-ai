'use client'

/**
 * PRD-293 US-403 (PRD-233 S6) — what the local edition's Profile reads and saves: the operator's profile,
 * `GET /api/profile`, and its partial save, `PUT /api/profile` (the changed fields only).
 *
 * The section reads it under a key of its own, so a failed read shows as the failed card with Retry and the form
 * is never drawn over nothing. After a save the section keeps the profile the server answered with.
 */
import { useCallback } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { apiClient } from '@/lib/api-client'
import type { ProfileResponse, ProfileUpdateRequest } from '@/lib/api-client'
import { FAILED_DETAIL } from './copy'
import { refusalToShow } from './profile-fields'

export const PROFILE_READ_KEY = ['settings', 'profile'] as const

export interface ProfileRead {
  readonly read: SectionRead
  /** Undefined until read. */
  readonly profile: ProfileResponse | undefined
  /** Sends the changed fields; rejects with the server's sentence when it refused them. */
  save(changes: ProfileUpdateRequest): Promise<void>
}

export function useProfileRead(): ProfileRead {
  const client = useQueryClient()
  const profile = useQuery({
    queryKey: PROFILE_READ_KEY,
    queryFn: () => apiClient.getProfile(),
    refetchOnWindowFocus: false,
  })
  const save = useCallback(async (changes: ProfileUpdateRequest) => {
    try {
      const saved = await apiClient.updateProfile(changes)
      client.setQueryData(PROFILE_READ_KEY, saved)
    } catch (error) {
      throw refusalToShow(error)
    }
  }, [client])
  return { read: sectionReadOf([profile], FAILED_DETAIL), profile: profile.data, save }
}
