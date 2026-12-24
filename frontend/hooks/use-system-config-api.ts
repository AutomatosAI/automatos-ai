/**
 * System Configuration API hooks
 * Provides React Query integration for system configuration endpoints
 */

import { useQuery } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'

// Query keys for React Query
export const systemConfigQueryKeys = {
  health: ['system', 'health'] as const,
  config: ['system', 'config'] as const,
  configKey: (key: string) => ['system', 'config', key] as const,
}

// ============= QUERY HOOKS =============

// Get active icon style (e.g. "default", "core-line-orange", "core-line-blue")
export function useIconStyle() {
  return useQuery({
    queryKey: systemConfigQueryKeys.configKey('active_icon_style'),
    queryFn: async () => {
      try {
        const data = await apiClient.getSystemConfigKey('active_icon_style') as { config_value?: unknown } | null;
        // config_value is JSONB — the API has been returning an object on
        // some installs, which stringified to "[object Object]" in the
        // icon URL (=> 404 floods). Only trust string values.
        const value = data?.config_value
        return typeof value === 'string' && value.length > 0 ? value : 'default'
      } catch {
        return 'default';
      }
    },
    staleTime: 5 * 60 * 1000,
    refetchOnWindowFocus: false,
  })
}

// Get system icon mappings specifically. `enabled` false asks nothing: a signed-out Marketplace
// visitor can't read the system config, and its cards fall back to their own icons (PRD-270 §5.7).
export function useSystemIcons(enabled: boolean = true) {
  return useQuery({
    enabled,
    queryKey: systemConfigQueryKeys.configKey('system_icon_mappings'),
    queryFn: async () => {
      try {
        const data = await apiClient.getSystemConfigKey('system_icon_mappings');
        const mappings = data?.config_value || {};
        // Migrate legacy key: communication_agent → communication
        if (mappings['communication_agent'] && !mappings['communication']) {
          mappings['communication'] = mappings['communication_agent'];
        }
        return mappings;
      } catch (err) {
        // If it doesn't exist yet, just return empty mappings
        console.warn('System icon mappings not configured yet');
        return {};
      }
    },
    staleTime: 5 * 60 * 1000, // 5 minutes (rarely changes)
    refetchOnWindowFocus: false,
  })
}
