
/**
 * React Hook for Skills API
 * =========================
 * 
 * Custom hook for interacting with PRD-22 Skills API endpoints.
 */

import { useState, useCallback } from 'react';
import { toast } from 'sonner'
import { apiClient } from '@/lib/api-client';

function getSkillsApiBase(): string {
  const base = apiClient.getBaseUrl();
  return base ? `${base}/api/v1/skills` : '/api/v1/skills';
}

function getWorkspaceSkillsBase(workspaceId: string): string {
  const base = apiClient.getBaseUrl();
  const root = base ? `${base}/api/workspaces` : '/api/workspaces';
  return `${root}/${workspaceId}/skills`;
}

export interface ScannerFinding {
  type: string;
  severity: 'critical' | 'high' | 'medium' | 'low' | string;
  line: number;
  description: string;
  matched_text: string;
}

export interface WorkspaceSkillContent {
  skill_id: number;
  name: string;
  description: string | null;
  category: string | null;
  tags: string[];
  skill_version: string | null;
  skill_source: string | null;
  content: string;
  origin: 'workspace' | 'marketplace';
  forked_from_skill_id: number | null;
  editable: boolean;
}

export interface CreateSkillPayload {
  name: string;
  content: string;
  description?: string;
  category?: string;
  tags?: string[];
  skill_type?: string;
  acknowledge_warnings?: boolean;
}

export interface UpdateSkillPayload {
  content: string;
  description?: string;
  category?: string;
  tags?: string[];
  acknowledge_warnings?: boolean;
}

export interface SkillSaveResult {
  success: true;
  skill_id: number;
  forked?: boolean;
  forked_from_skill_id?: number;
  agents_migrated?: number;
  warnings: ScannerFinding[];
}

export class SkillScanError extends Error {
  status: 'blocked' | 'warnings';
  findings: ScannerFinding[];
  constructor(status: 'blocked' | 'warnings', message: string, findings: ScannerFinding[]) {
    super(message);
    this.name = 'SkillScanError';
    this.status = status;
    this.findings = findings;
  }
}

async function fetchWithAuth(url: string, init?: RequestInit): Promise<Response> {
  const auth = await apiClient.getAuthHeaders();
  return fetch(url, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...auth, ...(init?.headers as Record<string, string>) }
  });
}

export function useSkillsApi() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // =========================================================================
  // Agent-Skill Assignment
  // =========================================================================

  const assignSkillsToAgent = useCallback(async (
    agentId: number,
    skillIds: number[],
    replace: boolean = false
  ): Promise<boolean> => {
    setLoading(true);
    setError(null);
    
    try {
      const response = await fetchWithAuth(
        `${getSkillsApiBase()}/agents/${agentId}/skills?replace=${replace}`,
        {
          method: 'POST',
          body: JSON.stringify(skillIds)
        }
      );

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Failed to assign skills');
      }

      toast('Skills Assigned', { description: `Successfully assigned ${skillIds.length} skills to agent` });

      return true;
    } catch (err: any) {
      setError(err.message);
      toast.error('Assignment Failed', { description: err.message });
      return false;
    } finally {
      setLoading(false);
    }
  }, [toast]);

  // =========================================================================
  // Workspace Skill Editor (PRD: User-editable workspace skills)
  // =========================================================================

  const listWorkspaceSkills = useCallback(async (workspaceId: string) => {
    setError(null);
    const response = await fetchWithAuth(`${getWorkspaceSkillsBase(workspaceId)}`);
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(detail || 'Failed to load workspace skills');
    }
    const json = await response.json();
    return {
      items: (json.items ?? []) as Array<{
        skill_id: number;
        name: string;
        description: string | null;
        category: string | null;
        skill_version: string | null;
        tags: string[] | null;
        estimated_tokens: number;
        skill_source: string | null;
        enabled_at: string | null;
        origin: 'marketplace' | 'workspace';
        forked_from_skill_id: number | null;
        assigned_agent_count: number;
      }>,
      marketplace_total: (json.marketplace_total ?? 0) as number,
    };
  }, []);

  const getWorkspaceSkillContent = useCallback(async (
    workspaceId: string,
    skillId: number,
  ): Promise<WorkspaceSkillContent> => {
    setError(null);
    const response = await fetchWithAuth(`${getWorkspaceSkillsBase(workspaceId)}/${skillId}/content`);
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(detail || 'Failed to load skill content');
    }
    return response.json();
  }, []);

  const _parseSaveResponse = async (response: Response): Promise<SkillSaveResult> => {
    if (response.ok) {
      return response.json();
    }
    const text = await response.text();
    let parsed: any = null;
    try { parsed = JSON.parse(text); } catch { /* not JSON */ }
    const detail = parsed?.detail;
    if (response.status === 422 && detail && typeof detail === 'object' && 'status' in detail) {
      throw new SkillScanError(
        detail.status,
        detail.message || 'Skill failed security scan',
        detail.findings || [],
      );
    }
    throw new Error(typeof detail === 'string' ? detail : (parsed?.message || 'Failed to save skill'));
  };

  const createWorkspaceSkill = useCallback(async (
    workspaceId: string,
    payload: CreateSkillPayload,
  ): Promise<SkillSaveResult> => {
    setLoading(true);
    setError(null);
    try {
      const response = await fetchWithAuth(`${getWorkspaceSkillsBase(workspaceId)}/create`, {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      const result = await _parseSaveResponse(response);
      toast('Skill created', { description: `'${payload.name}' added to your workspace.` });
      return result;
    } catch (err: any) {
      if (!(err instanceof SkillScanError)) {
        setError(err.message);
        toast.error('Save failed', { description: err.message });
      }
      throw err;
    } finally {
      setLoading(false);
    }
  }, [toast]);

  const updateWorkspaceSkill = useCallback(async (
    workspaceId: string,
    skillId: number,
    payload: UpdateSkillPayload,
  ): Promise<SkillSaveResult> => {
    setLoading(true);
    setError(null);
    try {
      const response = await fetchWithAuth(`${getWorkspaceSkillsBase(workspaceId)}/${skillId}`, {
        method: 'PATCH',
        body: JSON.stringify(payload),
      });
      const result = await _parseSaveResponse(response);
      toast(result.forked ? 'Skill forked & saved' : 'Skill saved', { description: result.forked
          ? `Created your workspace copy. ${result.agents_migrated ?? 0} agent assignment(s) migrated.`
          : 'Your changes are live.' });
      return result;
    } catch (err: any) {
      if (!(err instanceof SkillScanError)) {
        setError(err.message);
        toast.error('Save failed', { description: err.message });
      }
      throw err;
    } finally {
      setLoading(false);
    }
  }, [toast]);

  const deleteWorkspaceSkill = useCallback(async (
    workspaceId: string,
    skillId: number,
  ): Promise<boolean> => {
    setLoading(true);
    setError(null);
    try {
      const response = await fetchWithAuth(`${getWorkspaceSkillsBase(workspaceId)}/${skillId}/owned`, {
        method: 'DELETE',
      });
      if (!response.ok) {
        const text = await response.text();
        throw new Error(text || 'Failed to delete skill');
      }
      toast('Skill deleted');
      return true;
    } catch (err: any) {
      setError(err.message);
      toast.error('Delete failed', { description: err.message });
      return false;
    } finally {
      setLoading(false);
    }
  }, [toast]);

  const disableWorkspaceSkill = useCallback(async (
    workspaceId: string,
    skillId: number,
  ): Promise<boolean> => {
    setLoading(true);
    setError(null);
    try {
      const response = await fetchWithAuth(`${getWorkspaceSkillsBase(workspaceId)}/${skillId}`, {
        method: 'DELETE',
      });
      if (!response.ok) {
        const text = await response.text();
        throw new Error(text || 'Failed to remove skill from workspace');
      }
      toast('Skill removed from workspace');
      return true;
    } catch (err: any) {
      setError(err.message);
      toast.error('Remove failed', { description: err.message });
      return false;
    } finally {
      setLoading(false);
    }
  }, [toast]);

  return {
    loading,
    error,
    // Agent-skill assignment
    assignSkillsToAgent,
    // Workspace skill editor
    listWorkspaceSkills,
    getWorkspaceSkillContent,
    createWorkspaceSkill,
    updateWorkspaceSkill,
    deleteWorkspaceSkill,
    disableWorkspaceSkill,
  };
}
