"use client";

/**
 * Settings › API keys: lists the workspace's API keys (public and server), creates one (under step-up,
 * PRD-261 A-07f), shows its secret once and revokes keys; an owner or admin changes a server key's allowed
 * models (PRD-287 US-408). The pieces live in ./api-keys/.
 */
import { useState } from "react";
import { canManageThemes } from "@/components/settings/themes/theme-labels";
import { useWorkspaceOptional } from "@/components/workspace-provider";
import { ApiKeysHeaderCard, ApiKeysListCard } from "./api-keys/api-keys-list";
import { CreateKeyDialog } from "./api-keys/create-key-dialog";
import { CreatedKeyDialog } from "./api-keys/created-key-dialog";
import { EditKeyModelsDialog } from "./api-keys/edit-key-models-dialog";
import { RevokeKeyDialog } from "./api-keys/revoke-key-dialog";
import { useApiKeys, useRevokeKey } from "./api-keys/use-api-keys";
import { useEditKeyModels } from "./api-keys/use-edit-key-models";

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

/** The API keys manager: the key list and its create, created-key and revoke dialogs. */
export function ApiKeyManager() {
  // Key list state
  const { keys, isLoading, error, fetchKeys } = useApiKeys();

  // Create dialog state
  const [createOpen, setCreateOpen] = useState(false);

  // Key created success dialog
  const [createdKey, setCreatedKey] = useState<string | null>(null);

  // Revoke confirmation
  const { revokeTarget, setRevokeTarget, revokeLoading, handleRevoke } = useRevokeKey(fetchKeys);

  // A server key's allowed models (PRD-287 US-408): changed by owners and admins, as the route's
  // `workspace:manage` gate allows (the rule Settings › Appearance and Models use).
  const canManage = canManageThemes(useWorkspaceOptional()?.workspace?.role);
  const editModels = useEditKeyModels(fetchKeys);

  // ---------------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------------

  return (
    <div className="space-y-6">
      {/* Header */}
      <ApiKeysHeaderCard onCreate={() => setCreateOpen(true)} />

      {/* Key List */}
      <ApiKeysListCard
        keys={keys}
        isLoading={isLoading}
        error={error}
        onRetry={fetchKeys}
        onCreate={() => setCreateOpen(true)}
        onRevoke={setRevokeTarget}
        onEditModels={canManage ? editModels.open : undefined}
      />

      <EditKeyModelsDialog edit={editModels} />

      {/* ------------------------------------------------------------------ */}
      {/* Create Key Dialog                                                   */}
      {/* ------------------------------------------------------------------ */}
      <CreateKeyDialog
        open={createOpen}
        setOpen={setCreateOpen}
        onCreated={setCreatedKey}
        refresh={fetchKeys}
      />

      {/* ------------------------------------------------------------------ */}
      {/* Key Created Success Dialog                                          */}
      {/* ------------------------------------------------------------------ */}
      <CreatedKeyDialog
        createdKey={createdKey}
        onClose={() => setCreatedKey(null)}
      />

      {/* ------------------------------------------------------------------ */}
      {/* Revoke Confirmation Dialog                                          */}
      {/* ------------------------------------------------------------------ */}
      <RevokeKeyDialog
        revokeTarget={revokeTarget}
        setRevokeTarget={setRevokeTarget}
        revokeLoading={revokeLoading}
        handleRevoke={handleRevoke}
      />
    </div>
  );
}
