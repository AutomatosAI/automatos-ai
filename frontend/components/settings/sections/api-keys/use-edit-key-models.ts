"use client";

/**
 * PRD-287 US-408: changing a server key's allowed models after the key is made, through
 * `PATCH /api/api-keys/{id}` (orchestrator/api/api_keys.py). The route is gated as creating a key is
 * (`workspace:manage`, then a sign-in from the last few minutes in SaaS), so it is called through
 * `useStepUp`: a refusal opens Clerk's "confirm it's you" and the save is sent once more. An empty list
 * is sent as null, which clears it. A refusal's own sentence stays in the dialog.
 */
import { useState } from "react";
import { toast } from "sonner";
import type { ModelRoute } from "@/components/models/model-types";
import { apiClient } from "@/lib/api-client";
import { themeErrorMessage, useStepUp } from "@/lib/theme-host/api";
import type { SdkApiKey } from "@/components/settings/api-keys/api-key-types";
import { KEY_MODELS_SAVED } from "./key-models-copy";

interface KeyModelsChange {
  id: string;
  model_allow_list: ModelRoute[] | null;
}

function patchKeyModels({ id, model_allow_list }: KeyModelsChange) {
  return apiClient.patch<SdkApiKey>(`/api/api-keys/${id}`, { model_allow_list });
}

/**
 * The key whose list is being changed (`target`, null while the dialog is closed), the list as chosen so far
 * (`draft`), and `save`, which sends it, closes the dialog and reloads the keys through `refresh`.
 */
export function useEditKeyModels(refresh: () => Promise<void>) {
  const [target, setTarget] = useState<SdkApiKey | null>(null);
  const [draft, setDraft] = useState<ModelRoute[]>([]);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const saveModels = useStepUp(patchKeyModels);

  function open(key: SdkApiKey) {
    setTarget(key);
    setDraft([...(key.model_allow_list ?? [])]);
    setError(null);
  }

  function close() {
    setTarget(null);
    setError(null);
  }

  async function save() {
    if (!target) return;
    setSaving(true);
    setError(null);
    try {
      await saveModels({ id: target.id, model_allow_list: draft.length > 0 ? draft : null });
      close();
      await refresh();
      toast.success(KEY_MODELS_SAVED);
    } catch (err) {
      // The route's own sentence, the closed confirmation, or "couldn't confirm it's you".
      setError(themeErrorMessage(err));
      console.error("[settings/api-keys] allowed models not saved:", err);
    } finally {
      setSaving(false);
    }
  }

  return { target, draft, setDraft, saving, error, open, close, save };
}

export type EditKeyModels = ReturnType<typeof useEditKeyModels>;
