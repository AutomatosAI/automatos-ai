/**
 * PRD-287 US-408: the words for a server key's allowed models on a key's row in Settings → API keys and in its edit dialog.
 * A key with no list names no model: each turn answers on the agent's own model (api/chat_server_key.py).
 */
import type { SdkApiKey } from "@/components/settings/api-keys/api-key-types";

export const EDIT_KEY_MODELS = "Edit allowed models";
export const KEY_MODELS_SAVED = "Allowed models saved";
export const KEY_MODELS_NONE = "None";
/** A public key's cell: only a server key's turns read a list. */
export const KEY_MODELS_NOT_USED = "Not used";
export const SAVE_KEY_MODELS = "Save";

/** "None", "1 model" or "N models" for a server key; "Not used" for any other key. */
export function keyModelsText(key: Pick<SdkApiKey, "key_type" | "model_allow_list">): string {
  if (key.key_type !== "server") return KEY_MODELS_NOT_USED;
  const count = key.model_allow_list?.length ?? 0;
  if (count === 0) return KEY_MODELS_NONE;
  return count === 1 ? "1 model" : `${count} models`;
}

/** The dialog's description, naming the key. */
export function editKeyModelsDescription(name: string): string {
  return `The models a request through ${name} may name. A change applies to the key's next request.`;
}
