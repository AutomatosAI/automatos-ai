"use client";

/**
 * PRD-287 US-408: "Edit allowed models" for a server key. The several-at-once form (`AllowedModelsField`)
 * changes the list; Save sends it through `PATCH /api/api-keys/{id}` (`useEditKeyModels`). A refusal's own
 * sentence is shown here, and the dialog stays open.
 */
import { Loader2 } from "lucide-react";
import { AllowedModelsField } from "@/components/models/allowed-models-field";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { KEY_MODELS_EMPTY, KEY_MODELS_HELP, KEY_MODELS_LABEL } from "./create-key-fields";
import { EDIT_KEY_MODELS, SAVE_KEY_MODELS, editKeyModelsDescription } from "./key-models-copy";
import type { EditKeyModels } from "./use-edit-key-models";

/** Open while `edit.target` is set; Cancel or closing the dialog keeps the key's list as it was. */
export function EditKeyModelsDialog({ edit }: { edit: EditKeyModels }) {
  const { target, draft, setDraft, saving, error, close, save } = edit;
  return (
    <Dialog
      open={!!target}
      onOpenChange={(open) => {
        if (!open) close();
      }}
    >
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>{EDIT_KEY_MODELS}</DialogTitle>
          <DialogDescription>{editKeyModelsDescription(target?.name ?? "")}</DialogDescription>
        </DialogHeader>
        <AllowedModelsField
          label={KEY_MODELS_LABEL}
          description={KEY_MODELS_HELP}
          emptyText={KEY_MODELS_EMPTY}
          value={draft}
          onChange={setDraft}
          disabled={saving}
        />
        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        )}
        <DialogFooter>
          <Button variant="outline" onClick={close} disabled={saving}>
            Cancel
          </Button>
          <Button onClick={save} disabled={saving}>
            {saving && <Loader2 className="h-4 w-4 mr-2 animate-spin" />}
            {SAVE_KEY_MODELS}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
