# AGENTS.md

## Build & release

- Run `swift build` once a change is complete, not after every intermediate edit. Run `swift test` before committing a sync.
- Never reuse a pi-ai version number as an LLMKit release tag; tag releases by date as `YYYY.M.D` with no zero padding.

## Syncing with pi-ai

- With each upstream update, add at least one meaningful test case that fills a gap in existing coverage. It can cover existing behavior; it need not exercise a change in that update. Extend an existing test when appropriate.
- Keep only the current upstream snapshot in the git-ignored `vendor/` folder (`vendor/pi-mono` updated in place via git, `vendor/pi-ai` replaced in place on each sync):

  ```sh
  git clone https://github.com/badlogic/pi-mono vendor/pi-mono   # later: git -C vendor/pi-mono pull --tags
  git -C vendor/pi-mono diff <ported tag> HEAD -- packages/ai/src

  rm -rf vendor/pi-ai && mkdir -p vendor/pi-ai && (cd vendor/pi-ai && npm pack @earendil-works/pi-ai@<version> && tar xzf *.tgz && rm -f *.tgz)
  Scripts/sync-catalog.py vendor/pi-ai/package/dist/providers/data
  ```

- Port upstream changes file-for-file: adapters under `Sources/LLMKit/API/` mirror `packages/ai/src/api/`, and login flows under `Sources/LLMKit/Auth/Providers/` mirror `packages/ai/src/auth/oauth/`, keeping upstream's constants and error messages.
- Update `ClientIdentity.portedPiAIVersion` when porting adapter code, and record the ported `pi-mono` tag in `README.md` ("Versioning") so the next sync can diff from it.
- Pass `--refresh-builtin` to `Scripts/sync-catalog.py` to regenerate `models.json.deflate` when an adapter fix relies on new `compat` or `thinkingLevelMap` values, when new Copilot models need login-time enablement, or when shipping important model changes for offline use. Add any provider missing from models.dev to `PROVIDER_OVERRIDES` in `Scripts/sync-catalog.py`.
