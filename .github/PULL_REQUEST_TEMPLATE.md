## Summary

<!-- Briefly describe what this PR changes and why. -->

## Related Issue

<!-- Use `Closes #123` to auto-close an issue on merge, or `Refs #123`. -->
- Closes #

## Verification

- [ ] `QT_QPA_PLATFORM=offscreen uv run pytest -q` passes locally
- [ ] Updated both `src/livedeck/locales/en.yaml` and `ja.yaml` (if UI strings changed)
- [ ] Verified in isolated Developer Mode (`LIVEDECK_ENV=dev`) if UI/runtime behavior changed
