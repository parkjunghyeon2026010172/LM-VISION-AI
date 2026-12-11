# LM-VISION AI development rules
- Preserve the original CSV inputs, disclose synthetic datasets and never present simulated results as measured.
- Keep the model and physical safety controls independent. No real reactor diagnostics or control claims without validation.
- Maintain run-level separation of train, calibration and test datasets; no data leakage.
- Keep the local UI and documentation usable without API keys. Avoid uploading research data, credentials, caches or virtual environments.
- Run `python -m unittest discover -s tests -v` after modifying analysis code.
- Preserve the course template's .gitignore. Do not commit or push without the user's review.
