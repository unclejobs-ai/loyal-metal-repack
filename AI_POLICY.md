# AI Policy

`loyal-metal-repack` deals with binary GGUF weight conversion where a single bit error silently corrupts model outputs.

## Core Rules
1. **Humans read and verify every PR.** Every pull request, issue, and security report is reviewed by a human maintainer.
2. **Bit-exact verification is mandatory.** Any change touching quantization/repacking math must pass `make test` (`0.000000` max error against reference dequantization) and report real Apple Silicon benchmark numbers.
3. **No unverified third-party GGUF links or binary blobs.** Only reference official upstream repositories with verified `SHA-256` checksums (`LoyalAI/loyal-6gb`).
4. **Only invited collaborators may trigger autonomous agents** on issues or pull requests.
