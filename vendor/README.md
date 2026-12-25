# Bundled release sources

The npm build uses the Neural Commits Bridge 0.4.2 source archive from
[robit-man/neural-commits-bridge](https://github.com/robit-man/neural-commits-bridge), commit
`debdab8080db6dcdfa1e3d7eb9823572726b0f33`. The archive includes the upstream MIT license.
The source commit and archive checksum are pinned in `scripts/build-npm.py`.
This makes the package build reproducible from a Freehand checkout while the bridge revision is local.

To refresh the archive from an audited bridge checkout, use `git archive --format=tar` with a
`neural-commits-bridge-VERSION/` prefix and the paths `LICENSE MANIFEST.in README.md pyproject.toml src tools/detokenize-gguf.c`.
Pass the result through `gzip -n` and update the source commit and SHA-256 pins.
