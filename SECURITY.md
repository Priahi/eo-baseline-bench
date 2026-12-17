# Security

## Reporting

Report a vulnerability through GitHub Security Advisories:

https://github.com/Priahi/eo-baseline-bench/security/advisories/new

Include the version, the call you ran, and the effect you observed. Do not attach private imagery or credentials.

## What this package does

Evaluation reads local arrays and writes local tables. It does not open a network port.

`numpy.load` is called with `allow_pickle=False` for `.npz` archives and `.npy` chips. Chip paths are resolved and rejected when they leave the dataset directory.

`TimmEncoderAdapter(..., pretrained=True)` asks timm to download that model's published weights. The default is `pretrained=False`, which does not download a checkpoint. Review the model name before enabling downloads.

`TorchUNet` trains on the device you pass. The default is CPU.

## Secrets

Do not put tokens, account keys, or private imagery in issues, fixtures, or `meta.json`.
