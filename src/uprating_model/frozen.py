"""Verify the validated modules before fitting (REGISTRATION.md, Checks before any fit)."""

import hashlib
from pathlib import Path

FROZEN = {
    "src/uprating_model/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "src/uprating_model/beta.py": "0487896f551467c886d8083b1de84e637731b18ec97e68058ee272026d182e75",
    "src/uprating_model/diagnostics.py": "43bc109b253dd58b427105f7eb618e481b8ae710342567d10a68db1f857c7617",
    "src/uprating_model/env.py": "6cb41b5bb2893463e07b4123844bd717e4e2fe007578c8f5b3631bf9de3a3ef8",
    "src/uprating_model/gates/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "src/uprating_model/gates/diagnostics.py": "86a694126b33185f8f0f04b9d4cb9bcb0c92fe3db8a447589cf6fb13ab4cc331",
    "src/uprating_model/gates/generator.py": "b6f1f7ef11d40b343c58930eb68447133e3f97c31980b7bcea9f0d5d6c6f3cb9",
    "src/uprating_model/gates/inputs.py": "0113357e82030c004e1731664c22e10d300dfab50908ec22a7d749320346b3ca",
    "src/uprating_model/gates/models.py": "d060e7adaa6f78d9716cc8766f2aa28aaa2907d08a9906cc46c6a83404a9cf27",
    "src/uprating_model/gates/reference.py": "6b0e97afa8ed2fe242a772d73e98152a50a6ae370e44bd424dfc3c051600cc45",
    "src/uprating_model/generator.py": "393f336878961552beb8e0a5335622a7f030d8b37e70423c55d2f1f4348e98f8",
    "src/uprating_model/inputs.py": "47b9a2c97e2c5da7e03dcb7cdc80ff7fc5a8786eab3313aa30bf136cc8350fff",
    "src/uprating_model/likelihood.py": "5407a7f8f8faf3391df61ef0abef685c84a8803bc58b4dbd0669f551aaa6da5d",
    "src/uprating_model/params.py": "d336fc3d2c7564f9a21915f9310500d82c94e86c05c24d3e4a83d74fef60f3bd",
    "src/uprating_model/posterior.py": "f89fd6d2b51200d6017ba0ceedce2e1d258873a9b9f5de3af80eed056b828a98",
    "src/uprating_model/runs.py": "bbe10b0a1506155ba7040e2ad42e70e3c309728f8922fe1c951717d6e799b0f0",
    "src/uprating_model/sampler.py": "4c2effa106a9ab9e45295d4e7f815c1d0af2c6a129c317cb73151974d8503e80",
    "src/uprating_model/sbc.py": "008af39c2c2efe442c7e8ca217e28d3e3c4ea137d65d854faf682b8aaa0a7274",
    "src/uprating_model/seeds.py": "4a2fe90531f4719e7365ce3a676a41737a16006601e1c4f13e45796dcf737c1c",
    "src/uprating_model/validation.py": "0ab22d78dad2f6f71e66189d073b9f113be5fa43577e3f661e573e60ab2aae2b",
}


def hashes(root):
    """Measure each validated module by relative path (REGISTRATION.md, On failure)."""
    root = Path(root)
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in FROZEN}


def check(root):
    """Require the validated sources and return their hashes (REGISTRATION.md, On failure)."""
    try:
        measured = hashes(root)
    except OSError as exc:
        raise ValueError(f"Cannot read frozen module: {exc}") from exc
    changed = [name for name, digest in FROZEN.items() if measured[name] != digest]
    if changed:
        raise ValueError(f"Frozen modules changed: {', '.join(changed)}")
    return measured
