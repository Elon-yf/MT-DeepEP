Qwen4 ProbeEP private-p0-v1 NFS package

Scope: private copy only; source expanded-v1 is unchanged.
This package contains the P0 async prediction/fallback candidate. It is not a formal performance result and has not been run in a real Qwen4 service.

Current change: route consumes only an immutable plan published by the previous layer; missing/late/invalid plans fall back to owner-only. Forecast failures are soft misses with status fields. Candidate/slot policy is unchanged.

Validation so far: py_compile passed. CPU mock and semantic P0 mock passed. Do not replace expanded-v1 or start a service from this package until the mock and EP8 smoke are reviewed.
