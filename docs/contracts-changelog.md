# Contracts Changelog

## v1 frozen (2026-12-01)
- Initial v1 API and schema contracts frozen from `.brain/CONTRACTS.md`.
- Generated Pydantic v2 models in `backend/app/schemas/` (`enums.py`, `status.py`, `trust.py`, `stream.py`, `faults.py`, `experiments.py`) with `str` enums and `data_origin` provenance field.
- Generated TypeScript types (`frontend/src/api/types.ts`) and typed fetch client (`frontend/src/api/client.ts`).
- Added contract round-trip tests in `backend/tests/contracts/test_schemas.py`.
- Rule: Any future contract change must update `.brain/CONTRACTS.md`, `backend/app/schemas/`, `frontend/src/api/types.ts`, and `backend/tests/contracts/` in a single commit.
