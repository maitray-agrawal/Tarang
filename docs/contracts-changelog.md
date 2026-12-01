# Contracts Changelog

## v1 frozen (2026-12-01)
- Initial v1 API and schema contracts frozen from `.brain/CONTRACTS.md`.
- Generated Pydantic v2 models in `backend/app/schemas/` (`enums.py`, `status.py`, `trust.py`, `stream.py`, `faults.py`, `experiments.py`) with `str` enums and `data_origin` provenance field.
- Generated TypeScript types (`frontend/src/api/types.ts`) and typed fetch client (`frontend/src/api/client.ts`).
- Added contract round-trip tests in `backend/tests/contracts/test_schemas.py`.
- Rule: Any future contract change must update `.brain/CONTRACTS.md`, `backend/app/schemas/`, `frontend/src/api/types.ts`, and `backend/tests/contracts/` in a single commit.

## v1.1 (2026-12-02)
- v1.1: `current` -> `power`; dataset provides `WATT` (electrical power from MTConnect `*_mtc.csv`, not current in amperes).
- Updated `Modality` enum in `.brain/CONTRACTS.md`, `backend/app/schemas/enums.py`, `frontend/src/api/types.ts`, `backend/app/services/replay.py`, `frontend/` metadata/fixtures/components (`"Electrical power (W)"`, blue `#1F6FEB` preserved), and `backend/tests/contracts/`.
