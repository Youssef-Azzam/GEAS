# Application Entrypoints

This folder contains thin deployment adapters. Business logic remains in the
canonical modular-monolith packages listed below; adapters must not copy it.

Target apps:

- `dashboard`: points to the canonical React/Vite app at `dashboard/`.
- `advisory_api`: FastAPI proposal, schedule intake, audit, and fallback API.
- `final_twin_support`: support API for topology, scenario catalog, and PF chart payloads.
- `evside_bridge`: EV-side recommendation bridge.
- `opf_worker`: asynchronous OPF/AC-PF fallback worker.

The canonical advisory implementation is currently
`implementation_root/advisory_service/`; surrogate research code is under
`implementation_root/surrogate/`; EV-side code is under
`src/evside_advisory_bridge/`. See
`docs/architecture/PUBLIC_MODULE_MAP.md` for the enforced source map.
