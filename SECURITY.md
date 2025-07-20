# Security policy

## Supported version

Security fixes target the latest tagged alpha release. Older research snapshots are retained for provenance but are not maintained as deployed services.

## Reporting

Report a vulnerability privately through GitHub's security-advisory feature after the repository is published. Do not open a public issue containing credentials, private deployment details or a working exploit.

## Scope

GEAS+ is research software. Local defaults bind services to loopback, and public deployments require separate access-control, TLS, secret-management and infrastructure review. Never commit `.env` files, access tokens, private keys, browser profiles or database exports.

The advisory result is not a utility control authorization. Operational use requires independent engineering validation, exact-physics checks, policy approval and deployment controls beyond this repository.
