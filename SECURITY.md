# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately, not in a public issue, pull request or discussion.

**[Report a vulnerability](https://github.com/aiwaf-project/aiwaf/security/advisories/new)** through
GitHub. Only you and the maintainers can see the report. Use this form for every AIWAF package,
including [aiwaf-php](https://github.com/aiwaf-project/aiwaf-php) and the
[WordPress plugin](https://github.com/aiwaf-project/aiwaf-wordpress).

Please include:

- the package and its version, and the framework and runtime versions
- the AIWAF settings that matter, such as the profile, and whether the native pipeline is on
- the smallest request or code that shows the problem, and what the application received
- what an attacker could do with it

Remove real passwords, tokens and personal data first. Test only systems that you own or have
permission to test.

## What happens next

The maintainers confirm the problem with you, work on a fix in private, and publish an advisory
once a fixed version is out. Please keep the details private until then. You'll be credited in the
advisory unless you'd rather not be.

There's no guaranteed response time. If you've heard nothing after a week, add a comment to
your report.

## Supported versions

Security fixes go into the latest release of each package. Older versions don't get separate
fixes, so upgrade to the latest one:

| Package | Registry |
| --- | --- |
| `aiwaf`, `aiwaf-rust` | PyPI |
| `aiwaf`, `aiwaf-wasm` | npm |
| `io.github.aiwaf-project:aiwaf-java` | Maven Central |
| `aayushgauba/aiwaf` | Packagist |
| AIWAF for WordPress | GitHub |

## What counts as a vulnerability

Report these privately:

- a request that skips AIWAF's checks altogether, or hides part of itself from them, for example
  through its path, encoding, headers or body format
- an attack that the documented settings say is blocked, but that reaches the application
- a way around blocklists, rate limits, or the client IP rules
- a request that crashes AIWAF or the application, or uses far more time or memory than its size justifies
- code execution, file access or injection in AIWAF itself, its stores or its command-line tools
- secrets or request values that end up in logs where the documentation says they don't

These can go in a [public issue](https://github.com/aiwaf-project/aiwaf/issues):

- ordinary traffic that is blocked by mistake
- hardening ideas that don't come with a working bypass

If you aren't sure, report it privately.

## What AIWAF doesn't promise

AIWAF is an extra layer of defense. It can't recognize every attack, and it doesn't replace fixing
the application: keep using parameterized queries, output escaping, access checks and up-to-date
dependencies. The README lists the
[known limitations](README.md#security-and-limitations).
