# Security policy

QuaST is a research solver for two-dimensional mantle convection. It opens no
socket, fetches no remote data and runs with the permissions of the user who
starts it. The realistic attack surface is malformed input: an HDF5 checkpoint
passed to a restart, or an ASCII `x y T` initial-condition field in the format of
[examples/data](examples/data/README.md). Output paths are supplied by the
caller and a run writes only at the paths it is given. The `*.prm` cards under
`aspect_runs/` are read by ASPECT, not by this package.

## Supported versions

The **`0.2.x`** series is the supported line. QuaST is a pre-1.0 research code:
security fixes land on `main` and are recorded in [CHANGELOG.md](CHANGELOG.md);
there are no maintained back-port branches.

## Reporting a vulnerability

Use GitHub's private vulnerability reporting form on the repository's
**Security** tab (`Security` → `Report a vulnerability`). It keeps the report
out of the public tracker while it is being handled. There is no separate
security mailbox.

If the private form is unavailable, open an issue that asks for a private
channel and give no details about the suspected vulnerability in it.

Please include:

- the commit or version, the Julia version and the thread count;
- the exact command, and the mode or card;
- a minimal input file, or the minimal checkpoint, that reproduces the problem;
- the last lines of the log or the stack trace.

This is a research project with no security team and no response-time
commitment: reports are handled on a best-effort basis. A fix is credited in
[CHANGELOG.md](CHANGELOG.md) unless the reporter asks not to be named.

## Scope

In scope: malformed input (a crafted HDF5 checkpoint or ASCII field) and
output-path handling — a report that QuaST crashes, silently reads the wrong
values, or writes outside the directory it is given.

Out of scope:

- numerical accuracy, convergence, performance and out-of-memory failures from
  a deliberately oversized run; report them as ordinary bugs following
  [CONTRIBUTING.md](CONTRIBUTING.md);
- defects in ASPECT or in the ASPECT plugins under `aspect_runs/`: those are
  built and run outside this repository against a separate ASPECT installation,
  so report them to the ASPECT project (plugin issues can also go through this
  repository's tracker);
- defects in the Julia packages listed in `Project.toml` and `Manifest.toml`;
  report them upstream.
