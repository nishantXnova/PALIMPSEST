# Security Policy

## Scope

This repository is a research preview: Python scripts, a single-page site, and
no server component. The realistic security surface is small, but reports are
welcome.

In scope:

- Code execution issues in the scripts or the Colab notebook.
- Supply-chain issues in `requirements.txt` or the CI workflow.
- XSS or injection in `index.html`.
- Leaked secrets or credentials in the repository.

Out of scope:

- The correctness of research results (open a normal issue instead).
- Vulnerabilities in third-party services (PyTorch, NumPy, GitHub, Vercel).
- Denial of service against the static site.

## Reporting

Do **not** open a public issue for a security problem. Contact the maintainer,
**Nishant Paudel**, via the contact on the
[GitHub profile](https://github.com/nishantXnova), or use GitHub's private
vulnerability reporting on the repository if it is enabled.

Include:

- A description of the issue and its impact.
- Steps to reproduce.
- The affected file or commit.

You can expect an acknowledgement within a few days. Please give a reasonable
window to fix the issue before disclosing it publicly.
