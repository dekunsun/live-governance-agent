# Working rules for Claude Code

This file is read by Claude Code at the start of every session in this repository.

## Commits

- From 2026-12-06 (the author's decision), commits are authored by the repository owner's GitHub
  account, using its GitHub no-reply address (never a private email). Set it in the clone before the
  first commit:

  ```bash
  git config user.name dekunsun
  git config user.email 196768424+dekunsun@users.noreply.github.com
  ```

- Every commit message ends with `Co-Authored-By: Claude <noreply@anthropic.com>`, with no model name.
- Earlier history is not rewritten.
