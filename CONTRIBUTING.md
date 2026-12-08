# Règles de travail

- **Jamais de push direct sur `main`.** Chaque changement part d'une branche
  (`feature/...`, `fix/...`, `refactor/...`) et arrive par une pull request.
- Une PR = un sujet. Elle doit passer la CI (lint `ruff` + tests `pytest`) avant d'être fusionnée.
- Ne jamais committer de secrets (identifiants F1, `.env`, tokens).
- Clean code : fonctions courtes à une seule responsabilité, noms explicites,
  pas de nombres magiques (constantes nommées), pas de code dupliqué, tests pour chaque comportement.
