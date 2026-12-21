# Collection Bruno : RAG en local

Teste l'API lancée par `just api-lab` (agent et embeddings servis par le lab local).

- Dans Bruno : *Open Collection*, choisir ce dossier, puis l'environnement `local` (port 8000) ou `lab-8012`.
- En ligne de commande, depuis ce dossier : `bru run 1-flux --env local`.

`1-flux` enchaîne santé, indexation de `docs/fixtures/gr20.md`, lecture, trois recherches (768, 256 et 128 dimensions) et une question à l'agent. `2-nettoyage` supprime le document indexé ; lance-le à part.

Aucune clé n'est nécessaire : l'API locale n'en demande pas, et c'est elle qui parle au proxy LiteLLM.
