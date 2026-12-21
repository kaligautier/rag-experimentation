# Collection Bruno : RAG en local

Teste l'API lancée par `just api-lab` ou `just api-litellm` (agent et embeddings servis par un proxy LiteLLM).

- Dans Bruno : *Open Collection*, choisir ce dossier, puis l'environnement `local` (port 8000) ou `lab-8012`.
- En ligne de commande, depuis ce dossier : `bru run 1-rag --env local`, puis `bru run 2-agent --env local`.

| Dossier | Contenu |
| --- | --- |
| `1-rag` | l'API RAG seule : santé, indexation de `docs/fixtures/gr20.md`, lecture, trois recherches (768, 256 et 128 dimensions). N'appelle que le modèle d'embedding. |
| `2-agent` | l'agent ADK : ouverture d'une session, puis une question à laquelle il répond en cherchant dans les documents. Appelle le modèle de chat ; suppose que `1-rag` a indexé le document. |
| `3-nettoyage` | supprime le document indexé. À lancer à part. |

Aucune clé n'est nécessaire : l'API locale n'en demande pas, et c'est elle qui parle au proxy LiteLLM.
