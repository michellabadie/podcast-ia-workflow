# Podcast IA

Worker Mistral Workflows qui transforme des notes d'actualité en podcast MP3
prêt à écouter : rédaction du script par mistral-large-latest, synthèse vocale
par Voxtral TTS (voix française Marie), publication du fichier dans l'API
Files de Mistral avec URL signée.

## Workflow `podcast_ia`

Entrée (JSON) :

- `title` (défaut : "Le Flash IA")
- `digest` : notes d'actualité brutes, ou
- `script` : script prêt à lire (court-circuite la rédaction)
- `voice_id` (défaut : voice_592, voix française Marie)
- `dry_run` : vrai pour obtenir le script sans générer l'audio

Sortie : `title`, `script`, `audio_url` (MP3 signé), `audio_file_id`,
`audio_size_bytes`.

## Développement

```bash
uv sync --dev
uv run pytest
```

## Déploiement

Déploiement géré Mistral Cloud : contexte de build `.` (racine du dépôt),
Dockerfile `deploy/docker/Dockerfile.worker`.
