"""Utilitaires pour les scripts lancés en ligne de commande."""

import sys


def utf8_console() -> None:
    """Sortie console en UTF-8 : sous Windows (cp1252), les emojis que MLflow affiche
    font planter le script quand la sortie est redirigée (DVC, CI)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
