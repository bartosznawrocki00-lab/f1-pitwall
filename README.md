---
title: F1 Pitwall
emoji: 🏎️
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# PITWALL — F1 Live Timing & Strategy Dashboard

Aplikacja webowa typu „Pit Wall” dla Formuły 1 (sezon 2026), działająca w trybie **REPLAY** (FastF1) oraz **LIVE F1** (oficjalny strumień SignalR).

## Funkcje
- **Wyścig (`R`, `S`):** Timing Tower z live interwałami, Catch Predictor, Pit Window Simulator, analiza degradacji opon i historii stintów.
- **Kwalifikacje (`Q`, `SQ`):** oficjalne segmenty `Q1`/`Q2`/`Q3` z `session_status` FIA (w tym pauza zegara przy czerwonej fladze), przyciski skoku `Q1/Q2/Q3`, linia odpadania (P16 w 2026 / P15 w 2022–2025), prognoza cut-off/POLE, porównywarka sektorów i tabela bieżących przejazdów na żywo.
- **Treningi (`FP1–FP3`):** tabela sortowana po `Best Lap`, analiza tempa wyścigowego (`Long Runs ≥4 okr.`) z trendem degradacji, podgląd programów/stintów i bieżących przejazdów.
- **Mapa toru + Race Control:** wektorowa nitka toru (w LIVE ładowana od 0. sekundy z API MultiViewer + lokalnego cache), opcjonalna nakładka sektorów FIA (`S1`/`S2`/`S3`) oraz strumień komunikatów FIA.

## Wdrożenie na Hugging Face Spaces
1. Utwórz nowe Space na https://huggingface.co/new-space → wybierz **Docker** (Blank) i widoczność **Public** lub **Private**.
2. Wgraj wszystkie pliki z tego folderu (`README.md`, `Dockerfile`, `requirements.txt`, `server.py`, `index.html`, `.gitignore`) przez zakładkę **Files → Upload files** albo przez `git push`.
3. Space zbuduje obraz automatycznie (~2 min) i uruchomi aplikację na porcie `7860`.
