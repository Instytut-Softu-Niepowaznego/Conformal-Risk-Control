# Załącznik nr 2A — informacja o wykorzystaniu narzędzi AI (Etap 2)

> Projekt treści do przeniesienia na oficjalny formularz uczelni.
> Pola w nawiasach kwadratowych uzupełniają autorzy.

**Temat:** Kontrola ryzyka pominięcia etykiet za pomocą Conformal Risk Control (nr 17)
**Autorzy:** Jakub Rudnik, Marcel Kowalczyk
**Etap:** 2 — wstępne wyniki
**Data:** [data oddania]

## Wykorzystane narzędzie

Claude (Anthropic), model Claude Opus 5.5, uruchamiany jako asystent
programistyczny Claude Code w repozytorium projektu.

## Zakres wykorzystania

| Materiał | Rola narzędzia AI | Weryfikacja przez autorów |
|---|---|---|
| Pakiet `src/crc` (podział na moduły, szybki wybór λ̂, poprawka porównania `1 - p <= λ`) | wygenerowanie kodu na podstawie prototypu z Etapu 1 i planu prac autorów | [przegląd kodu, porównanie ze wzorem (4)] |
| Testy `tests/` | wygenerowanie testów według listy przypadków z planu autorów | [uruchomienie `uv run pytest`, sprawdzenie przykładów ręcznych] |
| Skrypt `experiments/run_stage2.py` i wykresy | wygenerowanie skryptu i wykresów | [ponowne uruchomienie, sprawdzenie liczb w CSV] |
| Notatka z postępów (`etap2/notatka-postepy.tex`) | szkic tekstu na podstawie zapisanych wyników | [redakcja, kompilacja, sprawdzenie interpretacji] |
| Scenariusz slajdów (`slides/etap2-skrypt.md`) | szkic treści slajdów | [opracowanie slajdów w Figmie] |

## Czego narzędzie nie robiło

- Nie wybierało pytania badawczego, parametrów (α, B, rozmiary kalibracji) ani
  planu Etapu 3; zostały ustalone przez autorów w Etapie 1.
- Wyniki liczbowe pochodzą wyłącznie z uruchomienia kodu zapisanego
  w repozytorium (`results/stage2/`), a nie z odpowiedzi modelu.

## Oświadczenie

Autorzy przejrzeli i zweryfikowali wszystkie materiały przygotowane z pomocą
narzędzia AI i biorą za nie pełną odpowiedzialność.

[podpisy]
