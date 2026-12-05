# Conformal Risk Control: kontrola ryzyka pominięcia etykiet

Projekt z przedmiotu **Rozpoznawanie wzorców** (studia II stopnia), temat nr 17:
*Kontrola ryzyka pominięcia etykiet za pomocą Conformal Risk Control*.

## Czym jest to repozytorium

Repozytorium zawiera nasze opracowanie tematu, czyli to, jak sami rozumiemy
publikację bazową i jak odtwarzamy ją na małych danych:

> A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, T. Schuster.
> *Conformal Risk Control*. ICLR 2024.
> [arXiv:2208.02814](https://arxiv.org/abs/2208.02814) ·
> [kod autorów](https://github.com/aangelopoulos/conformal-risk-control)

To nie jest oficjalna implementacja autorów publikacji. Opisy, wyprowadzenia
i eksperymenty pokazują naszą interpretację metody CRC i jej uproszczoną adaptację
do zadania z kursu. Zmiany względem publikacji są dokumentowane na bieżąco.

## Repozytorium

https://github.com/Instytut-Softu-Niepowaznego/Conformal-Risk-Control

## Pytanie badawcze

Jak wielkość zbioru kalibracyjnego wpływa na kontrolę ryzyka pominięcia prawdziwych
etykiet i na rozmiar zwracanych zbiorów predykcji?

W skrócie:
- syntetyczny problem wieloetykietowy (5 etykiet, 20 cech), klasyfikator OneVsRest
  z regresją logistyczną;
- CRC z docelowym ryzykiem α = 0,1 porównana ze stałym progiem 0,5;
- kalibracja na 50, 200 i 500 obiektach, po 30 losowań dla każdego rozmiaru.

## Zawartość

| Plik | Opis |
|------|------|
| `declaration.tex` / `declaration.pdf` | Deklaracja projektu: temat, opis zadania, harmonogram etapów |
| `topic.pdf` | Opis tematu z platformy kursu |
| `notes/streszczenie-crc.tex` | Streszczenie publikacji (Etap 1) |
| `experiments/pilot.py` | Przebieg próbny z Etapu 1 (zachowany bez zmian) |
| `src/crc/` | Pakiet: generator danych, klasyfikator, kalibracja CRC, protokół |
| `tests/` | Testy `pytest` |
| `experiments/run_stage2.py` | Wyniki i wykresy Etapu 2 |
| `results/stage2/` | Zapisane wyniki Etapu 2 (CSV, JSON, wykresy PDF/SVG/PNG) |
| `etap2/` | Notatka z postępów i Załącznik 2A dla Etapu 2 |
| `slides/etap2-skrypt.md` | Scenariusz slajdów Etapu 2 |

## Uruchomienie kodu

Potrzebny jest [uv](https://docs.astral.sh/uv/). Wersje zależności są
przypięte w `uv.lock`.

```bash
uv sync                                   # środowisko .venv
uv run pytest                             # testy
uv run python experiments/run_stage2.py   # wyniki Etapu 2 -> results/stage2/
```

Skrypt jest deterministyczny: losowanie numer *r* używa ziarna `[17, r]`,
więc ponowne uruchomienie daje te same pliki (poza polem `git_commit`
i czasami w `run.json`).

## Kompilacja dokumentów

Potrzebny jest TeX Live z pakietami `latexrecommended`, `latexextra`,
`fontsrecommended` i `langpolish`. Na Arch Linux:

```bash
sudo pacman -S --needed texlive-basic texlive-latex texlive-latexrecommended \
  texlive-latexextra texlive-fontsrecommended texlive-langpolish texlive-binextra
latexmk -pdf declaration.tex
cd etap2 && latexmk -pdf notatka-postepy.tex
```

## Autorzy

- Jakub Rudnik
- Marcel Kowalczyk
