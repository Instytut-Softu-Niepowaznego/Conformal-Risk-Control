# Etap 2: wstępne wyniki — scenariusz slajdów

Paleta jak w Etapie 1: kremowe tło `#FBF7F0`, tekst `#1F2328`, CRC `#2E7D4F`,
próg 0,5 i linia α `#D9731A`. Wykresy w SVG (do Figmy) są w
`results/stage2/figures/`. Liczby pochodzą z `results/stage2/*.csv`.

Podział na prelegentów: **JR** — Jakub Rudnik, **MK** — Marcel Kowalczyk
(do ustalenia, poniżej propozycja).

---

## 1. Tytuł (JR)

**Kontrola ryzyka pominięcia etykiet — Etap 2: implementacja i pierwsze wyniki CRC**
Jakub Rudnik, Marcel Kowalczyk · Rozpoznawanie wzorców, temat 17

## 2. Gdzie jesteśmy (JR)

- Pytanie: jak rozmiar zbioru kalibracyjnego wpływa na ryzyko pominięcia etykiet i rozmiar zbiorów?
- α = 0,1, B = 1, 5 etykiet, 20 cech, OneVsRest + regresja logistyczna.
- Etap 1: teoria i prototyp. **Etap 2: przetestowany kod, klasyfikator, pierwsza kalibracja.** Etap 3: 30 losowań i rozszerzenia.

## 3. Architektura i brak przecieku (MK)

Schemat modułów: `data` → `model` → `calibration` → `protocol` → `results/stage2`.

- Podział: 3000 trening | 500 kalibracja | 4500 test (kalibracja 50/200 to prefiksy 500).
- Model trenowany tylko na części treningowej; predykcje puli liczone raz.
- Losowanie *r* ma ziarno `[17, r]` → Etap 2 to początek serii z Etapu 3.
- `uv run pytest`, `uv run python experiments/run_stage2.py` (~5 s).

## 4. Klasyfikator i próg 0,5 (JR)

Wykres: `classifier_probabilities.svg`.

| etykieta | częstość | czułość | F1 |
|---|---|---|---|
| 0 | 0,43 | 0,75 | 0,77 |
| 1 | 0,60 | 0,84 | 0,82 |
| 2 | 0,33 | 0,60 | 0,66 |
| 3 | 0,16 | 0,38 | 0,50 |
| 4 | 0,72 | 0,90 | 0,86 |

Przekaz: 22,6% prawdziwych etykiet ma p̂ < 0,5 (8,8% w [0,35; 0,5)), stąd ryzyko ≈ 0,151 > α.

## 5. Wzór (4) w kodzie — slajd kluczowy (MK)

Lewa strona: wzór λ̂ = inf{λ : n/(n+1)·R̂ₙ(λ) + B/(n+1) ≤ α}.
Prawa strona: mapowanie

| wzór | kod (`src/crc/calibration.py`) |
|---|---|
| Lᵢ(λ) | `fnr_loss` |
| R̂ₙ(λ) w punktach skoku | `empirical_risk_curve` |
| n/(n+1)·R̂ₙ + B/(n+1) | `crc_objective` |
| inf{…}, inaczej λ = 1 | `crc_lambda` |

Uwagi w stopce: porównanie `1 - p <= lam` zamiast `p >= 1 - lam`
(1 − (1 − 0,3) = 0,30000000000000004); sweep-line O(nK log nK).

## 6. Testy (MK)

63 testy `pytest`, wszystkie zielone:
- przykład Y = {A, B}: {A} → 0,5, {A, B, C} → 0;
- przykład ręczny n = 20 z Etapu 1: CRC → 0,7, reguła bez poprawki → 0,6;
- monotoniczność straty i rozmiaru zbioru, strata w [0, 1];
- n ≤ 8 ⇒ λ̂ = 1 (bo 1/(n+1) > 0,1);
- wersja szybka = wersja wprost (25 losowych problemów + remisy);
- rozłączność indeksów, zagnieżdżenie kalibracji, determinizm ziaren.

## 7. Pierwsza kalibracja krok po kroku (JR)

Wykres: `crc_curve_n50.svg`. Losowanie #1, n = 50.
Krzywa z poprawką leży nad R̂ₙ o (B − R̂ₙ)/(n+1); λ̂ = 0,668 to pierwszy
punkt, w którym zielona krzywa schodzi poniżej α.

## 8. CRC vs próg 0,5 — losowanie #1 (JR)

| metoda | λ | R̂ₙ(λ) | lewa strona (4) | ryzyko test | rozmiar |
|---|---|---|---|---|---|
| próg 0,5 | 0,500 | 0,152 | — | 0,151 | 2,15 |
| CRC n = 50 | 0,668 | 0,079 | 0,097 | 0,081 | 2,71 |
| CRC n = 200 | 0,589 | 0,094 | 0,099 | 0,111 | 2,44 |
| CRC n = 500 | 0,615 | 0,098 | 0,099 | 0,101 | 2,53 |

Przekaz: CRC obniża ryzyko z 0,15 do okolic 0,1 kosztem ~0,4 etykiety na obiekt.

## 9. Jaką gwarancję sprawdzamy? (MK)

Wykres: `draws_risk_and_size.svg` (losowania 1–10).

- Twierdzenie 1: E[L(λ̂)] ≤ α — średnia po kalibracji **i** obiekcie testowym.
- Pojedyncze losowanie może przekroczyć α: 3/10 (n = 50), 5/10 (n = 200), 6/10 (n = 500).
- Średnie: 0,091 / 0,100 / 0,103; dla n = 500 błąd standardowy ≈ 0,004 — zgodne z [0,096; 0,1] z Twierdzenia 2.
- Rozrzut maleje z n: odch. 0,025 → 0,018 → 0,012.
- Próg 0,5: 10/10 powyżej α.

## 10. Protokół i gotowość do Etapu 3 (MK)

- Zamrożona konfiguracja (`Config`), surowe wyniki w CSV/JSON z wersjami pakietów i commitem.
- Etap 3: 30 losowań + histogramy; reguła bez poprawki (`naive_lambda` gotowa);
  siatka n ∈ [10, 2000]; 1000 losowań; podgrupy |Y| = 1 / 2 / 3+; naruszenie wymienności.

## 11. Podsumowanie (JR)

- Działający klasyfikator, próg stały i CRC z testami.
- Wzór (4) ↔ kod 1:1; gwarancja w wartości oczekiwanej.
- Repozytorium: github.com/Instytut-Softu-Niepowaznego/Conformal-Risk-Control
- Informacja o wykorzystaniu AI: Załącznik nr 2A.
