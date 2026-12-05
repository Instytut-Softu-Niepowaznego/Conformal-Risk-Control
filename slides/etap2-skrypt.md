# Etap 2: wstępne wyniki — scenariusz slajdów i notatki prelegenta

Paleta jak w Etapie 1: kremowe tło `#FBF7F0`, tekst `#1F2328`, CRC `#2E7D4F`,
próg 0,5 i linia α `#D9731A`. Wykresy w SVG (do Figmy) są w
`results/stage2/figures/`. Liczby pochodzą z `results/stage2/*.csv`.

Podział na prelegentów: **JR** — Jakub Rudnik, **MK** — Marcel Kowalczyk
(do ustalenia, poniżej propozycja).

Każdy slajd ma dwie części: **Na slajdzie** (to, co widzi sala) oraz
**Notatki prelegenta** (to, co trzeba rozumieć i powiedzieć własnymi słowami;
nie do czytania). Notatki zawierają też odpowiedzi na pytania, które mogą
paść.

---

## Słowniczek na jedną kartkę (do przeczytania przed prezentacją)

- **Etykieta** — jedna z 5 możliwych „klas”. Obiekt może mieć kilka naraz
  (od 1 do 5; u nas średnio 2,23). To jest *klasyfikacja wieloetykietowa*.
- **p̂ₖ** — prawdopodobieństwo, które model daje etykiecie *k*. Liczba
  z przedziału [0, 1]; każda etykieta ma osobną regresję logistyczną.
- **Zbiór predykcji / lista** — etykiety, które model wypisuje dla obiektu.
- **Próg** — wypisujemy etykiety z p̂ₖ ≥ próg.
- **λ (lambda)** — ten sam próg zapisany odwrotnie: **próg = 1 − λ**.
  Większe λ → niższy próg → dłuższa lista → mniej pominięć.
- **Strata FNR jednego obiektu** — jaka część jego prawdziwych etykiet nie
  trafiła na listę. Np. obiekt ma {A, B}, model wypisał {A} → strata 1/2.
- **Ryzyko** — średnia strata po obiektach. Cel: **α = 0,1**, czyli średnio
  najwyżej 10% pominiętych prawdziwych etykiet.
- **Zbiór kalibracyjny** — n obiektów z poprawnymi etykietami, których model
  nie widział przy treningu; na nich dobieramy λ.
- **Zbiór testowy** — obiekty, na których sprawdzamy, czy wybrane λ działa.
- **Wymienność** — kalibracja i test pochodzą z tego samego źródła, w losowej
  kolejności nie da się ich odróżnić. Na tym stoi cała gwarancja.
- **Losowanie** — jedno powtórzenie: nowy losowy podział puli na kalibrację
  i test, dobranie λ̂, pomiar ryzyka na teście.

---

## 1. Tytuł (JR)

### Na slajdzie

**Kontrola ryzyka pominięcia etykiet — Etap 2: implementacja i pierwsze wyniki CRC**
Jakub Rudnik, Marcel Kowalczyk · Rozpoznawanie wzorców, temat 17

### Notatki prelegenta

Krótko: w Etapie 1 mówiliśmy, *co* robi metoda i *dlaczego* działa.
Dziś pokazujemy, że mamy działający, przetestowany kod, klasyfikator,
punkt odniesienia (próg 0,5) i pierwszą kalibrację CRC, oraz że rozumiemy,
co dokładnie sprawdzamy w eksperymencie. Wystarczy jedno zdanie
wprowadzenia, bez wchodzenia w szczegóły — od tego jest slajd 2.

---

## 2. Gdzie jesteśmy (JR)

### Na slajdzie

- Pytanie: jak rozmiar zbioru kalibracyjnego wpływa na ryzyko pominięcia etykiet i rozmiar zbiorów?
- α = 0,1, B = 1, 5 etykiet, 20 cech, OneVsRest + regresja logistyczna.
- Etap 1: teoria i prototyp. **Etap 2: przetestowany kod, klasyfikator, pierwsza kalibracja.** Etap 3: 30 losowań i rozszerzenia.

### Notatki prelegenta

**Przypomnienie problemu w dwóch zdaniach.** Mamy obiekty, z których każdy
może mieć kilka etykiet naraz. Model ma zwrócić *listę* etykiet i chcemy,
żeby średnio nie pomijał więcej niż 10% prawdziwych etykiet. Pytanie brzmi,
jak dobrać próg, żeby mieć na to *gwarancję*, a nie tylko nadzieję.

**Czemu nie wystarczy dobrać progu „na oko” albo na zbiorze testowym?**
Bo wtedy wynik na teście jest zbyt optymistyczny — dopasowaliśmy próg do
tych samych danych, na których mierzymy. CRC dobiera próg na osobnym zbiorze
kalibracyjnym i dodaje poprawkę, dzięki której gwarancja zachodzi
matematycznie.

**Parametry:** α = 0,1 to dopuszczalny średni odsetek pominięć. B = 1 to
największa możliwa strata jednego obiektu (pominięto wszystkie jego
etykiety = 100%). Dane są syntetyczne (generator `make_multilabel_classification`
z scikit-learn), bo dzięki temu kontrolujemy, że kalibracja i test pochodzą
z tego samego rozkładu.

**Podział na etapy** — warto podkreślić, że Etap 2 *nie* jest jeszcze pełnym
badaniem. Pokazujemy fundamenty: kod, który da się sprawdzić, i pierwsze
liczby. Pełne 30 losowań z histogramami i rozszerzenia są w Etapie 3.

---

## 3. Architektura i brak przecieku (MK)

### Na slajdzie

Schemat modułów: `data` → `model` → `calibration` → `protocol` → `results/stage2`.

- Podział: 3000 trening | 500 kalibracja | 4500 test (kalibracja 50/200 to prefiksy 500).
- Model trenowany tylko na części treningowej; predykcje puli liczone raz.
- Losowanie *r* ma ziarno `[17, r]` → Etap 2 to początek serii z Etapu 3.
- `uv run pytest`, `uv run python experiments/run_stage2.py` (~5 s).

### Notatki prelegenta

**Co robi każdy moduł** (prowadzić palcem po schemacie):
- `data` — generuje 8000 obiektów: 3000 do treningu, 5000 do „puli”. Z puli
  w każdym losowaniu bierzemy 500 do kalibracji i resztę, 4500, do testu.
- `model` — klasyfikator: dla każdej z 5 etykiet osobna regresja logistyczna
  (to znaczy „OneVsRest”). Daje 5 prawdopodobieństw na obiekt.
- `calibration` — serce projektu: strata, krzywa ryzyka i wybór λ̂ wzorem (4).
- `protocol` — zamrożone parametry, ziarna losowania i zapis wyników do plików.

**Czym jest „przeciek danych” i czemu go nie ma.** Przeciek to sytuacja,
w której informacja z danych testowych (albo kalibracyjnych) dostaje się do
treningu lub doboru parametrów. Wtedy wyniki są sztucznie dobre. U nas:
model uczy się *tylko* na 3000 obiektach treningowych, które nigdy nie trafiają
do kalibracji ani testu; kalibracja i test są rozłączne w każdym losowaniu.
Mamy na to testy automatyczne (slajd 6).

**Czemu predykcje liczymy raz.** Model trenujemy jeden raz i od razu liczymy
prawdopodobieństwa dla całej puli 5000 obiektów. Losowania tylko inaczej
dzielą tę pulę. Dzięki temu kalibracja jest bardzo tania — to zresztą
zasugerowano w opisie tematu.

**Czemu n = 50 i 200 to „prefiksy” 500.** W jednym losowaniu kalibracja
n = 50 to pierwsze 50 z tych samych 500 obiektów. Porównanie rozmiarów jest
wtedy uczciwsze: różnią się tylko liczbą obiektów, a nie tym, które obiekty
wylosowano.

**Ziarna.** Każde losowanie ma własne, stałe ziarno `[17, r]`. Każdy, kto
uruchomi kod, dostanie identyczne liczby. Dodatkowo 10 losowań pokazanych
dziś to *dokładnie* pierwsze 10 z 30, które zrobimy w Etapie 3 — nie robimy
osobnego, „wybranego” eksperymentu. To ważne metodologicznie: niczego nie
dobieramy pod wynik.

**Jeśli zapytają, czemu przepisaliśmy prototyp:** prototyp z Etapu 1 był
jednym skryptem do sprawdzenia, czy to w ogóle działa. Żeby wynikom można
było ufać, potrzebne są testy, zamrożona konfiguracja i zapis wyników do
plików, a do Etapu 3 (1000 losowań, n do 2000) — szybszy algorytm.

---

## 4. Klasyfikator i próg 0,5 (JR)

### Na slajdzie

Wykres: `classifier_probabilities.svg`.

| etykieta | częstość | czułość | F1 |
|---|---|---|---|
| 0 | 0,43 | 0,75 | 0,77 |
| 1 | 0,60 | 0,84 | 0,82 |
| 2 | 0,33 | 0,60 | 0,66 |
| 3 | 0,16 | 0,38 | 0,50 |
| 4 | 0,72 | 0,90 | 0,86 |

Przekaz: 22,6% prawdziwych etykiet ma p̂ < 0,5 (8,8% w [0,35; 0,5)), stąd ryzyko ≈ 0,151 > α.

### Notatki prelegenta

**Tabela — co znaczą kolumny.**
- *Częstość*: na jakiej części obiektów ta etykieta naprawdę występuje.
  Etykieta 4 jest na 72% obiektów, etykieta 3 tylko na 16%.
- *Czułość (recall)*: z obiektów, które naprawdę mają tę etykietę, jaki
  odsetek model rozpoznał przy progu 0,5. Dla etykiety 3 tylko 38% — model
  ją często przeocza.
- *F1*: jedna liczba łącząca czułość i precyzję (jak często wypisana etykieta
  jest prawdziwa). Im bliżej 1, tym lepiej.
- Wniosek: rzadkie etykiety model rozpoznaje gorzej. To typowe — ma mniej
  przykładów do nauki. Pokazujemy to, żeby było jasne, że klasyfikator działa,
  ale nie jest idealny, i właśnie dlatego potrzebujemy kontroli ryzyka.

**Wykres — jak go czytać.**
- Oś pozioma: prawdopodobieństwo, które model dał etykiecie (od 0 do 1).
- Oś pionowa: ile razy taka wartość wystąpiła. Liczymy pary (obiekt,
  etykieta): 4500 obiektów testowych × 5 etykiet = 22 500 par.
- Szare słupki: etykiety, których na obiekcie *nie ma*. Zielona linia:
  etykiety, które *są*. Pomarańczowa kreska: próg 0,5.
- Idealny model miałby całe szare przy 0, a całe zielone przy 1. Nasz jest
  przyzwoity — większość tak leży — ale grupy na siebie zachodzą w środku.

**Kluczowe miejsce na wykresie:** zielona linia *na lewo* od pomarańczowej
kreski. To prawdziwe etykiety, które przy progu 0,5 nie trafią na listę.
Jest ich 22,6% wszystkich prawdziwych etykiet. Sporo z nich jest tuż pod
progiem (8,8% między 0,35 a 0,5) — model „prawie” je wypisał.

Druga strona medalu: szare słupki *na prawo* od kreski to etykiety, które
model wypisze, choć ich nie ma (fałszywe alarmy). Każde obniżenie progu
przesuwa kreskę w lewo: łapiemy więcej zielonych, ale też więcej szarych.
To jest dokładnie kompromis, którym zarządza CRC.

**Czemu ryzyko to 0,151, a nie 0,226.** 22,6% to odsetek liczony po
wszystkich prawdziwych etykietach razem. Ryzyko liczymy inaczej: najpierw
odsetek pominięć *dla każdego obiektu*, potem średnia po obiektach. Obiekt
z jedną etykietą waży tyle samo, co obiekt z pięcioma. Obiekty z jedną
etykietą (ok. 1/3 danych) mają ją zwykle z wysokim p̂, więc ich strata jest
często 0, co obniża średnią.

**Zdanie do powiedzenia:** „Próg 0,5 wygląda naturalnie, ale pomija średnio
15% prawdziwych etykiet, a naszym celem jest 10%. Klasyfikator nie jest zły —
po prostu 0,5 nie jest progiem dobranym pod nasz cel.”

**Jeśli zapytają, czemu nie poprawimy klasyfikatora:** CRC działa na
*dowolnym* gotowym modelu i nie wymaga jego zmiany. Lepszy model dałby
krótsze listy przy tym samym ryzyku, ale gwarancja zachodzi dla każdego
modelu. Prosty model jest też wymogiem tematu.

---

## 5. Wzór (4) w kodzie — slajd kluczowy (MK)

### Na slajdzie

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

### Notatki prelegenta

To najważniejszy slajd — prowadzący wprost oczekuje „powiązania wzoru
poprawki z kodem”. Trzeba przejść po wzorze kawałek po kawałku.

**Wzór czytany po polsku:** „Spośród wszystkich λ, dla których
wyrażenie po lewej nie przekracza α, weź najmniejsze.” Najmniejsze λ to
najwyższy próg, czyli najkrótsze listy, które jeszcze spełniają warunek.
Symbol *inf* (infimum) można czytać jako „najmniejsza wartość”.

**Kawałek po kawałku:**
1. **Lᵢ(λ)** — strata jednego obiektu kalibracyjnego przy danym λ: jaki
   odsetek jego prawdziwych etykiet nie trafił na listę. W kodzie
   `fnr_loss`. Przykład z tematu: Y = {A, B}, lista {A} → 0,5; lista
   {A, B, C} → 0.
2. **R̂ₙ(λ)** — średnia z Lᵢ po n obiektach kalibracyjnych. To jest
   „ile pomijamy na kalibracji przy tym λ”. W kodzie
   `empirical_risk_curve` liczy ją od razu dla wszystkich λ, w których może
   się zmienić.
3. **n/(n+1)·R̂ₙ + B/(n+1)** — poprawka skończonej próby. W kodzie
   `crc_objective`. Intuicja (najważniejsze do zrozumienia): to wyrażenie
   to dokładnie średnia z *n + 1* strat, gdzie n strat to obiekty
   kalibracyjne, a ostatnia to *nieznany obiekt testowy*, za który
   wstawiamy najgorszy możliwy wynik B = 1 („model pominie na nim
   wszystko”). Czyli metoda zakłada pesymistycznie, że nowy obiekt pójdzie
   najgorzej, jak się da. To właśnie robi z niej metodę bezpieczną.
4. **inf{…}, inaczej λ = 1** — w kodzie `crc_lambda`: idziemy po rosnących
   λ i bierzemy pierwsze, które spełnia warunek. Jeśli żadne nie spełnia,
   zwracamy λ = 1, czyli próg 0 — wypisujemy wszystkie etykiety (strata 0,
   ale lista bezużyteczna).

**Ile kosztuje poprawka.** Warunek można przepisać jako
R̂ₙ ≤ α − (B − α)/n. Przy n = 50 wymagamy na kalibracji ≤ 0,082 zamiast
0,1; przy n = 500 ≤ 0,098. Czyli przy małym n metoda jest wyraźnie
ostrożniejsza, przy dużym poprawka prawie znika. Przy n ≤ 8 warunku nie da
się spełnić nawet idealnym modelem, bo sam składnik B/(n+1) jest już
większy niż 0,1.

**Pierwsza uwaga w stopce — błąd numeryczny.** Komputer liczy na liczbach
zmiennoprzecinkowych, które nie są dokładne. W prototypie sprawdzaliśmy
`p >= 1 - lam`, a kandydatów na λ liczyliśmy jako `1 - p`. W punkcie skoku
wychodziło więc `p >= 1 - (1 - p)`, a np. 1 − (1 − 0,3) w komputerze daje
0,30000000000000004, czyli *więcej* niż 0,3. Wynik: etykieta wypadała
z listy dokładnie w tym punkcie, w którym powinna do niej wejść. Teraz
porównujemy `1 - p <= lam`, a λ liczymy tym samym wyrażeniem, więc
porównanie jest dokładne. Mamy na to test.

**Druga uwaga — szybkość.** Krzywa R̂ₙ zmienia się tylko w punktach
1 − p̂ dla *prawdziwych* etykiet; w każdym takim punkcie spada o
1/(n·|Yᵢ|). Wystarczy więc posortować te punkty i liczyć sumę narastająco,
zamiast dla każdego kandydata liczyć stratę od nowa. Złożoność spada
z kwadratowej do „n log n”. Dziś to bez znaczenia (5 sekund), ale w Etapie 3
planujemy 1000 losowań i n do 2000. Wynik szybkiej wersji jest w testach
porównywany z wersją „wprost ze wzoru” i jest identyczny.

**Jeśli zapytają, czemu λ, a nie po prostu próg:** taka jest konwencja
w publikacji — większe λ zawsze znaczy „ostrożniej” (dłuższa lista, mniejsza
strata). Dzięki temu warunek „strata nie rośnie, gdy λ rośnie” ma prostą
postać. Przeliczenie: próg = 1 − λ.

**Jeśli zapytają, czy próg surowego średniego błędu to nie to samo:**
nie. Reguła „weź λ, gdzie R̂ₙ ≤ α” (bez poprawki) jest zbyt optymistyczna,
bo λ dobieramy na tych samych danych, na których mierzymy stratę. Temat
wprost mówi, że to nie jest pełna procedura CRC. Mamy ją w kodzie
(`naive_lambda`) tylko jako punkt porównania na Etap 3.

---

## 6. Testy (MK)

### Na slajdzie

63 testy `pytest`, wszystkie zielone:
- przykład Y = {A, B}: {A} → 0,5, {A, B, C} → 0;
- przykład ręczny n = 20 z Etapu 1: CRC → 0,7, reguła bez poprawki → 0,6;
- monotoniczność straty i rozmiaru zbioru, strata w [0, 1];
- n ≤ 8 ⇒ λ̂ = 1 (bo 1/(n+1) > 0,1);
- wersja szybka = wersja wprost (25 losowych problemów + remisy);
- rozłączność indeksów, zagnieżdżenie kalibracji, determinizm ziaren.

### Notatki prelegenta

**Po co testy.** Wynik eksperymentu jest wart tyle, ile kod, który go
policzył. Testy to małe, automatyczne sprawdzenia: „dla tego wejścia funkcja
musi dać dokładnie taki wynik”. Uruchamia się je jednym poleceniem
(`uv run pytest`) i każdy może to powtórzyć.

**Co sprawdzamy i dlaczego (po kolei):**
- **Przykład z tematu** — najprostsza kontrola, że strata jest
  zdefiniowana tak jak w treści zadania.
- **Przykład ręczny n = 20 z Etapu 1** — w Etapie 1 policzyliśmy na kartce,
  że CRC wybiera λ = 0,7, a reguła bez poprawki 0,6. Teraz zbudowaliśmy dane,
  które dają dokładnie te wartości R̂ₙ, i kod zwraca to samo. Łączy to
  Etap 1 z Etapem 2: teoria z kartki zgadza się z kodem.
- **Monotoniczność** — założenie twierdzenia: gdy λ rośnie, lista nie może
  się skrócić, a strata nie może wzrosnąć. Sprawdzamy to na gęstej siatce λ.
  Strata zawsze w [0, 1], czyli ograniczona przez B = 1.
- **n ≤ 8 ⇒ λ̂ = 1** — przypadek brzegowy, który wynika ze wzoru: dla
  tak małej kalibracji metoda *musi* zwrócić wszystkie etykiety. Dla n = 9
  warunek już da się spełnić (też jest test).
- **Szybka = wprost** — szybki algorytm z poprzedniego slajdu porównujemy
  z najprostszą możliwą implementacją wzoru (4) na 25 losowych problemach
  i na danych z remisami (wiele identycznych prawdopodobieństw). Wyniki
  muszą być identyczne co do bitu.
- **Brak przecieku i determinizm** — że kalibracja i test się nie
  przecinają i razem dają całą pulę, że n = 50 to prefiks n = 200 i 500, że
  ten sam numer losowania daje ten sam podział, a różne numery — różne.

**Zdanie do powiedzenia:** „Każdy element wzoru ma test, a przykład, który
liczyliśmy ręcznie w Etapie 1, kod odtwarza dokładnie.”

---

## 7. Pierwsza kalibracja krok po kroku (JR)

### Na slajdzie

Wykres: `crc_curve_n50.svg`. Losowanie #1, n = 50.
Krzywa z poprawką leży nad R̂ₙ o (B − R̂ₙ)/(n+1); λ̂ = 0,668 to pierwszy
punkt, w którym zielona krzywa schodzi poniżej α.

### Notatki prelegenta

Ten wykres pokazuje *dokładnie*, co robi wzór (4), na prawdziwych danych:
50 obiektów kalibracyjnych z pierwszego losowania.

**Osie.**
- Pozioma: λ. Pamiętać: próg = 1 − λ. Na lewym brzegu (λ = 0,2) próg
  wynosi 0,8 — model wypisuje tylko etykiety, których jest bardzo pewny.
  Na prawym (λ = 1) próg wynosi 0 — wypisuje wszystko. Idąc w prawo,
  listy się wydłużają.
- Pionowa: odsetek pominiętych prawdziwych etykiet.

**Linie.**
- **Szare schodki — R̂ₙ(λ).** Ile pomijamy na tych 50 obiektach przy danym
  λ. Schodzi w dół, bo dłuższa lista pomija mniej. Jest schodkowa, bo
  zmienia się tylko wtedy, gdy kolejna prawdziwa etykieta przekroczy próg —
  każdy schodek to jedna etykieta jednego obiektu.
- **Zielone schodki — wyrażenie z poprawką.** To samo, ale z dopisanym
  „pesymistycznym obiektem testowym”. Leży zawsze nad szarą, o
  (1 − R̂ₙ)/51, czyli przy n = 50 mniej więcej o 0,015–0,02. Przy n = 500
  ta odległość byłaby dziesięć razy mniejsza.
- **Pomarańczowa linia — α = 0,1**, nasz cel.
- **Zielona kropka — wybrane λ̂ = 0,668**, czyli próg 1 − 0,668 ≈ 0,33.

**Jak metoda wybiera.** Idziemy od lewej (krótkie listy) w prawo i
zatrzymujemy się w *pierwszym* miejscu, gdzie zielona linia jest na lub pod
pomarańczową. Pierwsze, bo chcemy najkrótszych list spełniających warunek —
dalej w prawo warunek też jest spełniony, ale listy są niepotrzebnie długie.

**Uczciwa uwaga o tym losowaniu.** Reguła bez poprawki (szara linia pod α)
wybrałaby tu λ ≈ 0,665, czyli prawie to samo co CRC (0,668). Dzieje się tak,
bo w tym miejscu szara krzywa robi duży skok w dół i obie linie przekraczają
α prawie razem. W innych losowaniach różnica bywa większa. Nie należy więc
mówić, że „na tym wykresie widać dużą różnicę λ” — widać przede wszystkim
*margines* między liniami. Systematyczne porównanie z regułą bez poprawki
jest zaplanowane na Etap 3.

**Jak to wygląda z punktu widzenia tabeli (slajd 8):** przy λ̂ = 0,668
na kalibracji pomijamy 7,9% (R̂ₙ = 0,079), a z poprawką wychodzi 0,097 —
tuż pod 0,1. Na teście ten próg dał 8,1%.

**Zdanie do powiedzenia:** „CRC liczy, ile pomijamy na kalibracji przy
każdym progu, dodaje zapas za nieznany obiekt testowy i wybiera najwyższy
próg, przy którym wynik z zapasem jest poniżej 10%. Tutaj wychodzi próg
około 0,33 zamiast 0,5.”

---

## 8. CRC vs próg 0,5 — losowanie #1 (JR)

### Na slajdzie

| metoda | λ | R̂ₙ(λ) | lewa strona (4) | ryzyko test | rozmiar |
|---|---|---|---|---|---|
| próg 0,5 | 0,500 | 0,152 | — | 0,151 | 2,15 |
| CRC n = 50 | 0,668 | 0,079 | 0,097 | 0,081 | 2,71 |
| CRC n = 200 | 0,589 | 0,094 | 0,099 | 0,111 | 2,44 |
| CRC n = 500 | 0,615 | 0,098 | 0,099 | 0,101 | 2,53 |

Przekaz: CRC obniża ryzyko z 0,15 do okolic 0,1 kosztem ~0,4 etykiety na obiekt.

### Notatki prelegenta

To jest wymagany „wynik metody i punktu odniesienia”. Jedno losowanie,
żeby było widać wszystkie liczby naraz.

**Kolumny.**
- *λ* — wybrany parametr (próg = 1 − λ). Dla progu 0,5 to po prostu 0,5.
- *R̂ₙ(λ)* — ile pomijamy na zbiorze kalibracyjnym. Dla progu 0,5 liczone
  na całych 500 obiektach kalibracyjnych, dla informacji.
- *Lewa strona (4)* — wartość wyrażenia z poprawką. Dla CRC zawsze ≤ 0,1,
  bo tak wybieramy λ. Dla progu 0,5 nie ma sensu (nic nie kalibrujemy).
- *Ryzyko test* — ile pomijamy na 4500 obiektach testowych. To jest
  „prawdziwy” wynik.
- *Rozmiar* — średnia liczba etykiet na liście. Dla porównania: obiekt ma
  średnio 2,23 prawdziwe etykiety.

**Co z tego wynika.**
- Próg 0,5: 15% pominięć, czyli 1,5 raza więcej niż cel. Lista krótsza
  (2,15) niż średnia liczba prawdziwych etykiet.
- CRC: ryzyko w okolicach 0,1, za cenę dłuższych list (2,4–2,7 etykiety).
  Ta dodatkowa ~0,4 etykiety to *koszt* kontroli ryzyka — temat każe go
  podać. Część dopisanych etykiet to fałszywe alarmy.

**Rzecz, która może zaskoczyć: n = 200 ma ryzyko 0,111, powyżej α.**
Trzeba to powiedzieć wprost, zanim ktoś zapyta. To *jedno* losowanie, a
gwarancja dotyczy średniej po losowaniach. To jest temat następnego slajdu.
Podobnie to, że λ dla n = 200 jest mniejsze niż dla n = 500 — w jednym
losowaniu to przypadek; średnio (slajd 9) λ maleje z n, tak jak powinno.

**Czemu n = 50 jest najbezpieczniejsze w tym losowaniu (0,081).** Bo
poprawka jest największa: na kalibracji trzeba zejść do ≤ 0,082, więc
metoda wybiera ostrożny próg. Mniej danych → większy zapas → dłuższe listy.

---

## 9. Jaką gwarancję sprawdzamy? (MK)

### Na slajdzie

Wykres: `draws_risk_and_size.svg` (losowania 1–10).

- Twierdzenie 1: E[L(λ̂)] ≤ α — średnia po kalibracji **i** obiekcie testowym.
- Pojedyncze losowanie może przekroczyć α: 3/10 (n = 50), 5/10 (n = 200), 6/10 (n = 500).
- Średnie: 0,091 / 0,100 / 0,103; dla n = 500 błąd standardowy ≈ 0,004 — zgodne z [0,096; 0,1] z Twierdzenia 2.
- Rozrzut maleje z n: odch. 0,025 → 0,018 → 0,012.
- Próg 0,5: 10/10 powyżej α.

### Notatki prelegenta

Drugie wymaganie etapu: „wyjaśnij, jaka gwarancja jest sprawdzana
empirycznie”. To najważniejsza *koncepcyjnie* rzecz w prezentacji.

**Wykres — jak czytać.** Całą procedurę powtórzono 10 razy, za każdym razem
z innym losowym podziałem puli na kalibrację i test. Każda kropka to jedno
powtórzenie, czarna kreska to średnia z 10 kropek. Pomarańczowe — próg 0,5,
zielone — CRC dla trzech rozmiarów kalibracji.
- *Lewy panel*: ryzyko na 4500 obiektach testowych. Przerywana linia to α.
- *Prawy panel*: średnia długość listy (koszt).

**Co widać na lewym panelu.**
- Próg 0,5: wszystkie kropki przy 0,15, ciasno. Ciasno, bo próg 0,5 nie
  korzysta z kalibracji — zmienia się tylko zbiór testowy.
- CRC: kropki rozrzucone wokół 0,1, średnie 0,091, 0,100, 0,103.
- Część zielonych kropek jest *nad* α. To nie jest błąd metody.

**Co dokładnie gwarantuje Twierdzenie 1.** E[L(λ̂)] ≤ α. Litera E to
wartość oczekiwana, czyli średnia po *wszystkich możliwych* losowaniach
zbioru kalibracyjnego i obiektu testowego. Twierdzenie *nie* mówi, że:
- każdy pojedynczy obiekt ma stratę ≤ 0,1 (pojedynczy obiekt może mieć
  stratę 1 — pominięte wszystko),
- każde pojedyncze losowanie kalibracji da ryzyko ≤ 0,1.

Mówi tylko, że *średnio* wychodzi ≤ 0,1. Pojedyncze losowanie to jedno
wylosowanie zbioru kalibracyjnego. Jak trafimy na „łatwy” zbiór
kalibracyjny, metoda wybierze zbyt śmiały próg i na teście wyjdzie trochę
powyżej α; na „trudnym” — odwrotnie. Średnio się wyrównuje.

**Analogia dla sali.** Uczciwa moneta daje średnio 50% orłów. Rzucamy
10 razy i wypada 7 orłów. Nie znaczy to, że moneta jest oszukana — 10 rzutów
to mało. Tak samo 10 losowań to mało, żeby sprawdzić średnią z dokładnością
do tysięcznych.

**Czemu średnia 0,103 dla n = 500 nie przeczy gwarancji.** Średnia
z 10 losowań też jest losowa. Jej typowy rozrzut (błąd standardowy) to
odchylenie / √10 ≈ 0,0115 / 3,16 ≈ 0,004. Odległość 0,003 od α jest
mniejsza niż ten rozrzut — to zwykły szum. Co więcej, Twierdzenie 2 mówi, że
przy n = 500 prawdziwe ryzyko jest w przedziale od α − 2/(n+1) ≈ 0,096 do
0,1, czyli *tuż pod* α. Średnia z 10 losowań, która ląduje przy 0,1 z obu
stron, jest dokładnie tym, czego należy się spodziewać. Rozstrzygnie to
dopiero 30 i 1000 losowań w Etapie 3.

**Czemu dla n = 50 średnia jest wyraźnie poniżej α (0,091).** Przy małym
n poprawka jest duża, więc metoda jest ostrożniejsza. Twierdzenie 2 daje
tu dolną granicę α − 2/51 ≈ 0,061, czyli przedział jest szeroki.

**Rozrzut maleje z n** (0,025 → 0,018 → 0,012): więcej danych
kalibracyjnych to stabilniejszy wybór λ̂. To jest już częściowa odpowiedź
na pytanie badawcze: większa kalibracja nie zmienia *średniego* ryzyka
(zawsze ≤ α), ale zmniejsza jego zmienność i skraca listy.

**Prawy panel — koszt.** CRC wypisuje średnio 2,5–2,6 etykiety zamiast
2,16. Przy n = 50 listy są najdłuższe (2,64) i najbardziej rozrzucone —
znowu przez większy zapas bezpieczeństwa.

**Zdanie do powiedzenia:** „Zwykły próg zawsze pomija za dużo. CRC trafia
średnio w 10%, choć pojedyncze losowanie może wypaść trochę powyżej —
gwarancja dotyczy średniej, nie każdego razu. Ceną jest około 0,4 etykiety
więcej na liście.”

**Pytania z tematu, które mogą paść tutaj:**
- *Czy kontrola wartości oczekiwanej dotyczy każdego obiektu?* — Nie.
  Dotyczy średniej po obiektach i losowaniach. Pojedynczy obiekt może mieć
  pominięte wszystkie etykiety. Nie ma też gwarancji w podgrupach, np. dla
  obiektów z jedną etykietą (to sprawdzimy w Etapie 3).
- *Co daje zwrócenie wszystkich etykiet?* — Stratę 0 zawsze, czyli
  trywialne spełnienie gwarancji, ale lista jest bezużyteczna. Dlatego CRC
  wybiera *najmniejsze* λ spełniające warunek, a Twierdzenie 2 mówi, że nie
  jest przesadnie ostrożna.
- *Co się stanie po naruszeniu wymienności?* — Gwarancja przestaje
  obowiązywać, bo dowód opiera się na tym, że obiekt testowy jest „losową
  kartą z tej samej talii” co kalibracja. Jeśli test pochodzi z innego
  rozkładu (np. zaszumione cechy), ryzyko może przekroczyć α. Ten
  eksperyment jest w planie Etapu 3.

---

## 10. Protokół i gotowość do Etapu 3 (MK)

### Na slajdzie

- Zamrożona konfiguracja (`Config`), surowe wyniki w CSV/JSON z wersjami pakietów i commitem.
- Etap 3: 30 losowań + histogramy; reguła bez poprawki (`naive_lambda` gotowa);
  siatka n ∈ [10, 2000]; 1000 losowań; podgrupy |Y| = 1 / 2 / 3+; naruszenie wymienności.

### Notatki prelegenta

**Czemu „zamrażamy” protokół przed pełnym badaniem.** Temat wymaga, żeby
przed końcowym badaniem utrwalić podziały, parametry, metryki i losowania.
Chodzi o to, żeby nie kusiło nas zmienianie ustawień, aż wynik „ładnie
wyjdzie”. Wszystkie parametry są w jednym miejscu w kodzie (`Config`),
a wyniki zapisują się do plików CSV/JSON razem z wersjami bibliotek
i numerem wersji kodu (commit). Dzięki temu każdą liczbę z prezentacji
można odtworzyć.

**Zmiana względem prototypu.** Zmieniliśmy tylko sposób losowania ziaren
(każde losowanie ma własne ziarno), więc liczby różnią się nieznacznie od
tabeli z Etapu 1. Parametry są te same.

**Zmiany względem publikacji** (temat każe je podać): dane syntetyczne
zamiast zdjęć MS COCO, regresja logistyczna zamiast sieci TResNet, 5 etykiet
zamiast 80, kalibracja do 500 obiektów zamiast 4000. Sama procedura CRC jest
taka sama.

**Plan Etapu 3 — po co każde rozszerzenie:**
- *30 losowań + histogramy* — główne badanie z tematu; rozkład ryzyka
  zamiast 10 kropek.
- *Reguła bez poprawki* — pokazać, że bez n/(n+1) i B/(n+1) średnie ryzyko
  przekracza α, szczególnie przy małym n.
- *Gęsta siatka n od 10 do 2000* — jak ryzyko i rozmiar list zmieniają się
  płynnie z n (pełniejsza odpowiedź na pytanie badawcze).
- *1000 losowań* — dokładne sprawdzenie, czy średnia jest ≤ α (szum
  średniej spada ok. 6 razy względem 30 losowań).
- *Podgrupy według liczby etykiet* — pokazać, że gwarancja dotyczy całości,
  a w podgrupach ryzyko może być wyższe.
- *Naruszenie wymienności* — zaszumione cechy w teście; sprawdzić, co dzieje
  się z ryzykiem, gdy założenie twierdzenia nie zachodzi.

---

## 11. Podsumowanie (JR)

### Na slajdzie

- Działający klasyfikator, próg stały i CRC z testami.
- Wzór (4) ↔ kod 1:1; gwarancja w wartości oczekiwanej.
- Repozytorium: github.com/Instytut-Softu-Niepowaznego/Conformal-Risk-Control
- Informacja o wykorzystaniu AI: Załącznik nr 2A.

### Notatki prelegenta

Trzy zdania na koniec:
1. Mamy działający, przetestowany kod: klasyfikator, próg 0,5 i CRC, a
   każdy element wzoru (4) ma swoją funkcję i test.
2. Próg 0,5 pomija ok. 15% prawdziwych etykiet; CRC sprowadza to do
   ok. 10% kosztem ok. 0,4 etykiety więcej na liście.
3. Gwarancja dotyczy średniej po losowaniach, nie każdego losowania ani
   obiektu; dlatego w Etapie 3 robimy 30 i 1000 losowań.

Wspomnieć o Załączniku 2A (informacja o użyciu narzędzi AI) i zaprosić
do pytań. Najbardziej prawdopodobne pytania są opisane w notatkach do
slajdów 4, 5 i 9.
