# Sprawozdanie – Laboratorium 7

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 7 / Projekt generacyjny, część 2 – budowa i uczenie Char-RNN
**Autor / grupa:** Adrian Zygmunt GL 5.4
**Data:** 28.11.2026

## 1. Cel ćwiczenia

Celem laboratorium było wytrenowanie modelu Char-RNN przewidującego następny znak w korpusie z laboratorium 6, porównanie kilku wariantów architektury w krótkim pilotażu, przeprowadzenie dłuższego treningu z walidacją, zapisanie najlepszego checkpointu (`best`) wraz z konfiguracją i słownikiem oraz ocena modelu na zbiorze testowym. Checkpoint zostanie użyty do generowania tekstu na laboratorium 8.

## 2. Metoda i implementacja

Wykorzystane narzędzia: Python, PyTorch (`nn.Embedding`, `nn.GRU`/`nn.LSTM`, `nn.Linear`), numpy, matplotlib. Obliczenia wykonano w Google Colab; urządzenie: **cpu**.

**Dane i konfiguracja.** Użyto korpusu, podziału 80/10/10 % i słownika znaków z laboratorium 6 (Prus, „Lalka”, tom I; V = 102 wraz z `<unk>`). Wybrano `SEKW = 40`: na lab 6 liczba par prawie nie zależała od `SEKW`, więc wybór decyduje o kontekście i koszcie – 40 znaków to kilka słów, wystarcza do nauki pisowni, końcówek i lokalnej składni, a koszt kroku rośnie liniowo z oknem. Ta wartość obowiązuje w całym porównaniu. Model: `Embedding(32) → GRU lub LSTM (hidden = 128) → Linear`, uczony z teacher forcing na każdej pozycji okna. Ustawienia: Adam, `lr = 0,003`, clipping normy gradientu 5,0, `batch_size = 32`, dropout 0,1 między warstwami (tylko dla 2 warstw), ziarno losowania 0.

**Metryki.** Strata to średnia entropia krzyżowa po wszystkich ocenionych pozycjach (suma strat podzielona przez liczbę pozycji, więc krótszy ostatni batch nie zaburza średniej), `PPL = exp(strata)`. Walidacja i test: `model.eval()`, `torch.no_grad()`, nienakładające się okna co `SEKW` znaków (każdy znak oceniony raz), batch 256.

**Pilotaż.** Trzy warianty (GRU 1 warstwa, LSTM 1 warstwa, GRU 2 warstwy) dostały te same pełne batche treningowe w tej samej kolejności, te same dane walidacyjne i te same ustawienia optymalizacji. Czas jednej aktualizacji zmierzono na 50 krokach: GRU 1 warstwa – 19,6 ms, LSTM 1 warstwa – 14,8 ms, GRU 2 warstwy – 40,1 ms. Przy budżecie ok. 180 s na najwolniejszy wariant wspólny limit wyniósł **3 000 aktualizacji**, a walidację wykonano po 750, 1 500, 2 250, 3 000 aktualizacjach.

Kod: https://github.com/AdrianZygmunt/Uczenie-g-bokie-w-systemach-rozpoznawania-i-przetwarzania-mowy---AdrianZygmunt/tree/main/L7

## 3. Wyniki

**Tabela: Pilotaż – walidacyjna PPL, czas i liczba parametrów**

| Wariant | Parametry | Czas [s] | PPL po 750 | PPL po 1500 | PPL po 2250 | PPL po 3000 |
|---|---|---|---|---|---|---|
| GRU 1 warstwa | 78 630 | 61,2 | 6,54 | 5,78 | 5,48 | 5,35 |
| LSTM 1 warstwa | 99 366 | 48,4 | 7,68 | 6,57 | 6,02 | 5,72 |
| GRU 2 warstwy | 177 702 | 125,3 | 6,12 | 5,46 | 5,16 | 5,08 |

**Wykres 1: Walidacyjna PPL wariantów w pilotażu**

![alt text](fig_pilot_ppl.png)

**Wybór wariantu.** Po 3000 aktualizacjach GRU 2 warstwy ma PPL 5,08, a najlepszy z pozostałych wariantów (GRU 1 warstwa) 5,35 (5,3 % więcej); czas pilotażu to 125,3 s wobec 61,2 s, liczba parametrów 177 702 wobec 78 630. Różnica PPL przekracza przyjęty próg 3 %, więc wybrano wariant o najniższej PPL, mimo większego kosztu.

**Dłuższy trening.** Wybrany wariant (GRU 2 warstwy) trenowano w 20 etapach po 1 000 aktualizacji (łącznie 20 000 aktualizacji, ok. 1,04 epoki par okien), z walidacją po każdym etapie; czas treningu z walidacjami: 849 s. Checkpoint `best` zapisano przy najniższej stracie walidacyjnej: krok 16 000, strata 1,556, PPL 4,74.

| Krok | Strata treningowa (średnia z etapu) | Strata walidacyjna | PPL walidacji |  |
|---|---|---|---|---|
| 1 000 | 2,106 | 1,762 | 5,82 |  |
| 6 000 | 1,614 | 1,584 | 4,87 |  |
| 11 000 | 1,580 | 1,564 | 4,78 |  |
| 16 000 | 1,571 | 1,556 | 4,74 | best |
| 20 000 | 1,567 | 1,564 | 4,78 |  |

**Wykres 2: Strata treningowa i walidacyjna z zaznaczonym checkpointem `best`**

![alt text](fig_krzywe.png)

**Wynik na zbiorze testowym** (wczytany checkpoint `best`): strata **1,6162**, PPL **5,03** (walidacja: strata 1,5556, PPL 4,74). Odniesienia: rozkład równomierny ma PPL = 102, model jednogramowy (częstości znaków z treningu) PPL = 28,30.

**Sprawdzenie checkpointu.** Checkpoint `char_rnn.pt` zawiera wagi, konfigurację (`typ`, `layers`, `emb`, `hidden`, `dropout`, `sekw`, `batch`, `lr`, `clip`, `seed`), mapowanie znaków (`stoi`, `itos`) oraz krok i stratę walidacyjną. W świeżej sesji odtworzono model z konfiguracji, wczytano wagi i wygenerowano kontynuację (temperatura 0,8):

Początek: `Wokulski `

```text
Wokulski zaczął mu rzekł. Wokulski ona pocałował się podobne w słyszęć się więcej okominę, z teatracji… Kwadać w sklepie zawiadać ma i widok?

— Panion za chmurami, a nawet gdy ocza zamiast nie zasagną łatkiem oficer.

— Nie zdobycznie?…

— Ma może ma to kapitała koniami. Wydarł i samym nic wtorowiny w piszy
```

Początek: `Pan `

```text
Pan Lisiecki podłagoty krzesła i odezwała mnie znanując się do ziemia w nim nie podsunął się w zastanęły musi się każdego mówił ka i ciągnie rzeczy, marzowych, było na świętotem nie będzie i zaczyna podłedować:

„Dali. Widząk patrzy mu się z człowiek gatanym głosów.

Więc będę podobny wypiła bytać z dus
```

## 4. Analiza i interpretacja

**Pilotaż.** We wszystkich wariantach PPL malała monotonicznie przy kolejnych pomiarach, a kolejność wariantów była stała od pierwszego pomiaru. Różnica wyników między pomiarami po 2250 i 3000 aktualizacjach jest już mała, więc pilotaż pozwala porównać warianty, ale nie ustala ich końcowej jakości. Wariant dwuwarstwowy ma więcej parametrów i dłuższy czas kroku; porównanie jednowarstwowego GRU z LSTM pokazuje wpływ typu komórki przy zbliżonym koszcie.

**Przebieg uczenia.** Strata walidacyjna spadała od 1,762 (krok 1 000) do 1,556 (krok 16 000); największy spadek przypada na pierwsze etapy, a po połowie treningu strata walidacyjna zmienia się już tylko w przedziale 1,556–1,567, więc różnice między sąsiednimi etapami mieszczą się w szumie i dalsze kroki dają niewielki zysk. W pierwszych etapach strata treningowa jest wyższa od walidacyjnej, ponieważ jest średnią z całego etapu (model w tym czasie się poprawia), a w trybie treningu działa dropout, wyłączony w ewaluacji. W ostatnim etapie różnica val − train wynosi -0,003, czyli nie widać oznak przeuczenia (strata walidacyjna nie rośnie systematycznie).

**Test.** Na zbiorze testowym strata wynosi 1,6162 (PPL 5,03) wobec 1,5556 (PPL 4,74) na walidacji; różnica test − walidacja to 0,061. Model jest lepszy od odniesień: PPL 5,03 wobec 28,30 dla rozkładu jednogramowego i 102 dla równomiernego – uwzględnia więc kontekst, a nie tylko częstość znaków. Zbiór testowy to inny fragment powieści (koniec tomu), więc niewielka różnica względem walidacji jest oczekiwana.

**Generowanie.** Wygenerowany tekst ma polską pisownię i interpunkcję, a model poprawnie odtwarza dialogi zapisane z myślnikiem, wielokropki, cudzysłowy „…” i akapity oraz nazwiska z powieści (Wokulski, Lisiecki). Pojawiają się jednak nieistniejące słowa („słyszęć”, „okominę”, „zasagną”, „podłagoty”), błędna fleksja i zdania bez spójnego sensu – model uczy się lokalnych wzorców znakowych, ale nie ma długiego kontekstu. Przy PPL ok. 5 i niespełna jednej epoce par okien jest to wynik oczekiwany; poprawy można szukać w dłuższym treningu, większym modelu lub dłuższym oknie.

## 5. Wnioski

1. W pilotażu najniższą walidacyjną PPL osiągnął wariant **GRU 2 warstwy**; przewaga nad GRU 1 warstwa (5,3 % w PPL) przewyższa próg 3 %, więc wybrano go do dalszego treningu mimo większego kosztu czasu i parametrów.
2. Krzywe uczenia: strata walidacyjna spadła do 1,556 i wypłaszczyła się, bez wzrostu świadczącego o przeuczeniu; `best` wybrano w kroku 16 000.
3. Checkpoint `best` razem z konfiguracją i słownikiem został zapisany i wczytany w świeżej sesji, więc nadaje się do generowania tekstu na laboratorium 8; na zbiorze testowym uzyskano PPL 5,03.
