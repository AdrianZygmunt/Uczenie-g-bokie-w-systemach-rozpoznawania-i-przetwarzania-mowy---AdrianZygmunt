# Sprawozdanie – Laboratorium 10

**Przedmiot:** Uczenie głębokie w rozpoznawaniu mowy
**Zajęcia nr / temat:** 10 / Sieci enkoder–dekoder i neuronowe tłumaczenie maszynowe
**Autor / grupa:** Adrian Zygmunt GL 5.4
**Data:** 17.12.2026

## 1. Cel ćwiczenia

Wytrenowanie od podstaw modelu enkoder–dekoder tłumaczącego zdania z polskiego na hiszpański i sprawdzenie, jak radzi sobie ze zdaniami z korpusu oraz spoza niego. Dodatkowo (zakres dodatkowy): metryka METEOR, porównanie strategii dekodowania i porównanie z gotowym modelem MarianMT.

## 2. Metoda i implementacja

Narzędzia: Python, PyTorch, sacreBLEU, NLTK, Hugging Face Transformers, Google Colab (GPU).

**Zbiór (własny).** Wygenerowano 1 152 różne pary PL→ES z mini-języka: 8 podmiotów × 6 czasowników × 8 dopełnień w trzech konstrukcjach, po 384 pary każda:
- twierdzące: `mama kupuje kawę` → `la madre compra un café`,
- przeczące: `mama nie kupuje kawy` → `la madre no compra un café`,
- pytające: `czy mama kupuje kawę` → `¿ la madre compra un café ?` (znaki `¿` i `?` są osobnymi tokenami).

Podział losowy (`seed = 0`): trening 922, walidacja 115, test 115. Słowniki zbudowano z danych treningowych (PL: 34 tokeny, ES: 33 tokeny, z `<pad>`, `<unk>`, a w ES także `<sos>` i `<eos>`). W walidacji i teście nie ma żadnego słowa nieznanego modelowi; nowe są tylko ich kombinacje.

**Model.** Enkoder i dekoder GRU z własnymi wagami (embedding 48, stan ukryty 128), ostatni stan kodera inicjalizuje dekoder. Parametry: koder 69 984, dekoder 74 193. Trening z teacher forcing, `CrossEntropyLoss` z pominięciem `<pad>`, Adam (`lr = 3e-3`), 80 epok, batch 32, obcinanie gradientu do normy 1,0. Po każdej epoce zapisywano stratę treningową i walidacyjną. Do oceny wczytano wagi z epoki o najniższej stracie walidacyjnej (epoka 80). Dekodowanie: zachłanne, maksymalnie 12 tokenów.

**Metryki.** BLEU (sacreBLEU, `corpus_bleu`, jedna referencja), exact match oraz METEOR (NLTK, średnia po zdaniach). Do tłumaczeń spoza korpusu przygotowano 10 zdań z referencjami.

Kod: https://github.com/AdrianZygmunt/Uczenie-g-bokie-w-systemach-rozpoznawania-i-przetwarzania-mowy---AdrianZygmunt/tree/main/L10

## 3. Wyniki

**Wykres 1: Strata treningowa i walidacyjna w kolejnych epokach (skala logarytmiczna)**

![alt text](1.png)

Strata treningowa i walidacyjna: epoka 10 – 0,0074 / 0,0068, epoka 20 – 0,0015 / 0,0016, epoka 40 – 0,0004 / 0,0005, epoka 80 – 0,0001 / 0,0001.

**Tabela 1: Wyniki na zbiorze testowym (115 par, dekodowanie zachłanne)**

| Metryka | Wynik |
|---|---|
| Exact match | 100 % (115/115) |
| BLEU | 100,00 |
| METEOR | 0,9974 |

Według konstrukcji: twierdzące 40/40, przeczące 38/38, pytające 37/37. Błędnych tłumaczeń: 0. METEOR jest o ułamek mniejszy od 1, bo także dla identycznych zdań dolicza niewielką karę za fragmentację dopasowań.

**Tabela 2: Przykładowe zdania testowe**

| Źródło | Wzorzec | Model | Zgodne |
|---|---|---|---|
| siostra nie zamawia herbaty | la hermana no pide un té | la hermana no pide un té | ✓ |
| czy tata robi torbę | ¿ el padre hace una bolsa ? | ¿ el padre hace una bolsa ? | ✓ |
| babcia robi torbę | la abuela hace una bolsa | la abuela hace una bolsa | ✓ |
| mama nie zamawia lampy | la madre no pide una lámpara | la madre no pide una lámpara | ✓ |
| czy babcia bierze kawę | ¿ la abuela toma un café ? | ¿ la abuela toma un café ? | ✓ |
| brat robi herbatę | el hermano hace un té | el hermano hace un té | ✓ |

**Tabela 3: 10 zdań spoza korpusu (greedy)**

| Grupa | Źródło | Wzorzec | Model | Zgodne | METEOR | BLEU zdania |
|---|---|---|---|---|---|---|
| nowe połączenie | kawę robi mama | la madre hace un café | la madre hace una pizza | ✗ | 0,589 | 39,8 |
| nowe połączenie | mama kawę robi | la madre hace un café | la madre hace una lámpara | ✗ | 0,589 | 39,8 |
| nowe połączenie | czy kawę robi mama | ¿ la madre hace un café ? | ¿ la madre hace un periódico ? | ✗ | 0,841 | 64,3 |
| nowe połączenie | czy mama nie robi kawy | ¿ la madre no hace un café ? | ¿ la madre hace un café ? | ✗ | 0,876 | 51,5 |
| nowe połączenie | zupę zamawia tata | el padre pide una sopa | el padre pide una sopa | ✓ | 0,996 | 100,0 |
| nowe słowa | mama robi sałatkę | la madre hace una ensalada | la madre hace una sopa | ✗ | 0,794 | 66,9 |
| nowe słowa | tata kupuje samochód | el padre compra un coche | el padre compra una sopa | ✗ | 0,589 | 39,8 |
| nowe słowa | lekarz czyta książkę | el médico lee un libro | el hermano hace una pizza | ✗ | 0,100 | 10,7 |
| nowe słowa | brat otwiera drzwi | el hermano abre una puerta | el hermano hace una pizza | ✗ | 0,511 | 23,6 |
| nowe słowa | siostra nie widzi psa | la hermana no ve a un perro | la hermana no hace una sopa | ✗ | 0,427 | 25,6 |

**Tabela 4: Porównanie grup**

| Grupa | Exact match | BLEU | METEOR (średnia) |
|---|---|---|---|
| zbiór testowy (115) | 100 % | 100,00 | 0,997 |
| nowe połączenia znanych słów (5) | 20 % (1/5) | 57,00 | ≈ 0,78 |
| nowe słowa (5) | 0 % (0/5) | 25,14 | ≈ 0,48 |
| wszystkie 10 zdań spoza korpusu | 10 % | 42,98 | 0,631 |

Średnie METEOR dla grup obliczono z wartości w Tabeli 3.

**Tabela 5: METEOR i BLEU na przykładach (wzorzec: `la madre hace un café`)**

| Hipoteza | Zmiana | METEOR | BLEU zdania |
|---|---|---|---|
| la madre hace un café | brak | 0,996 | 100,0 |
| un café hace la madre | inny szyk | 0,892 | 31,9 |
| la madre hace café | brak słowa `un` | 0,765 | 49,8 |
| la madre hace una pizza | błędne słowo | 0,589 | 39,8 |
| ¿ la madre hace un café ? | dodane znaki `¿ … ?` | 0,958 | 61,5 |

**Tabela 6: Strategie dekodowania**

| Strategia | Exact test | BLEU test | Exact 10 zdań | BLEU 10 zdań |
|---|---|---|---|---|
| greedy | 100 % | 100,00 | 10 % | 42,98 |
| beam search, k = 3 | 100 % | 100,00 | 10 % | 42,98 |
| beam search, k = 5 | 100 % | 100,00 | 10 % | 42,98 |
| sampling, T = 1,0 (średnia z 5 ziaren) | 100 % | 100,00 | 6 % (± 4,9 p.p.) | 36,09 (± 4,28) |

Beam search z k = 3 i k = 5 dał dla wszystkich 10 zdań te same tłumaczenia co greedy. Przy sampling (ziarno 0) zdanie `kawę robi mama` dało `el hermano hace un periódico ?`, czyli błędny podmiot i zbędny znak zapytania.

**Tabela 7: Porównanie z MarianMT (`Helsinki-NLP/opus-mt-pl-es`)**

| Model | Exact test | BLEU test | Exact 10 zdań | BLEU 10 zdań |
|---|---|---|---|---|
| własny GRU (greedy) | 100 % | 100,00 | 10 % | 42,98 |
| MarianMT, to samo wejście | 9,57 % | 40,71 | 0 % | 12,88 |
| MarianMT, wejście z wielką literą i interpunkcją | 7,83 % | 39,64 | 0 % | 13,61 |

Wyjście Mariana znormalizowano do formatu wzorców (małe litery, odseparowane `¿` i `?`, bez końcowej kropki). Przykłady (wariant z tym samym wejściem):

| Źródło | Wzorzec | Własny GRU | MarianMT |
|---|---|---|---|
| mama robi sałatkę | la madre hace una ensalada | la madre hace una sopa | mamá hace una ensalada |
| tata kupuje samochód | el padre compra un coche | el padre compra una sopa | papá compra un coche |
| lekarz czyta książkę | el médico lee un libro | el hermano hace una pizza | el médico lee el libro |
| brat otwiera drzwi | el hermano abre una puerta | el hermano hace una pizza | el hermano abre la puerta |
| zupę zamawia tata | el padre pide una sopa | el padre pide una sopa | la sopa es de papá |
| siostra nie zamawia herbaty (test) | la hermana no pide un té | la hermana no pide un té | hermana no pide té |

## 4. Analiza i interpretacja

**Przeuczenie.** Nie wystąpiło. Strata walidacyjna prawie pokrywa się z treningową (0,0001 po 80 epokach), a najlepsza epoka to ostatnia, więc strata nadal maleje. Zbiór jest małym, regularnym mini-językiem, a wszystkie słowa testowe są znane z treningu, więc nie ma tu nic do przeuczenia.

**Test: 100 % nie dowodzi generalizacji.** Zbiór jest pełnym iloczynem słów, a model widział wszystkie słowa i tylko nie widział części ich kombinacji. Wynik pokazuje zatem generalizację kompozycyjną w obrębie tego samego szyku i tych samych konstrukcji (po 115 zdań, wszystkie trzy konstrukcje bezbłędnie).

**Nowe połączenia znanych słów (1/5, BLEU 57,0).** Przy zmienionym szyku (`kawę robi mama`, `mama kawę robi`) model poprawnie oddał podmiot i czasownik (`la madre hace`), ale pomylił dopełnienie (`una pizza`, `una lámpara` zamiast `un café`). Prawdopodobnie nauczył się reguły opartej na pozycji (podmiot, czasownik i dopełnienie w ustalonej kolejności), a nie znaczenia słów w zdaniu; jest to hipoteza z jednego eksperymentu. Dla `zupę zamawia tata` (też zmieniony szyk) tłumaczenie było poprawne. W zdaniu `czy mama nie robi kawy` model pominął przeczenie (`¿ la madre hace un café ?`). W korpusie `nie` nigdy nie występuje razem z `czy`, więc to nowa kombinacja konstrukcji. Skutek jest poważny, bo sens zdania został odwrócony, a METEOR (0,876) i BLEU (51,5) są przy tym wysokie.

**Nowe słowa (0/5, BLEU 25,1).** Nieznane słowa trafiają do `<unk>`, którego osadzenie nie było uczone (nie występuje w treningu), więc model zgaduje znane słowa: `lekarz czyta książkę` → `el hermano hace una pizza`. Dodatkowo hiszpańskie odpowiedniki (`ensalada`, `coche`, `médico`, `libro`, `puerta`, `perro`, a w jednym przypadku przyimek `a`) nie występują w słowniku docelowym, więc model nie mógł ich wygenerować. Zerowy exact match jest więc nieunikniony z założeń eksperymentu. Częściowy wynik BLEU pochodzi z poprawnie przetłumaczonych znanych słów (`la madre hace`, `el padre compra`, `la hermana no`). Kilka nieznanych słów w jednym zdaniu (`lekarz czyta książkę`) daje tłumaczenie niemające nic wspólnego ze źródłem (METEOR 0,100).

**Porównanie grup.** Jakość spada wyraźnie: BLEU 100 → 57,0 (nowe połączenia) → 25,1 (nowe słowa), METEOR 0,997 → ≈ 0,78 → ≈ 0,48. Zmiana szyku psuje głównie dopełnienie, nowe słowa psują całe zdanie. Próba 5 zdań na grupę jest mała, więc jedno zdanie zmienia exact match o 20 p.p.

**METEOR a BLEU.** METEOR dopasowuje pojedyncze słowa, uwzględnia precyzję i pełność (z naciskiem na pełność) i karze rozproszenie dopasowań; w tej implementacji (angielski stemmer i WordNet) dla hiszpańskiego działa praktycznie jak dopasowanie identycznych słów. Dla zmienionego szyku `un café hace la madre` wszystkie słowa się zgadzają, więc METEOR jest wysoki (0,892), a BLEU niski (31,9), bo bigramy i trigramy nie pasują. Brak jednego słowa kosztuje METEOR więcej (0,765) niż zbędne znaki `¿ … ?` (0,958). Zdanie z pominiętym `no` dostaje wysokie wartości obu metryk mimo odwróconego sensu, więc żadna nie wychwytuje wagi pojedynczego słowa.

**Strategie dekodowania.** Beam search nie zmienił żadnego tłumaczenia względem greedy (te same wyniki dla k = 3 i k = 5), bo model ma bardzo ostre rozkłady: wiązka nie znajduje lepszej ścieżki. Dotyczy to także błędnych odpowiedzi poza korpusem, więc szersza wiązka nie naprawia błędów wynikających z nieznanych słów. Sampling na teście dał to samo (100 %), a na 10 zdaniach gorzej (BLEU 36,1 ± 4,3 wobec 43,0), przy czym zdarzały się błędy w podmiocie i dodatkowy znak `?`.

**MarianMT.** Własny model wypada lepiej wg metryk (BLEU 40,7 wobec 100 na teście), ale to nie znaczy, że tłumaczy lepiej. MarianMT tłumaczy swobodnie, a wzorce mają sztywny styl mini-języka: opuszcza rodzajniki (`hermana no pide té`), używa `mamá`/`papá` zamiast `la madre`/`el padre`, dodaje `mi`, daje rodzajnik określony (`la bolsa`). To poprawny hiszpański, ale exact match go karze. Przy zdaniach spoza korpusu MarianMT oddaje sens znacznie lepiej niż własny model (`mamá hace una ensalada`, `papá compra un coche`, `el médico lee el libro`, `el hermano abre la puerta`), choć wg BLEU jest gorszy (12,9 wobec 43,0), bo wzorce mają inną formę. Zdarzają mu się też błędy znaczeniowe: `zupę zamawia tata` → `la sopa es de papá`, a `kawę robi mama` → `el café está hecho por mamá` (bierna) lub `el café es de mamá`. Dodanie wielkiej litery i interpunkcji do źródła nie poprawiło wyników (7,8 % wobec 9,6 %).

**Ograniczenia.** Sztuczny, regularny korpus z gramatyką, którą model może poznać w całości; 10 zdań spoza korpusu to mała próba; wzorce są jedną z możliwych poprawnych wersji (stąd niskie wyniki Mariana); nauka przy `seed = 0` bez powtórzeń, a wyniki na GPU mogą się nieznacznie różnić między uruchomieniami.

## 5. Wnioski

1. Model enkoder–dekoder GRU nauczył się mini-języka PL→ES bezbłędnie: exact match 100 %, BLEU 100 na 115 zdaniach testowych we wszystkich trzech konstrukcjach. Strata walidacyjna śledzi treningową, przeuczenia nie ma.
2. Wynik testowy nie świadczy o szerokiej generalizacji: na 10 zdaniach spoza korpusu exact match wyniósł 10 %, BLEU 42,98 (nowe połączenia: 57,0, nowe słowa: 25,1).
3. Zmiana szyku zwykle zachowuje podmiot i czasownik, ale gubi dopełnienie. Nowy układ negacji z pytaniem odwrócił sens zdania, a metryki (BLEU, METEOR) tego nie wykryły.
4. Nieznane słowa kończą się tłumaczeniem znanymi słowami, a część słów hiszpańskich w ogóle nie mogła pojawić się w wyniku. Warto zarezerwować `<unk>` także w treningu (np. losowo zastępując słowa) i użyć większego słownika lub tokenizacji podsłownej.
5. Beam search nie poprawił wyników względem greedy, sampling je pogorszył. MarianMT jest dużo lepszy znaczeniowo na zdaniach spoza korpusu, ale metryki oparte na jednej referencji w stylu mini-języka tego nie pokazują.
