# Sprawozdanie – Laboratorium 8

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 8 / Projekt generacyjny, część 3 – generowanie i ocena tekstu
**Autor / grupa:** Adrian Zygmunt GL 5.4
**Data:** 03.12.2026

## 1. Cel ćwiczenia

Celem laboratorium było wygenerowanie tekstu modelem Char-RNN z laboratorium 7 (checkpoint `best`) i sprawdzenie, jak na kontynuację wpływają: sposób wyboru znaku (greedy i próbkowanie), temperatura, filtry top-k i top-p, ziarno losowania oraz długość tekstu startowego. Próbki własnego modelu porównano z próbkami gotowego polskiego modelu językowego papuGaPT2. W części dla chętnych sprawdzono blokadę powtórzenia trójki znaków.

## 2. Metoda i implementacja

Wykorzystane narzędzia: Python, PyTorch, numpy, pandas, Hugging Face Transformers (papuGaPT2), Google Colab; urządzenie: **cpu**.

**Model i wczytanie.** Klasę `CharRNN` odtworzono tak samo jak w laboratorium 7 i zbudowano ją z konfiguracji zapisanej w checkpoincie `char_rnn.pt`: GRU, 2 warstwy, `emb = 32`, `hidden = 128`, dropout 0,1, 177 702 parametry. Następnie wczytano `state_dict`, słownik `stoi`/`itos` (V = 102) i przełączono model w tryb `eval()`; spójność `stoi` i `itos` sprawdzono asercją. Wczytany checkpoint pochodzi z kroku 17 000 (strata walidacyjna 1,5592, PPL 4,76). `SEKW = 40` odczytano z konfiguracji checkpointu; zgadza się to ze sprawozdaniem z laboratorium 7.

**Teksty startowe.** Wszystkie znaki wszystkich początków sprawdzono w słowniku (brak znaków spoza słownika). Do modelu podawano cały tekst startowy.

| Początek | Tekst | Długość |
|---|---|---|
| krótki, z korpusu | `Wokulski wszedł do sklepu` | 25 |
| krótki, inny temat | `Procesor wykonuje program` | 25 |
| długi, z korpusu | `Rzecki czekał. Wokulski wszedł do sklepu` | 40 = `SEKW` |

Długi początek kończy się dokładnie krótkim początkiem z korpusu (dopisano z przodu kontekst `Rzecki czekał. `, zachowując tematykę powieści).

**Generowanie.** Model przetwarza cały początek (`idx` o kształcie `[1, długość]`), z logitów ostatniej pozycji wybiera znak, dopisuje go i podaje modelowi tylko jego ID razem ze stanem rekurencji. Dla każdego początku generowano po 150 nowych znaków. Filtry top-k i top-p wzięto z notatnika ćwiczeniowego; ich działanie sprawdzono testami na rozkładzie [0,5; 0,25; 0,15; 0,10] (top-k = 2 zostawia 2 znaki z renormalizacją 50/75, top-p = 0,8 zostawia 3 znaki). Przetestowano też, że greedy jest deterministyczne, to samo ziarno daje tę samą próbkę, a inne ziarno inną.

| Wariant | Temperatura | Filtr |
|---|---|---|
| greedy (raz na początek) | – | – |
| próbkowanie | 0,3 · 0,8 · 1,0 · 1,5 · **2,0** (własna wartość) | bez filtra |
| top-k | 1,0 | k = 5 (V = 102, więc k nie wymagało zmniejszenia) |
| top-p | 1,0 | p = 0,9 |

Ziarna w próbach z losowaniem: **11, 22, 33** (przed każdą próbą `torch.manual_seed`). Łącznie 3 początki × (1 greedy + 7 ustawień × 3 ziarna) = **66 próbek**, zapisanych w `probki_lab8.json` i w notatniku.

**Miary pomocnicze** (wspierają czytanie próbek, nie zastępują oceny):
- *słowa ze słownika korpusu [%]* – odsetek słów kontynuacji (bez ostatniego, ucętego) występujących w zbiorze treningowym z laboratorium 6 (19 545 różnych słów); to przybliżenie pisowni: poprawne słowo spoza korpusu byłoby policzone jako błąd;
- *powtórzenia 3-gramów [%]* – odsetek trójek znaków kontynuacji, które wystąpiły w niej już wcześniej.

**papuGaPT2.** Model `flax-community/papuGaPT2` (GPT-2, tokeny BPE), użyty z obu krótkich początków, T = 1,0 i top-p = 0,9, ze wszystkimi trzema ziarnami (`transformers.set_seed`). Efektywne ustawienia: `do_sample=True`, `temperature=1.0`, `top_p=0.9`, `top_k=0`, `repetition_penalty=1.0`; `top_k=0` wyłącza filtr top-k, który biblioteka może stosować domyślnie (w przykładach z karty modelu `top_k = 50` ustawiono jawnie). Kontynuację (min. 60 nowych tokenów) obcięto do 150 znaków, żeby porównywać fragmenty o tej samej długości jak w Char-RNN. Początki podano bez zmian.

Kod: https://github.com/AdrianZygmunt/Uczenie-g-bokie-w-systemach-rozpoznawania-i-przetwarzania-mowy---AdrianZygmunt/tree/main/L8

## 3. Wyniki

**Tabela 1: Słowa ze słownika korpusu [%] / powtórzenia 3-gramów [%] (średnia z 3 ziaren; greedy – jedna próba)**

| Ustawienie | krótki (korpus) | krótki (inny temat) | długi (korpus) | średnia z 3 początków |
|---|---|---|---|---|
| greedy | 100,0 / 75,0 | 100,0 / 74,3 | 100,0 / 75,0 | – |
| T = 0,3 | 95,9 / 23,6 | 94,7 / 22,5 | 97,4 / 16,9 | 96,0 / 21,0 |
| T = 0,8 | 75,8 / 6,5 | 76,9 / 7,4 | 75,8 / 6,5 | 76,2 / 6,8 |
| T = 1,0 | 66,2 / 4,1 | 71,7 / 3,8 | 61,7 / 4,5 | 66,6 / 4,1 |
| T = 1,5 | 49,2 / 2,3 | 38,9 / 1,6 | 50,7 / 3,4 | 46,3 / 2,4 |
| T = 2,0 | 31,6 / 0,9 | 31,3 / 2,5 | 29,6 / 1,4 | 30,8 / 1,6 |
| top-k = 5 (T = 1,0) | 78,8 / 10,8 | 83,9 / 12,6 | 84,6 / 12,6 | 82,4 / 12,0 |
| top-p = 0,9 (T = 1,0) | 81,7 / 5,9 | 82,3 / 7,0 | 81,7 / 5,9 | 81,9 / 6,2 |

W każdym ustawieniu z losowaniem trzy ziarna dały trzy różne kontynuacje (3 z 3).

**Różnica długi − krótki (ten sam temat, ustawienie i ziarna), słowa [pp] / powtórzenia [pp]:** greedy 0,0 / 0,0; T = 0,3: +1,4 / −6,8; T = 0,8: 0,0 / 0,0; T = 1,0: −4,5 / +0,5; T = 1,5: +1,5 / +1,1; T = 2,0: −2,0 / +0,5; top-k: +5,9 / +1,8; top-p: 0,0 / 0,0.

**Dobrane pary fragmentów (Char-RNN, krótki początek `Wokulski wszedł do sklepu`; ⏎ oznacza koniec linii).**

*Greedy – pętla:*
> `…sklepu` **i podobnych powiedział się na szeregu i podobnych powiedział się na szeregu i podobnych powiedział się na szere…`

Dla `Procesor wykonuje program` greedy dało tę samą pętlę (`i i podobnych powiedział się na szeregu i podobnych …`), a dla długiego początku pętlę na jednym słowie (`i podobnych podobnych powiedział się na szeregu i podobnych podobnych podobnych podobnych …`).

*Temperatura, ziarno 22 (te same ziarno, ten sam początek):*

| T | Fragment |
|---|---|
| 0,3 | `i za szalonych i nie podobniejszym się z tego przypomniał się na siebie na szczęśliwym siebie w powtórzył…` |
| 0,8 | `i tym majątku błacować srebiacie uroczyste. Ona po pinami pieku szybko półgłosem i zarazy rubli, drzwi…` |
| 1,0 | `i tym majątku”, że umiał I i cierpić, idźe. Ona po pinami pitku kartka z wyszczęł się zabrałem…` |
| 1,5 | `iebym majątku)by nocą Worusiacji… ⏎ ⏎ —c, sredem… nóż pinamy… Może kartz, że hezarza O prawy!…` |
| 2,0 | `iebym mach… Eibąż,o!Uegór ⏎ irego uroczyste. O…H! ⏎ … Onna; człoku?…”y z, że 30 c0?” O prawy!…` |

*Ziarno wyznacza początek niezależnie od temperatury (T = 0,8 vs T = 1,0, krótki początek):* ziarno 11: `— że znowu tu S…` (wspólne pierwsze 16 znaków), ziarno 22: `i tym majątku` (14 znaków), ziarno 33: `rubli. Uwiek musisz szkluniem ` (31 znaków).

*Filtry względem T = 1,0 (ziarno 22, krótki początek):*

| Ustawienie | Fragment |
|---|---|
| T = 1,0 | `i tym majątku”, że umiał I i cierpić, idźe. Ona po pinami pitku kartka z wyszczęł się zabrałem podo siada; Snach tak jest zbliżyły, budzinie…` |
| top-k = 5 | `i z teatrze siedzącym na towarzystwicznością, a po pięknych wyborny z wielkim sławie, ażeby się pewnych spółniegotacje się taki stary potem wydały…` |
| top-p = 0,9 | `i tym majątku. ⏎ ⏎ — Nie więc i ciotki! — spytał dalej nie mógł pan, jak on wyszła z grama, a dla podobnych uciekł panu Stasiut? ⏎ ⏎ — Alboże potem twartyc…` |

*Krótki vs długi początek (ten sam temat, ustawienie i ziarno).* Spośród 21 par z losowaniem 10 kontynuacji było praktycznie identycznych (T = 0,3: ziarno 11; T = 0,8: ziarna 11 i 33; T = 1,0: ziarna 11 i 33; T = 1,5: ziarna 22 i 33; top-p: wszystkie trzy ziarna). Przykład (top-p, ziarno 22; obie wersje identyczne):
> krótki: `i tym majątku. ⏎ ⏎ — Nie więc i ciotki! — spytał dalej nie mógł pan, jak on wyszła z grama…`
> długi: `i tym majątku. ⏎ ⏎ — Nie więc i ciotki! — spytał dalej nie mógł pan, jak on wyszła z grama…`

Pary, w których dodatkowy kontekst zmienił tekst (top-k = 5, ziarno 22):
> krótki: `i z teatrze siedzącym na towarzystwicznością, a po pięknych wyborny z wielkim sławie…`
> długi: `i z teatrze wieczności, przyszło mu wszystkie pan Ignacy w roku szytę, że pan Wokulski nie zrobiłem się na panny Izabeli… ⏎ ⏎ Panna ⏎ ⏎ To zacznie…`

oraz (T = 1,0, ziarno 22):
> krótki: `i tym majątku”, że umiał I i cierpić, idźe. Ona po pinami pitku kartka…`
> długi: `i tym majątku”. Mroczeniu siadł purte, słem pułków pinami zatkutka ten kupiec Szargi, ażyby samej pryncypał na stojące sklepu łusta…`

**Inny temat (`Procesor wykonuje program`, Char-RNN, top-p = 0,9, T = 1,0):**
- ziarno 11: `i na nieba, także po chwili… — prowadzącymi z wyrażając pan Ignacy. To widać na prześlata…`
- ziarno 33: `i. ⏎ ⏎ — Szanowne musi nie być od panna Izabela niech zapraszam. ⏎ ⏎ Usiadł i ja brzecie. ⏎ ⏎ Patrzyła się w najanowanie pan Tomasz kroków sklepiej…`

**Tabela 2: Char-RNN a papuGaPT2**

| | Char-RNN (lab. 7) | papuGaPT2 |
|---|---|---|
| Architektura | GRU, 2 warstwy | GPT-2 (uwaga przyczynowa) |
| Parametry | 177 702 | 124 439 808 (ok. 700 razy więcej) |
| Jednostka | znak (słownik 102) | token BPE (słownik 50 257) |
| `Wokulski wszedł do sklepu` (25 zn.) | 25 kroków | 6 tokenów |
| `Procesor wykonuje program` (25 zn.) | 25 kroków | 4 tokeny |
| Dane treningowe | I tom „Lalki” (ok. 0,6 mln znaków treningu) | polska część korpusu OSCAR (według karty modelu) |
| Ustawienia | T = 1,0, top-p = 0,9 | T = 1,0, top-p = 0,9, top-k = 0, bez kary za powtórzenia |
| Powtórzenia 3-gramów, początek z korpusu [%] | 5,9 | 5,2 |
| Powtórzenia 3-gramów, inny temat [%] | 7,0 | 19,6 |

**Fragmenty (te same ziarna, po 150 znaków).**

*`Wokulski wszedł do sklepu`:*

| Ziarno | Char-RNN | papuGaPT2 |
|---|---|---|
| 11 | `— że znowu takie wszystko za kręcnościa, i z wyraźnie spojrzał całą się za nim prześlić uwagę do roku 1840 zobaczyły prawo u zrobili za szezlonowej.` | `z materiałami budowlanymi w okolicach Serocka, aby dokończyć swój remont salonu. Czekał na niego w domu ciężko chorej kobiety, która przeszła właśnie` |
| 22 | `i tym majątku. ⏎ ⏎ — Nie więc i ciotki! — spytał dalej nie mógł pan, jak on wyszła z grama, a dla podobnych uciekł panu Stasiut? ⏎ ⏎ — Alboże potem twartyc` | `po niezbędne gadżety, odmówił płacenia za nie, opuścił też kasę sklepu, gdy towar przez jakiś czas nie docierał, a jednak coś sprzedawał. Przed setka` |
| 33 | `rubli. Uwiek musisz szklędnie popełnił się barona. Stróż skaczety więcej zapiecie. ⏎ ⏎ Patrzyła się w najanowanie pan Tomasz kroków sklepiej dla pewnych` | `. Klientka powiedziała mu, że w niektórych sklepach są automatyczne promocje, które teraz warto sprawdzić i podzielić się opinią. Potem gość wyszedł z` |

*`Procesor wykonuje program`:*

| Ziarno | Char-RNN | papuGaPT2 |
|---|---|---|
| 11 | `i na nieba, także po chwili… — prowadzącymi z wyrażając pan Ignacy. To widać na prześlata, ale dni konie, jej w skrażanie od tym sprawy. ⏎ ⏎ Wiesz oburza` | `wieloprocesorowy w systemie operacyjnym który musi być zmienny, zarówno jak i nazywany „program rozkazu…” Samo podpisanie takiego programu odbywa się` |
| 22 | `i tym majątku byliśmy wyrabiach przeczyszem prawda pięknych okuzykomi, które cała z prawym dla podobnych uciekł panu Ignacego rustyk zacząłem w co wr` | `AND/ATEX nadwzbudzenia roślin. 1.2-10. Program AND/ATEX uruchamia się 1.3. Program AND wykonuje program ANDAM/ATEX nadwzbudzenia roślin. 1.4-10. Prog` |
| 33 | `i. ⏎ ⏎ — Szanowne musi nie być od panna Izabela niech zapraszam. ⏎ ⏎ Usiadł i ja brzecie. ⏎ ⏎ Patrzyła się w najanowanie pan Tomasz kroków sklepiej dla pewnych` | `, a także wykonuje obliczenia matematyczne i tworzy poprawne konstrukcje z symbolami cyfr i obiektów oraz z ilustracjami programów. ⏎ Główną funkcją pro` |

**Dla chętnych: blokada powtórzenia trójki znaków.** Blokada wyklucza znak, który z dwoma ostatnimi utworzyłby trójkę już obecną w historii (tekst startowy + wygenerowany); maska działa przed top-k i top-p, a gdy wykluczy wszystkie znaki, generowanie się kończy (taka sytuacja nie wystąpiła: wszystkie próby mają 150 znaków). Sprowokowana pętla: `nie wiem, nie wiem, nie wiem, nie wiem, ` (te same ustawienia i ziarna z i bez blokady).

| Początek | Ustawienie | Powtórzenia 3-gramów bez blokady [%] | z blokadą [%] | Wystąpienia „nie wiem” w kontynuacji (bez / z blokadą) |
|---|---|---|---|---|
| pętla | greedy | 52,7 | 0,0 | 0 / 0 |
| pętla | T = 1,0 | 3,6 | 0,0 | 0 / 0 |
| pętla | top-p = 0,9 | 7,9 | 0,0 | 0 / 0 |
| krótki (korpus) | greedy | 75,0 | 0,0 | – |
| krótki (korpus) | T = 1,0 | 4,1 | 0,0 | – |
| krótki (korpus) | top-p = 0,9 | 5,9 | 0,0 | – |

Greedy dla początku `Wokulski wszedł do sklepu`:
> bez blokady: `i podobnych powiedział się na szeregu i podobnych powiedział się na szeregu i podobnych powiedział się na szere…`
> z blokadą: `i podobnych przeszkadzał się w stosunki. ⏎ ⏎ — Stacham — odparł Woskonały pan Tomasz —dbiegł pięknym spostrzyże sobice pół wystawie ich…`

Greedy dla pętli, bez blokady: `że pan nie potrzebuje się na sześćdziesiąt w sklepie i podobnych powiedział się na sześćdziesiąt w sklepie i podobnych powiedział się na sześćdziesiąt`; z blokadą: `że pan na to wystawiał się nowych sposób i podobnyciej stosunki innym szanorem ich, a w tej… co tak wartowała sobie…`.

Próbki z losowaniem pokrywają się z wersją bez blokady do pierwszego zablokowanego trójznaku, np. pętla, T = 1,0, ziarno 33: `ażeby Halendel mu się żobuch, miałem myślę, bo to przywiartmarz! Już za jakąd Wokulskiego` – dalej bez blokady `prostej księca ochotkami…`, z blokadą `mecenerek, gdabości, Stacho…`.

## 4. Analiza i interpretacja

**Greedy.** Greedy wpada w pętlę przy każdym początku (75 % powtórzonych 3-gramów), a pętla nie zależy od tematu: ta sama fraza „i podobnych powiedział się na szeregu” pojawia się po `Wokulski wszedł do sklepu` i po `Procesor wykonuje program`. Wszystkie słowa są poprawne (100 %), więc miara pisowni nie wykrywa tego błędu; powtórzenia widać dopiero w liczbie 3-gramów i w czytaniu. Jest to zgodne z teorią: wybór najwyżej ocenianego znaku, raz zapętlony, ma ten sam stan i ten sam wybór w każdym kroku, więc nie da się z pętli wyjść.

**Temperatura.** Wraz ze wzrostem T pisownia monotonicznie się pogarsza (średnio 96,0 % słów ze słownika przy T = 0,3, 76,2 % przy 0,8, 66,6 % przy 1,0, 46,3 % przy 1,5 i 30,8 % przy 2,0), a powtórzenia maleją (21,0 → 1,6 %). T = 0,3 daje niemal wyłącznie prawdziwe słowa, ale składnia jest bez sensu (`wystąpił się z przed wielkie do sklepu`), pojawiają się powtórzenia (`w tej chwili w tej chwili`, 21 % 3-gramów), a wszystkie trzy ziarna zaczynają od rdzenia „podob-” (`podobne`, `podobnych`, `podobniejszym`), więc różnorodność jest mała. T = 0,8–1,0 zachowuje strukturę powieści (dialog z myślnikiem, wielokropki, cudzysłowy, akapity), ale zawiera wymyślone słowa (`konfeskopotych`, `szkluniem`, `uprzebrak`). Dwie próby T = 1,5 pokazują zniszczenie pisowni i znaków wewnątrz słów (`kporuszSzzońskuta`, `hezarza`).

**Wysoka własna temperatura (T = 2,0) względem T = 1,5.** Szkielet próbki jest ten sam (por. ziarno 22: `iebym majątku)by nocą Worusiacji…` przy 1,5 i `iebym mach… Eibąż,o!Uegór …` przy 2,0), ale T = 2,0 wprowadza dodatkowe zniekształcenia: wielkie litery w środku słów (`Uegór`, `mMąb;ś`, `rómromamA`, `LamentałórFa`), cyfry (`30 c0`, `4lu`) i ciągi znaków interpunkcyjnych (`?”””`). Odsetek słów ze słownika spada z 46,3 do 30,8 %. Niższy odsetek powtórzeń przy T = 2,0 (1,6 vs 2,4 %) nie oznacza lepszego tekstu: wynika z szumu znakowego, a dla początku z innego tematu powtórzeń jest wręcz więcej (2,5 vs 1,6 %).

**Ziarna.** Ziarno wyznacza początek kontynuacji niezależnie od temperatury i filtra: ziarno 11 daje `— że znowu tu S…`, ziarno 22 `i tym majątku…`, ziarno 33 `rubli. Uwiek musisz szkluniem…` (zarówno przy T = 0,8, jak i 1,0). Pierwsze wylosowane znaki kierują dalszym tekstem: trzy ziarna dają trzy różne kontynuacje już od pierwszych słów (np. ziarno 11 zaczyna dialogiem z myślnikiem, a ziarna 22 i 33 narracją), co potwierdza opisaną we wstępie kumulację wczesnych wyborów. Efekt widać też przy zmianie początku: ziarno 22 daje `i tym majątku` zarówno po `Wokulski wszedł do sklepu`, jak i po `Procesor wykonuje program` (T = 0,8: `i tym majątku błacować…` i `i tym majątku był…`; top-p: `…majątku byliśmy…`), choć dotyczą one różnych tematów.

**Filtry.** Oba filtry poprawiają pisownię względem T = 1,0 o ok. 15 pp (66,6 → 82,4 % dla top-k i 81,9 % dla top-p), czyli odcinają ogon rozkładu, który odpowiada za wymyślone słowa. Różnią się powtórzeniami: top-k = 5 daje 12,0 %, a top-p = 0,9 6,2 % (T = 1,0: 4,1 %). Top-k = 5 ma stały rozmiar zbioru, więc w miejscach pewnych przewidywań zostawia też 4 mniej prawdopodobne znaki, a w miejscach niepewnych odcina część sensownych, top-p dopasowuje liczbę kandydatów do rozkładu. W próbkach top-p zachowuje strukturę dialogu (`— Nie więc i ciotki! — spytał dalej…`), a top-k = 5 częściej buduje długie, rzadkie formy (`towarzystwicznością`, `stanowisnękami`). Przy tych samych ziarnach top-p podąża za próbką T = 1,0 (wspólny początek `i tym majątku`), a top-k rozchodzi się od pierwszych znaków.

**Początek z innego tematu.** Model nie utrzymuje tematu informatycznego: po `Procesor wykonuje program` wraca w kilku znakach do świata powieści (`pan Ignacy`, `panna Izabela`, `pan Tomasz`, `Wokulski`, `rubli`, `szezlong`), bo zna tylko słownictwo „Lalki”. Pisownia jest podobna jak dla tematu z korpusu (średnio 76,9 % słów przy T = 0,8, 71,7 % przy T = 1,0, 82,3 % przy top-p), co sugeruje, że jakość pisowni zależy od ustawień dekodowania, a nie od tematu.

**Dodatkowy kontekst.** Dodatkowy kontekst nie pomógł modelowi utrzymać tematu ani spójnie rozwinąć tekstu. Dla 10 z 21 par z losowaniem kontynuacje są praktycznie identyczne (w tym wszystkie trzy przy top-p), a średnia różnica długi − krótki jest bliska zeru (ok. +0,3 pp w słowach, przy znaku zmieniającym się między ustawieniami: od −4,5 do +5,9 pp). Tam, gdzie tekst się różni, długi początek czasem wprowadza słowa związane z kontekstem (`pan Ignacy`, `pan Wokulski`, `kupiec`, `sklepu`), ale te same postacie i słownictwo pojawiają się też w próbkach z krótkim początkiem (`pan Tomasz`, `panny Izabeli`, `Hrabia`). Przy 3 ziarnach i 150 znakach nie mogę rozstrzygnąć, czy to efekt kontekstu, czy przypadku. Prawdopodobne wyjaśnienie (hipoteza, nieprzetestowana): po kilkunastu znakach stan GRU zależy głównie od ostatnich słów, więc wcześniejszy kontekst po 15 dodatkowych znakach nie zmienia rozkładu, a model nie ma pamięci tematu.

**Porównanie z papuGaPT2.** papuGaPT2 pisze poprawnie po polsku, z poprawną fleksją i składnią (`Klientka powiedziała mu, że w niektórych sklepach są automatyczne promocje…`), natomiast Char-RNN tworzy wymyślone słowa i zdania bez składni, ale wierniej oddaje styl korpusu (dialog z myślnikiem, `roku 1840`, `rubli`, `szezlong`). Tematycznie papuGaPT2 trzyma się początku (`sklepu` → `towar`, `kasę sklepu`, `Klientka`; `Procesor` → `wieloprocesorowy w systemie operacyjnym`, `obliczenia matematyczne`), ale nie nawiązuje do powieści: `Wokulski` jest dla niego zwykłym nazwiskiem w współczesnej scenie (`remont salonu`, `okolicach Serocka`). Takie fragmenty brzmią wiarygodnie, ale są wymyślone i nie mają związku z „Lalką”, więc przed jakimkolwiek użyciem wymagałyby weryfikacji. Fragment `AND/ATEX nadwzbudzenia roślin. 1.2-10. Program AND/ATEX uruchamia się 1.3.` jest przykładem degeneracji modelu językowego: pseudotechniczne terminy, numeracja i powtórzenia (powtórzenia 3-gramów 19,6 % dla tego początku wobec 7,0 % w Char-RNN), przy czym wynik ten pochodzi z jednego z trzech ziaren. Różnice mają kilka przyczyn: skala (ok. 700 razy więcej parametrów), dane (polskie teksty z internetu wobec jednego tomu powieści z XIX wieku), tokenizacja (25 znaków to 6 lub 4 tokeny, więc papuGaPT2 wybiera naraz całe słowa lub ich duże części, a Char-RNN składa każde słowo z pojedynczych znaków, co zwiększa liczbę miejsc, w których może zrobić błąd pisowni) i architektura (uwaga przyczynowa po całym kontekście wobec jednego stanu rekurencyjnego). Fragmenty o tej samej długości w znakach porównano, ale ziarna nie dają tych samych losowań w obu bibliotekach, więc pary próbek nie są dopasowane krok po kroku.

**Blokada 3-gramów.** Model nie powtórzył frazy z początku: `nie wiem` nie wystąpiło w żadnej kontynuacji, z blokadą ani bez niej; nawet greedy bez blokady zapętliło się na własnej frazie (`się na sześćdziesiąt w sklepie i podobnych powiedział`), a nie na frazie z tekstu startowego. Blokada przerywa pętle: dla greedy powtórzenia spadają z 52,7 i 75,0 % do 0,0 %, a tekst idzie dalej (`— Stacham — odparł Woskonały pan Tomasz…`). Wartość 0,0 % wynika z konstrukcji (blokada wyklucza powtórzenie trójki w całej historii), więc nie świadczy o jakości tekstu. Blokada usuwa też naturalne powtórzenia: w próbkach z losowaniem, gdzie nie ma pętli (4,1 i 5,9 % przed blokadą), również spada do zera, a próbka rozchodzi się z wersją bez blokady po pierwszym zablokowanym trójznaku. Ponieważ w polskim tekście częste trójki (np. `nie`, `się`) powtarzają się naturalnie, taka blokada wymusza w historii liczącej 175–190 znaków zmianę także poprawnych form (czego nie zmierzyłem: nie liczyłem pisowni dla wariantów z blokadą), więc nadaje się raczej do łamania pętli niż do stałego użycia.

**Ograniczenia.** Jest to 66 próbek (3 początki, 3 ziarna, 150 znaków), więc różnice rzędu kilku punktów procentowych (zwłaszcza w porównaniu krótki–długi) nie są rozstrzygające. Odsetek słów ze słownika jest przybliżeniem (poprawne słowa spoza korpusu liczą się jako błędne, a pętle składające się z poprawnych słów dają 100 %). Filtry sprawdzono tylko przy T = 1,0, więc nie wiadomo, jak działają w połączeniu z niższą temperaturą.

## 5. Wnioski

1. Greedy nie nadaje się do generowania tym modelem: przy każdym początku wpada w pętlę (75 % powtórzonych 3-gramów) i ignoruje temat; temperatura nie zmienia wyboru greedy, więc pętlę przerywa dopiero losowanie albo blokada powtórzeń.
2. Temperatura steruje kompromisem między poprawnością a powtórzeniami: T = 0,3 daje 96 % poprawnych słów, ale 21 % powtórzeń, T ≥ 1,5 niszczy pisownię i interpunkcję, a T = 2,0 dodaje do szumu wielkie litery w środku słów i cyfry. Ziarno wyznacza początek kontynuacji, więc trzeba oceniać kilka ziaren.
3. Top-p = 0,9 i top-k = 5 poprawiają pisownię względem T = 1,0 o ok. 15 pp; top-p ma przy tym o połowę mniej powtórzeń niż top-k (6,2 vs 12,0 %).
4. Dodatkowy kontekst (długi początek, 40 znaków) nie pomógł modelowi utrzymać tematu; połowa par jest identyczna, a różnice w miarach nie mają stałego znaku. Model uczony na jednej powieści nie utrzymuje też obcego tematu (`Procesor…`) i wraca do świata „Lalki”.
5. papuGaPT2 wygrywa pisownią, składnią i zgodnością z tematem początku, ale nie zna powieści i tworzy wiarygodnie brzmiące, wymyślone treści (halucynacje) oraz bywa zdegenerowany (`AND/ATEX…`); Char-RNN jest niewielki (177 702 parametrów), a jego zaletą jest wierność stylowi korpusu i pełna kontrola nad wszystkimi etapami generowania.
6. **Ustawienie, którego użyłbym do generowania własnym modelem: T = 1,0 z top-p = 0,9.** Uzasadnienie na podstawie próbek: daje ok. 82 % słów ze słownika (wobec 67 % bez filtra), umiarkowane powtórzenia (6,2 %, wobec 21 % przy T = 0,3 i 75 % przy greedy), zachowuje strukturę dialogu i trzy różne kontynuacje dla trzech ziaren. Top-k = 5 daje podobną pisownię, ale dwa razy więcej powtórzeń; T = 0,3 daje najpoprawniejsze słowa, ale zapętla się i traci różnorodność. Jeśli priorytetem byłaby wyłącznie pisownia, wybrałbym niższą temperaturę kosztem powtórzeń.
7. Blokada 3-gramów łamie pętle (greedy: 75 % → 0 %), ale usuwa także naturalne powtórzenia; sprowokowana pętla `nie wiem, …` nie została przez model powtórzona.
