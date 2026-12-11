# Sprawozdanie – Laboratorium 9

**Przedmiot:** Uczenie głębokie w rozpoznawaniu mowy
**Zajęcia nr / temat:** 9 / Klasyfikacja tekstu i analiza sentymentu
**Autor / grupa:** Adrian Zygmunt GL 5.4
**Data:** 10.12.2026

## 1. Cel ćwiczenia

Sprawdzenie, czy model domenowy lepiej rozpoznaje sentyment w swojej domenie (finanse) i jak radzi sobie poza nią, w porównaniu z polskim modelem odniesienia na tych samych zdaniach. Dodatkowo (zadanie dla chętnych) porównanie z klasyfikacją zero-shot opartą na NLI.

## 2. Metoda i implementacja

Narzędzia: Python, Hugging Face Transformers, scikit-learn, pandas, matplotlib, Google Colab.

**Zbiór.** 30 własnych zdań po polsku, etykiety przypisane ręcznie w kodzie przed uruchomieniem modeli. Część ogólna: 15 zdań z codziennych sytuacji. Część domenowa: 15 zdań w stylu wiadomości finansowych. W każdej części 5 zdań pozytywnych, 5 neutralnych i 5 negatywnych. Zbiór zawiera 11 trudniejszych zdań (6 w części ogólnej, 5 w domenowej), z czterema zjawiskami: negacją (nr 4, 14, 29), ironią (11), oceną pośrednią (3, 15, 19, 20, 28) i połączeniem pochwały z krytyką (5, 30).

**Zasady oznaczania.** Perspektywa: autor wypowiedzi (część ogólna) oraz spółka, której dotyczy wiadomość (część finansowa; ocena, czy informacja jest dla niej korzystna, obojętna lub niekorzystna). Opinia mieszana dostaje etykietę oceny dominującej, czyli dotyczącej głównego przedmiotu zdania (np. „Kolacja była pyszna, choć…” – pozytywna). Zdania informacyjne bez oceny są neutralne.

**Modele.** Odniesienie: `Voicelab/herbert-base-cased-sentiment`. Domenowy: `bardsai/finance-sentiment-pl-base`. Etykiety sprawdzono przez `config.id2label` (oba: `negative`, `neutral`, `positive`) i przekształcono jawnym słownikiem na *negatywny*, *neutralny*, *pozytywny*. Dla chętnych: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, szablon `Wydźwięk tej wypowiedzi jest {}.`, `multi_label=False`.

**Metryki.** accuracy, macro-F1, `classification_report`, macierze pomyłek 3 × 3 (etykiety ręczne w wierszach, predykcje w kolumnach, ta sama kolejność klas).

Kod: https://github.com/AdrianZygmunt/Uczenie-g-bokie-w-systemach-rozpoznawania-i-przetwarzania-mowy---AdrianZygmunt/tree/main/L9

## 3. Wyniki

**Tabela 1: Cały zbiór (30 zdań)**

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Voicelab (odniesienie) | 0,700 | 0,708 |
| bardsai finance (domenowy) | 0,833 | 0,837 |
| zero-shot NLI (dla chętnych) | 0,667 | 0,578 |

**Tabela 2: Metryki dla klas (po 10 zdań na klasę)**

| Klasa | Voicelab P / R / F1 | finance P / R / F1 |
|---|---|---|
| pozytywny | 0,778 / 0,700 / 0,737 | 1,000 / 0,800 / 0,889 |
| neutralny | 0,538 / 0,700 / 0,609 | 0,667 / 1,000 / 0,800 |
| negatywny | 0,875 / 0,700 / 0,778 | 1,000 / 0,700 / 0,824 |

**Tabela 3: Macierze pomyłek** (wiersze – etykieta ręczna, kolumny – predykcja: poz. / neu. / neg.)

| Etykieta ręczna | Voicelab | finance |
|---|---|---|
| pozytywny | 7 / 3 / 0 | 8 / 2 / 0 |
| neutralny | 2 / 7 / 1 | 0 / 10 / 0 |
| negatywny | 0 / 3 / 7 | 0 / 3 / 7 |

**Wykres 1: Macierze pomyłek 3 × 3**

![alt text](macierz.png)

&nbsp;


**Tabela 4: Wyniki według części zbioru**

| Część | Model | Trafienia | Accuracy | Macro-F1 |
|---|---|---|---|---|
| ogólna | Voicelab | 11/15 | 0,733 | 0,733 |
| ogólna | finance | 11/15 | 0,733 | 0,725 |
| domenowa | Voicelab | 10/15 | 0,667 | 0,677 |
| domenowa | finance | 14/15 | 0,933 | 0,933 |

Na 11 trudnych zdaniach oba modele trafiły po 7.

**Tabela 5: Zbiór testowy i predykcje** (✓ trafienie, ✗ błąd)

| Nr | Zdanie | Część | Etykieta ręczna | Voicelab | finance | Trudność |
|---|---|---|---|---|---|---|
| 1 | Obsługa w urzędzie była szybka i bardzo uprzejma. | ogólna | pozytywny | pozytywny ✓ | pozytywny ✓ |  |
| 2 | Wycieczka nad morze była cudowna, wrócimy tam na pewno. | ogólna | pozytywny | pozytywny ✓ | pozytywny ✓ |  |
| 3 | Nowy rozkład jazdy wreszcie sprawił, że dojeżdżam do pracy bez stresu. | ogólna | pozytywny | pozytywny ✓ | pozytywny ✓ | ocena pośrednia |
| 4 | Film nie jest zły, momentami wręcz wciąga. | ogólna | pozytywny | neutralny ✗ | neutralny ✗ | negacja |
| 5 | Kolacja była pyszna, choć trochę musieliśmy poczekać na stolik. | ogólna | pozytywny | pozytywny ✓ | pozytywny ✓ | pochwała z krytyką |
| 6 | Spotkanie zaczyna się o dziesiątej w sali numer pięć. | ogólna | neutralny | neutralny ✓ | neutralny ✓ |  |
| 7 | Autobus linii 12 odjeżdża z przystanku co dwadzieścia minut. | ogólna | neutralny | negatywny ✗ | neutralny ✓ |  |
| 8 | Jutro w Lublinie ma być pochmurno, temperatura około ośmiu stopni. | ogólna | neutralny | neutralny ✓ | neutralny ✓ |  |
| 9 | Biblioteka jest otwarta od poniedziałku do piątku. | ogólna | neutralny | pozytywny ✗ | neutralny ✓ |  |
| 10 | Kupiłem bilet na pociąg do Warszawy. | ogólna | neutralny | neutralny ✓ | neutralny ✓ |  |
| 11 | Świetnie, znowu odwołali mój pociąg. | ogólna | negatywny | negatywny ✓ | neutralny ✗ | ironia |
| 12 | Telefon zepsuł się po dwóch dniach i nikt nie chce przyjąć reklamacji. | ogólna | negatywny | negatywny ✓ | negatywny ✓ |  |
| 13 | Hotel był brudny, a obsługa niemiła. | ogólna | negatywny | negatywny ✓ | negatywny ✓ |  |
| 14 | Nie polecam tego sklepu, paczka nie dotarła. | ogólna | negatywny | negatywny ✓ | neutralny ✗ | negacja |
| 15 | Remont drogi trwa już rok, a końca nie widać. | ogólna | negatywny | neutralny ✗ | neutralny ✗ | ocena pośrednia |
| 16 | Spółka zwiększyła kwartalny zysk netto o 18 procent. | domenowa | pozytywny | pozytywny ✓ | pozytywny ✓ |  |
| 17 | Przychody ze sprzedaży wzrosły o 30 procent rok do roku. | domenowa | pozytywny | pozytywny ✓ | pozytywny ✓ |  |
| 18 | Zarząd podniósł prognozę wyników na cały rok. | domenowa | pozytywny | neutralny ✗ | neutralny ✗ |  |
| 19 | Koszty obsługi długu spadły mimo wzrostu stóp procentowych. | domenowa | pozytywny | neutralny ✗ | pozytywny ✓ | ocena pośrednia |
| 20 | Spółka podpisała umowę, która zapewni jej przychody na kolejne pięć lat. | domenowa | pozytywny | pozytywny ✓ | pozytywny ✓ | ocena pośrednia |
| 21 | Walne zgromadzenie akcjonariuszy odbędzie się 15 czerwca. | domenowa | neutralny | neutralny ✓ | neutralny ✓ |  |
| 22 | Spółka opublikuje raport kwartalny w przyszłym tygodniu. | domenowa | neutralny | neutralny ✓ | neutralny ✓ |  |
| 23 | Kapitalizacja spółki wynosi 2,4 mld złotych. | domenowa | neutralny | neutralny ✓ | neutralny ✓ |  |
| 24 | Rada nadzorcza liczy siedmiu członków. | domenowa | neutralny | pozytywny ✗ | neutralny ✓ |  |
| 25 | Zarząd poinformował o zmianie siedziby spółki na Warszawę. | domenowa | neutralny | neutralny ✓ | neutralny ✓ |  |
| 26 | Spółka odnotowała stratę netto w wysokości 40 mln złotych. | domenowa | negatywny | negatywny ✓ | negatywny ✓ |  |
| 27 | Agencja ratingowa obniżyła ocenę kredytową emitenta. | domenowa | negatywny | neutralny ✗ | negatywny ✓ |  |
| 28 | Zysk spadł o 12 procent, choć analitycy spodziewali się wzrostu. | domenowa | negatywny | negatywny ✓ | negatywny ✓ | ocena pośrednia |
| 29 | Wyniki nie spełniły oczekiwań rynku. | domenowa | negatywny | negatywny ✓ | negatywny ✓ | negacja |
| 30 | Zarząd chwali się rekordem, tymczasem płynność spółki wyraźnie się pogorszyła. | domenowa | negatywny | neutralny ✗ | negatywny ✓ | pochwała z krytyką |

Plik `tabela_predykcji.csv` zawiera te same dane bez kolumny trudności.

## 4. Analiza i interpretacja

**Omówione przypadki** (nr zdania; etykieta ręczna → Voicelab / finance / zero-shot):

1. **Nr 4, „Film nie jest zły, momentami wręcz wciąga.”** (negacja): pozytywny → neutralny (pewność 0,54) / neutralny / pozytywny. Oba klasyfikatory nie rozpoznały pochwały wyrażonej przez zaprzeczenie przeciwieństwa; tylko zero-shot trafił.
2. **Nr 11, „Świetnie, znowu odwołali mój pociąg.”** (ironia): negatywny → negatywny (pewność tylko 0,40) / neutralny / pozytywny. Trafienie Voicelab jest niepewne, a zero-shot ocenił zdanie dosłownie po słowie „świetnie”.
3. **Nr 14, „Nie polecam tego sklepu, paczka nie dotarła.”** (negacja): negatywny → negatywny (1,00) / neutralny / negatywny. Model finansowy nie rozpoznał oczywistej recenzji konsumenckiej, bo jego dane to wiadomości finansowe.
4. **Nr 19, „Koszty obsługi długu spadły mimo wzrostu stóp procentowych.”** (ocena pośrednia): pozytywny → neutralny / pozytywny / pozytywny. Spadek kosztów długu jest korzystny dla spółki, co rozpoznał model finansowy.
5. **Nr 30, „Zarząd chwali się rekordem, tymczasem płynność spółki wyraźnie się pogorszyła.”** (pochwała z krytyką): negatywny → neutralny (0,49) / negatywny / negatywny. Voicelab nie wybrał jednej oceny przy mieszanym zdaniu.

Poza tym Voicelab przypisywał polaryzację zdaniom informacyjnym: „Biblioteka jest otwarta od poniedziałku do piątku.” (pozytywny, 0,88), „Autobus linii 12…” (negatywny, 0,67), „Rada nadzorcza liczy siedmiu członków.” (pozytywny, 0,49). Model finansowy sklasyfikował wszystkie 10 zdań neutralnych poprawnie, także w części ogólnej.

**Model domenowy a domena.** W finansach model domenowy trafił 14/15 (0,933), a Voicelab 10/15 (0,667). Różnica to 4 zdania, czyli ok. 27 pkt proc. Voicelab mylił się tam głównie przez neutralne etykiety dla zdań z oceną (nr 18, 19, 27, 30) i polaryzację zdania informacyjnego (nr 24). Specjalizacja w tej próbce pomogła.

**Poza domeną.** W części ogólnej oba modele mają po 11/15 (0,733). Błędy mają jednak inny charakter. Model finansowy myli się zawsze w stronę klasy neutralnej (nr 4, 11, 14, 15), nawet dla jasnych opinii konsumenckich. Voicelab myli się w obie strony. Dlatego recall klasy negatywnej jest u obu 0,70, a recall neutralnej 1,00 u modelu finansowego przy precision 0,667: model skłania się ku „neutralny”. Pewność modelu finansowego jest zaokrąglona do 1,00 także w błędnych przypadkach, więc nie wskazuje niepewnych wyników.

**Zero-shot.** Macro-F1 0,578 jest wyraźnie niższe niż u obu klasyfikatorów (0,708 i 0,837). Model często przypisuje polaryzację zdaniom informacyjnym (np. nr 6, 8, 21, 22 jako negatywne, nr 9, 10, 23, 25 jako pozytywne), ale trafia tam, gdzie klasyfikatory zawodzą (nr 4, 18). Dwa zdania, w których zero-shot różni się od co najmniej jednego klasyfikatora: nr 11 (pozytywny wobec negatywnego u Voicelab) i nr 14 (negatywny wobec neutralnego u modelu finansowego).

**Ograniczenia.** Próba jest mała (30 zdań, po 15 w części; jedno trafienie to ok. 6,7 pkt proc. accuracy), zdania i etykiety napisał jeden autor, a granice klas (zwłaszcza neutralnej przy ocenie pośredniej) są częściowo subiektywne. Różnica 0,733 do 0,733 w części ogólnej nie pozwala wskazać lepszego modelu, a przewaga w finansach (4 zdania) jest wyraźna, ale pochodzi z jednej niewielkiej próbki.

## 5. Wnioski

1. Model domenowy lepszy w swojej domenie: 14/15 (0,933) wobec 10/15 (0,667) dla Voicelab; na całym zbiorze 0,833 wobec 0,700 (macro-F1 0,837 wobec 0,708).
2. Poza domeną oba modele mają równe accuracy 0,733, ale model finansowy błądzi w stronę klasy neutralnej, a Voicelab nadaje polaryzację zdaniom informacyjnym.
3. Trudne zdania (negacja, ironia, ocena pośrednia, pochwała z krytyką) są problemem dla wszystkich modeli: po 7/11 trafień u obu klasyfikatorów.
4. Zero-shot NLI (macro-F1 0,578) w tej konfiguracji nie zastępuje dostrojonych klasyfikatorów, bo zawyża polaryzację zdań neutralnych.
5. Przy 30 zdaniach wnioski mają charakter orientacyjny; do pewniejszej oceny potrzebny jest większy, niezależnie oznaczony zbiór.
