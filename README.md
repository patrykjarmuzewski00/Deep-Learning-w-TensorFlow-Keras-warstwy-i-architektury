# Deep Learning w TensorFlow/Keras: warstwy i architektury

**Studia podyplomowe „Sztuczna inteligencja i analiza danych w Pythonie”** · Politechnika Gdańska

**Autor:** Patryk Jarmużewski

Zeszyty ćwiczeń z przedmiotu z rozwiązaną **częścią B** (praktyka w Keras), zadaniami **„Dla chętnych”** oraz **sprawozdaniem** w ostatniej komórce Markdown każdego notatnika. Notatniki są uruchomione, więc wyniki i wykresy widać bez ponownego uruchamiania.

| Notatnik | Problem | Model | Najważniejszy wynik |
|---|---|---|---|
| [`wbi-02-regression-california-housing`](wbi-02-regression-california-housing-Patryk_Jarmuzewski.ipynb) | Regresja: mediana cen domów w Kalifornii (20 640 okolic, 8 cech) | MLP 8 → 64 ReLU → 32 ReLU → 1 (MSE, Adam, EarlyStopping) | RMSE **0.530** vs 0.735 regresji liniowej (−28%), R² 0.786 |
| [`wbi-03-binary-classification`](wbi-03-binary-classification-Patryk_Jarmuzewski.ipynb) | Klasyfikacja binarna: guz złośliwy czy łagodny (569 guzów, 30 cech) | MLP 30 → 32 ReLU → 16 ReLU → 1 sigmoid (binary crossentropy) | Dokładność 0.956, AUC 0.994. Przy progu ≥ 0.9 model nie przeocza żadnego nowotworu |

## Zakres

**Regresja (wbi-02)**
- Podział na zbiór treningowy, walidacyjny i testowy w proporcji 70/15/15, standaryzacja bez wycieku, punkty odniesienia (stała średnia, regresja liniowa).
- Sieć `Sequential` z warstwami `Dense`, strata MSE, `EarlyStopping(restore_best_weights=True)`, krzywa uczenia.
- Diagnoza reszt. Największe błędy dotyczą cen uciętych na 500 tys. $.
- Zapis modelu (`.keras`) razem ze skalerem (`.joblib`).
- Zadania dla chętnych:
  - trening bez standaryzacji (RMSE 0.864),
  - celowy wyciek przez skaler,
  - strata Hubera (RMSE 0.522),
  - **HistGradientBoosting (RMSE 0.460)**, który na danych tabelarycznych wygrywa z siecią.

**Klasyfikacja (wbi-03)**
- Podział warstwowy (`stratify`) i omówienie, dlaczego przy sigmoidzie stosuje się binary crossentropy zamiast MSE.
- Precyzja, czułość, F1, ROC-AUC oraz macierz pomyłek opisana słowami z dziedziny: przeoczony nowotwór i niepotrzebna biopsja.
- Analiza progu decyzji od 0.01 do 0.99.
- Zadania dla chętnych:
  - **próg ważony kosztami** (biopsja 200 €, przeoczenie 50 000 €): koszt spada ze 100 600 € do 2 000 €,
  - próg wybrany na walidacji i raportowany na teście,
  - odwrócenie etykiet i jego wpływ na miary.

## Uruchomienie

Notatniki są przygotowane pod Google Colab. Lokalnie:

```bash
pip install tensorflow keras scikit-learn pandas matplotlib joblib
jupyter notebook
```

**Technologie:** TensorFlow 2, Keras 3, scikit-learn, NumPy, pandas, matplotlib
