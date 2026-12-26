# Revisão de linguagem científica: antes e depois (22/12/2026)

Passada pedida pelo Fabiano, pela regra de `revisao-de-linguagem.md` da `/paper`: mudar só o necessário. Nenhum número, intervalo, citação ou referência mudou; o único número a mais é o 0,076 da Discussão, que já estava nos Resultados.

As que mexem na ênfase, para conferir primeiro: a estabilidade sazonal "is consistent with the adequacy of a seasonal model", no lugar de "is what makes a seasonal model sufficient"; "are therefore likely to reach similar accuracy", no lugar de "reaches about the same accuracy"; e o ganho da temperatura, que "was 0.076 points or less", no lugar de "disappeared".

## Abstract

1. **Antes:** With only the last five years, SARIMA and Prophet lost accuracy and TimesFM did not.

    **Depois:** With only the last five years, the error of SARIMA and Prophet increased and that of TimesFM did not.

2. **Antes:** Accuracy did not separate the three leading models, SARIMA

    **Depois:** The three leading models were not distinguishable in accuracy, SARIMA

## Introdução

3. **Antes:** ageing keep the absolute number rising

    **Depois:** ageing have increased the absolute number

4. **Antes:** have to be arranged before that peak, which is the use a monthly forecast of deaths serves.

    **Depois:** must be arranged before that peak. Monthly forecasts of deaths can support this planning.

5. **Antes:** Forecasting a few months ahead is a different problem.

    **Depois:** Short-term forecasting, a few months ahead, is a distinct problem.

6. **Antes:** does not say which model to use for a particular indicator

    **Depois:** does not indicate which model is suitable for a particular indicator

7. **Antes:** wide intervals that easily contain differences

    **Depois:** wide intervals that can contain differences

## Métodos

8. **Antes:** As a ceiling, we also ran the models with the observed future temperature, which bounds what a perfect weather forecast could add.

    **Depois:** As an upper bound on the contribution of a perfect weather forecast, we also ran the models with the observed future temperature.

9. **Antes:** did not depend on a weak configuration

    **Depois:** did not depend on a suboptimal configuration

## Resultados

10. **Antes:** The two boosting models were at least 1.76 points behind.

    **Depois:** The errors of the two boosting models were at least 1.76 points higher.

11. **Antes:** No configuration of the tabular models we tried was

    **Depois:** No configuration of the tabular models we evaluated was

12. **Antes:** made both boosting models worse. The changes that helped were those that gave them the annual cycle:

    **Depois:** increased the error of both boosting models. The changes that reduced it were those that represented the annual cycle:

13. **Antes:** the best of the tabular models.

    **Depois:** the lowest error among the tabular models.

14. **Antes:** It remained 1.14 points behind Prophet.

    **Depois:** Its error was 1.14 points higher than that of Prophet.

15. **Antes:** No pair among the three separated in any

    **Depois:** No pair among the three was distinguishable in any

16. **Antes:** under the wider exclusion SARIMA moved ahead of Prophet by 0.06 points

    **Depois:** under the wider exclusion the error of SARIMA was 0.06 points lower than that of Prophet

17. **Antes:** cost SARIMA 0.66 points, meeting the established criterion, and Prophet 0.69 points, with an interval

    **Depois:** increased the error of SARIMA by 0.66 points, which met the established criterion, and that of Prophet by 0.69 points, with an interval

18. **Antes:** TimesFM did not change (+0.09, p=0.42).

    **Depois:** The error of TimesFM did not change (+0.09, p=0.42).

19. **Antes:** A manager told the outcome would fall inside the interval nineteen times in twenty would see it fall inside about seventeen times with SARIMA and fifteen with Prophet.

    **Depois:** An interval expected to contain the outcome in nineteen of twenty forecasts contained it in about seventeen with SARIMA and fifteen with Prophet.

20. **Antes:** Prophet had the narrower intervals (1,045 against 1,288 deaths a month) and the worse interval score (4,468 against 3,500)

    **Depois:** Prophet had narrower intervals (1,045 against 1,288 deaths a month) and a higher, less favourable, interval score (4,468 against 3,500)

21. **Antes:** and disappeared for XGBoost

    **Depois:** and was no longer observed for XGBoost

## Discussão

22. **Antes:** could not be told apart.

    **Depois:** were not distinguishable in accuracy.

23. **Antes:** When history was cut to five years, SARIMA lost accuracy, the loss for Prophet was suggestive, and TimesFM did not change.

    **Depois:** When history was limited to five years, the accuracy of SARIMA decreased, the decrease for Prophet was suggestive, and that of TimesFM did not change.

24. **Antes:** The intervals that two of the models produce covered far less than their nominal level.

    **Depois:** The coverage of the intervals produced by two of the models was well below the nominal level.

25. **Antes:** no pure machine learning method beat the combination benchmark

    **Depois:** no pure machine learning method outperformed the combination benchmark

26. **Antes:** Our boosting models had one series and twelve lags, and improved when given the calendar through

    **Depois:** Our boosting models used one series and twelve lags, and their error decreased when the calendar was represented through

27. **Antes:** because a single series cannot. It shows that

    **Depois:** because a single series does not support that inference. It shows that

28. **Antes:** is what makes a seasonal model sufficient here.

    **Depois:** is consistent with the adequacy of a seasonal model for this series.

29. **Antes:** repeating last year already gives 6.27% sMAPE, and the naive method that ignores the cycle gives 10.74%.

    **Depois:** the seasonal naive method reached 6.27% sMAPE, and the naive method that ignores the cycle reached 10.74%.

30. **Antes:** Any model that represents the cycle well reaches about the same accuracy, and the remaining error is dominated by events no model sees coming, such as the pandemic,

    **Depois:** Models that represent the cycle adequately are therefore likely to reach similar accuracy, and the remaining error is dominated by events that no model can anticipate, such as the pandemic,

31. **Antes:** added little beyond the calendar: the gain disappeared once the boosting models had calendar terms

    **Depois:** added little beyond the calendar: the gain was 0.076 points or less when the boosting models had calendar terms

## Limitações

32. **Antes:** which probably makes all models look better than they would on subunits.

    **Depois:** which probably results in lower errors for all models than would be observed in subunits.

33. **Antes:** so none of the forecasts here can be given to a planner with a reliable interval.

    **Depois:** so none of these forecasts provides a reliable interval for planning.

## Implicações

34. **Antes:** can rest on cost, transparency and maintenance; SARIMA is the cheapest and had the better intervals.

    **Depois:** can be based on cost, transparency and maintenance; SARIMA is the least costly and had the better calibrated intervals.

35. **Antes:** conformal prediction wraps any point forecaster and offers

    **Depois:** conformal prediction can be applied to any point forecaster and offers

## Suplementar

36. **Antes:** CatBoost did not move by more than a tenth of a basis point under the same variation.

    **Depois:** The sMAPE of CatBoost varied by no more than a tenth of a basis point under the same conditions.

37. **Antes:** Rolling window statistics made both models worse.

    **Depois:** Rolling window statistics increased the error of both models.

38. **Antes:** the search restricted to the training period improved CatBoost by 0.17 points and made XGBoost 0.13 points worse.

    **Depois:** the search restricted to the training period reduced the error of CatBoost by 0.17 points and increased that of XGBoost by 0.13 points.

39. **Antes:** 0.02 points ahead of the seasonal naive method;

    **Depois:** 0.02 points below the seasonal naive method;

40. **Antes:** The best feature engineering variant also lost accuracy under the 60-month sliding window: 0.50 points for CatBoost and 0.41 for XGBoost.

    **Depois:** The error of the best feature engineering variant also increased under the 60-month sliding window, by 0.50 points for CatBoost and 0.41 for XGBoost.

41. **Antes:** was 0.74 points ahead of CatBoost and 1.03 ahead of XGBoost.

    **Depois:** was 0.74 points below that of CatBoost and 1.03 below that of XGBoost.

42. **Antes:** SARIMA was ahead of TabPFN in four of six horizons.

    **Depois:** SARIMA had a lower error than TabPFN in four of six horizons.

## Carta

43. **Antes:** covered only 84.5% and 77.2% of observations.

    **Depois:** covered 84.5% and 77.2% of observations.

44. **Antes:** the message is to check interval coverage before spending effort on the choice of model and, with SARIMA, to keep more than five years of data.

    **Depois:** the results support assessing interval coverage before choosing among these models and, with SARIMA, retaining more than five years of data.

## Highlights

45. **Antes:** Prophet, SARIMA and TimesFM could not be told apart on accuracy

    **Depois:** Prophet, SARIMA and TimesFM were not distinguishable in accuracy

46. **Antes:** Neither boosting model beat repeating the same month of the previous year

    **Depois:** Neither boosting model outperformed the seasonal naive reference

47. **Antes:** SARIMA lost accuracy when trained on only the last five years

    **Depois:** The error of SARIMA increased when training was limited to the last five years
