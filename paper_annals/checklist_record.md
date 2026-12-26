---
title: "RECORD checklist"
---

Reporting checklist for observational studies using routinely collected health data (RECORD, extended from STROBE; Benchimol et al., PLoS Med 2015;12:e1001885). Sections are given by title; "Suppl." refers to a section of the Supplementary Material, by its title.

This is a time series study of an aggregate monthly count. Items written for individual-level cohort, case-control or cross-sectional designs are answered for the aggregate series or marked not applicable.

| Item | Recommendation (abridged) | Where reported |
|---|---|---|
| 1a | Design with a commonly used term in title or abstract | Abstract, Methods: "In this retrospective time series study" |
| 1b | Informative and balanced abstract | Abstract |
| RECORD 1.1 | Type of data and name of databases in title or abstract | Abstract, Methods: Mortality Information System (SIM) |
| RECORD 1.2 | Geographic region and timeframe in title or abstract | Abstract, Methods: São Paulo state, 2010 to 2023 |
| RECORD 1.3 | Linkage stated in title or abstract | Not applicable: no linkage |
| 2 | Scientific background and rationale | Introduction |
| 3 | Specific objectives and prespecified hypotheses | Introduction, last paragraph; decision rule set before the comparisons in Methods, Evaluation |
| 4 | Key elements of study design early in the paper | Methods, Data to Evaluation |
| 5 | Setting, locations and relevant dates | Methods, Data (residents of São Paulo state, January 2010 to December 2023) |
| 6a | Eligibility criteria, sources and methods of selection | Methods, Data: all deaths of residents with underlying cause in ICD-10 I00 to I99 |
| 6b | Matching | Not applicable |
| RECORD 6.1 | Codes or algorithms used to select the population | Methods, Data: ICD-10 chapter IX (I00 to I99), underlying cause of death |
| RECORD 6.2 | Validation studies of the codes or algorithms | Methods, Data: completeness of death registration (99.9%, reference 'costa2020'); accuracy of cause assignment not validated; ill-defined causes in Suppl., Data selection and coding |
| RECORD 6.3 | Linkage flow diagram | Not applicable: no linkage |
| 7 | Define outcomes, exposures, predictors, confounders | Methods, Data (outcome), Methods, Models (model inputs), Methods, Temperature (temperature covariate) |
| RECORD 7.1 | Complete list of codes and algorithms | Methods, Data (I00 to I99); Suppl., Boosting configurations and TabPFN |
| 8 | Data sources and measurement | Methods, Data (SIM/DATASUS) and Methods, Temperature (INMET station A701, completeness rules) |
| 9 | Efforts to address bias | Methods, Evaluation and Suppl., Diebold-Mariano variance (identical test months for all models, paired comparisons, decision rule fixed in advance); Methods, Models (library version and threads pinned) |
| 10 | How the study size was arrived at | Methods, Evaluation: 168 monthly points, 103 rolling origins, 618 forecasts per model |
| 11 | Handling of quantitative variables | Methods, Data (monthly aggregation) and Methods, Temperature (monthly mean of daily minimum temperature) |
| 12a | Statistical methods | Methods, Models, Methods, Evaluation and Methods, Prediction intervals |
| 12b | Subgroups and interactions | Not performed; stated in Suppl., Data selection and coding (no stratification by age, sex or cause subgroup) |
| 12c | Missing data | Methods, Temperature (temperature: all 168 months complete); see RECORD 12.2 for deaths |
| 12d | Design-specific (loss to follow-up, matching, sampling) | Not applicable: complete count of registered deaths |
| 12e | Sensitivity analyses | Methods, Training history and Methods, Supplementary analyses; Suppl., COVID-19 period, Temperature and the calendar, Training window |
| RECORD 12.1 | Investigators' access to the database | Methods, Data: complete public microdata of SIM distributed by DATASUS; no restricted access |
| RECORD 12.2 | Data cleaning methods | Suppl., Data selection and coding: no record was excluded for an invalid date of death; no other cleaning step |
| RECORD 12.3 | Linkage methods and quality | Not applicable: no linkage |
| 13a-c | Numbers at each stage; flow diagram | Methods, Data: 4,317,224 records, 1,217,427 with cardiovascular underlying cause, 168 monthly points |
| RECORD 13.1 | Selection of the study population, including filtering by data quality | Methods, Data (selection by underlying cause); see RECORD 12.2 |
| 14a | Characteristics of the data | Methods, Data (mean, minimum and maximum of the series); Figure 1 |
| 14b | Missing data per variable | Methods, Temperature (temperature); see RECORD 12.2 (deaths) |
| 14c | Follow-up time | Not applicable |
| 15 | Outcome events or summary measures over time | Methods, Data; Figure 1 |
| 16a | Estimates and their precision | Results, all subsections; Tables 1 to 5 and Table S4 (95% bootstrap intervals and p values) |
| 16b | Category boundaries | Not applicable |
| 16c | Relative into absolute risk | Not applicable: absolute errors (deaths per month) are reported in Tables 1 and 5 |
| 17 | Other analyses (subgroups, sensitivity) | Results, Boosting configurations, Removing the pandemic period and Training history; Suppl., all sections after Computing environment |
| 18 | Key results | Discussion, first paragraph |
| 19 | Limitations, direction and magnitude of bias | Discussion, limitations |
| RECORD 19.1 | Implications of using data not collected for the research question (misclassification, missing data, changing eligibility) | Discussion, limitations: counts rather than rates (population growth and ageing); Suppl., Data selection and coding: ill-defined causes not redistributed (cause misclassification and trend change) |
| 20 | Cautious overall interpretation | Discussion |
| 21 | Generalisability | Discussion, limitations (single state aggregate, smoother than municipal or regional series) and last paragraph |
| 22 | Funding and role of funders | Funding section (CAPES, Finance Code 001; FAPESP, grant #2026/16346-3) |
| RECORD 22.1 | Access to protocol, raw data and programming code | Methods, Reproducibility (code, aggregated series and all forecasts in the public repository) and Data availability |
