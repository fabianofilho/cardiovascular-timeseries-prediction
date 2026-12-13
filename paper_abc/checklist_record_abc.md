---
title: "RECORD checklist"
---

Reporting checklist for observational studies using routinely collected health data (RECORD, extended from STROBE; Benchimol et al., PLoS Med 2015;12:e1001885). Section numbers refer to the anonymized manuscript; "Suppl." refers to a section of the Supplementary Material, by its title.

This is a time series study of an aggregate monthly count. Items written for individual-level cohort, case-control or cross-sectional designs are answered for the aggregate series or marked not applicable.

| Item | Recommendation (abridged) | Where reported |
|---|---|---|
| 1a | Design with a commonly used term in title or abstract | Abstract, Methods: "In this retrospective time series study" |
| 1b | Informative and balanced abstract | Abstract |
| RECORD 1.1 | Type of data and name of databases in title or abstract | Abstract, Methods: Mortality Information System (SIM) |
| RECORD 1.2 | Geographic region and timeframe in title or abstract | Abstract, Methods: São Paulo state, 2010 to 2023 |
| RECORD 1.3 | Linkage stated in title or abstract | Not applicable: no linkage |
| 2 | Scientific background and rationale | Section 1 |
| 3 | Specific objectives and prespecified hypotheses | Section 1, last paragraph; decision rule set before the comparisons in Section 2.3 |
| 4 | Key elements of study design early in the paper | Sections 2.1 to 2.3 |
| 5 | Setting, locations and relevant dates | Section 2.1 (residents of São Paulo state, January 2010 to December 2023) |
| 6a | Eligibility criteria, sources and methods of selection | Section 2.1: all deaths of residents with underlying cause in ICD-10 I00 to I99 |
| 6b | Matching | Not applicable |
| RECORD 6.1 | Codes or algorithms used to select the population | Section 2.1: ICD-10 chapter IX (I00 to I99), underlying cause of death |
| RECORD 6.2 | Validation studies of the codes or algorithms | Section 2.1: completeness of death registration (99.9%, reference 'costa2020'); accuracy of cause assignment not validated, discussed in Section 4.3 (ill-defined causes) |
| RECORD 6.3 | Linkage flow diagram | Not applicable: no linkage |
| 7 | Define outcomes, exposures, predictors, confounders | Sections 2.1 (outcome), 2.2 (model inputs), 2.6 (temperature covariate) |
| RECORD 7.1 | Complete list of codes and algorithms | Section 2.1 (I00 to I99); Suppl., Boosting configurations and TabPFN |
| 8 | Data sources and measurement | Sections 2.1 (SIM/DATASUS) and 2.6 (INMET station A701, completeness rules) |
| 9 | Efforts to address bias | Section 2.3 and Suppl., Diebold-Mariano variance (identical test months for all models, paired comparisons, decision rule fixed in advance); Section 2.2 (library version and threads pinned) |
| 10 | How the study size was arrived at | Section 2.3: 168 monthly points, 103 rolling origins, 618 forecasts per model |
| 11 | Handling of quantitative variables | Sections 2.1 (monthly aggregation) and 2.6 (monthly mean of daily minimum temperature) |
| 12a | Statistical methods | Sections 2.2, 2.3 and 2.5 |
| 12b | Subgroups and interactions | Not performed; stated in Section 4.3 (no stratification by age, sex or cause subgroup) |
| 12c | Missing data | Section 2.6 (temperature: all 168 months complete); see RECORD 12.2 for deaths |
| 12d | Design-specific (loss to follow-up, matching, sampling) | Not applicable: complete count of registered deaths |
| 12e | Sensitivity analyses | Sections 2.4 and 2.7; Suppl., COVID-19 period, Temperature and the calendar, Training window |
| RECORD 12.1 | Investigators' access to the database | Section 2.1: complete public microdata of SIM distributed by DATASUS; no restricted access |
| RECORD 12.2 | Data cleaning methods | Section 2.1: no record was excluded for an invalid date of death; no other cleaning step |
| RECORD 12.3 | Linkage methods and quality | Not applicable: no linkage |
| 13a-c | Numbers at each stage; flow diagram | Section 2.1: 4,317,224 records, 1,217,427 with cardiovascular underlying cause, 168 monthly points |
| RECORD 13.1 | Selection of the study population, including filtering by data quality | Section 2.1 (selection by underlying cause); see RECORD 12.2 |
| 14a | Characteristics of the data | Section 2.1 (mean, minimum and maximum of the series); Figure 1 |
| 14b | Missing data per variable | Section 2.6 (temperature); see RECORD 12.2 (deaths) |
| 14c | Follow-up time | Not applicable |
| 15 | Outcome events or summary measures over time | Section 2.1; Figure 1 |
| 16a | Estimates and their precision | Sections 3.1 to 3.6; Tables 1 to 6 (95% bootstrap intervals and p values) |
| 16b | Category boundaries | Not applicable |
| 16c | Relative into absolute risk | Not applicable: absolute errors (deaths per month) are reported in Tables 1 and 4 |
| 17 | Other analyses (subgroups, sensitivity) | Sections 3.2, 3.3 and 3.4; Suppl., all sections after Computing environment |
| 18 | Key results | Section 4, first paragraph |
| 19 | Limitations, direction and magnitude of bias | Section 4.3 |
| RECORD 19.1 | Implications of using data not collected for the research question (misclassification, missing data, changing eligibility) | Section 4.3: counts rather than rates (population growth and ageing), ill-defined causes not redistributed (cause misclassification and trend change) |
| 20 | Cautious overall interpretation | Sections 4.1 and 4.2 |
| 21 | Generalisability | Section 4.3 (single state aggregate, smoother than municipal or regional series) and Section 4.4 |
| 22 | Funding and role of funders | Title page (CAPES, Finance Code 001) and Mandatory Publication Form |
| RECORD 22.1 | Access to protocol, raw data and programming code | Section 2.8 (code, aggregated series and all forecasts in the study repository; address in the Mandatory Publication Form to keep review blind) |
