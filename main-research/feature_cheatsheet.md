# Шпаргалка по признакам для Optuna

Берём набор **`+ поступление × выписка`** для прогноза ранней повторной госпитализации к выписке. В нём **78 признаков**, из которых **42 категориальных** и **36 числовых**, включая бинарные флаги.

Запусти первые две кодовые ячейки [feature_research.ipynb](feature_research.ipynb). Они соберут признаки, цель и пять общих фолдов по пациентам.

```python
X, cat_features = feature_sets[interaction_name]
y = target

for fit, evaluate in folds:
    X_fit, X_eval = X.iloc[fit].copy(), X.iloc[evaluate].copy()
    y_fit, y_eval = y.iloc[fit], y.iloc[evaluate]

    for frame in (X_fit, X_eval):
        frame[cat_features] = frame[cat_features].astype("string").fillna("__missing__").astype(object)

    # Передавай cat_features в CatBoostClassifier.
```

`patient_nbr` нужен для разбиения. `readmitted` задаёт цель `readmitted == "<30"`. Идентификаторы `patient_nbr`, `encounter_id` и исходная метка `readmitted` исключены из `X`. Для Optuna сравниваем среднюю ROC AUC по `folds`.

## 47 исходных столбцов

| Блок | Тип | Поля |
|---|---|---|
| Пациент | Категории | `race`, `gender`, `age`, `weight` |
| Маршрут и запись | Категории | `admission_type_id`, `admission_source_id`, `discharge_disposition_id`, `payer_code`, `medical_specialty` |
| Объём помощи и диагнозы | Числа | `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_diagnoses` |
| Обращения за предыдущий год | Числа | `number_outpatient`, `number_emergency`, `number_inpatient` |
| Точные диагнозы | Категории | `diag_1`, `diag_2`, `diag_3` |
| Лабораторные результаты | Категории | `max_glu_serum`, `A1Cresult` |
| Терапия | Категории | `metformin`, `repaglinide`, `nateglinide`, `chlorpropamide`, `glimepiride`, `acetohexamide`, `glipizide`, `glyburide`, `tolbutamide`, `pioglitazone`, `rosiglitazone`, `acarbose`, `miglitol`, `troglitazone`, `tolazamide`, `examide`, `citoglipton`, `insulin`, `glyburide-metformin`, `glipizide-metformin`, `glimepiride-pioglitazone`, `metformin-rosiglitazone`, `metformin-pioglitazone`, `change`, `diabetesMed` |

## 31 добавленный признак

| Блок | Поля и смысл |
|---|---|
| Диагнозы, 22 | `primary_diagnosis_group` — категория основного диагноза. `distinct_diagnosis_groups` — число различных групп среди трёх диагнозов без пропусков. Ещё 20 бинарных флагов показывают, встречается ли группа в `diag_2` или `diag_3`. |
| Детализация диабета, 8 | `diabetes_type` — категория типа по имеющимся кодам. Числовые флаги `diabetes_uncontrolled`, `diabetes_renal_complication`, `diabetes_eye_complication`, `diabetes_neurological_complication`, `diabetes_peripheral_complication`, `diabetes_acute_complication`. `diabetes_complications_count` — число различных групп осложнений, выделенных из кодов диабета. |
| Поступление и выписка, 1 | `admission_by_discharge` — категориальная пара из `admission_type_id` и `discharge_disposition_id`. |

<details>
<summary>Точные названия 20 флагов дополнительных диагнозов</summary>

```text
secondary_diagnosis_инфекции
secondary_diagnosis_новообразования
secondary_diagnosis_эндокринные и обменные
secondary_diagnosis_болезни крови
secondary_diagnosis_психические расстройства
secondary_diagnosis_нервная система и органы чувств
secondary_diagnosis_кровообращение
secondary_diagnosis_дыхательная система
secondary_diagnosis_пищеварительная система
secondary_diagnosis_мочеполовая система
secondary_diagnosis_беременность и роды
secondary_diagnosis_кожа
secondary_diagnosis_опорно-двигательная система
secondary_diagnosis_врождённые аномалии
secondary_diagnosis_перинатальный период
secondary_diagnosis_симптомы и признаки
secondary_diagnosis_травмы и отравления
secondary_diagnosis_диабет (250.xx)
secondary_diagnosis_коды E и V
secondary_diagnosis_прочее
```

</details>

Стартовые настройки CatBoost: `iterations=1050`, `depth=5`, `l2_leaf_reg=8`, `learning_rate=0.05`. Ориентир на фолдах: **ROC AUC 0,68595 и AP 0,25075**.
