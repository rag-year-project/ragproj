# Финализация лексического поиска

- [Итоговый отчёт второй части](../checkpoint_3/part_2_lexical_retrieval.md), [краткое резюме](final_summary.md) и [ноутбук](../../notebooks/lexical_retrieval_finalization.ipynb).
- [Утверждённый снимок Gold v2](../../data/meta/lexical_gold_v2/README.md) и [официальные метрики](official_gold_v2/). Три среза рассчитаны на архивных выдачах PR №8.
- [Очередь неизвестных суждений](review_queue.csv), [визуальное ревью](review_summary.md) и [изменения разметки](gold_changes.csv). CSV экспертного ревью фиксируют предложения до утверждения. Официальные статусы зафиксированы в отдельном снимке.
- [Интеграционный аудит](integration_audit.md), [совместимость с PR №1–11](https://github.com/rag-year-project/ragproj/blob/v0.3.0/reports/lexical_finalization/compatibility_matrix.csv), [контракт E5 и генератора](../../docs/retrieval_integration_contract.md) и [протокол оценщика](../../docs/rag_evaluation_protocol.md).
- [Предварительные метрики](pilot_regrade.csv) и [индивидуальные строки предварительного прогона](https://github.com/rag-year-project/ragproj/blob/v0.3.0/reports/lexical_finalization/pilot_regrade_per_question.csv) оставлены для сравнения. Пересчёт после утверждения дал те же значения на тех же выдачах. [Результаты PR №10](pr10_results.md) используют отдельное разбиение и сценарии поиска.

Исторические отчёты [v1](../lexical_pilot/), [v2](../lexical_v2/) и [v3](../lexical_v3/) сохранены. Нового независимого слепого набора нет.
