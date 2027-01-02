# 提交檔

## final/：最終的兩個提交

| 檔案 | 內容 | Public | md5 |
|---|---|---:|---|
| [submission-63b-49.csv](final/submission-63b-49.csv) | 49 的標籤；證據：57 的 LLM 補全第 5 句＋63b 兄弟陳述句共識換第 5 句 | 0.901 | `2c4de5fda0da0d4475510e616fa74a77` |
| [submission-66-49.csv](final/submission-66-49.csv) | 63b-49 再去除重複的證據句（標籤相同，34 列證據不同） | 0.901 | `ee5b039a30039b37ac136d1ad330a833` |

這兩個檔案是 `bert_student_output/past_submissions/` 中同名檔案的複本（notebook 從原位置讀取，所以原檔不搬動）。各自的 notebook 在專案根目錄：`NLP_HW3_NTHU_115065538_kaggle_63b-49.ipynb`、`NLP_HW3_NTHU_115065538_kaggle_66-49.ipynb`。

## 所有提交（依編號排序）

每個 submission 一個資料夾，都在 [`bert_student_output/past_submissions/`](../bert_student_output/past_submissions)；除了 CSV，還有 dev 預測、證據與診斷檔。Public 分數來自 [`record`](../bert_student_output/past_submissions/record) 與 [`EXPERIMENT_LOG.md`](../EXPERIMENT_LOG.md)；`—` 表示沒有上傳或沒有紀錄。同一個資料夾中有多個上傳過的 CSV 時，分別列出。每一次的改變與 dev 分數見 `EXPERIMENT_LOG.md`。

| Submission | 主要的 CSV | Public |
|---|---|---|
| 1 | [submission-1.csv](../bert_student_output/past_submissions/submission-1/submission-1.csv) | 0.800 |
| 2 | [submission-2.csv](../bert_student_output/past_submissions/submission-2/submission-2.csv) | 0.881 |
| 3 | [submission-3.csv](../bert_student_output/past_submissions/submission-3/submission-3.csv) | 0.872 |
| 4 | [submission-4.csv](../bert_student_output/past_submissions/submission-4/submission-4.csv) | 0.890 |
| 5 | [submission-5.csv](../bert_student_output/past_submissions/submission-5/submission-5.csv) | 0.881 |
| 6 | [submission-6.csv](../bert_student_output/past_submissions/submission-6/submission-6.csv) | 0.883 |
| 7 | [submission-7.csv](../bert_student_output/past_submissions/submission-7/submission-7.csv) | 0.874 |
| 8 | [submission-8.csv](../bert_student_output/past_submissions/submission-8/submission-8.csv) | 0.888 |
| 9 | [submission-9.csv](../bert_student_output/past_submissions/submission-9/submission-9.csv) | 0.882 |
| 10 | [submission-10.csv](../bert_student_output/past_submissions/submission-10/submission-10.csv) | 10-preselect200: 0.886 |
| 10b | [submission-10b.csv](../bert_student_output/past_submissions/submission-10b/submission-10b.csv) | — |
| 11 | [submission-11.csv](../bert_student_output/past_submissions/submission-11/submission-11.csv) | — |
| 11b | [submission-11b.csv](../bert_student_output/past_submissions/submission-11b/submission-11b.csv) | 0.881 |
| 12 | [submission-12.csv](../bert_student_output/past_submissions/submission-12/submission-12.csv) | 12-qualified-titles-qualified: 0.882 |
| 13 | [submission-13-deberta-plus-sub6.csv](../bert_student_output/past_submissions/submission-13/submission-13-deberta-plus-sub6.csv) | 0.887 |
| 14 | [submission-14.csv](../bert_student_output/past_submissions/submission-14/submission-14.csv) | 0.887 |
| 15 | [submission-15.csv](../bert_student_output/past_submissions/submission-15/submission-15.csv) | 0.890 |
| 16 | [submission-16.csv](../bert_student_output/past_submissions/submission-16/submission-16.csv) | — |
| 16b | [submission-16b.csv](../bert_student_output/past_submissions/submission-16b/submission-16b.csv) | 0.888 |
| 17 | [submission-17.csv](../bert_student_output/past_submissions/submission-17/submission-17.csv) | — |
| 17b | [submission-17b.csv](../bert_student_output/past_submissions/submission-17b/submission-17b.csv) | 0.888 |
| 18 | [submission-18.csv](../bert_student_output/past_submissions/submission-18/submission-18.csv) | — |
| 18b | [submission-18b.csv](../bert_student_output/past_submissions/submission-18b/submission-18b.csv) | 0.882 |
| 19 | [submission-19.csv](../bert_student_output/past_submissions/submission-19/submission-19.csv) | — |
| 19b | [submission-19b.csv](../bert_student_output/past_submissions/submission-19b/submission-19b.csv) | — |
| 19c | [submission-19c.csv](../bert_student_output/past_submissions/submission-19c/submission-19c.csv) | — |
| 19d | [submission-19d.csv](../bert_student_output/past_submissions/submission-19d/submission-19d.csv) | 0.882 |
| 20 | [submission-20.csv](../bert_student_output/past_submissions/submission-20/submission-20.csv) | 0.891 |
| 20b | [submission-20b.csv](../bert_student_output/past_submissions/submission-20b/submission-20b.csv) | — |
| 20c | [submission-20c.csv](../bert_student_output/past_submissions/submission-20c/submission-20c.csv) | 0.891 |
| 20d | [submission-20d.csv](../bert_student_output/past_submissions/submission-20d/submission-20d.csv) | — |
| 20e | [submission-20e.csv](../bert_student_output/past_submissions/submission-20e/submission-20e.csv) | 0.895 |
| 20f | [submission-20f.csv](../bert_student_output/past_submissions/submission-20f/submission-20f.csv) | — |
| 21 | [submission-21.csv](../bert_student_output/past_submissions/submission-21/submission-21.csv) | — |
| 21b | [submission-21b.csv](../bert_student_output/past_submissions/submission-21b/submission-21b.csv) | — |
| 21c | [submission-21c.csv](../bert_student_output/past_submissions/submission-21c/submission-21c.csv) | — |
| 22 | [submission-22.csv](../bert_student_output/past_submissions/submission-22/submission-22.csv) | 0.901 |
| 22b | [submission-22b.csv](../bert_student_output/past_submissions/submission-22b/submission-22b.csv) | — |
| 22c | [submission-22c.csv](../bert_student_output/past_submissions/submission-22c/submission-22c.csv) | — |
| 22d | [submission-22d.csv](../bert_student_output/past_submissions/submission-22d/submission-22d.csv) | — |
| 22e | [submission-22e.csv](../bert_student_output/past_submissions/submission-22e/submission-22e.csv) | — |
| 22f | [submission-22f.csv](../bert_student_output/past_submissions/submission-22f/submission-22f.csv) | — |
| 23 | [submission-23.csv](../bert_student_output/past_submissions/submission-23/submission-23.csv) | — |
| 23b | [submission-23b.csv](../bert_student_output/past_submissions/submission-23b/submission-23b.csv) | — |
| 23c | [submission-23c.csv](../bert_student_output/past_submissions/submission-23c/submission-23c.csv) | — |
| 23d | [submission-23d.csv](../bert_student_output/past_submissions/submission-23d/submission-23d.csv) | — |
| 24 | [submission-24.csv](../bert_student_output/past_submissions/submission-24/submission-24.csv) | — |
| 24b | [submission-24b.csv](../bert_student_output/past_submissions/submission-24b/submission-24b.csv) | 0.899 |
| 24c | [submission-24c.csv](../bert_student_output/past_submissions/submission-24c/submission-24c.csv) | — |
| 24d | [submission-24d.csv](../bert_student_output/past_submissions/submission-24d/submission-24d.csv) | — |
| 24e | [submission-24e.csv](../bert_student_output/past_submissions/submission-24e/submission-24e.csv) | 0.902 |
| 25 | [submission-25.csv](../bert_student_output/past_submissions/submission-25/submission-25.csv) | — |
| 25b | [submission-25b.csv](../bert_student_output/past_submissions/submission-25b/submission-25b.csv) | — |
| 25c | [submission-25c.csv](../bert_student_output/past_submissions/submission-25c/submission-25c.csv) | — |
| 26 | [submission-26.csv](../bert_student_output/past_submissions/submission-26/submission-26.csv) | — |
| 26b | [submission-26b.csv](../bert_student_output/past_submissions/submission-26b/submission-26b.csv) | — |
| 26d | [submission-26d.csv](../bert_student_output/past_submissions/submission-26d/submission-26d.csv) | — |
| 27 | [submission-27.csv](../bert_student_output/past_submissions/submission-27/submission-27.csv) | 0.901 |
| 27b | [submission-27b.csv](../bert_student_output/past_submissions/submission-27b/submission-27b.csv) | 0.900 |
| 27c | [submission-27c.csv](../bert_student_output/past_submissions/submission-27c/submission-27c.csv) | — |
| 27d | [submission-27d.csv](../bert_student_output/past_submissions/submission-27d/submission-27d.csv) | — |
| 27e | [submission-27e.csv](../bert_student_output/past_submissions/submission-27e/submission-27e.csv) | — |
| 27f | [submission-27f.csv](../bert_student_output/past_submissions/submission-27f/submission-27f.csv) | — |
| 28 | [submission-28.csv](../bert_student_output/past_submissions/submission-28/submission-28.csv) | — |
| 28b | [submission-28b.csv](../bert_student_output/past_submissions/submission-28b/submission-28b.csv) | — |
| 28c | [submission-28c.csv](../bert_student_output/past_submissions/submission-28c/submission-28c.csv) | — |
| 28d | [submission-28d.csv](../bert_student_output/past_submissions/submission-28d/submission-28d.csv) | — |
| 28e | [submission-28e.csv](../bert_student_output/past_submissions/submission-28e/submission-28e.csv) | — |
| 28f | [submission-28f.csv](../bert_student_output/past_submissions/submission-28f/submission-28f.csv) | — |
| 28g | [submission-28g.csv](../bert_student_output/past_submissions/submission-28g/submission-28g.csv) | — |
| 28h | [submission-28h.csv](../bert_student_output/past_submissions/submission-28h/submission-28h.csv) | — |
| 28i | [submission-28i.csv](../bert_student_output/past_submissions/submission-28i/submission-28i.csv) | — |
| 28j | [submission-28j.csv](../bert_student_output/past_submissions/submission-28j/submission-28j.csv) | — |
| 28k | [submission-28k.csv](../bert_student_output/past_submissions/submission-28k/submission-28k.csv) | — |
| 28l | [submission-28l.csv](../bert_student_output/past_submissions/submission-28l/submission-28l.csv) | — |
| 28m | [submission-28m.csv](../bert_student_output/past_submissions/submission-28m/submission-28m.csv) | — |
| 28n | [submission-28n.csv](../bert_student_output/past_submissions/submission-28n/submission-28n.csv) | — |
| 28o | [submission-28o.csv](../bert_student_output/past_submissions/submission-28o/submission-28o.csv) | 0.901 |
| 29 | [submission-29.csv](../bert_student_output/past_submissions/submission-29/submission-29.csv) | — |
| 29b | [submission-29b.csv](../bert_student_output/past_submissions/submission-29b/submission-29b.csv) | — |
| 29c | [submission-29c.csv](../bert_student_output/past_submissions/submission-29c/submission-29c.csv) | — |
| 29d | [submission-29d.csv](../bert_student_output/past_submissions/submission-29d/submission-29d.csv) | — |
| 29e | [submission-29e.csv](../bert_student_output/past_submissions/submission-29e/submission-29e.csv) | 0.901 |
| 30 | [submission-30.csv](../bert_student_output/past_submissions/submission-30/submission-30.csv) | 0.899 |
| 30b | [submission-30b.csv](../bert_student_output/past_submissions/submission-30b/submission-30b.csv) | — |
| 30c | [submission-30c.csv](../bert_student_output/past_submissions/submission-30c/submission-30c.csv) | — |
| 30d | [submission-30d.csv](../bert_student_output/past_submissions/submission-30d/submission-30d.csv) | — |
| 30e | [submission-30e.csv](../bert_student_output/past_submissions/submission-30e/submission-30e.csv) | 0.898 |
| 31 | [submission-31.csv](../bert_student_output/past_submissions/submission-31/submission-31.csv) | — |
| 32 | [submission-32.csv](../bert_student_output/past_submissions/submission-32/submission-32.csv) | — |
| 33 | [submission-33.csv](../bert_student_output/past_submissions/submission-33/submission-33.csv) | — |
| 34 | [submission-34.csv](../bert_student_output/past_submissions/submission-34/submission-34.csv) | — |
| 35 | [submission-35.csv](../bert_student_output/past_submissions/submission-35/submission-35.csv) | — |
| 35b | [submission-35b.csv](../bert_student_output/past_submissions/submission-35b/submission-35b.csv) | — |
| 36 | [submission-36.csv](../bert_student_output/past_submissions/submission-36/submission-36.csv) | — |
| 37 | [submission-37.csv](../bert_student_output/past_submissions/submission-37/submission-37.csv) | — |
| 37b | [submission-37b.csv](../bert_student_output/past_submissions/submission-37b/submission-37b.csv) | — |
| 37c | [submission-37c.csv](../bert_student_output/past_submissions/submission-37c/submission-37c.csv) | 0.898 |
| 37d | [submission-37d.csv](../bert_student_output/past_submissions/submission-37d/submission-37d.csv) | — |
| 37e | [submission-37e.csv](../bert_student_output/past_submissions/submission-37e/submission-37e.csv) | 0.901 |
| 37f | [submission-37f.csv](../bert_student_output/past_submissions/submission-37f/submission-37f.csv) | — |
| 38 | [submission-38.csv](../bert_student_output/past_submissions/submission-38/submission-38.csv) | — |
| 38c | [submission-38c.csv](../bert_student_output/past_submissions/submission-38c/submission-38c.csv) | — |
| 39v | [submission-39v.csv](../bert_student_output/past_submissions/submission-39v/submission-39v.csv) | — |
| 40 | [submission-40.csv](../bert_student_output/past_submissions/submission-40/submission-40.csv) | — |
| 41a | [submission-41a.csv](../bert_student_output/past_submissions/submission-41a/submission-41a.csv) | — |
| 41b | [submission-41b.csv](../bert_student_output/past_submissions/submission-41b/submission-41b.csv) | — |
| 41c | [submission-41c.csv](../bert_student_output/past_submissions/submission-41c/submission-41c.csv) | 0.901 |
| 42 | [submission-42.csv](../bert_student_output/past_submissions/submission-42/submission-42.csv) | — |
| 42t | [submission-42t.csv](../bert_student_output/past_submissions/submission-42t/submission-42t.csv) | 0.900 |
| 43a | [submission-43a.csv](../bert_student_output/past_submissions/submission-43a/submission-43a.csv) | — |
| 43b | [submission-43b.csv](../bert_student_output/past_submissions/submission-43b/submission-43b.csv) | — |
| 43c | [submission-43c.csv](../bert_student_output/past_submissions/submission-43c/submission-43c.csv) | — |
| 46b | [submission-46b.csv](../bert_student_output/past_submissions/submission-46b/submission-46b.csv) | — |
| 46c | [submission-46c.csv](../bert_student_output/past_submissions/submission-46c/submission-46c.csv) | — |
| 46e | [submission-46e.csv](../bert_student_output/past_submissions/submission-46e/submission-46e.csv) | — |
| 46f | [submission-46f.csv](../bert_student_output/past_submissions/submission-46f/submission-46f.csv) | — |
| 46g | [submission-46g.csv](../bert_student_output/past_submissions/submission-46g/submission-46g.csv) | — |
| 46h | [submission-46h.csv](../bert_student_output/past_submissions/submission-46h/submission-46h.csv) | — |
| 46i | [submission-46i.csv](../bert_student_output/past_submissions/submission-46i/submission-46i.csv) | — |
| 46j | [submission-46j.csv](../bert_student_output/past_submissions/submission-46j/submission-46j.csv) | — |
| 46k | [submission-46k.csv](../bert_student_output/past_submissions/submission-46k/submission-46k.csv) | — |
| 46l | [submission-46l.csv](../bert_student_output/past_submissions/submission-46l/submission-46l.csv) | — |
| 46m | [submission-46m.csv](../bert_student_output/past_submissions/submission-46m/submission-46m.csv) | — |
| 49 | [submission-49.csv](../bert_student_output/past_submissions/submission-49/submission-49.csv) | 0.901 |
| 49a | [submission-49a.csv](../bert_student_output/past_submissions/submission-49a/submission-49a.csv) | — |
| 49b | [submission-49b.csv](../bert_student_output/past_submissions/submission-49b/submission-49b.csv) | — |
| 49c | [submission-49c.csv](../bert_student_output/past_submissions/submission-49c/submission-49c.csv) | — |
| 49d | [submission-49d.csv](../bert_student_output/past_submissions/submission-49d/submission-49d.csv) | 0.900 |
| 49e | [submission-49e.csv](../bert_student_output/past_submissions/submission-49e/submission-49e.csv) | — |
| 49f | [submission-49f.csv](../bert_student_output/past_submissions/submission-49f/submission-49f.csv) | — |
| 49g | [submission-49g.csv](../bert_student_output/past_submissions/submission-49g/submission-49g.csv) | — |
| 49g-weighted | [submission-49g-weighted.csv](../bert_student_output/past_submissions/submission-49g-weighted/submission-49g-weighted.csv) | 0.895 |
| 49s | [submission-49s.csv](../bert_student_output/past_submissions/submission-49s/submission-49s.csv) | — |
| 57-41c | [submission-57-41c.csv](../bert_student_output/past_submissions/submission-57-41c/submission-57-41c.csv) | — |
| 57-49 | [submission-57-49.csv](../bert_student_output/past_submissions/submission-57-49/submission-57-49.csv) | 0.901 |
| 59-41c | [submission-59-41c.csv](../bert_student_output/past_submissions/submission-59-41c/submission-59-41c.csv) | — |
| 59-49 | [submission-59-49.csv](../bert_student_output/past_submissions/submission-59-49/submission-59-49.csv) | 0.894 |
| 59c-49 | [submission-59c-49.csv](../bert_student_output/past_submissions/submission-59c-49/submission-59c-49.csv) | — |
| 59i-49 | [submission-59i-49.csv](../bert_student_output/past_submissions/submission-59i-49/submission-59i-49.csv) | — |
| 61-49 | [submission-61-49.csv](../bert_student_output/past_submissions/submission-61-49/submission-61-49.csv) | — |
| 63-41c | [submission-63-41c.csv](../bert_student_output/past_submissions/submission-63-41c/submission-63-41c.csv) | — |
| 63-49 | [submission-63-49.csv](../bert_student_output/past_submissions/submission-63-49/submission-63-49.csv) | — |
| 63b-41c | [submission-63b-41c.csv](../bert_student_output/past_submissions/submission-63b-41c/submission-63b-41c.csv) | — |
| 63b-49 **final** | [submission-63b-49.csv](../bert_student_output/past_submissions/submission-63b-49/submission-63b-49.csv) | 0.901 |
| 66-41c | [submission-66-41c.csv](../bert_student_output/past_submissions/submission-66-41c/submission-66-41c.csv) | 0.901 |
| 66-49 **final** | [submission-66-49.csv](../bert_student_output/past_submissions/submission-66-49/submission-66-49.csv) | 0.901 |
| 66-49-weights | [submission-66-49-weights.csv](../bert_student_output/past_submissions/submission-66-49-weights/submission-66-49-weights.csv) | 0.901 |
| 73-41c | [submission-73-41c.csv](../bert_student_output/past_submissions/submission-73-41c/submission-73-41c.csv) | — |
| 73-49 | [submission-73-49.csv](../bert_student_output/past_submissions/submission-73-49/submission-73-49.csv) | — |
| 76A-single | [submission-76A-single.csv](../bert_student_output/past_submissions/submission-76A-single/submission-76A-single.csv) | 0.887 |
| 76B-firstpass | [submission-76B-firstpass.csv](../bert_student_output/past_submissions/submission-76B-firstpass/submission-76B-firstpass.csv) | 0.896 |
