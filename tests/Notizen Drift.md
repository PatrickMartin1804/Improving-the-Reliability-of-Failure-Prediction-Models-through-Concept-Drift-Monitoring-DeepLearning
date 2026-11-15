## Drift

Zehn Batches. `drift_strength` geht von 0 bis 1. Derselbe Wert schiebt Preise und Betrug.

Normale Zahlungen bleiben gleich, nur der Betrag steigt. Am Anfang Log-Betrag etwa 3,3, am Ende etwa 4,0. Der Anstieg pro Batch ist klein.

**Fraud A** ist der Betrug am Anfang. Nachts, hoher Betrag. Sonst wie eine normale Zahlung. Das Modell lernt: Nacht und hoher Betrag sind verdächtig.

**Fraud B** ist der Betrug am Ende. Häufigere kleine Abbuchungen, etwa 3,5 in der letzten Stunde statt 1,2, zu normalen Uhrzeiten. Der Betrag bleibt um 3,5, während normale Einkäufe auf etwa 4,0 steigen.

In der Mischung ist `drift_strength` der Anteil der Betrugszeilen mit Muster B. Der Rest bleibt Muster A. Der Betrag normaler Zahlungen wandert linear mit: Mittel `3,3 + drift_strength * 0,7`.

Was sich ändert, sind Mittelwerte. Die übrigen Spalten bleiben auf den normalen Werten.

| | Normal, Start | Normal, Ende | Fraud A | Fraud B |
|---|---|---|---|---|
| `log_amount` | 3,3 (Streuung 0,7) | 4,0 (Streuung 0,7) | 4,5 (Streuung 0,75) | 3,5 (Streuung 0,55) |
| Stunde | 14 Uhr, Streuung 4 | unverändert | 2:30 Uhr, Streuung 3,2 | 14 Uhr, Streuung 4 |
| Zahlungen pro Stunde | Poisson 1,2 | unverändert | Poisson 1,6 | Poisson 3,5 |

Abstand, Händlerrisiko, neues Gerät und Gerätealter ändern sich nicht. Sie sind bei Fraud A, Fraud B und normalen Zahlungen gleich.

---

## Alarm

**Verwendeter Test:** **Zwei-Stichproben-Kolmogorov-Smirnov-Test** (kurz **KS-Test**, skaliert auf dem Referenz-Batch (`N_SAMPLES = 1800`). Prüfung ohne Labels möglich.

Alle drei Detektoren prüfen spaltenweise:

- **KS All:** prüft immer alle 8 Features.
- **KS PCA:** Bilden der Hauptkomponenten
- **KS FI:** liest aus dem Random Forest des Referenz-Batches die Feature-Wichtigkeit (`feature_importances_`) aus. Bei 8 Features liegt der Durchschnitt fest bei `1 / 8 = 0,125` **(12,5 %)**. Nur Spalten `>= 0,125` bleiben im Test, alles `< 0,125` fliegt raus.

Die vier Rausch-Spalten (`log_distance_from_usual`, `merchant_risk`, `new_device`, `log_device_age_days`) liegen in **jedem** Batch unter `0,125` und fliegen bei **KS FI** immer raus.

### Was pro Referenz-Batch bei KS FI bleibt und was fliegt

| Referenz-Batch (Drift) | Bleibt drin (`>= 0,125`)                                                                               | Fliegt raus (`< 0,125`, ohne die 4 Rausch-Spalten) | KS FI Alarm ab | Warum?                                                                                                                                                                                                                   |
| ---------------------- | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Batch 0** (0,00)     | `hour_cos` (0,489), `log_amount` (0,199), `hour_sin` (0,183)                                           | `log_transactions_last_hour` (0,027)               | Batch 1        | Nur Fraud A aktiv: Uhrzeit und hoher Betrag trennen stark; `log_amount` fängt die Inflation sofort auf.                                                                                                                  |
| **Batch 1** (0,11)     | `hour_cos` (0,306), `log_amount` (0,250), `hour_sin` (0,189)                                           | `log_transactions_last_hour` (0,055)               | Batch 3        | Noch fast nur Fraud A; `log_amount` bleibt stark vertreten.                                                                                                                                                              |
| **Batch 2** (0,22)     | `hour_cos` (0,295), `hour_sin` (0,196), `log_amount` (0,157), `log_transactions_last_hour` (0,139)     | —                                                  | Batch 3        | Fraud B wächst: `log_transactions_last_hour` springt erstmals über 0,125.                                                                                                                                                |
| **Batch 3** (0,33)     | `hour_cos` (0,266), `log_transactions_last_hour` (0,168), `hour_sin` (0,162), `log_amount` (0,139)     | —                                                  | Batch 5        | Alle vier Signal-Features liegen über der Schwelle; `log_amount` sinkt langsam Richtung Schnitt.                                                                                                                         |
| **Batch 4** (0,44)     | `hour_cos` (0,309), `hour_sin` (0,176), `log_amount` (0,134), `log_transactions_last_hour` (0,127)     | —                                                  | Batch 5        | `log_amount` hält sich noch knapp über 0,125 -> Inflation löst weiter aus.                                                                                                                                               |
| **Batch 5** (0,56)     | `hour_cos` (0,241), `log_transactions_last_hour` (0,194), `hour_sin` (0,146)                           | `log_amount` **(0,117)**                           | Batch 9        | Normale Preise (~3,7) überlappen mit Betrug -> `log_amount` fliegt raus! Inflation wird unsichtbar; bei Batch 9 reicht gerade noch der Wegfall der Nacht-Betrüger in `hour_cos` (`p = 0,0084`).                          |
| **Batch 6** (0,67)     | `log_transactions_last_hour` (0,303), `hour_cos` (0,173)                                               | `log_amount` **(0,107)**, `hour_sin` (0,123)       | **nie**        | Kreuzungspunkt: Normal (~3,8) liegt genau zwischen Fraud B (3,5) und Fraud A (4,5) -> `log_amount` bleibt draußen, und der kleine Rest-Shift in den 8 % Betrugsfällen reicht in `hour_cos` nicht mehr aus (`p = 0,247`). |
| **Batch 7** (0,78)     | `log_transactions_last_hour` (0,275), `hour_cos` (0,150), `log_amount` **(0,146)**, `hour_sin` (0,131) | —                                                  | Batch 9        | Normale Zahlungen (~3,85) sind jetzt klar teurer als Fraud B (3,5) -> `log_amount` trennt wieder (umgekehrt) und kommt zurück in den Test.                                                                               |
| **Batch 8** (0,89)     | `log_transactions_last_hour` (0,295), `log_amount` **(0,148)**, `hour_cos` (0,129)                     | `hour_sin` (0,108)                                 | Batch 9        | Fast nur noch Fraud B: Abbuchungen/Stunde und niedriger Betrag gegenüber teuren Normalzahlungen dominieren.                                                                                                              |
| **Batch 9** (1,00)     | `log_transactions_last_hour` (0,283), `log_amount` **(0,184)**                                         | `hour_cos` (0,106), `hour_sin` (0,104)             | —              | Kein Nacht-Betrug (Fraud A) mehr übrig -> beide Uhrzeit-Spalten fliegen raus; nur noch Häufigkeit und Betrag zählen.                                                                                                     |

