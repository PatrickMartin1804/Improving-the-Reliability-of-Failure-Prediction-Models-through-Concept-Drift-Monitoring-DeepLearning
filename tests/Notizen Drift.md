# Drift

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
