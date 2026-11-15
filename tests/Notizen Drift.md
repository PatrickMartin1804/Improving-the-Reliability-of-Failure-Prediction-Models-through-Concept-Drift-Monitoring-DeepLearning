# Drift

Zehn Batches. `drift_strength` geht von 0 bis 1. Derselbe Wert schiebt Preise und Betrug.

Normale Zahlungen bleiben gleich, nur der Betrag steigt. Am Anfang Log-Betrag etwa 3,3, am Ende etwa 4,8. Alles wird teurer.

**Fraud A** ist der Betrug am Anfang. Nachts, hoher Betrag. Sonst wie eine normale Zahlung. Das Modell lernt: Nacht und hoher Betrag sind verdächtig.

**Fraud B** ist der Betrug am Ende. Viele kleine Abbuchungen, etwa sechs in der letzten Stunde, zu normalen Uhrzeiten. Der Betrag ist klein, während normale Einkäufe teuer geworden sind.

In der Mischung ist `drift_strength` der Anteil der Betrugszeilen mit Muster B. Der Rest bleibt Muster A. Der Betrag normaler Zahlungen wandert linear mit: Mittel `3,3 + drift_strength * 1,5`.

Was sich ändert, sind Mittelwerte. Die übrigen Spalten bleiben auf den normalen Werten.

| | Normal, Start | Normal, Ende | Fraud A | Fraud B |
|---|---|---|---|---|
| `log_amount` | 3,3 (Streuung 0,7) | 4,8 (Streuung 0,7) | 4,5 (Streuung 0,75) | 3,2 (Streuung 0,55) |
| Stunde | 14 Uhr, Streuung 4 | unverändert | 2:30 Uhr, Streuung 3,2 | 14 Uhr, Streuung 4 |
| Zahlungen pro Stunde | Poisson 1,2 | unverändert | Poisson 1,6 | Poisson 6,0 |

Abstand, Händlerrisiko, neues Gerät und Gerätealter ändern sich nicht. Sie sind bei Fraud A, Fraud B und normalen Zahlungen gleich.
