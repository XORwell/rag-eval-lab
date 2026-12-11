# SOP-014: Release Gates, Hemolux Analyzer

Ein Release der Analyzer-Software wird nur freigegeben, wenn alle vier Gates erfuellt sind.

- Gate 1, Testabdeckung: alle Anforderungen mit Prioritaet "critical" haben mindestens einen verlinkten, bestandenen Verifikationstest.
- Gate 2, Automatisierung: die Regressionssuite laeuft vollstaendig in der CI-Pipeline, maximal zwei als "known flaky" markierte Tests sind erlaubt.
- Gate 3, Nachweise: pro Testlauf liegen Video, Verifikationsergebnis und eine eindeutige Konfigurations-ID im Archiv.
- Gate 4, Freigabe: der Software Test Group Leader zeichnet die Freigabe namentlich.

Offene Findings der Klasse "major" blockieren das Release. Findings der Klasse "minor" duerfen mit dokumentierter Begruendung uebertragen werden.
