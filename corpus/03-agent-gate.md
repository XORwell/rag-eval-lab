# Technische Notiz: Code-Gate fuer KI-generierte Testaenderungen

Die Testplattform erlaubt Agenten, fehlgeschlagene Tests zu reparieren. Ein Gate im Code prueft jede Agentenaenderung vor dem Commit und lehnt sie ab, wenn sie eines der folgenden Muster enthaelt.

- Ein Test wird uebersprungen, deaktiviert oder als "expected failure" markiert, obwohl er zuvor bestanden hat.
- Eine Assertion wird entfernt oder abgeschwaecht, ohne dass die zugehoerige Anforderung geaendert wurde.
- Wartezeiten werden pauschal erhoeht, um ein Timing-Problem zu verdecken.
- Die Konfigurations-ID wird im Testaufruf fest verdrahtet.

Abgelehnte Aenderungen werden mit Begruendung protokolliert und zaehlen in der Monatsstatistik als "agent reject".
