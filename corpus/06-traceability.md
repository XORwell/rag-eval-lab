# Traceability im ALM-Werkzeug

Jede Anforderung traegt eine eindeutige ID und ist mit mindestens einem Verifikationstest verlinkt. Die Verlinkung wird im ALM-Werkzeug gepflegt, nicht in der Testautomatisierung.

Ein Traceability-Report wird vor jedem Release erzeugt und listet drei Zahlen: Anforderungen ohne Test, Tests ohne Anforderung, und Tests mit fehlgeschlagenem letzten Lauf. Alle drei Zahlen muessen fuer "critical" Anforderungen null sein.
