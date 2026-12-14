# Energiesystem Deutschland 2015–2025

[![Studie DOI](https://img.shields.io/badge/Studie-10.5281%2Fzenodo.24341518-blue)](https://zenodo.org/records/24341519) [![Code DOI](https://zenodo.org/badge/1452442782.svg)](https://doi.org/10.5281/zenodo.24116809)

Programme, Eingabedaten und Ergebnisse zur Arbeit **„Vom Mengenziel zur Systemfrage. Kosten- und Systemwirkungen der deutschen Stromwende 2015–2025“** von Thomas Marcus Köhler (THE PATTERN MIND, Leipzig).

**Die vollständige Studie (95 Seiten, Preprint) steht auf Zenodo:** [zenodo.org/records/24341519](https://zenodo.org/records/24341519) (DOI für alle Fassungen: 10.5281/zenodo.24341518; Fassung 1.0: 10.5281/zenodo.24341519)

*English summary:* This repository contains the code, input data and results of an empirical analysis of Germany's power system based on hourly open data from the Federal Network Agency (SMARD), 2015–2025. Eight system models and four robustness checks cover peak residual load, dark doldrums, battery economics, merit order, solar cannibalisation, the value of flexibility, cross-border trade and a 2030 scenario.

## Zentrale Ergebnisse

- **Die Spitze bleibt das Kernproblem.** Trotz 81 % höherer Wind- und PV-Erzeugung sank die Spitzenresiduallast zwischen 2015 und 2025 nur um 9,5 % auf 68,3 GW, seit 2022 überwiegend wegen gesunkener Nachfrage. In den kritischsten Stunden liefert ein Gigawatt Wind an Land im Mittel 43 MW.
- **Solarstrom verliert mit steigendem Anteil an Marktwert.** Jeder Prozentpunkt PV-Anteil an der Netzlast geht mit einer um 3,8 Prozentpunkte niedrigeren Capture Rate einher; 2025 erzielte Solarstrom 51,6 % des durchschnittlichen Börsenpreises.
- **Flexibilität gewinnt an Wert.** Je Prozentpunkt PV-Anteil liegt die tägliche Preisspreizung um 7,8 €/MWh höher. Großbatteriespeicher erreichen mit den Preisen von 2025 einen Break-even von 231 bis 274 €/kWh und liegen damit über dem europäischen Systempreis von rund 160 €/kWh.
- **Überschüsse wachsen schneller als ihre Verwertung.** Mit den Ausbauzielen 2030 entstehen bei heutiger Last je nach Wetterjahr 76 bis 117 TWh Überschuss, während die Spitze kaum sinkt.
- **Versorgungssicherheit hängt zunehmend am europäischen Verbund.** Importe deckten 2025 im Mittel 18 % der Residuallast in den 100 kritischsten Stunden.

![Capture Rate Solar gegen den PV-Anteil an der Netzlast](ergebnisse/19_kannibalisierung_robust.png)

## Inhalt

| Datei / Ordner | Inhalt |
| --- | --- |
| `smard_analyse.py` | Datenabruf über die SMARD-Schnittstelle mit Zwischenspeicher, Aufbereitung, Validierung an Referenzwerten |
| `systemmodelle.py` | Modelle C1–C8, Robustheitsprüfungen R1–R4, Anwendungsfälle D1–D5, Grafiken, Kennzahlen, Plausibilitätstests |
| `eingaben/` | Ergänzende Jahreswerte: installierte Leistung (UBA/AGEE-Stat), Bruttostromverbrauch (BDEW/AGEB), Strompreisbestandteile (BDEW), Verbraucherpreisindex (Destatis) |
| `ergebnisse/` | Alle Grafiken, Kennzahlentabellen, Regressionstabellen, Methodennotizen und das Protokoll der Plausibilitätstests des finalen Laufs |

## Reproduktion

Voraussetzung: Python 3.10 oder neuer und eine Internetverbindung für den ersten Lauf.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python systemmodelle.py --module alle
```

Der erste Lauf lädt die SMARD-Zeitreihen 2015–2025 und dauert je nach Verbindung 20 bis 50 Minuten; weitere Läufe nutzen den lokalen Zwischenspeicher. Ohne Internet zeigt `python systemmodelle.py --module alle --quelle demo` die Funktionsweise mit synthetischen, als Demodaten gekennzeichneten Werten.

Alle Annahmen stehen gebündelt im Konfigurationsblock am Anfang von `systemmodelle.py`, jeweils mit Quellenangabe. Jeder Lauf prüft sich mit eingebauten Plausibilitätstests selbst; das Protokoll steht in `ergebnisse/plausibilitaet.txt`.

## Methodische Hinweise

- Regressionen sind Schätzungen in reduzierter Form; Standardfehler werden zusätzlich nach Newey-West (autokorrelationsrobust) ausgewiesen, Konfidenzintervalle per Blockbootstrap.
- Szenario- und Investitionsrechnungen sind bedingte Aussagen auf Basis der ausgewiesenen Annahmen.
- Die Modelle betrachten Deutschland ohne Netzengpässe und berücksichtigen nur den Day-Ahead-Markt.

## Datenquellen

Strommarktdaten: Bundesnetzagentur | SMARD.de. Ergänzende Daten: UBA/AGEE-Stat, AG Energiebilanzen/BDEW, BDEW-Strompreisanalyse, Destatis, Eurostat. Die Nutzungsbedingungen der jeweiligen Datenquellen gelten; die Quellenangabe „Bundesnetzagentur | SMARD.de“ ist bei Weiterverwendung der SMARD-Daten anzugeben.

## Lizenz und Zitation

Programmcode: MIT-Lizenz (siehe `LICENSE`). Zitationsangaben stehen in `CITATION.cff`.

**Studie zitieren:**
Köhler, T. M. (2026). *Vom Mengenziel zur Systemfrage. Kosten- und Systemwirkungen der deutschen Stromwende 2015–2025* (Version 1.0) [Preprint]. Zenodo. https://doi.org/10.5281/zenodo.24341518

**Programme zitieren:**
Köhler, T. M. (2026). *Energiesystem Deutschland 2015–2025: Programme zur Systemanalyse* (Version 1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.24116809

## Hinweis zur Entstehung

Die Programme wurden KI-gestützt mit Claude (Anthropic) entwickelt. Fragestellung, Analysedesign, Prüfung und Bewertung der Ergebnisse liegen beim Autor.
