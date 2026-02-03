import os
import pandas as pd
import openpyxl
import re

# === Ordnerpfade anpassen ===
quellordner = r"C:\Users\User\Desktop\Abschlussprojekt\Daten_Ehter_Webshop\Überarbeitet\Pyton_Umspeichern_Tel"
zielordner = r"C:\Users\User\Desktop\Abschlussprojekt\Daten_Ehter_Webshop\Überarbeitet\CSV_V3"

# Zielordner erstellen, falls nicht vorhanden
os.makedirs(zielordner, exist_ok=True)

# Funktion: Ersetzt Kommazahlen (auch mit Tausenderpunkt oder €) korrekt durch Punktnotation
def ersetze_komma_in_zahlen(wert):
    if isinstance(wert, str):
        clean = wert.strip().replace("€", "").replace(" ", "")
        if re.fullmatch(r"-?[\d.]+,\d+", clean):
            clean = clean.replace(".", "").replace(",", ".")
            return clean
    return wert

# Alle Excel-Dateien im Quellordner verarbeiten
for datei_name in os.listdir(quellordner):
    if datei_name.endswith(".xlsx"):
        excel_pfad = os.path.join(quellordner, datei_name)
        print(f"Verarbeite: {excel_pfad}")

        try:
            # Excel-Datei einlesen (alle Zellen als Text)
            df = pd.read_excel(excel_pfad, dtype=str, engine="openpyxl")

            # Alle Spalten durchgehen und Werte umwandeln
            for spalte in df.columns:
                df[spalte] = df[spalte].map(ersetze_komma_in_zahlen)

            # CSV-Dateinamen erstellen
            csv_name = os.path.splitext(datei_name)[0] + ".csv"
            csv_pfad = os.path.join(zielordner, csv_name)

            # Als CSV mit UTF-8-BOM speichern (Excel-kompatibel, Umlaute erhalten)
            df.to_csv(csv_pfad, index=False, encoding="utf-8-sig")
            print(f"Gespeichert in: {csv_pfad}")

        except Exception as e:
            print(f"Fehler beim Verarbeiten von {datei_name}: {e}")

print("Alle Dateien erfolgreich verarbeitet.")
