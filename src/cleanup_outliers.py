"""
cleanup_outliers.py
===================
Löscht Videos mit signifikant abweichender Frame-Anzahl und füllt Lücken.

ZWECK:
------
Nach der View-Separation (view_separation.py) entstehen manchmal Videos mit
deutlich weniger Frames als der Durchschnitt. Das passiert z.B. wenn:
- Der Marker falsch erkannt wurde (zu früh/spät)
- Die Kamera während des Übergangs kurz gestoppt hat
- Ein Segment nur teilweise aufgenommen wurde

Diese "Outlier"-Videos würden die spätere Verarbeitung (Looping, Stabilisierung)
stören, da sie nicht genug Material für einen sauberen Loop haben.

FUNKTIONSWEISE:
---------------
1. Alle Videos in einem Ordner (z.B. front/) analysieren
2. Frame-Anzahl jedes Videos ermitteln
3. Median der Frame-Anzahlen berechnen (robuster als Mittelwert)
4. Schwellenwert = Median / Divisor (z.B. Median / 1.5)
5. NUR erstes und letztes Video auf Outlier prüfen
   (Mittlere Videos sind meist vollständig, Probleme treten am Anfang/Ende auf)
6. Betroffene Videos löschen und verbleibende umbenennen
   (z.B. front_01, front_03, front_04 → front_01, front_02, front_03)

WARUM MEDIAN STATT MITTELWERT?
------------------------------
Der Median ist robuster gegenüber Ausreißern:
- Beispiel: [100, 105, 110, 108, 10] Frames
- Mittelwert: 86.6 (stark von 10 beeinflusst)
- Median: 105 (ignoriert den Ausreißer)

Mit Median / 1.5 ≈ 70 als Schwelle wird nur das 10-Frame-Video gelöscht.

VERWENDUNG:
-----------
    # Als Standalone-Script:
    python cleanup_outliers.py
    
    # Aus anderem Code importieren:
    from cleanup_outliers import cleanup_process, CleanupConfig
    
    config = CleanupConfig(
        input_dir="outputs/sep_videos",
        threshold_divisor=1.5,
        debug_subdir="debug_videos"
    )
    cleanup_process(config)

ORDNERSTRUKTUR (erwartet):
--------------------------
    outputs/sep_videos/
    ├── front/
    │   ├── front_01.mp4
    │   ├── front_02.mp4
    │   └── ...
    ├── back/
    │   ├── back_01.mp4
    │   └── ...
    └── debug_videos/          (optional)
        ├── front/
        │   └── front_01.mp4   (Videos mit Debug-Overlay)
        └── back/
"""

import cv2
import os
import glob
import numpy as np
from dataclasses import dataclass


# ============================================================
# KONFIGURATION
# ============================================================

@dataclass
class CleanupConfig:
    """
    Konfiguration für die Outlier-Bereinigung.
    
    Attributes:
        input_dir: Basis-Ordner mit den Video-Unterordnern (front/, back/)
        threshold_divisor: Divisor für den Schwellenwert.
                          Schwelle = Median / Divisor
                          - 2.0 = sehr tolerant (nur extrem kurze Videos löschen)
                          - 1.5 = moderat (empfohlen)
                          - 1.2 = streng (auch leicht kürzere Videos löschen)
        debug_subdir: Name des Debug-Unterordners (relativ zu input_dir)
    """
    input_dir: str = "outputs/sep_videos"
    threshold_divisor: float = 3/2  # = 1.5, Videos mit frames < median/1.5 werden gelöscht
    debug_subdir: str = "debug_videos"


# ============================================================
# HILFSFUNKTIONEN
# ============================================================

def get_video_frame_count(video_path: str) -> int:
    """
    Ermittelt die Anzahl der Frames in einem Video.
    
    Verwendet OpenCV's CAP_PROP_FRAME_COUNT, welches die Frame-Anzahl
    aus den Video-Metadaten liest (schnell, ohne alle Frames zu dekodieren).
    
    Args:
        video_path: Pfad zur Videodatei
        
    Returns:
        Anzahl der Frames (0 bei Fehler)
        
    Hinweis:
        Bei manchen Codecs kann CAP_PROP_FRAME_COUNT ungenau sein.
        Für präzise Zählung müsste man alle Frames durchlaufen,
        was aber viel langsamer wäre.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frame_count


# ============================================================
# HAUPTLOGIK
# ============================================================

def cleanup_folder(folder_path: str, prefix: str, threshold_divisor: float, debug_folder: str = None):
    """
    Bereinigt einen Ordner von Outlier-Videos.
    
    Diese Funktion ist das Herzstück des Cleanup-Prozesses:
    1. Sammelt alle Videos mit dem gegebenen Präfix
    2. Analysiert deren Frame-Anzahlen
    3. Berechnet den Schwellenwert (Median / Divisor)
    4. Prüft NUR das erste und letzte Video auf Outlier
       (Mittlere Videos sind meist vollständig aufgenommen)
    5. Löscht betroffene Videos und benennt verbleibende um
    
    Args:
        folder_path: Pfad zum Ordner (z.B. "outputs/sep_videos/front")
        prefix: Präfix der Videodateien (z.B. "front" für front_01.mp4)
        threshold_divisor: Divisor für Schwellenwert-Berechnung
        debug_folder: Optionaler Pfad zum Debug-Ordner
                     (Debug-Videos werden parallel gelöscht/umbenannt)
    
    Beispiel:
        Videos: front_01.mp4 (50 frames), front_02.mp4 (500 frames), front_03.mp4 (480 frames)
        Median: 480
        Schwelle (Divisor 1.5): 480 / 1.5 = 320
        Geprüft: front_01.mp4 (erstes) und front_03.mp4 (letztes)
        → front_01.mp4 wird gelöscht (50 < 320)
        → front_02.mp4 wird zu front_01.mp4 umbenannt
    """
    
    # --------------------------------------------------------
    # SCHRITT 1: Videos finden
    # --------------------------------------------------------
    # Glob-Pattern: z.B. "outputs/sep_videos/front/front_*.mp4"
    # sorted() stellt sicher, dass Videos in der richtigen Reihenfolge sind
    pattern = os.path.join(folder_path, f"{prefix}_*.mp4")
    video_files = sorted(glob.glob(pattern))
    
    # Mindestens 3 Videos für sinnvolle Statistik
    # Mit nur 1-2 Videos macht Median-Berechnung keinen Sinn
    if len(video_files) < 3:
        print(f"  Skipping: Only {len(video_files)} videos (need at least 3)")
        return
    
    # --------------------------------------------------------
    # SCHRITT 2: Frame-Anzahlen sammeln
    # --------------------------------------------------------
    video_info = []  # Liste von Dicts mit path, filename, frames
    
    # Tabellen-Header für Ausgabe
    print(f"\n  {'Filename':<20} {'Frames':>10}")
    print(f"  {'-'*20} {'-'*10}")
    
    for vf in video_files:
        frames = get_video_frame_count(vf)
        video_info.append({
            "path": vf,
            "filename": os.path.basename(vf),
            "frames": frames
        })
        print(f"  {os.path.basename(vf):<20} {frames:>10}")
    
    # --------------------------------------------------------
    # SCHRITT 3: Statistik berechnen
    # --------------------------------------------------------
    # NumPy-Array für effiziente Median-Berechnung
    frame_counts = np.array([v["frames"] for v in video_info])
    
    # Median: Der mittlere Wert wenn alle Werte sortiert sind
    # Robust gegenüber Ausreißern (im Gegensatz zum Mittelwert)
    median_frames = np.median(frame_counts)
    
    # Schwellenwert: Videos mit weniger Frames werden gelöscht
    # Beispiel: Median=300, Divisor=1.5 → Schwelle=200
    # → Alle Videos mit <200 Frames werden als "zu kurz" betrachtet
    lower_bound = median_frames / threshold_divisor
    
    print(f"\n  Median: {median_frames:.1f}")
    print(f"  Minimum allowed: {lower_bound:.1f}")
    print(f"  Checking: first ({video_info[0]['filename']}) and last ({video_info[-1]['filename']})")
    
    # --------------------------------------------------------
    # SCHRITT 4: Outlier identifizieren (NUR erstes und letztes Video)
    # --------------------------------------------------------
    # Nur das erste und letzte Video werden geprüft, da:
    # - Erstes Video: Aufnahme könnte mitten im Segment gestartet sein
    # - Letztes Video: Aufnahme könnte mitten im Segment gestoppt sein
    # - Mittlere Videos: Sind fast immer vollständig
    
    first_video = video_info[0]
    last_video = video_info[-1]
    
    # Nur diese beiden auf Outlier prüfen
    candidates = [first_video, last_video]
    # Bei nur einem Video (erstes = letztes) keine Duplikate
    if first_video["path"] == last_video["path"]:
        candidates = [first_video]
    
    outliers = [v for v in candidates if v["frames"] < lower_bound]
    keepers = [v for v in video_info if v not in outliers]
    
    if not outliers:
        print(f"\n  No outliers found!")
        return
    
    # --------------------------------------------------------
    # SCHRITT 5: Outlier löschen
    # --------------------------------------------------------
    print(f"\n  Deleting {len(outliers)} outlier(s):")
    
    for outlier in outliers:
        print(f"    - {outlier['filename']} ({outlier['frames']} frames)")
        
        # Hauptvideo löschen
        os.remove(outlier["path"])
        
        # Debug-Video auch löschen (falls vorhanden)
        # Debug-Videos haben den gleichen Namen, nur in anderem Ordner
        if debug_folder:
            debug_path = os.path.join(debug_folder, outlier["filename"])
            if os.path.exists(debug_path):
                os.remove(debug_path)
    
    # --------------------------------------------------------
    # SCHRITT 6: Verbleibende Videos umbenennen (Lücken füllen)
    # --------------------------------------------------------
    # Warum umbenennen?
    # - Nach Löschen: front_01, front_03, front_05 (Lücken!)
    # - Nach Umbenennen: front_01, front_02, front_03 (fortlaufend)
    # - Fortlaufende Nummerierung ist wichtig für spätere Verarbeitung
    
    if keepers:
        print(f"\n  Renaming {len(keepers)} remaining videos:")
        
        # Nach Pfad sortieren (= nach ursprünglicher Nummer)
        keepers_sorted = sorted(keepers, key=lambda x: x["path"])
        
        # WICHTIG: Zweistufiges Umbenennen um Kollisionen zu vermeiden!
        # Problem: front_03 → front_02 könnte front_02 überschreiben
        # Lösung: Erst alle zu temp_*, dann zu finalen Namen
        
        # Stufe 1: Zu temporären Namen umbenennen
        temp_paths = []
        for i, v in enumerate(keepers_sorted):
            temp_path = os.path.join(folder_path, f"{prefix}_temp_{i:02d}.mp4")
            os.rename(v["path"], temp_path)
            temp_paths.append(temp_path)
            
            # Debug-Video parallel umbenennen
            if debug_folder:
                debug_path = os.path.join(debug_folder, v["filename"])
                if os.path.exists(debug_path):
                    os.rename(debug_path, os.path.join(debug_folder, f"{prefix}_temp_{i:02d}.mp4"))
        
        # Stufe 2: Zu finalen Namen umbenennen
        for i, temp_path in enumerate(temp_paths):
            # Neue Nummerierung: 01, 02, 03, ... (fortlaufend, ohne Lücken)
            new_name = f"{prefix}_{i+1:02d}.mp4"
            os.rename(temp_path, os.path.join(folder_path, new_name))
            print(f"    {keepers_sorted[i]['filename']} -> {new_name}")
            
            # Debug-Video finale Namen
            if debug_folder:
                debug_temp = os.path.join(debug_folder, f"{prefix}_temp_{i:02d}.mp4")
                if os.path.exists(debug_temp):
                    os.rename(debug_temp, os.path.join(debug_folder, new_name))


def cleanup_process(config: CleanupConfig = None):
    """
    Hauptfunktion: Bereinigt alle Video-Ordner (front und back).
    
    Diese Funktion orchestriert den gesamten Cleanup-Prozess:
    1. Konfiguration laden (oder Defaults verwenden)
    2. Front-Ordner bereinigen
    3. Back-Ordner bereinigen
    
    Args:
        config: CleanupConfig-Objekt mit allen Einstellungen.
               Falls None, werden Default-Werte verwendet.
    
    Verwendung:
        # Mit Default-Konfiguration:
        cleanup_process()
        
        # Mit eigener Konfiguration:
        config = CleanupConfig(threshold_divisor=2.0)
        cleanup_process(config)
    """
    
    # Default-Konfiguration falls keine übergeben
    if config is None:
        config = CleanupConfig()
    
    # --------------------------------------------------------
    # Header ausgeben
    # --------------------------------------------------------
    print("=" * 50)
    print("  OUTLIER VIDEO CLEANUP")
    print("=" * 50)
    print(f"  Input: {config.input_dir}")
    print(f"  Threshold: median / {config.threshold_divisor}")
    
    # --------------------------------------------------------
    # Jeden Unterordner verarbeiten
    # --------------------------------------------------------
    # Standard: "front" und "back" (von view_separation.py erstellt)
    for subfolder in ["front", "back"]:
        folder_path = os.path.join(config.input_dir, subfolder)
        
        # Ordner überspringen falls nicht vorhanden
        if not os.path.exists(folder_path):
            continue
        
        print(f"\n{'─' * 50}")
        print(f"  Processing: {subfolder.upper()}")
        
        # Debug-Ordner ermitteln (optional)
        # Struktur: input_dir/debug_subdir/subfolder/
        # z.B.: outputs/sep_videos/debug_videos/front/
        debug_folder = os.path.join(config.input_dir, config.debug_subdir, subfolder)
        if not os.path.exists(debug_folder):
            debug_folder = None  # Kein Debug-Ordner vorhanden
        
        # Cleanup für diesen Ordner durchführen
        cleanup_folder(folder_path, subfolder, config.threshold_divisor, debug_folder)
    
    # --------------------------------------------------------
    # Abschluss
    # --------------------------------------------------------
    print(f"\n{'=' * 50}")
    print("  DONE")
    print("=" * 50)


# ============================================================
# STANDALONE-AUSFÜHRUNG
# ============================================================

if __name__ == "__main__":
    # Konfiguration für Standalone-Ausführung
    # Hier können die Werte direkt angepasst werden
    config = CleanupConfig(
        input_dir="outputs/sep_videos",      # Ordner mit front/ und back/
        threshold_divisor=3/2,               # = 1.5, Videos < median/1.5 löschen
        debug_subdir="debug_videos"          # Debug-Videos parallel verarbeiten
    )
    
    # Cleanup starten
    cleanup_process(config)
