import cv2
import os

# ============================================================
# Ziel:
# - Wir haben EIN Video, in dem die GoPro rotiert.
# - In bestimmten Momenten sieht man einen (fast) komplett schwarzen Marker (Square).
# - Dieser Marker ist unser "Trennsignal": Während Marker sichtbar ist -> Frames NICHT speichern.
# - Sobald Marker vorbei ist -> wir wechseln (toggle) zwischen FRONT und BACK Segment.
# - Ergebnis: Viele Videos:
#     debug_videos/front_01.mp4, back_01.mp4, front_02.mp4, ...
# - Zusätzlich: In den gespeicherten Videos zeichnen wir die ROI grün ein + Text (Mode/Ratio),
#   damit du debuggen kannst, ob die ROI und die Thresholds passen.
# ============================================================

# ========= PARAMETER (DU PASST DIESE AN) =========
INPUT_VIDEO = "input.mp4"

# ROI = Region of Interest (Rechteck), in dem der Marker zu sehen sein soll.
# Warum ROI?
# - Wir wollen NICHT das ganze Bild analysieren (zu viele Störungen).
# - Wir schauen nur in den Bereich, wo der Marker sicher auftaucht -> stabiler & schneller.
X = 650
Y = 280
ROI_W = 630
ROI_H = 450

# Pixel-Level Black Threshold:
# Wir konvertieren ROI -> Graustufen.
# Dann gilt: Pixel < BLACK_THRESH => "schwarz"
# Warum?
# - Der Marker ist schwarz. Hintergrund nicht so schwarz.
# - Damit kann man sehr einfach schwarze Pixel zählen.
BLACK_THRESH = 90  # 0..255, größer = "mehr Pixel gelten als schwarz"

# Frame-Level Marker Threshold:
# Wir berechnen: ratio = (schwarze Pixel) / (alle Pixel in ROI)
# Wenn ratio >= MARKER_RATIO -> Marker gilt als "sichtbar"
# Warum 0.90?
# - Du sagtest: Marker sehr klar wenn ~90% der ROI schwarz ist.
# - Das ist robust gegen kleine Reflexionen/Noise.
MARKER_RATIO = 0.90

# Ausgabe-Ordner
OUT_DIR = "debug_videos"
# ================================================


def clamp(v, lo, hi):
    """
    clamp() verhindert Abstürze, wenn ROI außerhalb des Bildes wäre.
    Beispiel:
    - Wenn du X/Y falsch setzt oder Video andere Auflösung hat,
      würde slicing frame[y:y+roi_h, x:x+roi_w] sonst out-of-bounds werden.
    """
    return max(lo, min(hi, v))


def open_writer(path: str, fps: float, frame_w: int, frame_h: int):
    """
    Öffnet einen VideoWriter für mp4.
    Warum mp4v?
    - Einfach, funktioniert in vielen Umgebungen.
    - Für Debug-Zwecke völlig ausreichend.
    """
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (frame_w, frame_h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open writer: {path}")
    return writer


def toggle_mode(mode: str) -> str:
    """
    Wechselt zwischen front und back.
    Warum?
    - Sequenz im Video ist: FRONT -> Marker -> BACK -> Marker -> FRONT -> ...
    - Immer wenn ein Marker "fertig" ist (Marker endet), wechseln wir die Seite.
    """
    return "back" if mode == "front" else "front"


# Ordner anlegen, falls nicht vorhanden
os.makedirs(OUT_DIR, exist_ok=True)

# Video öffnen
cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {INPUT_VIDEO}")

# FPS lesen (für Writer wichtig, sonst wird Video zu schnell/langsam)
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 1e-6:
    # Manche Videos geben FPS nicht sauber an -> fallback
    fps = 30.0

# Original-Auflösung (wir speichern weiterhin FULL-HD/4K etc.),
# weil du das Output-Video "same as input" willst.
FRAME_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
FRAME_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# ============================================================
# STATE MACHINE (Zustandsautomat)
# ============================================================
# in_marker:
#   False = Marker gerade NICHT sichtbar -> wir speichern Frames
#   True  = Marker sichtbar (ratio >= MARKER_RATIO) -> wir speichern NICHT
#
# current_mode:
#   "front" oder "back", bestimmt wie die Ausgabe-Datei heißen soll.
#
# Wichtig:
# - Wenn Marker startet -> Segment beenden (Writer schließen)
# - Wenn Marker endet  -> Mode togglen + neues Segment starten
# ============================================================

in_marker = False
current_mode = "front"      # Startannahme: Video beginnt mit FRONT (wenn nicht, kannst du es ändern)

front_idx = 0               # Zähler für front_01, front_02, ...
back_idx = 0                # Zähler für back_01, back_02, ...

writer = None               # aktueller VideoWriter
current_out_path = None
started_any_segment = False # Damit wir am Anfang (ohne Marker) trotzdem sofort ein Segment starten


def start_new_segment(mode: str):
    """
    Startet ein neues Segment-Video (front oder back).
    Begründung:
    - Wir wollen NICHT alles in ein Video, sondern einzelne Clips pro Seite.
    - Jede Seite bekommt fortlaufende Nummern.
    """
    global writer, current_out_path, front_idx, back_idx, started_any_segment

    # Falls noch ein Writer offen ist, schließen (Datei sauber finalisieren)
    if writer is not None:
        writer.release()
        writer = None

    # Dateiname abhängig vom Modus
    if mode == "front":
        front_idx += 1
        filename = f"front_{front_idx:02d}.mp4"
    else:
        back_idx += 1
        filename = f"back_{back_idx:02d}.mp4"

    current_out_path = os.path.join(OUT_DIR, filename)
    writer = open_writer(current_out_path, fps, FRAME_W, FRAME_H)
    started_any_segment = True

    print(f"\nStarted segment: {current_out_path}")


frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        # Video Ende
        break

    h, w = frame.shape[:2]

    # -------------------------
    # ROI sicher in Bildgrenzen bringen
    # -------------------------
    # Warum clamp?
    # - Falls ROI_W/ROI_H zu groß sind, oder X/Y zu nah am Rand,
    #   verhindern wir, dass ROI außerhalb des Frames liegt.
    roi_w = clamp(ROI_W, 16, w)
    roi_h = clamp(ROI_H, 16, h)
    x = clamp(X, 0, w - roi_w)
    y = clamp(Y, 0, h - roi_h)

    roi = frame[y:y + roi_h, x:x + roi_w]

    # -------------------------
    # Schwarzer-Pixel-Anteil bestimmen (ratio)
    # -------------------------
    # Schritt 1: ROI -> Graustufen (ein Kanal statt BGR, einfacher)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Schritt 2: Threshold invertiert:
    #   - "normales" THRESH_BINARY macht: pixel > thresh => 255
    #   - wir wollen aber: pixel < thresh => 255 (schwarz markieren)
    # => THRESH_BINARY_INV
    _, black_mask = cv2.threshold(gray, BLACK_THRESH, 255, cv2.THRESH_BINARY_INV)

    # Schritt 3: wie viele Pixel sind 255 in black_mask? => "schwarz"
    black_pixels = cv2.countNonZero(black_mask)

    # Schritt 4: Anteil
    total_pixels = roi_w * roi_h
    ratio = black_pixels / total_pixels

    # Marker-Entscheidung:
    # - Sobald ratio >= 0.90 -> Marker aktiv
    marker_now = (ratio >= MARKER_RATIO)

    # ============================================================
    # Zustandstransitionen (Marker Start/Ende)
    # ============================================================

    # 1) Marker START: wir waren vorher nicht im Marker, jetzt schon
    if (not in_marker) and marker_now:
        in_marker = True

        # Segment beenden: Writer schließen
        # Begründung:
        # - Marker-Frames sollen NICHT in Front/Back Clips rein.
        if writer is not None:
            writer.release()
            writer = None
            print(f"\nEnded segment (marker started). ratio={ratio:.3f}")

    # 2) Marker ENDE: wir waren im Marker, jetzt nicht mehr
    elif in_marker and (not marker_now):
        in_marker = False

        # Jetzt ist der Trennmarker vorbei -> nächste Seite beginnt
        current_mode = toggle_mode(current_mode)

        # Neues Segment starten
        start_new_segment(current_mode)

    # 3) Video beginnt ohne Marker:
    # - Wenn wir noch kein Segment gestartet haben, und gerade NICHT im Marker sind,
    #   starten wir sofort ein Segment im current_mode.
    if (not in_marker) and (not started_any_segment) and (writer is None):
        start_new_segment(current_mode)

    # ============================================================
    # Frames schreiben (nur wenn NICHT im Marker)
    # ============================================================
    if (not in_marker) and (writer is not None):
        # Wir erstellen debug_frame, damit wir ROI + Text einzeichnen können.
        debug_frame = frame.copy()

        # ROI grün einzeichnen
        cv2.rectangle(debug_frame, (x, y), (x + roi_w, y + roi_h), (0, 255, 0), 2)

        # Debug Text (Mode + ratio + marker flag)
        # Warum Text?
        # - Du siehst sofort im Output-Video:
        #   - was der Algorithmus denkt (front/back)
        #   - wie hoch ratio ist
        #   - ob marker_now gerade True wäre
        cv2.putText(
            debug_frame,
            f"MODE: {current_mode.upper()}  ratio={ratio:.3f}  marker={int(marker_now)}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2
        )

        # Frame in aktuelles Segment schreiben
        writer.write(debug_frame)

    # Live Status in Konsole (überschreibt die Zeile)
    print(
        f"Frame {frame_idx} | mode={current_mode:5s} | in_marker={in_marker} | ratio={ratio:.3f} "
        f"| front={front_idx:02d} back={back_idx:02d}",
        end="\r"
    )

    frame_idx += 1

# ============================================================
# Aufräumen
# ============================================================
cap.release()
if writer is not None:
    writer.release()

print("\n\n===== DONE =====")
print(f"Total frames processed: {frame_idx}")
print(f"Front segments: {front_idx}")
print(f"Back segments:  {back_idx}")
print(f"Saved to folder: {OUT_DIR}/")

# Hinweis:
# Wenn du Flackern an der 0.90 Grenze hast (manchmal kurz drüber/drunter),
# kann man später noch Hysterese einbauen:
# - marker_start_ratio = 0.92
# - marker_end_ratio   = 0.88
# oder "N consecutive frames" als Filter.
