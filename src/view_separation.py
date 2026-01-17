import cv2
import os
from dataclasses import dataclass
from typing import Optional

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


@dataclass
class ViewSeparationConfig:
    """Standard configuration for view separation processing."""
    # Input video path
    input_video: str = "inputs/seg_gopro_video.mp4"
    
    # ROI = Region of Interest (Rechteck), in dem der Marker zu sehen sein soll.
    # Warum ROI?
    # - Wir wollen NICHT das ganze Bild analysieren (zu viele Störungen).
    # - Wir schauen nur in den Bereich, wo der Marker sicher auftaucht -> stabiler & schneller.
    roi_x: int = 870
    roi_y: int = 400
    roi_w: int = 930
    roi_h: int = 600
    
    # Pixel-Level Black Threshold:
    # Wir konvertieren ROI -> Graustufen.
    # Dann gilt: Pixel < BLACK_THRESH => "schwarz"
    # Warum?
    # - Der Marker ist schwarz. Hintergrund nicht so schwarz.
    # - Damit kann man sehr einfach schwarze Pixel zählen.
    black_thresh: int = 90  # 0..255, größer = "mehr Pixel gelten als schwarz"
    
    # Frame-Level Marker Threshold:
    # Wir berechnen: ratio = (schwarze Pixel) / (alle Pixel in ROI)
    # Wenn ratio >= MARKER_RATIO -> Marker gilt als "sichtbar"
    # Warum 0.90?
    # - Du sagtest: Marker sehr klar wenn ~90% der ROI schwarz ist.
    # - Das ist robust gegen kleine Reflexionen/Noise.
    marker_ratio: float = 0.60
    
    # Ausgabe-Ordner
    output_dir: str = "outputs/sep_videos"
    
    # Start mode (front or back)
    start_mode: str = "front"
    
    # Debug on output videos
    debug_output_dir: str = "debug_videos"
    debug_overlay: bool = True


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


def process_video(config: Optional[ViewSeparationConfig] = None) -> dict:
    """
    Main function to process a video and separate front/back views.
    
    Args:
        config: ViewSeparationConfig object with all parameters.
                If None, uses default configuration.
    
    Returns:
        dict with processing results (front_count, back_count, total_frames)
    """
    if config is None:
        config = ViewSeparationConfig()
    
    # Ordner anlegen, falls nicht vorhanden
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Unterordner für front und back Videos
    front_dir = os.path.join(config.output_dir, "front")
    back_dir = os.path.join(config.output_dir, "back")
    os.makedirs(front_dir, exist_ok=True)
    os.makedirs(back_dir, exist_ok=True)

    if config.debug_overlay:
        debug_path = os.path.join(config.output_dir, config.debug_output_dir)
        debug_front_dir = os.path.join(debug_path, "front")
        debug_back_dir = os.path.join(debug_path, "back")
        os.makedirs(debug_front_dir, exist_ok=True)
        os.makedirs(debug_back_dir, exist_ok=True)

    # Video öffnen
    cap = cv2.VideoCapture(config.input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {config.input_video}")

    # FPS lesen (für Writer wichtig, sonst wird Video zu schnell/langsam)
    fps = cap.get(cv2.CAP_PROP_FPS)
    # if fps <= 1e-6:
    #     # Manche Videos geben FPS nicht sauber an -> fallback
    #     fps = 30.0

    # Original-Auflösung (wir speichern weiterhin FULL-HD/4K etc.),
    # weil du das Output-Video "same as input" willst.
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"FPS: {fps:.2f} | Resolution: {frame_w}x{frame_h}")

    # ============================================================
    # STATE MACHINE (Zustandsautomat)
    # ============================================================
    # 
    # Konzept:
    # Das Video enthält abwechselnd FRONT- und BACK-Ansichten, getrennt durch
    # einen schwarzen Marker. Die State Machine erkennt diese Übergänge und
    # speichert die Segmente in separate Dateien.
    #
    # Zustände:
    # ---------
    # 1. in_marker = False: Normaler Content (Front oder Back)
    #    -> Frames werden in das aktuelle Segment geschrieben
    #
    # 2. in_marker = True: Schwarzer Marker ist sichtbar
    #    -> Frames werden NICHT gespeichert (Übergangsphase)
    #
    # Übergänge:
    # ----------
    # A) CONTENT -> MARKER (ratio steigt über threshold)
    #    - Aktuelles Segment wird beendet (Writer geschlossen)
    #    - Wir warten auf Ende des Markers
    #
    # B) MARKER -> CONTENT (ratio fällt unter threshold)
    #    - Mode wird gewechselt (front <-> back)
    #    - Neues Segment wird gestartet
    #
    # Variablen:
    # ----------
    # - in_marker: Boolean, ob wir gerade im Marker sind
    # - current_mode: "front" oder "back" - bestimmt Dateinamen
    # - front_idx/back_idx: Zähler für Dateinummerierung
    # - writer: Aktueller VideoWriter (None wenn im Marker)
    # - started_any_segment: Flag für Video-Start ohne Marker
    #
    # Zeitlicher Ablauf (Beispiel):
    # -----------------------------
    # Frame 0-100:   FRONT content    -> front_01.mp4
    # Frame 101-120: MARKER           -> nichts speichern
    # Frame 121-250: BACK content     -> back_01.mp4
    # Frame 251-270: MARKER           -> nichts speichern
    # Frame 271-400: FRONT content    -> front_02.mp4
    # ... usw.
    #
    # ============================================================
    
    in_marker = False
    current_mode = config.start_mode
    front_idx = 0
    back_idx = 0
    writer = None
    debug_writer = None
    current_out_path = None
    started_any_segment = False

    def start_new_segment(mode: str):
        """
        Startet ein neues Segment-Video (front oder back).
        """
        nonlocal writer, debug_writer, current_out_path, front_idx, back_idx, started_any_segment

        if writer is not None:
            writer.release()
            writer = None
        if debug_writer is not None:
            debug_writer.release()
            debug_writer = None

        if mode == "front":
            front_idx += 1
            filename = f"front_{front_idx:02d}.mp4"
            current_out_path = os.path.join(front_dir, filename)
            current_debug_dir = debug_front_dir if config.debug_overlay else None
        else:
            back_idx += 1
            filename = f"back_{back_idx:02d}.mp4"
            current_out_path = os.path.join(back_dir, filename)
            current_debug_dir = debug_back_dir if config.debug_overlay else None

        writer = open_writer(current_out_path, fps, frame_w, frame_h)
        
        if config.debug_overlay and current_debug_dir:
            current_debug_path = os.path.join(current_debug_dir, filename)
            debug_writer = open_writer(current_debug_path, fps, frame_w, frame_h)
        
        started_any_segment = True

        print(f"\nStarted segment: {current_out_path}")

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        # ROI sicher in Bildgrenzen bringen
        roi_w = clamp(config.roi_w, 16, w)
        roi_h = clamp(config.roi_h, 16, h)
        x = clamp(config.roi_x, 0, w - roi_w)
        y = clamp(config.roi_y, 0, h - roi_h)

        roi = frame[y:y + roi_h, x:x + roi_w]

        # Schwarzer-Pixel-Anteil bestimmen (ratio)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, black_mask = cv2.threshold(gray, config.black_thresh, 255, cv2.THRESH_BINARY_INV)
        black_pixels = cv2.countNonZero(black_mask)
        total_pixels = roi_w * roi_h
        ratio = black_pixels / total_pixels

        marker_now = (ratio >= config.marker_ratio)

        # ============================================================
        # Zustandstransitionen (State Transitions)
        # ============================================================
        #
        # Hier passiert die eigentliche Logik der State Machine.
        # Wir prüfen, ob sich der Zustand geändert hat und reagieren entsprechend.
        #
        # Es gibt 3 mögliche Situationen pro Frame:
        #
        # 1. TRANSITION: Content -> Marker (Marker START)
        #    Bedingung: waren NICHT im Marker, jetzt Marker erkannt
        #    Aktion: Segment beenden, auf Marker-Ende warten
        #
        # 2. TRANSITION: Marker -> Content (Marker ENDE)  
        #    Bedingung: waren IM Marker, jetzt kein Marker mehr
        #    Aktion: Mode wechseln, neues Segment starten
        #
        # 3. SONDERFALL: Video startet ohne Marker
        #    Bedingung: noch kein Segment gestartet, nicht im Marker
        #    Aktion: sofort erstes Segment starten
        #
        # ============================================================

        # ---------------------------------------------------------
        # TRANSITION 1: Content -> Marker (Marker START)
        # ---------------------------------------------------------
        # Wir waren vorher im normalen Content (in_marker=False),
        # aber jetzt ist der Marker sichtbar (marker_now=True).
        # 
        # Was passiert:
        # - Das aktuelle Segment ist fertig (z.B. front_01)
        # - Wir schließen den Writer
        # - Ab jetzt werden keine Frames gespeichert bis Marker vorbei
        # ---------------------------------------------------------
        if (not in_marker) and marker_now:
            in_marker = True
            if writer is not None:
                writer.release()
                writer = None
            if debug_writer is not None:
                debug_writer.release()
                debug_writer = None
            print(f"\nEnded segment (marker started). ratio={ratio:.3f}")

        # ---------------------------------------------------------
        # TRANSITION 2: Marker -> Content (Marker ENDE)
        # ---------------------------------------------------------
        # Wir waren im Marker (in_marker=True),
        # aber jetzt ist der Marker nicht mehr sichtbar (marker_now=False).
        #
        # Was passiert:
        # - Der Übergang ist vorbei
        # - Wir wechseln den Modus (front->back oder back->front)
        # - Wir starten ein neues Segment für die neue Seite
        # ---------------------------------------------------------
        elif in_marker and (not marker_now):
            in_marker = False
            current_mode = toggle_mode(current_mode)
            start_new_segment(current_mode)

        # ---------------------------------------------------------
        # SONDERFALL: Video startet ohne Marker
        # ---------------------------------------------------------
        # Manche Videos beginnen direkt mit Content (ohne Marker).
        # In diesem Fall müssen wir sofort ein Segment starten.
        #
        # Bedingungen:
        # - Nicht im Marker (normaler Content)
        # - Noch kein Segment wurde je gestartet
        # - Kein Writer aktiv
        #
        # Ohne diese Logik würden die ersten Frames verloren gehen!
        # ---------------------------------------------------------
        if (not in_marker) and (not started_any_segment) and (writer is None):
            start_new_segment(current_mode)

        # Frames schreiben (nur wenn NICHT im Marker)
        if (not in_marker) and (writer is not None):
            writer.write(frame)
            
            # Debug-Video mit Overlay schreiben
            if config.debug_overlay and (debug_writer is not None):
                debug_frame = frame.copy()
                cv2.rectangle(debug_frame, (x, y), (x + roi_w, y + roi_h), (0, 255, 0), 2)
                cv2.putText(
                    debug_frame,
                    f"MODE: {current_mode.upper()}  ratio={ratio:.3f}  marker={int(marker_now)}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2
                )
                debug_writer.write(debug_frame)

        print(
            f"Frame {frame_idx} | mode={current_mode:5s} | in_marker={in_marker} | ratio={ratio:.3f} "
            f"| front={front_idx:02d} back={back_idx:02d}",
            end="\n\r"
        )

        frame_idx += 1

    # Aufräumen
    cap.release()
    if writer is not None:
        writer.release()
    if debug_writer is not None:
        debug_writer.release()

    print("\n\n===== DONE =====")
    print(f"Total frames processed: {frame_idx}")
    print(f"Front segments: {front_idx}")
    print(f"Back segments:  {back_idx}")
    print(f"Saved to folder: {config.output_dir}/")

    return {
        "total_frames": frame_idx,
        "front_count": front_idx,
        "back_count": back_idx,
        "output_dir": config.output_dir
    }


if __name__ == "__main__":
    # Standalone execution with default config
    config = ViewSeparationConfig()
    process_video(config)
