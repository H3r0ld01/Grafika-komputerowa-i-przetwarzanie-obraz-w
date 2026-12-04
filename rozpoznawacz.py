# Rozpoznawacz (Python) – twarze, uśmiech, emocje, znane osoby, gesty dłoni i obiekty
#
# Wersja pythonowa rozpoznawacza z przeglądarki, jako zwykła aplikacja okienkowa (Tkinter).
# Bez „znikania” i bez wirtualnej kamery OBS.
#
# Co jest czym (odpowiedniki bibliotek z wersji JavaScript):
#   * twarze + uśmiech ..... MediaPipe Face Landmarker (478 punktów twarzy + współczynniki mimiki,
#                            m.in. mouthSmileLeft/Right)          ~ face-api: detektor + landmarki
#   * emocje ............... sieć FER+ (8 emocji) w OpenCV DNN     ~ face-api: faceExpressionNet
#   * „kto to jest” ........ OpenCV SFace (wektor cech twarzy)     ~ face-api: faceRecognitionNet
#   * gesty dłoni .......... MediaPipe Gesture Recognizer          (ta sama biblioteka co w JS)
#   * obiekty .............. YOLO11n (Ultralytics), 80 klas COCO   ~ COCO-SSD
#
# Uruchomienie: dwuklik albo `python rozpoznawacz.py`.
# Pierwsze uruchomienie: brakujące biblioteki instalują się same, a modele (ok. 80 MB)
# pobierają się do folderu „modele” obok tego pliku. Później wszystko działa bez internetu.
# Zrzuty trafiają do folderu „zrzuty”, znane osoby do pliku „osoby.json”.
#
# `python rozpoznawacz.py --test` – sprawdza instalację i modele bez otwierania okna (wynik w logu).

import os

# Windows: PyTorch i OpenCV ładują własne kopie OpenMP, co potrafi zabić program („OMP: Error #15”).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("GLOG_minloglevel", "2")       # mniej komunikatów MediaPipe w konsoli
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import datetime
import faulthandler
import json
import subprocess
import sys
import threading
import time
import traceback

KATALOG = os.path.dirname(os.path.abspath(__file__))
KATALOG_MODELI = os.path.join(KATALOG, "modele")
KATALOG_ZRZUTOW = os.path.join(KATALOG, "zrzuty")
PLIK_OSOB = os.path.join(KATALOG, "osoby.json")
PLIK_LOGU = os.path.join(KATALOG, "log_rozpoznawacz.txt")

_log = open(PLIK_LOGU, "w", encoding="utf-8", buffering=1)
faulthandler.enable(_log)


def loguj(tekst: str):
    _log.write(f"[{datetime.datetime.now():%H:%M:%S}] {tekst}\n")


def _czekaj_na_enter():
    try:
        if sys.stdin and sys.stdin.isatty():
            input("\nNaciśnij Enter, aby zamknąć...")
    except Exception:
        pass


def _blad_globalny(typ, wartosc, tb):
    traceback.print_exception(typ, wartosc, tb)
    traceback.print_exception(typ, wartosc, tb, file=_log)
    print(f"\n*** Wystąpił błąd (opis powyżej, zapisany też w {PLIK_LOGU}). ***")
    _czekaj_na_enter()


sys.excepthook = _blad_globalny


def _wylacz_wstrzymywanie_konsoli():
    """Windows: kliknięcie w okno konsoli („Wybierz”) wstrzymywało program."""
    if os.name != "nt":
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        uchwyt = k32.GetStdHandle(-10)
        tryb = ctypes.c_uint32()
        if k32.GetConsoleMode(uchwyt, ctypes.byref(tryb)):
            k32.SetConsoleMode(uchwyt, (tryb.value & ~0x0040) | 0x0080)
    except Exception:
        pass


# ----------------------------------------------------------------------------------------------
# Instalacja bibliotek (raz)
# ----------------------------------------------------------------------------------------------
def _pip(*argumenty):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *argumenty])


def _sprawdz_biblioteki():
    import importlib.util
    brak = [pak for mod, pak in (("numpy", "numpy"), ("PIL", "pillow"), ("requests", "requests"),
                                 ("mediapipe", "mediapipe"), ("ultralytics", "ultralytics"))
            if importlib.util.find_spec(mod) is None]
    if brak:
        print("Instalowanie bibliotek (jednorazowo, kilka minut):", ", ".join(brak))
        _pip(*brak)
    # OpenCV: potrzebna wersja 4.x z dodatkami (contrib) – ma kaskady, sieci DNN i SFace.
    # mediapipe wymaga opencv-contrib-python, a ultralytics opencv-python; oba pakiety dają ten sam
    # moduł cv2, więc trzymamy je w tej samej wersji 4.x, a contrib instalujemy jako ostatni.
    kod = ("import cv2,sys; ok = cv2.__version__.startswith('4.') and hasattr(cv2,'FaceRecognizerSF') "
           "and hasattr(cv2,'dnn'); sys.exit(0 if ok else 1)")
    if subprocess.call([sys.executable, "-c", kod]) != 0:
        print("Instalowanie OpenCV 4 z dodatkami (contrib)...")
        _pip("opencv-python<5", "opencv-contrib-python<5")
        wersja = subprocess.check_output([sys.executable, "-c",
                                          "import importlib.metadata as m; print(m.version('opencv-python'))"],
                                         text=True).strip()
        _pip("--force-reinstall", "--no-deps", f"opencv-contrib-python=={wersja}")


# ----------------------------------------------------------------------------------------------
# Słowniki (jak w wersji JS)
# ----------------------------------------------------------------------------------------------
GESTY_PL = {
    "Closed_Fist": "pięść", "Open_Palm": "otwarta dłoń", "Pointing_Up": "palec w górę",
    "Thumb_Down": "kciuk w dół", "Thumb_Up": "kciuk w górę", "Victory": "znak V",
    "ILoveYou": "kocham cię", "OK": "OK", "None": "bez gestu",
}
PALCE = ["0 palców", "1 palec", "2 palce", "3 palce", "4 palce", "5 palców"]
EMOCJE_FERPLUS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
EMOCJE_PL = {"neutral": "neutralna", "happiness": "radość", "surprise": "zaskoczenie", "sadness": "smutek",
             "anger": "złość", "disgust": "zniesmaczenie", "fear": "strach", "contempt": "pogarda"}
COCO_PL = {
    "person": "osoba", "bicycle": "rower", "car": "samochód", "motorcycle": "motocykl", "airplane": "samolot",
    "bus": "autobus", "train": "pociąg", "truck": "ciężarówka", "boat": "łódź", "traffic light": "sygnalizator",
    "fire hydrant": "hydrant", "stop sign": "znak stop", "parking meter": "parkometr", "bench": "ławka",
    "bird": "ptak", "cat": "kot", "dog": "pies", "horse": "koń", "sheep": "owca", "cow": "krowa",
    "elephant": "słoń", "bear": "niedźwiedź", "zebra": "zebra", "giraffe": "żyrafa", "backpack": "plecak",
    "umbrella": "parasol", "handbag": "torebka", "tie": "krawat", "suitcase": "walizka", "frisbee": "frisbee",
    "skis": "narty", "snowboard": "snowboard", "sports ball": "piłka", "kite": "latawiec",
    "baseball bat": "kij baseballowy", "baseball glove": "rękawica baseballowa", "skateboard": "deskorolka",
    "surfboard": "deska surfingowa", "tennis racket": "rakieta tenisowa", "bottle": "butelka",
    "wine glass": "kieliszek", "cup": "kubek", "fork": "widelec", "knife": "nóż", "spoon": "łyżka",
    "bowl": "miska", "banana": "banan", "apple": "jabłko", "sandwich": "kanapka", "orange": "pomarańcza",
    "broccoli": "brokuł", "carrot": "marchewka", "hot dog": "hot dog", "pizza": "pizza", "donut": "pączek",
    "cake": "ciasto", "chair": "krzesło", "couch": "kanapa", "potted plant": "roślina doniczkowa", "bed": "łóżko",
    "dining table": "stół", "toilet": "toaleta", "tv": "telewizor/monitor", "laptop": "laptop", "mouse": "myszka",
    "remote": "pilot", "keyboard": "klawiatura", "cell phone": "telefon", "microwave": "mikrofalówka",
    "oven": "piekarnik", "toaster": "toster", "sink": "zlew", "refrigerator": "lodówka", "book": "książka",
    "clock": "zegar", "vase": "wazon", "scissors": "nożyczki", "teddy bear": "miś", "hair drier": "suszarka",
    "toothbrush": "szczoteczka do zębów",
}
POLACZENIA_DLONI = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

KOLORY = {"twarz": (232, 163, 61), "znana": (42, 157, 106), "obiekt": (61, 123, 232), "dlon": (163, 91, 214)}

MODELE = {
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "gesture_recognizer.task":
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
    "emotion-ferplus-8.onnx": [
        "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
        "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
        "https://github.com/onnx/models/raw/main/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"],
    "face_recognition_sface_2021dec.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"],
    "yolo11n.pt":
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
}
PROG_ROZPOZNANIA = 0.363   # SFace, podobieństwo kosinusowe (wartość z dokumentacji OpenCV)


def pobierz_modele(postep=print):
    import requests
    os.makedirs(KATALOG_MODELI, exist_ok=True)
    for nazwa, adresy in MODELE.items():
        cel = os.path.join(KATALOG_MODELI, nazwa)
        if os.path.isfile(cel) and os.path.getsize(cel) > 100_000:
            continue
        ostatni_blad = None
        for url in ([adresy] if isinstance(adresy, str) else adresy):
            try:
                postep(f"Pobieranie modelu {nazwa}...")
                r = requests.get(url, stream=True, timeout=120)
                r.raise_for_status()
                calosc = int(r.headers.get("Content-Length", 0))
                pobrane, ostatni_proc = 0, -1
                with open(cel + ".czesc", "wb") as f:
                    for kawalek in r.iter_content(1 << 16):
                        f.write(kawalek)
                        pobrane += len(kawalek)
                        proc = 100 * pobrane // calosc if calosc else -1
                        if proc != ostatni_proc and proc % 5 == 0:
                            ostatni_proc = proc
                            postep(f"Pobieranie modelu {nazwa}: {proc}%")
                if os.path.getsize(cel + ".czesc") < 100_000:
                    raise RuntimeError("serwer zwrócił coś innego niż model")
                os.replace(cel + ".czesc", cel)
                loguj(f"Pobrano {nazwa} z {url} ({os.path.getsize(cel) // 1024} kB)")
                break
            except Exception as e:
                ostatni_blad = e
                loguj(f"Nie udało się pobrać {nazwa} z {url}: {e}")
        else:
            raise RuntimeError(f"Nie udało się pobrać modelu {nazwa}: {ostatni_blad}")


# ----------------------------------------------------------------------------------------------
# Analiza obrazu
# ----------------------------------------------------------------------------------------------
def _odl(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def analiza_dloni(lm):
    """Liczba wyprostowanych palców i gest „OK” – ta sama reguła co w wersji JS."""
    w = lm[0]
    palce = [_odl(w, lm[tip]) > _odl(w, lm[pip]) * 1.15 for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))]
    kciuk = _odl(lm[4], lm[5]) > _odl(lm[3], lm[5]) and _odl(lm[4], lm[17]) > _odl(lm[2], lm[17]) * 1.1
    ile = sum(palce) + (1 if kciuk else 0)
    rozmiar = _odl(lm[0], lm[9])
    ok = _odl(lm[4], lm[8]) < rozmiar * 0.3 and palce[1] and palce[2] and palce[3]
    return ile, ok


class Analizator:
    def __init__(self, postep=print, dokladnie=False):
        import cv2
        import mediapipe as mp
        from ultralytics import YOLO
        self.cv2, self.mp = cv2, mp
        self.blokada = threading.RLock()   # MediaPipe nie jest bezpieczny wielowątkowo
        self._ts = 0
        pobierz_modele(postep)
        m = lambda n: os.path.join(KATALOG_MODELI, n)

        postep("Ładuję model obiektów (YOLO11n)...")
        self.yolo = YOLO(m("yolo11n.pt"))
        postep("Ładuję model twarzy (MediaPipe)...")
        self.ustaw_dokladnosc(dokladnie)
        postep("Ładuję model gestów (MediaPipe)...")
        v = mp.tasks.vision
        self.gesty = v.GestureRecognizer.create_from_options(v.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=m("gesture_recognizer.task")),
            running_mode=v.RunningMode.VIDEO, num_hands=2))
        postep("Ładuję model emocji (FER+) i rozpoznawania twarzy (SFace)...")
        self.emocje = cv2.dnn.readNetFromONNX(m("emotion-ferplus-8.onnx"))
        self.sface = cv2.FaceRecognizerSF.create(m("face_recognition_sface_2021dec.onnx"), "")
        self._obiekty, self._obiekty_t = [], 0.0
        postep("Rozgrzewanie modeli...")
        import numpy as np
        self.analizuj(np.zeros((480, 640, 3), np.uint8), {"twarze": True, "kto": False, "obiekty": True,
                                                          "dlonie": True}, [])

    def ustaw_dokladnosc(self, dokladnie: bool):
        if dokladnie == getattr(self, "dokladnie", None):
            return
        v, mp = self.mp.tasks.vision, self.mp
        self.twarze = v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=os.path.join(KATALOG_MODELI, "face_landmarker.task")),
            running_mode=v.RunningMode.VIDEO, num_faces=6, output_face_blendshapes=True,
            min_face_detection_confidence=0.3 if dokladnie else 0.5,
            min_face_presence_confidence=0.3 if dokladnie else 0.5))
        self.dokladnie = dokladnie
        self._ts += 1000

    def _znacznik_czasu(self):
        # tryb VIDEO w MediaPipe wymaga rosnących znaczników czasu
        self._ts = max(self._ts + 1, int(time.monotonic() * 1000))
        return self._ts

    # --- twarze ---
    def _punkty5(self, lm, W, H):
        """5 punktów w formacie detektora YuNet (dla SFace): prawe oko, lewe oko, nos, kąciki ust."""
        p = lambda i: (lm[i].x * W, lm[i].y * H)
        sr = lambda a, b: ((p(a)[0] + p(b)[0]) / 2, (p(a)[1] + p(b)[1]) / 2)
        return [sr(33, 133), sr(362, 263), p(1), p(61), p(291)]

    def _emocje(self, szary, x0, y0, x1, y1):
        cv2, np = self.cv2, __import__("numpy")
        bok = max(x1 - x0, y1 - y0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        H, W = szary.shape
        a, b = int(max(0, cx - bok / 2)), int(max(0, cy - bok / 2))
        c, d = int(min(W, cx + bok / 2)), int(min(H, cy + bok / 2))
        if c - a < 10 or d - b < 10:
            return {"neutral": 1.0}
        wycinek = cv2.resize(szary[b:d, a:c], (64, 64)).astype(np.float32)
        self.emocje.setInput(wycinek.reshape(1, 1, 64, 64))
        z = self.emocje.forward().ravel()
        z = np.exp(z - z.max())
        z /= z.sum()
        return dict(zip(EMOCJE_FERPLUS, z.tolist()))

    def wektor_twarzy(self, obraz_bgr, lm):
        np = __import__("numpy")
        H, W = obraz_bgr.shape[:2]
        xs, ys = [q.x * W for q in lm], [q.y * H for q in lm]
        x0, y0 = min(xs), min(ys)
        wiersz = [x0, y0, max(xs) - x0, max(ys) - y0]
        for px, py in self._punkty5(lm, W, H):
            wiersz += [px, py]
        wiersz.append(1.0)
        wyrownana = self.sface.alignCrop(obraz_bgr, np.array(wiersz, np.float32).reshape(1, -1))
        return self.sface.feature(wyrownana).ravel().astype(float)

    def kto_to(self, wektor, osoby):
        np = __import__("numpy")
        najlepszy, wynik = None, -1.0
        for o in osoby:
            for d in o["wektory"]:
                d = np.asarray(d, float)
                s = float(np.dot(wektor, d) / (np.linalg.norm(wektor) * np.linalg.norm(d) + 1e-9))
                if s > wynik:
                    najlepszy, wynik = o["imie"], s
        return (najlepszy if wynik >= PROG_ROZPOZNANIA else "Nieznana osoba"), wynik

    # --- całość ---
    def analizuj(self, obraz_bgr, opcje, osoby, zamien_strone_dloni=False):
        with self.blokada:
            return self._analizuj(obraz_bgr, opcje, osoby, zamien_strone_dloni)

    def _analizuj(self, obraz_bgr, opcje, osoby, zamien_strone_dloni):
        cv2, mp = self.cv2, self.mp
        H, W = obraz_bgr.shape[:2]
        rgb = cv2.cvtColor(obraz_bgr, cv2.COLOR_BGR2RGB)
        obraz_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = self._znacznik_czasu()
        wynik = {"twarze": [], "obiekty": [], "dlonie": []}

        if opcje.get("twarze") or opcje.get("kto"):
            r = self.twarze.detect_for_video(obraz_mp, ts)
            szary = cv2.cvtColor(obraz_bgr, cv2.COLOR_BGR2GRAY)
            for i, lm in enumerate(r.face_landmarks):
                xs, ys = [q.x * W for q in lm], [q.y * H for q in lm]
                x0, x1 = max(0, min(xs)), min(W, max(xs))
                y0, y1 = max(0, min(ys)), min(H, max(ys))
                ksz = {k.category_name: k.score for k in r.face_blendshapes[i]} if r.face_blendshapes else {}
                usmiech_surowy = (ksz.get("mouthSmileLeft", 0) + ksz.get("mouthSmileRight", 0)) / 2
                usmiech = min(1.0, max(0.0, (usmiech_surowy - 0.05) / 0.55))
                emocje = self._emocje(szary, x0, y0, x1, y1)
                gl = max(emocje, key=emocje.get)
                imie = None
                if opcje.get("kto") and osoby:
                    try:
                        imie, _ = self.kto_to(self.wektor_twarzy(obraz_bgr, lm), osoby)
                    except Exception:
                        loguj("SFace: " + traceback.format_exc())
                wynik["twarze"].append({"ramka": (x0, y0, x1, y1), "usmiech": usmiech, "emocja": gl,
                                        "emocje": emocje, "imie": imie})

        if opcje.get("obiekty"):
            teraz = time.monotonic()
            if teraz - self._obiekty_t > 0.35:        # obiekty co ~350 ms, jak w wersji JS
                self._obiekty_t = teraz
                r = self.yolo.predict(obraz_bgr, conf=0.5, max_det=20, verbose=False)[0]
                self._obiekty = [{"ramka": tuple(map(float, b)), "klasa": r.names[int(c)], "pewnosc": float(p)}
                                 for b, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(),
                                                    r.boxes.conf.tolist())]
            wynik["obiekty"] = self._obiekty

        if opcje.get("dlonie"):
            r = self.gesty.recognize_for_video(obraz_mp, ts)
            for i, lm in enumerate(r.hand_landmarks):
                g = r.gestures[i][0] if i < len(r.gestures) and r.gestures[i] else None
                ile, ok = analiza_dloni(lm)
                gest = g.category_name if g else "None"
                if gest == "None" and ok:
                    gest = "OK"
                strona = r.handedness[i][0].category_name if i < len(r.handedness) and r.handedness[i] else ""
                if zamien_strone_dloni:   # MediaPipe zakłada obraz lustrzany
                    strona = {"Left": "Right", "Right": "Left"}.get(strona, strona)
                wynik["dlonie"].append({"punkty": [(q.x * W, q.y * H) for q in lm], "gest": gest,
                                        "palce": ile,
                                        "strona": {"Left": "lewa", "Right": "prawa"}.get(strona, "")})
        return wynik

    def dodaj_osobe(self, obraz_bgr):
        """Wektor cech jedynej twarzy w kadrze (do „Znanych osób”)."""
        mp = self.mp
        rgb = self.cv2.cvtColor(obraz_bgr, self.cv2.COLOR_BGR2RGB)
        with self.blokada:
            r = self.twarze.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                             self._znacznik_czasu())
        if len(r.face_landmarks) != 1:
            return None, len(r.face_landmarks)
        with self.blokada:
            return self.wektor_twarzy(obraz_bgr, r.face_landmarks[0]), 1


# ----------------------------------------------------------------------------------------------
# Rysowanie ramek i podpisów (PIL – polskie znaki)
# ----------------------------------------------------------------------------------------------
_czcionki = {}


def czcionka(rozmiar):
    from PIL import ImageFont
    if rozmiar not in _czcionki:
        for nazwa in ("seguisb.ttf", "segoeuib.ttf", "segoeui.ttf", "arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
            try:
                _czcionki[rozmiar] = ImageFont.truetype(nazwa, rozmiar)
                break
            except OSError:
                continue
        else:
            _czcionki[rozmiar] = ImageFont.load_default(size=rozmiar)
    return _czcionki[rozmiar]


def podpis_twarzy(t, pokaz_emocje=True):
    czesci = []
    if t["imie"]:
        czesci.append(t["imie"])
    if pokaz_emocje:
        czesci.append(f"uśmiech {round(t['usmiech'] * 100)}%" if t["usmiech"] > 0.6
                      else EMOCJE_PL.get(t["emocja"], t["emocja"]))
    return " – ".join(czesci) or "twarz"


def rysuj(obraz_pil, wynik, opcje):
    from PIL import ImageDraw
    d = ImageDraw.Draw(obraz_pil)
    W = obraz_pil.width
    g = max(2, round(W / 450))
    fs = round(max(14, W / 55))
    f = czcionka(fs)

    def etykieta(x, y, kolor, tekst):
        pad = round(fs * 0.3)
        x0, y0, x1, y1 = d.textbbox((0, 0), tekst, font=f)
        tw, th = x1 - x0 + 2 * pad, fs + 2 * pad
        ty = y - th if y - th >= 0 else y
        d.rectangle([x, ty, x + tw, ty + th], fill=kolor)
        d.text((x + pad, ty + pad - y0), tekst, font=f, fill=(255, 255, 255))

    for o in wynik["obiekty"]:
        x0, y0, x1, y1 = o["ramka"]
        d.rectangle([x0, y0, x1, y1], outline=KOLORY["obiekt"], width=g)
        etykieta(x0, y0, KOLORY["obiekt"], f"{COCO_PL.get(o['klasa'], o['klasa'])} {round(o['pewnosc'] * 100)}%")
    for t in wynik["twarze"]:
        x0, y0, x1, y1 = t["ramka"]
        kolor = KOLORY["znana"] if t["imie"] and t["imie"] != "Nieznana osoba" else KOLORY["twarz"]
        d.rectangle([x0, y0, x1, y1], outline=kolor, width=g)
        etykieta(x0, y0, kolor, podpis_twarzy(t, opcje.get("twarze", True)))
    for h in wynik["dlonie"]:
        pk = h["punkty"]
        for a, b in POLACZENIA_DLONI:
            d.line([pk[a], pk[b]], fill=KOLORY["dlon"], width=g)
        for x, y in pk:
            d.ellipse([x - g * 1.5, y - g * 1.5, x + g * 1.5, y + g * 1.5], fill=(255, 255, 255))
        tekst = GESTY_PL.get(h["gest"], h["gest"]) if h["gest"] != "None" else PALCE[h["palce"]]
        etykieta(min(x for x, _ in pk), min(y for _, y in pk) - g * 4, KOLORY["dlon"], tekst)
    return obraz_pil


# ----------------------------------------------------------------------------------------------
# Źródła obrazu
# ----------------------------------------------------------------------------------------------
class Kamera:
    rodzaj = "kamera"

    def __init__(self, nr=0):
        import cv2
        self.cv2 = cv2
        api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(nr, api)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(nr)
        if not self.cap.isOpened():
            raise RuntimeError("Nie można otworzyć kamery (zajęta przez inny program albo brak uprawnień).")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def klatka(self):
        ok, k = self.cap.read()
        return k if ok else None

    def zamknij(self):
        self.cap.release()


class Ekran:
    rodzaj = "ekran"

    def __init__(self):
        from PIL import ImageGrab
        self.grab = ImageGrab.grab

    def klatka(self):
        import cv2
        import numpy as np
        im = self.grab()
        if im.width > 1600:
            im = im.resize((1600, round(im.height * 1600 / im.width)))
        return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)

    def zamknij(self):
        pass


class Zdjecie:
    rodzaj = "zdjecie"

    def __init__(self, sciezka):
        import cv2
        import numpy as np
        dane = np.fromfile(sciezka, np.uint8)          # działa też z polskimi znakami w ścieżce
        k = cv2.imdecode(dane, cv2.IMREAD_COLOR)
        if k is None:
            raise RuntimeError("Nie udało się wczytać zdjęcia.")
        if max(k.shape[:2]) > 1600:
            s = 1600 / max(k.shape[:2])
            k = cv2.resize(k, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        self.k = k

    def klatka(self):
        time.sleep(0.05)
        return self.k.copy()

    def zamknij(self):
        pass


# ----------------------------------------------------------------------------------------------
# Okno aplikacji (Tkinter)
# ----------------------------------------------------------------------------------------------
class Aplikacja:
    TLO, POWIERZCHNIA, TUSZ, SZARY, LINIA, SCENA = "#eef1f4", "#ffffff", "#14213d", "#5b6577", "#d6dce4", "#0f1726"

    def __init__(self, fabryka_analizatora=Analizator):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.fabryka = fabryka_analizatora
        self.analizator = None
        self.zrodlo = None
        self.dziala = False
        self.blokada = threading.Lock()
        self.ostatni = None            # (obraz PIL z ramkami, wynik)
        self.osoby = self._wczytaj_osoby()
        self.gest_od = None
        self.ostatnia_akcja = 0.0
        self.fps = 0.0

        self.root = root = tk.Tk()
        root.title("Rozpoznawacz – twarze, uśmiech, gesty, osoby i obiekty")
        root.geometry("1440x880")
        root.minsize(1000, 640)
        root.configure(bg=self.TLO)
        self._style()
        self._buduj()
        root.protocol("WM_DELETE_WINDOW", self.zamknij)
        root.after(100, self._wczytaj_modele)
        root.after(33, self._odswiez_obraz)
        root.after(250, self._odswiez_panele)

    # --- wygląd ---
    def _style(self):
        ttk = self.ttk
        s = ttk.Style(self.root)
        try:
            s.theme_use("clam")
        except Exception:
            pass
        rodzina = "Segoe UI" if os.name == "nt" else "DejaVu Sans"
        self.f = lambda r, w="normal": (rodzina, r, w)
        s.configure(".", background=self.TLO, foreground=self.TUSZ, font=self.f(10))
        s.configure("Panel.TFrame", background=self.POWIERZCHNIA)
        s.configure("Panel.TLabel", background=self.POWIERZCHNIA, foreground=self.TUSZ)
        s.configure("Szary.TLabel", background=self.POWIERZCHNIA, foreground=self.SZARY, font=self.f(9))
        s.configure("Tytul.TLabel", background=self.POWIERZCHNIA, font=self.f(11, "bold"))
        s.configure("Duzy.TLabel", background=self.POWIERZCHNIA, font=self.f(30, "bold"))
        s.configure("TButton", font=self.f(10, "bold"), padding=(12, 6), background=self.POWIERZCHNIA,
                    bordercolor=self.LINIA)
        s.configure("Glowny.TButton", background=self.TUSZ, foreground=self.TLO)
        s.map("Glowny.TButton", background=[("active", "#24345a"), ("disabled", "#8a93a6")])
        s.configure("TCheckbutton", background=self.TLO, font=self.f(10))
        s.configure("Panel.TCheckbutton", background=self.POWIERZCHNIA)
        s.configure("Usmiech.Horizontal.TProgressbar", troughcolor=self.LINIA, background="#e8a33d",
                    bordercolor=self.LINIA, lightcolor="#e8a33d", darkcolor="#e8a33d")

    def _panel(self, rodzic, tytul):
        ramka = self.tk.Frame(rodzic, bg=self.POWIERZCHNIA, highlightbackground=self.LINIA, highlightthickness=1)
        ramka.pack(fill="x", pady=(0, 14))
        wnetrze = self.ttk.Frame(ramka, style="Panel.TFrame", padding=(14, 10))
        wnetrze.pack(fill="both", expand=True)
        self.ttk.Label(wnetrze, text=tytul, style="Tytul.TLabel").pack(anchor="w", pady=(0, 6))
        return wnetrze

    def _buduj(self):
        tk, ttk = self.tk, self.ttk
        root = self.root
        # nagłówek
        gora = tk.Frame(root, bg=self.TLO)
        gora.pack(fill="x", padx=20, pady=(14, 8))
        tytul = tk.Frame(gora, bg=self.TLO)
        tytul.pack(side="left")
        tk.Label(tytul, text="Rozpoznawacz", bg=self.TLO, fg=self.TUSZ, font=self.f(16, "bold")).pack(anchor="w")
        tk.Label(tytul, text="Twarze, uśmiech, gesty, znane osoby i obiekty – z kamery, ekranu lub zdjęcia",
                 bg=self.TLO, fg=self.SZARY, font=self.f(10)).pack(anchor="w")
        przyciski = tk.Frame(gora, bg=self.TLO)
        przyciski.pack(side="right")
        self.b_kamera = ttk.Button(przyciski, text="Włącz kamerę", style="Glowny.TButton",
                                   command=lambda: self.start("kamera"), state="disabled")
        self.b_ekran = ttk.Button(przyciski, text="Udostępnij ekran", command=lambda: self.start("ekran"),
                                  state="disabled")
        self.b_zdjecie = ttk.Button(przyciski, text="Wczytaj zdjęcie", command=lambda: self.start("zdjecie"),
                                    state="disabled")
        self.b_stop = ttk.Button(przyciski, text="Zatrzymaj", command=self.stop, state="disabled")
        for b in (self.b_kamera, self.b_ekran, self.b_zdjecie, self.b_stop):
            b.pack(side="left", padx=4)
        tk.Frame(root, bg=self.LINIA, height=1).pack(fill="x")

        glowna = tk.Frame(root, bg=self.TLO)
        glowna.pack(fill="both", expand=True, padx=20, pady=14)
        prawa = tk.Frame(glowna, bg=self.TLO, width=340)
        prawa.pack(side="right", fill="y", padx=(18, 0))
        prawa.pack_propagate(False)
        lewa = tk.Frame(glowna, bg=self.TLO)
        lewa.pack(side="left", fill="both", expand=True)

        # opcje (na dole) i pasek stanu – pakowane przed sceną, żeby obraz ich nie wypychał
        self.o = {k: tk.BooleanVar(value=v) for k, v in (("twarze", True), ("kto", True), ("obiekty", True),
                                                          ("dlonie", True), ("zrzut_gestem", False),
                                                          ("dokladnie", False), ("ramki", True), ("lustro", True))}
        pasek = tk.Frame(lewa, bg=self.TLO)
        pasek.pack(side="bottom", fill="x", pady=(8, 0))
        self.status = tk.Label(lewa, text="Ładuję modele…", bg=self.TLO, fg=self.SZARY, font=self.f(9), anchor="w")
        self.status.pack(side="bottom", fill="x", pady=(8, 0))

        # scena z obrazem (ramka o stałym rozmiarze, obraz dopasowywany do niej)
        self.ramka_sceny = tk.Frame(lewa, bg=self.SCENA)
        self.ramka_sceny.pack(side="top", fill="both", expand=True)
        self.scena = tk.Label(self.ramka_sceny, bg=self.SCENA, fg="#c9d2df", font=self.f(11), justify="center",
                              bd=0, text="Wybierz źródło obrazu: kamerę, ekran albo zdjęcie.\n"
                                         "Wszystko liczy się lokalnie na tym komputerze.")
        self.scena.place(relx=0, rely=0, relwidth=1, relheight=1)
        opisy = [("twarze", "Twarze i emocje"), ("kto", "Kto to jest"), ("obiekty", "Obiekty"),
                 ("dlonie", "Gesty dłoni"), ("zrzut_gestem", "Zrzut gestem V (przytrzymaj 1 s)"),
                 ("dokladnie", "Dokładniejsze wykrywanie twarzy"), ("ramki", "Ramki i podpisy na obrazie"),
                 ("lustro", "Odbicie lustrzane kamery")]
        self.b_zrzut = ttk.Button(pasek, text="Zapisz zrzut", command=self.zrzut, state="disabled")
        self.b_zrzut.pack(side="right", anchor="n", padx=(8, 0))
        siatka = tk.Frame(pasek, bg=self.TLO)
        siatka.pack(side="left", fill="x")
        for i, (k, opis) in enumerate(opisy):
            ttk.Checkbutton(siatka, text=opis, variable=self.o[k]).grid(row=i // 3, column=i % 3, sticky="w",
                                                                          padx=(0, 16), pady=1)

        # panele boczne
        p = self._panel(prawa, "Uśmiech")
        wiersz = ttk.Frame(p, style="Panel.TFrame")
        wiersz.pack(fill="x")
        self.l_usmiech = ttk.Label(wiersz, text="–", style="Duzy.TLabel")
        self.l_usmiech.pack(side="left")
        self.l_usmiech_opis = ttk.Label(wiersz, text="brak twarzy", style="Szary.TLabel")
        self.l_usmiech_opis.pack(side="left", padx=10, pady=(14, 0))
        self.v_usmiech = tk.DoubleVar(value=0)
        ttk.Progressbar(p, variable=self.v_usmiech, maximum=100,
                        style="Usmiech.Horizontal.TProgressbar").pack(fill="x", pady=(8, 2))

        self.p_gesty = self._panel(prawa, "Gesty")
        self.p_wykryte = self._panel(prawa, "Na obrazie")

        p = self._panel(prawa, "Znane osoby")
        ttk.Label(p, text="Ustaw w kadrze jedną osobę, wpisz imię i dodaj.\nDodaj 2–3 ujęcia tej samej osoby.",
                  style="Szary.TLabel").pack(anchor="w")
        wiersz = ttk.Frame(p, style="Panel.TFrame")
        wiersz.pack(fill="x", pady=(8, 4))
        self.e_imie = ttk.Entry(wiersz, font=self.f(10))
        self.e_imie.pack(side="left", fill="x", expand=True)
        self.b_dodaj = ttk.Button(wiersz, text="Dodaj", command=self.dodaj_osobe, state="disabled")
        self.b_dodaj.pack(side="left", padx=(6, 0))
        self.p_osoby = ttk.Frame(p, style="Panel.TFrame")
        self.p_osoby.pack(fill="x")
        self._pokaz_osoby()

    # --- lista w panelu ---
    def _lista(self, panel, wiersze, pusto):
        for w in panel.winfo_children()[1:]:
            w.destroy()
        if not wiersze:
            self.ttk.Label(panel, text=pusto, style="Szary.TLabel").pack(anchor="w")
            return
        for kolor, lewy, prawy in wiersze[:12]:
            r = self.tk.Frame(panel, bg=self.POWIERZCHNIA)
            r.pack(fill="x", pady=1)
            if kolor:
                self.tk.Label(r, text="●", fg="#%02x%02x%02x" % kolor, bg=self.POWIERZCHNIA,
                              font=self.f(10)).pack(side="left")
            self.tk.Label(r, text=lewy, bg=self.POWIERZCHNIA, fg=self.TUSZ, font=self.f(10)).pack(side="left")
            self.tk.Label(r, text=prawy, bg=self.POWIERZCHNIA, fg=self.SZARY, font=self.f(9)).pack(side="right")

    def _ustaw_status(self, tekst, blad=False):
        self.status.configure(text=tekst, fg="#c4413a" if blad else self.SZARY)

    # --- modele ---
    def _wczytaj_modele(self):
        def praca():
            try:
                a = self.fabryka(postep=lambda t: self.root.after(0, self._ustaw_status, t))
                self.analizator = a
                self.root.after(0, self._modele_gotowe)
            except Exception as e:
                loguj("Ładowanie modeli:\n" + traceback.format_exc())
                self.root.after(0, self._ustaw_status, f"Nie udało się wczytać modeli: {e}", True)
        threading.Thread(target=praca, daemon=True).start()

    def _modele_gotowe(self):
        for b in (self.b_kamera, self.b_ekran, self.b_zdjecie):
            b.configure(state="normal")
        self._ustaw_status("Modele gotowe. Wybierz źródło obrazu.")
        loguj("Modele gotowe.")

    # --- źródła ---
    def start(self, rodzaj):
        self.stop(cicho=True)
        try:
            if rodzaj == "kamera":
                self._ustaw_status("Uruchamiam kamerę…")
                self.root.update_idletasks()
                self.zrodlo = Kamera()
            elif rodzaj == "ekran":
                self.zrodlo = Ekran()
            else:
                from tkinter import filedialog
                sciezka = filedialog.askopenfilename(
                    title="Wybierz zdjęcie",
                    filetypes=[("Obrazy", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Wszystkie pliki", "*.*")])
                if not sciezka:
                    return
                self.zrodlo = Zdjecie(sciezka)
        except Exception as e:
            loguj("Start źródła:\n" + traceback.format_exc())
            self._ustaw_status(str(e), True)
            return
        self.dziala = True
        for b in (self.b_stop, self.b_zrzut, self.b_dodaj):
            b.configure(state="normal")
        threading.Thread(target=self._petla, daemon=True).start()
        loguj(f"Start: {rodzaj}")

    def stop(self, cicho=False):
        self.dziala = False
        time.sleep(0.1)
        if self.zrodlo:
            try:
                self.zrodlo.zamknij()
            except Exception:
                pass
        self.zrodlo = None
        with self.blokada:
            self.ostatni = None
        for b in (self.b_stop, self.b_zrzut, self.b_dodaj):
            b.configure(state="disabled")
        self.scena.configure(image="", text="Zatrzymano. Wybierz źródło obrazu.")
        self.scena.image = None
        if not cicho:
            self._ustaw_status("Zatrzymano.")

    def _opcje(self):
        return {k: v.get() for k, v in self.o.items()}

    # --- pętla analizy (osobny wątek) ---
    def _petla(self):
        import cv2
        from PIL import Image
        zrodlo = self.zrodlo
        t_poprz = time.monotonic()
        bledy = 0
        while self.dziala and zrodlo is self.zrodlo:
            try:
                k = zrodlo.klatka()
                if k is None:
                    time.sleep(0.02)
                    continue
                opcje = self._opcje()
                lustro = zrodlo.rodzaj == "kamera" and opcje["lustro"]
                if lustro:
                    k = cv2.flip(k, 1)
                with self.analizator.blokada:
                    self.analizator.ustaw_dokladnosc(opcje["dokladnie"])
                wynik = self.analizator.analizuj(
                    k, opcje, self.osoby, zamien_strone_dloni=(zrodlo.rodzaj == "kamera" and not lustro))
                obraz = Image.fromarray(cv2.cvtColor(k, cv2.COLOR_BGR2RGB))
                if opcje["ramki"]:
                    rysuj(obraz, wynik, opcje)
                with self.blokada:
                    self.ostatni = (obraz, wynik)
                self._akcje_gestami(wynik, opcje)
                teraz = time.monotonic()
                self.fps = 0.8 * self.fps + 0.2 / max(1e-3, teraz - t_poprz)
                t_poprz = teraz
                bledy = 0
            except Exception as e:
                bledy += 1
                loguj("Analiza:\n" + traceback.format_exc())
                self.root.after(0, self._ustaw_status, f"Błąd analizy: {e}", True)
                time.sleep(0.5)
                if bledy > 20:
                    break

    def _akcje_gestami(self, wynik, opcje):
        if not opcje["zrzut_gestem"]:
            self.gest_od = None
            return
        teraz = time.monotonic()
        if any(h["gest"] == "Victory" for h in wynik["dlonie"]):
            if self.gest_od is None:
                self.gest_od = teraz
            elif teraz - self.gest_od >= 1.0 and teraz - self.ostatnia_akcja > 2.0:
                self.ostatnia_akcja = teraz
                self.gest_od = None
                self.root.after(0, self.zrzut, "Zapisano zrzut gestem V.")
        else:
            self.gest_od = None

    # --- odświeżanie GUI ---
    def _odswiez_obraz(self):
        from PIL import Image, ImageTk
        with self.blokada:
            ost = self.ostatni
        if ost and self.dziala:
            obraz = ost[0]
            W, H = max(1, self.ramka_sceny.winfo_width()), max(1, self.ramka_sceny.winfo_height())
            s = min(W / obraz.width, H / obraz.height)
            maly = obraz.resize((max(1, int(obraz.width * s)), max(1, int(obraz.height * s))), Image.BILINEAR)
            foto = ImageTk.PhotoImage(maly)
            self.scena.configure(image=foto, text="")
            self.scena.image = foto
        self.root.after(33, self._odswiez_obraz)

    def _odswiez_panele(self):
        with self.blokada:
            wynik = self.ostatni[1] if self.ostatni else None
        twarze = wynik["twarze"] if wynik else []
        dlonie = wynik["dlonie"] if wynik else []
        obiekty = wynik["obiekty"] if wynik else []
        if twarze:
            u = max(t["usmiech"] for t in twarze)
            self.l_usmiech.configure(text=f"{round(u * 100)}%")
            self.l_usmiech_opis.configure(text="ktoś się uśmiecha" if u > 0.6 else "lekki uśmiech" if u > 0.25
                                          else "bez uśmiechu")
            self.v_usmiech.set(u * 100)
        else:
            self.l_usmiech.configure(text="–")
            self.l_usmiech_opis.configure(text="brak twarzy")
            self.v_usmiech.set(0)

        self._lista(self.p_gesty, [(None, (f"Dłoń {h['strona']}: " if h["strona"] else "Dłoń: ") +
                                    GESTY_PL.get(h["gest"], h["gest"]), PALCE[h["palce"]]) for h in dlonie],
                    "Nie widać dłoni.")
        wiersze = []
        for t in twarze:
            znana = t["imie"] and t["imie"] != "Nieznana osoba"
            wiersze.append((KOLORY["znana"] if znana else KOLORY["twarz"], t["imie"] or "Twarz",
                            EMOCJE_PL.get(t["emocja"], t["emocja"])))
        licz = {}
        for o in obiekty:
            n = COCO_PL.get(o["klasa"], o["klasa"])
            licz[n] = licz.get(n, 0) + 1
        for n, c in sorted(licz.items(), key=lambda x: -x[1]):
            wiersze.append((KOLORY["obiekt"], n, f"× {c}"))
        for h in dlonie:
            wiersze.append((KOLORY["dlon"], "Dłoń" + (" " + h["strona"] if h["strona"] else ""),
                            GESTY_PL.get(h["gest"], h["gest"])))
        self._lista(self.p_wykryte, wiersze,
                    "Nic nie wykryto w tej chwili." if self.dziala else "Nic jeszcze nie wykryto.")
        if self.dziala and self.zrodlo and not str(self.status.cget("text")).startswith(("Zapisano", "Dodano",
                                                                                          "Błąd", "Nie ", "Wpisz",
                                                                                          "Widzę")):
            nazwy = {"kamera": "Kamera", "ekran": "Ekran", "zdjecie": "Zdjęcie"}
            self._ustaw_status(f"{nazwy[self.zrodlo.rodzaj]} · {self.fps:.0f} klatek/s · twarze: {len(twarze)} · "
                               f"obiekty: {len(obiekty)} · dłonie: {len(dlonie)}")
        self.root.after(250, self._odswiez_panele)

    # --- akcje ---
    def zrzut(self, komunikat=None):
        with self.blokada:
            ost = self.ostatni
        if not ost:
            return
        os.makedirs(KATALOG_ZRZUTOW, exist_ok=True)
        sciezka = os.path.join(KATALOG_ZRZUTOW, f"zrzut-{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}.png")
        ost[0].save(sciezka)
        self._ustaw_status((komunikat or "Zapisano zrzut.") + f" Plik: zrzuty\\{os.path.basename(sciezka)}")
        self.root.after(3000, lambda: self._ustaw_status(""))

    def _wczytaj_osoby(self):
        try:
            with open(PLIK_OSOB, encoding="utf-8") as f:
                dane = json.load(f)
            return [o for o in dane if o.get("imie") and o.get("wektory")]
        except Exception:
            return []

    def _zapisz_osoby(self):
        with open(PLIK_OSOB, "w", encoding="utf-8") as f:
            json.dump(self.osoby, f, ensure_ascii=False)

    def _pokaz_osoby(self):
        for w in self.p_osoby.winfo_children():
            w.destroy()
        if not self.osoby:
            self.ttk.Label(self.p_osoby, text="Nikogo jeszcze nie dodano.", style="Szary.TLabel").pack(anchor="w")
            return
        for i, o in enumerate(self.osoby):
            r = self.tk.Frame(self.p_osoby, bg=self.POWIERZCHNIA)
            r.pack(fill="x", pady=1)
            n = len(o["wektory"])
            self.tk.Label(r, text=f"{o['imie']} ({n} {'ujęcie' if n == 1 else 'ujęcia' if n < 5 else 'ujęć'})",
                          bg=self.POWIERZCHNIA, fg=self.TUSZ, font=self.f(10)).pack(side="left")
            self.ttk.Button(r, text="Usuń", command=lambda i=i: self._usun_osobe(i)).pack(side="right")

    def _usun_osobe(self, i):
        del self.osoby[i]
        self._zapisz_osoby()
        self._pokaz_osoby()

    def dodaj_osobe(self):
        imie = self.e_imie.get().strip()
        if not imie:
            self._ustaw_status("Wpisz imię osoby, którą chcesz dodać.", True)
            return
        if not self.zrodlo:
            self._ustaw_status("Najpierw włącz kamerę, ekran albo zdjęcie.", True)
            return
        k = self.zrodlo.klatka()
        if k is None:
            return
        if self.zrodlo.rodzaj == "kamera" and self.o["lustro"].get():
            import cv2
            k = cv2.flip(k, 1)
        try:
            wektor, ile = self.analizator.dodaj_osobe(k)
        except Exception as e:
            loguj("Dodawanie osoby:\n" + traceback.format_exc())
            self._ustaw_status(f"Nie udało się dodać osoby: {e}", True)
            return
        if wektor is None:
            self._ustaw_status("Nie widzę żadnej twarzy. Ustaw się przodem do kamery, w dobrym świetle." if ile == 0
                               else f"Widzę {ile} twarze. Do dodania potrzebna jest dokładnie jedna.", True)
            return
        istniejaca = next((o for o in self.osoby if o["imie"].lower() == imie.lower()), None)
        if istniejaca:
            istniejaca["wektory"].append(wektor.tolist())
        else:
            self.osoby.append({"imie": imie, "wektory": [wektor.tolist()]})
        self._zapisz_osoby()
        self._pokaz_osoby()
        self._ustaw_status(f"Dodano ujęcie: {imie}.")

    def zamknij(self):
        self.dziala = False
        try:
            if self.zrodlo:
                self.zrodlo.zamknij()
        finally:
            self.root.destroy()

    def uruchom(self):
        self.root.mainloop()


# ----------------------------------------------------------------------------------------------
# Tryb testowy (bez okna) i start
# ----------------------------------------------------------------------------------------------
def test():
    print("=== Test rozpoznawacza ===")
    loguj(f"Python {sys.version.split()[0]} ({sys.executable})")
    import cv2
    import numpy as np
    loguj(f"OpenCV {cv2.__version__}, SFace: {hasattr(cv2, 'FaceRecognizerSF')}")
    try:
        import tkinter
        loguj(f"Tkinter OK (Tk {tkinter.TkVersion})")
    except Exception as e:
        loguj(f"Tkinter BRAK: {e}")
    a = Analizator(postep=lambda t: (print(t), loguj(t)))
    obrazy = []
    try:
        from skimage import data
        obrazy += [("astronautka", cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)),
                   ("kawa", cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR))]
    except Exception:
        pass
    try:
        obrazy.append(("ekran", Ekran().klatka()))
    except Exception as e:
        loguj(f"Zrzut ekranu nie działa: {e}")
    opcje = {"twarze": True, "kto": True, "obiekty": True, "dlonie": True}
    for nazwa, k in obrazy:
        osoby = []
        t0 = time.monotonic()
        w = a.analizuj(k, opcje, osoby)
        ms = (time.monotonic() - t0) * 1000
        twarze = [(podpis_twarzy(t), round(t["usmiech"], 2)) for t in w["twarze"]]
        obiekty = [COCO_PL.get(o["klasa"], o["klasa"]) for o in w["obiekty"]]
        loguj(f"{nazwa}: {ms:.0f} ms, twarze={twarze}, obiekty={obiekty}, dłonie={len(w['dlonie'])}")
        if w["twarze"]:
            wek, ile = a.dodaj_osobe(k)
            if wek is not None:
                imie, s = a.kto_to(wek, [{"imie": "test", "wektory": [wek.tolist()]}])
                loguj(f"{nazwa}: SFace wektor {wek.shape}, samopodobieństwo {s:.3f} -> {imie}")
    loguj("TEST ZAKOŃCZONY")
    print(f"Wynik zapisano w {PLIK_LOGU}")


def main():
    _wylacz_wstrzymywanie_konsoli()
    os.chdir(KATALOG)
    print("Rozpoznawacz – start (to okno musi zostać otwarte, zamknięcie okna aplikacji kończy program)")
    _sprawdz_biblioteki()
    if "--test" in sys.argv:
        test()
        return
    loguj(f"Start: Python {sys.version.split()[0]}")
    Aplikacja().uruchom()
    loguj("Zamknięto okno.")


if __name__ == "__main__":
    main()
