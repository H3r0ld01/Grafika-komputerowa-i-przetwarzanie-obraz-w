# %% [markdown]
# # Histogram zdjęcia – analiza i ocena jakości
#
# 1. Wczytanie zdalnego zdjęcia (Wikimedia Commons) wraz ze sprawdzeniem, czy serwer na to pozwala.
# 2. Histogram całego zdjęcia (luminancja) oraz kanałów R, G, B.
# 3. Algorytm oceny jakości na podstawie właściwości histogramu.
# 4. **Bonus:** automatyczna poprawa zdjęcia ocenionego jako wadliwe.
#
# Wymagane biblioteki: `numpy`, `matplotlib`, `pillow`, `requests`.

# %%
import io
import sys

import matplotlib.pyplot as plt
import numpy as np
import requests
from PIL import Image

# Zdjęcie z Wikimedia Commons (licencja CC BY-SA).
# Special:FilePath przekierowuje do właściwego pliku, ?width= zwraca miniaturę.
URL = "https://commons.wikimedia.org/wiki/Special:FilePath/Tuscan_Landscape_6.JPG?width=1280"

# Wikimedia wymaga nagłówka User-Agent identyfikującego klienta (bez niego zwraca 403).
HEADERS = {"User-Agent": "WSB-histogram-lab/1.0 (projekt studencki; python-requests)"}


# %% [markdown]
# ## 1. Wczytanie zdalnego zdjęcia
#
# Przed pobraniem sprawdzamy, czy strona pozwala na załadowanie zdjęcia:
# kod odpowiedzi HTTP, typ zawartości (`Content-Type: image/*`) oraz nagłówek CORS
# `Access-Control-Allow-Origin` (ważny, gdyby zdjęcie miało być ładowane np. z przeglądarki).

# %%
def sprawdz_dostep(url: str) -> bool:
    """Sprawdza, czy zdalne zdjęcie można pobrać. Zwraca True/False i wypisuje raport."""
    try:
        r = requests.head(url, headers=HEADERS, allow_redirects=True, timeout=15)
        if r.status_code in (405, 501):  # serwer nie obsługuje HEAD -> próbujemy GET
            r = requests.get(url, headers=HEADERS, stream=True, timeout=15)
    except requests.RequestException as e:
        print(f"[BŁĄD] Brak połączenia z serwerem: {e}")
        return False

    typ = r.headers.get("Content-Type", "?")
    cors = r.headers.get("Access-Control-Allow-Origin", "brak")
    print(f"Adres końcowy : {r.url}")
    print(f"Status HTTP   : {r.status_code}")
    print(f"Content-Type  : {typ}")
    print(f"CORS (ACAO)   : {cors}")

    if r.status_code != 200:
        print("[NIE] Serwer odmówił dostępu do zasobu.")
        return False
    if not typ.startswith("image/"):
        print("[NIE] Pod adresem nie ma pliku graficznego.")
        return False
    print("[TAK] Strona pozwala na zdalne załadowanie zdjęcia.")
    return True


def wczytaj_zdjecie(url: str) -> np.ndarray:
    """Pobiera zdjęcie i zwraca tablicę uint8 o kształcie (H, W, 3)."""
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    img = Image.open(io.BytesIO(r.content)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


# %% [markdown]
# ## 2. Histogramy
#
# Histogram „całego zdjęcia” liczony jest dla luminancji (jasności postrzeganej),
# wg wzoru ITU-R BT.601: `Y = 0.299 R + 0.587 G + 0.114 B`.

# %%
def luminancja(img: np.ndarray) -> np.ndarray:
    y = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


def histogram(kanal: np.ndarray) -> np.ndarray:
    """Liczba pikseli dla każdej z 256 wartości jasności."""
    return np.bincount(kanal.ravel(), minlength=256)


def histogramy(img: np.ndarray) -> dict:
    return {
        "L": histogram(luminancja(img)),
        "R": histogram(img[..., 0]),
        "G": histogram(img[..., 1]),
        "B": histogram(img[..., 2]),
    }


def pokaz_histogramy(img: np.ndarray, tytul: str = "Zdjęcie"):
    h = histogramy(img)
    x = np.arange(256)
    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, 3)

    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(img)
    ax.set_title(tytul)
    ax.axis("off")

    kolory = {"L": "0.3", "R": "tab:red", "G": "tab:green", "B": "tab:blue"}
    nazwy = {"L": "Całe zdjęcie (luminancja)", "R": "Kanał R", "G": "Kanał G", "B": "Kanał B"}
    pozycje = [gs[0, 1], gs[0, 2], gs[1, 1], gs[1, 2]]
    for k, poz in zip("LRGB", pozycje):
        a = fig.add_subplot(poz)
        a.fill_between(x, h[k], color=kolory[k], alpha=0.6, step="mid")
        a.set_xlim(0, 255)
        a.set_title(nazwy[k])
        a.set_xlabel("jasność (0 = czerń, 255 = biel)")
        a.set_ylabel("liczba pikseli")
    fig.tight_layout()
    plt.show()


def pokaz_rgb_nalozone(img: np.ndarray):
    """Wszystkie trzy kanały na jednym wykresie (jak w Lightroomie/Photoshopie)."""
    h = histogramy(img)
    plt.figure(figsize=(9, 3.5))
    for k, c in zip("RGB", ("red", "green", "blue")):
        plt.plot(h[k], color=c, label=f"kanał {k}")
    plt.plot(h["L"], color="black", lw=2, label="luminancja")
    plt.xlim(0, 255)
    plt.legend()
    plt.title("Histogram RGB – kanały nałożone")
    plt.xlabel("jasność")
    plt.ylabel("liczba pikseli")
    plt.show()


# %% [markdown]
# ## 3. Algorytm oceny jakości
#
# Na podstawie opisów histogramu (Photography Life, Adobe) sprawdzamy:
#
# | Cecha | Co mówi histogram | Miara |
# |---|---|---|
# | **Niedoświetlenie** | „góra” przesunięta w lewo, dużo pikseli w cieniach | średnia jasność, % pikseli < 64 |
# | **Prześwietlenie** | „góra” przesunięta w prawo, dużo pikseli w światłach | średnia jasność, % pikseli > 192 |
# | **Przycięte cienie** | pik przy samej krawędzi 0 (utrata szczegółów w czerni) | % pikseli = 0..2 |
# | **Przepalone światła** | pik przy krawędzi 255 (utrata szczegółów w bieli) | % pikseli = 253..255 |
# | **Niski kontrast** | wąski histogram, nie wykorzystuje pełnego zakresu | zakres percentyli 1–99, odchylenie std |
# | **Dominanta barwna** | histogramy kanałów R/G/B przesunięte względem siebie w światłach | różnica średnich R/G/B w najjaśniejszych 10% pikseli |
# | **Posteryzacja** | „grzebień” – puste przedziały wewnątrz zakresu | % pustych wartości w zakresie |
#
# Każda wada odejmuje punkty od 100. Wynik ≥ 80 – dobre, 60–79 – akceptowalne, < 60 – wadliwe.

# %%
def statystyki(img: np.ndarray) -> dict:
    y = luminancja(img).astype(np.float64)
    h = histogram(luminancja(img)).astype(np.float64)
    n = h.sum()
    p1, p99 = np.percentile(y, [1, 99])
    srednie = img.reshape(-1, 3).mean(axis=0)
    # Dominantę mierzymy w jasnych partiach (górne 10% luminancji): białe i jasnoszare
    # obiekty powinny mieć R ≈ G ≈ B. Dzięki temu ciepła scena (np. zachód słońca)
    # nie jest mylona z przebarwieniem całego zdjęcia.
    jasne = img[y >= np.percentile(y, 90)].reshape(-1, 3).mean(axis=0)

    lo, hi = int(p1), int(p99)
    wewnatrz = h[lo:hi + 1]
    return {
        "srednia": y.mean(),
        "mediana": float(np.median(y)),
        "std": y.std(),
        "p1": p1,
        "p99": p99,
        "zakres": p99 - p1,
        "cienie_%": 100 * h[:64].sum() / n,
        "swiatla_%": 100 * h[192:].sum() / n,
        "przyciete_cienie_%": 100 * h[:3].sum() / n,
        "przepalone_%": 100 * h[253:].sum() / n,
        "puste_%": 100 * (wewnatrz == 0).sum() / max(len(wewnatrz), 1),
        "sr_R": srednie[0],
        "sr_G": srednie[1],
        "sr_B": srednie[2],
        "jasne_RGB": jasne,
        "dominanta": float(jasne.max() - jasne.min()),
    }


def ocen_jakosc(img: np.ndarray, wypisz: bool = True) -> dict:
    s = statystyki(img)
    wady = []  # (kod, opis, kara)

    # Ekspozycja
    if s["srednia"] < 70 or s["cienie_%"] > 50:
        kara = min(35, int((70 - min(s["srednia"], 70)) * 0.8 + max(0, s["cienie_%"] - 50) * 0.5) + 10)
        wady.append(("niedoswietlenie", "zdjęcie niedoświetlone (histogram przesunięty w lewo)", kara))
    elif s["srednia"] > 185 or s["swiatla_%"] > 50:
        kara = min(35, int((max(s["srednia"], 185) - 185) * 0.8 + max(0, s["swiatla_%"] - 50) * 0.5) + 10)
        wady.append(("przeswietlenie", "zdjęcie prześwietlone (histogram przesunięty w prawo)", kara))

    # Przycięcie
    if s["przyciete_cienie_%"] > 2:
        wady.append(("przyciete_cienie", f"przycięte cienie ({s['przyciete_cienie_%']:.1f}% pikseli w czerni)",
                     min(20, int(s["przyciete_cienie_%"] * 2))))
    if s["przepalone_%"] > 2:
        wady.append(("przepalone", f"przepalone światła ({s['przepalone_%']:.1f}% pikseli w bieli)",
                     min(20, int(s["przepalone_%"] * 2))))

    # Kontrast
    if s["zakres"] < 150 or s["std"] < 35:
        kara = min(45, int((150 - min(s["zakres"], 150)) * 0.35 + (35 - min(s["std"], 35)) * 0.5) + 5)
        wady.append(("niski_kontrast", f"niski kontrast (wykorzystany zakres {s['zakres']:.0f}/255)", kara))

    # Balans bieli
    if s["dominanta"] > 30:
        kanal = "RGB"[int(np.argmax(s["jasne_RGB"]))]
        wady.append(("dominanta", f"dominanta barwna w jasnych partiach (przewaga kanału {kanal}, "
                                  f"różnica {s['dominanta']:.0f})",
                     min(25, int(s["dominanta"] * 0.4))))

    # Posteryzacja
    if s["puste_%"] > 20:
        wady.append(("posteryzacja", f"posteryzacja ({s['puste_%']:.0f}% pustych wartości w histogramie)",
                     min(15, int(s["puste_%"] * 0.3))))

    wynik = max(0, 100 - sum(k for *_, k in wady))
    werdykt = "DOBRE" if wynik >= 80 else "AKCEPTOWALNE" if wynik >= 60 else "WADLIWE"

    if wypisz:
        print(f"Średnia jasność: {s['srednia']:.1f}   mediana: {s['mediana']:.0f}   "
              f"odch. std: {s['std']:.1f}   zakres p1–p99: {s['p1']:.0f}–{s['p99']:.0f}")
        print(f"Cienie: {s['cienie_%']:.1f}%   światła: {s['swiatla_%']:.1f}%   "
              f"czerń: {s['przyciete_cienie_%']:.1f}%   biel: {s['przepalone_%']:.1f}%")
        print(f"Średnie kanałów R/G/B: {s['sr_R']:.0f} / {s['sr_G']:.0f} / {s['sr_B']:.0f}")
        if wady:
            print("Wykryte wady:")
            for _, opis, kara in wady:
                print(f"  - {opis}  [-{kara} pkt]")
        else:
            print("Nie wykryto wad.")
        print(f"==> OCENA: {wynik}/100 – {werdykt}")

    return {"wynik": wynik, "werdykt": werdykt, "wady": [w[0] for w in wady], "stat": s}


# %% [markdown]
# ## 4. Bonus – poprawa jakości
#
# Korekty dobierane są do wykrytych wad i wykonywane w kolejności:
#
# 1. **Dominanta barwna** → balans bieli: kanały skalowane tak, by najjaśniejsze partie zdjęcia stały się neutralnie szare (wariant metody *white patch*).
# 2. **Niski kontrast / przycięcie** → rozciągnięcie histogramu między percentylami 0,5 i 99,5
#    (ta sama transformacja dla wszystkich kanałów, aby nie zmieniać barw).
# 3. **Niedoświetlenie / prześwietlenie** → korekcja gamma dobrana tak, aby mediana jasności trafiła w 0,45.
# 4. **Posteryzacja** → lekkie rozmycie (wygładza „grzebień” histogramu).
#
# Po korekcie zdjęcie jest oceniane ponownie.

# %%
def balans_bieli(img: np.ndarray) -> np.ndarray:
    """Balans bieli: najjaśniejsze 10% pikseli sprowadzamy do neutralnej szarości."""
    f = img.astype(np.float64)
    y = luminancja(img)
    jasne = f[y >= np.percentile(y, 90)].reshape(-1, 3).mean(axis=0)
    f *= jasne.mean() / np.maximum(jasne, 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def rozciagnij(img: np.ndarray, dol: float = 0.5, gora: float = 99.5) -> np.ndarray:
    y = luminancja(img)
    lo, hi = np.percentile(y, [dol, gora])
    if hi - lo < 1:
        return img
    f = (img.astype(np.float64) - lo) * 255.0 / (hi - lo)
    return np.clip(f, 0, 255).astype(np.uint8)


def korekcja_gamma(img: np.ndarray, cel: float = 0.45) -> np.ndarray:
    med = np.median(luminancja(img)) / 255.0
    med = np.clip(med, 0.02, 0.98)
    gamma = np.log(cel) / np.log(med)  # med ** gamma == cel
    gamma = np.clip(gamma, 0.3, 3.0)
    lut = (255.0 * (np.arange(256) / 255.0) ** gamma).round().astype(np.uint8)
    return lut[img]


def wygladz(img: np.ndarray) -> np.ndarray:
    # rozmycie 3x3 bez dodatkowych bibliotek + delikatny szum (dithering)
    f = img.astype(np.float64)
    p = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode="edge")
    s = sum(p[i:i + f.shape[0], j:j + f.shape[1]] for i in range(3) for j in range(3)) / 9.0
    s += np.random.default_rng(0).normal(0, 0.8, s.shape)
    return np.clip(np.round(s), 0, 255).astype(np.uint8)


def popraw(img: np.ndarray, wady: list) -> tuple[np.ndarray, list]:
    out = img.copy()
    kroki = []
    if "dominanta" in wady:
        out = balans_bieli(out)
        kroki.append("balans bieli (white patch)")
    if {"niski_kontrast", "przyciete_cienie", "przepalone", "niedoswietlenie", "przeswietlenie"} & set(wady):
        out = rozciagnij(out)
        kroki.append("rozciągnięcie histogramu (p0,5–p99,5)")
    s = statystyki(out)
    if s["mediana"] < 90 or s["mediana"] > 170:
        out = korekcja_gamma(out)
        kroki.append("korekcja gamma (mediana → 0,45)")
    if "posteryzacja" in wady:
        out = wygladz(out)
        kroki.append("wygładzenie (redukcja posteryzacji)")
    return out, kroki


def ocen_i_popraw(img: np.ndarray, nazwa: str):
    print(f"\n===== {nazwa} =====")
    ocena = ocen_jakosc(img)
    if ocena["werdykt"] == "DOBRE":
        print("Zdjęcie dobre – korekta nie jest potrzebna.")
        return img
    poprawione, kroki = popraw(img, ocena["wady"])
    print("\nZastosowane korekty: " + ", ".join(kroki))
    print("--- po korekcie ---")
    ocen_jakosc(poprawione)
    porownaj(img, poprawione, nazwa)
    return poprawione


def porownaj(przed: np.ndarray, po: np.ndarray, nazwa: str):
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), gridspec_kw={"height_ratios": [3, 1.3]})
    for i, (im, t) in enumerate(((przed, "przed"), (po, "po korekcie"))):
        ax[0, i].imshow(im)
        ax[0, i].set_title(f"{nazwa} – {t}")
        ax[0, i].axis("off")
        h = histogramy(im)
        for k, c in zip("RGB", ("red", "green", "blue")):
            ax[1, i].plot(h[k], color=c, lw=1)
        ax[1, i].fill_between(np.arange(256), h["L"], color="0.4", alpha=0.4)
        ax[1, i].set_xlim(0, 255)
    fig.tight_layout()
    plt.show()


# %% [markdown]
# ## Uruchomienie – oryginalne zdjęcie

# %%
def main(url: str = URL):
    if not sprawdz_dostep(url):
        sys.exit("Nie można wczytać zdjęcia – podaj inny adres.")
    img = wczytaj_zdjecie(url)
    print(f"Wczytano zdjęcie: {img.shape[1]}x{img.shape[0]} px")

    pokaz_histogramy(img, "Oryginał")
    pokaz_rgb_nalozone(img)
    print("\n--- Ocena jakości oryginału ---")
    ocena = ocen_jakosc(img)
    if ocena["werdykt"] != "DOBRE":
        ocen_i_popraw(img, "Oryginał")
    return img


# %% [markdown]
# ## Test algorytmów na zdjęciach z celowo wprowadzonymi wadami
#
# Oryginał jest poprawnie naświetlony, więc żeby pokazać działanie oceny i korekty,
# generujemy z niego wersje wadliwe: niedoświetloną, prześwietloną, o niskim kontraście
# i z dominantą barwną.

# %%
def wersje_wadliwe(img: np.ndarray) -> dict:
    f = img.astype(np.float64) / 255.0
    return {
        "Niedoświetlone": (255 * f ** 2.2 * 0.55),
        "Prześwietlone": (255 * np.clip(f ** 0.4 * 1.25, 0, 1)),
        "Niski kontrast": (255 * (0.35 + 0.3 * f)),
        "Dominanta barwna": (255 * np.clip(f * [1.0, 0.85, 0.55] + [0.1, 0.03, 0], 0, 1)),
    }


def test_wad(img: np.ndarray):
    for nazwa, w in wersje_wadliwe(img).items():
        ocen_i_popraw(np.clip(w, 0, 255).astype(np.uint8), nazwa)


# %%
if __name__ == "__main__":
    adres = sys.argv[1] if len(sys.argv) > 1 else URL
    obraz = main(adres)
    test_wad(obraz)
