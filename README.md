# System automatycznej anonimizacji materiałów wideo – ReportersWatch

*Inżynieria Oprogramowania – projekt zespołowy, Grupa F (Projekt 2).*

| Parametr | Wartość |
| --- | --- |
| **Klient** | ReportersWatch Sp. z o.o., Karol Wiśniewski (Kierownik Działu Produkcji Wideo) |
| **Prowadzący** | Andrzej Matiolański |
| **Zespół** | Aleksander Zach, Artur Kupiec, Piotr Kolenda |
| **Wersja dokumentacji wymagań** | 1.0 (25 listopada 2026 r.) |

---

## Opis projektu

System jest lokalną aplikacją webową (**on-premise**) z interfejsem w języku polskim (zgodnym z **WCAG 2.1 AA**), uruchamianą w kontenerach Docker na serwerze klienta z kartą GPU NVIDIA (co najmniej 24 GB VRAM). Całe przetwarzanie odbywa się w infrastrukturze klienta — materiały nie są wysyłane do chmury publicznej ani usług zewnętrznych.

System automatycznie usuwa z przesłanych nagrań wideo i audio (do 30 minut) oraz transmisji na żywo (RTSP, opóźnienie ≤ 15 s) informacje pozwalające zidentyfikować osoby zgodnie z art. 4 pkt 1 RODO, przy jednoczesnym zachowaniu rozpoznawalności wskazanego reportera. W przypadku nagrań plikowych redaktor przed publikacją przegląda i koryguje wyniki, a następnie zatwierdza materiał.

**Poza zakresem projektu:** montaż materiału (cięcia, napisy, grafika), publikacja w serwisach zewnętrznych, ręczny przegląd i korekta transmisji na żywo przez redaktora, anonimizacja sylwetki, chodu, ubioru i tatuaży, przetwarzanie w chmurze publicznej, aplikacje mobilne oraz formaty spoza listy poniżej.

---

## Główne funkcjonalności

- **Anonimizacja obrazu (`FACE`, `TXT`)**
  - Wykrywanie i śledzenie między klatkami twarzy (także częściowo zasłoniętych i z profilu), tablic rejestracyjnych (wzory polskie i unijne) oraz tekstu w kadrze (szyldy, ekrany, dokumenty, napisy).
  - Utrzymanie maski przez co najmniej `0,5 s` po utracie detekcji oraz margines `+15%` wymiarów obiektu (`+25%` w transmisji na żywo).
  - Rozpoznawanie reportera na podstawie profilu zawierającego 3–10 zdjęć twarzy i próbkę głosu (min. 30 s) wraz z zapisaną datą zgody na przetwarzanie danych biometrycznych (art. 9 RODO).
  - Nieodwracalne maskowanie: pikselizacja z szumem losowym (twarze) oraz jednolite wypełnienie (tablice i tekst) — bez rozmycia gaussowskiego; usuwanie metadanych pliku (GPS, model urządzenia, autor).
- **Anonimizacja dźwięku (`VOICE`)**
  - Automatyczne rozpoznawanie mowy (ASR) w języku polskim i angielskim (także w jednym nagraniu) ze znacznikami czasu słów.
  - Wykrywanie danych osobowych w transkrypcji (imię i nazwisko, PESEL z sumą kontrolną, adres, telefon, e-mail, numer dokumentu, numer rachunku, numer rejestracyjny, data urodzenia) i zastępowanie ich sygnałem sinusoidalnym `1 kHz` (`−20 dBFS`, margines `100 ms` przed i po fragmencie) z zachowaniem długości i synchronizacji nagrania.
  - Diaryzacja mówców, weryfikacja głosu reportera i nieodwracalna modulacja głosu pozostałych osób (zmiana wysokości o 3–5 półtonów i formantów z losowymi parametrami na mówcę i zadanie).
  - Spójne pseudonimy anonimizowanych osób (`Osoba 1`, `Osoba 2`, …) w obrębie materiału.
- **Przegląd i korekta przez redaktora (pliki)**
  - Podgląd wideo z maskami, osią czasu detekcji oraz transkrypcją z zaznaczonymi usuniętymi fragmentami.
  - Ręczne dodawanie masek (z dalszym automatycznym śledzeniem), usuwanie błędnych masek oraz dodawanie lub cofanie wyciszeń mowy.
  - Pobranie pliku wynikowego możliwe wyłącznie po zatwierdzeniu (`approved`), z zachowaniem oryginalnego kontenera, kodeka, rozdzielczości i liczby klatek na sekundę.
- **Transmisje na żywo (RTSP)**
  - Wejście i wyjście strumienia RTSP (do `1080p` przy `30 kl./s`), bufor `10 s` i opóźnienie ≤ `15 s`.
  - Mechanizm bezpieczeństwa: w razie opóźnień lub awarii modułu przetwarzania system wysyła planszę zastępczą i ciszę zamiast niezanonimizowanego obrazu i dźwięku.
- **Bezpieczeństwo, odwracalna pseudonimizacja i retencja**
  - Logowanie dwuskładnikowe (**2FA**: login, hasło oraz 6-cyfrowy kod **TOTP**), blokada konta na 15 minut po 5 nieudanych próbach, wygaśnięcie sesji po 30 minutach bezczynności, komunikacja wyłącznie po **HTTPS** (TLS 1.2+, ciasteczka `HttpOnly`, `Secure`, `SameSite`).
  - Trzy role użytkowników: **Redaktor**, **Uprawniony do odtworzenia**, **Administrator**.
  - Szyfrowanie oryginałów algorytmem **AES-256-GCM** (klucze materiałów szyfrowane kluczem wyprowadzonym z hasła przez **Argon2id**).
  - Kontrolowane odtworzenie oryginału wyłącznie przez rolę *Uprawniony do odtworzenia* (wymaga hasła klucza i ponownego potwierdzenia TOTP) do końca okresu retencji.
  - Konfigurowalna retencja od `5 s` do `7 dni` (domyślnie `24 h`) realizująca crypto-shredding oryginału, klucza i danych pośrednich oraz niezmienny dziennik audytu.
- **Statystyki**
  - Statystyki pojedynczego pliku: liczba zamaskowanych twarzy, tablic i obszarów tekstu, liczba usuniętych słów, czas przetwarzania, wydajność (`kl./s`, `RTF`), rozmiar i długość materiału.
  - Statystyki globalne za wybrany okres wraz z eksportem do CSV.

---

## Obsługiwane formaty i wymagania jakościowe

### Obsługiwane formaty

| Kategoria | Format | Rozszerzenie | Kodeki | Uwagi |
| --- | --- | --- | --- | --- |
| Wideo | MP4 | `.mp4` | H.264, H.265; dźwięk AAC | Wynik w tym samym formacie |
| Wideo | MOV | `.mov` | H.264, H.265; dźwięk AAC | Kontener QuickTime |
| Audio | MP3 | `.mp3` | MPEG-1 Layer III | Aktywna wyłącznie opcja `VOICE` |
| Strumień | RTSP | brak | H.264; dźwięk AAC | Wejście i wyjście do `1080p`, `30 kl./s` |

Ograniczenia plików: rozdzielczość od `1280×720` (720p) do `3840×2160` (4K), do `60 kl./s`, długość do `30 minut`.

### Kluczowe kryteria mierzalne

- **Wykrywanie i maskowanie (czułość / recall):** twarze ≥ `97%`, tablice rejestracyjne ≥ `95%`, tekst w kadrze ≥ `95%`, dane osobowe w transkrypcji ≥ `90%`.
- **Rozpoznawanie mowy (ASR):** `WER ≤ 10%` dla języka polskiego i angielskiego.
- **Odporność anonimizacji:** `0` dopasowań systemu rozpoznawania twarzy na zamaskowanych obszarach; ≤ `5%` dopasowań systemu weryfikacji mówcy między głosem oryginalnym a zmodulowanym.
- **Wydajność:** plik 30 min w `1080p` ≤ `60 min` (`RTF ≤ 2`), w `4K` ≤ `120 min`; transmisja `1080p @ 30 kl./s` z opóźnieniem ≤ `15 s`; czas odpowiedzi interfejsu ≤ `2 s` dla 95% żądań.
- **Dostępność:** **WCAG 2.1 AA** (`0` błędów w `axe-core`, pełna obsługa klawiaturą, kontrast ≥ `4,5:1`, testy z czytnikiem NVDA).

---

## Architektura systemu

System składa się z trzech głównych komponentów uruchamianych w kontenerach Docker za odwrotnym proxy HTTPS:

1. **Komponent 1 — Dostęp i bezpieczeństwo:** uwierzytelnianie 2FA (TOTP), zarządzanie rolami i sesjami, moduł kryptograficzny (`AES-256-GCM`, `Argon2id`) oraz niezmienny dziennik audytu.
2. **Komponent 2 — Przetwarzanie:** Backend API (`FastAPI`), kolejka zadań (`Celery` + `Redis`), worker wideo na GPU (dekodowanie sprzętowe, detekcja, rozpoznawanie reportera, śledzenie, maskowanie), worker audio (ASR, NER/PII, diaryzacja, modulacja głosu) oraz moduł transmisji na żywo (`RTSP` z buforem `10 s` i planszą zastępczą). Każde zadanie działa w odizolowanym procesie z limitem czasu.
3. **Komponent 3 — Wyniki i zarządzanie danymi:** moduł przeglądu i korekty wyników, statystyki, baza `PostgreSQL`, zaszyfrowany magazyn plików oraz cykliczne zadanie retencji.

---

## Stack technologiczny

Wszystkie komponenty i modele działają wyłącznie lokalnie na infrastrukturze klienta:

| Warstwa | Technologia |
| --- | --- |
| **Frontend** | TypeScript, React, React Aria (WCAG 2.1 AA), odtwarzacz wideo z osią czasu |
| **Backend** | Python 3.12, FastAPI, Celery + Redis |
| **Baza danych** | PostgreSQL |
| **Przetwarzanie wideo** | FFmpeg (NVDEC, NVENC), OpenCV, PyTorch |
| **Twarze i reporter** | Detektor twarzy (np. SCRFD lub YOLO-face) oraz model embeddingów twarzy (np. ArcFace) z licencją komercyjną |
| **Tablice i tekst** | Detektor tablic rejestracyjnych, PaddleOCR |
| **Śledzenie obiektów** | ByteTrack |
| **Mowa** | `faster-whisper` (PL/EN), `pyannote.audio` (diaryzacja), SpeechBrain `ECAPA-TDNN` (weryfikacja mówcy) |
| **Dane osobowe w mowie** | Microsoft Presidio, spaCy (modele `pl` i `en`), reguły (PESEL z sumą kontrolną, telefon, e-mail) |
| **Modulacja głosu** | Wokoder WORLD (`pyworld`) |
| **Transmisja na żywo** | MediaMTX (serwer RTSP), FFmpeg lub GStreamer |
| **Bezpieczeństwo** | `cryptography` (AES-256-GCM), `argon2-cffi`, `pyotp` (TOTP) |
| **Wdrożenie** | Docker Compose z NVIDIA Container Toolkit, odwrotne proxy Caddy (TLS) |
| **Testy** | `pytest`, Playwright, `axe-core`, `jiwer` (WER), Locust |

---

## Zespół i podział ról

| Osoba | Rola | Zakres odpowiedzialności |
| --- | --- | --- |
| **Aleksander Zach** | Frontend, UX i dostępność | Interfejs w języku polskim zgodny z WCAG 2.1 AA, ekran przeglądu i korekty (oś czasu, maski, transkrypcja), statystyki, testy dostępności |
| **Artur Kupiec** | Backend, bezpieczeństwo, transmisja oraz anonimizacja obrazu | API, logowanie 2FA, role, szyfrowanie AES-256, retencja, dziennik audytu, moduł transmisji RTSP, wdrożenie; detekcja twarzy/tablic/tekstu, rozpoznawanie reportera, śledzenie obiektów, maskowanie, renderowanie |
| **Piotr Kolenda** | Anonimizacja dźwięku i jakość | Rozpoznawanie mowy PL/EN, wykrywanie danych osobowych, diaryzacja, modulacja głosu, zbiór testowy i pomiar metryk, diagramy UML |

---

## Struktura katalogów

```text
.
├── backend/                 # API FastAPI, SQLAlchemy 2.0, migracje Alembic, Celery Beat (retencja), auth 2FA, RBAC, kryptografia
├── workers/
│   ├── video/               # Worker wideo Celery: detekcja twarzy/tablic/tekstu, embeddingi reportera, ByteTrack, pikselizacja z szumem, NVDEC/NVENC + CPU
│   └── audio/               # Worker audio Celery: ASR PL/EN (faster-whisper), PII (Presidio + spaCy + reguły), 1 kHz beep, diaryzacja, modulacja pyworld
├── live/                    # Moduł transmisji na żywo RTSP: MediaMTX, kontroler FastAPI, bufor 10 s, dwuprocesowy fail-safe (plansza zastępcza + cisza)
├── frontend/                # Aplikacja SPA (TypeScript + React 18 + React Aria) w języku polskim, zgodna z WCAG 2.1 AA
├── shared/                  # Wspólne enumy domenowe, konfiguracja DEVICE (cuda/cpu), szyfrowanie strumieniowe AES-256-GCM + Argon2id, katalog roboczy
├── infra/                   # Reverse proxy Caddy (TLS 1.2+), konfiguracje Nginx oraz obrazy Dockerfile dla wszystkich usług
├── docs/contracts/          # Kontrakty architektoniczne: schema.sql, openapi.yaml, celery_tasks.md, storage_layout.md
├── tests/                   # Generator syntetycznych próbek (fixtures/) oraz testy akceptacyjne T-01..T-20 (backend, workers, live, e2e Playwright + axe-core)
├── docker-compose.yml       # Stos produkcyjny (Linux + NVIDIA GPU)
├── docker-compose.cpu.yml   # Nadpisanie trybu CPU (DEVICE=cpu — macOS / środowiska bez GPU)
├── LICENSES.md              # Rejestr bibliotek, obrazów bazowych i modeli ML z licencjami dopuszczającymi użycie komercyjne (NF-21)
└── .env.example             # Szablon zmiennych środowiskowych i kont startowych
```

---

## Wymagania środowiskowe i uruchomienie

### Środowisko referencyjne (produkcja)
- Serwer Linux z kartą GPU NVIDIA (min. `24 GB` VRAM)
- Docker + Docker Compose oraz NVIDIA Container Toolkit

### Środowisko deweloperskie / CPU (macOS / Linux bez GPU)
- Docker Desktop / Docker Engine z Docker Compose v2 (lub lokalne Python `3.12` + Node.js `20+` + `ffmpeg`)

### Konfiguracja i uruchomienie w kontenerach

1. Sklonuj repozytorium i przełącz się na gałąź roboczą `dev`:
   ```bash
   git clone https://github.com/arturkupiec/inzynieria_oprogramowania_projekt.git
   cd inzynieria_oprogramowania_projekt
   git checkout dev
   ```
2. Przygotuj plik `.env` na bazie `.env.example` i ustaw własne tajne klucze (`SERVER_MASTER_KEY`, `RESTORER_KEY_PASSWORD`, hasła bazy i kont startowych):
   ```bash
   cp .env.example .env
   ```
3. **Uruchomienie z GPU NVIDIA (`DEVICE=cuda`):**
   ```bash
   docker compose up -d --build
   ```
4. **Uruchomienie w trybie CPU / macOS (`DEVICE=cpu`):**
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build
   ```
5. Po uruchomieniu interfejs webowy dostępny jest pod adresem `https://localhost` (Caddy TLS 1.2+, certyfikat wewnętrzny lub własny w `/etc/caddy/certs/`), a serwer RTSP MediaMTX na porcie `8554`.

### Konta startowe (konfigurowalne w `.env`)
Przy pierwszym starcie `backend/app/seed.py` tworzy domyślne konta (jeśli tabela `users` jest pusta):
- **Administrator:** `admin` / `Admin!ChangeMe2026` (sekret TOTP: `JBSWY3DPEHPK3PXP`)
- **Redaktor:** `redaktor` / `Redaktor!ChangeMe2026` (sekret TOTP: `KRSXG5CTMVRXEZLU`)
- **Uprawniony do odtworzenia:** `uprawniony` / `Uprawniony!ChangeMe2026` (sekret TOTP: `MFRGGZDFMZTWQ2LK`)

---

## Uruchamianie testów

### Testy jednostkowe modułów (Python 3.12 + `pytest`)
```bash
PYTHONPATH=.:backend pytest backend/tests/ -v
PYTHONPATH=.:workers/video pytest workers/video/tests/ -v
PYTHONPATH=.:workers/audio pytest workers/audio/tests/ -v
PYTHONPATH=.:live:workers/video:workers/audio pytest live/tests/ -v
```

### Zestaw testów akceptacyjnych (`T-01..T-20`)
```bash
PYTHONPATH=.:backend:workers/video:workers/audio:live pytest tests/backend/ tests/workers/ tests/live/ -v
```

### Testy frontendu, dostępności (`vitest-axe` / WCAG 2.1 AA) i budowanie SPA
```bash
cd frontend
npm ci
npm test
npm run build
```

### Testy E2E (Playwright + `@axe-core/playwright`, scenariusz `T-18`)
```bash
cd tests/e2e
npm ci
npx playwright install chromium
E2E_BASE_URL=https://localhost npx playwright test
```

> **Kolejność prac:** w pierwszej kolejności zrealizowano wymagania o priorytecie **M (Must)** dla przetwarzania plików, następnie obsługę transmisji na żywo RTSP, a także wymagania o priorytecie **S** (spójne pseudonimy `Osoba 1`, `Osoba 2`… oraz statystyki globalne z eksportem do CSV).
