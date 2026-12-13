# Zestawienie licencji zależności, obrazów i modeli (NF-21)

Dokument stanowi kompletny rejestr licencyjny wszystkich bibliotek, pakietów, obrazów kontenerowych oraz modeli uczenia maszynowego wykorzystywanych w systemie **ReportersWatch** dla firmy **ReportersWatch Sp. z o.o.** (wymaganie **NF-21**).

---

## 1. Deklaracja zgodności komercyjnej i audyt wykluczeń

Wszystkie komponenty oprogramowania i modele sztucznej inteligencji wykorzystane w systemie posiadają licencje dopuszczające **komercyjne wdrożenie on-premise** bez obowiązku ujawniania kodu źródłowego systemu klienta (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `PostgreSQL`, `ISC`, `PSF-2.0`, `MPL-2.0`, dynamicznie linkowane biblioteki `LGPL` oraz wywoływane w osobnych procesach narzędzia systemowe).

### Potwierdzenie braku komponentów AGPL oraz wag niekomercyjnych
W wyniku audytu licencyjnego potwierdza się, że w repozytorium, obrazach Docker ani potokach przetwarzania **NIE występują**:
1. **Brak pakietu `ultralytics` (YOLOv8 / YOLO11 — licencja `AGPL-3.0`)** — detekcja twarzy, tablic rejestracyjnych i tekstu realizowana jest wyłącznie komponentami na licencjach `MIT` i `Apache-2.0` (`OpenCV YuNet`, `facenet-pytorch`, `RapidOCR / PaddleOCR PP-OCRv4`).
2. **Brak niekomercyjnych wag `InsightFace` (np. pakietów `buffalo_l`, `antelopev2`, `RetinaFace-R50` objętych klauzulą *non-commercial research only*)** — wektory cech twarzy reportera (512-dim) wyznaczane są modelem `InceptionResnetV1` z wagami `vggface2` na licencji `MIT` (`facenet-pytorch`).
3. **Brak wag `casia-webface`** — używany jest wyłącznie wariant `vggface2` (`MIT`).
4. **Brak bibliotek Redis 7.4+ (RSALv2/SSPLv1)** — zastosowano wersję `redis:7.2-alpine` na klasycznej licencji `BSD-3-Clause`.
5. **Brak zewnętrznych API chmurowych** — 100% modeli i bibliotek działa lokalnie w infrastrukturze klienta (`NF-13`).

---

## 2. Biblioteki języka Python (`shared`, `backend`, `workers`, `live`, `tests`)

| Pakiet Python | Moduł systemu | Licencja | Użycie komercyjne | Rola w systemie |
| --- | --- | --- | --- | --- |
| `fastapi` | `backend`, `live` | MIT | Tak | Serwer REST API oraz panel sterowania transmisją RTSP |
| `starlette` | `backend`, `live` | BSD-3-Clause | Tak | Warstwa ASGI pod FastAPI |
| `uvicorn` (`uvicorn[standard]`) | `backend`, `live` | BSD-3-Clause | Tak | Serwer produkcyjny ASGI |
| `pydantic` / `pydantic-core` | `backend`, `live` | MIT | Tak | Walidacja schematów żądań i odpowiedzi API |
| `python-multipart` | `backend` | Apache-2.0 | Tak | Strumieniowe przyjmowanie plików `multipart/form-data` |
| `httpx` | `backend`, `live`, `tests` | BSD-3-Clause | Tak | Komunikacja HTTP z wewnętrznym serwisem `live` oraz klient testowy |
| `sqlalchemy` | `backend`, `workers` | MIT | Tak | Warstwa ORM 2.0 i komunikacja z bazą PostgreSQL |
| `alembic` | `backend` | MIT | Tak | Migracje schematu bazy danych PostgreSQL |
| `psycopg` (`psycopg[binary]`) | `backend`, `workers` | LGPL-3.0 | Tak (sterownik DB) | Sterownik PostgreSQL v3 (dynamiczne użycie bez modyfikacji biblioteki) |
| `celery` | `backend`, `workers` | BSD-3-Clause | Tak | Rozproszona kolejka zadań oraz harmonogram Celery Beat |
| `kombu` / `billiard` / `vine` | `backend`, `workers` | BSD-3-Clause | Tak | Warstwa transportowa i izolacja procesów roboczych Celery |
| `redis` | `backend`, `workers` | MIT | Tak | Klient Python dla brokera i magazynu wyników Redis |
| `cryptography` | `shared`, `backend`, `workers` | Apache-2.0 / BSD-3-Clause | Tak | Szyfrowanie strumieniowe `AES-256-GCM` oryginałów i pól bazy danych |
| `argon2-cffi` / `argon2-cffi-bindings` | `shared`, `backend` | MIT | Tak | Haszowanie haseł użytkowników oraz wyprowadzanie klucza KEK (`Argon2id`) |
| `pyotp` | `backend`, `tests` | MIT | Tak | Uwierzytelnianie dwuskładnikowe 2FA zgodne z RFC 6238 (`TOTP`) |
| `numpy` | `workers`, `live`, `tests` | BSD-3-Clause | Tak | Operacje macierzowe dla klatek obrazu i sygnału audio |
| `scipy` | `workers` | BSD-3-Clause | Tak | Algorytm węgierski (`linear_sum_assignment` w ByteTrack), DSP i klasteryzacja |
| `pillow` | `workers`, `live`, `tests` | MIT-CMU (HPND) | Tak | Renderowanie planszy zastępczej (`fail-safe`) i obsługa obrazów |
| `opencv-python-headless` | `workers/video`, `live`, `tests` | Apache-2.0 | Tak | Przetwarzanie klatek wideo, detektor YuNet, operacje morfologiczne i maskowanie |
| `torch` | `workers/video`, `workers/audio` | BSD-3-Clause | Tak | Silnik tensorowy i inferencja GPU CUDA / CPU |
| `torchvision` | `workers/video` | BSD-3-Clause | Tak | Transformacje tensorów wizyjnych |
| `torchaudio` | `workers/audio` | BSD-2-Clause | Tak | Przetwarzanie sygnałów audio dla modeli mówców |
| `facenet-pytorch` | `workers/video` | MIT | Tak | Detekcja twarzy MTCNN oraz ekstrakcja wektorów 512-dim (`InceptionResnetV1`) |
| `onnxruntime` / `onnxruntime-gpu` | `workers/video` | MIT | Tak | Lokalna inferencja modeli ONNX (YuNet, PP-OCRv4) |
| `rapidocr-onnxruntime` | `workers/video` | Apache-2.0 | Tak | Detekcja i rozpoznawanie tekstu w kadrze oraz tablic rejestracyjnych (silnik PP-OCRv4) |
| `paddleocr` *(opcjonalnie)* | `workers/video` | Apache-2.0 | Tak | Bazowy ekosystem modeli OCR PP-OCRv4 |
| `faster-whisper` | `workers/audio` | MIT | Tak | Automatyczne rozpoznawanie mowy PL/EN ze znacznikami czasu słów |
| `ctranslate2` | `workers/audio` | MIT | Tak | Zoptymalizowany silnik inferencji C++/CUDA/CPU dla modeli Whisper |
| `presidio-analyzer` | `workers/audio` | MIT | Tak | Silnik wykrywania danych osobowych (PII) w transkrypcji |
| `spacy` | `workers/audio` | MIT | Tak | Przetwarzanie języka naturalnego i rozpoznawanie jednostek nazewniczych (NER) |
| `soundfile` | `workers/audio` | BSD-3-Clause | Tak | Odczyt i zapis strumieni PCM WAV / FLAC (`libsndfile`) |
| `pyworld` | `workers/audio` | MIT | Tak | Wokoder WORLD do nieodwracalnej modulacji wysokości (`F0`) i formantów głosu |
| `speechbrain` | `workers/audio` | Apache-2.0 | Tak | Weryfikacja mówcy i ekstrakcja wektorów głosu 192-dim (`ECAPA-TDNN`) |
| `pyannote.audio` *(opcjonalnie)* | `workers/audio` | MIT | Tak | Lokalna diaryzacja mówców |
| `pyyaml` | `live`, `workers`, `tests` | MIT | Tak | Konfiguracja YAML (MediaMTX, Presidio, kontrakty) |
| `pytest` | `tests`, moduły | MIT | Tak | Framework testów jednostkowych, integracyjnych i akceptacyjnych |
| `pytest-asyncio` | `tests` | Apache-2.0 | Tak | Obsługa testów asynchronicznych w `pytest` |
| `jiwer` | `tests` | Apache-2.0 | Tak | Wyznaczanie współczynnika błędu słów `WER` dla testu `T-08` |
| `rapidfuzz` | `tests` (zależność `jiwer`) | MIT | Tak | Obliczanie odległości edycyjnej Levenshteina |
| `locust` *(opcjonalnie)* | `tests` | MIT | Tak | Testy obciążeniowe i wydajnościowe API (`NF-10`) |

---

## 3. Pakiety npm (`frontend/` oraz `tests/e2e/`)

| Pakiet npm | Obszar | Licencja | Użycie komercyjne | Rola w systemie |
| --- | --- | --- | --- | --- |
| `react` | `frontend` (runtime) | MIT | Tak | Biblioteka komponentów interfejsu użytkownika SPA |
| `react-dom` | `frontend` (runtime) | MIT | Tak | Renderowanie drzewa DOM w przeglądarce |
| `react-aria-components` | `frontend` (runtime) | Apache-2.0 | Tak | Dostępne komponenty UI zgodne z WAI-ARIA i WCAG 2.1 AA (`NF-14`) |
| `react-aria` / `react-stately` | `frontend` (runtime) | Apache-2.0 | Tak | Prymitywy dostępności klawiaturowej, focus management i czytników ekranu |
| `@internationalized/date` / `number` / `string` | `frontend` (runtime) | Apache-2.0 | Tak | Lokalizacja formatów dla języka polskiego (`pl-PL`) |
| `react-router-dom` / `react-router` | `frontend` (runtime) | MIT | Tak | Routing widoków SPA z ochroną ról RBAC |
| `typescript` | `frontend`, `tests/e2e` (dev) | Apache-2.0 | Tak | Kompilator statycznego typowania TypeScript |
| `vite` / `@vitejs/plugin-react` | `frontend` (dev/build) | MIT | Tak | Bundler i narzędzie budowania aplikacji frontendowej |
| `esbuild` / `rollup` | `frontend` (dev/build) | MIT | Tak | Transpilacja i optymalizacja paczek produkcyjnych JS/CSS |
| `vitest` | `frontend` (dev/test) | MIT | Tak | Runner testów jednostkowych i komponentowych |
| `vitest-axe` | `frontend` (dev/test) | MIT | Tak | Integracja audytu WCAG `axe-core` z testami komponentów |
| `axe-core` | `frontend`, `tests/e2e` (dev/test) | MPL-2.0 | Tak | Silnik automatycznej weryfikacji zgodności z WCAG 2.1 AA (`T-18`) |
| `@testing-library/react` / `dom` / `jest-dom` / `user-event` | `frontend` (dev/test) | MIT | Tak | Testowanie interakcji użytkownika i semantyki ARIA |
| `jsdom` | `frontend` (dev/test) | MIT | Tak | Środowisko DOM dla testów komponentowych |
| `@playwright/test` / `playwright` | `tests/e2e` (dev/test) | Apache-2.0 | Tak | Testy E2E w przeglądarkach Chromium / Firefox / WebKit (`NF-17`, `T-18`) |
| `@axe-core/playwright` | `tests/e2e` (dev/test) | MPL-2.0 | Tak | Automatyczny skan WCAG 2.1 AA stron w testach E2E (`T-18`) |
| `@types/react` / `@types/react-dom` / `@types/node` | `frontend`, `tests/e2e` (dev) | MIT | Tak | Definicje typów TypeScript |
| `semver` / `lru-cache` / `yallist` / `saxes` | `frontend` (pośrednie build/dev) | ISC | Tak | Biblioteki pomocnicze narzędzi budowania Node.js |

---

## 4. Obrazy bazowe Docker i narzędzia systemowe (`infra/` oraz `docker-compose*.yml`)

| Obraz / Narzędzie | Wersja / Tag | Licencja | Użycie komercyjne | Rola w architekturze |
| --- | --- | --- | --- | --- |
| `postgres` | `16-alpine` | PostgreSQL License | Tak | Relacyjna baza danych z niezmiennym dziennikiem audytu |
| `redis` | `7.2-alpine` | BSD-3-Clause | Tak | Broker kolejki zadań Celery oraz magazyn wyników |
| `bluenviron/mediamtx` | `1.9.3` | MIT | Tak | Lokalny serwer strumieniowania RTSP (wejście i wyjście `8554`) |
| `caddy` | `2.8-alpine` | Apache-2.0 | Tak | Odwrotne proxy HTTPS (TLS 1.2/1.3, nagłówki bezpieczeństwa `NF-12`) |
| `nginx` | `1.27-alpine` | BSD-2-Clause | Tak | Serwowanie zbudowanych plików statycznych SPA (`frontend:80`) |
| `node` | `20-alpine` | MIT | Tak | Wyłącznie etap budowania (`multi-stage builder`) aplikacji SPA |
| `python` | `3.12-slim-bookworm` | PSF-2.0 / Debian | Tak | Obraz uruchomieniowy `backend`, `backend-beat` oraz trybu CPU (`docker-compose.cpu.yml`) |
| `nvidia/cuda` | `12.6.2-cudnn-runtime-ubuntu24.04` | NVIDIA CUDA EULA | Tak (on-premise) | Obraz uruchomieniowy GPU dla `worker-video`, `worker-audio` oraz `live` |
| `ffmpeg` / `ffprobe` | Pakiet systemowy OS | LGPL-2.1+ / GPL-2.0+ | Tak (proces CLI) | Dekodowanie/kodowanie MP4/MOV/MP3/RTSP (`NVDEC`/`NVENC`/CPU) i usuwanie metadanych (`-map_metadata -1`), wywoływane wyłącznie jako osobny proces `subprocess` |
| `libsndfile1` | Pakiet systemowy OS | LGPL-2.1+ | Tak (biblioteka sys.) | Systemowa biblioteka odczytu/zapisu audio używana dynamicznie przez `soundfile` |

---

## 5. Modele uczenia maszynowego i wagi (ML Models)

| Model / Zestaw wag | Zadanie | Źródło / Autor | Licencja | Użycie komercyjne | Uwagi licencyjne |
| --- | --- | --- | --- | --- | --- |
| **OpenCV YuNet** (`face_detection_yunet_2023mar.onnx`) | Detekcja twarzy (próg `0.3`, frontalne i profilowe) | OpenCV Zoo (Shiqi Yu et al.) | **MIT** | Tak | Pełna zgoda na użycie komercyjne; zastępuje modele AGPL YOLO-face |
| **MTCNN** (`facenet-pytorch`) | Pomocnicza detekcja i wyrównanie twarzy | Tim Esler (`facenet-pytorch`) | **MIT** | Tak | Czysta implementacja PyTorch na licencji MIT |
| **OpenCV Haar Cascades** (`haarcascade_frontalface_default.xml`, `haarcascade_profileface.xml`) | Lokalny fallback detekcji twarzy offline | OpenCV (`opencv/data`) | **Apache-2.0 / BSD-3-Clause** | Tak | Wbudowane w `opencv-python-headless` |
| **InceptionResnetV1 (`vggface2`)** | Wektory cech twarzy reportera (`512-dim`, cosinus `≥ 0.5`) | `facenet-pytorch` (pretrained `vggface2`) | **MIT** | Tak | Wyłącznie wariant `vggface2` (MIT); zastępuje niekomercyjne wagi InsightFace |
| **PP-OCRv4** (`ch_PP-OCRv4_det_infer.onnx`, `latin_PP-OCRv3_rec_infer.onnx` / `en_PP-OCRv4_rec_infer.onnx`) | Detekcja tekstu w kadrze oraz tablic rejestracyjnych PL/UE | PaddlePaddle / RapidOCR | **Apache-2.0** | Tak | Oficjalne wagi projektu PaddleOCR udostępniane na licencji Apache-2.0 |
| **ByteTrack (implementacja własna)** | Śledzenie obiektów między klatkami (`≥ 0.5 s`, margines `+15%`/`+25%`) | Własny moduł w `workers/video` (Kalman + IoU + SciPy) | **MIT** | Tak | Brak zależności od zewnętrznych repozytoriów z kodem GPL/AGPL |
| **OpenAI Whisper (CTranslate2)** (`faster-whisper-small` / `medium` / `large-v3-turbo`) | Rozpoznawanie mowy PL/EN (`ASR`, word timestamps) | OpenAI / Systran | **MIT** | Tak | Wagi i architektura OpenAI Whisper opublikowane na licencji MIT |
| **SpeechBrain ECAPA-TDNN** (`spkrec-ecapa-voxceleb`) | Wektory cech głosu (`192-dim`) do weryfikacji reportera i diaryzacji | SpeechBrain | **Apache-2.0** | Tak | Zarówno kod, jak i oficjalny checkpoint HuggingFace posiadają licencję Apache-2.0 |
| **spaCy `en_core_web_sm`** | Rozpoznawanie nazw własnych (NER) dla języka angielskiego | Explosion AI | **MIT** | Tak | Licencja MIT |
| **Reguły deterministyczne PII + Presidio** (oraz opcjonalnie `pl_core_news_sm`) | Wykrywanie 9 kategorii PII w języku polskim i angielskim (PESEL, NRB/IBAN, dowód, adres, imię i nazwisko, telefon, e-mail, tablica, data ur.) | Microsoft Presidio + własne walidatory w `workers/audio` | **MIT** | Tak | Domyślny potok produkcyjny działa w 100% na licencji MIT (Presidio + słowniki i walidatory sum kontrolnych); w przypadku dołączenia modelu `pl_core_news_sm` (opartego o korpus NKJP — GPL-3.0/CC-BY) działa on wyłącznie jako wymienny plik danych bez linkowania z kodem lub można go pominąć bez utraty wsparcia 9 kategorii PII |
| **Wokoder WORLD (`pyworld`)** | Analiza i synteza mowy (`F0`, obwiednia widmowa, aperiodyczność) do modulacji głosu | Masanori Morise / JeremyCCHsu | **MIT / Modified BSD** | Tak | Algorytm DSP bez obciążonych licencyjnie wag neuronowych TTS |
