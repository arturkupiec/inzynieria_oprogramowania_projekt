# Kontrakt zadań kolejki Celery / Redis oraz wewnętrznego API Live

## Broker i kolejki
- Broker: `CELERY_BROKER_URL` (Redis DB 0)
- Result backend: `CELERY_RESULT_BACKEND` (Redis DB 1)
- Kolejki:
  - `video` — obsługiwana przez `workers/video` (`--concurrency=2 --max-tasks-per-child=1` dla izolacji błędów NF-15)
  - `audio` — obsługiwana przez `workers/audio` (`--concurrency=2 --max-tasks-per-child=1` dla izolacji błędów NF-15)
  - `backend` — obsługiwana przez `backend` worker (finalizacja podglądu, Beat retencji co 5 s)

## Przekazywanie klucza szyfrowania (DEK)
- Podczas przesyłania pliku backend szyfruje oryginał losowym 32-bajtowym kluczem `DEK` (`AES-256-GCM`) i zapisuje wyłącznie zaszyfrowany plik `originals/{task_id}.enc`.
- Dodatkowo dla zadań plikowych backend tymczasowo zawija `DEK` kluczem `SERVER_MASTER_KEY` w `tasks.processing_wrapped_key` (wyłącznie do ponownego renderowania po korektach redaktora).
- W momencie zatwierdzenia (`approved`) lub błędu (`failed`) `tasks.processing_wrapped_key` jest zerowane (`NULL`).
- Workery nigdy nie pozostawiają odszyfrowanego oryginału na dysku po zakończeniu zadania (`ephemeral_work_dir` usuwa `storage/work/{task_id}/` w `finally:`).

## Nazwy i sygnatury zadań Celery

### 1. `video.process_file` (kolejka: `video`)
- Argumenty: `(task_id: str, dek_b64: str) -> dict`
- Kroki:
  1. Odszyfruj `originals/{task_id}.enc` do pamięci/efemerycznego `work/{task_id}/input.{ext}` używając `dek_b64`.
  2. Jeśli `scope_face` lub `scope_txt`: dekoduj klatki (NVDEC lub CPU), wykryj twarze (próg 0.3), rozpoznaj reportera (cosinus >= 0.5), wykryj tablice PL/UE i tekst w kadrze, śledź ByteTrack (podtrzymanie >= 0.5 s, margines +15%), przypisz pseudonimy (`Osoba 1`, `Osoba 2`, ..., `Tablica 1`..., `Tekst 1`...).
  3. Zapisz wykryte `Track` do PostgreSQL oraz wyrenderuj roboczą ścieżkę wideo (bez audio) do `work/{task_id}/video_anon.{ext}` (usuwając metadane `-map_metadata -1`).
  4. Zawsze usuń plik wejściowy `input.{ext}` w `finally:`.
- Zwraca: `{"task_id": task_id, "video_path": str, "faces": int, "plates": int, "texts": int, "frames": int, "fps": float, "processing_s": float}`

### 2. `audio.process_file` (kolejka: `audio`)
- Argumenty: `(task_id: str, dek_b64: str) -> dict`
- Kroki:
  1. Odszyfruj `originals/{task_id}.enc` do `work/{task_id}/input.{ext}` (lub wyodrębnij PCM WAV 16 kHz mono do analizy).
  2. Jeśli `scope_voice`: uruchom `faster-whisper` (PL/EN auto-detekcja, word timestamps), wykryj PII (Presidio + spaCy `pl`/`en` + reguły PESEL/NRB/telefon/email/adres/dokument/tablica/data urodzenia), wykonaj diaryzację + weryfikację głosu reportera, zmoduluj głos pozostałych mówców (`pyworld`, losowe 3-5 półtonów + formanty per mówca i zadanie), wstaw sygnał `1 kHz -20 dBFS` z marginesem `±100 ms` dla fragmentów `beep`.
  3. Zapisz `SpeechSegment` (z zaszyfrowanym `text_encrypted`) w PostgreSQL i zapisz zanonimizowane audio do `work/{task_id}/audio_anon.{m4a|mp3}`.
  4. Zawsze usuń pliki źródłowe z `work/{task_id}/` w `finally:`.
- Zwraca: `{"task_id": task_id, "audio_path": str, "words_removed": int, "processing_s": float}`

### 3. `backend.finalize_preview` (kolejka: `backend`)
- Callback z `celery.chord([video.process_file, audio.process_file], backend.finalize_preview)` (lub pojedynczego zadania dla MP3).
- Łączy `video_anon` + `audio_anon` do `previews/{task_id}.{ext}`, aktualizuje `Task.status = 'review'`, `progress_pct = 100`, zapisuje `TaskStats`, czyści `work/{task_id}/`.

### 4. `video.track_manual_mask` (kolejka: `video`)
- Argumenty: `(task_id: str, track_id: str, dek_b64: str) -> dict`
- Odszyfrowuje oryginał efemerycznie, śledzi ręcznie zaznaczony obiekt od klatki początkowej w przód (ByteTrack / CSRT), zapisuje zaktualizowane `boxes` w tabeli `tracks`, usuwa pliki robocze w `finally:`.

### 5. `audio.render_audio` (kolejka: `audio`) i `video.render_final` (kolejka: `video`)
- Wywoływane przy `POST /api/tasks/{id}/approve`:
  1. `audio.render_audio(task_id, dek_b64)` generuje finalne audio zgodne z aktualnymi `SpeechSegment.action` (`keep`/`beep`) po korektach redaktora (AAC 192 kb/s lub MP3 320 kb/s CBR).
  2. `video.render_final(task_id, dek_b64, audio_path)` (dla MP4/MOV) renderuje finalny plik wideo zgodnie z aktualnymi `Track.enabled == True` i `boxes`, zachowując kontener, kodek (H.264 CRF 18 / H.265 CRF 20), rozdzielczość i FPS oraz usuwając metadane (`-map_metadata -1`), zapisuje do `outputs/{task_id}.{ext}`.
  3. Callback backendu ustawia `Task.status = 'approved'`, `finished_at = now()`, `encrypted_originals.delete_at = now() + retention_s`, zeruje `tasks.processing_wrapped_key = NULL`, zapisuje `AuditEvent('task_approved')` i czyści `work/{task_id}/`.

### 6. `video.extract_face_embeddings` / `audio.extract_voice_embedding`
- Wywoływane synchronicznie/RPC lub lokalnie podczas `POST /api/reporters`:
  - `video.extract_face_embeddings(photo_paths: list[str]) -> list[list[float]]` (zwraca wektory 512-dim lub błąd, jeśli na zdjęciu nie wykryto dokładnie 1 twarzy).
  - `audio.extract_voice_embedding(audio_path: str) -> dict` (`{"embedding": list[float], "duration_s": float}`).

### 7. `backend.run_retention_sweep` (kolejka: `backend`, Celery Beat co 5 s)
- Szuka `encrypted_originals` gdzie `delete_at IS NOT NULL AND delete_at <= now()`.
- Wykonuje crypto-shredding (`secure_delete_file` oryginału + nadpisanie `wrapped_key`, `nonce`, `kdf_salt`), usuwa podgląd `previews/{task_id}.{ext}`, usuwa rekordy `tracks`, `speech_segments`, `encrypted_originals`, ustawia `tasks.original_deleted = TRUE`, `tasks.processing_wrapped_key = NULL` i zapisuje `AuditEvent('retention_purged')`.

## Wewnętrzne HTTP API serwisu `live` (`http://live:8080`)
- `GET /health` -> `{"status": "ok", "device": "cpu|cuda"}`
- `POST /streams/start` -> body `{"task_id", "source_url", "output_rtsp_url", "scope_face", "scope_txt", "scope_voice", "reporter_face_embeddings", "reporter_voice_embedding"}` -> `201`
- `POST /streams/{task_id}/stop` -> zatrzymuje strumień i zwraca statystyki `{"faces", "plates", "texts", "words_removed", "frames", "fps", "rtf", "bytes_in", "duration_s"}`
- `GET /streams/{task_id}/status` -> `{"task_id", "running": bool, "failsafe_active": bool, "failsafe_reason": str|null, "latency_ms": float, "fps": float, "buffer_fill_s": float}`
