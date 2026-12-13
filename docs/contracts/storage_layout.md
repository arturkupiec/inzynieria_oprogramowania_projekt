# Układ katalogów magazynu plików (`STORAGE_ROOT`)

Domyślna wartość w kontenerach: `STORAGE_ROOT=/data/storage` (w testach lokalnych może wskazywać na katalog tymczasowy).

```text
${STORAGE_ROOT}/
├── originals/
│   └── {task_id}.enc          # Wyłącznie zaszyfrowany AES-256-GCM oryginał (chunki 1 MB + tag GCM)
├── work/
│   └── {task_id}/             # Katalog efemeryczny istniejący WYŁĄCZNIE podczas aktywnego zadania Celery;
│                              # usuwany bezwarunkowo w bloku finally (nigdy nie zawiera oryginału po zakończeniu)
├── previews/
│   └── {task_id}.{ext}        # Wersja zanonimizowana do przeglądu i korekty przez redaktora (usuwana przy retencji)
└── outputs/
    └── {task_id}.{ext}        # Zatwierdzony plik końcowy do pobrania przez redaktora (usuwany przez użytkownika)
```

## Reguły bezpieczeństwa magazynu (NF-11, WF-09, WF-29)
1. Oryginał **nigdy** nie jest zapisywany na dysk w postaci niezaszyfrowanej podczas uploadu — strumień HTTP jest szyfrowany w pamięci w blokach 1 MB i zapisywany od razu do `originals/{task_id}.enc`.
2. Podczas przetwarzania w workerze plik w `work/{task_id}/` istnieje wyłącznie na czas wykonania zadania i jest niszczony (`shutil.rmtree` / `secure_delete_file`) w bloku `finally:`.
3. Po upływie retencji (`delete_at <= now()`):
   - plik `originals/{task_id}.enc` jest nadpisywany i usuwany (`secure_delete_file`),
   - rekord `encrypted_originals` (wraz z `wrapped_key`, `nonce`, `kdf_salt`) jest usuwany z bazy,
   - `previews/{task_id}.{ext}` jest usuwany,
   - dane pośrednie (`tracks`, `speech_segments`) są usuwane z bazy,
   - `tasks.original_deleted` jest ustawiane na `TRUE` („Oryginał usunięty”).
   - plik wynikowy `outputs/{task_id}.{ext}` pozostaje dostępny dopóki redaktor go nie usunie (`DELETE /api/tasks/{id}`).
