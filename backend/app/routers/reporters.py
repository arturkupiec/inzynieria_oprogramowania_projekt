"""Reporter biometric profile endpoints (WF-05, NF-20, PDF 6.1)."""

from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.audit import log_audit_event
from app.config import get_backend_config
from app.db import get_db
from app.deps import get_client_ip, require_roles
from app.extractors import (
    BiometricExtractionError,
    extract_reporter_face_embeddings,
    extract_reporter_voice_embedding,
)
from app.models import ReporterProfile, User
from app.schemas import ReporterResponse
from app.security import encrypt_json_field
from shared.crypto import secure_delete_file
from shared.enums import AuditAction, UserRole
from shared.storage import ensure_storage_dirs, work_dir_path

router = APIRouter(prefix="/reporters", tags=["reporters"])


def _to_reporter_response(r: ReporterProfile) -> ReporterResponse:
    return ReporterResponse(
        id=str(r.id),
        name=r.name,
        photo_count=r.photo_count,
        voice_duration_s=r.voice_duration_s,
        consent_at=r.consent_at,
        created_at=r.created_at,
    )


@router.get("", response_model=list[ReporterResponse])
def list_reporters(
    _user: User = Depends(require_roles(UserRole.EDITOR, UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> list[ReporterResponse]:
    rows = db.scalars(select(ReporterProfile).order_by(ReporterProfile.created_at.desc())).all()
    return [_to_reporter_response(r) for r in rows]


@router.post("", response_model=ReporterResponse, status_code=status.HTTP_201_CREATED)
async def create_reporter(
    request: Request,
    name: str = Form(...),
    consent_at: int = Form(...),
    photos: list[UploadFile] = File(...),
    voice_sample: UploadFile = File(...),
    admin: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> ReporterResponse:
    cleaned_name = name.strip()
    if len(cleaned_name) < 2:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Imię i nazwisko reportera musi zawierać co najmniej 2 znaki.",
        )

    if consent_at <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Wymagana jest poprawna data zgody reportera na przetwarzanie danych biometrycznych (art. 9 RODO).",
        )

    if not (3 <= len(photos) <= 10):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Profil reportera wymaga od 3 do 10 zdjęć twarzy (przesłano: {len(photos)}).",
        )

    cfg = get_backend_config()
    ensure_storage_dirs(cfg.shared.storage_root)
    temp_dir = work_dir_path(f"reporter-{uuid.uuid4()}", root=cfg.shared.storage_root)
    temp_dir.mkdir(parents=True, exist_ok=True)

    try:
        saved_photos: list[tuple[Path, str]] = []
        for idx, photo in enumerate(photos, start=1):
            suffix = Path(photo.filename or f"photo_{idx}.jpg").suffix or ".jpg"
            dest = temp_dir / f"photo_{idx}{suffix}"
            content = await photo.read()
            if not content:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Zdjęcie nr {idx} ({photo.filename or 'brak nazwy'}) jest puste.",
                )
            dest.write_bytes(content)
            saved_photos.append((dest, photo.filename or f"photo_{idx}"))

        voice_suffix = Path(voice_sample.filename or "voice.wav").suffix or ".wav"
        voice_path = temp_dir / f"voice{voice_suffix}"
        voice_bytes = await voice_sample.read()
        if not voice_bytes:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Plik próbki głosu jest pusty.",
            )
        voice_path.write_bytes(voice_bytes)

        try:
            face_embeddings = extract_reporter_face_embeddings(saved_photos)
            voice_embedding, voice_duration_s = extract_reporter_voice_embedding(voice_path)
        except BiometricExtractionError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

        profile = ReporterProfile(
            name=cleaned_name,
            face_embeddings_encrypted=encrypt_json_field(
                face_embeddings, cfg.shared.server_master_key
            ),
            voice_embedding_encrypted=encrypt_json_field(
                voice_embedding, cfg.shared.server_master_key
            ),
            photo_count=len(face_embeddings),
            voice_duration_s=voice_duration_s,
            consent_at=consent_at,
            created_by=admin.id,
            created_at=int(time.time()),
        )
        db.add(profile)
        db.flush()

        log_audit_event(
            db=db,
            action=AuditAction.REPORTER_CREATED,
            ip=get_client_ip(request),
            user_id=admin.id,
            details={
                "reporter_id": str(profile.id),
                "name": profile.name,
                "photo_count": profile.photo_count,
                "voice_duration_s": profile.voice_duration_s,
                "consent_at": profile.consent_at,
            },
        )
        db.commit()
        return _to_reporter_response(profile)
    finally:
        if temp_dir.exists():
            for item in temp_dir.rglob("*"):
                if item.is_file():
                    try:
                        secure_delete_file(item)
                    except Exception:
                        item.unlink(missing_ok=True)
            shutil.rmtree(temp_dir, ignore_errors=True)


@router.delete("/{reporter_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_reporter(
    reporter_id: uuid.UUID,
    request: Request,
    admin: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> Response:
    profile = db.get(ReporterProfile, reporter_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Nie znaleziono profilu reportera.",
        )

    name = profile.name
    db.delete(profile)
    log_audit_event(
        db=db,
        action=AuditAction.REPORTER_DELETED,
        ip=get_client_ip(request),
        user_id=admin.id,
        details={"reporter_id": str(reporter_id), "name": name},
    )
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
