export type Role = 'editor' | 'restorer' | 'admin';
export type TaskStatus = 'queued' | 'processing' | 'review' | 'rendering' | 'approved' | 'failed';
export interface Me { id: string; login: string; role: Role }
export interface User { id: string; login: string; role: Role; locked_until?: number | null; created_at?: number }
export interface CreatedUser extends User { totp_secret: string; otpauth_uri: string }
export interface Reporter { id: string; name: string; photo_count: number; voice_duration_s: number; consent_at: number }
export interface Task {
  id: string; type?: 'file' | 'live'; original_filename: string | null; media_format: string | null;
  scope_face: boolean; scope_txt: boolean; scope_voice: boolean; reporter_id: string | null;
  status: TaskStatus; progress_pct: number; error_message?: string | null; rtsp_output_url?: string | null;
  retention_s?: number; original_deleted: boolean; created_at: number; finished_at?: number | null;
  delete_at?: number | null; has_result?: boolean;
  width?: number | null; height?: number | null; fps?: number | null;
}
export type Category = 'face' | 'plate' | 'text';
export interface Track {
  id: string; category: Category; pseudonym?: string; label?: string; is_reporter: boolean;
  boxes: [number, number, number, number, number][]; source: 'auto' | 'manual'; enabled: boolean;
}
export interface SpeechSegment {
  id: string; speaker: string; start_ms: number; end_ms: number; text: string;
  pii_type: string | null; action: 'keep' | 'beep'; source?: 'auto' | 'manual'; is_reporter?: boolean;
}
export interface Review { task: Task; tracks: Track[]; speech_segments: SpeechSegment[]; preview_url?: string; preview_version?: number }
export interface Corrections {
  disabled_track_ids?: string[]; enabled_track_ids?: string[];
  manual_tracks?: { category: Category; frame: number; x: number; y: number; w: number; h: number }[];
  speech_updates?: { segment_id: string; action: 'keep' | 'beep' }[];
  manual_speech_beeps?: { start_ms: number; end_ms: number }[];
}
export interface LiveSession { task_id: string; output_rtsp_url: string; status: string; source_url?: string }
export interface LiveStatus { latency_ms: number; fps: number; failsafe_active: boolean; buffer_fill_s: number; status?: string }
export interface RestoreTask { task_id: string; original_filename: string | null; media_format?: string | null; owner_login?: string; delete_at: number | null }
export interface AuditEvent { id: string; user_id: string | null; user_login?: string | null; action: string; task_id: string | null; timestamp: number; ip: string; details: unknown }
export interface TaskStats { task_id: string; faces: number; plates: number; texts: number; words_removed: number; frames: number; fps: number; rtf: number; bytes_in: number; duration_s: number }
