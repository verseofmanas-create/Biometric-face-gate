# Face Gate security notes

## Local setup

Run the app on localhost for development:

```powershell
.\.venv\Scripts\python.exe app.py
```

New accounts receive the `student` role. Promote an account to administrator
from the local project folder:

```powershell
.\.venv\Scripts\python.exe manage_users.py promote-admin student@example.com
```

## Biometric data

- Passwords are stored as salted, one-way password hashes, not reversible
  encryption. This is the appropriate way to protect passwords: the original
  password is never written to the database.
- Initial enrollment captures three camera photos. Images are processed in
  memory and are not saved; only the normalized face template is stored,
  encrypted, in each user's `instance/user_<id>.db`.
- The app requires explicit biometric consent before camera images are
  processed. Users can delete their stored face template from the verification
  page.
- The local development encryption key is stored outside the project in
  `%LOCALAPPDATA%\FaceGate\face-template.key` on Windows (or
  `~/.face-gate/FaceGate/face-template.key` elsewhere). Keep it private and
  backed up securely.
- Administrator training images remain in `my_faces/` until manually removed.
  Remove source photos when they are no longer needed.
- `.gitignore` excludes databases, model files, face photos, and the virtual
  environment. It does not prevent cloud-sync or backup software from copying
  those files.
- The model is trained locally. It contains aggregate Eigenface parameters, so
  treat it as sensitive too.

For production, set `FACE_GATE_ENV=production`, `FACE_GATE_SECRET` to a
high-entropy random value, and `FACE_TEMPLATE_KEY` to a Fernet key. Keep these
outside source control and run behind HTTPS with a production WSGI server.
Changing `FACE_TEMPLATE_KEY` makes existing encrypted templates unreadable;
keep a secure backup or require users to enroll again after key rotation.

## Render deployment

The root `render.yaml` configures a Flask web service with Gunicorn and a
persistent disk mounted at `/var/data`. The app uses that directory for the
main SQLite database and per-user databases when `FACE_GATE_DATA_DIR` is set.
Render requires a paid web service plan for persistent disks.

Connect your source repository to Render. The trained `eigenface_model.npz`
is excluded by `.gitignore` because it is sensitive. Do not commit it or any
student databases, face photos, or keys. Provision the model on the Render
persistent disk at `/var/data/eigenface_model.npz` only through a secure,
authorized transfer method; the Blueprint points `FACE_GATE_MODEL_FILE` there.
Without that file, face verification will fail closed.

When creating the Render service from the Blueprint, provide
`FACE_TEMPLATE_KEY` as a valid Fernet key. Generate one locally with:

```powershell
.\.venv\Scripts\python.exe -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Keep the key backed up securely. Losing or changing it makes stored face
templates unreadable.

## Important limitations

This is a classroom/demo implementation, not a production authentication
system. Eigenfaces are not a modern face-recognition method, the app does not
perform liveness or spoof detection, and the browser camera does not prove that
the person is physically present. A photo or video replay may pass. Do not use
this as the sole factor to protect sensitive accounts or facilities.
