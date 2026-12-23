# Face Gate security notes

## Local setup

Run the app on localhost for development:

```powershell
.\.venv\Scripts\python.exe app.py
```

The default facial-data folder contains one subfolder per student. Train the
shared model from it with:

```powershell
.\.venv\Scripts\python.exe train.py
```

Empty folders are skipped. Existing plaintext dataset photos can be encrypted
before training with `train.py --encrypt-existing-photos`. To train from
another directory, pass `--faces-dir "path\to\student-folders"`.

New accounts receive the `student` role. Promote an account to administrator
from the local project folder:

```powershell
.\.venv\Scripts\python.exe manage_users.py promote-admin student@example.com
```

## Biometric data

- Passwords are stored as salted, one-way password hashes, not reversible
  encryption. This is the appropriate way to protect passwords: the original
  password is never written to the database.
- Student names and emails are encrypted in SQLite. Keyed HMAC indexes support
  email uniqueness and account lookup without storing searchable plaintext.
- Initial enrollment captures three camera photos. Photos are Fernet-encrypted
  under `students_facial data/student_<id>/*.jpg.enc`; the normalized face
  template is separately encrypted in each user's `instance/user_<id>.db`.
  Training decrypts photos in memory. Later verification captures are discarded.
- The app requires explicit biometric consent before camera images are
  processed or retained. Students can delete their template and enrollment
  photos from the verification page; administrator reset and account deletion
  also remove the linked photos.
- Local development keys are stored outside the project in
  `%LOCALAPPDATA%\FaceGate\` on Windows (or `~/.face-gate/FaceGate/` elsewhere):
  `face-template.key` protects templates and `face-data.key` protects names,
  emails, lookup indexes, and raw photos. Keep both private and backed up securely.
- Facial dataset photos remain in `students_facial data/` until manually
  removed. The folder is excluded from source control. The SQLite database file
  itself is not SQLCipher-encrypted; use Windows device encryption/BitLocker and
  protect storage volumes and backups.
- New enrollments do not retrain the shared model. Retraining changes the
  projection and existing students must enroll again before face verification.
- `.gitignore` excludes databases, model files, face photos, and the virtual
  environment. It does not prevent cloud-sync or backup software from copying
  those files.
- The model is trained locally. It contains aggregate Eigenface parameters, so
  treat it as sensitive too.

For production, set `FACE_GATE_ENV=production`, `FACE_GATE_SECRET` to a
high-entropy random value, and both `FACE_TEMPLATE_KEY` and `FACE_DATA_KEY` to
distinct Fernet keys. Keep them outside source control and run behind HTTPS
with a production WSGI server. Losing or changing `FACE_TEMPLATE_KEY` makes
templates unreadable; losing or changing `FACE_DATA_KEY` makes names, emails,
and retained photos unreadable. Back up both keys securely.

## Account access

Students create an account with their name, email, and password, then complete
the camera enrollment. Passwords are stored as salted one-way hashes. Google
sign-in is not part of this app.

## Password recovery

Signed-in students can change their password by confirming the current password;
this requires no email provider. After an unsuccessful sign-in, the login page
also offers a forgotten-password reset link.
Reset requests return the same response whether or not an account exists.
Reset tokens are random, stored only as SHA-256 digests, expire after 30 minutes,
and are invalidated after use. Requests for the same account are limited to one
email per minute.

Configure these environment variables to enable email delivery:

- `FACE_GATE_PUBLIC_URL`: the app's public base URL (HTTPS in production).
- `FACE_GATE_SMTP_HOST`: SMTP server hostname.
- `FACE_GATE_SMTP_PORT`: SMTP submission port; defaults to `587` with STARTTLS.
- `FACE_GATE_SMTP_USERNAME` and `FACE_GATE_SMTP_PASSWORD`: optional SMTP
  authentication; set both or neither.
- `FACE_GATE_SMTP_FROM`: verified sender address.

Set the public URL and SMTP credentials in the hosting provider's environment;
do not commit credentials. A free SMTP account can be used, subject to the
provider's sending limits and the host's outbound-network rules. For Gmail SMTP,
use `smtp.gmail.com` on port `587` with an App Password; this is only for sending
reset emails and does not add Google sign-in. If delivery is not configured or
fails, the app logs the failure and does not expose whether the submitted email
belongs to an account.

## Railway deployment

Railway supports HTTPS public domains and persistent volumes, which allows the
browser camera API and keeps SQLite databases and encrypted enrollment photos
across restarts. Its [free plan](https://docs.railway.com/pricing/free-plan)
includes a 0.5 GB volume and $5 of monthly usage; services sleep while idle and
stop when the monthly usage credit is exhausted. Check the current plan limits
before deploying.

Create a Python web service from the repository at
[Railway](https://railway.com/new). Gunicorn is included in
`requirements.txt`, and `main.py` exposes the Flask application for Railway's
Python builder. If configuring the start command manually, use
`gunicorn --bind 0.0.0.0:$PORT main:app`. Generate an HTTPS domain and attach a
[persistent volume](https://docs.railway.com/volumes) mounted at `/data`, then
set `FACE_GATE_DATA_DIR=/data` and
`FACE_GATE_MODEL_FILE=/data/eigenface_model.npz`. The volume holds the main
database, each student's separate SQLite database, and encrypted enrollment
photos.

The generated Railway domain uses HTTPS, which browsers require for
`getUserMedia()` camera access outside localhost. Railway supplies hosting and
TLS; the app is responsible for requesting camera permission and recording the
student's explicit biometric consent.

The trained `eigenface_model.npz` is excluded by `.gitignore` because it is
sensitive. Do not commit it or any student databases, face photos, or keys.
Face verification fails closed until an authorized administrator provisions a
compatible model on the persistent volume through a secure transfer method.

Set distinct valid Fernet keys for `FACE_TEMPLATE_KEY` and `FACE_DATA_KEY` as
Railway service secrets; never commit them. Generate each locally with:

```powershell
.\.venv\Scripts\python.exe -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Keep the key backed up securely. Losing or changing it makes stored face
templates unreadable. Losing or changing `FACE_DATA_KEY` also makes encrypted
account fields and photos unreadable. Railway's free plan includes only one
volume per project; do not attach multiple volumes for the per-student SQLite
files.

## Important limitations

This is a classroom/demo implementation, not a production authentication
system. Eigenfaces are not a modern face-recognition method, the app does not
perform liveness or spoof detection, and the browser camera does not prove that
the person is physically present. A photo or video replay may pass. Do not use
this as the sole factor to protect sensitive accounts or facilities.
