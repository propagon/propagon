-- Signing in with Google: such an account has no password, and Google's own number of the person instead.
ALTER TABLE users ALTER COLUMN password_hash DROP NOT NULL;
ALTER TABLE users ADD COLUMN google_id text UNIQUE;
