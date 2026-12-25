CREATE TABLE users (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  email         text NOT NULL UNIQUE,            -- always lower case
  name          text NOT NULL,
  password_hash text NOT NULL,
  quota_mb      integer,                         -- NULL: the default of the server
  runs_per_day  integer,                         -- NULL: the default of the server
  blocked       boolean NOT NULL DEFAULT false,
  created_at    timestamptz NOT NULL DEFAULT now()
);

-- Only hashes of secrets are stored: a copy of the database signs nobody in.
CREATE TABLE sessions (
  token_hash bytea PRIMARY KEY,
  user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
  agent      text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now(),
  seen_at    timestamptz NOT NULL DEFAULT now(),
  expires_at timestamptz NOT NULL
);
CREATE INDEX ON sessions (user_id);

CREATE TABLE api_tokens (
  id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
  name       text NOT NULL,
  hint       text NOT NULL,                      -- the last four characters, to tell tokens apart
  token_hash bytea NOT NULL UNIQUE,
  created_at timestamptz NOT NULL DEFAULT now(),
  used_at    timestamptz,
  expires_at timestamptz
);
CREATE INDEX ON api_tokens (user_id);

-- Links sent by email: to create an account or to choose a new password.
CREATE TABLE links (
  token_hash bytea PRIMARY KEY,
  kind       text NOT NULL CHECK (kind IN ('signup', 'reset')),
  email      text NOT NULL,
  name       text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now(),
  expires_at timestamptz NOT NULL
);

CREATE TABLE experiments (
  id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
  title      text NOT NULL,
  notes      text NOT NULL DEFAULT '',
  kind       text NOT NULL CHECK (kind IN ('channel', 'study', 'upload')),
  spec       jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON experiments (user_id, updated_at DESC);

-- Every run keeps the settings it was made with, so changing an experiment never changes what an old result means.
CREATE TABLE runs (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  experiment_id uuid NOT NULL REFERENCES experiments ON DELETE CASCADE,
  user_id       uuid NOT NULL REFERENCES users ON DELETE CASCADE,
  number        integer NOT NULL,
  status        text NOT NULL CHECK (status IN ('uploading', 'queued', 'running', 'done', 'failed', 'cancelled')),
  spec          jsonb NOT NULL,
  machine       text,                            -- a key of machines.json; NULL for uploaded results
  most_seconds  integer,                         -- it is stopped after this time
  hold          numeric(12,2) NOT NULL DEFAULT 0, -- US cents set aside while it waits and runs: the most it can cost
  price         numeric(12,2) NOT NULL DEFAULT 0, -- US cents for an hour, as agreed at the start
  cost          numeric(12,2) NOT NULL DEFAULT 0, -- US cents that were charged
  predicted     jsonb,                           -- the estimate, to learn from the difference
  used_mb       integer,
  version       text,                            -- of Propagon
  progress      real NOT NULL DEFAULT 0,
  message       text NOT NULL DEFAULT '',
  error         text,
  kpis          jsonb NOT NULL DEFAULT '[]',
  attempts      integer NOT NULL DEFAULT 0,
  cancel        boolean NOT NULL DEFAULT false,
  worker        text,
  lease_until   timestamptz,
  created_at    timestamptz NOT NULL DEFAULT now(),
  started_at    timestamptz,
  finished_at   timestamptz,
  UNIQUE (experiment_id, number)
);
CREATE INDEX ON runs (user_id, created_at DESC);
CREATE INDEX ON runs (created_at) WHERE status IN ('queued', 'running');

-- One row for every run that was asked for, kept for a day: deleting a run does not give a new one for that day.
CREATE TABLE run_starts (
  user_id uuid NOT NULL REFERENCES users ON DELETE CASCADE,
  at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON run_starts (user_id, at);

-- Money, in US cents: what was bought or given is positive, what runs cost is negative. Rows are never changed.
CREATE TABLE credits (
  id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
  cents      numeric(12,2) NOT NULL,
  kind       text NOT NULL CHECK (kind IN ('purchase', 'gift', 'run')),
  ref        text UNIQUE,                        -- the payment or the run, so that nothing counts twice
  note       text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON credits (user_id, created_at DESC);

-- When a worker of each machine last asked for work.
CREATE TABLE machines (
  key     text PRIMARY KEY,
  seen_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE maps (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id     uuid NOT NULL REFERENCES users ON DELETE CASCADE,
  name        text NOT NULL,
  kind        text NOT NULL CHECK (kind IN ('geojson', 'osm', 'mesh')),
  place       jsonb,                             -- {lat, lon, radius} of a map that a worker downloads
  status      text NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
  outline     jsonb,                             -- what the page draws
  error       text,
  attempts    integer NOT NULL DEFAULT 0,
  worker      text,
  lease_until timestamptz,
  created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON maps (user_id, created_at DESC);

CREATE TABLE files (
  id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
  run_id     uuid REFERENCES runs ON DELETE CASCADE,
  map_id     uuid REFERENCES maps ON DELETE CASCADE,
  name       text NOT NULL,
  size       bigint NOT NULL,
  sha256     text NOT NULL,
  key        text NOT NULL UNIQUE,               -- where the storage keeps it
  created_at timestamptz NOT NULL DEFAULT now(),
  CHECK (num_nonnulls(run_id, map_id) = 1),
  UNIQUE (run_id, name)
);
CREATE INDEX ON files (user_id);
CREATE INDEX ON files (map_id);

-- Stored objects that no row of `files` needs: what a user deleted, and uploads that never finished.
CREATE TABLE trash (
  key   text PRIMARY KEY,
  after timestamptz NOT NULL DEFAULT now()
);
CREATE FUNCTION file_to_trash() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO trash (key) VALUES (OLD.key) ON CONFLICT (key) DO UPDATE SET after = now();
  RETURN OLD;
END $$;
CREATE TRIGGER files_to_trash AFTER DELETE ON files FOR EACH ROW EXECUTE FUNCTION file_to_trash();

-- What the workers can simulate: they send it when they start, so forms and simulator always fit together.
CREATE TABLE catalog (
  one     boolean PRIMARY KEY DEFAULT true CHECK (one),
  data    jsonb NOT NULL,
  seen_at timestamptz NOT NULL DEFAULT now()
);
