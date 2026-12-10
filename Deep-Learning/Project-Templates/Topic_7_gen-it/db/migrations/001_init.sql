-- 001_init.sql -- GenStudio: runs, samples (hash + thumbnail only) and signed provenance manifests.
-- Apply in the Supabase dashboard: SQL Editor -> New query -> paste -> Run.
-- Tables are prefixed gs_ so they can share a Supabase project with earlier products.
--
-- The privacy rule this schema enforces: NO table can hold an image. A sample is
-- recorded as the sha256 of its pixels plus a 7x7 thumbnail (49 bytes, base64 =
-- 68 characters, checked below). The API is the only writer (service-role key);
-- the Streamlit audit tab reads with the anon key.

-- ---------------------------------------------------------------------------
-- gs_runs: one row per training run (scripts/train.py -> scripts/publish_runs.py).
-- FID / IS columns are filled from scripts/evaluate.py for evaluated runs.
-- ---------------------------------------------------------------------------
create table if not exists gs_runs (
    id                 bigint generated always as identity primary key,
    run_name           text        not null unique,
    model              text        not null check (model in ('vae', 'ddpm')),
    seed               integer     not null,
    lr                 double precision not null check (lr > 0),
    batch_size         integer     not null check (batch_size > 0),
    epochs             integer     not null check (epochs > 0),
    n_params           integer     not null check (n_params > 0),
    metrics            jsonb       not null,
    loss_history       jsonb       not null,
    checkpoint_sha256  text        not null check (checkpoint_sha256 ~ '^[0-9a-f]{64}$'),
    train_seconds      double precision not null check (train_seconds >= 0),
    is_deployed        boolean     not null default false,
    fid                double precision,
    fid_lo             double precision,
    fid_hi             double precision,
    isc                double precision,
    isc_lo             double precision,
    isc_hi             double precision,
    eval_n_samples     integer,
    created_at         timestamptz not null default now()
);

-- At most one deployed run per model.
create unique index if not exists gs_runs_one_deployed on gs_runs (model) where is_deployed;

-- ---------------------------------------------------------------------------
-- gs_samples: one row per generated image. Hash + tiny thumbnail, never pixels.
-- ---------------------------------------------------------------------------
create table if not exists gs_samples (
    sample_id     uuid        primary key,
    model         text        not null check (model in ('vae', 'ddpm')),
    run_name      text        not null,
    seed          bigint      not null,
    batch_size    integer     not null check (batch_size between 1 and 64),
    idx           integer     not null check (idx >= 0 and idx < batch_size),
    steps         integer     check (steps is null or steps between 1 and 1000),
    pixel_sha256  text        not null check (pixel_sha256 ~ '^[0-9a-f]{64}$'),
    thumb_b64     text        not null check (char_length(thumb_b64) = 68),
    source        text        not null default 'api' check (source in ('api', 'test')),
    created_at    timestamptz not null default now()
);

create index if not exists gs_samples_created_at on gs_samples (created_at desc);
create index if not exists gs_samples_pixel_sha256 on gs_samples (pixel_sha256);

-- ---------------------------------------------------------------------------
-- provenance_manifests: the signed C2PA-style claim for each sample, by sample_id.
-- ---------------------------------------------------------------------------
create table if not exists provenance_manifests (
    sample_id   uuid        primary key references gs_samples (sample_id) on delete cascade,
    manifest    jsonb       not null,
    key_id      text        not null check (key_id ~ '^[0-9a-f]{16}$'),
    signature   text        not null,
    created_at  timestamptz not null default now(),
    -- the stored claim must be about this sample
    check (manifest ->> 'sample_id' = sample_id::text)
);

-- ---------------------------------------------------------------------------
-- Row Level Security: the service-role key (API) bypasses RLS and is the only
-- writer. Anonymous clients may READ all three tables -- a provenance record is
-- meant to be public, and none of them contains pixels.
-- ---------------------------------------------------------------------------
alter table gs_runs              enable row level security;
alter table gs_samples           enable row level security;
alter table provenance_manifests enable row level security;

drop policy if exists "anon read gs_runs" on gs_runs;
create policy "anon read gs_runs" on gs_runs for select to anon using (true);
drop policy if exists "anon read gs_samples" on gs_samples;
create policy "anon read gs_samples" on gs_samples for select to anon using (true);
drop policy if exists "anon read provenance_manifests" on provenance_manifests;
create policy "anon read provenance_manifests" on provenance_manifests for select to anon using (true);

-- Newer Supabase projects can be created without automatic Data API grants on new
-- tables; grant explicitly so the API (service_role) and the audit tab (anon) see them.
grant select on gs_runs, gs_samples, provenance_manifests to anon;
grant all    on gs_runs, gs_samples, provenance_manifests to service_role;
