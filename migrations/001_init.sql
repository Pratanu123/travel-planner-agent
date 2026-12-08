-- Run once in Supabase: Dashboard -> SQL Editor -> paste -> Run.
--
-- LangGraph's own tables (checkpoints, checkpoint_blobs, checkpoint_writes,
-- store, ...) are created automatically by PostgresSaver.setup() and
-- PostgresStore.setup() the first time the app connects. This file only adds
-- the application tables.

create extension if not exists pgcrypto;   -- gen_random_uuid()
create extension if not exists vector;     -- optional: pgvector for semantic preference search (roadmap)

create table if not exists trips (
    id            uuid primary key default gen_random_uuid(),
    user_id       text        not null,
    thread_id     text        not null,
    destination   text        not null,
    start_date    date,
    days          int         not null check (days > 0),
    total_budget  numeric(12, 2),
    currency      text        not null default 'INR',
    itinerary     jsonb       not null,
    created_at    timestamptz not null default now()
);

create index if not exists trips_user_created_idx on trips (user_id, created_at desc);
create index if not exists trips_thread_idx on trips (thread_id);

-- The app connects with the database owner role over a server-side connection
-- string, so Row Level Security is enabled with no public policies: the table
-- is not reachable through Supabase's anon/public REST API.
alter table trips enable row level security;
